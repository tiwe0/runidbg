//! 真机按需快照与逃逸/SVC 录播共享容器格式（`.rcap` / `RCAP001`）。
//!
//! 刻意放在主库 `--no-default-features` 极简核心中（零 `serde`、仅复用纯 Rust `flate2`），
//! 让 Android 端 `crates/runidbg-zygisk`（写入）与桌面端 `runidbg`（1:1 回放 / What-If 改参重跑 / 转 `.rtape`）
//! 共享同一份二进制编解码器，彻底杜绝格式漂移。

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;

pub const RCAP_MAGIC: [u8; 8] = *b"RCAP001\0";
pub const RCAP_VERSION: u32 = 1;
pub const RCAP_FLAG_ZLIB: u32 = 1 << 0;

pub const RCAP_PAGE_SIZE: usize = 4096;
pub const RCAP_MIN_VA: u64 = 0x1_0000;
pub const RCAP_MAX_CANONICAL_VA: u64 = 0x0001_0000_0000_0000;

pub const RCAP_PERM_READ: u8 = 1 << 0;
pub const RCAP_PERM_WRITE: u8 = 1 << 1;
pub const RCAP_PERM_EXEC: u8 = 1 << 2;

const MAX_RCAP_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_RCAP_UNCOMPRESSED_BYTES: usize = 1024 * 1024 * 1024;
pub const MAX_RCAP_PAGES: usize = 262_144;
pub const MAX_RCAP_EVENTS: usize = 1_000_000;
const MAX_RCAP_MODULES: usize = 16_384;
pub const MAX_RCAP_ALIASES: usize = 262_144;
pub const MAX_RCAP_PATCHES_PER_EVENT: usize = 65_536;
pub const MAX_RCAP_VM_OP_LEN: u64 = 256 * 1024 * 1024;
const MAX_RCAP_PATCH_BYTES: usize = 64 * 1024 * 1024;
const MAX_RCAP_STRING_BYTES: usize = 64 * 1024;

/// 去除 ARM64 TBI / MTE 顶字节标签 `[63:56]`，返回 canonical 地址。
#[inline]
pub const fn untag_tbi(addr: u64) -> u64 {
    addr & 0x00FF_FFFF_FFFF_FFFF
}

/// 4 KiB 向下对齐。
#[inline]
pub const fn align_down_4k(addr: u64) -> u64 {
    addr & !(RCAP_PAGE_SIZE as u64 - 1)
}

#[inline]
fn validate_canonical_page(addr: u64) -> Result<()> {
    if (addr & (RCAP_PAGE_SIZE as u64 - 1)) != 0 {
        bail!("RCAP 页地址 0x{addr:016x} 未按 4 KiB 对齐");
    }
    if !(RCAP_MIN_VA..RCAP_MAX_CANONICAL_VA).contains(&addr) {
        bail!("RCAP 页地址 0x{addr:016x} 超出合法 48-bit canonical 区间");
    }
    Ok(())
}

#[inline]
fn is_all_zero(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

/// 真机单次调用结束原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum CaptureTerminatedReason {
    #[default]
    NormalReturn = 0,
    NonlocalNativeReturn = 1,
    MaxInsnsTruncated = 2,
    Error = 3,
    CaptureSizeLimit = 4,
}

impl CaptureTerminatedReason {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::NormalReturn),
            1 => Ok(Self::NonlocalNativeReturn),
            2 => Ok(Self::MaxInsnsTruncated),
            3 => Ok(Self::Error),
            4 => Ok(Self::CaptureSizeLimit),
            other => bail!("未知的 CaptureTerminatedReason 枚举值: {other}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NormalReturn => "normal_return",
            Self::NonlocalNativeReturn => "nonlocal_native_return",
            Self::MaxInsnsTruncated => "max_insns_truncated",
            Self::Error => "error",
            Self::CaptureSizeLimit => "capture_size_limit",
        }
    }
}

/// 捕获元信息。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaptureMeta {
    pub package_name: String,
    pub hook_name: String,
    pub timestamp_ms: u64,
    pub os_page_size: u32,
    pub mte_enabled: bool,
    pub return_sentinel: u64,
    pub emu_stack_base: u64,
    pub emu_stack_size: u64,
    pub emu_scs_base: u64,
    pub emu_scs_size: u64,
    pub terminated_reason: CaptureTerminatedReason,
    pub terminated_detail: String,
}

/// ARM64 入口 CPU 全量状态。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaptureCpuState {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub orig_caller_sp: u64,
    pub nzcv: u64,
    pub q: [[u64; 2]; 32],
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub fpcr: u64,
    pub fpsr: u64,
}

/// ARM64 出口 CPU 终态（供桌面 `--verify` bit-exact 校验）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaptureExitState {
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub nzcv: u64,
    pub q: [[u64; 2]; 32],
    pub insn_count: u64,
}

/// 真机进程模块信息。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureModule {
    pub name: String,
    pub base: u64,
    pub end: u64,
    pub rx_ranges: Vec<(u64, u64)>,
    pub is_emulated: bool,
}

/// 单个 canonical 4 KiB 内存页（全零页用 `data.is_empty()` 紧凑表示）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturePage {
    pub canonical_addr: u64,
    pub perms: u8,
    pub is_shadow: bool,
    pub data: Vec<u8>,
}

impl CapturePage {
    pub fn from_array(canonical_addr: u64, perms: u8, is_shadow: bool, bytes: &[u8; 4096]) -> Self {
        let data = if is_all_zero(bytes) {
            Vec::new()
        } else {
            bytes.to_vec()
        };
        Self {
            canonical_addr,
            perms,
            is_shadow,
            data,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.data.is_empty()
    }

    pub fn materialize(&self) -> [u8; RCAP_PAGE_SIZE] {
        let mut out = [0u8; RCAP_PAGE_SIZE];
        if self.data.len() == RCAP_PAGE_SIZE {
            out.copy_from_slice(&self.data);
        }
        out
    }
}

/// 真机 `JNIEnv*` 与 `JNINativeInterface` vtable 槽位映射。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaptureJniMeta {
    pub jni_env_ptr: u64,
    pub art_vtable_ptr: u64,
    pub art_vtable_slots: Vec<(u16, u64)>,
    pub class_name: String,
    pub method_name: String,
    pub method_sig: String,
}

/// 逃逸/SVC 导致的连续字节写回补丁。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureMemPatch {
    pub canonical_addr: u64,
    pub bytes: Vec<u8>,
}

/// 逃逸/SVC 引发的虚拟内存布局变更。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureVmOp {
    Mmap { addr: u64, len: u64, prot: u8 },
    Munmap { addr: u64, len: u64 },
    Mprotect { addr: u64, len: u64, prot: u8 },
    Mremap {
        old_addr: u64,
        old_len: u64,
        new_addr: u64,
        new_len: u64,
    },
}

/// 单次外部 NativeEscape 边界事件载荷。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureNativeEscape {
    pub seq: u64,
    pub insn_count: u64,
    pub caller_pc: u64,
    pub target_pc: u64,
    pub lr: u64,
    pub symbol: Option<String>,
    pub lib_name: Option<String>,
    pub jni_slot: Option<u16>,
    pub args_x: [u64; 9],
    pub args_q: [[u64; 2]; 8],
    pub ret_x: [u64; 9],
    pub ret_q: [[u64; 2]; 8],
    pub ret_nzcv: u64,
    pub mem_writes: Vec<CaptureMemPatch>,
    pub new_pages: Vec<CapturePage>,
    pub nonlocal_return: bool,
}

/// 单次 SVC 系统调用边界事件载荷。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureSvcEvent {
    pub seq: u64,
    pub insn_count: u64,
    pub svc_pc: u64,
    pub nr: u64,
    pub args_x: [u64; 6],
    pub ret_x0: u64,
    pub mem_writes: Vec<CaptureMemPatch>,
    pub vm_ops: Vec<CaptureVmOp>,
    pub new_pages: Vec<CapturePage>,
    pub terminate: bool,
}

/// 有序的外部边界事件（NativeEscape / SVC）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureEvent {
    NativeEscape(Box<CaptureNativeEscape>),
    Svc(Box<CaptureSvcEvent>),
}

impl CaptureEvent {
    pub fn seq(&self) -> u64 {
        match self {
            Self::NativeEscape(e) => e.seq,
            Self::Svc(e) => e.seq,
        }
    }

    pub fn insn_count(&self) -> u64 {
        match self {
            Self::NativeEscape(e) => e.insn_count,
            Self::Svc(e) => e.insn_count,
        }
    }
}

/// 完整真机捕获归档（`.rcap`）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaptureArchive {
    pub meta: CaptureMeta,
    pub entry_cpu: CaptureCpuState,
    pub exit_cpu: Option<CaptureExitState>,
    pub modules: Vec<CaptureModule>,
    pub initial_pages: Vec<CapturePage>,
    pub tbi_aliases: Vec<(u64, u64)>,
    pub jni_meta: Option<CaptureJniMeta>,
    pub events: Vec<CaptureEvent>,
}

/// 面向 CLI / JS / MCP 的轻量摘要信息。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureSummary {
    pub package_name: String,
    pub hook_name: String,
    pub entry_pc: u64,
    pub return_sentinel: u64,
    pub entry_sp: u64,
    pub os_page_size: u32,
    pub mte_enabled: bool,
    pub terminated_reason: CaptureTerminatedReason,
    pub has_exit_state: bool,
    pub exit_x0: Option<u64>,
    pub exit_insn_count: Option<u64>,
    pub module_count: usize,
    pub emulated_modules: Vec<String>,
    pub initial_page_count: usize,
    pub non_zero_page_count: usize,
    pub tbi_alias_count: usize,
    pub has_jni_meta: bool,
    pub jni_vtable_slot_count: usize,
    pub total_events: usize,
    pub escape_count: usize,
    pub jni_escape_count: usize,
    pub svc_count: usize,
    pub total_mem_patches: usize,
}

impl CaptureArchive {
    pub fn summary(&self) -> CaptureSummary {
        let mut escape_count = 0usize;
        let mut jni_escape_count = 0usize;
        let mut svc_count = 0usize;
        let mut total_mem_patches = 0usize;
        for ev in &self.events {
            match ev {
                CaptureEvent::NativeEscape(e) => {
                    escape_count += 1;
                    if e.jni_slot.is_some() {
                        jni_escape_count += 1;
                    }
                    total_mem_patches += e.mem_writes.len();
                }
                CaptureEvent::Svc(e) => {
                    svc_count += 1;
                    total_mem_patches += e.mem_writes.len();
                }
            }
        }
        CaptureSummary {
            package_name: self.meta.package_name.clone(),
            hook_name: self.meta.hook_name.clone(),
            entry_pc: self.entry_cpu.pc,
            return_sentinel: self.meta.return_sentinel,
            entry_sp: self.entry_cpu.sp,
            os_page_size: self.meta.os_page_size,
            mte_enabled: self.meta.mte_enabled,
            terminated_reason: self.meta.terminated_reason,
            has_exit_state: self.exit_cpu.is_some(),
            exit_x0: self.exit_cpu.as_ref().map(|e| e.x[0]),
            exit_insn_count: self.exit_cpu.as_ref().map(|e| e.insn_count),
            module_count: self.modules.len(),
            emulated_modules: self
                .modules
                .iter()
                .filter(|m| m.is_emulated)
                .map(|m| m.name.clone())
                .collect(),
            initial_page_count: self.initial_pages.len(),
            non_zero_page_count: self.initial_pages.iter().filter(|p| !p.is_zero()).count(),
            tbi_alias_count: self.tbi_aliases.len(),
            has_jni_meta: self.jni_meta.is_some(),
            jni_vtable_slot_count: self
                .jni_meta
                .as_ref()
                .map(|j| j.art_vtable_slots.len())
                .unwrap_or(0),
            total_events: self.events.len(),
            escape_count,
            jni_escape_count,
            svc_count,
            total_mem_patches,
        }
    }

    /// 序列化为带 zlib 压缩的 `.rcap` 二进制字节流。
    pub fn encode_bytes(&self) -> Result<Vec<u8>> {
        let mut payload = BinWriter::new();
        self.write_payload(&mut payload)?;
        let raw = payload.into_inner();
        if raw.len() > MAX_RCAP_UNCOMPRESSED_BYTES {
            bail!(
                "RCAP 未压缩体积 {} 超过安全上限 {} 字节",
                raw.len(),
                MAX_RCAP_UNCOMPRESSED_BYTES
            );
        }
        let uncomp_len = u32::try_from(raw.len())
            .map_err(|_| anyhow!("RCAP 未压缩体积超出 u32 上限: {}", raw.len()))?;

        let mut enc = ZlibEncoder::new(Vec::with_capacity(raw.len() / 2), Compression::fast());
        enc.write_all(&raw).context("zlib 压缩 RCAP 载荷失败")?;
        let compressed = enc.finish().context("zlib 结束压缩 RCAP 载荷失败")?;
        let total_len = 24u64.saturating_add(compressed.len() as u64);
        if total_len > MAX_RCAP_FILE_BYTES {
            bail!(
                "RCAP 压缩后体积 {total_len} 超过安全上限 {MAX_RCAP_FILE_BYTES} 字节"
            );
        }

        let mut out = Vec::with_capacity(24 + compressed.len());
        out.extend_from_slice(&RCAP_MAGIC);
        out.extend_from_slice(&RCAP_VERSION.to_le_bytes());
        out.extend_from_slice(&RCAP_FLAG_ZLIB.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
        out.extend_from_slice(
            &u32::try_from(compressed.len())
                .map_err(|_| anyhow!("RCAP 压缩后体积超出 u32"))?
                .to_le_bytes(),
        );
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    /// 从 `.rcap` 二进制字节流解码并校验全部安全边界。
    pub fn decode_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 24 {
            bail!("RCAP 文件过短（{} 字节）", raw.len());
        }
        if (raw.len() as u64) > MAX_RCAP_FILE_BYTES {
            bail!(
                "RCAP 文件体积 {} 超过安全上限 {} 字节",
                raw.len(),
                MAX_RCAP_FILE_BYTES
            );
        }
        if raw[0..8] != RCAP_MAGIC {
            bail!("无效的 RCAP 魔数（期望 RCAP001）");
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != RCAP_VERSION {
            bail!("不支持的 RCAP 版本 v{version}（当前仅支持 v{RCAP_VERSION}）");
        }
        let flags = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        if (flags & !RCAP_FLAG_ZLIB) != 0 {
            bail!("RCAP 包含未知标志位: 0x{flags:08x}");
        }
        let uncomp_len = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let comp_len = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        if uncomp_len > MAX_RCAP_UNCOMPRESSED_BYTES {
            bail!(
                "RCAP 声明解压长度 {uncomp_len} 超过安全上限 {MAX_RCAP_UNCOMPRESSED_BYTES}"
            );
        }
        if raw.len() != 24usize.saturating_add(comp_len) {
            bail!(
                "RCAP 载荷长度不匹配：头部声明 {} 字节，实际剩余 {} 字节",
                comp_len,
                raw.len() - 24
            );
        }
        let body = &raw[24..];
        let decoded_buf: Vec<u8>;
        let payload_slice: &[u8] = if (flags & RCAP_FLAG_ZLIB) != 0 {
            let mut dec = ZlibDecoder::new(body);
            let mut buf = Vec::with_capacity(uncomp_len.min(16 * 1024 * 1024));
            let limit = (uncomp_len as u64).saturating_add(1);
            dec.by_ref()
                .take(limit)
                .read_to_end(&mut buf)
                .context("zlib 解压 RCAP 载荷失败")?;
            if buf.len() != uncomp_len {
                bail!(
                    "RCAP 解压长度不匹配：期望 {uncomp_len} 字节，实际 {} 字节",
                    buf.len()
                );
            }
            decoded_buf = buf;
            &decoded_buf
        } else {
            if body.len() != uncomp_len {
                bail!("RCAP 未压缩载荷长度不匹配");
            }
            body
        };

        let mut reader = BinReader::new(payload_slice);
        let archive = Self::read_payload(&mut reader)?;
        if !reader.is_eof() {
            bail!(
                "RCAP 载荷尾部残留 {} 字节未解析数据",
                reader.remaining()
            );
        }
        Ok(archive)
    }

    pub fn save_file(&self, path: &Path) -> Result<()> {
        let bytes = self.encode_bytes()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("创建目录失败: {}", parent.display()))?;
            }
        }
        fs::write(path, bytes)
            .with_context(|| format!("写入 RCAP 文件失败: {}", path.display()))
    }

    pub fn load_file(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path)
            .with_context(|| format!("读取 RCAP 文件元数据失败: {}", path.display()))?;
        if meta.len() > MAX_RCAP_FILE_BYTES {
            bail!(
                "RCAP 文件 {} 体积 {} 超过上限 {}",
                path.display(),
                meta.len(),
                MAX_RCAP_FILE_BYTES
            );
        }
        let raw = fs::read(path)
            .with_context(|| format!("读取 RCAP 文件失败: {}", path.display()))?;
        Self::decode_bytes(&raw)
    }

    fn write_payload(&self, w: &mut BinWriter) -> Result<()> {
        // 1. Meta
        w.str(&self.meta.package_name)?;
        w.str(&self.meta.hook_name)?;
        w.u64(self.meta.timestamp_ms);
        w.u32(self.meta.os_page_size);
        w.u8(u8::from(self.meta.mte_enabled));
        w.u64(self.meta.return_sentinel);
        w.u64(self.meta.emu_stack_base);
        w.u64(self.meta.emu_stack_size);
        w.u64(self.meta.emu_scs_base);
        w.u64(self.meta.emu_scs_size);
        w.u8(self.meta.terminated_reason as u8);
        w.str(&self.meta.terminated_detail)?;

        // 2. Entry CPU
        for &v in &self.entry_cpu.x {
            w.u64(v);
        }
        w.u64(self.entry_cpu.sp);
        w.u64(self.entry_cpu.pc);
        w.u64(self.entry_cpu.orig_caller_sp);
        w.u64(self.entry_cpu.nzcv);
        for &[lo, hi] in &self.entry_cpu.q {
            w.u64(lo);
            w.u64(hi);
        }
        w.u64(self.entry_cpu.tpidr_el0);
        w.u64(self.entry_cpu.tpidrro_el0);
        w.u64(self.entry_cpu.fpcr);
        w.u64(self.entry_cpu.fpsr);

        // 3. Optional Exit CPU
        if let Some(exit) = &self.exit_cpu {
            w.u8(1);
            for &v in &exit.x {
                w.u64(v);
            }
            w.u64(exit.sp);
            w.u64(exit.pc);
            w.u64(exit.nzcv);
            for &[lo, hi] in &exit.q {
                w.u64(lo);
                w.u64(hi);
            }
            w.u64(exit.insn_count);
        } else {
            w.u8(0);
        }

        // 4. Modules
        w.len_u32(self.modules.len(), MAX_RCAP_MODULES, "modules")?;
        for m in &self.modules {
            w.str(&m.name)?;
            w.u64(m.base);
            w.u64(m.end);
            w.u8(u8::from(m.is_emulated));
            w.len_u32(m.rx_ranges.len(), 1024, "rx_ranges")?;
            for &(s, e) in &m.rx_ranges {
                w.u64(s);
                w.u64(e);
            }
        }

        // 5. Initial Pages
        w.len_u32(self.initial_pages.len(), MAX_RCAP_PAGES, "initial_pages")?;
        for p in &self.initial_pages {
            write_page(w, p)?;
        }

        // 6. TBI Aliases
        w.len_u32(self.tbi_aliases.len(), MAX_RCAP_ALIASES, "tbi_aliases")?;
        for &(tagged, canonical) in &self.tbi_aliases {
            w.u64(tagged);
            w.u64(canonical);
        }

        // 7. Optional JNI Meta
        if let Some(jni) = &self.jni_meta {
            w.u8(1);
            w.u64(jni.jni_env_ptr);
            w.u64(jni.art_vtable_ptr);
            w.str(&jni.class_name)?;
            w.str(&jni.method_name)?;
            w.str(&jni.method_sig)?;
            w.len_u32(jni.art_vtable_slots.len(), 512, "art_vtable_slots")?;
            for &(slot, addr) in &jni.art_vtable_slots {
                w.u16(slot);
                w.u64(addr);
            }
        } else {
            w.u8(0);
        }

        // 8. Boundary Events
        w.len_u32(self.events.len(), MAX_RCAP_EVENTS, "events")?;
        for ev in &self.events {
            match ev {
                CaptureEvent::NativeEscape(e) => {
                    w.u8(1);
                    w.u64(e.seq);
                    w.u64(e.insn_count);
                    w.u64(e.caller_pc);
                    w.u64(e.target_pc);
                    w.u64(e.lr);
                    w.opt_str(e.symbol.as_deref())?;
                    w.opt_str(e.lib_name.as_deref())?;
                    match e.jni_slot {
                        Some(s) => {
                            w.u8(1);
                            w.u16(s);
                        }
                        None => w.u8(0),
                    }
                    for &v in &e.args_x {
                        w.u64(v);
                    }
                    for &[lo, hi] in &e.args_q {
                        w.u64(lo);
                        w.u64(hi);
                    }
                    for &v in &e.ret_x {
                        w.u64(v);
                    }
                    for &[lo, hi] in &e.ret_q {
                        w.u64(lo);
                        w.u64(hi);
                    }
                    w.u64(e.ret_nzcv);
                    write_patches(w, &e.mem_writes)?;
                    w.len_u32(e.new_pages.len(), MAX_RCAP_PAGES, "event.new_pages")?;
                    for p in &e.new_pages {
                        write_page(w, p)?;
                    }
                    w.u8(u8::from(e.nonlocal_return));
                }
                CaptureEvent::Svc(e) => {
                    w.u8(2);
                    w.u64(e.seq);
                    w.u64(e.insn_count);
                    w.u64(e.svc_pc);
                    w.u64(e.nr);
                    for &v in &e.args_x {
                        w.u64(v);
                    }
                    w.u64(e.ret_x0);
                    write_patches(w, &e.mem_writes)?;
                    w.len_u32(e.vm_ops.len(), 1024, "event.vm_ops")?;
                    for op in &e.vm_ops {
                        match *op {
                            CaptureVmOp::Mmap { addr, len, prot } => {
                                w.u8(1);
                                w.u64(addr);
                                w.u64(len);
                                w.u8(prot);
                            }
                            CaptureVmOp::Munmap { addr, len } => {
                                w.u8(2);
                                w.u64(addr);
                                w.u64(len);
                            }
                            CaptureVmOp::Mprotect { addr, len, prot } => {
                                w.u8(3);
                                w.u64(addr);
                                w.u64(len);
                                w.u8(prot);
                            }
                            CaptureVmOp::Mremap {
                                old_addr,
                                old_len,
                                new_addr,
                                new_len,
                            } => {
                                w.u8(4);
                                w.u64(old_addr);
                                w.u64(old_len);
                                w.u64(new_addr);
                                w.u64(new_len);
                            }
                        }
                    }
                    w.len_u32(e.new_pages.len(), MAX_RCAP_PAGES, "event.new_pages")?;
                    for p in &e.new_pages {
                        write_page(w, p)?;
                    }
                    w.u8(u8::from(e.terminate));
                }
            }
        }
        Ok(())
    }

    fn read_payload(r: &mut BinReader<'_>) -> Result<Self> {
        // 1. Meta
        let meta = CaptureMeta {
            package_name: r.str()?,
            hook_name: r.str()?,
            timestamp_ms: r.u64()?,
            os_page_size: r.u32()?,
            mte_enabled: r.bool()?,
            return_sentinel: r.u64()?,
            emu_stack_base: r.u64()?,
            emu_stack_size: r.u64()?,
            emu_scs_base: r.u64()?,
            emu_scs_size: r.u64()?,
            terminated_reason: CaptureTerminatedReason::from_u8(r.u8()?)?,
            terminated_detail: r.str()?,
        };

        // 2. Entry CPU
        let mut entry_cpu = CaptureCpuState::default();
        for slot in &mut entry_cpu.x {
            *slot = r.u64()?;
        }
        entry_cpu.sp = r.u64()?;
        entry_cpu.pc = r.u64()?;
        entry_cpu.orig_caller_sp = r.u64()?;
        entry_cpu.nzcv = r.u64()?;
        for q in &mut entry_cpu.q {
            q[0] = r.u64()?;
            q[1] = r.u64()?;
        }
        entry_cpu.tpidr_el0 = r.u64()?;
        entry_cpu.tpidrro_el0 = r.u64()?;
        entry_cpu.fpcr = r.u64()?;
        entry_cpu.fpsr = r.u64()?;

        // 3. Optional Exit CPU
        let exit_cpu = if r.bool()? {
            let mut ex = CaptureExitState::default();
            for slot in &mut ex.x {
                *slot = r.u64()?;
            }
            ex.sp = r.u64()?;
            ex.pc = r.u64()?;
            ex.nzcv = r.u64()?;
            for q in &mut ex.q {
                q[0] = r.u64()?;
                q[1] = r.u64()?;
            }
            ex.insn_count = r.u64()?;
            Some(ex)
        } else {
            None
        };

        // 4. Modules
        let mod_len = r.len_u32(MAX_RCAP_MODULES, "modules")?;
        let mut modules = Vec::with_capacity(r.safe_cap(mod_len, 25));
        for _ in 0..mod_len {
            let name = r.str()?;
            let base = r.u64()?;
            let end = r.u64()?;
            let is_emulated = r.bool()?;
            let rx_len = r.len_u32(1024, "rx_ranges")?;
            let mut rx_ranges = Vec::with_capacity(r.safe_cap(rx_len, 16));
            for _ in 0..rx_len {
                let s = r.u64()?;
                let e = r.u64()?;
                rx_ranges.push((s, e));
            }
            modules.push(CaptureModule {
                name,
                base,
                end,
                rx_ranges,
                is_emulated,
            });
        }

        // 5. Initial Pages
        let page_len = r.len_u32(MAX_RCAP_PAGES, "initial_pages")?;
        let mut initial_pages = Vec::with_capacity(r.safe_cap(page_len, 11));
        for _ in 0..page_len {
            initial_pages.push(read_page(r)?);
        }

        // 6. TBI Aliases
        let alias_len = r.len_u32(MAX_RCAP_ALIASES, "tbi_aliases")?;
        let mut tbi_aliases = Vec::with_capacity(r.safe_cap(alias_len, 16));
        for _ in 0..alias_len {
            let tagged = r.u64()?;
            let canonical = r.u64()?;
            validate_canonical_page(canonical)?;
            if (tagged & (RCAP_PAGE_SIZE as u64 - 1)) != 0 || untag_tbi(tagged) != canonical {
                bail!(
                    "RCAP TBI 别名非法: tagged=0x{tagged:016x}, canonical=0x{canonical:016x}"
                );
            }
            tbi_aliases.push((tagged, canonical));
        }

        // 7. Optional JNI Meta
        let jni_meta = if r.bool()? {
            let jni_env_ptr = r.u64()?;
            let art_vtable_ptr = r.u64()?;
            let class_name = r.str()?;
            let method_name = r.str()?;
            let method_sig = r.str()?;
            let slot_len = r.len_u32(512, "art_vtable_slots")?;
            let mut art_vtable_slots = Vec::with_capacity(r.safe_cap(slot_len, 10));
            for _ in 0..slot_len {
                let slot = r.u16()?;
                let addr = r.u64()?;
                art_vtable_slots.push((slot, addr));
            }
            Some(CaptureJniMeta {
                jni_env_ptr,
                art_vtable_ptr,
                art_vtable_slots,
                class_name,
                method_name,
                method_sig,
            })
        } else {
            None
        };

        // 8. Boundary Events
        let ev_len = r.len_u32(MAX_RCAP_EVENTS, "events")?;
        let mut events = Vec::with_capacity(r.safe_cap(ev_len, 40));
        let mut prev_seq: Option<u64> = None;
        let mut cumulative_pages: usize = page_len;
        let mut charge_pages = |count: usize, label: &str| -> Result<()> {
            cumulative_pages = cumulative_pages.saturating_add(count);
            if cumulative_pages > MAX_RCAP_PAGES {
                bail!("RCAP 归档累计页预算超限 ({label}): {cumulative_pages} > {MAX_RCAP_PAGES}");
            }
            Ok(())
        };
        for _ in 0..ev_len {
            let tag = r.u8()?;
            let ev = match tag {
                1 => {
                    let seq = r.u64()?;
                    let insn_count = r.u64()?;
                    let caller_pc = r.u64()?;
                    let target_pc = r.u64()?;
                    let lr = r.u64()?;
                    let symbol = r.opt_str()?;
                    let lib_name = r.opt_str()?;
                    let jni_slot = if r.bool()? { Some(r.u16()?) } else { None };
                    let mut args_x = [0u64; 9];
                    for slot in &mut args_x {
                        *slot = r.u64()?;
                    }
                    let mut args_q = [[0u64; 2]; 8];
                    for q in &mut args_q {
                        q[0] = r.u64()?;
                        q[1] = r.u64()?;
                    }
                    let mut ret_x = [0u64; 9];
                    for slot in &mut ret_x {
                        *slot = r.u64()?;
                    }
                    let mut ret_q = [[0u64; 2]; 8];
                    for q in &mut ret_q {
                        q[0] = r.u64()?;
                        q[1] = r.u64()?;
                    }
                    let ret_nzcv = r.u64()?;
                    let mem_writes = read_patches(r)?;
                    let np_len = r.len_u32(MAX_RCAP_PAGES, "event.new_pages")?;
                    charge_pages(np_len, "escape.new_pages")?;
                    let mut new_pages = Vec::with_capacity(r.safe_cap(np_len, 11));
                    for _ in 0..np_len {
                        new_pages.push(read_page(r)?);
                    }
                    let nonlocal_return = r.bool()?;
                    CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                        seq,
                        insn_count,
                        caller_pc,
                        target_pc,
                        lr,
                        symbol,
                        lib_name,
                        jni_slot,
                        args_x,
                        args_q,
                        ret_x,
                        ret_q,
                        ret_nzcv,
                        mem_writes,
                        new_pages,
                        nonlocal_return,
                    }))
                }
                2 => {
                    let seq = r.u64()?;
                    let insn_count = r.u64()?;
                    let svc_pc = r.u64()?;
                    let nr = r.u64()?;
                    let mut args_x = [0u64; 6];
                    for slot in &mut args_x {
                        *slot = r.u64()?;
                    }
                    let ret_x0 = r.u64()?;
                    let mem_writes = read_patches(r)?;
                    let vo_len = r.len_u32(1024, "event.vm_ops")?;
                    let mut vm_ops = Vec::with_capacity(r.safe_cap(vo_len, 17));
                    for _ in 0..vo_len {
                        let op_tag = r.u8()?;
                        let op = match op_tag {
                            1 => {
                                let addr = r.u64()?;
                                let len = r.u64()?;
                                let prot = r.u8()?;
                                validate_vm_range(addr, len, Some(prot))?;
                                if prot != 0 && len > 0 {
                                    let pages =
                                        (len.saturating_add(RCAP_PAGE_SIZE as u64 - 1)
                                            / RCAP_PAGE_SIZE as u64)
                                            as usize;
                                    charge_pages(pages, "svc.vm_op.mmap")?;
                                }
                                CaptureVmOp::Mmap { addr, len, prot }
                            }
                            2 => {
                                let addr = r.u64()?;
                                let len = r.u64()?;
                                validate_vm_range(addr, len, None)?;
                                CaptureVmOp::Munmap { addr, len }
                            }
                            3 => {
                                let addr = r.u64()?;
                                let len = r.u64()?;
                                let prot = r.u8()?;
                                validate_vm_range(addr, len, Some(prot))?;
                                CaptureVmOp::Mprotect { addr, len, prot }
                            }
                            4 => {
                                let old_addr = r.u64()?;
                                let old_len = r.u64()?;
                                let new_addr = r.u64()?;
                                let new_len = r.u64()?;
                                validate_vm_range(old_addr, old_len, None)?;
                                validate_vm_range(new_addr, new_len, None)?;
                                if new_len > 0 {
                                    let pages = (new_len
                                        .saturating_add(RCAP_PAGE_SIZE as u64 - 1)
                                        / RCAP_PAGE_SIZE as u64)
                                        as usize;
                                    charge_pages(pages, "svc.vm_op.mremap")?;
                                }
                                CaptureVmOp::Mremap {
                                    old_addr,
                                    old_len,
                                    new_addr,
                                    new_len,
                                }
                            }
                            other => bail!("未知的 CaptureVmOp tag: {other}"),
                        };
                        vm_ops.push(op);
                    }
                    let np_len = r.len_u32(MAX_RCAP_PAGES, "event.new_pages")?;
                    charge_pages(np_len, "svc.new_pages")?;
                    let mut new_pages = Vec::with_capacity(r.safe_cap(np_len, 11));
                    for _ in 0..np_len {
                        new_pages.push(read_page(r)?);
                    }
                    let terminate = r.bool()?;
                    CaptureEvent::Svc(Box::new(CaptureSvcEvent {
                        seq,
                        insn_count,
                        svc_pc,
                        nr,
                        args_x,
                        ret_x0,
                        mem_writes,
                        vm_ops,
                        new_pages,
                        terminate,
                    }))
                }
                other => bail!("未知的 CaptureEvent tag: {other}"),
            };
            if let Some(p) = prev_seq {
                if ev.seq() <= p {
                    bail!("RCAP 事件 seq 必须严格单调递增: {} <= {}", ev.seq(), p);
                }
            }
            prev_seq = Some(ev.seq());
            events.push(ev);
        }

        Ok(Self {
            meta,
            entry_cpu,
            exit_cpu,
            modules,
            initial_pages,
            tbi_aliases,
            jni_meta,
            events,
        })
    }
}

/// 比较两个 4 KiB 页面快照，将变动字节合并为紧凑 `CaptureMemPatch`（合并 ≤ 8 字节的微小间隔）。
pub fn diff_page_bytes(
    canonical_page: u64,
    before: &[u8; RCAP_PAGE_SIZE],
    after: &[u8; RCAP_PAGE_SIZE],
    out: &mut Vec<CaptureMemPatch>,
) {
    if before == after {
        return;
    }
    let mut i = 0usize;
    while i < RCAP_PAGE_SIZE {
        if before[i] == after[i] {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i + 1;
        let mut scan = end;
        while scan < RCAP_PAGE_SIZE {
            if before[scan] != after[scan] {
                end = scan + 1;
                scan += 1;
            } else if scan - end < 8 {
                scan += 1;
            } else {
                break;
            }
        }
        out.push(CaptureMemPatch {
            canonical_addr: canonical_page.wrapping_add(start as u64),
            bytes: after[start..end].to_vec(),
        });
        i = scan;
    }
}

fn write_page(w: &mut BinWriter, p: &CapturePage) -> Result<()> {
    validate_canonical_page(p.canonical_addr)?;
    if !p.data.is_empty() && p.data.len() != RCAP_PAGE_SIZE {
        bail!(
            "RCAP 页 0x{:016x} 数据长度 {} 非法（必须为 0 或 4096）",
            p.canonical_addr,
            p.data.len()
        );
    }
    w.u64(p.canonical_addr);
    w.u8(p.perms);
    w.u8(u8::from(p.is_shadow));
    if p.data.is_empty() || is_all_zero(&p.data) {
        w.u8(0);
    } else {
        w.u8(1);
        w.raw(&p.data);
    }
    Ok(())
}

fn read_page(r: &mut BinReader<'_>) -> Result<CapturePage> {
    let canonical_addr = r.u64()?;
    validate_canonical_page(canonical_addr)?;
    let perms = r.u8()?;
    if (perms & !(RCAP_PERM_READ | RCAP_PERM_WRITE | RCAP_PERM_EXEC)) != 0 {
        bail!("RCAP 页权限位非法: 0x{perms:02x}");
    }
    let is_shadow = r.bool()?;
    let has_data = r.bool()?;
    let data = if has_data {
        r.raw(RCAP_PAGE_SIZE)?.to_vec()
    } else {
        Vec::new()
    };
    Ok(CapturePage {
        canonical_addr,
        perms,
        is_shadow,
        data,
    })
}

fn validate_vm_range(addr: u64, len: u64, prot: Option<u8>) -> Result<()> {
    if len > MAX_RCAP_VM_OP_LEN {
        bail!("RCAP VmOp 长度超限: 0x{len:x} > 0x{MAX_RCAP_VM_OP_LEN:x}");
    }
    let c = untag_tbi(addr);
    let end = c
        .checked_add(len)
        .ok_or_else(|| anyhow!("RCAP VmOp 区间溢出: addr=0x{addr:x}, len=0x{len:x}"))?;
    if c < RCAP_MIN_VA || end > RCAP_MAX_CANONICAL_VA {
        bail!("RCAP VmOp 区间 [0x{c:x}, 0x{end:x}) 超出合法 canonical 区间");
    }
    if let Some(p) = prot {
        if (p & !0x7) != 0 {
            bail!("RCAP VmOp 非法权限掩码: 0x{p:02x}");
        }
    }
    Ok(())
}

fn write_patches(w: &mut BinWriter, patches: &[CaptureMemPatch]) -> Result<()> {
    w.len_u32(patches.len(), MAX_RCAP_PATCHES_PER_EVENT, "mem_writes")?;
    for patch in patches {
        if patch.bytes.len() > MAX_RCAP_PATCH_BYTES {
            bail!("RCAP 单个内存补丁体积超限: {}", patch.bytes.len());
        }
        let end = patch
            .canonical_addr
            .checked_add(patch.bytes.len() as u64)
            .ok_or_else(|| anyhow!("RCAP 补丁地址溢出: 0x{:016x}", patch.canonical_addr))?;
        if patch.canonical_addr < RCAP_MIN_VA || end > RCAP_MAX_CANONICAL_VA {
            bail!(
                "RCAP 补丁区间 [0x{:016x}, 0x{end:016x}) 超出合法 canonical 区间",
                patch.canonical_addr
            );
        }
        w.u64(patch.canonical_addr);
        w.len_u32(patch.bytes.len(), MAX_RCAP_PATCH_BYTES, "patch.bytes")?;
        w.raw(&patch.bytes);
    }
    Ok(())
}

fn read_patches(r: &mut BinReader<'_>) -> Result<Vec<CaptureMemPatch>> {
    let len = r.len_u32(MAX_RCAP_PATCHES_PER_EVENT, "mem_writes")?;
    let mut out = Vec::with_capacity(r.safe_cap(len, 12));
    for _ in 0..len {
        let canonical_addr = r.u64()?;
        let blen = r.len_u32(MAX_RCAP_PATCH_BYTES, "patch.bytes")?;
        let end = canonical_addr
            .checked_add(blen as u64)
            .ok_or_else(|| anyhow!("RCAP 补丁地址溢出: 0x{canonical_addr:016x}"))?;
        if canonical_addr < RCAP_MIN_VA || end > RCAP_MAX_CANONICAL_VA {
            bail!("RCAP 补丁区间 [0x{canonical_addr:016x}, 0x{end:016x}) 超出合法 canonical 区间");
        }
        let bytes = r.raw(blen)?.to_vec();
        out.push(CaptureMemPatch {
            canonical_addr,
            bytes,
        });
    }
    Ok(out)
}

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(64 * 1024),
        }
    }

    fn into_inner(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn len_u32(&mut self, n: usize, max: usize, label: &str) -> Result<()> {
        if n > max {
            bail!("RCAP 字段 `{label}` 长度 {n} 超过上限 {max}");
        }
        self.u32(u32::try_from(n).map_err(|_| anyhow!("`{label}` 长度超出 u32"))?);
        Ok(())
    }

    fn str(&mut self, s: &str) -> Result<()> {
        self.len_u32(s.len(), MAX_RCAP_STRING_BYTES, "string")?;
        self.raw(s.as_bytes());
        Ok(())
    }

    fn opt_str(&mut self, s: Option<&str>) -> Result<()> {
        match s {
            Some(v) => {
                self.u8(1);
                self.str(v)
            }
            None => {
                self.u8(0);
                Ok(())
            }
        }
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn safe_cap(&self, declared: usize, min_elem_bytes: usize) -> usize {
        let max_by_rem = self.remaining() / min_elem_bytes.max(1);
        declared.min(max_by_rem).min(4096)
    }

    fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }

    fn raw(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("RCAP 偏移溢出"))?;
        if end > self.data.len() {
            bail!("RCAP 数据截断：需要 {n} 字节，仅剩 {} 字节", self.remaining());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.raw(1)?[0])
    }

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => bail!("RCAP 非法布尔字节: {v}"),
        }
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.raw(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.raw(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.raw(8)?.try_into().unwrap()))
    }

    fn len_u32(&mut self, max: usize, label: &str) -> Result<usize> {
        let n = self.u32()? as usize;
        if n > max {
            bail!("RCAP 字段 `{label}` 长度 {n} 超过安全上限 {max}");
        }
        Ok(n)
    }

    fn str(&mut self) -> Result<String> {
        let n = self.len_u32(MAX_RCAP_STRING_BYTES, "string")?;
        let bytes = self.raw(n)?;
        String::from_utf8(bytes.to_vec()).context("RCAP UTF-8 字符串解码失败")
    }

    fn opt_str(&mut self) -> Result<Option<String>> {
        if self.bool()? {
            Ok(Some(self.str()?))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcap_roundtrip_and_diff_page_bytes() {
        let mut p1 = [0u8; RCAP_PAGE_SIZE];
        p1[0..4].copy_from_slice(&[0x1f, 0x20, 0x03, 0xd5]);
        let p2 = [0u8; RCAP_PAGE_SIZE];

        let mut after = p1;
        after[16] = 0xAA;
        after[19] = 0xBB; // gap <= 8 merged
        after[100] = 0xCC; // separate patch
        let mut patches = Vec::new();
        diff_page_bytes(0x0000_007a_1000_0000, &p1, &after, &mut patches);
        assert_eq!(patches.len(), 2);
        assert_eq!(patches[0].canonical_addr, 0x0000_007a_1000_0010);
        assert_eq!(patches[0].bytes, vec![0xAA, 0, 0, 0xBB]);
        assert_eq!(patches[1].canonical_addr, 0x0000_007a_1000_0064);
        assert_eq!(patches[1].bytes, vec![0xCC]);

        let archive = CaptureArchive {
            meta: CaptureMeta {
                package_name: "com.example.demo".into(),
                hook_name: "sign_func".into(),
                timestamp_ms: 1_770_000_000_000,
                os_page_size: 16384,
                mte_enabled: true,
                return_sentinel: 0x0000_007f_9999_0000,
                emu_stack_base: 0x0000_007f_8000_0000,
                emu_stack_size: 256 * 1024,
                emu_scs_base: 0x0000_007f_8008_0000,
                emu_scs_size: 16 * 1024,
                terminated_reason: CaptureTerminatedReason::NormalReturn,
                terminated_detail: String::new(),
            },
            entry_cpu: CaptureCpuState {
                x: [7; 31],
                sp: 0x0000_007f_8003_ff00,
                pc: 0x0000_007a_0001_0000,
                orig_caller_sp: 0x0000_007f_f000_0100,
                nzcv: 0x6000_0000,
                q: [[1, 2]; 32],
                tpidr_el0: 0x0000_007a_9000_0000,
                tpidrro_el0: 0,
                fpcr: 0,
                fpsr: 0,
            },
            exit_cpu: Some(CaptureExitState {
                x: [42; 31],
                sp: 0x0000_007f_8003_ff00,
                pc: 0x0000_007f_9999_0000,
                nzcv: 0,
                q: [[3, 4]; 32],
                insn_count: 123,
            }),
            modules: vec![CaptureModule {
                name: "libdemo.so".into(),
                base: 0x0000_007a_0000_0000,
                end: 0x0000_007a_0010_0000,
                rx_ranges: vec![(0x0000_007a_0001_0000, 0x0000_007a_0005_0000)],
                is_emulated: true,
            }],
            initial_pages: vec![
                CapturePage::from_array(0x0000_007a_0001_0000, RCAP_PERM_READ | RCAP_PERM_EXEC, true, &p1),
                CapturePage::from_array(0x0000_007a_1000_0000, RCAP_PERM_READ | RCAP_PERM_WRITE, false, &p2),
            ],
            tbi_aliases: vec![(0xb400_007a_1000_0000, 0x0000_007a_1000_0000)],
            jni_meta: Some(CaptureJniMeta {
                jni_env_ptr: 0xb400_007a_2000_0000,
                art_vtable_ptr: 0x0000_007b_0000_1000,
                art_vtable_slots: vec![(169, 0x0000_007b_0010_0000), (184, 0x0000_007b_0010_0100)],
                class_name: "com/example/Native".into(),
                method_name: "sign".into(),
                method_sig: "([B)[B".into(),
            }),
            events: vec![
                CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                    seq: 0,
                    insn_count: 12,
                    caller_pc: 0x0000_007a_0001_0040,
                    target_pc: 0x0000_007b_0010_0100,
                    lr: 0x0000_007a_0001_0044,
                    symbol: Some("GetByteArrayElements".into()),
                    lib_name: Some("libart.so".into()),
                    jni_slot: Some(184),
                    args_x: [1, 2, 3, 4, 5, 6, 7, 8, 9],
                    args_q: [[0; 2]; 8],
                    ret_x: [0xb400_007a_1000_0000, 0, 0, 0, 0, 0, 0, 0, 0],
                    ret_q: [[0; 2]; 8],
                    ret_nzcv: 0,
                    mem_writes: patches,
                    new_pages: Vec::new(),
                    nonlocal_return: false,
                })),
                CaptureEvent::Svc(Box::new(CaptureSvcEvent {
                    seq: 1,
                    insn_count: 50,
                    svc_pc: 0x0000_007a_0001_0080,
                    nr: 278,
                    args_x: [0x0000_007a_1000_0000, 16, 0, 0, 0, 0],
                    ret_x0: 16,
                    mem_writes: vec![CaptureMemPatch {
                        canonical_addr: 0x0000_007a_1000_0000,
                        bytes: vec![0xde, 0xad, 0xbe, 0xef],
                    }],
                    vm_ops: vec![CaptureVmOp::Mprotect {
                        addr: 0x0000_007a_1000_0000,
                        len: 4096,
                        prot: RCAP_PERM_READ | RCAP_PERM_WRITE,
                    }],
                    new_pages: Vec::new(),
                    terminate: false,
                })),
            ],
        };

        let encoded = archive.encode_bytes().unwrap();
        let decoded = CaptureArchive::decode_bytes(&encoded).unwrap();
        assert_eq!(archive, decoded);
        let s = decoded.summary();
        assert_eq!(s.initial_page_count, 2);
        assert_eq!(s.non_zero_page_count, 1);
        assert_eq!(s.jni_escape_count, 1);
        assert_eq!(s.svc_count, 1);

        // 损坏魔数与非 canonical 页地址拒绝
        let mut bad = encoded.clone();
        bad[0] = b'X';
        assert!(CaptureArchive::decode_bytes(&bad).is_err());

        let mut bad_page = archive.clone();
        bad_page.initial_pages[0].canonical_addr = 0xb400_007a_0001_0000;
        assert!(bad_page.encode_bytes().is_err());
    }
}
