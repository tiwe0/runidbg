//! 桌面端 `.rcap` 真机快照回放与 What-If 改参重跑引擎。
//!
//! 同时支持两种运行范式：
//! 1. **`Deterministic`（1:1 免补环境确定性回放）**：严格按序回放真机录制的 `NativeEscape` 与 `SVC`，
//!    自动维护 Canonical + TBI 共享物理页、支持 `--verify` 全寄存器 bit-exact 校验、全量 `.rtrace` 生成与 `.rtape` 转换。
//! 2. **`Hybrid` / `WhatIf`（改参可控重跑）**：基于 `EscapePolicy` 将 `libc`/`libz` 自动路由到桌面 HLE，
//!    将桌面新建或用户绑定的 JNI 句柄路由到桌面 `JniVm`，而将未改动的不透明 ART 句柄与陌生外部调用自动回退到真机录播值，
//!    并支持毫秒级 `reset_capture()` 复用同一真机热现场进行高频改参重算。

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use unicorn_engine::unicorn_const::{HookType, MemType, Prot};
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{BackendWithData, CpuBackend};
use crate::capture::{
    align_down_4k, untag_tbi, CaptureArchive, CaptureEvent, CaptureExitState, CaptureMemPatch,
    CaptureNativeEscape, CapturePage, CaptureSvcEvent, CaptureVmOp, MAX_RCAP_PAGES,
    MAX_RCAP_VM_OP_LEN, RCAP_MAX_CANONICAL_VA, RCAP_MIN_VA, RCAP_PAGE_SIZE, RCAP_PERM_EXEC,
    RCAP_PERM_READ, RCAP_PERM_WRITE,
};
use crate::cpu::RET_MAGIC_ADDR;
use crate::emulator::{EmuState, SyscallInterceptor};
use crate::jni::types::JObjectRef;
use crate::loader::trampoline::{HleBuiltin, TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
use crate::jni::env::{JNI_TRAMPOLINE_BASE, JNI_TRAMPOLINE_SIZE};
use crate::tracer::TraceLevel;

const GPR_REGS: [RegisterARM64; 31] = [
    RegisterARM64::X0,
    RegisterARM64::X1,
    RegisterARM64::X2,
    RegisterARM64::X3,
    RegisterARM64::X4,
    RegisterARM64::X5,
    RegisterARM64::X6,
    RegisterARM64::X7,
    RegisterARM64::X8,
    RegisterARM64::X9,
    RegisterARM64::X10,
    RegisterARM64::X11,
    RegisterARM64::X12,
    RegisterARM64::X13,
    RegisterARM64::X14,
    RegisterARM64::X15,
    RegisterARM64::X16,
    RegisterARM64::X17,
    RegisterARM64::X18,
    RegisterARM64::X19,
    RegisterARM64::X20,
    RegisterARM64::X21,
    RegisterARM64::X22,
    RegisterARM64::X23,
    RegisterARM64::X24,
    RegisterARM64::X25,
    RegisterARM64::X26,
    RegisterARM64::X27,
    RegisterARM64::X28,
    RegisterARM64::X29,
    RegisterARM64::X30,
];

const Q_REGS: [RegisterARM64; 32] = [
    RegisterARM64::Q0,
    RegisterARM64::Q1,
    RegisterARM64::Q2,
    RegisterARM64::Q3,
    RegisterARM64::Q4,
    RegisterARM64::Q5,
    RegisterARM64::Q6,
    RegisterARM64::Q7,
    RegisterARM64::Q8,
    RegisterARM64::Q9,
    RegisterARM64::Q10,
    RegisterARM64::Q11,
    RegisterARM64::Q12,
    RegisterARM64::Q13,
    RegisterARM64::Q14,
    RegisterARM64::Q15,
    RegisterARM64::Q16,
    RegisterARM64::Q17,
    RegisterARM64::Q18,
    RegisterARM64::Q19,
    RegisterARM64::Q20,
    RegisterARM64::Q21,
    RegisterARM64::Q22,
    RegisterARM64::Q23,
    RegisterARM64::Q24,
    RegisterARM64::Q25,
    RegisterARM64::Q26,
    RegisterARM64::Q27,
    RegisterARM64::Q28,
    RegisterARM64::Q29,
    RegisterARM64::Q30,
    RegisterARM64::Q31,
];

/// 真机捕获回放模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptureReplayMode {
    /// 严格 1:1 确定性回放：全部外部逃逸与 SVC 均按录制序列回放
    #[default]
    Deterministic,
    /// 混合改参重跑（What-If 默认预设）：libc/zlib 走桌面 HLE，JNI 按句柄归属自动分流，陌生外部调用回退录播
    Hybrid,
    /// 与 `Hybrid` 等价的语义别名
    WhatIf,
}

impl CaptureReplayMode {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deterministic" | "det" | "replay" | "1:1" => Ok(Self::Deterministic),
            "hybrid" => Ok(Self::Hybrid),
            "whatif" | "what-if" | "what_if" | "live" => Ok(Self::WhatIf),
            other => bail!("无效的回放模式 `{other}`（支持 deterministic / hybrid / whatif）"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::Hybrid => "hybrid",
            Self::WhatIf => "whatif",
        }
    }

    #[inline]
    pub fn is_deterministic(self) -> bool {
        matches!(self, Self::Deterministic)
    }
}

/// 单个外部调用类别的路由策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeRoute {
    /// 回放真机录制结果与内存补丁
    Replay,
    /// 路由至桌面原生 Rust HLE（`libc`/`libz`）
    Hle,
    /// 始终路由至桌面 `JniVm`
    JniVm,
    /// 按句柄归属自动分流（桌面新建/用户绑定/已 Hook 走 `JniVm`，未改动原 ART 句柄回退录播）
    HybridJni,
    /// 路由至桌面 `VirtualFs` / `dispatch_syscall`
    Vfs,
}

impl EscapeRoute {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "replay" | "recorded" => Ok(Self::Replay),
            "hle" => Ok(Self::Hle),
            "vm" | "jnivm" | "jni_vm" | "jni" => Ok(Self::JniVm),
            "hybrid" | "hybrid_jni" | "hybrid-jni" | "auto" => Ok(Self::HybridJni),
            "vfs" | "live" | "desktop" => Ok(Self::Vfs),
            other => bail!("无效的 EscapeRoute `{other}`（支持 replay / hle / vm / hybrid / vfs）"),
        }
    }
}

/// 细粒度外部逃逸与系统调用路由表。
#[derive(Debug, Clone)]
pub struct EscapePolicy {
    pub libc: EscapeRoute,
    pub zlib: EscapeRoute,
    pub jni: EscapeRoute,
    pub svc: EscapeRoute,
    pub default_external: EscapeRoute,
    pub symbol_overrides: HashMap<String, EscapeRoute>,
}

impl EscapePolicy {
    pub fn deterministic() -> Self {
        Self {
            libc: EscapeRoute::Replay,
            zlib: EscapeRoute::Replay,
            jni: EscapeRoute::Replay,
            svc: EscapeRoute::Replay,
            default_external: EscapeRoute::Replay,
            symbol_overrides: HashMap::new(),
        }
    }

    pub fn hybrid() -> Self {
        Self {
            libc: EscapeRoute::Hle,
            zlib: EscapeRoute::Hle,
            jni: EscapeRoute::HybridJni,
            svc: EscapeRoute::Vfs,
            default_external: EscapeRoute::Replay,
            symbol_overrides: HashMap::new(),
        }
    }

    pub fn for_mode(mode: CaptureReplayMode) -> Self {
        match mode {
            CaptureReplayMode::Deterministic => Self::deterministic(),
            CaptureReplayMode::Hybrid | CaptureReplayMode::WhatIf => Self::hybrid(),
        }
    }
}

/// 加载 `.rcap` 的选项。
#[derive(Debug, Clone, Default)]
pub struct CaptureLoadOptions {
    pub mode: CaptureReplayMode,
    pub policy: Option<EscapePolicy>,
    pub package_name: Option<String>,
}

/// 执行捕获现场恢复的选项。
#[derive(Debug, Clone, Default)]
pub struct CaptureResumeOptions {
    pub max_instructions: usize,
    pub verify_exit: bool,
}

/// 单次重放/重跑统计信息。
#[derive(Debug, Clone, Default)]
pub struct CaptureReplayStats {
    pub total_insns: u64,
    pub replayed_escapes: u64,
    pub hle_escapes: u64,
    pub jni_vm_escapes: u64,
    pub jni_fallback_escapes: u64,
    pub svc_replayed: u64,
    pub svc_vfs: u64,
    pub tbi_aliases_mapped: u64,
    pub divergences: Vec<String>,
}

/// 与真机出口态比对的校验结果。
#[derive(Debug, Clone)]
pub struct CaptureVerifyReport {
    pub matched: bool,
    pub mismatches: Vec<String>,
}

/// `resume_captured` 执行结果。
#[derive(Debug, Clone)]
pub struct CaptureResumeResult {
    pub x0: u64,
    pub pc: u64,
    pub sp: u64,
    pub nzcv: u64,
    pub stats: CaptureReplayStats,
    pub verify: Option<CaptureVerifyReport>,
}

#[inline]
pub(crate) fn rcap_perms_to_prot(perms: u8) -> Prot {
    let mut p = Prot::NONE;
    if (perms & RCAP_PERM_READ) != 0 {
        p |= Prot::READ;
    }
    if (perms & RCAP_PERM_WRITE) != 0 {
        p |= Prot::WRITE;
    }
    if (perms & RCAP_PERM_EXEC) != 0 {
        p |= Prot::EXEC;
    }
    if p == Prot::NONE {
        Prot::READ
    } else {
        p
    }
}

/// 4 KiB 裸指针固定页缓冲：专为 `uc.mem_map_ptr` 共享映射设计，避免 `Box<[u8; 4096]>` 的 `noalias` 别名 UB。
pub(crate) struct OwnedPage {
    ptr: NonNull<u8>,
}

// SAFETY: OwnedPage 独占 4 KiB 堆分配所有权，无内部可变共享状态，可安全跨线程转移。
unsafe impl Send for OwnedPage {}

impl OwnedPage {
    fn layout() -> Layout {
        Layout::from_size_align(RCAP_PAGE_SIZE, RCAP_PAGE_SIZE)
            .expect("valid 4KiB page layout")
    }

    pub(crate) fn new_zeroed() -> Self {
        let layout = Self::layout();
        // SAFETY: layout 大小非零且对齐合法
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { ptr }
    }

    #[inline]
    pub(crate) fn as_void_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr() as *mut c_void
    }

    #[inline]
    pub(crate) fn fill_zero(&self) {
        // SAFETY: 独占有效 4 KiB 页，通过裸指针写入避免制造 &mut 别名
        unsafe {
            std::ptr::write_bytes(self.ptr.as_ptr(), 0, RCAP_PAGE_SIZE);
        }
    }

    #[inline]
    pub(crate) fn write_at(&self, offset: usize, src: &[u8]) {
        debug_assert!(offset.saturating_add(src.len()) <= RCAP_PAGE_SIZE);
        // SAFETY: 已校验不越界且 src 位于独立缓冲
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(offset), src.len());
        }
    }
}

impl Drop for OwnedPage {
    fn drop(&mut self) {
        // SAFETY: 与 alloc_zeroed 使用完全相同的 Layout
        unsafe {
            dealloc(self.ptr.as_ptr(), Self::layout());
        }
    }
}

#[inline]
fn align_up_4k(addr: u64) -> u64 {
    addr.saturating_add((RCAP_PAGE_SIZE as u64) - 1) & !((RCAP_PAGE_SIZE as u64) - 1)
}

/// 桌面 JS `emu.hook.replace(externalPc, fn)` 针对未映射外部捕获 PC 注册的回调。
pub(crate) type ExternalReplaceCallback = Rc<dyn Fn(&mut Unicorn<'static, EmuState>, u64)>;

/// 挂接在 `EmuState` 上的真机捕获桌面回放状态。
pub struct CaptureReplayState {
    pub archive: Arc<CaptureArchive>,
    pub mode: CaptureReplayMode,
    pub policy: EscapePolicy,
    /// Canonical 4 KiB 固定后备缓冲（通过 `uc.mem_map_ptr` 映射给 Unicorn，TBI 别名共享同一裸指针）
    backing_pages: HashMap<u64, OwnedPage>,
    /// 每个 canonical 页的当前权限
    page_perms: HashMap<u64, Prot>,
    /// 入口快照页的初始集合（`reset_capture` 原地覆写，不卸重映射）
    initial_page_addrs: HashSet<u64>,
    /// 为兼容 `.rcap -> .rtape` 栈增长而在加载时预映射的全零 `emu_stack` 页集合
    premapped_stack_pages: Vec<u64>,
    /// 运行期动态追加映射的页集合（`reset_capture` 时安全 unmap 后移除）
    dynamic_page_addrs: HashSet<u64>,
    /// 已映射的 TBI 顶字节标签页别名集合
    mapped_tbi_aliases: HashSet<u64>,
    /// 针对外部捕获 PC 注册的 `emu.hook.replace` 回调（按 `untag_tbi(pc)` 索引，带 `hook_id` 防止旧句柄误删新注册）
    external_replace_hooks: HashMap<u64, (usize, ExternalReplaceCallback)>,
    /// 真机 `JNINativeInterface` 函数指针 -> JNI 槽位号 (0..=232)
    vtable_fn_to_slot: HashMap<u64, u16>,
    /// 外部目标 PC -> `(symbol, lib_name)` 索引
    target_pc_to_symbol: HashMap<u64, (Option<String>, Option<String>)>,
    /// `Deterministic` 模式下的严格顺序事件游标
    event_cursor: usize,
    /// `Hybrid`/`WhatIf` 模式下按 `target_pc` 归类的逃逸事件索引及消费位置
    escape_indices_by_target: HashMap<u64, Vec<usize>>,
    target_next_pos: HashMap<u64, usize>,
    /// `Hybrid`/`WhatIf` 模式下按 `nr` 归类的 SVC 事件索引及消费位置
    svc_indices_by_nr: HashMap<u64, Vec<usize>>,
    svc_next_pos: HashMap<u64, usize>,
    /// 缺页回调记录的待处理外部逃逸 PC（严禁在 Unicorn C 回调里递归执行）
    pub(crate) pending_external_pc: Option<u64>,
    /// `MEM_PROT` / 权限升级后需跳出 Unicorn `cputlb.c` 并在新 TLB 下重试当前指令（0=无, 1=取指重试, 2=数据访存重试）
    pub(crate) pending_prot_retry: u8,
    pub(crate) pending_fatal: Option<String>,
    pub stats: CaptureReplayStats,
}

impl CaptureReplayState {
    pub fn new(archive: Arc<CaptureArchive>, mode: CaptureReplayMode, policy: EscapePolicy) -> Self {
        let mut vtable_fn_to_slot = HashMap::new();
        if let Some(ref jm) = archive.jni_meta {
            for &(slot, addr) in &jm.art_vtable_slots {
                vtable_fn_to_slot.entry(untag_tbi(addr)).or_insert(slot);
            }
        }
        let mut target_pc_to_symbol = HashMap::new();
        let mut escape_indices_by_target: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut svc_indices_by_nr: HashMap<u64, Vec<usize>> = HashMap::new();
        for (idx, ev) in archive.events.iter().enumerate() {
            match ev {
                CaptureEvent::NativeEscape(e) => {
                    let tpc = untag_tbi(e.target_pc);
                    if let Some(slot) = e.jni_slot {
                        vtable_fn_to_slot.entry(tpc).or_insert(slot);
                    }
                    target_pc_to_symbol
                        .entry(tpc)
                        .or_insert_with(|| (e.symbol.clone(), e.lib_name.clone()));
                    escape_indices_by_target.entry(tpc).or_default().push(idx);
                }
                CaptureEvent::Svc(e) => {
                    svc_indices_by_nr.entry(e.nr).or_default().push(idx);
                }
            }
        }
        Self {
            archive,
            mode,
            policy,
            backing_pages: HashMap::new(),
            page_perms: HashMap::new(),
            initial_page_addrs: HashSet::new(),
            premapped_stack_pages: Vec::new(),
            dynamic_page_addrs: HashSet::new(),
            mapped_tbi_aliases: HashSet::new(),
            external_replace_hooks: HashMap::new(),
            vtable_fn_to_slot,
            target_pc_to_symbol,
            event_cursor: 0,
            escape_indices_by_target,
            target_next_pos: HashMap::new(),
            svc_indices_by_nr,
            svc_next_pos: HashMap::new(),
            pending_external_pc: None,
            pending_prot_retry: 0,
            pending_fatal: None,
            stats: CaptureReplayStats::default(),
        }
    }

    #[cfg(feature = "js")]
    pub(crate) fn set_external_replace_hook(
        &mut self,
        addr: u64,
        hook_id: usize,
        cb: ExternalReplaceCallback,
    ) {
        self.external_replace_hooks
            .insert(untag_tbi(addr), (hook_id, cb));
    }

    #[cfg(feature = "js")]
    pub(crate) fn remove_external_replace_hook(&mut self, addr: u64, hook_id: usize) -> bool {
        let key = untag_tbi(addr);
        if self
            .external_replace_hooks
            .get(&key)
            .is_some_and(|(id, _)| *id == hook_id)
        {
            self.external_replace_hooks.remove(&key);
            true
        } else {
            false
        }
    }

    pub fn is_emulated_code_addr(&self, canonical_addr: u64) -> bool {
        if (TRAMPOLINE_BASE..TRAMPOLINE_BASE + TRAMPOLINE_SIZE).contains(&canonical_addr)
            || (JNI_TRAMPOLINE_BASE..JNI_TRAMPOLINE_BASE + JNI_TRAMPOLINE_SIZE)
                .contains(&canonical_addr)
        {
            return true;
        }
        for m in &self.archive.modules {
            if !m.is_emulated {
                continue;
            }
            if !m.rx_ranges.is_empty() {
                if m.rx_ranges
                    .iter()
                    .any(|&(s, e)| canonical_addr >= s && canonical_addr < e)
                {
                    return true;
                }
            } else if canonical_addr >= m.base && canonical_addr < m.end {
                return true;
            }
        }
        // 兼容未提供 rx_ranges 的合成单测：只要该页在初始快照中带 EXEC 权限即视为被模拟代码
        let page = align_down_4k(canonical_addr);
        self.page_perms
            .get(&page)
            .is_some_and(|p| (*p & Prot::EXEC) != Prot::NONE)
    }

    /// 首次将所有初始 4 KiB 页通过 `mem_map_ptr` 映射进 Unicorn，并同步映射已观测 TBI 别名。
    pub(crate) fn map_initial_pages(uc: &mut Unicorn<'static, EmuState>) -> Result<()> {
        let archive = Arc::clone(
            &uc.get_data()
                .capture_replay
                .as_ref()
                .ok_or_else(|| anyhow!("capture_replay 未初始化"))?
                .archive,
        );

        for page in &archive.initial_pages {
            let canonical = page.canonical_addr;
            let prot = rcap_perms_to_prot(page.perms);
            let owned = OwnedPage::new_zeroed();
            if page.data.len() == RCAP_PAGE_SIZE {
                owned.write_at(0, &page.data);
            }
            let host_ptr = owned.as_void_ptr();
            // SAFETY: owned 随后立刻存入 backing_pages，生命周期覆盖整个 Unicorn 映射期
            unsafe {
                uc.mem_map_ptr(canonical, RCAP_PAGE_SIZE as u64, prot, host_ptr)
                    .map_err(|e| {
                        anyhow!(
                            "映射捕获页 0x{canonical:016x} ({prot:?}) 失败（可能与桌面合成区冲突）: {e:?}"
                        )
                    })?;
            }
            let state = uc.get_data_mut();
            let label = state
                .capture_replay
                .as_ref()
                .and_then(|c| {
                    c.archive
                        .modules
                        .iter()
                        .find(|m| canonical >= m.base && canonical < m.end)
                        .map(|m| m.name.clone())
                })
                .unwrap_or_else(|| "[capture]".to_string());
            state.mem.record_external_mapped_page(canonical, prot, label);
            let cap = state.capture_replay.as_mut().unwrap();
            cap.backing_pages.insert(canonical, owned);
            cap.page_perms.insert(canonical, prot);
            cap.initial_page_addrs.insert(canonical);
        }

        // 预映射真机模拟栈 `[emu_stack_base, emu_stack_base + emu_stack_size)` 中尚未映射的全零页，
        // 避免 `.rcap -> .rtape` 在 Keyframe 0 缺失低水位栈页导致 TimeTravelPlayer 栈增长崩溃
        const MAX_PREMAP_STACK_BYTES: u64 = 4 * 1024 * 1024;
        let stack_base = untag_tbi(archive.meta.emu_stack_base);
        let stack_size = archive.meta.emu_stack_size;
        if stack_base >= RCAP_MIN_VA
            && (stack_base & (RCAP_PAGE_SIZE as u64 - 1)) == 0
            && stack_size > 0
            && stack_size <= MAX_PREMAP_STACK_BYTES
        {
            let stack_end = align_up_4k(stack_base.saturating_add(stack_size))
                .min(RCAP_MAX_CANONICAL_VA);
            let mut sp_page = stack_base;
            while sp_page < stack_end {
                let already = uc.get_data().mem.is_page_mapped(sp_page);
                if !already {
                    let owned = OwnedPage::new_zeroed();
                    let host_ptr = owned.as_void_ptr();
                    let prot = Prot::READ | Prot::WRITE;
                    if unsafe { uc.mem_map_ptr(sp_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }
                        .is_ok()
                    {
                        let state = uc.get_data_mut();
                        state
                            .mem
                            .record_external_mapped_page(sp_page, prot, "[capture:stack]");
                        let cap = state.capture_replay.as_mut().unwrap();
                        cap.backing_pages.insert(sp_page, owned);
                        cap.page_perms.insert(sp_page, prot);
                        cap.initial_page_addrs.insert(sp_page);
                        cap.premapped_stack_pages.push(sp_page);
                    }
                }
                sp_page = sp_page.saturating_add(RCAP_PAGE_SIZE as u64);
            }
        }

        // 预先映射真机观测到的 TBI 顶字节标签别名（与 canonical 共享同一 OwnedPage）
        for &(tagged_page, canonical) in &archive.tbi_aliases {
            if tagged_page == canonical {
                continue;
            }
            let alias_info = {
                let cap = uc.get_data_mut().capture_replay.as_mut().unwrap();
                if cap.mapped_tbi_aliases.contains(&tagged_page) {
                    None
                } else if let Some(buf) = cap.backing_pages.get(&canonical) {
                    let prot = cap.page_perms.get(&canonical).copied().unwrap_or(Prot::READ);
                    Some((buf.as_void_ptr(), prot))
                } else {
                    None
                }
            };
            if let Some((host_ptr, prot)) = alias_info {
                // SAFETY: host_ptr 来自 backing_pages[canonical]
                if unsafe { uc.mem_map_ptr(tagged_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }
                    .is_ok()
                {
                    let cap = uc.get_data_mut().capture_replay.as_mut().unwrap();
                    cap.mapped_tbi_aliases.insert(tagged_page);
                    cap.stats.tbi_aliases_mapped += 1;
                }
            }
        }
        Ok(())
    }

    /// 刷清 canonical 页及所有关联 TBI 别名页的 Unicorn JIT TB 缓存。
    pub(crate) fn flush_page_tb_with_aliases<'a>(
        uc: &mut Unicorn<'a, EmuState>,
        canonical_page: u64,
    ) {
        let canonical_page = align_down_4k(untag_tbi(canonical_page));
        let _ = uc.ctl_remove_cache(
            canonical_page,
            canonical_page.saturating_add(RCAP_PAGE_SIZE as u64),
        );
        let aliases: Vec<u64> = uc
            .get_data()
            .capture_replay
            .as_ref()
            .map(|c| {
                c.mapped_tbi_aliases
                    .iter()
                    .copied()
                    .filter(|&a| align_down_4k(untag_tbi(a)) == canonical_page)
                    .collect()
            })
            .unwrap_or_default();
        for a in aliases {
            let _ = uc.ctl_remove_cache(a, a.saturating_add(RCAP_PAGE_SIZE as u64));
        }
    }

    /// 同步更新 canonical 页、全部关联 TBI 别名页、`page_perms` 与 `MemoryManager` VMA 权限，
    /// 并在旧权限或新权限含 `EXEC` 时联动刷清 TB 缓存（兼容 W^X JIT 权限切换）。
    pub(crate) fn sync_page_perms<'a>(
        uc: &mut Unicorn<'a, EmuState>,
        canonical_page: u64,
        prot: Prot,
    ) {
        let old_prot = uc
            .get_data()
            .capture_replay
            .as_ref()
            .and_then(|c| c.page_perms.get(&canonical_page).copied())
            .unwrap_or(Prot::NONE);
        let _ = uc.mem_protect(canonical_page, RCAP_PAGE_SIZE as u64, prot);
        let matching_aliases: Vec<u64> = uc
            .get_data()
            .capture_replay
            .as_ref()
            .map(|c| {
                c.mapped_tbi_aliases
                    .iter()
                    .copied()
                    .filter(|&a| align_down_4k(untag_tbi(a)) == canonical_page)
                    .collect()
            })
            .unwrap_or_default();
        for alias in matching_aliases {
            let _ = uc.mem_protect(alias, RCAP_PAGE_SIZE as u64, prot);
        }
        // 刷清 Unicorn softmmu TLB，避免 `uc_mem_protect` 解除 readonly 后 `cputlb.c` 命中陈旧 `TLB_DISCARD_WRITE` 静默丢弃写操作
        let _ = uc.ctl_flush_tlb();
        let state = uc.get_data_mut();
        state.mem.update_vma_page_perms(canonical_page, prot);
        if let Some(cap) = state.capture_replay.as_mut() {
            cap.page_perms.insert(canonical_page, prot);
        }
        if ((old_prot | prot) & Prot::EXEC) != Prot::NONE {
            Self::flush_page_tb_with_aliases(uc, canonical_page);
        }
    }

    /// 毫秒级重置到捕获入口现场（原地覆写后备 4KB 页、卸载动态新增页、刷清 TB 缓存、复位游标与 CPU 寄存器）。
    pub(crate) fn reset_to_entry(uc: &mut Unicorn<'static, EmuState>) -> Result<()> {
        // 1. 先 unmap 所有动态页与孤立 TBI 别名，避免 drop dynamic OwnedPage 时悬垂映射
        let (dyn_pages, aliases_to_drop) = {
            let state = uc.get_data_mut();
            let mapped_check = |canon: u64| state.mem.is_page_mapped(canon);
            let cap = state
                .capture_replay
                .as_mut()
                .ok_or_else(|| anyhow!("当前模拟器未加载 .rcap 捕获"))?;
            let dp: Vec<u64> = cap.dynamic_page_addrs.drain().collect();
            let dyn_set: HashSet<u64> = dp.iter().copied().collect();
            let mut drop_aliases = Vec::new();
            cap.mapped_tbi_aliases.retain(|&alias| {
                let canon = align_down_4k(untag_tbi(alias));
                if dyn_set.contains(&canon)
                    || !cap.backing_pages.contains_key(&canon)
                    || !mapped_check(canon)
                {
                    drop_aliases.push(alias);
                    false
                } else {
                    true
                }
            });
            (dp, drop_aliases)
        };
        for alias in aliases_to_drop {
            let _ = uc.ctl_remove_cache(alias, alias.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(alias, RCAP_PAGE_SIZE as u64);
        }
        for page in dyn_pages {
            let _ = uc.ctl_remove_cache(page, page.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(page, RCAP_PAGE_SIZE as u64);
            let state = uc.get_data_mut();
            state.mem.remove_external_mapped_page(page);
            if let Some(cap) = state.capture_replay.as_mut() {
                cap.backing_pages.remove(&page);
                cap.page_perms.remove(&page);
            }
        }

        // 2. 原地还原所有初始页（及预映射全零栈页）字节与权限，并重新映射之前被 munmap 卸载的初始页
        let (archive, premapped_stack) = {
            let cap = uc
                .get_data()
                .capture_replay
                .as_ref()
                .ok_or_else(|| anyhow!("capture_replay 未初始化"))?;
            (Arc::clone(&cap.archive), cap.premapped_stack_pages.clone())
        };
        let restore_initial_page =
            |uc: &mut Unicorn<'static, EmuState>,
             canonical: u64,
             prot: Prot,
             data: &[u8],
             default_label: &str|
             -> Result<()> {
                let (need_remap, old_prot) = {
                    let state = uc.get_data_mut();
                    let is_mapped = state.mem.is_page_mapped(canonical);
                    let cap = state.capture_replay.as_mut().unwrap();
                    let prev = cap.page_perms.get(&canonical).copied().unwrap_or(Prot::NONE);
                    if is_mapped {
                        if let Some(buf) = cap.backing_pages.get(&canonical) {
                            if data.len() == RCAP_PAGE_SIZE {
                                buf.write_at(0, data);
                            } else {
                                buf.fill_zero();
                            }
                            (false, prev)
                        } else {
                            (true, prev)
                        }
                    } else {
                        cap.backing_pages.remove(&canonical);
                        (true, prev)
                    }
                };
                if need_remap {
                    // 若此前被非 backing 映射（如 VFS/HLE mmap）占用，先卸载避免 mem_map_ptr MAP 冲突
                    Self::flush_page_tb_with_aliases(uc, canonical);
                    let _ = uc.mem_unmap(canonical, RCAP_PAGE_SIZE as u64);
                    uc.get_data_mut().mem.remove_external_mapped_page(canonical);
                    let owned = OwnedPage::new_zeroed();
                    if data.len() == RCAP_PAGE_SIZE {
                        owned.write_at(0, data);
                    }
                    let host_ptr = owned.as_void_ptr();
                    unsafe {
                        uc.mem_map_ptr(canonical, RCAP_PAGE_SIZE as u64, prot, host_ptr)
                            .map_err(|e| {
                                anyhow!(
                                    "reset_capture 重新映射初始页 0x{canonical:016x} 失败: {e:?}"
                                )
                            })?;
                    }
                    let state = uc.get_data_mut();
                    let label = archive
                        .modules
                        .iter()
                        .find(|m| canonical >= m.base && canonical < m.end)
                        .map(|m| m.name.clone())
                        .unwrap_or_else(|| default_label.to_string());
                    state.mem.record_external_mapped_page(canonical, prot, label);
                    let cap = state.capture_replay.as_mut().unwrap();
                    cap.backing_pages.insert(canonical, owned);
                    cap.page_perms.insert(canonical, prot);
                    if ((old_prot | prot) & Prot::EXEC) != Prot::NONE {
                        Self::flush_page_tb_with_aliases(uc, canonical);
                    }
                } else {
                    Self::sync_page_perms(uc, canonical, prot);
                }
                Ok(())
            };

        for p in &archive.initial_pages {
            restore_initial_page(
                uc,
                p.canonical_addr,
                rcap_perms_to_prot(p.perms),
                &p.data,
                "[capture]",
            )?;
        }
        for sp_page in premapped_stack {
            restore_initial_page(
                uc,
                sp_page,
                Prot::READ | Prot::WRITE,
                &[],
                "[capture:stack]",
            )?;
        }

        // 3. 复位游标、统计与瞬态桌面运行态（隔离多次 What-If 改参重跑）
        {
            let state = uc.get_data_mut();
            state.mem.reset_mmap_cursor_to_mapped_watermark();
            state.trampolines.reset_capture_transient_state();
            state.jni.reset_capture_transient_state(&mut state.mem);
            state.vfs.reset_capture_transient_state();
            let cap = state.capture_replay.as_mut().unwrap();
            cap.event_cursor = 0;
            cap.target_next_pos.clear();
            cap.svc_next_pos.clear();
            cap.pending_external_pc = None;
            cap.pending_prot_retry = 0;
            cap.pending_fatal = None;
            cap.stats = CaptureReplayStats::default();
        }

        // 4. 装填完整入口 CPU 寄存器（绝不调用 CpuContext::prepare_call，保留真机 SP/X18/TPIDR_EL0）
        load_capture_cpu_state(uc, &archive.entry_cpu)?;
        Ok(())
    }

    /// 确保某个动态 canonical 页已映射（用于 `new_pages`、`MemPatch`、What-If 栈增长或 `mmap`）。
    pub(crate) fn ensure_dynamic_page<'a>(
        uc: &mut Unicorn<'a, EmuState>,
        canonical_page: u64,
        prot: Prot,
        initial_data: Option<&[u8]>,
    ) -> Result<()> {
        let already = {
            let state = uc.get_data();
            state.mem.is_page_mapped(canonical_page)
                && state
                    .capture_replay
                    .as_ref()
                    .is_some_and(|c| c.backing_pages.contains_key(&canonical_page))
        };
        if already {
            if let Some(data) = initial_data {
                if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                    if let Some(buf) = cap.backing_pages.get(&canonical_page) {
                        if data.len() == RCAP_PAGE_SIZE {
                            buf.write_at(0, data);
                        } else {
                            buf.fill_zero();
                        }
                    }
                }
            }
            Self::sync_page_perms(uc, canonical_page, prot);
            if (prot & Prot::EXEC) != Prot::NONE {
                Self::flush_page_tb_with_aliases(uc, canonical_page);
            }
            return Ok(());
        }
        // 防止恶意 .rcap 经多事件动态分配无限扩张宿主机内存
        let page_count = uc
            .get_data()
            .capture_replay
            .as_ref()
            .map_or(0, |c| c.backing_pages.len());
        if page_count >= MAX_RCAP_PAGES {
            bail!(
                "桌面捕获回放总映射页数达到安全上限 ({MAX_RCAP_PAGES})，拒绝继续映射 0x{canonical_page:016x}"
            );
        }
        // 若此前存在非 backing 映射（如 HLE mmap），先刷清 TB 并卸载避免 UC_ERR_MAP 冲突
        if uc.get_data().mem.is_page_mapped(canonical_page) {
            Self::flush_page_tb_with_aliases(uc, canonical_page);
            let _ = uc.mem_unmap(canonical_page, RCAP_PAGE_SIZE as u64);
            uc.get_data_mut()
                .mem
                .remove_external_mapped_page(canonical_page);
        }
        // 若 backing_pages 残留了已被 munmap 的页，必须先卸载其所有 TBI 别名再 drop OwnedPage，严防 UAF！
        let stale_aliases: Vec<u64> = {
            let mut list = Vec::new();
            if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                if cap.backing_pages.contains_key(&canonical_page) {
                    cap.mapped_tbi_aliases.retain(|&a| {
                        if align_down_4k(untag_tbi(a)) == canonical_page {
                            list.push(a);
                            false
                        } else {
                            true
                        }
                    });
                }
            }
            list
        };
        for alias in stale_aliases {
            let _ = uc.ctl_remove_cache(alias, alias.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(alias, RCAP_PAGE_SIZE as u64);
        }
        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
            cap.backing_pages.remove(&canonical_page);
        }

        let owned = OwnedPage::new_zeroed();
        if let Some(data) = initial_data {
            if data.len() == RCAP_PAGE_SIZE {
                owned.write_at(0, data);
            }
        }
        let host_ptr = owned.as_void_ptr();
        // SAFETY: owned 立即存入 backing_pages
        unsafe {
            uc.mem_map_ptr(canonical_page, RCAP_PAGE_SIZE as u64, prot, host_ptr)
                .map_err(|e| anyhow!("动态映射捕获页 0x{canonical_page:016x} 失败: {e:?}"))?;
        }
        let state = uc.get_data_mut();
        state
            .mem
            .record_external_mapped_page(canonical_page, prot, "[capture:dyn]");
        let cap = state.capture_replay.as_mut().unwrap();
        cap.backing_pages.insert(canonical_page, owned);
        cap.page_perms.insert(canonical_page, prot);
        if !cap.initial_page_addrs.contains(&canonical_page) {
            cap.dynamic_page_addrs.insert(canonical_page);
        }
        if (prot & Prot::EXEC) != Prot::NONE {
            Self::flush_page_tb_with_aliases(uc, canonical_page);
        }
        Ok(())
    }

    pub(crate) fn apply_new_pages<'a>(
        uc: &mut Unicorn<'a, EmuState>,
        pages: &[CapturePage],
    ) -> Result<()> {
        for p in pages {
            let prot = rcap_perms_to_prot(p.perms);
            // 空载荷代表全零页（与 TimeTravelPlayer 一致），必须传 Some(&[]) 触发原地清零！
            let data = if p.data.is_empty() || p.data.len() == RCAP_PAGE_SIZE {
                Some(p.data.as_slice())
            } else {
                None
            };
            Self::ensure_dynamic_page(uc, p.canonical_addr, prot, data)?;
        }
        Ok(())
    }

    pub(crate) fn apply_mem_patches<'a>(
        uc: &mut Unicorn<'a, EmuState>,
        patches: &[CaptureMemPatch],
    ) -> Result<()> {
        for patch in patches {
            if patch.bytes.is_empty() {
                continue;
            }
            let start = untag_tbi(patch.canonical_addr);
            let end = start.saturating_add(patch.bytes.len() as u64);
            let mut p = align_down_4k(start);
            while p < end {
                let in_mem = uc.get_data().mem.is_page_mapped(p);
                if !in_mem {
                    Self::ensure_dynamic_page(uc, p, Prot::READ | Prot::WRITE, None)?;
                }
                p = p.saturating_add(RCAP_PAGE_SIZE as u64);
            }
            // 捕获页直接写入 backing_pages（与 canonical 和所有 TBI 别名 100% 同步）；桌面合成堆/mmap 页通过 CpuBackend 写入
            let mut written = 0usize;
            while written < patch.bytes.len() {
                let cur = start.wrapping_add(written as u64);
                let page = align_down_4k(cur);
                let off = (cur - page) as usize;
                let chunk = (RCAP_PAGE_SIZE - off).min(patch.bytes.len() - written);
                let slice = &patch.bytes[written..written + chunk];
                let (wrote_backing, is_exec) =
                    if let Some(cap) = uc.get_data().capture_replay.as_ref() {
                        if let Some(buf) = cap.backing_pages.get(&page) {
                            buf.write_at(off, slice);
                            let exec = cap
                                .page_perms
                                .get(&page)
                                .is_some_and(|pr| (*pr & Prot::EXEC) != Prot::NONE);
                            (true, exec)
                        } else {
                            (false, false)
                        }
                    } else {
                        (false, false)
                    };
                if is_exec {
                    Self::flush_page_tb_with_aliases(uc, page);
                }
                if !wrote_backing {
                    let _ = CpuBackend::mem_write(uc, cur, slice);
                }
                written += chunk;
            }
        }
        Ok(())
    }

    pub(crate) fn apply_vm_ops<'a>(
        uc: &mut Unicorn<'a, EmuState>,
        ops: &[CaptureVmOp],
    ) -> Result<()> {
        const MAX_MREMAP_COPY_BYTES: usize = 64 * 1024 * 1024;
        for op in ops {
            match *op {
                CaptureVmOp::Mmap { addr, len, prot } => {
                    // 跳过 PROT_NONE 虚拟保留区与超限长度（实际被后续 mprotect+访存触碰的页由 new_pages 提供）
                    if len == 0 || prot == 0 || len > MAX_RCAP_VM_OP_LEN {
                        continue;
                    }
                    let raw = untag_tbi(addr);
                    let start = align_down_4k(raw);
                    let end = align_up_4k(raw.saturating_add(len));
                    let p_prot = rcap_perms_to_prot(prot);
                    let mut p = start;
                    while p < end {
                        Self::ensure_dynamic_page(uc, p, p_prot, None)?;
                        p = p.saturating_add(RCAP_PAGE_SIZE as u64);
                    }
                }
                CaptureVmOp::Munmap { addr, len } => {
                    if len == 0 || len > MAX_RCAP_VM_OP_LEN {
                        continue;
                    }
                    let raw = untag_tbi(addr);
                    let start = align_down_4k(raw);
                    let end = align_up_4k(raw.saturating_add(len));
                    let mut aliases_to_unmap = Vec::new();
                    let mut mapped_targets: HashSet<u64> = HashSet::new();
                    {
                        let state = uc.get_data_mut();
                        for &mp in state.mem.mapped_pages() {
                            if mp >= start && mp < end {
                                mapped_targets.insert(mp);
                            }
                        }
                        if let Some(cap) = state.capture_replay.as_mut() {
                            for &bp in cap.backing_pages.keys() {
                                if bp >= start && bp < end {
                                    mapped_targets.insert(bp);
                                }
                            }
                            cap.mapped_tbi_aliases.retain(|&a| {
                                let c = align_down_4k(untag_tbi(a));
                                if c >= start && c < end {
                                    aliases_to_unmap.push(a);
                                    false
                                } else {
                                    true
                                }
                            });
                        }
                    }
                    for a in aliases_to_unmap {
                        let _ = uc.ctl_remove_cache(a, a.saturating_add(RCAP_PAGE_SIZE as u64));
                        let _ = uc.mem_unmap(a, RCAP_PAGE_SIZE as u64);
                    }
                    let mut pages: Vec<u64> = mapped_targets.into_iter().collect();
                    pages.sort_unstable();
                    for p in pages {
                        let _ = uc.ctl_remove_cache(p, p.saturating_add(RCAP_PAGE_SIZE as u64));
                        let _ = uc.mem_unmap(p, RCAP_PAGE_SIZE as u64);
                        let state = uc.get_data_mut();
                        state.mem.remove_external_mapped_page(p);
                        if let Some(cap) = state.capture_replay.as_mut() {
                            cap.backing_pages.remove(&p);
                            cap.page_perms.remove(&p);
                            cap.dynamic_page_addrs.remove(&p);
                        }
                    }
                }
                CaptureVmOp::Mprotect { addr, len, prot } => {
                    if len == 0 || len > MAX_RCAP_VM_OP_LEN {
                        continue;
                    }
                    let raw = untag_tbi(addr);
                    let start = align_down_4k(raw);
                    let end = align_up_4k(raw.saturating_add(len));
                    let p_prot = rcap_perms_to_prot(prot);
                    let mut pages: Vec<u64> = {
                        let state = uc.get_data();
                        let mut set: HashSet<u64> = state
                            .mem
                            .mapped_pages()
                            .iter()
                            .copied()
                            .filter(|&mp| mp >= start && mp < end)
                            .collect();
                        if let Some(cap) = state.capture_replay.as_ref() {
                            for &bp in cap.backing_pages.keys() {
                                if bp >= start && bp < end {
                                    set.insert(bp);
                                }
                            }
                        }
                        set.into_iter().collect()
                    };
                    pages.sort_unstable();
                    for p in pages {
                        Self::sync_page_perms(uc, p, p_prot);
                    }
                }
                CaptureVmOp::Mremap {
                    old_addr,
                    old_len,
                    new_addr,
                    new_len,
                } => {
                    if new_len == 0
                        || old_len > MAX_RCAP_VM_OP_LEN
                        || new_len > MAX_RCAP_VM_OP_LEN
                    {
                        continue;
                    }
                    let old_raw = untag_tbi(old_addr);
                    let new_raw = untag_tbi(new_addr);
                    let old_start = align_down_4k(old_raw);
                    let old_end = align_up_4k(old_raw.saturating_add(old_len));
                    let new_start = align_down_4k(new_raw);
                    let new_end = align_up_4k(new_raw.saturating_add(new_len));
                    let copy_len = (align_up_4k(old_len.min(new_len)) as usize)
                        .min(MAX_MREMAP_COPY_BYTES);
                    // 逐页快照源区间（含原页权限），兼容稀疏映射（空洞页不导致整段拷贝失败）
                    let mut saved_pages: Vec<(u64, [u8; RCAP_PAGE_SIZE], Prot)> = Vec::new();
                    let mut off = 0u64;
                    while (off as usize) < copy_len {
                        let src_page = old_start.saturating_add(off);
                        let mut page_buf = [0u8; RCAP_PAGE_SIZE];
                        if CpuBackend::mem_read(uc, src_page, &mut page_buf).is_ok() {
                            let src_prot = uc
                                .get_data()
                                .capture_replay
                                .as_ref()
                                .and_then(|c| c.page_perms.get(&src_page).copied())
                                .unwrap_or(Prot::READ | Prot::WRITE);
                            saved_pages.push((off, page_buf, src_prot));
                        }
                        off = off.saturating_add(RCAP_PAGE_SIZE as u64);
                    }
                    let mut p = new_start;
                    while p < new_end {
                        let already_mapped = uc.get_data().mem.is_page_mapped(p)
                            && uc
                                .get_data()
                                .capture_replay
                                .as_ref()
                                .is_some_and(|c| c.backing_pages.contains_key(&p));
                        if !already_mapped {
                            let dst_prot = saved_pages
                                .iter()
                                .find(|&&(po, _, _)| new_start.saturating_add(po) == p)
                                .map(|&(_, _, pr)| pr)
                                .unwrap_or(Prot::READ | Prot::WRITE);
                            Self::ensure_dynamic_page(uc, p, dst_prot, None)?;
                        }
                        p = p.saturating_add(RCAP_PAGE_SIZE as u64);
                    }
                    if new_start != old_start {
                        for (page_off, page_buf, src_prot) in &saved_pages {
                            let dst = new_start.saturating_add(*page_off);
                            let write_len =
                                RCAP_PAGE_SIZE.min(copy_len.saturating_sub(*page_off as usize));
                            if write_len == 0 {
                                continue;
                            }
                            let slice = &page_buf[..write_len];
                            let (wrote_backing, is_exec) =
                                if let Some(cap) = uc.get_data().capture_replay.as_ref() {
                                    if let Some(buf) = cap.backing_pages.get(&dst) {
                                        buf.write_at(0, slice);
                                        let exec = cap
                                            .page_perms
                                            .get(&dst)
                                            .is_some_and(|pr| (*pr & Prot::EXEC) != Prot::NONE)
                                            || (*src_prot & Prot::EXEC) != Prot::NONE;
                                        (true, exec)
                                    } else {
                                        (false, false)
                                    }
                                } else {
                                    (false, false)
                                };
                            if is_exec {
                                Self::flush_page_tb_with_aliases(uc, dst);
                            }
                            if !wrote_backing {
                                let _ = CpuBackend::mem_write(uc, dst, slice);
                            }
                            Self::sync_page_perms(uc, dst, *src_prot);
                        }
                    }
                    // 仅遍历旧区间中实际已映射且不与新区间重叠的页进行卸载
                    let mut old_pages: Vec<u64> = {
                        let state = uc.get_data();
                        let mut set: HashSet<u64> = state
                            .mem
                            .mapped_pages()
                            .iter()
                            .copied()
                            .filter(|&mp| mp >= old_start && mp < old_end && (mp < new_start || mp >= new_end))
                            .collect();
                        if let Some(cap) = state.capture_replay.as_ref() {
                            for &bp in cap.backing_pages.keys() {
                                if bp >= old_start && bp < old_end && (bp < new_start || bp >= new_end) {
                                    set.insert(bp);
                                }
                            }
                        }
                        set.into_iter().collect()
                    };
                    old_pages.sort_unstable();
                    for op_p in old_pages {
                        let mut drop_aliases = Vec::new();
                        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                            cap.mapped_tbi_aliases.retain(|&a| {
                                if align_down_4k(untag_tbi(a)) == op_p {
                                    drop_aliases.push(a);
                                    false
                                } else {
                                    true
                                }
                            });
                        }
                        for a in drop_aliases {
                            let _ = uc.ctl_remove_cache(
                                a,
                                a.saturating_add(RCAP_PAGE_SIZE as u64),
                            );
                            let _ = uc.mem_unmap(a, RCAP_PAGE_SIZE as u64);
                        }
                        let _ = uc.ctl_remove_cache(
                            op_p,
                            op_p.saturating_add(RCAP_PAGE_SIZE as u64),
                        );
                        let _ = uc.mem_unmap(op_p, RCAP_PAGE_SIZE as u64);
                        let state = uc.get_data_mut();
                        state.mem.remove_external_mapped_page(op_p);
                        if let Some(cap) = state.capture_replay.as_mut() {
                            cap.backing_pages.remove(&op_p);
                            cap.page_perms.remove(&op_p);
                            cap.dynamic_page_addrs.remove(&op_p);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// 装填 `CaptureCpuState` 至 Unicorn ARM64 全量寄存器。
pub(crate) fn load_capture_cpu_state(
    uc: &mut Unicorn<'static, EmuState>,
    cpu: &crate::capture::CaptureCpuState,
) -> Result<()> {
    for (i, &reg) in GPR_REGS.iter().enumerate() {
        uc.reg_write(reg, cpu.x[i])
            .map_err(|e| anyhow!("写入捕获寄存器 X{i} 失败: {e:?}"))?;
    }
    uc.reg_write(RegisterARM64::SP, cpu.sp)
        .map_err(|e| anyhow!("写入捕获 SP 失败: {e:?}"))?;
    uc.reg_write(RegisterARM64::PC, cpu.pc)
        .map_err(|e| anyhow!("写入捕获 PC 失败: {e:?}"))?;
    uc.reg_write(RegisterARM64::NZCV, cpu.nzcv)
        .map_err(|e| anyhow!("写入捕获 NZCV 失败: {e:?}"))?;
    let _ = uc.reg_write(RegisterARM64::TPIDR_EL0, cpu.tpidr_el0);
    if cpu.tpidrro_el0 != 0 {
        let _ = uc.reg_write(RegisterARM64::TPIDRRO_EL0, cpu.tpidrro_el0);
    }
    let _ = uc.reg_write(RegisterARM64::FPCR, cpu.fpcr);
    let _ = uc.reg_write(RegisterARM64::FPSR, cpu.fpsr);
    for (i, &qreg) in Q_REGS.iter().enumerate() {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&cpu.q[i][0].to_le_bytes());
        raw[8..16].copy_from_slice(&cpu.q[i][1].to_le_bytes());
        uc.reg_write_long(qreg, &raw)
            .map_err(|e| anyhow!("写入捕获 Q{i} 失败: {e:?}"))?;
    }
    Ok(())
}

/// 挂载桌面 `.rcap` 缺页 / TBI 别名 / 外部代码逃逸拦截 Hook。
pub(crate) fn attach_capture_mem_hook(uc: &mut Unicorn<'static, EmuState>) -> Result<UcHookId> {
    uc.add_mem_hook(
        HookType::MEM_UNMAPPED | HookType::MEM_PROT,
        1,
        0,
        |uc, mem_type, addr, _size, _value| {
            let is_fetch = matches!(mem_type, MemType::FETCH_UNMAPPED | MemType::FETCH_PROT);
            let is_write = matches!(mem_type, MemType::WRITE_UNMAPPED | MemType::WRITE_PROT);
            let canonical_addr = untag_tbi(addr);

            let sentinel = match uc
                .get_data()
                .capture_replay
                .as_ref()
                .map(|c| untag_tbi(c.archive.meta.return_sentinel))
                .unwrap_or(RET_MAGIC_ADDR)
            {
                0 => RET_MAGIC_ADDR,
                s => s,
            };

            if is_fetch && (canonical_addr == sentinel || canonical_addr == RET_MAGIC_ADDR) {
                let _ = uc.emu_stop();
                return false;
            }

            let uc_page = align_down_4k(addr);
            let canonical_page = align_down_4k(canonical_addr);

            if is_fetch {
                let (is_emu_code, tbi_backing) = {
                    let Some(cap) = uc.get_data_mut().capture_replay.as_mut() else {
                        return false;
                    };
                    let emu_code = cap.is_emulated_code_addr(canonical_addr);
                    let tb = if emu_code && uc_page != canonical_page {
                        cap.backing_pages.get(&canonical_page).map(|b| {
                            let prot = cap
                                .page_perms
                                .get(&canonical_page)
                                .copied()
                                .unwrap_or(Prot::READ | Prot::EXEC);
                            (b.as_void_ptr(), prot | Prot::EXEC)
                        })
                    } else {
                        None
                    };
                    (emu_code, tb)
                };
                if let Some((host_ptr, prot)) = tbi_backing {
                    let old_prot = uc
                        .get_data()
                        .capture_replay
                        .as_ref()
                        .and_then(|c| c.page_perms.get(&canonical_page).copied())
                        .unwrap_or(Prot::NONE);
                    if unsafe { uc.mem_map_ptr(uc_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }
                        .is_ok()
                    {
                        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                            cap.mapped_tbi_aliases.insert(uc_page);
                            cap.stats.tbi_aliases_mapped += 1;
                        }
                        if old_prot != prot {
                            CaptureReplayState::sync_page_perms(uc, canonical_page, prot);
                            if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                                cap.pending_prot_retry = 1;
                            }
                            let _ = uc.emu_stop();
                            return false;
                        }
                        return true;
                    } else if uc.mem_protect(uc_page, RCAP_PAGE_SIZE as u64, prot).is_ok() {
                        CaptureReplayState::sync_page_perms(uc, canonical_page, prot);
                        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                            cap.pending_prot_retry = 1;
                        }
                        let _ = uc.emu_stop();
                        return false;
                    }
                }
                if !is_emu_code {
                    if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                        cap.pending_external_pc = Some(canonical_addr);
                    }
                    let _ = uc.emu_stop();
                    return false;
                }
                if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                    cap.pending_fatal = Some(format!(
                        "目标模块内代码页未在真机捕获中触碰过：PC=0x{canonical_addr:016x}（What-If 分支偏离了真机已覆盖代码页）"
                    ));
                }
                let _ = uc.emu_stop();
                return false;
            }

            // 数据读写缺页处理：
            // 1) TBI 顶字节标签别名（0xb4... -> canonical 共享物理页，严禁复活已被 munmap 的页）
            let alias_info = {
                let state = uc.get_data();
                let is_mapped = state.mem.is_page_mapped(canonical_page);
                let Some(cap) = state.capture_replay.as_ref() else {
                    return false;
                };
                if is_mapped && uc_page != canonical_page {
                    cap.backing_pages.get(&canonical_page).map(|b| {
                        let base_prot = cap
                            .page_perms
                            .get(&canonical_page)
                            .copied()
                            .unwrap_or(Prot::READ | Prot::WRITE);
                        let prot = if is_write {
                            base_prot | Prot::WRITE
                        } else {
                            base_prot
                        };
                        (b.as_void_ptr(), prot)
                    })
                } else {
                    None
                }
            };
            if let Some((host_ptr, prot)) = alias_info {
                let perms_upgraded = is_write
                    && uc
                        .get_data()
                        .capture_replay
                        .as_ref()
                        .and_then(|c| c.page_perms.get(&canonical_page).copied())
                        .is_some_and(|cur| (cur & Prot::WRITE) == Prot::NONE);
                if unsafe { uc.mem_map_ptr(uc_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }.is_ok()
                {
                    if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                        cap.mapped_tbi_aliases.insert(uc_page);
                        cap.stats.tbi_aliases_mapped += 1;
                    }
                    if perms_upgraded {
                        // 严禁在返回 true 的 mem_hook 中调用 ctl_flush_tlb（Unicorn cputlb.c 会用陈旧栈变量 tlb_addr
                        // 解引用清零后的 entry->addend 触发 SIGBUS，或因 TLB_DISCARD_WRITE 静默丢弃写）；
                        // 统一停机退出 cputlb.c 后在驱动循环以全新可写 TLB 重试该指令！
                        CaptureReplayState::sync_page_perms(uc, canonical_page, prot);
                        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                            cap.pending_prot_retry = 2;
                        }
                        let _ = uc.emu_stop();
                        return false;
                    }
                    return true;
                } else if mem_type == MemType::WRITE_PROT
                    && uc.mem_protect(uc_page, RCAP_PAGE_SIZE as u64, prot).is_ok()
                {
                    CaptureReplayState::sync_page_perms(uc, canonical_page, prot);
                    if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                        cap.pending_prot_retry = 2;
                    }
                    let _ = uc.emu_stop();
                    return false;
                }
            }

            // 2) 已映射 canonical 只读页写权限升级（严格限定 WRITE_PROT 且页当前确实在映射中，杜绝 WRITE_UNMAPPED 死循环）
            let upgrade_prot = {
                let state = uc.get_data();
                let is_mapped = state.mem.is_page_mapped(canonical_page);
                let Some(cap) = state.capture_replay.as_ref() else {
                    return false;
                };
                if mem_type == MemType::WRITE_PROT
                    && is_mapped
                    && cap.backing_pages.contains_key(&canonical_page)
                {
                    let cur = cap
                        .page_perms
                        .get(&canonical_page)
                        .copied()
                        .unwrap_or(Prot::READ);
                    Some(cur | Prot::WRITE)
                } else {
                    None
                }
            };
            if let Some(new_prot) = upgrade_prot {
                // 升级权限并刷清 TLB 后停机重试当前写指令：同时杜绝 Unicorn cputlb.c 的
                // `TLB_DISCARD_WRITE` 静默丢写与 `entry->addend == 0` SIGBUS，且天然兼容任意位宽（含 16B NEON/STP）。
                CaptureReplayState::sync_page_perms(uc, canonical_page, new_prot);
                if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                    cap.pending_prot_retry = 2;
                }
                let _ = uc.emu_stop();
                return false;
            }

            // 3) 真机模拟栈区间内按需补零页（同步兼容 TBI 标签栈指针，What-If 栈稍深时无缝扩展）
            let in_emu_stack = uc.get_data().capture_replay.as_ref().is_some_and(|cap| {
                let base = untag_tbi(cap.archive.meta.emu_stack_base);
                let end = base.saturating_add(cap.archive.meta.emu_stack_size);
                canonical_page >= base && canonical_page < end
            });
            if in_emu_stack
                && CaptureReplayState::ensure_dynamic_page(
                    uc,
                    canonical_page,
                    Prot::READ | Prot::WRITE,
                    None,
                )
                .is_ok()
            {
                if uc_page != canonical_page {
                    let host_ptr = uc
                        .get_data()
                        .capture_replay
                        .as_ref()
                        .and_then(|c| c.backing_pages.get(&canonical_page))
                        .map(|b| b.as_void_ptr());
                    if let Some(ptr) = host_ptr {
                        if unsafe {
                            uc.mem_map_ptr(
                                uc_page,
                                RCAP_PAGE_SIZE as u64,
                                Prot::READ | Prot::WRITE,
                                ptr,
                            )
                        }
                        .is_ok()
                        {
                            if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                                cap.mapped_tbi_aliases.insert(uc_page);
                                cap.stats.tbi_aliases_mapped += 1;
                            }
                        }
                    }
                }
                return true;
            }

            if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                cap.pending_fatal = Some(format!(
                    "访问了真机捕获中未触碰过的内存页 0x{addr:016x} (canonical=0x{canonical_addr:016x}, write={is_write})"
                ));
            }
            let _ = uc.emu_stop();
            false
        },
    )
    .map_err(|e| anyhow!("挂载捕获缺页 Hook 失败: {e:?}"))
}

/// 构造 `.rcap` 对应的 `syscall_interceptor`（Deterministic 回放录播 SVC；Hybrid/WhatIf 按 `policy.svc` 分流）。
pub(crate) fn build_capture_syscall_interceptor() -> SyscallInterceptor {
    Box::new(|uc, nr, args| {
        let mode_and_route = {
            let cap = uc.get_data().capture_replay.as_ref()?;
            (cap.mode, cap.policy.svc)
        };
        if !mode_and_route.0.is_deterministic() && mode_and_route.1 == EscapeRoute::Vfs {
            if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                cap.stats.svc_vfs += 1;
            }
            // SYS_EXIT (93) / SYS_EXIT_GROUP (94)：必须立刻停机，避免 drive_capture_execution 继续执行后续指令
            if nr == 93 || nr == 94 {
                uc.get_data_mut().manual_stop = true;
                let _ = uc.emu_stop();
                return Some(args[0]);
            }
            // VFS 模式下接管 VM 系统调用（SYS_MUNMAP=215, SYS_MMAP=222, SYS_MPROTECT=226），
            // 保持 backing_pages / mapped_tbi_aliases / page_perms / dynamic_page_addrs / MemoryManager 与 TB 缓存 100% 同步
            match nr {
                215 => {
                    let addr = align_down_4k(untag_tbi(args[0]));
                    let len = align_up_4k(args[1]);
                    if addr >= RCAP_MIN_VA && len > 0 && len <= MAX_RCAP_VM_OP_LEN {
                        let _ = CaptureReplayState::apply_vm_ops(
                            uc,
                            &[CaptureVmOp::Munmap { addr, len }],
                        );
                    }
                    return Some(0);
                }
                226 => {
                    let addr = align_down_4k(untag_tbi(args[0]));
                    let len = align_up_4k(args[1]);
                    let mut rcap_prot = 0u8;
                    if (args[2] & 1) != 0 {
                        rcap_prot |= RCAP_PERM_READ;
                    }
                    if (args[2] & 2) != 0 {
                        rcap_prot |= RCAP_PERM_WRITE;
                    }
                    if (args[2] & 4) != 0 {
                        rcap_prot |= RCAP_PERM_EXEC;
                    }
                    if addr >= RCAP_MIN_VA && len > 0 && len <= MAX_RCAP_VM_OP_LEN {
                        let _ = CaptureReplayState::apply_vm_ops(
                            uc,
                            &[CaptureVmOp::Mprotect {
                                addr,
                                len,
                                prot: rcap_prot,
                            }],
                        );
                    }
                    return Some(0);
                }
                222 => {
                    // mmap(addr, len, prot, flags, fd, offset)
                    let hint = untag_tbi(args[0]);
                    let len = args[1];
                    let aligned_len = align_up_4k(len.max(RCAP_PAGE_SIZE as u64));
                    if aligned_len == 0 || aligned_len > MAX_RCAP_VM_OP_LEN {
                        return Some((-12i64) as u64); // -ENOMEM
                    }
                    let mut p_prot = Prot::NONE;
                    if (args[2] & 1) != 0 {
                        p_prot |= Prot::READ;
                    }
                    if (args[2] & 2) != 0 {
                        p_prot |= Prot::WRITE;
                    }
                    if (args[2] & 4) != 0 {
                        p_prot |= Prot::EXEC;
                    }
                    if p_prot == Prot::NONE {
                        p_prot = Prot::READ;
                    }
                    let fd = args[4] as i32;
                    let offset = args[5];
                    let file_bytes = if fd >= 0 {
                        let vfs = &mut uc.get_data_mut().vfs;
                        vfs.lseek(fd, offset as i64, 0);
                        vfs.read(fd, len as usize).ok()
                    } else {
                        None
                    };
                    let map_fixed = (args[3] & 0x10) != 0;
                    let addr = if hint == 0 || !map_fixed {
                        let mem = &uc.get_data().mem;
                        let mut candidate = crate::memory::MMAP_BASE;
                        for r in mem.regions() {
                            if candidate.saturating_add(aligned_len) <= r.start {
                                break;
                            }
                            if candidate < r.end {
                                candidate = align_up_4k(r.end);
                            }
                        }
                        candidate
                    } else {
                        align_down_4k(hint)
                    };
                    if addr < RCAP_MIN_VA
                        || addr.saturating_add(aligned_len) > RCAP_MAX_CANONICAL_VA
                    {
                        return Some((-22i64) as u64); // -EINVAL
                    }
                    let end = addr.saturating_add(aligned_len);
                    let mut p = addr;
                    while p < end {
                        if CaptureReplayState::ensure_dynamic_page(uc, p, p_prot, Some(&[]))
                            .is_err()
                        {
                            return Some((-12i64) as u64);
                        }
                        p = p.saturating_add(RCAP_PAGE_SIZE as u64);
                    }
                    if let Some(bytes) = file_bytes {
                        if !bytes.is_empty() {
                            let _ = CaptureReplayState::apply_mem_patches(
                                uc,
                                &[CaptureMemPatch {
                                    canonical_addr: addr,
                                    bytes,
                                }],
                            );
                        }
                    }
                    return Some(addr);
                }
                _ => {}
            }
            return None;
        }

        let svc_ev: Option<CaptureSvcEvent> = {
            let cap = uc.get_data_mut().capture_replay.as_mut()?;
            if cap.mode.is_deterministic() {
                let idx = cap.event_cursor;
                match cap.archive.events.get(idx) {
                    Some(CaptureEvent::Svc(e)) => {
                        if e.nr != nr {
                            cap.stats.divergences.push(format!(
                                "SVC seq={} 编号偏移：录播 nr={}，实际 nr={}",
                                e.seq, e.nr, nr
                            ));
                        }
                        cap.event_cursor += 1;
                        Some(e.as_ref().clone())
                    }
                    Some(CaptureEvent::NativeEscape(e)) => {
                        let msg = format!(
                            "确定性回放边界事件错位（cursor={idx}）：期望 NativeEscape(0x{:x})，实际遇到 SVC nr={nr}",
                            e.target_pc
                        );
                        cap.stats.divergences.push(msg.clone());
                        cap.pending_fatal = Some(msg);
                        None
                    }
                    None => {
                        let msg = format!(
                            "确定性回放 SVC 事件耗尽（cursor={idx}），遇到未录制 SVC nr={nr}"
                        );
                        cap.stats.divergences.push(msg.clone());
                        cap.pending_fatal = Some(msg);
                        None
                    }
                }
            } else {
                // Hybrid 模式且 policy.svc == Replay：按 nr 查找匹配录播 SVC
                let list = cap.svc_indices_by_nr.get(&nr)?;
                if list.is_empty() {
                    return None;
                }
                let pos = cap.svc_next_pos.entry(nr).or_insert(0);
                let chosen = list[(*pos).min(list.len() - 1)];
                if *pos + 1 < list.len() {
                    *pos += 1;
                }
                match cap.archive.events.get(chosen) {
                    Some(CaptureEvent::Svc(e)) => Some(e.as_ref().clone()),
                    _ => None,
                }
            }
        };

        let Some(ev) = svc_ev else {
            // Deterministic 模式失配/耗尽绝不穿透到 VFS，直接终止并返回错误
            if mode_and_route.0.is_deterministic() {
                let _ = uc.emu_stop();
                return Some(0);
            }
            return None;
        };
        let apply_res = CaptureReplayState::apply_vm_ops(uc, &ev.vm_ops)
            .and_then(|()| CaptureReplayState::apply_new_pages(uc, &ev.new_pages))
            .and_then(|()| CaptureReplayState::apply_mem_patches(uc, &ev.mem_writes));
        if let Err(err) = apply_res {
            if mode_and_route.0.is_deterministic() {
                if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                    cap.pending_fatal = Some(format!("确定性回放应用 SVC nr={nr} 内存副作用失败: {err}"));
                }
                let _ = uc.emu_stop();
                return Some(0);
            }
        }
        if let Some(bus) = uc.get_data().vfs.tt_bus().cloned() {
            let writes: Vec<(u64, Vec<u8>)> = ev
                .mem_writes
                .iter()
                .map(|p| (p.canonical_addr, p.bytes.clone()))
                .collect();
            let mut rx = [0u64; 9];
            rx[0] = ev.ret_x0;
            bus.record_external_escape(
                nr,
                true,
                ev.terminate,
                rx,
                [[0; 2]; 8],
                0,
                writes,
                ev.new_pages.clone(),
                ev.vm_ops.clone(),
            );
        }
        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
            cap.stats.svc_replayed += 1;
        }
        if ev.terminate {
            uc.get_data_mut().manual_stop = true;
            let _ = uc.emu_stop();
        }
        Some(ev.ret_x0)
    })
}

/// 驱动桌面 Unicorn 从当前捕获状态执行至返回哨兵，处理所有外部逃逸（1:1 录播 / 桌面 HLE / Hybrid JNI）。
pub(crate) fn drive_capture_execution(
    uc: &mut Unicorn<'static, EmuState>,
    opts: &CaptureResumeOptions,
) -> Result<CaptureResumeResult> {
    let return_sentinel = match untag_tbi(
        uc.get_data()
            .capture_replay
            .as_ref()
            .ok_or_else(|| anyhow!("当前模拟器未加载 .rcap 捕获"))?
            .archive
            .meta
            .return_sentinel,
    ) {
        0 => RET_MAGIC_ADDR,
        s => s,
    };

    let mut cur_pc = uc
        .reg_read(RegisterARM64::PC)
        .map_err(|e| anyhow!("读取 PC 失败: {e:?}"))?;
    let max_budget = if opts.max_instructions == 0 {
        50_000_000usize
    } else {
        opts.max_instructions
    };
    let mut executed_budget = 0usize;

    loop {
        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
            cap.pending_external_pc = None;
            cap.pending_prot_retry = 0;
            cap.pending_fatal = None;
        }
        uc.get_data_mut().manual_stop = false;

        let rem = max_budget.saturating_sub(executed_budget);
        if rem == 0 {
            bail!("捕获回放达到最大指令数上限 ({max_budget}) at PC=0x{cur_pc:016x}");
        }
        let step = rem.min(1_000_000);
        let emu_res = uc.emu_start(cur_pc, return_sentinel, 0, step);

        if uc.get_data().manual_stop {
            break;
        }
        let pc_after = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
        let pc_after_c = untag_tbi(pc_after);
        if pc_after_c == return_sentinel || pc_after_c == RET_MAGIC_ADDR {
            break;
        }

        let prot_retry = uc
            .get_data_mut()
            .capture_replay
            .as_mut()
            .map(|c| std::mem::take(&mut c.pending_prot_retry))
            .unwrap_or(0);
        if prot_retry != 0 {
            if prot_retry == 2 {
                if let Some(bus) = uc.get_data().vfs.tt_bus() {
                    bus.dec_insn_on_crash();
                }
            }
            executed_budget = executed_budget.saturating_add(1);
            cur_pc = pc_after;
            continue;
        }

        let ext_pc = uc
            .get_data_mut()
            .capture_replay
            .as_mut()
            .and_then(|c| c.pending_external_pc.take());

        if let Some(target_pc) = ext_pc {
            let lr_before = uc.reg_read(RegisterARM64::LR).unwrap_or(return_sentinel);
            let terminated = handle_external_escape(uc, target_pc, lr_before)?;
            executed_budget = executed_budget.saturating_add(1);
            if terminated || uc.get_data().manual_stop {
                break;
            }
            // 若 HLE（如 longjmp）主动改写了 PC，优先采用其重定向 PC；否则返回最新 LR（允许 external_replace_hooks 修改 LR）
            let pc_now = uc.reg_read(RegisterARM64::PC).unwrap_or(target_pc);
            let lr_after = uc.reg_read(RegisterARM64::LR).unwrap_or(lr_before);
            let next_pc = if untag_tbi(pc_now) != target_pc {
                pc_now
            } else {
                lr_after
            };
            let next_c = untag_tbi(next_pc);
            if next_c == return_sentinel || next_c == RET_MAGIC_ADDR {
                let _ = uc.reg_write(RegisterARM64::PC, return_sentinel);
                break;
            }
            cur_pc = next_pc;
            continue;
        }

        if let Some(fatal) = uc
            .get_data_mut()
            .capture_replay
            .as_mut()
            .and_then(|c| c.pending_fatal.take())
        {
            bail!("{fatal}");
        }

        if emu_res.is_ok() {
            executed_budget = executed_budget.saturating_add(step);
            cur_pc = pc_after;
            continue;
        }

        bail!("桌面捕获回放执行失败 at PC=0x{pc_after:016x}: {emu_res:?}");
    }

    let x0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
    let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    let nzcv = uc.reg_read(RegisterARM64::NZCV).unwrap_or(0);
    let total_insns = uc.get_data().tracer.stats.total_insns;
    if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
        cap.stats.total_insns = total_insns;
    }

    let verify = if opts.verify_exit {
        let exit_opt = uc
            .get_data()
            .capture_replay
            .as_ref()
            .and_then(|c| c.archive.exit_cpu.clone());
        exit_opt.map(|expected| verify_exit_registers(uc, &expected))
    } else {
        None
    };

    let stats = uc
        .get_data()
        .capture_replay
        .as_ref()
        .map(|c| c.stats.clone())
        .unwrap_or_default();

    Ok(CaptureResumeResult {
        x0,
        pc,
        sp,
        nzcv,
        stats,
        verify,
    })
}

fn handle_external_escape(
    uc: &mut Unicorn<'static, EmuState>,
    target_pc: u64,
    _lr: u64,
) -> Result<bool> {
    // 0. 优先派发用户通过 `emu.hook.replace(externalPc, fn)` 注册的外部替换 Hook（不污染同页其他外部函数）
    let ext_replace_cb = uc
        .get_data()
        .capture_replay
        .as_ref()
        .and_then(|c| c.external_replace_hooks.get(&target_pc).map(|(_, cb)| Rc::clone(cb)));
    if let Some(cb) = ext_replace_cb {
        cb(uc, target_pc);
        return Ok(false);
    }

    let (mode, policy, jni_slot, sym_opt, lib_opt) = {
        let cap = uc
            .get_data()
            .capture_replay
            .as_ref()
            .ok_or_else(|| anyhow!("capture_replay 未初始化"))?;
        let slot = cap.vtable_fn_to_slot.get(&target_pc).copied();
        let (sym, lib) = cap
            .target_pc_to_symbol
            .get(&target_pc)
            .cloned()
            .unwrap_or((None, None));
        (cap.mode, cap.policy.clone(), slot, sym, lib)
    };

    // 1. Deterministic 模式：严格按序消费下一条 NativeEscape
    if mode.is_deterministic() {
        let ev: CaptureNativeEscape = {
            let cap = uc.get_data_mut().capture_replay.as_mut().unwrap();
            let idx = cap.event_cursor;
            match cap.archive.events.get(idx) {
                Some(CaptureEvent::NativeEscape(e)) => {
                    if untag_tbi(e.target_pc) != target_pc {
                        cap.stats.divergences.push(format!(
                            "Escape seq={} 目标偏移：录播 target=0x{:x} ({:?})，实际 target=0x{:x}",
                            e.seq, e.target_pc, e.symbol, target_pc
                        ));
                    }
                    cap.event_cursor += 1;
                    (**e).clone()
                }
                Some(CaptureEvent::Svc(e)) => {
                    bail!(
                        "确定性回放事件错位（cursor={idx}）：期望 SVC nr={}，实际遇到外部调用 target=0x{target_pc:016x}",
                        e.nr
                    );
                }
                None => {
                    bail!(
                        "确定性回放事件已耗尽（cursor={idx}），遇到未录制外部调用 target=0x{target_pc:016x}"
                    );
                }
            }
        };
        apply_recorded_escape(uc, &ev, false)?;
        return Ok(ev.nonlocal_return);
    }

    // 2. Hybrid / What-If 模式：
    // 2a) JNI 槽位分流
    if let Some(slot) = jni_slot {
        let route = sym_opt
            .as_deref()
            .and_then(|s| policy.symbol_overrides.get(s).copied())
            .unwrap_or(policy.jni);
        let use_vm = match route {
            EscapeRoute::JniVm => true,
            EscapeRoute::Replay => false,
            EscapeRoute::HybridJni => should_route_jni_to_vm(uc, slot as usize),
            _ => false,
        };
        if use_vm {
            crate::jni::env::dispatch_jni_env_with_clock(uc, slot as usize, &mut |s| {
                (&mut s.jni, &mut s.mem, &mut s.vfs)
            });
            if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                cap.stats.jni_vm_escapes += 1;
            }
            if slot == 18 {
                // JNI FatalError 必须立即终止执行，绝不回跳 LR 继续运行
                uc.get_data_mut().manual_stop = true;
                return Ok(true);
            }
            return Ok(false);
        }
        // 回退真机录播的 JNI 调用结果
        if let Some(ev) = pop_hybrid_escape_for_target(uc, target_pc) {
            apply_recorded_escape(uc, &ev, true)?;
            return Ok(ev.nonlocal_return);
        }
        bail!(
            "What-If 模式下 JNI 槽位 {slot} (0x{target_pc:016x}) 无录播记录且未命中桌面 JniVm，请通过 emu.jni.bindHandle() 或 emu.jni.hook() 提供"
        );
    }

    // 2b) libc / libz 桌面 HLE 路由（先保留前导 `_` 匹配 `__memcpy_chk`/`__errno` 等符号，再剥离前导 `_` 回退；
    // 严格按库来源区分 libc/libz 与第三方/libdl/libandroid/libEGL，并尊重 EscapePolicy::default_external）
    if let Some(ref sym) = sym_opt {
        if let Some((norm_sym, builtin)) = resolve_capture_hle_builtin(sym) {
            let lib_name_lower = lib_opt
                .as_deref()
                .map(|l| l.rsplit('/').next().unwrap_or(l).to_ascii_lowercase());
            let is_zlib = is_zlib_builtin(&builtin)
                && lib_name_lower
                    .as_deref()
                    .is_none_or(|l| l.contains("libz"));
            let is_libc_system_lib = lib_name_lower.as_deref().is_none_or(|l| {
                l.starts_with("libc.so")
                    || l.starts_with("libc.")
                    || l.starts_with("libm.so")
                    || l.starts_with("libm.")
                    || l.starts_with("libc++")
                    || l.starts_with("libstdc++")
                    || l.starts_with("liblog.so")
            });
            let default_route = if is_zlib {
                policy.zlib
            } else if is_libc_system_lib && !is_excluded_from_auto_libc(&builtin) {
                policy.libc
            } else {
                policy.default_external
            };
            let route = policy
                .symbol_overrides
                .get(sym)
                .or_else(|| policy.symbol_overrides.get(norm_sym))
                .copied()
                .unwrap_or(default_route);
            if route == EscapeRoute::Hle {
                let always_terminal = matches!(builtin, HleBuiltin::Abort | HleBuiltin::Exit);
                let is_pthread_exit = matches!(builtin, HleBuiltin::PthreadExit);
                let is_mmap = matches!(builtin, HleBuiltin::Mmap);
                let is_munmap = matches!(builtin, HleBuiltin::Munmap);
                let mmap_hint = if is_mmap || is_munmap {
                    untag_tbi(uc.reg_read(RegisterARM64::X0).unwrap_or(0))
                } else {
                    0
                };
                let mmap_len = if is_mmap || is_munmap {
                    align_up_4k(uc.reg_read(RegisterARM64::X1).unwrap_or(0).max(RCAP_PAGE_SIZE as u64))
                } else {
                    0
                };
                let mmap_flags = if is_mmap {
                    uc.reg_read(RegisterARM64::X3).unwrap_or(0)
                } else {
                    0
                };
                // MAP_FIXED 覆写已有 backing 页前先卸载其 TBI 别名并释放旧 backing，避免悬垂/分裂映射
                if is_mmap && (mmap_flags & 0x10) != 0 && mmap_hint >= RCAP_MIN_VA && mmap_len <= MAX_RCAP_VM_OP_LEN {
                    let _ = CaptureReplayState::apply_vm_ops(
                        uc,
                        &[CaptureVmOp::Munmap {
                            addr: align_down_4k(mmap_hint),
                            len: mmap_len,
                        }],
                    );
                }
                crate::loader::trampoline::execute_hle_builtin(uc, builtin, &mut |s| {
                    (&mut s.trampolines, &mut s.mem, &mut s.vfs)
                });
                if is_munmap && mmap_hint >= RCAP_MIN_VA && mmap_len <= MAX_RCAP_VM_OP_LEN {
                    let _ = CaptureReplayState::apply_vm_ops(
                        uc,
                        &[CaptureVmOp::Munmap {
                            addr: align_down_4k(mmap_hint),
                            len: mmap_len,
                        }],
                    );
                } else if is_mmap {
                    let ret_addr = uc.reg_read(RegisterARM64::X0).unwrap_or(u64::MAX);
                    if ret_addr != u64::MAX
                        && ret_addr >= RCAP_MIN_VA
                        && mmap_len > 0
                        && mmap_len <= MAX_RCAP_VM_OP_LEN
                    {
                        let start = align_down_4k(ret_addr);
                        let end = start.saturating_add(mmap_len);
                        if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                            let mut p = start;
                            while p < end {
                                if !cap.initial_page_addrs.contains(&p) {
                                    cap.dynamic_page_addrs.insert(p);
                                }
                                p = p.saturating_add(RCAP_PAGE_SIZE as u64);
                            }
                        }
                    }
                }
                drain_hle_events_into_tracer(uc);
                if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
                    cap.stats.hle_escapes += 1;
                }
                let is_terminal = always_terminal
                    || (is_pthread_exit
                        && untag_tbi(uc.reg_read(RegisterARM64::PC).unwrap_or(target_pc))
                            == target_pc);
                if is_terminal {
                    // abort() / exit() / _exit() / 主线程 pthread_exit() 必须立即终止执行，绝不回跳 LR 继续运行
                    uc.get_data_mut().manual_stop = true;
                    return Ok(true);
                }
                return Ok(false);
            }
        }
    }

    // 2c) 其余外部调用回退到真机录播值
    if let Some(ev) = pop_hybrid_escape_for_target(uc, target_pc) {
        apply_recorded_escape(uc, &ev, false)?;
        return Ok(ev.nonlocal_return);
    }

    bail!(
        "What-If 模式下遇到未录制且未接管的外部函数调用 target=0x{target_pc:016x} (sym={sym_opt:?}, lib={lib_opt:?})；可使用 emu.hook.replace() 接管"
    )
}

fn pop_hybrid_escape_for_target(
    uc: &mut Unicorn<'static, EmuState>,
    target_pc: u64,
) -> Option<CaptureNativeEscape> {
    let cap = uc.get_data_mut().capture_replay.as_mut()?;
    let indices = cap.escape_indices_by_target.get(&target_pc)?;
    if indices.is_empty() {
        return None;
    }
    let pos = cap.target_next_pos.entry(target_pc).or_insert(0);
    let chosen_idx = indices[(*pos).min(indices.len() - 1)];
    if *pos + 1 < indices.len() {
        *pos += 1;
    }
    match cap.archive.events.get(chosen_idx) {
        Some(CaptureEvent::NativeEscape(e)) => Some((**e).clone()),
        _ => None,
    }
}

fn apply_recorded_escape(
    uc: &mut Unicorn<'static, EmuState>,
    ev: &CaptureNativeEscape,
    is_jni_fallback: bool,
) -> Result<()> {
    for i in 0..9 {
        let _ = uc.reg_write(GPR_REGS[i], ev.ret_x[i]);
    }
    for i in 0..8 {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&ev.ret_q[i][0].to_le_bytes());
        raw[8..16].copy_from_slice(&ev.ret_q[i][1].to_le_bytes());
        let _ = uc.reg_write_long(Q_REGS[i], &raw);
    }
    let _ = uc.reg_write(RegisterARM64::NZCV, ev.ret_nzcv);
    CaptureReplayState::apply_new_pages(uc, &ev.new_pages)?;
    CaptureReplayState::apply_mem_patches(uc, &ev.mem_writes)?;

    // 若开启了桌面 Time-Travel 录制，把外部逃逸寄存器与内存写补丁同步记录至 EventLogBus（供 `.rcap` -> `.rtape` 离线回放）
    if let Some(bus) = uc.get_data().vfs.tt_bus().cloned() {
        let writes: Vec<(u64, Vec<u8>)> = ev
            .mem_writes
            .iter()
            .map(|p| (p.canonical_addr, p.bytes.clone()))
            .collect();
        bus.record_external_escape(
            ev.target_pc,
            false,
            ev.nonlocal_return,
            ev.ret_x,
            ev.ret_q,
            ev.ret_nzcv,
            writes,
            ev.new_pages.clone(),
            Vec::new(),
        );
    }

    if let Some(cap) = uc.get_data_mut().capture_replay.as_mut() {
        if is_jni_fallback {
            cap.stats.jni_fallback_escapes += 1;
        } else {
            cap.stats.replayed_escapes += 1;
        }
    }
    Ok(())
}

/// Hybrid JNI 句柄归属判定：桌面新建或用户 `bindHandle`/`hook` 注入的对象走 `JniVm`，未改动原 ART 句柄回退录播。
fn should_route_jni_to_vm(uc: &Unicorn<'static, EmuState>, slot: usize) -> bool {
    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
    let x3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
    let jni = &uc.get_data().jni;
    match slot {
        // GetVersion / Exception* / PushLocalFrame / PopLocalFrame / EnsureLocalCapacity / NewString* / NewPrimitiveArray / NewDirectByteBuffer
        4 | 15..=20 | 26 | 163 | 167 | 175..=182 | 228 | 229 => true,
        // FindClass: 若目标类在桌面 JniHandler 中注册了显式 Hook，则转由桌面 JniVm 返回桌面 jclass
        6 => {
            let cls = crate::memory::read_guest_cstr(uc, x1, 512);
            !cls.is_empty() && jni.has_class_hook(&cls)
        }
        // NewObjectArray(env, len=x1, elemClass=x2, init=x3)
        172 => {
            jni.objects.contains_handle(JObjectRef(x2))
                || jni.objects.contains_handle(JObjectRef(x3))
        }
        // IsSameObject / IsInstanceOf(env, obj1=x1, obj2_or_cls=x2)
        24 | 32 => {
            jni.objects.contains_handle(JObjectRef(x1))
                || jni.objects.contains_handle(JObjectRef(x2))
        }
        // ReleaseStringUTFChars / ReleaseStringChars / ReleaseStringCritical / Release*ArrayElements / ReleasePrimitiveArrayCritical:
        // 仅当目标字符串/数组句柄或缓冲属于桌面 JniVm 时走桌面释放
        166 | 170 | 191..=198 | 223 | 225 => {
            jni.objects.contains_handle(JObjectRef(x1)) || jni.has_utf_or_array_buffer(x2)
        }
        // GetString* / GetArrayLength / GetObjectArrayElement / SetObjectArrayElement / Get*ArrayElements / Get*ArrayRegion / Set*ArrayRegion / GetPrimitiveArrayCritical / DirectBufferAddress / DirectBufferCapacity
        164 | 165 | 168 | 169 | 171 | 173 | 174 | 183..=190 | 199..=214 | 220 | 221 | 222
        | 224 | 226 | 230 | 231 => jni.objects.contains_handle(JObjectRef(x1)),
        // NewGlobalRef / DeleteGlobalRef / DeleteLocalRef / NewLocalRef / GetObjectClass / GetObjectRefType
        21..=23 | 25 | 31 | 232 => jni.objects.contains_handle(JObjectRef(x1)),
        // GetMethodID / GetFieldID / GetStaticMethodID / GetStaticFieldID
        33 | 94 | 113 | 144 => jni.objects.contains_handle(JObjectRef(x1)),
        // CallNonvirtual*Method(env, obj=x1, clazz=x2, methodID=x3, ...) — 必须要求 methodID 属于桌面 JniVm
        64..=93 => jni.has_method_or_field_id(x3),
        // NewObject* / Call*Method / Get*Field / Set*Field / CallStatic*Method / GetStatic*Field / SetStatic*Field:
        // methodID/fieldID 在 x2，必须由桌面 JniVm 签发才路由（避免把未录制的 ART ID 送入桌面 JniVm 静默返回 0）
        28..=30 | 34..=63 | 95..=112 | 114..=143 | 145..=162 => jni.has_method_or_field_id(x2),
        _ => jni.objects.contains_handle(JObjectRef(x1)),
    }
}

fn resolve_capture_hle_builtin(sym: &str) -> Option<(&str, HleBuiltin)> {
    let base = sym.split(['$', '@']).next().unwrap_or(sym);
    if let Some(b) = HleBuiltin::from_symbol(base) {
        return Some((base, b));
    }
    let stripped = base.trim_start_matches('_');
    if stripped != base {
        if let Some(b) = HleBuiltin::from_symbol(stripped) {
            return Some((stripped, b));
        }
    }
    None
}

fn is_zlib_builtin(b: &HleBuiltin) -> bool {
    matches!(
        b,
        HleBuiltin::DeflateInit
            | HleBuiltin::DeflateInit2
            | HleBuiltin::Deflate
            | HleBuiltin::DeflateEnd
            | HleBuiltin::DeflateReset
            | HleBuiltin::DeflateBound
            | HleBuiltin::InflateInit
            | HleBuiltin::InflateInit2
            | HleBuiltin::Inflate
            | HleBuiltin::InflateEnd
            | HleBuiltin::InflateReset
            | HleBuiltin::InflateReset2
            | HleBuiltin::Compress
            | HleBuiltin::Compress2
            | HleBuiltin::CompressBound
            | HleBuiltin::Uncompress
            | HleBuiltin::Uncompress2
            | HleBuiltin::Crc32
            | HleBuiltin::Adler32
    )
}

fn drain_hle_events_into_tracer(uc: &mut Unicorn<'static, EmuState>) {
    let (evs, len) = uc.get_data_mut().trampolines.drain_hle_events();
    if len == 0 || !uc.get_data().tracer.is_active() {
        return;
    }
    let record_payload = uc.get_data().tracer.level() == TraceLevel::Full;
    for ev in evs.into_iter().take(len).flatten() {
        if record_payload
            && ev.kind == crate::tracer::ExtKind::HleMemcpy
            && ev.dst != 0
            && ev.len > 0
        {
            let mut copy_buf = [0u8; crate::tracer::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES];
            let n = (ev.len as usize).min(crate::tracer::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
            let copy_len = if CpuBackend::mem_read(uc, ev.dst, &mut copy_buf[..n]).is_ok() {
                n
            } else {
                0
            };
            let tracer = &mut uc.get_data_mut().tracer;
            tracer.record_hle_event(ev);
            if copy_len > 0 {
                tracer.record_mem_write_slice(ev.dst, &copy_buf[..copy_len], ev.caller_pc);
            }
        } else {
            let tracer = &mut uc.get_data_mut().tracer;
            tracer.record_hle_event(ev);
            if record_payload
                && ev.kind == crate::tracer::ExtKind::HleMemset
                && ev.dst != 0
                && ev.len > 0
            {
                tracer.record_mem_fill_bytes(ev.dst, ev.subop_or_byte, ev.len as usize, ev.caller_pc);
            }
        }
    }
}

/// 排除不应自动纳入 `policy.libc` 桌面 HLE 的非 libc 符号（`libdl`/`libandroid`/`libEGL`/`libGLES`），
/// 除非用户在 `symbol_overrides` 或 `default_external = Hle` 中显式启用。
fn is_excluded_from_auto_libc(b: &HleBuiltin) -> bool {
    matches!(
        b,
        HleBuiltin::Dlopen
            | HleBuiltin::Dlsym
            | HleBuiltin::Dlclose
            | HleBuiltin::Dlerror
            | HleBuiltin::Dladdr
            | HleBuiltin::DlIteratePhdr
            | HleBuiltin::AAssetManagerFromJava
            | HleBuiltin::AAssetManagerOpen
            | HleBuiltin::AAssetManagerOpenDir
            | HleBuiltin::AAssetRead
            | HleBuiltin::AAssetSeek
            | HleBuiltin::AAssetGetLength
            | HleBuiltin::AAssetGetRemainingLength
            | HleBuiltin::AAssetGetBuffer
            | HleBuiltin::AAssetClose
            | HleBuiltin::AAssetDirGetNextFileName
            | HleBuiltin::AAssetDirRewind
            | HleBuiltin::AAssetDirClose
            | HleBuiltin::EglGetDisplay
            | HleBuiltin::EglInitialize
            | HleBuiltin::EglChooseConfig
            | HleBuiltin::EglCreateContext
            | HleBuiltin::EglCreatePbufferSurface
            | HleBuiltin::EglMakeCurrent
            | HleBuiltin::EglSimpleTrue
            | HleBuiltin::EglGetError
            | HleBuiltin::EglQueryString
            | HleBuiltin::GlGetString
            | HleBuiltin::GlGetIntegerv
    )
}

/// 逐寄存器校验桌面回放终态与真机 `CaptureExitState` 是否 bit-exact 一致。
pub(crate) fn verify_exit_registers(
    uc: &Unicorn<'static, EmuState>,
    expected: &CaptureExitState,
) -> CaptureVerifyReport {
    let mut mismatches = Vec::new();
    for (i, &reg) in GPR_REGS.iter().enumerate() {
        let got = uc.reg_read(reg).unwrap_or(0);
        if got != expected.x[i] {
            mismatches.push(format!(
                "X{i}: got=0x{got:016x}, expected=0x{:016x}",
                expected.x[i]
            ));
        }
    }
    let got_sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    if got_sp != expected.sp {
        mismatches.push(format!(
            "SP: got=0x{got_sp:016x}, expected=0x{:016x}",
            expected.sp
        ));
    }
    let got_nzcv = uc.reg_read(RegisterARM64::NZCV).unwrap_or(0) & 0xF000_0000;
    let exp_nzcv = expected.nzcv & 0xF000_0000;
    if got_nzcv != exp_nzcv {
        mismatches.push(format!(
            "NZCV: got=0x{got_nzcv:08x}, expected=0x{exp_nzcv:08x}"
        ));
    }
    for (i, &qreg) in Q_REGS.iter().enumerate() {
        let mut raw = [0u8; 16];
        if let Ok(bytes) = uc.reg_read_long(qreg) {
            let n = bytes.len().min(16);
            raw[..n].copy_from_slice(&bytes[..n]);
        }
        let lo = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        if [lo, hi] != expected.q[i] {
            mismatches.push(format!(
                "Q{i}: got=0x{hi:016x}_{lo:016x}, expected=0x{:016x}_{:016x}",
                expected.q[i][1], expected.q[i][0]
            ));
        }
    }
    CaptureVerifyReport {
        matched: mismatches.is_empty(),
        mismatches,
    }
}
