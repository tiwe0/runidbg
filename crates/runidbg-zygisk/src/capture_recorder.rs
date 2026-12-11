//! 真机 Unicorn 混合执行期间的按需快照与外部逃逸/SVC 捕获状态机。
//!
//! 设计原则：
//! 1. **写前抓取原始页**：在 `install_memory_hooks` 调用 `uc.mem_map_ptr` 之前拷贝 4 KiB 原始字节，
//!    避免 Unicorn 1:1 零拷贝写入污染初始快照。
//! 2. **Android 15 MTE 标签无关安全读页**：优先复用缓存的 `/proc/self/mem` FD 执行 `pread(canonical_page)`
//!    （内核 `access_remote_vm` 跳过 MTE 颗粒标签检查，遇到未映射页返回 `EIO` 而不触发 `SIGSEGV`），
//!    在非 Linux 或 SELinux 拒绝 `/proc/self/mem` 时自动回退到 `safe_read_host_bytes`。
//! 3. **绝不 `mprotect` 宿主堆/全局页**：在每次 `NativeEscape` / `SVC` 前后，仅对当前线程已知的
//!    可写页（`shadow_writable` + `pooled.stack` 活跃栈页 + `pooled.scs`）做原子基线同步与紧凑字节 diff。
//! 4. **精确虚拟内存生命周期追踪**：通过 `ever_captured` 与 `pending_remapped` 区间表正确处理
//!    `SYS_MMAP(MAP_FIXED)`、`SYS_MUNMAP`、`SYS_MPROTECT`、`SYS_MREMAP` 与同地址重映射，免疫 `unmap_ephemeral_pages()`。

use std::collections::{HashMap, HashSet};
#[cfg(any(target_os = "android", target_os = "linux"))]
use std::sync::OnceLock;

use runidbg_arm64_emu_tracer::capture::{
    align_down_4k, diff_page_bytes, untag_tbi, CaptureArchive, CaptureCpuState, CaptureEvent,
    CaptureExitState, CaptureJniMeta, CaptureMemPatch, CaptureMeta, CaptureModule,
    CaptureNativeEscape, CapturePage, CaptureSvcEvent, CaptureTerminatedReason, CaptureVmOp,
    MAX_RCAP_ALIASES, MAX_RCAP_EVENTS, MAX_RCAP_PAGES, MAX_RCAP_PATCHES_PER_EVENT,
    MAX_RCAP_VM_OP_LEN, RCAP_MAX_CANONICAL_VA, RCAP_MIN_VA, RCAP_PAGE_SIZE, RCAP_PERM_EXEC,
    RCAP_PERM_READ, RCAP_PERM_WRITE,
};
use unicorn_engine::unicorn_const::Prot;

use crate::hybrid::{is_process_mte_enabled, safe_read_host_bytes};
use crate::mem_map::{os_page_size, query_host_region};

const SYS_MUNMAP: u64 = 215;
const SYS_MREMAP: u64 = 216;
const SYS_MMAP: u64 = 222;
const SYS_MPROTECT: u64 = 226;

/// Android JNI `JNINativeInterface` 槽位总数（0..=232）。
const JNI_VTABLE_PROBE_SLOTS: usize = 233;
/// 与 `src/capture.rs` `MAX_RCAP_EVENTS` 对齐。
const MAX_RECORDED_EVENTS: usize = MAX_RCAP_EVENTS;

#[inline]
pub(crate) fn prot_to_rcap_perms(prot: Prot) -> u8 {
    let mut out = 0u8;
    if (prot & Prot::READ) != Prot::NONE {
        out |= RCAP_PERM_READ;
    }
    if (prot & Prot::WRITE) != Prot::NONE {
        out |= RCAP_PERM_WRITE;
    }
    if (prot & Prot::EXEC) != Prot::NONE {
        out |= RCAP_PERM_EXEC;
    }
    out
}

#[inline]
fn linux_prot_to_rcap_perms(prot: u64) -> u8 {
    let mut out = 0u8;
    if (prot & 0x1) != 0 {
        out |= RCAP_PERM_READ;
    }
    if (prot & 0x2) != 0 {
        out |= RCAP_PERM_WRITE;
    }
    if (prot & 0x4) != 0 {
        out |= RCAP_PERM_EXEC;
    }
    out
}

#[inline]
fn align_up_os_page(len: u64) -> u64 {
    let pg = (os_page_size().max(RCAP_PAGE_SIZE)) as u64;
    len.saturating_add(pg - 1) & !(pg - 1)
}

/// 缓存 `/proc/self/mem` 只读 FD（Linux/Android 下 `pread` 绕过 MTE 颗粒标签检查，遇未映射页返回 `EIO` 不崩进程）。
#[cfg(any(target_os = "android", target_os = "linux"))]
fn proc_self_mem_fd() -> Option<libc::c_int> {
    static FD: OnceLock<libc::c_int> = OnceLock::new();
    let fd = *FD.get_or_init(|| unsafe {
        let path = b"/proc/self/mem\0";
        libc::open(
            path.as_ptr() as *const libc::c_char,
            libc::O_RDONLY | libc::O_CLOEXEC,
        )
    });
    if fd >= 0 {
        Some(fd)
    } else {
        None
    }
}

/// MTE 标签无关的 4 KiB 宿主内存安全读取：读满全部 4096 字节才返回 `true`。
pub(crate) fn read_host_page_4k_safe(
    tagged_page: u64,
    canonical_page: u64,
    host_ptr: Option<*const u8>,
    mte_enabled: bool,
    out: &mut [u8; RCAP_PAGE_SIZE],
) -> bool {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        if let Some(fd) = proc_self_mem_fd() {
            let mut off = 0usize;
            let mut last_errno: Option<i32> = None;
            let mut hit_eof = false;
            while off < RCAP_PAGE_SIZE {
                let n = unsafe {
                    libc::pread(
                        fd,
                        out.as_mut_ptr().add(off) as *mut libc::c_void,
                        RCAP_PAGE_SIZE - off,
                        (canonical_page.wrapping_add(off as u64)) as libc::off_t,
                    )
                };
                if n <= 0 {
                    if n < 0 {
                        let err_no = std::io::Error::last_os_error().raw_os_error();
                        if err_no == Some(libc::EINTR) {
                            continue;
                        }
                        last_errno = err_no;
                    } else {
                        hit_eof = true;
                    }
                    break;
                }
                off += n as usize;
            }
            if off == RCAP_PAGE_SIZE {
                return true;
            }
            // 若 `/proc/self/mem` 可访问且明确返回内存缺页/不可读错误（如 EIO/EFAULT/EOF），
            // 直接返回 false，绝不跌落到裸指针 copy_nonoverlapping 引发 SIGSEGV 或浪费 pipe2！
            if hit_eof
                || !matches!(
                    last_errno,
                    Some(libc::EACCES) | Some(libc::EPERM) | Some(libc::EBADF)
                )
            {
                return false;
            }
        }
    }

    if mte_enabled || is_process_mte_enabled() {
        // 回退路径：若 `/proc/self/mem` 不可用，退回 pipe2 安全读（带标签优先）
        if safe_read_host_bytes(tagged_page, out) == RCAP_PAGE_SIZE {
            return true;
        }
        return tagged_page != canonical_page
            && safe_read_host_bytes(canonical_page, out) == RCAP_PAGE_SIZE;
    }

    if let Some(ptr) = host_ptr {
        if !ptr.is_null() {
            // SAFETY: 非 MTE 且调用方已校验 VMA 可读或自管缓冲
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), RCAP_PAGE_SIZE);
            }
            return true;
        }
    }
    safe_read_host_bytes(canonical_page, out) == RCAP_PAGE_SIZE
}

/// 读取当前线程宿主 AArch64 `FPCR` 与 `FPSR`（非 aarch64 平台返回 0）。
#[inline]
pub(crate) fn read_host_fpcr_fpsr() -> (u64, u64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let fpcr: u64;
        let fpsr: u64;
        std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
        std::arch::asm!("mrs {}, fpsr", out(reg) fpsr, options(nomem, nostack, preserves_flags));
        (fpcr, fpsr)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (0, 0)
    }
}

/// 从疑似 `JNIEnv*` 指针安全探测 `JNINativeInterface` vtable 槽位映射（0..=232）。
/// 严格校验 `slots[0..4] == 0`、`got >= 200 * 8` 且采样函数指针位于可执行 VMA，杜绝 C++ vtable 误判。
pub(crate) fn probe_jni_vtable(
    raw_x0: u64,
    class_name: &str,
    method_name: &str,
    method_sig: &str,
) -> Option<CaptureJniMeta> {
    let canonical_env = untag_tbi(raw_x0);
    if !(RCAP_MIN_VA..RCAP_MAX_CANONICAL_VA).contains(&canonical_env) || (canonical_env & 7) != 0 {
        return None;
    }
    let mut vtable_ptr_bytes = [0u8; 8];
    if safe_read_host_bytes(raw_x0, &mut vtable_ptr_bytes) < 8 {
        return None;
    }
    let raw_vtable_ptr = u64::from_le_bytes(vtable_ptr_bytes);
    let canonical_vtable = untag_tbi(raw_vtable_ptr);
    if !(RCAP_MIN_VA..RCAP_MAX_CANONICAL_VA).contains(&canonical_vtable)
        || (canonical_vtable & 7) != 0
    {
        return None;
    }

    let mut raw_slots = vec![0u8; JNI_VTABLE_PROBE_SLOTS * 8];
    let got = safe_read_host_bytes(raw_vtable_ptr, &mut raw_slots);
    if got < 200 * 8 {
        return None;
    }

    // 1. JNI 规范：slots[0..4] 为 reserved0..3，ART JNINativeInterface 恒为 NULL
    for idx in 0..4 {
        let p = u64::from_le_bytes(raw_slots[idx * 8..(idx + 1) * 8].try_into().unwrap());
        if p != 0 {
            return None;
        }
    }

    // 2. 校验高频 JNI 槽（4..20）位于可执行宿主 VMA
    let mut valid_exec_ptrs = 0usize;
    let mut slots = Vec::with_capacity(JNI_VTABLE_PROBE_SLOTS);
    let max_slots = got / 8;
    for idx in 4..max_slots {
        let p = u64::from_le_bytes(raw_slots[idx * 8..(idx + 1) * 8].try_into().unwrap());
        let cp = untag_tbi(p);
        if (RCAP_MIN_VA..RCAP_MAX_CANONICAL_VA).contains(&cp) && (cp & 3) == 0 {
            if idx < 20 && query_host_region(cp).is_some_and(|r| r.executable) {
                valid_exec_ptrs += 1;
            }
            slots.push((idx as u16, cp));
        }
    }
    if valid_exec_ptrs < 10 {
        return None;
    }
    Some(CaptureJniMeta {
        jni_env_ptr: raw_x0,
        art_vtable_ptr: raw_vtable_ptr,
        art_vtable_slots: slots,
        class_name: class_name.to_string(),
        method_name: method_name.to_string(),
        method_sig: method_sig.to_string(),
    })
}

/// 单次模拟调用期间活跃的 `.rcap` 捕获状态（完全线程私有，无锁）。
pub(crate) struct ReplayCaptureState {
    pub(crate) meta: CaptureMeta,
    pub(crate) entry_cpu: CaptureCpuState,
    pub(crate) modules: Vec<CaptureModule>,
    pub(crate) jni_meta: Option<CaptureJniMeta>,
    pub(crate) vtable_fn_to_slot: HashMap<u64, u16>,
    /// 首次触碰前抓取的原始 4 KiB 页（canonical_page -> CapturePage）
    initial_pages: HashMap<u64, CapturePage>,
    /// 本次调用已捕获过（不论归属 `initial_pages` 还是事件 `new_pages`）的 canonical 页集合
    ever_captured: HashSet<u64>,
    /// 所有已知可写页的最新镜像（用于逃逸/SVC 前后 diff）
    shadow_writable: HashMap<u64, [u8; RCAP_PAGE_SIZE]>,
    /// 观测到的 TBI 标签页别名（tagged_uc_page -> canonical_page）
    tbi_aliases: HashMap<u64, u64>,
    /// 由 `SYS_MMAP`/`SYS_MREMAP`/`SYS_MUNMAP` 标记的待首次触碰重映射区间：`(start, end, event_idx)`
    pending_remapped_ranges: Vec<(u64, u64, usize)>,
    /// 独立模拟栈区间与观测到的最小 SP
    stack_base: u64,
    stack_top: u64,
    min_sp_seen: u64,
    /// 已捕获的有序边界事件
    events: Vec<CaptureEvent>,
    next_seq: u64,
    /// 在 `capture_only`（BinaryTracer 关闭）模式下独立统计已执行指令数
    pub(crate) executed_insns: u64,
    max_bytes: usize,
    approx_bytes: usize,
    pub(crate) size_limit_hit: bool,
    pub(crate) mte_enabled: bool,
}

impl ReplayCaptureState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        meta: CaptureMeta,
        entry_cpu: CaptureCpuState,
        modules: Vec<CaptureModule>,
        jni_meta: Option<CaptureJniMeta>,
        stack_base: u64,
        stack_top: u64,
        emu_sp: u64,
        scs_base: u64,
        scs_size: u64,
        max_bytes: usize,
    ) -> Self {
        let mut vtable_fn_to_slot = HashMap::new();
        if let Some(ref jm) = jni_meta {
            for &(slot, addr) in &jm.art_vtable_slots {
                vtable_fn_to_slot.entry(addr).or_insert(slot);
            }
        }
        let mte_enabled = meta.mte_enabled;
        let scs_end = scs_base.saturating_add(scs_size);
        let mut st = Self {
            meta,
            entry_cpu,
            modules,
            jni_meta,
            vtable_fn_to_slot,
            initial_pages: HashMap::with_capacity(64),
            ever_captured: HashSet::with_capacity(64),
            shadow_writable: HashMap::with_capacity(64),
            tbi_aliases: HashMap::new(),
            pending_remapped_ranges: Vec::new(),
            stack_base,
            stack_top,
            min_sp_seen: untag_tbi(emu_sp),
            events: Vec::new(),
            next_seq: 0,
            executed_insns: 0,
            max_bytes: max_bytes.max(1024 * 1024),
            approx_bytes: 0,
            size_limit_hit: false,
            mte_enabled,
        };
        // 入口快照模拟栈活跃页 [align_down_4k(emu_sp)..stack_top] 与全部 4 页 SCS（全零页编码仅占 0 字节）
        let sp_page = align_down_4k(untag_tbi(emu_sp)).max(stack_base);
        let mut p = sp_page;
        while p < stack_top {
            st.snapshot_pinned_rw_page(p);
            p = p.saturating_add(RCAP_PAGE_SIZE as u64);
        }
        let mut sp_scs = align_down_4k(scs_base);
        while sp_scs < scs_end {
            st.snapshot_pinned_rw_page(sp_scs);
            sp_scs = sp_scs.saturating_add(RCAP_PAGE_SIZE as u64);
        }
        st
    }

    fn snapshot_pinned_rw_page(&mut self, canonical_page: u64) {
        if !(RCAP_MIN_VA..RCAP_MAX_CANONICAL_VA).contains(&canonical_page) {
            return;
        }
        let mut buf = [0u8; RCAP_PAGE_SIZE];
        // SAFETY: 独立自管非 MTE GuardedBuffer 页有效且 4KB 对齐
        unsafe {
            std::ptr::copy_nonoverlapping(
                canonical_page as *const u8,
                buf.as_mut_ptr(),
                RCAP_PAGE_SIZE,
            );
        }
        let page = CapturePage::from_array(
            canonical_page,
            RCAP_PERM_READ | RCAP_PERM_WRITE,
            false,
            &buf,
        );
        self.approx_bytes = self.approx_bytes.saturating_add(page.data.len() + 32);
        self.initial_pages.insert(canonical_page, page);
        self.ever_captured.insert(canonical_page);
        self.shadow_writable.insert(canonical_page, buf);
    }

    /// 检查 `canonical` 是否落在待首触重映射区间内，若命中返回对应事件索引。
    fn find_pending_remap_event(&self, canonical: u64) -> Option<usize> {
        self.pending_remapped_ranges
            .iter()
            .rev()
            .find(|&&(s, e, _)| canonical >= s && canonical < e)
            .map(|&(_, _, idx)| idx)
    }

    /// 在 `uc.mem_map_ptr` 之前调用：按需抓取未见过页或重映射页的 4 KiB 写前原始镜像，并记录 TBI 别名。
    pub(crate) fn on_before_map_page(
        &mut self,
        uc_page: u64,
        host_ptr: *const u8,
        perms: Prot,
        is_shadow: bool,
        shadow_bytes: Option<&[u8; RCAP_PAGE_SIZE]>,
    ) {
        let canonical = align_down_4k(untag_tbi(uc_page));
        if !(RCAP_MIN_VA..RCAP_MAX_CANONICAL_VA).contains(&canonical) {
            return;
        }
        if uc_page != canonical && !self.tbi_aliases.contains_key(&uc_page) {
            if !self.size_limit_hit
                && self.tbi_aliases.len() < MAX_RCAP_ALIASES
                && self.approx_bytes.saturating_add(16) <= self.max_bytes
            {
                self.approx_bytes = self.approx_bytes.saturating_add(16);
                self.tbi_aliases.insert(uc_page, canonical);
            } else {
                self.size_limit_hit = true;
            }
        }
        let rcap_perms = prot_to_rcap_perms(perms);

        // 1. 优先检查是否属于 SVC mmap/mremap/munmap 后的新/重映射页（必须在检查 initial_pages 之前！）
        if let Some(ev_idx) = self.find_pending_remap_event(canonical) {
            let already_in_ev = self.events.get_mut(ev_idx).is_some_and(|ev| {
                let vec = match ev {
                    CaptureEvent::NativeEscape(e) => &mut e.new_pages,
                    CaptureEvent::Svc(e) => &mut e.new_pages,
                };
                if let Some(existing) = vec.iter_mut().find(|p| p.canonical_addr == canonical) {
                    existing.perms |= rcap_perms;
                    true
                } else {
                    false
                }
            });
            if already_in_ev {
                if !is_shadow
                    && (rcap_perms & RCAP_PERM_WRITE) != 0
                    && !self.shadow_writable.contains_key(&canonical)
                {
                    let mut buf = [0u8; RCAP_PAGE_SIZE];
                    let ok = if let Some(sb) = shadow_bytes {
                        buf.copy_from_slice(sb);
                        true
                    } else {
                        read_host_page_4k_safe(
                            uc_page,
                            canonical,
                            Some(host_ptr),
                            self.mte_enabled,
                            &mut buf,
                        )
                    };
                    if ok {
                        self.shadow_writable.insert(canonical, buf);
                    }
                }
                return;
            }
            if !self.size_limit_hit {
                let mut buf = [0u8; RCAP_PAGE_SIZE];
                let ok = if let Some(sb) = shadow_bytes {
                    buf.copy_from_slice(sb);
                    true
                } else {
                    read_host_page_4k_safe(
                        uc_page,
                        canonical,
                        Some(host_ptr),
                        self.mte_enabled,
                        &mut buf,
                    )
                };
                if ok {
                    let page = CapturePage::from_array(canonical, rcap_perms, is_shadow, &buf);
                    let add_bytes = page.data.len() + 32;
                    let ev_pages_len = self.events.get(ev_idx).map_or(0, |ev| match ev {
                        CaptureEvent::NativeEscape(e) => e.new_pages.len(),
                        CaptureEvent::Svc(e) => e.new_pages.len(),
                    });
                    if ev_pages_len < MAX_RCAP_PAGES
                        && self.approx_bytes.saturating_add(add_bytes) <= self.max_bytes
                    {
                        self.approx_bytes = self.approx_bytes.saturating_add(add_bytes);
                        if let Some(ev) = self.events.get_mut(ev_idx) {
                            let target_vec = match ev {
                                CaptureEvent::NativeEscape(e) => &mut e.new_pages,
                                CaptureEvent::Svc(e) => &mut e.new_pages,
                            };
                            target_vec.push(page);
                        }
                        self.ever_captured.insert(canonical);
                        if !is_shadow && (rcap_perms & RCAP_PERM_WRITE) != 0 {
                            self.shadow_writable.insert(canonical, buf);
                        }
                    } else {
                        self.size_limit_hit = true;
                    }
                }
            }
            return;
        }

        // 2. 已捕获页（initial_pages 或早先事件页）：只允许为 initial_pages 升级首次权限并补充可写影子基线
        if self.ever_captured.contains(&canonical) {
            if let Some(existing) = self.initial_pages.get_mut(&canonical) {
                existing.perms |= rcap_perms;
            }
            if !is_shadow
                && (rcap_perms & RCAP_PERM_WRITE) != 0
                && !self.shadow_writable.contains_key(&canonical)
                && !self.size_limit_hit
            {
                let mut buf = [0u8; RCAP_PAGE_SIZE];
                if read_host_page_4k_safe(
                    uc_page,
                    canonical,
                    Some(host_ptr),
                    self.mte_enabled,
                    &mut buf,
                ) {
                    self.shadow_writable.insert(canonical, buf);
                }
            }
            return;
        }

        if self.size_limit_hit {
            return;
        }

        let mut buf = [0u8; RCAP_PAGE_SIZE];
        if let Some(sb) = shadow_bytes {
            buf.copy_from_slice(sb);
        } else if !read_host_page_4k_safe(
            uc_page,
            canonical,
            Some(host_ptr),
            self.mte_enabled,
            &mut buf,
        ) {
            return;
        }

        let page = CapturePage::from_array(canonical, rcap_perms, is_shadow, &buf);
        let add_bytes = page.data.len() + 32;
        if self.initial_pages.len() >= MAX_RCAP_PAGES
            || self.approx_bytes.saturating_add(add_bytes) > self.max_bytes
        {
            self.size_limit_hit = true;
            return;
        }
        self.approx_bytes = self.approx_bytes.saturating_add(add_bytes);
        self.initial_pages.insert(canonical, page);
        self.ever_captured.insert(canonical);
        if !is_shadow && (rcap_perms & RCAP_PERM_WRITE) != 0 {
            self.shadow_writable.insert(canonical, buf);
        }
    }

    /// 每次进入 `NativeEscape` / `SVC` 前调用：扩展模拟栈低水位（含传入栈指针参数）并将全部可写页同步到宿主最新状态。
    pub(crate) fn sync_before_boundary(&mut self, uc_sp: u64, hint_ptrs: &[u64]) {
        if self.size_limit_hit {
            return;
        }
        let mut target_low = self.min_sp_seen;
        let sp_c = untag_tbi(uc_sp);
        if sp_c >= self.stack_base && sp_c <= self.stack_top && sp_c < target_low {
            target_low = sp_c;
        }
        for &ptr in hint_ptrs {
            let pc = untag_tbi(ptr);
            if pc >= self.stack_base && pc <= self.stack_top && pc < target_low {
                target_low = pc;
            }
        }
        if target_low < self.min_sp_seen {
            let old_page = align_down_4k(self.min_sp_seen);
            let new_page = align_down_4k(target_low).max(self.stack_base);
            self.min_sp_seen = target_low;
            let mut p = new_page;
            while p < old_page {
                if !self.initial_pages.contains_key(&p) {
                    if self.initial_pages.len() >= MAX_RCAP_PAGES {
                        self.size_limit_hit = true;
                        break;
                    }
                    self.initial_pages.insert(
                        p,
                        CapturePage {
                            canonical_addr: p,
                            perms: RCAP_PERM_READ | RCAP_PERM_WRITE,
                            is_shadow: false,
                            data: Vec::new(),
                        },
                    );
                }
                self.ever_captured.insert(p);
                self.shadow_writable
                    .entry(p)
                    .or_insert([0u8; RCAP_PAGE_SIZE]);
                p = p.saturating_add(RCAP_PAGE_SIZE as u64);
            }
        }

        // 先读入临时缓冲再覆盖，绝不在短读/MTE 失败时破坏影子基线！
        let mut tmp = [0u8; RCAP_PAGE_SIZE];
        let mte = self.mte_enabled;
        for (&canonical_page, buf) in &mut self.shadow_writable {
            if read_host_page_4k_safe(canonical_page, canonical_page, None, mte, &mut tmp) {
                *buf = tmp;
            }
        }
    }

    /// 每次退出 `NativeEscape` / `SVC` 后调用：MTE 安全对比宿主内存并提取紧凑字节写补丁。
    pub(crate) fn diff_after_boundary(&mut self) -> Vec<CaptureMemPatch> {
        if self.size_limit_hit {
            return Vec::new();
        }
        let mut patches = Vec::new();
        let mut after = [0u8; RCAP_PAGE_SIZE];
        let mut pages: Vec<u64> = self.shadow_writable.keys().copied().collect();
        pages.sort_unstable();
        let mte = self.mte_enabled;
        for canonical_page in pages {
            if patches.len() >= MAX_RCAP_PATCHES_PER_EVENT {
                self.size_limit_hit = true;
                break;
            }
            if !read_host_page_4k_safe(canonical_page, canonical_page, None, mte, &mut after) {
                continue;
            }
            if let Some(before) = self.shadow_writable.get_mut(&canonical_page) {
                if *before != after {
                    let prev_len = patches.len();
                    diff_page_bytes(canonical_page, before, &after, &mut patches);
                    let page_patches = patches.len().saturating_sub(prev_len);
                    // 单页出现高碎片写（>64 段）或将触及编解码器硬上限时，折叠为单条 4 KiB 整页补丁
                    if page_patches > 64 || patches.len() > MAX_RCAP_PATCHES_PER_EVENT {
                        patches.truncate(prev_len);
                        patches.push(CaptureMemPatch {
                            canonical_addr: canonical_page,
                            bytes: after.to_vec(),
                        });
                    }
                    *before = after;
                    let added: usize = patches[prev_len..].iter().map(|p| p.bytes.len() + 16).sum();
                    self.approx_bytes = self.approx_bytes.saturating_add(added);
                    if self.approx_bytes > self.max_bytes {
                        self.size_limit_hit = true;
                        break;
                    }
                }
            }
        }
        patches
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_escape(
        &mut self,
        insn_count: u64,
        caller_pc: u64,
        target_pc: u64,
        lr: u64,
        symbol: Option<String>,
        lib_name: Option<String>,
        args_x: [u64; 9],
        args_q: [[u64; 2]; 8],
        ret_x: [u64; 9],
        ret_q: [[u64; 2]; 8],
        ret_nzcv: u64,
        mem_writes: Vec<CaptureMemPatch>,
        nonlocal_return: bool,
    ) {
        if self.size_limit_hit || self.events.len() >= MAX_RECORDED_EVENTS {
            self.size_limit_hit = true;
            return;
        }
        let ev_bytes = 256
            + symbol.as_ref().map(|s| s.len()).unwrap_or(0)
            + lib_name.as_ref().map(|s| s.len()).unwrap_or(0);
        if self.approx_bytes.saturating_add(ev_bytes) > self.max_bytes {
            self.size_limit_hit = true;
            return;
        }
        self.approx_bytes = self.approx_bytes.saturating_add(ev_bytes);

        let canonical_target = untag_tbi(target_pc);
        let jni_slot = self.vtable_fn_to_slot.get(&canonical_target).copied();
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push(CaptureEvent::NativeEscape(Box::new(
            CaptureNativeEscape {
                seq,
                insn_count,
                caller_pc,
                target_pc: canonical_target,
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
                new_pages: Vec::new(),
                nonlocal_return,
            },
        )));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_svc(
        &mut self,
        insn_count: u64,
        svc_pc: u64,
        nr: u64,
        args_x: [u64; 6],
        ret_x0: u64,
        mem_writes: Vec<CaptureMemPatch>,
        terminate: bool,
    ) {
        if self.size_limit_hit || self.events.len() >= MAX_RECORDED_EVENTS {
            self.size_limit_hit = true;
            return;
        }
        if self.approx_bytes.saturating_add(160) > self.max_bytes {
            self.size_limit_hit = true;
            return;
        }
        self.approx_bytes = self.approx_bytes.saturating_add(160);

        let ev_idx = self.events.len();
        let mut vm_ops = Vec::new();
        let ret_ok = (ret_x0 as i64) >= 0;
        if ret_ok {
            match nr {
                SYS_MMAP => {
                    let addr = align_down_4k(untag_tbi(ret_x0));
                    let len = align_up_os_page(args_x[1]);
                    let prot = linux_prot_to_rcap_perms(args_x[2]);
                    let end = addr.saturating_add(len);
                    if addr >= RCAP_MIN_VA && len > 0 && end <= RCAP_MAX_CANONICAL_VA {
                        // 跳过 Android Scudo/ART 常见的 PROT_NONE 大虚拟地址保留区与超大映射，
                        // 实际被后续 mprotect + 访存触碰的页仍会通过 pending_remapped_ranges 懒抓进 new_pages
                        if prot != 0 && len <= MAX_RCAP_VM_OP_LEN {
                            vm_ops.push(CaptureVmOp::Mmap { addr, len, prot });
                        }
                        // 兼容 MAP_FIXED 覆盖已有页：移出旧 shadow 并标记为待重映射区间
                        self.shadow_writable.retain(|&p, _| p < addr || p >= end);
                        self.pending_remapped_ranges.push((addr, end, ev_idx));
                    }
                }
                SYS_MUNMAP => {
                    let addr = align_down_4k(untag_tbi(args_x[0]));
                    let len = align_up_os_page(args_x[1]);
                    let end = addr.saturating_add(len);
                    if addr >= RCAP_MIN_VA && len > 0 && end <= RCAP_MAX_CANONICAL_VA {
                        if len <= MAX_RCAP_VM_OP_LEN {
                            vm_ops.push(CaptureVmOp::Munmap { addr, len });
                        }
                        // 使用 retain 而非逐 4K 页插 HashSet，杜绝大区间 unmap OOM
                        self.shadow_writable.retain(|&p, _| p < addr || p >= end);
                        self.pending_remapped_ranges.push((addr, end, ev_idx));
                    }
                }
                SYS_MPROTECT => {
                    let addr = align_down_4k(untag_tbi(args_x[0]));
                    let len = align_up_os_page(args_x[1]);
                    let end = addr.saturating_add(len);
                    let prot = linux_prot_to_rcap_perms(args_x[2]);
                    if addr >= RCAP_MIN_VA && len > 0 && end <= RCAP_MAX_CANONICAL_VA {
                        if len <= MAX_RCAP_VM_OP_LEN {
                            vm_ops.push(CaptureVmOp::Mprotect { addr, len, prot });
                        }
                        if (prot & RCAP_PERM_WRITE) == 0 {
                            self.shadow_writable.retain(|&p, _| p < addr || p >= end);
                        } else {
                            // RO -> RW 升级：把已捕获区间内页纳入 shadow_writable，防止后续逃逸写入漏 diff
                            let mte = self.mte_enabled;
                            let to_add: Vec<u64> = self
                                .ever_captured
                                .iter()
                                .copied()
                                .filter(|&p| {
                                    p >= addr
                                        && p < end
                                        && !self.shadow_writable.contains_key(&p)
                                })
                                .collect();
                            let mut tmp = [0u8; RCAP_PAGE_SIZE];
                            for p in to_add {
                                if read_host_page_4k_safe(p, p, None, mte, &mut tmp) {
                                    self.shadow_writable.insert(p, tmp);
                                }
                            }
                        }
                    }
                }
                SYS_MREMAP => {
                    let old_addr = align_down_4k(untag_tbi(args_x[0]));
                    let old_len = align_up_os_page(args_x[1]);
                    let new_len = align_up_os_page(args_x[2]);
                    let new_addr = align_down_4k(untag_tbi(ret_x0));
                    let old_end = old_addr.saturating_add(old_len);
                    let new_end = new_addr.saturating_add(new_len);
                    if old_addr >= RCAP_MIN_VA
                        && new_addr >= RCAP_MIN_VA
                        && new_len > 0
                        && old_end <= RCAP_MAX_CANONICAL_VA
                        && new_end <= RCAP_MAX_CANONICAL_VA
                    {
                        if old_len <= MAX_RCAP_VM_OP_LEN && new_len <= MAX_RCAP_VM_OP_LEN {
                            vm_ops.push(CaptureVmOp::Mremap {
                                old_addr,
                                old_len,
                                new_addr,
                                new_len,
                            });
                        }
                        self.shadow_writable.retain(|&p, _| {
                            (p < old_addr || p >= old_end) && (p < new_addr || p >= new_end)
                        });
                        if old_len > 0 && (old_addr != new_addr || old_len != new_len) {
                            self.pending_remapped_ranges
                                .push((old_addr, old_end, ev_idx));
                        }
                        self.pending_remapped_ranges
                            .push((new_addr, new_end, ev_idx));
                    }
                }
                _ => {}
            }
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push(CaptureEvent::Svc(Box::new(CaptureSvcEvent {
            seq,
            insn_count,
            svc_pc,
            nr,
            args_x,
            ret_x0,
            mem_writes,
            vm_ops,
            new_pages: Vec::new(),
            terminate,
        })));
    }

    /// 结束本次捕获并构造确定性排序的 `CaptureArchive`。
    pub(crate) fn finish(
        mut self,
        exit_cpu: Option<CaptureExitState>,
        terminated_reason: CaptureTerminatedReason,
        terminated_detail: String,
    ) -> CaptureArchive {
        let mut detail = terminated_detail;
        self.meta.terminated_reason = if self.size_limit_hit
            && terminated_reason == CaptureTerminatedReason::NormalReturn
        {
            CaptureTerminatedReason::CaptureSizeLimit
        } else {
            if self.size_limit_hit {
                if !detail.is_empty() {
                    detail.push(' ');
                }
                detail.push_str("[truncated: capture_max_bytes reached]");
            }
            terminated_reason
        };
        self.meta.terminated_detail = detail;

        let mut initial_pages: Vec<CapturePage> = self.initial_pages.into_values().collect();
        initial_pages.sort_unstable_by_key(|p| p.canonical_addr);

        let mut tbi_aliases: Vec<(u64, u64)> = self.tbi_aliases.into_iter().collect();
        tbi_aliases.sort_unstable_by_key(|&(tagged, _)| tagged);

        CaptureArchive {
            meta: self.meta,
            entry_cpu: self.entry_cpu,
            exit_cpu,
            modules: self.modules,
            initial_pages,
            tbi_aliases,
            jni_meta: self.jni_meta,
            events: self.events,
        }
    }
}
