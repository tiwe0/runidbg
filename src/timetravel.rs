//! `.rtape` 二期时间旅行引擎（Time-Travel Debugging）
//!
//! 架构组成：
//! - `EventLogBus`：轻量共享总线，原子维护 `cur_insn`，在录制/回放期间零侵入拦截
//!   `VirtualFs::current_clock_ns`、宿主机 `sysroot_mounts` 读取以及 `JniHandler` 外部回调；
//! - `RecordJniHandler` / `ReplayJniHandler`：自动包装任意业务 `JniHandler`（含 `JsJniHandler`），
//!   录制紧凑 `ObjectTableDelta` + `JValue`，回放时 **无需原 JS 运行时** 即可 bit-exact 还原所有对象句柄；
//! - `TimeTravelRecorder`：挂在 Unicorn `code_hook` 上，首条指令自动捕获 `BASE` 关键帧（完整保留
//!   `prepare_call` 后的 `PC`/`SP`/`LR`/`X0..X7`），每隔 `keyframe_interval` 指令自动打增量 4KB 脏页关键帧并
//!   记录精确 `keyframe_event_offsets`；
//! - `TimeTravelPlayer`：加载含 `EVENT_LOG` 的 `.rtape` 文件，内置 **LRU 关键帧缓存 + 微快照环（Micro-Snapshot Ring）**
//!   支持毫秒级 `seek_insn`、亚毫秒级连续 `step_backward(1)`、以及基于关键帧窗口倒序扫描的 `continue_backward` 与
//!   反向内存观察点（`WatchKind::Write / Read / Access`）。

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use unicorn_engine::unicorn_const::{MemType, Prot};
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{capture_generic_context, BackendKind, BackendWithData, CpuBackend, CpuEngine};
use crate::capture::{align_down_4k, untag_tbi, CapturePage, CaptureVmOp, RCAP_PAGE_SIZE};
use crate::capture_replay::{rcap_perms_to_prot, OwnedPage};
use crate::cpu::{CpuContext, RET_MAGIC_ADDR};
use crate::emulator::{AndroidEmulator, EmuState};
use crate::error::{EmuError, EmuResult};
use crate::jni::handler::{DefaultJniHandler, JniContext, JniHandler};
use crate::jni::types::{FieldDesc, JObjectRef, JValue, MethodDesc, ObjectTableDelta};
use crate::loader::linker::{DynamicLinker, LinkerTapeState};
use crate::loader::trampoline::TrampolineTapeState;
use crate::os::vfs::VfsTapeState;
use crate::snapshot::EmuSnapshot;
use crate::tape::{
    is_zero_page, ReplayEvent, Tape, TapeEventLog, TapeFullState, TapeMeta, TapeSummary,
    EVENT_FLAG_CAPTURE_EXT,
};

/// 录制标志位
pub const TT_FLAG_CAPTURE_CLOCK: u32 = 1 << 0;
pub const TT_FLAG_CAPTURE_JNI: u32 = 1 << 1;
pub const TT_FLAG_CAPTURE_HOST_FS: u32 = 1 << 2;

/// 时间旅行录制配置
#[derive(Debug, Clone)]
pub struct RecordConfig {
    /// 自动插入增量关键帧的指令间隔（默认 100,000 条指令；0 表示仅存首尾两帧）
    pub keyframe_interval: u64,
    /// 最大允许录制指令数（0 表示不限）
    pub max_insns: u64,
    /// 是否捕获外部 `JniHandler` 回调（默认 true，实现离线脱离 JS 回放）
    pub capture_jni: bool,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            keyframe_interval: 100_000,
            max_insns: 0,
            capture_jni: true,
        }
    }
}

/// 内存观察点类型（与 GDB RSP `Z2`/`Z3`/`Z4` 一一对应）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchKind {
    /// 写观察点（GDB `Z2`）
    Write,
    /// 读观察点（GDB `Z3`）
    Read,
    /// 读写访问观察点（GDB `Z4`）
    Access,
}

/// 内存观察点定义
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Watchpoint {
    pub addr: u64,
    pub len: u64,
    pub kind: WatchKind,
}

impl Watchpoint {
    #[inline]
    pub fn matches(&self, access_addr: u64, access_size: usize, is_write: bool) -> bool {
        let kind_ok = match self.kind {
            WatchKind::Write => is_write,
            WatchKind::Read => !is_write,
            WatchKind::Access => true,
        };
        if !kind_ok {
            return false;
        }
        let wp_end = self.addr.saturating_add(self.len.max(1));
        let acc_end = access_addr.saturating_add((access_size.max(1)) as u64);
        access_addr < wp_end && acc_end > self.addr
    }
}

/// 时间旅行单步/继续/反向搜索停止原因
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TimeTravelStop {
    /// 到达目标指令计数（单步 / seek 完成）
    Step { insn: u64, pc: u64 },
    /// 命中执行断点
    Breakpoint { insn: u64, pc: u64 },
    /// 命中内存观察点（附带观察点命中地址、真实访存地址、类型与值）
    Watchpoint {
        insn: u64,
        pc: u64,
        /// 保证落在被触发观察点 `[wp.addr, wp.addr + wp.len)` 内的上报地址（供 GDB RSP 使用）
        addr: u64,
        /// 指令实际访问的起始地址
        access_addr: u64,
        size: usize,
        /// 被触发观察点的类型（`Write`/`Read`/`Access`，供 GDB 上报 `watch`/`rwatch`/`awatch`）
        kind: WatchKind,
        /// 该次访存的实际方向（`true` 为写，`false` 为读）
        is_write: bool,
        value: i64,
    },
    /// 到达录制历史起点（GDB 对应 `T05replaylog:begin;`）
    LogBegin { insn: u64, pc: u64 },
    /// 到达录制历史终点（GDB 对应 `T05replaylog:end;`）
    LogEnd { insn: u64, pc: u64 },
}

/// 内存观察点命中详情（供 JS / MCP / CLI / Web UI 结构化返回）
#[derive(Debug, Clone)]
pub struct WatchHit {
    pub insn: u64,
    pub pc: u64,
    pub addr: u64,
    pub size: usize,
    pub kind: WatchKind,
    pub is_write: bool,
    pub value: i64,
}

// ============================================================================
// 共享确定性事件总线（Record / Replay 双模式）
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BusMode {
    Record,
    Replay,
    /// Live Fork：脱离录制历史继续自由运行
    LiveFork,
}

struct EventBusInner {
    mode: BusMode,
    seq: u64,
    /// 录制模式使用的可变事件数组
    events: Vec<ReplayEvent>,
    /// 回放模式共享的只读事件日志（零拷贝共享，避免 3x RAM 放大）
    replay_log: Option<Arc<TapeEventLog>>,
    /// 重放期间指向事件数组的下一个待消费游标
    replay_cursor: usize,
    /// 录制期间缓存的只读宿主机文件（按虚拟路径去重）
    host_files: BTreeMap<String, Vec<u8>>,
    /// 录制期间记录的关键帧事件游标 `(kf_insn, events.len())`
    keyframe_event_offsets: Vec<(u64, u32)>,
    /// 录制期间命名的书签 `(insn, label)`
    bookmarks: Vec<(u64, String)>,
    /// `.rcap` 转换录制专用：返回哨兵与 TBI 标记
    capture_return_sentinel: u64,
    capture_tbi: bool,
}

impl EventBusInner {
    #[inline]
    fn replay_events(&self) -> &[ReplayEvent] {
        if let Some(ref log) = self.replay_log {
            &log.events
        } else {
            &self.events
        }
    }

    #[inline]
    fn replay_kf_offsets(&self) -> &[(u64, u32)] {
        if let Some(ref log) = self.replay_log {
            &log.keyframe_event_offsets
        } else {
            &self.keyframe_event_offsets
        }
    }
}

/// 线程安全的时间旅行事件总线（每指令仅原子读/加 1 次 `cur_insn`，极低频事件才加锁）
pub(crate) struct EventLogBus {
    cur_insn: AtomicU64,
    inner: Mutex<EventBusInner>,
}

impl EventLogBus {
    pub fn new_record() -> Self {
        Self {
            cur_insn: AtomicU64::new(0),
            inner: Mutex::new(EventBusInner {
                mode: BusMode::Record,
                seq: 0,
                events: Vec::new(),
                replay_log: None,
                replay_cursor: 0,
                host_files: BTreeMap::new(),
                keyframe_event_offsets: Vec::new(),
                bookmarks: Vec::new(),
                capture_return_sentinel: 0,
                capture_tbi: false,
            }),
        }
    }

    pub fn new_replay(log: Arc<TapeEventLog>) -> Self {
        let start_insn = log.start_insn;
        let sentinel = log.capture_return_sentinel;
        let tbi = log.capture_tbi;
        Self {
            cur_insn: AtomicU64::new(start_insn),
            inner: Mutex::new(EventBusInner {
                mode: BusMode::Replay,
                seq: 0,
                events: Vec::new(),
                replay_log: Some(log),
                replay_cursor: 0,
                host_files: BTreeMap::new(),
                keyframe_event_offsets: Vec::new(),
                bookmarks: Vec::new(),
                capture_return_sentinel: sentinel,
                capture_tbi: tbi,
            }),
        }
    }

    pub fn set_capture_ext(&self, return_sentinel: u64, tbi: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.capture_return_sentinel = return_sentinel;
            g.capture_tbi = tbi;
        }
    }

    #[inline]
    pub fn is_replaying(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.mode == BusMode::Replay)
            .unwrap_or(false)
    }

    #[inline]
    pub fn cur_insn(&self) -> u64 {
        self.cur_insn.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set_cur_insn(&self, insn: u64) {
        self.cur_insn.store(insn, Ordering::Relaxed);
    }

    #[inline]
    pub fn fetch_add_insn(&self) -> u64 {
        self.cur_insn.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    pub fn dec_insn_on_crash(&self) {
        let cur = self.cur_insn.load(Ordering::Relaxed);
        self.cur_insn.store(cur.saturating_sub(1), Ordering::Relaxed);
    }

    pub fn set_live_fork(&self, live: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.mode = if live { BusMode::LiveFork } else { BusMode::Replay };
        }
    }

    /// 录制模式下记录一次实时时钟读取
    pub fn record_clock_read(&self, ns: u64) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            let insn = self.cur_insn();
            g.events.push(ReplayEvent::ClockRead { insn, seq, ns });
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条 `ClockRead` 事件（绝不越界跳过其他类型事件）
    pub fn replay_clock_read(&self) -> Option<u64> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::ClockRead { ns, .. }) = g.replay_events().get(idx) {
            let val = *ns;
            g.replay_cursor = idx + 1;
            return Some(val);
        }
        None
    }

    /// 录制模式下缓存命中只读宿主机 `sysroot_mounts` 的文件内容
    pub fn record_host_file(&self, guest_path: &str, data: &[u8]) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            g.host_files
                .entry(guest_path.to_string())
                .or_insert_with(|| data.to_vec());
        }
    }

    /// 录制模式下记录一次 JNI 回调返回值与 `ObjectTableDelta`
    pub fn record_jni_callback(&self, ret: JValue, delta: ObjectTableDelta) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            let insn = self.cur_insn();
            g.events.push(ReplayEvent::JniCallback {
                insn,
                seq,
                ret,
                delta: Box::new(delta),
            });
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条 `JniCallback` 事件（绝不跳过其他类型事件）
    pub fn replay_jni_callback(&self) -> Option<(JValue, ObjectTableDelta)> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::JniCallback { ret, delta, .. }) = g.replay_events().get(idx) {
            let out = (*ret, (**delta).clone());
            g.replay_cursor = idx + 1;
            return Some(out);
        }
        None
    }

    /// 录制模式下记录 `.rcap` 转换而来的外部逃逸/SVC 边界返回（含新增页与 VM 拓扑变更）
    #[allow(clippy::too_many_arguments)]
    pub fn record_external_escape(
        &self,
        target_pc: u64,
        is_svc: bool,
        terminate: bool,
        ret_x: [u64; 9],
        ret_q: [[u64; 2]; 8],
        ret_nzcv: u64,
        writes: Vec<(u64, Vec<u8>)>,
        new_pages: Vec<CapturePage>,
        vm_ops: Vec<CaptureVmOp>,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            if g.mode != BusMode::Record {
                return;
            }
            let seq = g.seq;
            g.seq += 1;
            let insn = self.cur_insn();
            g.events
                .push(ReplayEvent::ExternalEscape(Box::new(
                    crate::tape::ExternalEscapeEvent {
                        insn,
                        seq,
                        target_pc,
                        is_svc,
                        terminate,
                        ret_x,
                        ret_q,
                        ret_nzcv,
                        writes,
                        new_pages,
                        vm_ops,
                    },
                )));
        }
    }

    /// 回放模式下严格按 `replay_cursor` 消费下一条匹配的 `ExternalEscape` 事件
    pub fn replay_external_escape(
        &self,
        target_pc: u64,
        is_svc: bool,
    ) -> Option<crate::tape::ExternalEscapeEvent> {
        let mut g = self.inner.lock().ok()?;
        if g.mode != BusMode::Replay {
            return None;
        }
        let idx = g.replay_cursor;
        if let Some(ReplayEvent::ExternalEscape(e)) = g.replay_events().get(idx) {
            if e.is_svc == is_svc && (!is_svc && crate::capture::untag_tbi(e.target_pc) == crate::capture::untag_tbi(target_pc) || is_svc && e.target_pc == target_pc) {
                let out = (**e).clone();
                g.replay_cursor = idx + 1;
                return Some(out);
            }
        }
        None
    }

    /// 关键帧捕获时记录精确的 `(kf_insn, events.len())` 锚点
    pub fn mark_keyframe_event_offset(&self, kf_insn: u64) {
        if let Ok(mut g) = self.inner.lock() {
            let ev_idx = u32::try_from(g.events.len()).unwrap_or(u32::MAX);
            g.keyframe_event_offsets.push((kf_insn, ev_idx));
        }
    }

    /// 录制模式下记录时间轴书签
    pub fn add_bookmark(&self, label: String) -> u64 {
        let insn = self.cur_insn();
        if let Ok(mut g) = self.inner.lock() {
            g.bookmarks.push((insn, label));
        }
        insn
    }

    /// 获取当前重放事件游标（供微快照环保存）
    pub fn replay_cursor(&self) -> usize {
        self.inner.lock().map(|g| g.replay_cursor).unwrap_or(0)
    }

    /// 设置重放事件游标（从关键帧或微快照恢复时调用）
    pub fn set_replay_cursor(&self, cursor: usize) {
        if let Ok(mut g) = self.inner.lock() {
            let max_len = g.replay_events().len();
            g.replay_cursor = cursor.min(max_len);
        }
    }

    /// 按关键帧 `kf_insn` 查找该帧对应的精确起始事件游标
    pub fn event_cursor_for_keyframe(&self, kf_insn: u64) -> usize {
        let Ok(g) = self.inner.lock() else {
            return 0;
        };
        let events = g.replay_events();
        if let Some(&(_, ev_idx)) = g
            .replay_kf_offsets()
            .iter()
            .rev()
            .find(|&&(ins, _)| ins == kf_insn)
        {
            return (ev_idx as usize).min(events.len());
        }
        // 回退：查找第一条 insn > kf_insn 的事件
        events.partition_point(|ev| {
            let ins = match ev {
                ReplayEvent::ClockRead { insn, .. }
                | ReplayEvent::JniCallback { insn, .. }
                | ReplayEvent::ExternalMemWrite { insn, .. } => *insn,
                ReplayEvent::ExternalEscape(e) => e.insn,
            };
            ins <= kf_insn
        })
    }

    /// 导出完整 `TapeEventLog`（录制结束时调用）
    pub fn export_event_log(&self, config: &RecordConfig) -> TapeEventLog {
        let g = self.inner.lock().expect("EventLogBus lock poisoned");
        let mut flags = TT_FLAG_CAPTURE_CLOCK | TT_FLAG_CAPTURE_HOST_FS;
        if config.capture_jni {
            flags |= TT_FLAG_CAPTURE_JNI;
        }
        if g.capture_return_sentinel != 0 || g.capture_tbi {
            flags |= EVENT_FLAG_CAPTURE_EXT;
        }
        TapeEventLog {
            timeline_version: crate::tape::EVENT_LOG_VERSION,
            start_insn: 0,
            end_insn: self.cur_insn(),
            keyframe_interval: config.keyframe_interval,
            record_flags: flags,
            bookmarks: g.bookmarks.clone(),
            keyframe_event_offsets: g.keyframe_event_offsets.clone(),
            host_files: g
                .host_files
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            events: g.events.clone(),
            capture_return_sentinel: g.capture_return_sentinel,
            capture_tbi: g.capture_tbi,
        }
    }
}

// ============================================================================
// JNI 录制 / 离线确定性回放包装器
// ============================================================================

pub(crate) type SharedJniHandlerSlot = Rc<RefCell<Option<Box<dyn JniHandler>>>>;

/// 录制模式 `JniHandler` 包装器：透传调用原业务 Handler，同时把返回值与 `ObjectTableDelta` 写入事件总线
pub(crate) struct RecordJniHandler {
    inner: SharedJniHandlerSlot,
    bus: Arc<EventLogBus>,
}

impl RecordJniHandler {
    pub fn new(inner: SharedJniHandlerSlot, bus: Arc<EventLogBus>) -> Self {
        Self { inner, bus }
    }

    fn record_call<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        to_jval: impl FnOnce(&R) -> JValue,
        default_val: R,
        f: impl FnOnce(&mut dyn JniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        let before = ctx.objects.clone();
        let ret = {
            let mut slot = self.inner.borrow_mut();
            if let Some(h) = slot.as_deref_mut() {
                f(h, ctx)
            } else {
                default_val
            }
        };
        let delta = ctx.objects.diff_since(&before);
        self.bus.record_jni_callback(to_jval(&ret), delta);
        ret
    }

    /// 静态字段读取专用录制：当未命中显式 Hook 且返回零/默认空值时录为 `JValue::Void`，
    /// 供离线回放区分“显式返回 0/false/null”与“未命中需跌落 DEX/Build/onUnhandled”。
    fn record_static_field_call<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        to_jval: impl FnOnce(&R) -> JValue,
        is_default: impl FnOnce(&R) -> bool,
        default_val: R,
        f: impl FnOnce(&mut dyn JniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        let before = ctx.objects.clone();
        let ret = {
            let mut slot = self.inner.borrow_mut();
            if let Some(h) = slot.as_deref_mut() {
                f(h, ctx)
            } else {
                default_val
            }
        };
        let explicit_hit = crate::jni::env::peek_last_jni_hook_id().is_some();
        let recorded = if !explicit_hit && is_default(&ret) {
            JValue::Void
        } else {
            to_jval(&ret)
        };
        let delta = ctx.objects.diff_since(&before);
        self.bus.record_jni_callback(recorded, delta);
        ret
    }
}

impl JniHandler for RecordJniHandler {
    fn has_class_hook(&self, class_name: &str) -> bool {
        self.inner
            .borrow()
            .as_deref()
            .is_some_and(|h| h.has_class_hook(class_name))
    }
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.find_class(c, name)
        })
    }
    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.call_object_method(c, obj, method, args)
        })
    }
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.call_static_object_method(c, class_name, method, args)
        })
    }
    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(ctx, |&v| JValue::Int(v), 0, |h, c| {
            h.call_int_method(c, obj, method, args)
        })
    }
    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(ctx, |&v| JValue::Long(v), 0, |h, c| {
            h.call_long_method(c, obj, method, args)
        })
    }
    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(ctx, |&v| JValue::Boolean(v), false, |h, c| {
            h.call_boolean_method(c, obj, method, args)
        })
    }
    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.call_void_method(c, obj, method, args)
        })
    }
    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.get_object_field(c, obj, field)
        })
    }
    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.record_static_field_call(
            ctx,
            |&r| JValue::Object(r),
            |r| r.is_null(),
            JObjectRef::NULL,
            |h, c| h.get_static_object_field(c, class_name, field),
        )
    }
    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.record_call(ctx, |&r| JValue::Object(r), JObjectRef::NULL, |h, c| {
            h.new_object(c, class_name, method, args)
        })
    }
    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.record_call(ctx, |&v| JValue::Boolean(v), false, |h, c| {
            h.call_static_boolean_method(c, class_name, method, args)
        })
    }
    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.record_call(ctx, |&v| JValue::Int(v), 0, |h, c| {
            h.call_static_int_method(c, class_name, method, args)
        })
    }
    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.record_call(ctx, |&v| JValue::Long(v), 0, |h, c| {
            h.call_static_long_method(c, class_name, method, args)
        })
    }
    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.call_static_void_method(c, class_name, method, args)
        })
    }
    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        self.record_call(ctx, |&v| JValue::Boolean(v), false, |h, c| {
            h.get_boolean_field(c, obj, field)
        })
    }
    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.record_call(ctx, |&v| JValue::Int(v), 0, |h, c| {
            h.get_int_field(c, obj, field)
        })
    }
    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        self.record_call(ctx, |&v| JValue::Long(v), 0, |h, c| {
            h.get_long_field(c, obj, field)
        })
    }
    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Boolean(v),
            |&v| !v,
            false,
            |h, c| h.get_static_boolean_field(c, class_name, field),
        )
    }
    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Int(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_int_field(c, class_name, field),
        )
    }
    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Long(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_long_field(c, class_name, field),
        )
    }
    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(ctx, |&v| JValue::Byte(v), 0, |h, c| {
            h.call_byte_method(c, obj, method, args)
        })
    }
    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(ctx, |&v| JValue::Char(v), 0, |h, c| {
            h.call_char_method(c, obj, method, args)
        })
    }
    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(ctx, |&v| JValue::Short(v), 0, |h, c| {
            h.call_short_method(c, obj, method, args)
        })
    }
    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(ctx, |&v| JValue::Float(v), 0.0, |h, c| {
            h.call_float_method(c, obj, method, args)
        })
    }
    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(ctx, |&v| JValue::Double(v), 0.0, |h, c| {
            h.call_double_method(c, obj, method, args)
        })
    }
    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.record_call(ctx, |&v| JValue::Byte(v), 0, |h, c| {
            h.call_static_byte_method(c, class_name, method, args)
        })
    }
    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.record_call(ctx, |&v| JValue::Char(v), 0, |h, c| {
            h.call_static_char_method(c, class_name, method, args)
        })
    }
    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.record_call(ctx, |&v| JValue::Short(v), 0, |h, c| {
            h.call_static_short_method(c, class_name, method, args)
        })
    }
    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.record_call(ctx, |&v| JValue::Float(v), 0.0, |h, c| {
            h.call_static_float_method(c, class_name, method, args)
        })
    }
    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.record_call(ctx, |&v| JValue::Double(v), 0.0, |h, c| {
            h.call_static_double_method(c, class_name, method, args)
        })
    }
    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        self.record_call(ctx, |&v| JValue::Byte(v), 0, |h, c| {
            h.get_byte_field(c, obj, field)
        })
    }
    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        self.record_call(ctx, |&v| JValue::Char(v), 0, |h, c| {
            h.get_char_field(c, obj, field)
        })
    }
    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        self.record_call(ctx, |&v| JValue::Short(v), 0, |h, c| {
            h.get_short_field(c, obj, field)
        })
    }
    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        self.record_call(ctx, |&v| JValue::Float(v), 0.0, |h, c| {
            h.get_float_field(c, obj, field)
        })
    }
    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        self.record_call(ctx, |&v| JValue::Double(v), 0.0, |h, c| {
            h.get_double_field(c, obj, field)
        })
    }
    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.set_field(c, obj, field, value)
        })
    }
    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Byte(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_byte_field(c, class_name, field),
        )
    }
    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Char(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_char_field(c, class_name, field),
        )
    }
    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Short(v),
            |&v| v == 0,
            0,
            |h, c| h.get_static_short_field(c, class_name, field),
        )
    }
    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Float(v),
            |&v| v.to_bits() == 0,
            0.0,
            |h, c| h.get_static_float_field(c, class_name, field),
        )
    }
    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        self.record_static_field_call(
            ctx,
            |&v| JValue::Double(v),
            |&v| v.to_bits() == 0,
            0.0,
            |h, c| h.get_static_double_field(c, class_name, field),
        )
    }
    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.record_call(ctx, |_| JValue::Void, (), |h, c| {
            h.set_static_field(c, class_name, field, value)
        })
    }
    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        self.record_call(
            ctx,
            |opt| opt.unwrap_or(JValue::Void),
            None,
            |h, c| h.on_unhandled_static_field(c, kind, class_name, field),
        )
    }
}

/// 离线回放模式 `JniHandler`：从 `EventLogBus` 按序弹出录制到的 `ObjectTableDelta` 与返回值；
/// 当切换到 Live Fork 模式时自动回退至 `DefaultJniHandler`。
struct ReplayJniHandler {
    bus: Arc<EventLogBus>,
    fallback: DefaultJniHandler,
}

impl ReplayJniHandler {
    fn new(bus: Arc<EventLogBus>) -> Self {
        Self {
            bus,
            fallback: DefaultJniHandler,
        }
    }

    fn replay_or<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        extract: impl FnOnce(JValue) -> R,
        fallback_fn: impl FnOnce(&mut DefaultJniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        if let Some((ret, delta)) = self.bus.replay_jni_callback() {
            ctx.objects.apply_delta(&delta);
            extract(ret)
        } else {
            fallback_fn(&mut self.fallback, ctx)
        }
    }

    /// 静态字段读取专用回放：若录制值为 `JValue::Void` 表示录制期未命中显式 Hook，
    /// 清空 `LAST_JNI_HOOK_ID` 并返默认值以走相同的 DEX/Build/onUnhandled 分支；
    /// 否则恢复 `LAST_JNI_HOOK_ID = Some(u64::MAX)`，确保显式返回 `0/false/null` 时不发生事件流偏移。
    fn replay_static_field_or<R>(
        &mut self,
        ctx: &mut JniContext<'_>,
        default_val: R,
        extract: impl FnOnce(JValue) -> R,
        fallback_fn: impl FnOnce(&mut DefaultJniHandler, &mut JniContext<'_>) -> R,
    ) -> R {
        if let Some((ret, delta)) = self.bus.replay_jni_callback() {
            ctx.objects.apply_delta(&delta);
            if matches!(ret, JValue::Void) {
                crate::jni::env::set_last_jni_hook_id(None);
                default_val
            } else {
                crate::jni::env::set_last_jni_hook_id(Some(u64::MAX));
                extract(ret)
            }
        } else {
            fallback_fn(&mut self.fallback, ctx)
        }
    }
}

impl JniHandler for ReplayJniHandler {
    fn find_class(&mut self, ctx: &mut JniContext<'_>, name: &str) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.find_class(c, name),
        )
    }
    fn call_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_object_method(c, obj, method, args),
        )
    }
    fn call_static_object_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.call_static_object_method(c, class_name, method, args),
        )
    }
    fn call_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(ctx, |v| v.as_int().unwrap_or(0), |f, c| {
            f.call_int_method(c, obj, method, args)
        })
    }
    fn call_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(ctx, |v| v.as_long().unwrap_or(0), |f, c| {
            f.call_long_method(c, obj, method, args)
        })
    }
    fn call_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.call_boolean_method(c, obj, method, args),
        )
    }
    fn call_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(ctx, |_| (), |f, c| {
            f.call_void_method(c, obj, method, args)
        })
    }
    fn get_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.get_object_field(c, obj, field),
        )
    }
    fn get_static_object_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> JObjectRef {
        self.replay_static_field_or(
            ctx,
            JObjectRef::NULL,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.get_static_object_field(c, class_name, field),
        )
    }
    fn new_object(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> JObjectRef {
        self.replay_or(
            ctx,
            |v| v.as_object().unwrap_or(JObjectRef::NULL),
            |f, c| f.new_object(c, class_name, method, args),
        )
    }
    fn call_static_boolean_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.call_static_boolean_method(c, class_name, method, args),
        )
    }
    fn call_static_int_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i32 {
        self.replay_or(ctx, |v| v.as_int().unwrap_or(0), |f, c| {
            f.call_static_int_method(c, class_name, method, args)
        })
    }
    fn call_static_long_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i64 {
        self.replay_or(ctx, |v| v.as_long().unwrap_or(0), |f, c| {
            f.call_static_long_method(c, class_name, method, args)
        })
    }
    fn call_static_void_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) {
        self.replay_or(ctx, |_| (), |f, c| {
            f.call_static_void_method(c, class_name, method, args)
        })
    }
    fn get_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> bool {
        self.replay_or(
            ctx,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.get_boolean_field(c, obj, field),
        )
    }
    fn get_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i32 {
        self.replay_or(ctx, |v| v.as_int().unwrap_or(0), |f, c| {
            f.get_int_field(c, obj, field)
        })
    }
    fn get_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i64 {
        self.replay_or(ctx, |v| v.as_long().unwrap_or(0), |f, c| {
            f.get_long_field(c, obj, field)
        })
    }
    fn get_static_boolean_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> bool {
        self.replay_static_field_or(
            ctx,
            false,
            |v| matches!(v, JValue::Boolean(true)),
            |f, c| f.get_static_boolean_field(c, class_name, field),
        )
    }
    fn get_static_int_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i32 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| v.as_int().unwrap_or(0),
            |f, c| f.get_static_int_field(c, class_name, field),
        )
    }
    fn get_static_long_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i64 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| v.as_long().unwrap_or(0),
            |f, c| f.get_static_long_field(c, class_name, field),
        )
    }
    fn call_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_byte_method(c, obj, method, args),
        )
    }
    fn call_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_char_method(c, obj, method, args),
        )
    }
    fn call_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_short_method(c, obj, method, args),
        )
    }
    fn call_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_float_method(c, obj, method, args),
        )
    }
    fn call_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_double_method(c, obj, method, args),
        )
    }
    fn call_static_byte_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.call_static_byte_method(c, class_name, method, args),
        )
    }
    fn call_static_char_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.call_static_char_method(c, class_name, method, args),
        )
    }
    fn call_static_short_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.call_static_short_method(c, class_name, method, args),
        )
    }
    fn call_static_float_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.call_static_float_method(c, class_name, method, args),
        )
    }
    fn call_static_double_method(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        method: &MethodDesc,
        args: &[JValue],
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.call_static_double_method(c, class_name, method, args),
        )
    }
    fn get_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i8 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.get_byte_field(c, obj, field),
        )
    }
    fn get_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> u16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.get_char_field(c, obj, field),
        )
    }
    fn get_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> i16 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.get_short_field(c, obj, field),
        )
    }
    fn get_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f32 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.get_float_field(c, obj, field),
        )
    }
    fn get_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
    ) -> f64 {
        self.replay_or(
            ctx,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.get_double_field(c, obj, field),
        )
    }
    fn set_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        obj: JObjectRef,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.replay_or(ctx, |_| (), |f, c| f.set_field(c, obj, field, value))
    }
    fn get_static_byte_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i8 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Byte(b) => b,
                _ => 0,
            },
            |f, c| f.get_static_byte_field(c, class_name, field),
        )
    }
    fn get_static_char_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> u16 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Char(ch) => ch,
                _ => 0,
            },
            |f, c| f.get_static_char_field(c, class_name, field),
        )
    }
    fn get_static_short_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> i16 {
        self.replay_static_field_or(
            ctx,
            0,
            |v| match v {
                JValue::Short(s) => s,
                _ => 0,
            },
            |f, c| f.get_static_short_field(c, class_name, field),
        )
    }
    fn get_static_float_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f32 {
        self.replay_static_field_or(
            ctx,
            0.0,
            |v| match v {
                JValue::Float(fv) => fv,
                _ => 0.0,
            },
            |f, c| f.get_static_float_field(c, class_name, field),
        )
    }
    fn get_static_double_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
    ) -> f64 {
        self.replay_static_field_or(
            ctx,
            0.0,
            |v| match v {
                JValue::Double(dv) => dv,
                _ => 0.0,
            },
            |f, c| f.get_static_double_field(c, class_name, field),
        )
    }
    fn set_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        class_name: &str,
        field: &FieldDesc,
        value: JValue,
    ) {
        self.replay_or(ctx, |_| (), |f, c| {
            f.set_static_field(c, class_name, field, value)
        })
    }
    fn on_unhandled_static_field(
        &mut self,
        ctx: &mut JniContext<'_>,
        kind: &str,
        class_name: &str,
        field: &FieldDesc,
    ) -> Option<JValue> {
        self.replay_or(
            ctx,
            |v| if matches!(v, JValue::Void) { None } else { Some(v) },
            |f, c| f.on_unhandled_static_field(c, kind, class_name, field),
        )
    }
}

// ============================================================================
// 活跃录制会话（挂载在 AndroidEmulator 上）
// ============================================================================

/// 在 Unicorn `code_hook` 内直接捕获 `TapeFullState`（避免外层借用冲突）
fn capture_state_from_uc(
    uc: &Unicorn<'_, EmuState>,
    linker: &LinkerTapeState,
    cpu_layout: CpuContext,
) -> EmuResult<TapeFullState> {
    let regs = capture_generic_context(uc)?;
    let data = uc.get_data();
    let vmas = data.mem.regions().cloned().collect();
    let mut nonzero_pages = BTreeMap::new();
    let mut page_buf = [0u8; 4096];
    for &page_addr in data.mem.mapped_pages() {
        uc.mem_read(page_addr, &mut page_buf)?;
        if !is_zero_page(&page_buf) {
            nonzero_pages.insert(page_addr, page_buf);
        }
    }
    Ok(TapeFullState {
        regs,
        cpu_layout,
        vmas,
        heap: data.mem.heap_ref().clone(),
        brk_cursor: data.mem.brk_cursor(),
        mmap_cursor: data.mem.mmap_cursor(),
        host_scratch: Some(data.mem.host_scratch_ref().clone()),
        freeze_layout: Some(data.mem.is_layout_frozen()),
        nonzero_pages,
        linker: linker.clone(),
        trampolines: data.trampolines.export_tape_state(),
        jni: data.jni.export_tape_state(),
        vfs: data.vfs.export_tape_state(),
    })
}

pub(crate) struct ActiveTimeTravelRecorder {
    pub config: RecordConfig,
    pub bus: Arc<EventLogBus>,
    pub tape: Arc<Mutex<Option<Tape>>>,
    pub linker_snapshot: Arc<Mutex<LinkerTapeState>>,
    pub last_kf_insn: Arc<AtomicU64>,
    pub code_hook: UcHookId,
    pub wrapped_jni_slot: Option<SharedJniHandlerSlot>,
}

impl ActiveTimeTravelRecorder {
    pub fn start(emu: &mut AndroidEmulator, config: RecordConfig) -> EmuResult<Self> {
        if emu.backend_kind() != BackendKind::Unicorn {
            return Err(EmuError::Backend(format!(
                "时间旅行录制仅支持 `unicorn` 后端（当前为 `{}`；可先用当前后端保存一期 .rtape，再通过 from_tape 切入 unicorn 开启时间旅行精录）",
                emu.backend_kind()
            )));
        }
        if let Some(mode) = emu.capture_mode() {
            if !mode.is_deterministic() {
                return Err(EmuError::Backend(format!(
                    "`.rcap` -> `.rtape` 时间旅行录制仅支持 Deterministic 模式（当前为 {mode:?}；Hybrid/WhatIf 模式的桌面 HLE 与 VFS 分流事件无法保证完全离线确定性回放）"
                )));
            }
        }

        let bus = Arc::new(EventLogBus::new_record());
        let capture_sentinel = emu
            .capture_archive()
            .map(|a| a.meta.return_sentinel)
            .unwrap_or(0);
        if emu.has_capture() {
            bus.set_capture_ext(capture_sentinel, true);
        }
        let tape: Arc<Mutex<Option<Tape>>> = Arc::new(Mutex::new(None));
        let base_captured = Arc::new(AtomicBool::new(false));
        let linker_snapshot = Arc::new(Mutex::new(emu.linker().export_tape_state()));
        let cpu_layout = *emu.cpu_layout();

        // 1. 挂载 VFS 确定性事件总线（实时时钟 & 只读宿主机文件捕获）
        emu.vfs_mut().set_tt_bus(Some(Arc::clone(&bus)));

        // 2. 包装 JNI Handler（默认开启，实现离线脱离 JS 回放）
        let wrapped_jni_slot = if config.capture_jni {
            let slot: SharedJniHandlerSlot = Rc::new(RefCell::new(None));
            let prev = emu
                .jni_mut()
                .swap_handler(Box::new(RecordJniHandler::new(
                    Rc::clone(&slot),
                    Arc::clone(&bus),
                )));
            *slot.borrow_mut() = Some(prev);
            Some(slot)
        } else {
            None
        };

        // 3. 挂载全局 Unicorn 指令级录制 Hook
        let bus_h = Arc::clone(&bus);
        let tape_h = Arc::clone(&tape);
        let base_h = Arc::clone(&base_captured);
        let linker_h = Arc::clone(&linker_snapshot);
        let kf_interval = config.keyframe_interval;
        let max_insns = config.max_insns;
        let last_kf_insn = Arc::new(AtomicU64::new(u64::MAX));
        let last_kf_h = Arc::clone(&last_kf_insn);

        let hook_res = {
            let uc = emu.try_uc_mut().expect("Unicorn backend verified");
            uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                let c_addr = untag_tbi(addr);
                if c_addr == RET_MAGIC_ADDR || (capture_sentinel != 0 && c_addr == capture_sentinel) {
                    return;
                }
                let cur = bus_h.cur_insn();
                if max_insns > 0 && cur >= max_insns {
                    let st = uc.get_data_mut();
                    st.manual_stop = true;
                    st.tt_stopped_at_pc = true;
                    let _ = uc.emu_stop();
                    return;
                }
                if !base_h.load(Ordering::Relaxed) {
                    if let Ok(lk) = linker_h.lock() {
                        if let Ok(state) = capture_state_from_uc(uc, &lk, cpu_layout) {
                            let mut meta = TapeMeta::new(0, "tt_base", "unicorn");
                            meta.insn_count = 0;
                            let t = Tape::from_base(meta, state);
                            if let Ok(mut tg) = tape_h.lock() {
                                *tg = Some(t);
                            }
                            bus_h.mark_keyframe_event_offset(0);
                            last_kf_h.store(0, Ordering::Relaxed);
                            base_h.store(true, Ordering::Relaxed);
                        }
                    }
                } else if kf_interval > 0
                    && cur > 0
                    && cur.is_multiple_of(kf_interval)
                    && last_kf_h.load(Ordering::Relaxed) != cur
                {
                    if let Ok(lk) = linker_h.lock() {
                        if let Ok(state) = capture_state_from_uc(uc, &lk, cpu_layout) {
                            if let Ok(mut tg) = tape_h.lock() {
                                if let Some(t) = tg.as_mut() {
                                    let idx = t.len() as u32;
                                    let mut meta =
                                        TapeMeta::new(idx, format!("kf_{cur}"), "unicorn");
                                    meta.insn_count = cur;
                                    if t.push_delta(meta, state).is_ok() {
                                        bus_h.mark_keyframe_event_offset(cur);
                                        last_kf_h.store(cur, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                    }
                }
                bus_h.fetch_add_insn();
            })
            .map_err(|e| EmuError::Backend(format!("挂载时间旅行录制 Hook 失败: {e:?}")))
        };

        let code_hook = match hook_res {
            Ok(id) => id,
            Err(err) => {
                // 失败回滚：避免把模拟器永久留在 Record 总线/包装器状态
                emu.vfs_mut().set_tt_bus(None);
                if let Some(slot) = wrapped_jni_slot {
                    if let Some(orig) = slot.borrow_mut().take() {
                        emu.jni_mut().swap_handler(orig);
                    }
                }
                return Err(err);
            }
        };

        // 确保录制 code_hook 严格位于 HLE/JNI 跳板 Hook 之前执行（避免跳板提前变异状态与事件计数偏移）
        if let Err(err) = emu.move_builtin_code_hooks_to_tail() {
            if let Some(uc) = emu.try_uc_mut() {
                let _ = uc.remove_hook(code_hook);
            }
            emu.vfs_mut().set_tt_bus(None);
            if let Some(slot) = wrapped_jni_slot {
                if let Some(orig) = slot.borrow_mut().take() {
                    emu.jni_mut().swap_handler(orig);
                }
            }
            return Err(err);
        }

        // 刷清全部可执行 VMA（含手动映射/JIT 页）的 TB 缓存，确保新挂载的 code_hook 立即生效
        let exec_ranges: Vec<(u64, u64)> = emu
            .cpu()
            .get_data()
            .mem
            .regions()
            .filter(|r| (r.perms.0 & Prot::EXEC.0) != 0)
            .map(|r| (r.start, r.end))
            .collect();
        for (start, end) in exec_ranges {
            let _ = emu.cpu_mut().flush_cache(start, end);
        }

        Ok(Self {
            config,
            bus,
            tape,
            linker_snapshot,
            last_kf_insn,
            code_hook,
            wrapped_jni_slot,
        })
    }

    pub fn refresh_linker(&self, linker: &LinkerTapeState) {
        if let Ok(mut lk) = self.linker_snapshot.lock() {
            *lk = linker.clone();
        }
    }

    /// 连续多次 `call_address` 间自动捕获调用边界关键帧（保留新的 `PC`/`SP`/`LR`/`X0..X7` 与宿主侧写入）
    pub fn record_call_boundary(
        &self,
        engine: &CpuEngine<EmuState>,
        cpu_layout: &CpuContext,
        linker: &DynamicLinker,
    ) -> EmuResult<()> {
        let cur = self.bus.cur_insn();
        let lk = linker.export_tape_state();
        self.refresh_linker(&lk);
        let regs = capture_generic_context(engine)?;
        let data = engine.get_data();
        let vmas = data.mem.regions().cloned().collect();
        let mut nonzero_pages = BTreeMap::new();
        let mut page_buf = [0u8; 4096];
        for &page_addr in data.mem.mapped_pages() {
            engine.mem_read(page_addr, &mut page_buf)?;
            if !is_zero_page(&page_buf) {
                nonzero_pages.insert(page_addr, page_buf);
            }
        }
        let state = TapeFullState {
            regs,
            cpu_layout: *cpu_layout,
            vmas,
            heap: data.mem.heap_ref().clone(),
            brk_cursor: data.mem.brk_cursor(),
            mmap_cursor: data.mem.mmap_cursor(),
            host_scratch: Some(data.mem.host_scratch_ref().clone()),
            freeze_layout: Some(data.mem.is_layout_frozen()),
            nonzero_pages,
            linker: lk,
            trampolines: data.trampolines.export_tape_state(),
            jni: data.jni.export_tape_state(),
            vfs: data.vfs.export_tape_state(),
        };
        let mut tg = self
            .tape
            .lock()
            .map_err(|_| EmuError::Backend("时间旅行录制磁带锁损坏".to_string()))?;
        if let Some(t) = tg.as_mut() {
            let idx = t.len() as u32;
            let mut meta = TapeMeta::new(idx, format!("call_boundary_{cur}"), "unicorn");
            meta.insn_count = cur;
            t.push_delta(meta, state)?;
            self.bus.mark_keyframe_event_offset(cur);
            self.last_kf_insn.store(cur, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Guest 指令执行过程中发生异常（崩溃）时回退 `code_hook` 预递增的指令计数，消除幽灵 `end_insn`
    pub fn on_guest_crash(&self) {
        self.bus.dec_insn_on_crash();
    }

    pub fn bookmark(&self, label: impl Into<String>) -> u64 {
        self.bus.add_bookmark(label.into())
    }

    pub fn recorded_insns(&self) -> u64 {
        self.bus.cur_insn()
    }

    /// 结束录制、卸载 Hook、还原原 `JniHandler` 并写入完整 `.rtape` 时间旅行磁带文件
    pub fn finish(self, emu: &mut AndroidEmulator, path: impl AsRef<Path>) -> EmuResult<TapeSummary> {
        // 1. 卸载录制 Hook 与 VFS 总线，仅当 RecordJniHandler 仍挂载时还原原 JniHandler
        if let Some(uc) = emu.try_uc_mut() {
            let _ = uc.remove_hook(self.code_hook);
        }
        emu.vfs_mut().set_tt_bus(None);
        if let Some(slot) = self.wrapped_jni_slot {
            if Rc::strong_count(&slot) > 1 {
                if let Some(orig) = slot.borrow_mut().take() {
                    emu.jni_mut().swap_handler(orig);
                }
            }
        }

        // 2. 取出内存磁带（若期间未执行任何指令，直接以当前态作为 0 指令 BASE）
        let end_insn = self.bus.cur_insn();
        let maybe_tape = self
            .tape
            .lock()
            .map_err(|_| EmuError::Backend("时间旅行录制磁带锁损坏".to_string()))?
            .take();
        let mut tape = match maybe_tape {
            Some(t) => t,
            None => {
                let state = emu.capture_tape_state()?;
                let mut meta = TapeMeta::new(0, "tt_base", "unicorn");
                meta.insn_count = 0;
                self.bus.mark_keyframe_event_offset(0);
                Tape::from_base(meta, state)
            }
        };

        // 3. 若终点指令数大于最后一帧关键帧，追加终点增量关键帧（加速跳到末尾与反向追踪！）
        let last_kf = tape
            .keyframe_insn(tape.len().saturating_sub(1))
            .unwrap_or(0);
        if end_insn > last_kf {
            let end_state = emu.capture_tape_state()?;
            let idx = tape.len() as u32;
            let mut meta = TapeMeta::new(idx, format!("tt_end_{end_insn}"), "unicorn");
            meta.insn_count = end_insn;
            tape.push_delta(meta, end_state)?;
            self.bus.mark_keyframe_event_offset(end_insn);
        }

        // 4. 写入 CHUNK_EVENT_LOG (Tag=3) 并原子落盘
        let ev_log = self.bus.export_event_log(&self.config);
        tape.set_event_log(Some(ev_log));
        tape.save_file(path)
    }
}

// ============================================================================
// 时间旅行离线回放与反向调试引擎（TimeTravelPlayer）
// ============================================================================

struct MicroSnapshot {
    insn: u64,
    event_cursor: usize,
    layout_epoch: u64,
    emu_snap: EmuSnapshot,
    vfs: VfsTapeState,
    trampolines: TrampolineTapeState,
}

const MAX_KEYFRAME_CACHE: usize = 8;
const MAX_MICRO_SNAPSHOTS: usize = 32;

/// `scan_window` 运行期间挂载的外部逃逸/SVC 内存写观察点上下文。
struct ActiveExternalWatch {
    watchpoints: Vec<Watchpoint>,
    hit_slot: Arc<Mutex<Option<TimeTravelStop>>>,
    hit_found: Arc<AtomicBool>,
    stop_next: Arc<AtomicBool>,
    cur_pc: Arc<AtomicU64>,
    win_end: u64,
    stop_at_first: bool,
}

/// `.rcap` -> `.rtape` 离线回放专用的 ARM64 TBI 顶字节标签共享页表。
#[derive(Default)]
struct TtTbiState {
    promoted_pages: HashMap<u64, OwnedPage>,
    mapped_aliases: HashSet<u64>,
}

impl TtTbiState {
    fn unmap_all(&mut self, uc: &mut Unicorn<'static, EmuState>) {
        for alias in self.mapped_aliases.drain() {
            let _ = uc.ctl_remove_cache(alias, alias.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(alias, RCAP_PAGE_SIZE as u64);
        }
        let promoted: Vec<u64> = self.promoted_pages.keys().copied().collect();
        for canon in promoted {
            let _ = uc.ctl_remove_cache(canon, canon.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(canon, RCAP_PAGE_SIZE as u64);
            uc.get_data_mut().mem.remove_external_mapped_page(canon);
        }
        self.promoted_pages.clear();
    }

    fn unmap_range<'a>(&mut self, uc: &mut Unicorn<'a, EmuState>, start: u64, end: u64) {
        let mut drop_aliases = Vec::new();
        self.mapped_aliases.retain(|&a| {
            let c = align_down_4k(untag_tbi(a));
            if c >= start && c < end {
                drop_aliases.push(a);
                false
            } else {
                true
            }
        });
        for a in drop_aliases {
            let _ = uc.ctl_remove_cache(a, a.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(a, RCAP_PAGE_SIZE as u64);
        }
        let drop_promoted: Vec<u64> = self
            .promoted_pages
            .keys()
            .copied()
            .filter(|&c| c >= start && c < end)
            .collect();
        for c in drop_promoted {
            let _ = uc.ctl_remove_cache(c, c.saturating_add(RCAP_PAGE_SIZE as u64));
            let _ = uc.mem_unmap(c, RCAP_PAGE_SIZE as u64);
            self.promoted_pages.remove(&c);
        }
    }

    fn flush_page_tb_with_aliases<'a>(&self, uc: &mut Unicorn<'a, EmuState>, canonical_page: u64) {
        let canonical_page = align_down_4k(untag_tbi(canonical_page));
        let _ = uc.ctl_remove_cache(
            canonical_page,
            canonical_page.saturating_add(RCAP_PAGE_SIZE as u64),
        );
        for &alias in &self.mapped_aliases {
            if align_down_4k(untag_tbi(alias)) == canonical_page {
                let _ = uc.ctl_remove_cache(alias, alias.saturating_add(RCAP_PAGE_SIZE as u64));
            }
        }
    }
}

fn align_up_4k_tt(addr: u64) -> u64 {
    addr.saturating_add((RCAP_PAGE_SIZE as u64) - 1) & !((RCAP_PAGE_SIZE as u64) - 1)
}

fn notify_external_writes(
    active_watch: &Arc<Mutex<Option<ActiveExternalWatch>>>,
    bus: &EventLogBus,
    writes: &[(u64, Vec<u8>)],
) {
    let Ok(guard) = active_watch.lock() else {
        return;
    };
    let Some(aw) = guard.as_ref() else {
        return;
    };
    if aw.watchpoints.is_empty() || writes.is_empty() {
        return;
    }
    let insn = bus.cur_insn().saturating_sub(1);
    if insn >= aw.win_end {
        return;
    }
    for (waddr, wbytes) in writes {
        if wbytes.is_empty() {
            continue;
        }
        let canon_waddr = untag_tbi(*waddr);
        for wp in &aw.watchpoints {
            let wp_canon = Watchpoint {
                addr: untag_tbi(wp.addr),
                len: wp.len,
                kind: wp.kind,
            };
            let matched = wp.matches(*waddr, wbytes.len(), true)
                || wp_canon.matches(canon_waddr, wbytes.len(), true);
            if matched {
                if aw.stop_at_first && aw.hit_found.swap(true, Ordering::Relaxed) {
                    return;
                }
                let pc = aw.cur_pc.load(Ordering::Relaxed);
                let canon_reported = canon_waddr.max(wp_canon.addr);
                let reported_addr = wp
                    .addr
                    .wrapping_add(canon_reported.saturating_sub(wp_canon.addr));
                let off = canon_reported.saturating_sub(canon_waddr) as usize;
                let mut val_bytes = [0u8; 8];
                if off < wbytes.len() {
                    let take = (wbytes.len() - off).min(8);
                    val_bytes[..take].copy_from_slice(&wbytes[off..off + take]);
                }
                let value = i64::from_le_bytes(val_bytes);
                if let Ok(mut g) = aw.hit_slot.lock() {
                    *g = Some(TimeTravelStop::Watchpoint {
                        insn,
                        pc,
                        addr: reported_addr,
                        access_addr: *waddr,
                        size: wbytes.len(),
                        kind: wp.kind,
                        is_write: true,
                        value,
                    });
                }
                if aw.stop_at_first {
                    aw.stop_next.store(true, Ordering::Relaxed);
                    return;
                }
                break;
            }
        }
    }
}

fn ensure_tt_page_mapped<'a>(
    uc: &mut Unicorn<'a, EmuState>,
    canonical_page: u64,
    prot: Prot,
    data: Option<&[u8]>,
    tbi_state: &Arc<Mutex<TtTbiState>>,
    micro_dirty: &AtomicBool,
) {
    let is_mapped = uc.get_data().mem.is_page_mapped(canonical_page);
    if !is_mapped {
        if uc.get_data().mem.mapped_pages().len() >= 1_048_576 {
            return;
        }
        if uc.mem_map(canonical_page, RCAP_PAGE_SIZE as u64, prot).is_ok() {
            uc.get_data_mut()
                .mem
                .record_external_mapped_page(canonical_page, prot, "[tt:escape]");
            micro_dirty.store(true, Ordering::Relaxed);
        }
    } else {
        let _ = uc.mem_protect(canonical_page, RCAP_PAGE_SIZE as u64, prot);
        if let Ok(st) = tbi_state.lock() {
            for &alias in &st.mapped_aliases {
                if align_down_4k(untag_tbi(alias)) == canonical_page {
                    let _ = uc.mem_protect(alias, RCAP_PAGE_SIZE as u64, prot);
                }
            }
        }
        uc.get_data_mut()
            .mem
            .update_vma_page_perms(canonical_page, prot);
    }
    if let Some(bytes) = data {
        if bytes.is_empty() {
            // 空载荷代表全零页，无论新映射还是原地覆写都必须显式清零！
            let zeroed_promoted = tbi_state.lock().ok().is_some_and(|st| {
                if let Some(owned) = st.promoted_pages.get(&canonical_page) {
                    owned.fill_zero();
                    true
                } else {
                    false
                }
            });
            if !zeroed_promoted {
                let zeros = [0u8; RCAP_PAGE_SIZE];
                let _ = CpuBackend::mem_write(uc, canonical_page, &zeros);
            }
        } else if bytes.len() == RCAP_PAGE_SIZE {
            let wrote_promoted = tbi_state.lock().ok().is_some_and(|st| {
                if let Some(owned) = st.promoted_pages.get(&canonical_page) {
                    owned.write_at(0, bytes);
                    true
                } else {
                    false
                }
            });
            if !wrote_promoted {
                let _ = CpuBackend::mem_write(uc, canonical_page, bytes);
            }
        }
    }
    if (prot & Prot::EXEC) != Prot::NONE {
        if let Ok(st) = tbi_state.lock() {
            st.flush_page_tb_with_aliases(uc, canonical_page);
        } else {
            let _ = uc.ctl_remove_cache(
                canonical_page,
                canonical_page.saturating_add(RCAP_PAGE_SIZE as u64),
            );
        }
    }
}

fn apply_tt_escape_mem<'a>(
    uc: &mut Unicorn<'a, EmuState>,
    ev: &crate::tape::ExternalEscapeEvent,
    tbi_state: &Arc<Mutex<TtTbiState>>,
    micro_dirty: &AtomicBool,
) {
    if !ev.vm_ops.is_empty() || !ev.new_pages.is_empty() {
        micro_dirty.store(true, Ordering::Relaxed);
    }
    for op in &ev.vm_ops {
        match *op {
            CaptureVmOp::Mmap { addr, len, prot } => {
                if len == 0 || prot == 0 || len > crate::capture::MAX_RCAP_VM_OP_LEN {
                    continue;
                }
                let raw = untag_tbi(addr);
                let start = align_down_4k(raw);
                let end = align_up_4k_tt(raw.saturating_add(len));
                let p_prot = rcap_perms_to_prot(prot);
                let mut p = start;
                while p < end {
                    ensure_tt_page_mapped(uc, p, p_prot, None, tbi_state, micro_dirty);
                    p = p.saturating_add(RCAP_PAGE_SIZE as u64);
                }
            }
            CaptureVmOp::Munmap { addr, len } => {
                if len == 0 || len > crate::capture::MAX_RCAP_VM_OP_LEN {
                    continue;
                }
                let raw = untag_tbi(addr);
                let start = align_down_4k(raw);
                let end = align_up_4k_tt(raw.saturating_add(len));
                if let Ok(mut st) = tbi_state.lock() {
                    st.unmap_range(uc, start, end);
                }
                let pages: Vec<u64> = uc
                    .get_data()
                    .mem
                    .mapped_pages()
                    .iter()
                    .copied()
                    .filter(|&mp| mp >= start && mp < end)
                    .collect();
                for p in pages {
                    let _ = uc.ctl_remove_cache(p, p.saturating_add(RCAP_PAGE_SIZE as u64));
                    let _ = uc.mem_unmap(p, RCAP_PAGE_SIZE as u64);
                    uc.get_data_mut().mem.remove_external_mapped_page(p);
                }
            }
            CaptureVmOp::Mprotect { addr, len, prot } => {
                if len == 0 || len > crate::capture::MAX_RCAP_VM_OP_LEN {
                    continue;
                }
                let raw = untag_tbi(addr);
                let start = align_down_4k(raw);
                let end = align_up_4k_tt(raw.saturating_add(len));
                let p_prot = rcap_perms_to_prot(prot);
                let pages: Vec<(u64, Prot)> = uc
                    .get_data()
                    .mem
                    .mapped_pages()
                    .iter()
                    .copied()
                    .filter(|&mp| mp >= start && mp < end)
                    .map(|mp| {
                        let old = uc
                            .get_data()
                            .mem
                            .regions()
                            .find(|r| r.start <= mp && r.end > mp)
                            .map(|r| r.perms)
                            .unwrap_or(Prot::NONE);
                        (mp, old)
                    })
                    .collect();
                for (p, old_prot) in pages {
                    let _ = uc.mem_protect(p, RCAP_PAGE_SIZE as u64, p_prot);
                    if let Ok(st) = tbi_state.lock() {
                        for &alias in &st.mapped_aliases {
                            if align_down_4k(untag_tbi(alias)) == p {
                                let _ = uc.mem_protect(alias, RCAP_PAGE_SIZE as u64, p_prot);
                            }
                        }
                        if ((old_prot | p_prot) & Prot::EXEC) != Prot::NONE {
                            st.flush_page_tb_with_aliases(uc, p);
                        }
                    } else if ((old_prot | p_prot) & Prot::EXEC) != Prot::NONE {
                        let _ = uc.ctl_remove_cache(p, p.saturating_add(RCAP_PAGE_SIZE as u64));
                    }
                    let _ = uc.ctl_flush_tlb();
                    uc.get_data_mut().mem.update_vma_page_perms(p, p_prot);
                }
            }
            CaptureVmOp::Mremap {
                old_addr,
                old_len,
                new_addr,
                new_len,
            } => {
                if new_len == 0
                    || old_len > crate::capture::MAX_RCAP_VM_OP_LEN
                    || new_len > crate::capture::MAX_RCAP_VM_OP_LEN
                {
                    continue;
                }
                let old_raw = untag_tbi(old_addr);
                let new_raw = untag_tbi(new_addr);
                let old_start = align_down_4k(old_raw);
                let old_end = align_up_4k_tt(old_raw.saturating_add(old_len));
                let new_start = align_down_4k(new_raw);
                let new_end = align_up_4k_tt(new_raw.saturating_add(new_len));
                let copy_len =
                    (align_up_4k_tt(old_len.min(new_len)) as usize).min(64 * 1024 * 1024);
                // 逐页快照源区间及原页权限，兼容稀疏映射页（空洞页不破坏相邻有效页拷贝）
                let mut saved_pages: Vec<(u64, [u8; RCAP_PAGE_SIZE], Prot)> = Vec::new();
                let mut off = 0u64;
                while (off as usize) < copy_len {
                    let src_page = old_start.saturating_add(off);
                    let mut page_buf = [0u8; RCAP_PAGE_SIZE];
                    if CpuBackend::mem_read(uc, src_page, &mut page_buf).is_ok() {
                        let src_prot = uc
                            .get_data()
                            .mem
                            .regions()
                            .find(|r| r.start <= src_page && r.end > src_page)
                            .map(|r| r.perms)
                            .unwrap_or(Prot::READ | Prot::WRITE);
                        saved_pages.push((off, page_buf, src_prot));
                    }
                    off = off.saturating_add(RCAP_PAGE_SIZE as u64);
                }
                let mut p = new_start;
                while p < new_end {
                    if !uc.get_data().mem.is_page_mapped(p) {
                        let dst_prot = saved_pages
                            .iter()
                            .find(|&&(po, _, _)| new_start.saturating_add(po) == p)
                            .map(|&(_, _, pr)| pr)
                            .unwrap_or(Prot::READ | Prot::WRITE);
                        ensure_tt_page_mapped(uc, p, dst_prot, None, tbi_state, micro_dirty);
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
                        let wrote_promoted = tbi_state.lock().ok().is_some_and(|st| {
                            if let Some(owned) = st.promoted_pages.get(&dst) {
                                owned.write_at(0, slice);
                                true
                            } else {
                                false
                            }
                        });
                        if !wrote_promoted {
                            let _ = CpuBackend::mem_write(uc, dst, slice);
                        }
                        let _ = uc.mem_protect(dst, RCAP_PAGE_SIZE as u64, *src_prot);
                        uc.get_data_mut().mem.update_vma_page_perms(dst, *src_prot);
                        let is_exec = (*src_prot & Prot::EXEC) != Prot::NONE
                            || uc.get_data().mem.regions().any(|r| {
                                r.start <= dst && r.end > dst && (r.perms & Prot::EXEC) != Prot::NONE
                            });
                        if is_exec {
                            if let Ok(st) = tbi_state.lock() {
                                st.flush_page_tb_with_aliases(uc, dst);
                            } else {
                                let _ = uc.ctl_remove_cache(
                                    dst,
                                    dst.saturating_add(RCAP_PAGE_SIZE as u64),
                                );
                            }
                        }
                    }
                }
                let old_pages: Vec<u64> = uc
                    .get_data()
                    .mem
                    .mapped_pages()
                    .iter()
                    .copied()
                    .filter(|&mp| mp >= old_start && mp < old_end && (mp < new_start || mp >= new_end))
                    .collect();
                for op_p in old_pages {
                    if let Ok(mut st) = tbi_state.lock() {
                        st.unmap_range(uc, op_p, op_p.saturating_add(RCAP_PAGE_SIZE as u64));
                    }
                    let _ = uc.ctl_remove_cache(
                        op_p,
                        op_p.saturating_add(RCAP_PAGE_SIZE as u64),
                    );
                    let _ = uc.mem_unmap(op_p, RCAP_PAGE_SIZE as u64);
                    uc.get_data_mut().mem.remove_external_mapped_page(op_p);
                }
            }
        }
    }
    for page in &ev.new_pages {
        let prot = rcap_perms_to_prot(page.perms);
        ensure_tt_page_mapped(
            uc,
            page.canonical_addr,
            prot,
            Some(page.data.as_slice()),
            tbi_state,
            micro_dirty,
        );
    }
    for (waddr, wbytes) in &ev.writes {
        if wbytes.is_empty() {
            continue;
        }
        let start = untag_tbi(*waddr);
        let end = start.saturating_add(wbytes.len() as u64);
        let mut p = align_down_4k(start);
        let mut touched_non_writable = false;
        while p < end {
            if !uc.get_data().mem.is_page_mapped(p) {
                ensure_tt_page_mapped(
                    uc,
                    p,
                    Prot::READ | Prot::WRITE,
                    None,
                    tbi_state,
                    micro_dirty,
                );
                touched_non_writable = true;
            } else {
                let is_rw = uc.get_data().mem.regions().any(|r| {
                    r.start <= p && r.end > p && (r.perms & Prot::WRITE) != Prot::NONE
                });
                if !is_rw {
                    touched_non_writable = true;
                }
            }
            p = p.saturating_add(RCAP_PAGE_SIZE as u64);
        }
        if touched_non_writable {
            micro_dirty.store(true, Ordering::Relaxed);
        }
        if CpuBackend::mem_write(uc, start, wbytes).is_err() {
            let mut p2 = align_down_4k(start);
            while p2 < end {
                let _ = uc.mem_protect(p2, RCAP_PAGE_SIZE as u64, Prot::ALL);
                p2 = p2.saturating_add(RCAP_PAGE_SIZE as u64);
            }
            let _ = CpuBackend::mem_write(uc, start, wbytes);
        }
        // 若外部写入触及可执行页，刷清 Unicorn JIT TB 缓存防止执行陈旧机器码
        let mut p_exec = align_down_4k(start);
        while p_exec < end {
            let is_exec = uc.get_data().mem.regions().any(|r| {
                r.start <= p_exec && r.end > p_exec && (r.perms & Prot::EXEC) != Prot::NONE
            });
            if is_exec {
                if let Ok(st) = tbi_state.lock() {
                    st.flush_page_tb_with_aliases(uc, p_exec);
                } else {
                    let _ = uc.ctl_remove_cache(
                        p_exec,
                        p_exec.saturating_add(RCAP_PAGE_SIZE as u64),
                    );
                }
            }
            p_exec = p_exec.saturating_add(RCAP_PAGE_SIZE as u64);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TbiAliasAction {
    Failed,
    Continue,
    StopAndRetry,
}

/// `.rcap` -> `.rtape` 离线回放专用的 TBI 缺页懒提升：把 canonical 页升级为共享 `OwnedPage` 并映射 TBI 别名页。
#[allow(clippy::too_many_arguments)]
fn try_promote_and_map_tbi_alias<'a>(
    uc: &mut Unicorn<'a, EmuState>,
    uc_page: u64,
    canonical_page: u64,
    is_write: bool,
    is_fetch: bool,
    is_prot_fault: bool,
    tbi_state: &Arc<Mutex<TtTbiState>>,
    micro_dirty: &AtomicBool,
) -> TbiAliasAction {
    if !uc.get_data().mem.is_page_mapped(canonical_page) {
        return TbiAliasAction::Failed;
    }
    let base_prot = uc
        .get_data()
        .mem
        .regions()
        .find(|r| r.start <= canonical_page && r.end > canonical_page)
        .map(|r| r.perms)
        .unwrap_or(Prot::READ | Prot::WRITE);
    let mut prot = base_prot;
    if is_write {
        prot |= Prot::WRITE;
    }
    if is_fetch {
        prot |= Prot::EXEC;
    }
    let perms_upgraded = prot != base_prot;
    let Ok(mut st) = tbi_state.lock() else {
        return TbiAliasAction::Failed;
    };
    if let Some(owned) = st.promoted_pages.get(&canonical_page) {
        let host_ptr = owned.as_void_ptr();
        let mapped_ok =
            if unsafe { uc.mem_map_ptr(uc_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }.is_ok() {
                st.mapped_aliases.insert(uc_page);
                micro_dirty.store(true, Ordering::Relaxed);
                true
            } else {
                uc.mem_protect(uc_page, RCAP_PAGE_SIZE as u64, prot).is_ok()
            };
        if !mapped_ok {
            return TbiAliasAction::Failed;
        }
        if perms_upgraded || is_prot_fault {
            let _ = uc.mem_protect(canonical_page, RCAP_PAGE_SIZE as u64, prot);
            for &alias in &st.mapped_aliases {
                if align_down_4k(untag_tbi(alias)) == canonical_page {
                    let _ = uc.mem_protect(alias, RCAP_PAGE_SIZE as u64, prot);
                }
            }
            if (prot & Prot::EXEC) != Prot::NONE {
                st.flush_page_tb_with_aliases(uc, canonical_page);
            }
            let _ = uc.ctl_flush_tlb();
            uc.get_data_mut()
                .mem
                .update_vma_page_perms(canonical_page, prot);
            micro_dirty.store(true, Ordering::Relaxed);
            return TbiAliasAction::StopAndRetry;
        }
        return TbiAliasAction::Continue;
    }
    // 首次命中该 canonical 页的 TBI 别名：读取 4KB 内容 -> unmap canonical -> 双映射到同一 OwnedPage
    // 注意 `mem_unmap` 会内部刷清 TLB，统一返回 `StopAndRetry` 跳出 cputlb.c 后在干净 TLB 下重试当前指令！
    let mut snap = [0u8; RCAP_PAGE_SIZE];
    if CpuBackend::mem_read(uc, canonical_page, &mut snap).is_err() {
        return TbiAliasAction::Failed;
    }
    let owned = OwnedPage::new_zeroed();
    owned.write_at(0, &snap);
    let host_ptr = owned.as_void_ptr();
    if (prot & Prot::EXEC) != Prot::NONE {
        st.flush_page_tb_with_aliases(uc, canonical_page);
    }
    if uc.mem_unmap(canonical_page, RCAP_PAGE_SIZE as u64).is_err() {
        return TbiAliasAction::Failed;
    }
    if unsafe { uc.mem_map_ptr(canonical_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }.is_err() {
        return TbiAliasAction::Failed;
    }
    if unsafe { uc.mem_map_ptr(uc_page, RCAP_PAGE_SIZE as u64, prot, host_ptr) }.is_err() {
        st.promoted_pages.insert(canonical_page, owned);
        return TbiAliasAction::Failed;
    }
    st.promoted_pages.insert(canonical_page, owned);
    st.mapped_aliases.insert(uc_page);
    if perms_upgraded {
        uc.get_data_mut()
            .mem
            .update_vma_page_perms(canonical_page, prot);
    }
    let _ = uc.ctl_flush_tlb();
    micro_dirty.store(true, Ordering::Relaxed);
    TbiAliasAction::StopAndRetry
}

/// `.rtape` 二期时间旅行播放器（支持精确 `seek_insn`、单步前进/回退、`continue_backward` 与反向观察点）
pub struct TimeTravelPlayer {
    tape: Tape,
    event_log: Arc<TapeEventLog>,
    bus: Arc<EventLogBus>,
    /// 注意：字段声明顺序必须在 `tbi_state` 之前，保证 Drop 时先关闭 Unicorn 再释放 `OwnedPage`！
    emu: AndroidEmulator,
    cur_insn: u64,
    /// LRU 物化关键帧缓存：`(keyframe_idx, TapeFullState)`
    kf_cache: VecDeque<(usize, TapeFullState)>,
    /// 轻量微快照环：让连续 `step_backward(1)` / GDB `rs` 降至 <0.1ms
    micro_ring: VecDeque<MicroSnapshot>,
    /// 是否已切出录制轨道进入实时分叉执行
    live_forked: bool,
    /// `.rcap` -> `.rtape` 外部逃逸回放触发 `emu_stop()` 后待恢复的 `LR`（0 表示无）
    pending_escape_lr: Arc<AtomicU64>,
    /// `.rcap` -> `.rtape` 终止型外部逃逸/SVC（`nonlocal_return` / `exit_group`）停机标记
    pending_escape_terminate: Arc<AtomicBool>,
    /// `MEM_PROT` / TBI 懒提升后需跳出 `cputlb.c` 重试当前指令（0=无, 1=取指重试, 2=数据访存重试）
    pending_prot_retry: Arc<AtomicU8>,
    /// `.rcap` 转换磁带的返回哨兵地址（0 表示默认 `RET_MAGIC_ADDR`）
    capture_sentinel: u64,
    /// 窗口扫描期间注入给外部逃逸/SVC 回调的观察点上下文
    active_watch: Arc<Mutex<Option<ActiveExternalWatch>>>,
    /// 外部逃逸触碰了非可写页或 VM 拓扑时置位，驱动清空 `micro_ring` 防止陈旧微快照
    micro_dirty: Arc<AtomicBool>,
    /// TBI 顶字节标签共享页（声明在 `emu` 之后，且 `Drop` 中主动卸载）
    tbi_state: Arc<Mutex<TtTbiState>>,
}

impl Drop for TimeTravelPlayer {
    fn drop(&mut self) {
        if let Some(uc) = self.emu.try_uc_mut() {
            if let Ok(mut st) = self.tbi_state.lock() {
                st.unmap_all(uc);
            }
        }
    }
}

impl TimeTravelPlayer {
    /// 从磁盘 `.rtape` 文件打开时间旅行会话（自动恢复至 `insn = start_insn`）
    pub fn open(path: impl AsRef<Path>) -> EmuResult<Self> {
        let tape = Tape::load_file(path)?;
        Self::from_tape(tape)
    }

    /// 从已加载的 `Tape` 构建时间旅行会话
    pub fn from_tape(tape: Tape) -> EmuResult<Self> {
        let event_log = tape.event_log_arc().ok_or_else(|| {
            EmuError::Backend(
                "该 .rtape 文件不包含二期时间旅行事件日志（CHUNK_EVENT_LOG），请先使用 start_time_travel_record / emu.record.start 录制"
                    .to_string(),
            )
        })?;
        let bus = Arc::new(EventLogBus::new_replay(Arc::clone(&event_log)));
        let mut emu = AndroidEmulator::builder()
            .backend(BackendKind::Unicorn)
            .jni_handler(Box::new(ReplayJniHandler::new(Arc::clone(&bus))))
            .build()?;
        emu.vfs_mut().set_tt_bus(Some(Arc::clone(&bus)));
        // 离线只读宿主机文件映射直接挂载到专用只读区（不污染 overlay_files / overlay_dirs）
        emu.vfs_mut()
            .set_replay_host_files(event_log.host_files.iter().cloned().collect());

        // 若事件日志包含 `.rcap` 转换而来的 `ExternalEscape` / 返回哨兵 / TBI 标记，挂载外部逃逸回放缺页 Hook 与 SVC 拦截器
        let pending_escape_lr = Arc::new(AtomicU64::new(0));
        let pending_escape_terminate = Arc::new(AtomicBool::new(false));
        let pending_prot_retry = Arc::new(AtomicU8::new(0));
        let active_watch: Arc<Mutex<Option<ActiveExternalWatch>>> = Arc::new(Mutex::new(None));
        let micro_dirty = Arc::new(AtomicBool::new(false));
        let tbi_state = Arc::new(Mutex::new(TtTbiState::default()));
        let capture_sentinel = event_log.capture_return_sentinel;
        let capture_tbi = event_log.capture_tbi;
        let has_ext_escapes = event_log
            .events
            .iter()
            .any(|e| matches!(e, ReplayEvent::ExternalEscape(_)));
        if has_ext_escapes || capture_sentinel != 0 || capture_tbi {
            let bus_mem = Arc::clone(&bus);
            let esc_lr_slot = Arc::clone(&pending_escape_lr);
            let esc_term_slot = Arc::clone(&pending_escape_terminate);
            let prot_retry_slot = Arc::clone(&pending_prot_retry);
            let aw_mem = Arc::clone(&active_watch);
            let dirty_mem = Arc::clone(&micro_dirty);
            let tbi_mem = Arc::clone(&tbi_state);
            let sentinel_mem = if capture_sentinel != 0 {
                capture_sentinel
            } else {
                RET_MAGIC_ADDR
            };
            if let Some(uc) = emu.try_uc_mut() {
                let _ = uc.add_mem_hook(
                    unicorn_engine::unicorn_const::HookType::MEM_UNMAPPED
                        | unicorn_engine::unicorn_const::HookType::MEM_PROT,
                    1,
                    0,
                    move |uc, mem_type, addr, _size, _val| {
                        let is_fetch =
                            matches!(mem_type, MemType::FETCH_UNMAPPED | MemType::FETCH_PROT);
                        let is_write =
                            matches!(mem_type, MemType::WRITE_UNMAPPED | MemType::WRITE_PROT);
                        let is_prot_fault = matches!(
                            mem_type,
                            MemType::WRITE_PROT | MemType::FETCH_PROT | MemType::READ_PROT
                        );
                        let canonical = untag_tbi(addr);
                        if is_fetch && (canonical == sentinel_mem || canonical == RET_MAGIC_ADDR) {
                            let _ = uc.emu_stop();
                            return false;
                        }
                        if is_fetch {
                            // 若开启 TBI 且带顶字节标签的 PC 指向已映射且具有 EXEC 权限的 canonical 代码页，先提升并映射 TBI 代码页；
                            // 绝不把仅含 READ 权限的外部页误提升为可执行页，确保其落入外部逃逸回放！
                            if capture_tbi {
                                let uc_page = align_down_4k(addr);
                                let canonical_page = align_down_4k(canonical);
                                let canonical_is_exec = uc.get_data().mem.regions().any(|r| {
                                    r.start <= canonical_page
                                        && r.end > canonical_page
                                        && (r.perms & Prot::EXEC) != Prot::NONE
                                });
                                if uc_page != canonical_page && canonical_is_exec {
                                    return match try_promote_and_map_tbi_alias(
                                        uc,
                                        uc_page,
                                        canonical_page,
                                        false,
                                        true,
                                        is_prot_fault,
                                        &tbi_mem,
                                        &dirty_mem,
                                    ) {
                                        TbiAliasAction::Continue => true,
                                        TbiAliasAction::StopAndRetry => {
                                            prot_retry_slot.store(1, Ordering::Release);
                                            let _ = uc.emu_stop();
                                            false
                                        }
                                        TbiAliasAction::Failed => false,
                                    };
                                }
                            }
                            // 再检查外部逃逸（支持 cur_insn == end_insn 的尾调用逃逸！）
                            if let Some(ev) = bus_mem.replay_external_escape(canonical, false) {
                                let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(sentinel_mem);
                                const TT_RET_REGS: [RegisterARM64; 9] = [
                                    RegisterARM64::X0,
                                    RegisterARM64::X1,
                                    RegisterARM64::X2,
                                    RegisterARM64::X3,
                                    RegisterARM64::X4,
                                    RegisterARM64::X5,
                                    RegisterARM64::X6,
                                    RegisterARM64::X7,
                                    RegisterARM64::X8,
                                ];
                                const TT_Q_REGS: [RegisterARM64; 8] = [
                                    RegisterARM64::Q0,
                                    RegisterARM64::Q1,
                                    RegisterARM64::Q2,
                                    RegisterARM64::Q3,
                                    RegisterARM64::Q4,
                                    RegisterARM64::Q5,
                                    RegisterARM64::Q6,
                                    RegisterARM64::Q7,
                                ];
                                for (i, &r) in TT_RET_REGS.iter().enumerate() {
                                    let _ = uc.reg_write(r, ev.ret_x[i]);
                                }
                                for (i, &qr) in TT_Q_REGS.iter().enumerate() {
                                    let mut raw = [0u8; 16];
                                    raw[0..8].copy_from_slice(&ev.ret_q[i][0].to_le_bytes());
                                    raw[8..16].copy_from_slice(&ev.ret_q[i][1].to_le_bytes());
                                    let _ = uc.reg_write_long(qr, &raw);
                                }
                                let _ = uc.reg_write(RegisterARM64::NZCV, ev.ret_nzcv);
                                apply_tt_escape_mem(uc, &ev, &tbi_mem, &dirty_mem);
                                notify_external_writes(&aw_mem, &bus_mem, &ev.writes);
                                if ev.terminate {
                                    esc_term_slot.store(true, Ordering::Release);
                                } else {
                                    esc_lr_slot.store(lr, Ordering::Release);
                                }
                                let _ = uc.emu_stop();
                                return false;
                            }
                            return false;
                        }
                        // ARM64 TBI 数据访存别名页与 canonical 只读页写升级支持（与 capture_replay 保持一致）
                        let uc_page = align_down_4k(addr);
                        let canonical_page = align_down_4k(canonical);
                        if capture_tbi && uc_page != canonical_page {
                            return match try_promote_and_map_tbi_alias(
                                uc,
                                uc_page,
                                canonical_page,
                                is_write,
                                false,
                                is_prot_fault,
                                &tbi_mem,
                                &dirty_mem,
                            ) {
                                TbiAliasAction::Continue => true,
                                TbiAliasAction::StopAndRetry => {
                                    prot_retry_slot.store(2, Ordering::Release);
                                    let _ = uc.emu_stop();
                                    false
                                }
                                TbiAliasAction::Failed => false,
                            };
                        }
                        if mem_type == MemType::WRITE_PROT
                            && uc_page == canonical_page
                            && uc.get_data().mem.is_page_mapped(canonical_page)
                        {
                            let cur = uc
                                .get_data()
                                .mem
                                .regions()
                                .find(|r| r.start <= canonical_page && r.end > canonical_page)
                                .map(|r| r.perms)
                                .unwrap_or(Prot::READ);
                            let new_prot = cur | Prot::WRITE;
                            let _ = uc.mem_protect(canonical_page, RCAP_PAGE_SIZE as u64, new_prot);
                            if let Ok(st) = tbi_mem.lock() {
                                for &alias in &st.mapped_aliases {
                                    if align_down_4k(untag_tbi(alias)) == canonical_page {
                                        let _ = uc.mem_protect(
                                            alias,
                                            RCAP_PAGE_SIZE as u64,
                                            new_prot,
                                        );
                                    }
                                }
                                if (new_prot & Prot::EXEC) != Prot::NONE {
                                    st.flush_page_tb_with_aliases(uc, canonical_page);
                                }
                            }
                            let _ = uc.ctl_flush_tlb();
                            uc.get_data_mut()
                                .mem
                                .update_vma_page_perms(canonical_page, new_prot);
                            dirty_mem.store(true, Ordering::Relaxed);
                            // 停机退出 cputlb.c 并在新可写 TLB 下重试当前写指令（杜绝 TLB_DISCARD_WRITE 与 SIGBUS，天然兼容任意位宽）
                            prot_retry_slot.store(2, Ordering::Release);
                            let _ = uc.emu_stop();
                            return false;
                        }
                        false
                    },
                );
                let bus_svc = Arc::clone(&bus);
                let aw_svc = Arc::clone(&active_watch);
                let dirty_svc = Arc::clone(&micro_dirty);
                let tbi_svc = Arc::clone(&tbi_state);
                let esc_term_svc = Arc::clone(&pending_escape_terminate);
                uc.get_data_mut().syscall_interceptor = Some(Box::new(move |uc, nr, _args| {
                    let ev = bus_svc.replay_external_escape(nr, true)?;
                    apply_tt_escape_mem(uc, &ev, &tbi_svc, &dirty_svc);
                    notify_external_writes(&aw_svc, &bus_svc, &ev.writes);
                    if ev.terminate {
                        esc_term_svc.store(true, Ordering::Release);
                        let _ = uc.emu_stop();
                    }
                    Some(ev.ret_x[0])
                }));
            }
        }

        let start_insn = event_log.start_insn;
        let mut player = Self {
            tape,
            event_log,
            bus,
            emu,
            cur_insn: start_insn,
            kf_cache: VecDeque::with_capacity(MAX_KEYFRAME_CACHE),
            micro_ring: VecDeque::with_capacity(MAX_MICRO_SNAPSHOTS),
            live_forked: false,
            pending_escape_lr,
            pending_escape_terminate,
            pending_prot_retry,
            capture_sentinel,
            active_watch,
            micro_dirty,
            tbi_state,
        };
        player.restore_keyframe(0)?;
        Ok(player)
    }

    pub fn tape(&self) -> &Tape {
        &self.tape
    }

    pub fn event_log(&self) -> &TapeEventLog {
        &self.event_log
    }

    pub fn emu(&self) -> &AndroidEmulator {
        &self.emu
    }

    pub fn emu_mut(&mut self) -> &mut AndroidEmulator {
        &mut self.emu
    }

    pub fn current_insn(&self) -> u64 {
        self.cur_insn
    }

    pub fn start_insn(&self) -> u64 {
        self.event_log.start_insn
    }

    pub fn total_insns(&self) -> u64 {
        self.event_log.end_insn
    }

    pub fn bookmarks(&self) -> &[(u64, String)] {
        &self.event_log.bookmarks
    }

    pub fn is_live_forked(&self) -> bool {
        self.live_forked
    }

    /// 显式切换为实时分叉模式（允许修改寄存器/内存并脱离录制历史继续探索）
    pub fn enter_live_fork(&mut self) {
        self.live_forked = true;
        self.bus.set_live_fork(true);
        self.micro_ring.clear();
    }

    /// 从 LRU 缓存获取或物化指定关键帧 `kf_idx`
    fn get_keyframe_state(&mut self, kf_idx: usize) -> EmuResult<TapeFullState> {
        if let Some(pos) = self.kf_cache.iter().position(|(i, _)| *i == kf_idx) {
            let entry = self.kf_cache.remove(pos).unwrap();
            let cloned = entry.1.clone();
            self.kf_cache.push_back(entry);
            return Ok(cloned);
        }
        let (_, state) = self.tape.materialize_index(kf_idx)?;
        if self.kf_cache.len() >= MAX_KEYFRAME_CACHE {
            self.kf_cache.pop_front();
        }
        self.kf_cache.push_back((kf_idx, state.clone()));
        Ok(state)
    }

    /// 恢复至关键帧 `kf_idx`，并同步精确事件游标（自动清空旧窗口微快照环与 TBI 别名映射）
    fn restore_keyframe(&mut self, kf_idx: usize) -> EmuResult<()> {
        let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
        let state = self.get_keyframe_state(kf_idx)?;
        if let Some(uc) = self.emu.try_uc_mut() {
            if let Ok(mut st) = self.tbi_state.lock() {
                st.unmap_all(uc);
            }
        }
        // 必须先退出 LiveFork 再调用 apply_tape_state，确保 restore_tape_state 按确定性回放路径保留 BCLK 与离线 sysroot 语义
        let was_forked = self.live_forked;
        self.bus.set_live_fork(false);
        if let Err(e) = self.emu.apply_tape_state(state) {
            self.bus.set_live_fork(was_forked);
            return Err(e);
        }
        let ev_cursor = self.bus.event_cursor_for_keyframe(kf_insn);
        self.bus.set_cur_insn(kf_insn);
        self.bus.set_replay_cursor(ev_cursor);
        self.live_forked = false;
        self.cur_insn = kf_insn;
        self.micro_ring.clear();
        self.micro_dirty.store(false, Ordering::Relaxed);
        Ok(())
    }

    /// 尝试从微快照环恢复最接近且 `<= target_insn` 的内存微快照（严格校验 `layout_epoch`，失败安全回退关键帧）
    fn try_restore_micro_snapshot(&mut self, target_insn: u64, min_insn: u64) -> EmuResult<bool> {
        let best_pos = self
            .micro_ring
            .iter()
            .enumerate()
            .filter(|(_, m)| m.insn >= min_insn && m.insn <= target_insn)
            .max_by_key(|(_, m)| m.insn)
            .map(|(i, _)| i);
        let Some(idx) = best_pos else {
            return Ok(false);
        };
        let cur_epoch = self.emu.cpu().get_data().mem.layout_epoch();
        if self.micro_ring[idx].layout_epoch != cur_epoch {
            return Ok(false);
        }
        let vfs_state = self.micro_ring[idx].vfs.clone();
        let tramp_state = self.micro_ring[idx].trampolines.clone();
        let insn = self.micro_ring[idx].insn;
        let ev_cursor = self.micro_ring[idx].event_cursor;

        if self.emu.restore_snapshot(&self.micro_ring[idx].emu_snap).is_err() {
            return Ok(false);
        }
        // 微快照回滚后同步刷清 TBI 别名页 TB 缓存，防止自修改代码在 TBI 别名上执行陈旧 JIT 块
        if let Some(uc) = self.emu.try_uc_mut() {
            if let Ok(st) = self.tbi_state.lock() {
                for &alias in &st.mapped_aliases {
                    let _ = uc.ctl_remove_cache(alias, alias.saturating_add(RCAP_PAGE_SIZE as u64));
                }
            }
        }
        // 先退出 LiveFork 再调用 restore_tape_state，避免 is_tt_replaying() 返回 false 导致 boot_clock_ns/sysroot_mounts 误走实钟分支
        let was_forked = self.live_forked;
        self.bus.set_live_fork(false);
        {
            let d = self.emu.cpu_mut().get_data_mut();
            d.vfs.restore_tape_state(vfs_state);
            d.manual_stop = false;
            d.tt_stopped_at_pc = false;
        }
        {
            let mem = std::mem::replace(
                &mut self.emu.cpu_mut().get_data_mut().mem,
                crate::memory::MemoryManager::new(0, 0),
            );
            let mut tramps = std::mem::take(&mut self.emu.cpu_mut().get_data_mut().trampolines);
            let res = tramps.restore_tape_state_and_rewrite(self.emu.cpu_mut(), &mem, tramp_state);
            let d = self.emu.cpu_mut().get_data_mut();
            d.mem = mem;
            d.trampolines = tramps;
            if res.is_err() {
                self.bus.set_live_fork(was_forked);
                return Ok(false);
            }
        }
        self.bus.set_cur_insn(insn);
        self.bus.set_replay_cursor(ev_cursor);
        self.live_forked = false;
        self.cur_insn = insn;
        Ok(true)
    }

    fn capture_micro_snapshot(&mut self) {
        if let Ok(emu_snap) = self.emu.capture_snapshot() {
            let d = self.emu.cpu().get_data();
            let ms = MicroSnapshot {
                insn: self.cur_insn,
                event_cursor: self.bus.replay_cursor(),
                layout_epoch: d.mem.layout_epoch(),
                emu_snap,
                vfs: d.vfs.export_tape_state(),
                trampolines: d.trampolines.export_tape_state(),
            };
            // 按 insn 去重，防止重复 seek 用同指令快照挤占微快照环
            if let Some(pos) = self.micro_ring.iter().position(|m| m.insn == self.cur_insn) {
                self.micro_ring[pos] = ms;
                return;
            }
            if self.micro_ring.len() >= MAX_MICRO_SNAPSHOTS {
                self.micro_ring.pop_front();
            }
            self.micro_ring.push_back(ms);
        }
    }

    /// 精确前向确定性重放到 `target_insn`（要求 `target_insn >= self.cur_insn`）
    fn replay_forward_to(
        &mut self,
        target_insn: u64,
        capture_micro_at: &[u64],
    ) -> EmuResult<()> {
        if target_insn <= self.cur_insn {
            return Ok(());
        }
        // 分段在指定的微快照锚点处停下留档，加速后续连续 rs 单步回退
        let mut stops: Vec<u64> = capture_micro_at
            .iter()
            .copied()
            .filter(|&s| s > self.cur_insn && s < target_insn)
            .collect();
        stops.sort_unstable();
        stops.dedup();
        stops.push(target_insn);

        for stop_at in stops {
            self.run_replay_until(stop_at)?;
            if stop_at < target_insn {
                self.capture_micro_snapshot();
            }
        }
        Ok(())
    }

    /// 底层 Unicorn 确定性重放循环：从当前 `cur_insn` 精准执行到 `stop_insn`（自动跨越多次调用边界）
    fn run_replay_until(&mut self, stop_insn: u64) -> EmuResult<()> {
        let cap_sent = self.capture_sentinel;
        let stop_addr = if cap_sent != 0 {
            cap_sent
        } else {
            RET_MAGIC_ADDR
        };
        let is_stop_pc =
            |p: u64| untag_tbi(p) == RET_MAGIC_ADDR || (cap_sent != 0 && untag_tbi(p) == cap_sent);
        while self.cur_insn < stop_insn {
            let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            if is_stop_pc(pc) {
                if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                    self.restore_keyframe(cb_idx)?;
                    pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                    if is_stop_pc(pc) {
                        return Err(EmuError::Backend(format!(
                            "时间旅行调用边界关键帧 #{cb_idx} (insn={}) 仍位于返回哨兵地址",
                            self.cur_insn
                        )));
                    }
                } else {
                    return Err(EmuError::Backend(format!(
                        "时间旅行重放提前返回到哨兵地址 0x{pc:016x} @ insn={} (target={stop_insn})",
                        self.cur_insn
                    )));
                }
            }

            let bus_h = Arc::clone(&self.bus);
            let stopped_by_hook = Arc::new(AtomicBool::new(false));
            let stopped_h = Arc::clone(&stopped_by_hook);
            let hook_id = {
                let uc = self.emu.try_uc_mut().ok_or_else(|| {
                    EmuError::Backend("时间旅行回放仅支持 Unicorn 后端".to_string())
                })?;
                uc.get_data_mut().tt_stopped_at_pc = false;
                uc.add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                    let c_addr = untag_tbi(addr);
                    if c_addr == RET_MAGIC_ADDR || (cap_sent != 0 && c_addr == cap_sent) {
                        return;
                    }
                    let cur = bus_h.cur_insn();
                    if cur >= stop_insn {
                        stopped_h.store(true, Ordering::Relaxed);
                        uc.get_data_mut().tt_stopped_at_pc = true;
                        let _ = uc.emu_stop();
                        return;
                    }
                    bus_h.fetch_add_insn();
                })
                .map_err(|e| EmuError::Backend(format!("挂载时间旅行回放 Hook 失败: {e:?}")))?
            };

            // 保证回放 code_hook 严格先于 HLE/JNI 跳板 Hook 执行，防止在跳板边界停驻时双重执行
            if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
                if let Some(uc) = self.emu.try_uc_mut() {
                    let _ = uc.remove_hook(hook_id);
                }
                return Err(err);
            }

            let res = {
                let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                self.pending_escape_lr.store(0, Ordering::Release);
                self.pending_escape_terminate.store(false, Ordering::Release);
                self.pending_prot_retry.store(0, Ordering::Release);
                let r = uc.emu_start(pc, stop_addr, 0, 0);
                let _ = uc.remove_hook(hook_id);
                uc.get_data_mut().tt_stopped_at_pc = false;
                r
            };
            if self.micro_dirty.swap(false, Ordering::AcqRel) {
                self.micro_ring.clear();
            }
            let prot_retry = self.pending_prot_retry.swap(0, Ordering::AcqRel);
            if prot_retry != 0 {
                if prot_retry == 2 {
                    self.bus.dec_insn_on_crash();
                }
                self.cur_insn = self.bus.cur_insn();
                continue;
            }
            self.cur_insn = self.bus.cur_insn();
            if self.pending_escape_terminate.swap(false, Ordering::AcqRel) {
                break;
            }
            let esc_lr = self.pending_escape_lr.swap(0, Ordering::AcqRel);
            if esc_lr != 0 {
                let _ = self.emu.cpu_mut().reg_write(RegisterARM64::PC, esc_lr);
                if self.cur_insn >= stop_insn {
                    break;
                }
                continue;
            }
            if let Err(err) = res {
                if !stopped_by_hook.load(Ordering::Relaxed) && self.cur_insn < stop_insn {
                    return Err(EmuError::Backend(format!(
                        "时间旅行重放异常 @ insn={} (target={stop_insn}): {err:?}",
                        self.cur_insn
                    )));
                }
            }
            if stopped_by_hook.load(Ordering::Relaxed) || self.cur_insn >= stop_insn {
                break;
            }
        }
        Ok(())
    }

    /// 瞬间定位到任意目标指令 `target_insn`（自动选取最佳关键帧/微快照/增量前向路径）
    pub fn seek_insn(&mut self, target_insn: u64) -> EmuResult<TimeTravelStop> {
        let clamped = target_insn.clamp(self.event_log.start_insn, self.event_log.end_insn);
        if !self.live_forked && clamped == self.cur_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::Step {
                insn: self.cur_insn,
                pc,
            });
        }

        let kf_idx = self.tape.nearest_keyframe_index(clamped);
        let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);

        // 判断是否可以直接从当前状态小幅前向重放
        let can_continue_from_cur = !self.live_forked && clamped > self.cur_insn && self.cur_insn >= kf_insn;

        if !can_continue_from_cur {
            // 若在微快照环中找到比关键帧更近的状态，优先用微快照 (<0.1ms!)
            let used_micro = if !self.live_forked && clamped > kf_insn {
                self.try_restore_micro_snapshot(clamped, kf_insn)?
            } else {
                false
            };
            if !used_micro {
                self.restore_keyframe(kf_idx)?;
            }
        }

        // 若目标距离当前大于 8 条指令，在末尾留下密集微快照锚点，让接下来的连续 `rs` 几乎零延迟
        let anchors: Vec<u64> = if clamped.saturating_sub(self.cur_insn) > 8 {
            [64u64, 32, 16, 8, 4, 2]
                .iter()
                .filter_map(|&off| clamped.checked_sub(off))
                .filter(|&a| a > self.cur_insn)
                .collect()
        } else {
            Vec::new()
        };
        self.replay_forward_to(clamped, &anchors)?;

        let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
        Ok(TimeTravelStop::Step {
            insn: self.cur_insn,
            pc,
        })
    }

    /// 跳转到命名书签
    pub fn seek_bookmark(&mut self, label: &str) -> EmuResult<TimeTravelStop> {
        let target = self
            .event_log
            .bookmarks
            .iter()
            .rev()
            .find(|(_, l)| l == label)
            .map(|(ins, _)| *ins)
            .ok_or_else(|| {
                EmuError::Backend(format!("时间轴中未找到书签 `{label}`"))
            })?;
        self.seek_insn(target)
    }

    /// 单步前向执行 `steps` 条指令（`steps == 0` 返回当前位置，不移动）
    pub fn step_forward(&mut self, steps: u64) -> EmuResult<TimeTravelStop> {
        if steps == 0 {
            return self.seek_insn(self.cur_insn);
        }
        if self.cur_insn >= self.event_log.end_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        let target = self.cur_insn.saturating_add(steps);
        if target >= self.event_log.end_insn {
            self.seek_insn(self.event_log.end_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::Step {
                insn: self.cur_insn,
                pc,
            });
        }
        self.seek_insn(target)
    }

    /// 单步回退 `steps` 条指令（对应 GDB `bs` / `rsi`；`steps == 0` 返回当前位置）
    pub fn step_backward(&mut self, steps: u64) -> EmuResult<TimeTravelStop> {
        if steps == 0 {
            return self.seek_insn(self.cur_insn);
        }
        if self.cur_insn <= self.event_log.start_insn {
            if self.live_forked {
                self.seek_insn(self.event_log.start_insn)?;
            }
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }
        let target = self
            .cur_insn
            .saturating_sub(steps)
            .max(self.event_log.start_insn);
        self.seek_insn(target)
    }

    /// 前向继续执行直到命中下一个断点、内存观察点或录制历史终点
    ///
    /// 符合 GDB RSP 正向语义：
    /// - 断点停在命中指令执行前（`insn`）；
    /// - 观察点停在命中指令执行后（`insn + 1`），此时新值已写入内存便于 GDB 对比 Old/New value。
    pub fn continue_forward(
        &mut self,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
    ) -> EmuResult<TimeTravelStop> {
        if self.live_forked {
            return Err(EmuError::Backend(
                "当前处于 Live Fork 模式，请先 seek/step_backward 回到录制轨道或使用实时继续"
                    .to_string(),
            ));
        }
        if self.cur_insn >= self.event_log.end_insn {
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        if breakpoints.is_empty() && watchpoints.is_empty() {
            self.seek_insn(self.event_log.end_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogEnd {
                insn: self.cur_insn,
                pc,
            });
        }
        let start_insn = self.cur_insn;
        let end_insn = self.event_log.end_insn;
        let hit = self.scan_window(start_insn, end_insn, breakpoints, watchpoints, true)?;
        match hit {
            Some(stop) => {
                match stop {
                    TimeTravelStop::Breakpoint { insn, .. } => {
                        self.seek_insn(insn)?;
                    }
                    TimeTravelStop::Watchpoint { insn, .. } => {
                        // 正向观察点停在执行完该访存指令后的边界（insn + 1），使 GDB 读内存立即看到新值
                        let post_insn = insn.saturating_add(1).min(end_insn);
                        self.seek_insn(post_insn)?;
                    }
                    _ => {}
                }
                Ok(stop)
            }
            None => {
                self.seek_insn(end_insn)?;
                let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                Ok(TimeTravelStop::LogEnd {
                    insn: self.cur_insn,
                    pc,
                })
            }
        }
    }

    /// 反向继续执行（对应 GDB `bc` / `rc`）：按关键帧窗口倒序扫描，精准停在 `< cur_insn` 的最后一次断点或观察点命中处
    pub fn continue_backward(
        &mut self,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
    ) -> EmuResult<TimeTravelStop> {
        if self.cur_insn <= self.event_log.start_insn {
            if self.live_forked {
                self.seek_insn(self.event_log.start_insn)?;
            }
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }
        if breakpoints.is_empty() && watchpoints.is_empty() {
            self.seek_insn(self.event_log.start_insn)?;
            let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            return Ok(TimeTravelStop::LogBegin {
                insn: self.cur_insn,
                pc,
            });
        }

        let mut window_end = self.cur_insn; // 搜索区间 [kf_insn, window_end)
        let mut kf_idx = self.tape.nearest_keyframe_index(window_end.saturating_sub(1));

        loop {
            let kf_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
            self.restore_keyframe(kf_idx)?;
            let last_hit = self.scan_window(kf_insn, window_end, breakpoints, watchpoints, false)?;
            if let Some(stop) = last_hit {
                let target_insn = match stop {
                    TimeTravelStop::Breakpoint { insn, .. }
                    | TimeTravelStop::Watchpoint { insn, .. } => insn,
                    _ => kf_insn,
                };
                self.seek_insn(target_insn)?;
                return Ok(stop);
            }
            if kf_idx == 0 || kf_insn <= self.event_log.start_insn {
                self.seek_insn(self.event_log.start_insn)?;
                let pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                return Ok(TimeTravelStop::LogBegin {
                    insn: self.cur_insn,
                    pc,
                });
            }
            window_end = kf_insn;
            kf_idx -= 1;
        }
    }

    /// 在当前状态（要求 `self.cur_insn == win_start`）上扫描 `[win_start, win_end)` 区间内的断点/观察点命中。
    /// - `stop_at_first = true`（前向 `continue`）：跳过 `win_start` 自身断点（不跳过观察点），命中观察点后待该指令执行完在下一条指令边界停下；
    /// - `stop_at_first = false`（反向 `continue`）：扫完整段区间并保留最后一次命中（`insn < win_end`）。
    fn scan_window(
        &mut self,
        win_start: u64,
        win_end: u64,
        breakpoints: &HashSet<u64>,
        watchpoints: &[Watchpoint],
        stop_at_first: bool,
    ) -> EmuResult<Option<TimeTravelStop>> {
        if win_end <= win_start {
            return Ok(None);
        }
        let hit_slot: Arc<Mutex<Option<TimeTravelStop>>> = Arc::new(Mutex::new(None));
        let hit_found = Arc::new(AtomicBool::new(false));
        let stop_before_next_insn = Arc::new(AtomicBool::new(false));
        let cap_sent = self.capture_sentinel;
        let stop_addr = if cap_sent != 0 {
            cap_sent
        } else {
            RET_MAGIC_ADDR
        };
        let is_stop_pc =
            |p: u64| untag_tbi(p) == RET_MAGIC_ADDR || (cap_sent != 0 && untag_tbi(p) == cap_sent);

        while self.cur_insn < win_end {
            if stop_at_first && hit_found.load(Ordering::Relaxed) {
                break;
            }
            let mut pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
            if is_stop_pc(pc) {
                if let Some(cb_idx) = self.tape.call_boundary_keyframe_at(self.cur_insn) {
                    self.restore_keyframe(cb_idx)?;
                    pc = self.emu.cpu().reg_read(RegisterARM64::PC)?;
                    if is_stop_pc(pc) {
                        break;
                    }
                } else {
                    break;
                }
            }

            let bus_h = Arc::clone(&self.bus);
            let bps = breakpoints.clone();
            let wps = watchpoints.to_vec();
            let hit_code = Arc::clone(&hit_slot);
            let hit_mem = Arc::clone(&hit_slot);
            let found_code = Arc::clone(&hit_found);
            let found_mem = Arc::clone(&hit_found);
            let stop_next_code = Arc::clone(&stop_before_next_insn);
            let stop_next_mem = Arc::clone(&stop_before_next_insn);
            let stopped_by_hook = Arc::new(AtomicBool::new(false));
            let stopped_code = Arc::clone(&stopped_by_hook);
            let cur_pc_slot = Arc::new(AtomicU64::new(0));
            let cur_pc_code = Arc::clone(&cur_pc_slot);
            let cur_pc_mem = Arc::clone(&cur_pc_slot);

            if !watchpoints.is_empty() {
                if let Ok(mut g) = self.active_watch.lock() {
                    *g = Some(ActiveExternalWatch {
                        watchpoints: watchpoints.to_vec(),
                        hit_slot: Arc::clone(&hit_slot),
                        hit_found: Arc::clone(&hit_found),
                        stop_next: Arc::clone(&stop_before_next_insn),
                        cur_pc: Arc::clone(&cur_pc_slot),
                        win_end,
                        stop_at_first,
                    });
                }
            }

            let (code_hook, mem_hook) = {
                let uc = self.emu.try_uc_mut().ok_or_else(|| {
                    EmuError::Backend("时间旅行扫描仅支持 Unicorn 后端".to_string())
                })?;
                uc.get_data_mut().tt_stopped_at_pc = false;

                let bps_canon: HashSet<u64> = bps.iter().map(|&b| untag_tbi(b)).collect();
                let code_hook = uc
                    .add_code_hook(0, u64::MAX, move |uc, addr, _size| {
                        let c_addr = untag_tbi(addr);
                        if c_addr == RET_MAGIC_ADDR || (cap_sent != 0 && c_addr == cap_sent) {
                            return;
                        }
                        if stop_at_first && stop_next_code.load(Ordering::Relaxed) {
                            stopped_code.store(true, Ordering::Relaxed);
                            uc.get_data_mut().tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        let cur = bus_h.cur_insn();
                        if cur >= win_end {
                            stopped_code.store(true, Ordering::Relaxed);
                            uc.get_data_mut().tt_stopped_at_pc = true;
                            let _ = uc.emu_stop();
                            return;
                        }
                        cur_pc_code.store(addr, Ordering::Relaxed);
                        let skip_start_bp = stop_at_first && cur == win_start;
                        if !skip_start_bp && (bps.contains(&addr) || bps_canon.contains(&c_addr)) {
                            if !stop_at_first || !found_code.swap(true, Ordering::Relaxed) {
                                if let Ok(mut g) = hit_code.lock() {
                                    *g = Some(TimeTravelStop::Breakpoint { insn: cur, pc: addr });
                                }
                            }
                            if stop_at_first {
                                stopped_code.store(true, Ordering::Relaxed);
                                uc.get_data_mut().tt_stopped_at_pc = true;
                                let _ = uc.emu_stop();
                                return;
                            }
                        }
                        bus_h.fetch_add_insn();
                    })
                    .map_err(|e| EmuError::Backend(format!("挂载窗口扫描 code_hook 失败: {e:?}")))?;

                let mem_hook = if !wps.is_empty() {
                    let bus_m = Arc::clone(&self.bus);
                    match uc.add_mem_hook(
                        unicorn_engine::unicorn_const::HookType::MEM_READ
                            | unicorn_engine::unicorn_const::HookType::MEM_WRITE,
                        0,
                        u64::MAX,
                        move |_uc, mem_type, access_addr, size, value| {
                            let is_write = matches!(mem_type, MemType::WRITE);
                            // cur_insn 已在 code_hook 中 +1，因此当前正在执行的指令索引是 cur_insn - 1
                            let insn = bus_m.cur_insn().saturating_sub(1);
                            if insn >= win_end {
                                return true;
                            }
                            let canon_access = untag_tbi(access_addr);
                            for wp in &wps {
                                let wp_canon = Watchpoint {
                                    addr: untag_tbi(wp.addr),
                                    len: wp.len,
                                    kind: wp.kind,
                                };
                                if wp.matches(access_addr, size, is_write)
                                    || wp_canon.matches(canon_access, size, is_write)
                                {
                                    if stop_at_first && found_mem.swap(true, Ordering::Relaxed) {
                                        return true;
                                    }
                                    let pc = cur_pc_mem.load(Ordering::Relaxed);
                                    // 上报给 GDB 的地址必须落在 [wp.addr, wp.addr + wp.len) 内（保留 wp.addr 的 TBI 标签）
                                    let canon_reported = canon_access.max(wp_canon.addr);
                                    let reported_addr = wp
                                        .addr
                                        .wrapping_add(canon_reported.saturating_sub(wp_canon.addr));
                                    if let Ok(mut g) = hit_mem.lock() {
                                        *g = Some(TimeTravelStop::Watchpoint {
                                            insn,
                                            pc,
                                            addr: reported_addr,
                                            access_addr,
                                            size,
                                            kind: wp.kind,
                                            is_write,
                                            value,
                                        });
                                    }
                                    if stop_at_first {
                                        // 不在 mem_hook 中途强停（避免撕裂 stp/ldp/post-index），在下一条指令边界停下
                                        stop_next_mem.store(true, Ordering::Relaxed);
                                    }
                                    break;
                                }
                            }
                            true
                        },
                    ) {
                        Ok(h) => Some(h),
                        Err(e) => {
                            let _ = uc.remove_hook(code_hook);
                            if let Ok(mut g) = self.active_watch.lock() {
                                *g = None;
                            }
                            return Err(EmuError::Backend(format!(
                                "挂载观察点 mem_hook 失败: {e:?}"
                            )));
                        }
                    }
                } else {
                    None
                };
                (code_hook, mem_hook)
            };

            // 保证扫描 code_hook 严格先于 HLE/JNI 跳板 Hook 执行
            if let Err(err) = self.emu.move_builtin_code_hooks_to_tail() {
                if let Some(uc) = self.emu.try_uc_mut() {
                    let _ = uc.remove_hook(code_hook);
                    if let Some(mh) = mem_hook {
                        let _ = uc.remove_hook(mh);
                    }
                }
                if let Ok(mut g) = self.active_watch.lock() {
                    *g = None;
                }
                return Err(err);
            }

            let res = {
                let uc = self.emu.try_uc_mut().expect("Unicorn backend");
                self.pending_escape_lr.store(0, Ordering::Release);
                self.pending_escape_terminate.store(false, Ordering::Release);
                self.pending_prot_retry.store(0, Ordering::Release);
                let r = uc.emu_start(pc, stop_addr, 0, 0);
                let _ = uc.remove_hook(code_hook);
                if let Some(mh) = mem_hook {
                    let _ = uc.remove_hook(mh);
                }
                uc.get_data_mut().tt_stopped_at_pc = false;
                r
            };
            if let Ok(mut g) = self.active_watch.lock() {
                *g = None;
            }
            if self.micro_dirty.swap(false, Ordering::AcqRel) {
                self.micro_ring.clear();
            }
            let prot_retry = self.pending_prot_retry.swap(0, Ordering::AcqRel);
            if prot_retry != 0 {
                if prot_retry == 2 {
                    self.bus.dec_insn_on_crash();
                }
                self.cur_insn = self.bus.cur_insn();
                continue;
            }
            self.cur_insn = self.bus.cur_insn();
            if self.pending_escape_terminate.swap(false, Ordering::AcqRel) {
                break;
            }
            let esc_lr = self.pending_escape_lr.swap(0, Ordering::AcqRel);
            if esc_lr != 0 {
                let _ = self.emu.cpu_mut().reg_write(RegisterARM64::PC, esc_lr);
                if (stop_at_first && hit_found.load(Ordering::Relaxed)) || self.cur_insn >= win_end
                {
                    break;
                }
                continue;
            }
            if let Err(err) = res {
                if !stopped_by_hook.load(Ordering::Relaxed) && self.cur_insn < win_end {
                    return Err(EmuError::Backend(format!(
                        "时间旅行窗口扫描异常 @ insn={} ([{win_start}, {win_end})): {err:?}",
                        self.cur_insn
                    )));
                }
            }
            if stopped_by_hook.load(Ordering::Relaxed)
                || (stop_at_first && hit_found.load(Ordering::Relaxed))
                || self.cur_insn >= win_end
            {
                break;
            }
        }
        let res = hit_slot.lock().ok().and_then(|g| g.clone());
        Ok(res)
    }

    /// 便捷反向污点溯源：从当前指令向回查找最近一次写/读 `[addr, addr+len)` 的指令并自动跳转过去；
    /// 若未命中则保持原 `cur_insn` 不变（不静默跳回 0）。
    pub fn find_prev_mem_access(
        &mut self,
        addr: u64,
        len: u64,
        kind: WatchKind,
    ) -> EmuResult<Option<WatchHit>> {
        let orig_insn = self.cur_insn;
        let wp = [Watchpoint { addr, len, kind }];
        let empty = HashSet::new();
        match self.continue_backward(&empty, &wp)? {
            TimeTravelStop::Watchpoint {
                insn,
                pc,
                access_addr,
                size,
                kind,
                is_write,
                value,
                ..
            } => Ok(Some(WatchHit {
                insn,
                pc,
                addr: access_addr,
                size,
                kind,
                is_write,
                value,
            })),
            _ => {
                self.seek_insn(orig_insn)?;
                Ok(None)
            }
        }
    }

    /// 便捷前向查找下一次写/读 `[addr, addr+len)` 的指令并自动跳转至该指令执行前（与 `find_prev_mem_access` 对称）；
    /// 若未命中则保持原 `cur_insn` 不变。
    pub fn find_next_mem_access(
        &mut self,
        addr: u64,
        len: u64,
        kind: WatchKind,
    ) -> EmuResult<Option<WatchHit>> {
        let orig_insn = self.cur_insn;
        let end_insn = self.event_log.end_insn;
        if orig_insn >= end_insn {
            return Ok(None);
        }
        let scan_start = orig_insn.saturating_add(1);
        if scan_start >= end_insn {
            return Ok(None);
        }
        self.seek_insn(scan_start)?;
        let wp = [Watchpoint { addr, len, kind }];
        let empty = HashSet::new();
        // scan_window 在 stop_at_first=true 时不会跳过 win_start 的观察点，故严格覆盖 [orig_insn+1, end_insn)
        let hit = self.scan_window(scan_start, end_insn, &empty, &wp, true)?;
        match hit {
            Some(TimeTravelStop::Watchpoint {
                insn,
                pc,
                access_addr,
                size,
                kind,
                is_write,
                value,
                ..
            }) => {
                self.seek_insn(insn)?;
                Ok(Some(WatchHit {
                    insn,
                    pc,
                    addr: access_addr,
                    size,
                    kind,
                    is_write,
                    value,
                }))
            }
            _ => {
                self.seek_insn(orig_insn)?;
                Ok(None)
            }
        }
    }

    /// 确定性逐位自检：从关键帧 `0` 全程前向重放经过每个关键帧 `K_i`，逐寄存器（含 NEON `Q0..Q31`/`FPCR`/`FPSR`）校验与录制快照 100% bit-exact 一致
    pub fn verify_determinism(&mut self) -> EmuResult<usize> {
        let kf_count = self.tape.len();
        if kf_count <= 1 {
            return Ok(kf_count);
        }
        self.restore_keyframe(0)?;
        for kf_idx in 1..kf_count {
            let expected_state = self.get_keyframe_state(kf_idx)?;
            let target_insn = self.tape.keyframe_insn(kf_idx).unwrap_or(0);
            self.run_replay_until(target_insn)?;
            if self.cur_insn != target_insn {
                return Err(EmuError::Backend(format!(
                    "时间旅行确定性校验指令数漂移 @ keyframe #{kf_idx}: actual={} expected={target_insn}",
                    self.cur_insn
                )));
            }
            // 多调用边界关键帧的 PC/X0..X7 由宿主 `prepare_call` 注入，校验完前序指令数后直接切换进入下一调用
            if self
                .tape
                .keyframe_label(kf_idx)
                .is_some_and(|l| l.starts_with("call_boundary_"))
            {
                self.restore_keyframe(kf_idx)?;
                continue;
            }
            let actual = capture_generic_context(self.emu.cpu())?;
            let exp = &expected_state.regs;
            if actual.pc != exp.pc
                || actual.sp != exp.sp
                || actual.x != exp.x
                || (actual.pstate & 0xF000_0000) != (exp.pstate & 0xF000_0000)
                || actual.tpidr_el0 != exp.tpidr_el0
                || actual.q != exp.q
                || actual.fpcr != exp.fpcr
                || actual.fpsr != exp.fpsr
            {
                let mut diffs = Vec::new();
                for i in 0..31 {
                    if actual.x[i] != exp.x[i] {
                        diffs.push(format!("X{i}:0x{:x}!=0x{:x}", actual.x[i], exp.x[i]));
                    }
                }
                if (actual.pstate & 0xF000_0000) != (exp.pstate & 0xF000_0000) {
                    diffs.push(format!("NZCV:0x{:x}!=0x{:x}", actual.pstate, exp.pstate));
                }
                return Err(EmuError::Backend(format!(
                    "时间旅行确定性校验漂移 @ keyframe #{kf_idx} (insn={target_insn}): \
                     PC actual=0x{:x} expected=0x{:x}, SP actual=0x{:x} expected=0x{:x}, diffs=[{}]",
                    actual.pc,
                    exp.pc,
                    actual.sp,
                    exp.sp,
                    diffs.join(", ")
                )));
            }
        }
        Ok(kf_count)
    }

    /// 格式化当前 PC 附近的模块+偏移与寄存器摘要（供 MCP / GDB monitor / Web UI 使用）
    pub fn describe_location(&self, pc: u64) -> String {
        for m in self.emu.linker().all_modules() {
            if pc >= m.base_addr && pc < m.base_addr.saturating_add(m.image_size) {
                return format!("{}+0x{:x}", m.name, pc - m.base_addr);
            }
        }
        format!("0x{pc:016x}")
    }

    /// 按固定顺序读取全部 31 个 GPR + SP + PC + NZCV + TPIDR_EL0（供 JS / MCP / Web UI 确定性输出）
    pub fn snapshot_regs_ordered(&self) -> EmuResult<Vec<(String, u64)>> {
        let g = capture_generic_context(self.emu.cpu())?;
        let mut out = Vec::with_capacity(35);
        for (i, &val) in g.x.iter().enumerate() {
            out.push((format!("x{i}"), val));
        }
        out.push(("sp".to_string(), g.sp));
        out.push(("pc".to_string(), g.pc));
        out.push(("nzcv".to_string(), g.pstate));
        out.push(("tpidr_el0".to_string(), g.tpidr_el0));
        Ok(out)
    }

    /// 读取当前所有 31 个 GPR + SP + PC + NZCV + TPIDR_EL0 有序映射
    pub fn snapshot_regs_map(&self) -> EmuResult<BTreeMap<String, u64>> {
        Ok(self.snapshot_regs_ordered()?.into_iter().collect())
    }
}
