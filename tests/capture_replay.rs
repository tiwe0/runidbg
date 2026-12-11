//! 桌面端 `.rcap` 真机捕获 1:1 确定性回放、TBI 别名相干、What-If 改参重跑（HLE + Hybrid JNI + QuickJS/MCP）
//! 以及 `.rcap` -> `.rtape` 时间旅行反向调试端到端回归测试。

use std::path::PathBuf;

use runidbg_arm64_emu_tracer::backend::CpuBackend;
use runidbg_arm64_emu_tracer::capture::{
    CaptureArchive, CaptureCpuState, CaptureEvent, CaptureExitState, CaptureJniMeta,
    CaptureMemPatch, CaptureMeta, CaptureModule, CaptureNativeEscape, CapturePage, CaptureSvcEvent,
    CaptureTerminatedReason, RCAP_PAGE_SIZE, RCAP_PERM_EXEC, RCAP_PERM_READ, RCAP_PERM_WRITE,
};
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::tracer::{
    BinaryTracer, TraceArchivePackOptions, TraceLevel, TraceReader,
};
use runidbg_arm64_emu_tracer::{
    AndroidEmulator, CaptureLoadOptions, CaptureReplayMode, CaptureResumeOptions, RecordConfig,
    TimeTravelPlayer, WatchKind,
};

fn temp_file(tag: &str, ext: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "runidbg_cap_{tag}_{}_{}.{ext}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn make_code_page(addr: u64, asm: &str) -> CapturePage {
    let bytes = assemble(asm, addr).expect("assemble");
    let mut page = [0u8; RCAP_PAGE_SIZE];
    page[..bytes.len()].copy_from_slice(&bytes);
    CapturePage::from_array(addr, RCAP_PERM_READ | RCAP_PERM_EXEC, true, &page)
}

#[test]
fn desktop_capture_deterministic_replay_verify_and_rtrace_export() {
    let code_base = 0x0000_007a_0001_0000u64;
    let data_base = 0x0000_007a_1000_0000u64;
    let stack_base = 0x0000_007f_8000_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_0000u64;
    let ext_helper_pc = 0x0000_007b_0020_0000u64;

    // 1. 调外部函数 ext_helper_pc(data_base) -> 外部写入 data_base[0..4] = 0x10,0x20,0x30,0x40 并返回 5
    // 2. 调 SVC #0 (SYS_getrandom=278) -> 外部写入 data_base[4..8] = 0x01,0x02,0x03,0x04 并返回 4
    // 3. 累加 data_base[0..8] + ret1 + ret2 返回
    let asm = r#"
        stp x29, x30, [sp, #-32]!
        mov x19, x0
        mov x20, x1
        blr x20
        mov x21, x0
        mov x0, x19
        add x0, x0, #4
        mov x1, #4
        mov x2, #0
        mov x8, #278
        svc #0
        add x21, x21, x0
        mov x22, #0
        mov x23, #0
    loop:
        ldrb w9, [x19, x22]
        add x23, x23, x9
        add x22, x22, #1
        cmp x22, #8
        b.lt loop
        add x0, x21, x23
        ldp x29, x30, [sp], #32
        ret
    "#;
    let code_page = make_code_page(code_base, asm);
    let data_page = CapturePage::from_array(
        data_base,
        RCAP_PERM_READ | RCAP_PERM_WRITE,
        false,
        &[0u8; RCAP_PAGE_SIZE],
    );
    let stack_page = CapturePage::from_array(
        stack_base + 0x3000,
        RCAP_PERM_READ | RCAP_PERM_WRITE,
        false,
        &[0u8; RCAP_PAGE_SIZE],
    );

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = data_base;
    entry_cpu.x[1] = ext_helper_pc;
    entry_cpu.x[30] = sentinel;

    // 预期和：5 + 4 + (0x10+0x20+0x30+0x40 + 1+2+3+4) = 9 + 160 + 10 = 179
    let expected_x0 = 179u64;
    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.test.det".into(),
            hook_name: "det_func".into(),
            os_page_size: 4096,
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            terminated_reason: CaptureTerminatedReason::NormalReturn,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: Some(CaptureExitState {
            x: {
                let mut x = [0u64; 31];
                x[0] = expected_x0;
                x[1] = 4;
                x[2] = 0;
                x[8] = 278;
                x[9] = 4;
                x[19] = data_base;
                x[20] = ext_helper_pc;
                x[21] = 9;
                x[22] = 8;
                x[23] = 170;
                x[30] = sentinel;
                x
            },
            sp: stack_sp,
            pc: sentinel,
            nzcv: 0x6000_0000, // cmp 8, 8 => Z=1, C=1
            q: [[0; 2]; 32],
            insn_count: 0,
        }),
        modules: vec![CaptureModule {
            name: "libdet.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![code_page, data_page, stack_page],
        tbi_aliases: Vec::new(),
        jni_meta: None,
        events: vec![
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 0,
                insn_count: 3,
                caller_pc: code_base + 12,
                target_pc: ext_helper_pc,
                lr: code_base + 16,
                symbol: Some("vendor_fill".into()),
                lib_name: Some("libvendor.so".into()),
                jni_slot: None,
                args_x: [data_base, 0, 0, 0, 0, 0, 0, 0, 0],
                args_q: [[0; 2]; 8],
                ret_x: [5, 0, 0, 0, 0, 0, 0, 0, 0],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: vec![CaptureMemPatch {
                    canonical_addr: data_base,
                    bytes: vec![0x10, 0x20, 0x30, 0x40],
                }],
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::Svc(Box::new(CaptureSvcEvent {
                seq: 1,
                insn_count: 10,
                svc_pc: code_base + 40,
                nr: 278,
                args_x: [data_base + 4, 4, 0, 0, 0, 0],
                ret_x0: 4,
                mem_writes: vec![CaptureMemPatch {
                    canonical_addr: data_base + 4,
                    bytes: vec![1, 2, 3, 4],
                }],
                vm_ops: Vec::new(),
                new_pages: Vec::new(),
                terminate: false,
            })),
        ],
    };

    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Deterministic,
            policy: None,
            package_name: None,
        },
    )
    .expect("from_loaded_capture");
    emu.set_tracer(BinaryTracer::new_in_memory_with_level(
        65_536,
        TraceLevel::Full,
    ))
    .unwrap();

    let res = emu
        .resume_captured(CaptureResumeOptions {
            max_instructions: 0,
            verify_exit: true,
        })
        .expect("resume_captured");
    assert_eq!(res.x0, expected_x0);
    assert_eq!(res.stats.replayed_escapes, 1);
    assert_eq!(res.stats.svc_replayed, 1);
    let verify = res.verify.expect("verify report");
    assert!(verify.matched, "mismatches: {:?}", verify.mismatches);

    // 导出 .rtrace 并校验 TraceReader 正常解析
    let rtrace_path = temp_file("det", "rtrace");
    let (bytes, info) = emu
        .tracer()
        .to_rtrace_bytes(&TraceArchivePackOptions {
            base_addr: code_base,
            modules: Vec::new(),
            note: Some("capture replay test".into()),
            compression_level: 3,
        })
        .unwrap();
    assert!(info.idx_insns >= 40);
    std::fs::write(&rtrace_path, bytes).unwrap();
    let reader = TraceReader::open(&rtrace_path, None).expect("open exported rtrace");
    assert_eq!(reader.len(), info.idx_insns);
    let _ = std::fs::remove_file(&rtrace_path);
}

#[test]
fn desktop_capture_tbi_tagged_pointer_coherence_with_guest_and_hle_memcpy() {
    let code_base = 0x0000_007a_0002_0000u64;
    let src_canon = 0x0000_007a_2000_0000u64;
    let dst_canon = 0x0000_007a_2001_0000u64;
    let src_tagged = 0xb400_007a_2000_0000u64;
    let dst_tagged = 0xb400_007a_2001_0000u64;
    let stack_base = 0x0000_007f_8100_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_1000u64;
    let memcpy_pc = 0x0000_007b_0030_0000u64;

    // Guest 用带 0xb4 标签的指针写 src_tagged[0] = 0x55，随后调用 libc memcpy(dst_tagged, src_tagged, 4)，
    // 再通过无标签 canonical dst_canon 读回 32-bit 结果验证物理页 100% 相干！
    let asm = r#"
        stp x29, x30, [sp, #-32]!
        mov x19, x0
        mov x20, x1
        mov x21, x2
        mov x22, x3
        mov w9, #0x55
        strb w9, [x20]
        mov x0, x19
        mov x1, x20
        mov x2, #4
        blr x21
        ldr w0, [x22]
        ldp x29, x30, [sp], #32
        ret
    "#;
    let mut src_buf = [0u8; RCAP_PAGE_SIZE];
    src_buf[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = dst_tagged;
    entry_cpu.x[1] = src_tagged;
    entry_cpu.x[2] = memcpy_pc;
    entry_cpu.x[3] = dst_canon;
    entry_cpu.x[30] = sentinel;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libtbi.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(src_canon, RCAP_PERM_READ | RCAP_PERM_WRITE, false, &src_buf),
            CapturePage::from_array(
                dst_canon,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: Vec::new(), // 故意留空，验证运行时 MEM_UNMAPPED 动态按需映射 TBI 共享物理页！
        jni_meta: None,
        events: vec![CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
            seq: 0,
            insn_count: 5,
            caller_pc: code_base + 28,
            target_pc: memcpy_pc,
            lr: code_base + 32,
            symbol: Some("memcpy".into()),
            lib_name: Some("libc.so".into()),
            jni_slot: None,
            args_x: [0; 9],
            args_q: [[0; 2]; 8],
            ret_x: [dst_tagged, 0, 0, 0, 0, 0, 0, 0, 0],
            ret_q: [[0; 2]; 8],
            ret_nzcv: 0,
            mem_writes: Vec::new(),
            new_pages: Vec::new(),
            nonlocal_return: false,
        }))],
    };

    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Hybrid,
            policy: None,
            package_name: None,
        },
    )
    .expect("from_loaded_capture");
    let res = emu
        .resume_captured(CaptureResumeOptions::default())
        .expect("hybrid TBI replay");
    // 0x55 覆盖了首字节 0x11 -> 小端 u32 = 0x44332255
    assert_eq!(res.x0, 0x4433_2255);
    assert_eq!(res.stats.hle_escapes, 1);
    assert!(res.stats.tbi_aliases_mapped >= 1);
}

#[test]
fn desktop_capture_whatif_js_reset_hle_realloc_and_hybrid_jni_and_mcp() {
    let code_base = 0x0000_007a_0003_0000u64;
    let heap_page = 0x0000_007a_3000_0000u64; // 模拟真机 Scudo 堆块（无 HEAPBLK1 头）
    let jni_env_page = 0x0000_007a_4000_0000u64;
    let art_vtable_page = 0x0000_007b_0040_0000u64;
    let stack_base = 0x0000_007f_8200_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_2000u64;

    let realloc_pc = 0x0000_007b_0050_0000u64;
    let art_get_array_len_pc = 0x0000_007b_0060_0100u64; // JNI slot 171
    let art_get_byte_region_pc = 0x0000_007b_0060_0200u64; // JNI slot 200
    let art_get_str_utf_pc = 0x0000_007b_0060_0300u64; // JNI slot 169

    let opaque_art_str_handle = 0xb400_007a_9000_1111u64;
    let input_bytes_handle = 0xb400_007a_9000_2222u64;

    // 构造模拟 JNIEnv* 与 JNINativeInterface vtable 页
    let mut env_bytes = [0u8; RCAP_PAGE_SIZE];
    env_bytes[0..8].copy_from_slice(&art_vtable_page.to_le_bytes());
    let mut vtable_bytes = [0u8; RCAP_PAGE_SIZE];
    vtable_bytes[169 * 8..170 * 8].copy_from_slice(&art_get_str_utf_pc.to_le_bytes());
    vtable_bytes[171 * 8..172 * 8].copy_from_slice(&art_get_array_len_pc.to_le_bytes());
    vtable_bytes[200 * 8..201 * 8].copy_from_slice(&art_get_byte_region_pc.to_le_bytes());

    let mut old_heap_bytes = [0u8; RCAP_PAGE_SIZE];
    old_heap_bytes[0..4].copy_from_slice(&[10, 20, 30, 40]); // sum = 100
    // 预置给录播 GetStringUTFChars 返回的真机字符串缓冲（位于 heap_page + 0x100）
    let art_str_buf = heap_page + 0x100;
    old_heap_bytes[0x100..0x105].copy_from_slice(b"OK!\0\0");

    // ARM64 目标 JNI 函数：fn(env: x0, input_bytes: x1, opaque_str: x2, old_scudo_ptr: x3, realloc_pc: x4) -> u64
    // 1. realloc(old_scudo_ptr, 16) -> 验证无 HEAPBLK1 头的真机堆块拷贝前 4 字节不丢失（sum=100）
    // 2. (*env)->GetStringUTFChars(env, opaque_str, 0) -> 未改动不透明 ART 句柄，走录播返回 "OK!" (首字节 'O' = 79)
    // 3. len = (*env)->GetArrayLength(env, input_bytes)
    // 4. (*env)->GetByteArrayRegion(env, input_bytes, 0, len, sp+16)
    // 5. 返回 old_heap[0..4]之和 + str[0] + byte_array之和
    let asm = r#"
        stp x29, x30, [sp, #-64]!
        mov x19, x0
        mov x20, x1
        mov x21, x2
        mov x22, x3
        mov x23, x4

        // 1. realloc(old_scudo_ptr, 16)
        mov x0, x22
        mov x1, #16
        blr x23
        ldrb w9, [x0, #0]
        ldrb w10, [x0, #1]
        ldrb w11, [x0, #2]
        ldrb w12, [x0, #3]
        add x24, x9, x10
        add x24, x24, x11
        add x24, x24, x12

        // 2. GetStringUTFChars(env, opaque_str, 0)
        ldr x25, [x19]
        ldr x9, [x25, #1352]
        mov x0, x19
        mov x1, x21
        mov x2, #0
        blr x9
        ldrb w10, [x0]
        add x24, x24, x10

        // 3. GetArrayLength(env, input_bytes)
        ldr x9, [x25, #1368]
        mov x0, x19
        mov x1, x20
        blr x9
        mov x26, x0

        // 4. GetByteArrayRegion(env, input_bytes, 0, len, sp+16)
        ldr x9, [x25, #1600]
        mov x0, x19
        mov x1, x20
        mov x2, #0
        mov x3, x26
        add x4, sp, #16
        blr x9

        // 5. sum bytes at sp+16 .. sp+16+len
        mov x9, #0
        add x10, sp, #16
    sum_loop:
        cmp x9, x26
        b.ge done
        ldrb w11, [x10, x9]
        add x24, x24, x11
        add x9, x9, #1
        b sum_loop
    done:
        mov x0, x24
        ldp x29, x30, [sp], #64
        ret
    "#;

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = jni_env_page;
    entry_cpu.x[1] = input_bytes_handle;
    entry_cpu.x[2] = opaque_art_str_handle;
    entry_cpu.x[3] = heap_page;
    entry_cpu.x[4] = realloc_pc;
    entry_cpu.x[30] = sentinel;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.test.whatif".into(),
            hook_name: "jni_whatif".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libwhatif.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(
                heap_page,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &old_heap_bytes,
            ),
            CapturePage::from_array(jni_env_page, RCAP_PERM_READ, false, &env_bytes),
            CapturePage::from_array(art_vtable_page, RCAP_PERM_READ, false, &vtable_bytes),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: Vec::new(),
        jni_meta: Some(CaptureJniMeta {
            jni_env_ptr: jni_env_page,
            art_vtable_ptr: art_vtable_page,
            art_vtable_slots: vec![
                (169, art_get_str_utf_pc),
                (171, art_get_array_len_pc),
                (200, art_get_byte_region_pc),
            ],
            class_name: "com/test/Native".into(),
            method_name: "sign".into(),
            method_sig: "([BLjava/lang/String;)J".into(),
        }),
        events: vec![
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 0,
                insn_count: 8,
                caller_pc: code_base + 28,
                target_pc: realloc_pc,
                lr: code_base + 32,
                symbol: Some("realloc".into()),
                lib_name: Some("libc.so".into()),
                jni_slot: None,
                args_x: [heap_page, 16, 0, 0, 0, 0, 0, 0, 0],
                args_q: [[0; 2]; 8],
                ret_x: [heap_page, 0, 0, 0, 0, 0, 0, 0, 0],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 1,
                insn_count: 20,
                caller_pc: code_base + 72,
                target_pc: art_get_str_utf_pc,
                lr: code_base + 76,
                symbol: Some("GetStringUTFChars".into()),
                lib_name: Some("libart.so".into()),
                jni_slot: Some(169),
                args_x: [jni_env_page, opaque_art_str_handle, 0, 0, 0, 0, 0, 0, 0],
                args_q: [[0; 2]; 8],
                ret_x: [art_str_buf, 0, 0, 0, 0, 0, 0, 0, 0],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 2,
                insn_count: 26,
                caller_pc: code_base + 92,
                target_pc: art_get_array_len_pc,
                lr: code_base + 96,
                symbol: Some("GetArrayLength".into()),
                lib_name: Some("libart.so".into()),
                jni_slot: Some(171),
                args_x: [jni_env_page, input_bytes_handle, 0, 0, 0, 0, 0, 0, 0],
                args_q: [[0; 2]; 8],
                ret_x: [3, 0, 0, 0, 0, 0, 0, 0, 0],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 3,
                insn_count: 34,
                caller_pc: code_base + 116,
                target_pc: art_get_byte_region_pc,
                lr: code_base + 120,
                symbol: Some("GetByteArrayRegion".into()),
                lib_name: Some("libart.so".into()),
                jni_slot: Some(200),
                args_x: [jni_env_page, input_bytes_handle, 0, 3, stack_sp - 48, 0, 0, 0, 0],
                args_q: [[0; 2]; 8],
                ret_x: [0; 9],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: vec![CaptureMemPatch {
                    canonical_addr: stack_sp - 48,
                    bytes: vec![1, 2, 3], // orig sum = 6
                }],
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
        ],
    };

    let rcap_path = temp_file("whatif_jni", "rcap");
    archive.save_file(&rcap_path).expect("save rcap");

    #[cfg(feature = "js")]
    {
        let rcap_str = rcap_path.display().to_string();
        let script = format!(
            r#"
            const summary = Emu.inspectCapture({rcap:?});
            if (summary.jniVtableSlots !== 3 || summary.escapes !== 4) {{
                throw new Error("inspectCapture summary mismatch: " + JSON.stringify(summary, (_, v) => typeof v === "bigint" ? v.toString() : v));
            }}

            // 1. Hybrid 模式未绑定输入句柄时：realloc 走桌面 HLE（保留无 HEAPBLK1 头真机堆 10+20+30+40=100），
            //    三个 JNI 调用均为陌生 ART 句柄 -> 自动回退真机录播（'O'=79, bytes=[1,2,3]=6 -> 185）
            const emu = Emu.loadCapture({rcap:?}, {{ mode: "hybrid" }});
            const r1 = emu.resume();
            if (r1.x0BigInt !== 185n) {{
                throw new Error("Run 1 expected 185n, got " + r1.x0BigInt);
            }}
            if (r1.stats.hleEscapes !== 1 || r1.stats.jniFallbackEscapes !== 3 || r1.stats.jniVmEscapes !== 0) {{
                throw new Error("Run 1 routing stats mismatch: " + JSON.stringify(r1.stats));
            }}

            // 2. What-If 改参重跑 #1：resetCapture() + 用 64-bit BigInt 绑定 input_bytes_handle 为 [5, 10, 15, 20] (sum=50)
            //    opaque_art_str_handle 保持未绑定 -> 继续吃真机录播 'O'(79)，input_bytes_handle 自动切桌面 JniVm！
            emu.resetCapture();
            const bound = emu.jni.bindHandle(0xb400007a90002222n, new Uint8Array([5, 10, 15, 20]));
            if (bound !== 0xb400007a90002222n) {{
                throw new Error("bindHandle lost 64-bit precision: 0x" + bound.toString(16));
            }}
            const r2 = emu.resume();
            if (r2.x0BigInt !== 229n) {{ // 100 + 79 + 50
                throw new Error("Run 2 expected 229n, got " + r2.x0BigInt);
            }}
            if (r2.stats.hleEscapes !== 1 || r2.stats.jniVmEscapes !== 2 || r2.stats.jniFallbackEscapes !== 1) {{
                throw new Error("Run 2 hybrid JNI split mismatch: " + JSON.stringify(r2.stats));
            }}

            // 3. What-If 改参重跑 #2：再次 resetCapture() 并换为新桌面新建的 jbyteArray（改 X1） -> 100 + 79 + 77 = 256
            emu.resetCapture();
            const newArr = emu.jni.newByteArray(new Uint8Array([70, 7]));
            emu.regs.set("x1", newArr);
            const r3 = emu.resume();
            if (r3.x0BigInt !== 256n) {{
                throw new Error("Run 3 expected 256n, got " + r3.x0BigInt);
            }}
            "#,
            rcap = rcap_str
        );
        runidbg_arm64_emu_tracer::script::JsRunner::run_source_with_args(&script, &[])
            .expect("JS What-If capture replay test failed");
    }

    #[cfg(feature = "mcp")]
    {
        use runidbg_arm64_emu_tracer::script::mcp::McpServer;
        use serde_json::json;

        let mut mcp =
            McpServer::new(std::path::Path::new("."), None).expect("McpServer::new");
        let call = |mcp: &mut McpServer, id: u64, name: &str, arguments: serde_json::Value| -> serde_json::Value {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            });
            let resp_raw = mcp.handle_message(&req.to_string()).expect("mcp response");
            let resp: serde_json::Value = serde_json::from_str(&resp_raw).expect("parse resp");
            assert_ne!(resp["result"]["isError"], json!(true), "MCP {name} failed: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).expect("parse MCP tool JSON")
        };

        let rcap_str = rcap_path.display().to_string();
        let info = call(&mut mcp, 1, "capture_info", json!({ "path": rcap_str }));
        assert_eq!(info["jniVtableSlots"], json!(3));

        let loaded = call(
            &mut mcp,
            2,
            "emu_load_capture",
            json!({ "path": rcap_str, "mode": "hybrid" }),
        );
        let emu_id = loaded["emuId"].as_u64().unwrap();

        let res1 = call(&mut mcp, 3, "emu_resume_capture", json!({ "emuId": emu_id }));
        assert_eq!(res1["x0BigInt"], json!("185"));

        let rst = call(&mut mcp, 4, "emu_reset_capture", json!({ "emuId": emu_id }));
        assert_eq!(rst["ok"], json!(true));

        let res2 = call(
            &mut mcp,
            5,
            "emu_resume_capture",
            json!({ "emuId": emu_id, "resetFirst": true }),
        );
        assert_eq!(res2["x0BigInt"], json!("185"));
    }

    let _ = std::fs::remove_file(&rcap_path);
}

#[test]
fn desktop_capture_to_rtape_timetravel_determinism_and_reverse_watch() {
    let code_base = 0x0000_007a_0004_0000u64;
    let data_base = 0x0000_007a_5000_0000u64;
    let stack_base = 0x0000_007f_8300_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_3000u64;
    let ext_fn_pc = 0x0000_007b_0070_0000u64;

    // 调外部逃逸写入 data_base[0..4] = 0x12345678，然后 Guest 读出加 1 写回 data_base[8..12] 并返回
    let asm = r#"
        stp x29, x30, [sp, #-32]!
        mov x19, x0
        mov x20, x1
        blr x20
        ldr w9, [x19]
        add w9, w9, #1
        str w9, [x19, #8]
        mov x0, x9
        ldp x29, x30, [sp], #32
        ret
    "#;
    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = data_base;
    entry_cpu.x[1] = ext_fn_pc;
    entry_cpu.x[30] = sentinel;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libttcap.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(
                data_base,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: Vec::new(),
        jni_meta: None,
        events: vec![CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
            seq: 0,
            insn_count: 3,
            caller_pc: code_base + 12,
            target_pc: ext_fn_pc,
            lr: code_base + 16,
            symbol: Some("ext_seed".into()),
            lib_name: Some("libext.so".into()),
            jni_slot: None,
            args_x: [data_base, 0, 0, 0, 0, 0, 0, 0, 0],
            args_q: [[0; 2]; 8],
            ret_x: [0; 9],
            ret_q: [[0; 2]; 8],
            ret_nzcv: 0,
            mem_writes: vec![CaptureMemPatch {
                canonical_addr: data_base,
                bytes: 0x1234_5678u32.to_le_bytes().to_vec(),
            }],
            new_pages: Vec::new(),
            nonlocal_return: false,
        }))],
    };

    let rtape_path = temp_file("cap2tt", "rtape");
    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Deterministic,
            policy: None,
            package_name: None,
        },
    )
    .expect("from_loaded_capture");
    emu.start_time_travel_record(RecordConfig {
        keyframe_interval: 3,
        max_insns: 0,
        capture_jni: false,
    })
    .unwrap();
    let res = emu.resume_captured(CaptureResumeOptions::default()).unwrap();
    assert_eq!(res.x0, 0x1234_5679);
    emu.stop_time_travel_record(&rtape_path).unwrap();

    // 离线打开 .rtape，校验全关键帧 bit-exact 确定性、单步回退与反向内存写观察点！
    let mut player = TimeTravelPlayer::open(&rtape_path).expect("TimeTravelPlayer::open");
    let kfs = player.verify_determinism().expect("verify_determinism");
    assert!(kfs >= 2, "expected >= 2 verified keyframes, got {kfs}");

    let end = player.total_insns();
    player.seek_insn(end).expect("seek to end");
    let mut out_val = [0u8; 4];
    player
        .emu()
        .cpu()
        .mem_read(data_base + 8, &mut out_val)
        .unwrap();
    assert_eq!(u32::from_le_bytes(out_val), 0x1234_5679);

    let hit = player
        .find_prev_mem_access(data_base + 8, 4, WatchKind::Write)
        .expect("reverse watch")
        .expect("must hit str w9, [x19, #8]");
    assert!(hit.is_write);
    assert_eq!(hit.pc, code_base + 24);

    player.step_backward(1).expect("step_backward");
    assert!(player.current_insn() < hit.insn);

    let _ = std::fs::remove_file(&rtape_path);
}

#[test]
fn cli_capture_info_and_replay_all_flags_end_to_end() {
    use std::process::Command;

    let code_base = 0x0000_007a_0005_0000u64;
    let stack_base = 0x0000_007f_8400_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_4000u64;

    let asm = r#"
        add x0, x0, x1
        add x0, x0, #5
        ret
    "#;
    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = 30;
    entry_cpu.x[1] = 7;
    entry_cpu.x[30] = sentinel;

    let mut exit_cpu = CaptureExitState {
        x: entry_cpu.x,
        sp: stack_sp,
        pc: sentinel,
        nzcv: 0,
        q: [[0; 2]; 32],
        insn_count: 3,
    };
    exit_cpu.x[0] = 42;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.cli.test".into(),
            hook_name: "cli_add5".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu: entry_cpu.clone(),
        exit_cpu: Some(exit_cpu),
        modules: vec![CaptureModule {
            name: "libcli_test.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: Vec::new(),
        jni_meta: None,
        events: Vec::new(),
    };

    let rcap_path = temp_file("cli_ok", "rcap");
    let rtrace_path = temp_file("cli_out", "rtrace");
    let rtape_path = temp_file("cli_out", "rtape");
    archive.save_file(&rcap_path).unwrap();

    let cli = env!("CARGO_BIN_EXE_runidbg-cli");

    // 1. capture info --json（支持 --json 在任意位置）
    let info_out = Command::new(cli)
        .args(["capture", "info", "--json", rcap_path.to_str().unwrap()])
        .output()
        .expect("run capture info");
    assert!(
        info_out.status.success(),
        "capture info failed: {}",
        String::from_utf8_lossy(&info_out.stderr)
    );
    let info_stdout = String::from_utf8_lossy(&info_out.stdout);
    assert!(
        info_stdout.contains("\"hook\":\"cli_add5\"") || info_stdout.contains("\"hook\": \"cli_add5\""),
        "stdout={info_stdout}"
    );
    assert!(
        info_stdout.contains("\"exitX0\":\"0x2a\"") || info_stdout.contains("\"exitX0\": \"0x2a\""),
        "stdout={info_stdout}"
    );
    #[cfg(any(feature = "mcp", feature = "rpc"))]
    {
        let info_json: serde_json::Value =
            serde_json::from_slice(&info_out.stdout).expect("parse capture info JSON");
        assert_eq!(info_json["hook"], "cli_add5");
        assert_eq!(info_json["exitX0"], "0x2a");
    }

    // 2. capture replay 组合全部带值/布尔参数（验证参数解析不会跳吞下一个参数）
    let rep_out = Command::new(cli)
        .args([
            "capture",
            "replay",
            rcap_path.to_str().unwrap(),
            "--mode",
            "deterministic",
            "--verify",
            "--trace",
            rtrace_path.to_str().unwrap(),
            "--level",
            "full",
            "--to-rtape",
            rtape_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run capture replay");
    assert!(
        rep_out.status.success(),
        "capture replay failed: stdout={} stderr={}",
        String::from_utf8_lossy(&rep_out.stdout),
        String::from_utf8_lossy(&rep_out.stderr)
    );
    let rep_stdout = String::from_utf8_lossy(&rep_out.stdout);
    assert!(
        rep_stdout.contains("\"x0\":\"0x2a\"") || rep_stdout.contains("\"x0\": \"0x2a\""),
        "stdout={rep_stdout}"
    );
    assert!(
        rep_stdout.contains("\"matched\":true") || rep_stdout.contains("\"matched\": true"),
        "stdout={rep_stdout}"
    );
    #[cfg(any(feature = "mcp", feature = "rpc"))]
    {
        let rep_json: serde_json::Value =
            serde_json::from_slice(&rep_out.stdout).expect("parse capture replay JSON");
        assert_eq!(rep_json["x0"], "0x2a");
        assert_eq!(rep_json["verify"]["matched"], serde_json::json!(true));
    }
    assert!(rtrace_path.exists());
    assert!(rtape_path.exists());

    let tr = runidbg_arm64_emu_tracer::tracer::TraceReader::open(&rtrace_path, None)
        .expect("open generated .rtrace");
    assert_eq!(tr.len(), 3);
    let mut player = TimeTravelPlayer::open(&rtape_path).expect("open generated .rtape");
    assert_eq!(player.total_insns(), 3);
    player.verify_determinism().expect("cli .rtape determinism");

    // 3. --verify 在无 exit_cpu 的 .rcap 上必须报错退出
    let mut no_exit = archive;
    no_exit.exit_cpu = None;
    let no_exit_path = temp_file("cli_no_exit", "rcap");
    no_exit.save_file(&no_exit_path).unwrap();
    let fail_out = Command::new(cli)
        .args([
            "capture",
            "replay",
            no_exit_path.to_str().unwrap(),
            "--verify",
        ])
        .output()
        .expect("run capture replay without exit state");
    assert!(
        !fail_out.status.success(),
        "--verify without CaptureExitState must fail"
    );

    let _ = std::fs::remove_file(&rcap_path);
    let _ = std::fs::remove_file(&rtrace_path);
    let _ = std::fs::remove_file(&rtape_path);
    let _ = std::fs::remove_file(&no_exit_path);
}

#[cfg(feature = "js")]
#[test]
fn js_and_mcp_64bit_tbi_bigint_lossless_and_replace_hook_reset() {
    let code_base = 0x0000_007a_0006_0000u64;
    let data_base = 0x0000_007a_6000_0000u64;
    let tagged_data = 0xb400_007a_6000_0010u64; // > 2^53, 8B-aligned non-zero low bits
    let stack_base = 0x0000_007f_8500_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_5000u64;
    let ext_memcpy_chk_pc = 0x0000_007b_0080_0000u64;
    let ext_custom_pc = 0x0000_007b_0081_0000u64;
    let jni_vtable_base = 0x0000_007b_0082_0000u64;
    let fn_find_class = jni_vtable_base + 6 * 8;
    let fn_get_static_mid = jni_vtable_base + 113 * 8;
    let fn_call_static_int = jni_vtable_base + 129 * 8;
    let jni_env_ptr = 0x0000_007a_6000_1000u64;
    let cls_str_addr = data_base + 0x200;
    let meth_str_addr = data_base + 0x240;
    let sig_str_addr = data_base + 0x260;

    // 1) 调 __memcpy_chk(dst=tagged_data+0x40, src=tagged_data, len=8, dstlen=64)（测试前导 __ 符号路由 HLE）
    // 2) 调 ext_custom_pc()（在 JS 里用 emu.hook.replace 接管未映射外部 PC 并跨 resetCapture 保留！）
    // 3) 调 JNI FindClass("com/whatif/Secret") + GetStaticMethodID + CallStaticIntMethod（测试 Hybrid FindClass Hook 路由！）
    let asm = r#"
        stp x29, x30, [sp, #-80]!
        stp x19, x20, [sp, #16]
        stp x21, x22, [sp, #32]
        stp x23, x24, [sp, #48]
        str x25, [sp, #64]
        mov x19, x0             // tagged_data
        mov x20, x1             // __memcpy_chk
        mov x21, x2             // ext_custom_pc
        mov x22, x3             // jni_env_ptr
        mov x23, x4             // cls_str_addr (callee-saved!)
        mov x24, x5             // meth_str_addr
        mov x25, x6             // sig_str_addr

        // __memcpy_chk(tagged_data+0x40, tagged_data, 8, 64)
        add x0, x19, #0x40
        mov x1, x19
        mov x2, #8
        mov x3, #64
        blr x20
        ldr x9, [x19, #0x40]    // copied u64

        // ext_custom_pc()
        blr x21
        add x19, x9, x0

        // FindClass(env, cls_str)
        mov x0, x22
        mov x1, x23
        ldr x8, [x22]
        ldr x8, [x8, #48]       // slot 6 * 8
        blr x8
        mov x10, x0             // jclass

        // GetStaticMethodID(env, cls, "calc", "()I")
        mov x0, x22
        mov x1, x10
        mov x2, x24
        mov x3, x25
        ldr x8, [x22]
        ldr x8, [x8, #904]      // slot 113 * 8
        blr x8
        mov x11, x0             // jmethodID

        // CallStaticIntMethod(env, cls, mid)
        mov x0, x22
        mov x1, x10
        mov x2, x11
        ldr x8, [x22]
        ldr x8, [x8, #1032]     // slot 129 * 8
        blr x8
        add x0, x19, x0

        ldr x25, [sp, #64]
        ldp x23, x24, [sp, #48]
        ldp x21, x22, [sp, #32]
        ldp x19, x20, [sp, #16]
        ldp x29, x30, [sp], #80
        ret
    "#;

    let mut data_page = [0u8; RCAP_PAGE_SIZE];
    data_page[0x10..0x18].copy_from_slice(&100u64.to_le_bytes());
    data_page[0x200..0x212].copy_from_slice(b"com/whatif/Secret\0");
    data_page[0x240..0x245].copy_from_slice(b"calc\0");
    data_page[0x260..0x264].copy_from_slice(b"()I\0");

    let mut env_page = [0u8; RCAP_PAGE_SIZE];
    let vt_in_env = jni_env_ptr + 0x100;
    env_page[0..8].copy_from_slice(&vt_in_env.to_le_bytes());
    env_page[0x100 + 6 * 8..0x100 + 6 * 8 + 8].copy_from_slice(&fn_find_class.to_le_bytes());
    env_page[0x100 + 113 * 8..0x100 + 113 * 8 + 8]
        .copy_from_slice(&fn_get_static_mid.to_le_bytes());
    env_page[0x100 + 129 * 8..0x100 + 129 * 8 + 8]
        .copy_from_slice(&fn_call_static_int.to_le_bytes());

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = tagged_data;
    entry_cpu.x[1] = ext_memcpy_chk_pc;
    entry_cpu.x[2] = ext_custom_pc;
    entry_cpu.x[3] = jni_env_ptr;
    entry_cpu.x[4] = cls_str_addr;
    entry_cpu.x[5] = meth_str_addr;
    entry_cpu.x[6] = sig_str_addr;
    entry_cpu.x[30] = sentinel;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.whatif.tbi".into(),
            hook_name: "tbi_whatif".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libtbi_whatif.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(
                data_base,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &data_page,
            ),
            CapturePage::from_array(jni_env_ptr, RCAP_PERM_READ, false, &env_page),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: vec![(0xb400_007a_6000_0000u64, data_base)],
        jni_meta: Some(CaptureJniMeta {
            jni_env_ptr,
            art_vtable_ptr: vt_in_env,
            art_vtable_slots: vec![
                (6, fn_find_class),
                (113, fn_get_static_mid),
                (129, fn_call_static_int),
            ],
            class_name: String::new(),
            method_name: String::new(),
            method_sig: String::new(),
        }),
        events: vec![
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 0,
                insn_count: 10,
                caller_pc: code_base + 40,
                target_pc: ext_memcpy_chk_pc,
                lr: code_base + 44,
                symbol: Some("__memcpy_chk".into()),
                lib_name: Some("libc.so".into()),
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x: [0; 9],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 1,
                insn_count: 13,
                caller_pc: code_base + 52,
                target_pc: ext_custom_pc,
                lr: code_base + 56,
                symbol: Some("custom_ext".into()),
                lib_name: Some("libcustom.so".into()),
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x: [7, 0, 0, 0, 0, 0, 0, 0, 0],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
        ],
    };

    let rcap_path = temp_file("tbi_whatif_full", "rcap");
    archive.save_file(&rcap_path).unwrap();
    let rcap_str = rcap_path.display().to_string();

    let script = format!(
        r#"
        // 1. 严格校验 escapePolicy：数组和非字符串路由必须抛错
        let badRejected = false;
        try {{
            Emu.loadCapture({rcap:?}, {{ mode: "hybrid", escapePolicy: ["hle"] }});
        }} catch (_) {{
            badRejected = true;
        }}
        if (!badRejected) throw new Error("array escapePolicy should throw");

        badRejected = false;
        try {{
            Emu.loadCapture({rcap:?}, {{ mode: "hybrid", escapePolicy: {{ libc: 123 }} }});
        }} catch (_) {{
            badRejected = true;
        }}
        if (!badRejected) throw new Error("non-string escapePolicy.libc should throw");

        // 2. 加载 Hybrid 捕获，测试 64-bit TBI BigInt 读写、bindHandle(BigInt64Array / {{className, fields}})、
        //    __memcpy_chk HLE、hook.replace(unmapped externalPc) 跨 resetCapture 持久化、FindClass Hook 路由！
        const emu = Emu.loadCapture({rcap:?}, {{ mode: "hybrid" }});
        const tbiAddr = 0xb400007a60000010n;
        if (emu.mem.readU64(tbiAddr) !== 100n) {{
            throw new Error("TBI readU64 mismatch: " + emu.mem.readU64(tbiAddr));
        }}
        emu.mem.writeU64(tbiAddr, 200n);
        if (emu.mem.readU64(tbiAddr) !== 200n) {{
            throw new Error("TBI writeU64 mismatch");
        }}

        // dumpHex 必须无损保留 64-bit TBI 寄存器高位标签
        const hexRegs = emu.regs.dumpHex();
        if (hexRegs.x0 !== "0xb400007a60000010") {{
            throw new Error("dumpHex lost TBI tag: " + hexRegs.x0);
        }}

        // bindHandle 支持 BigInt64Array 和 {{ className, fields }} + 64-bit describeObject/getField/setField
        const hLongs = 0xb400007a90007777n;
        emu.jni.bindHandle(hLongs, new BigInt64Array([11n, 22n]));
        const longsBack = emu.jni.getLongs(hLongs);
        if (!longsBack || longsBack[0] !== 11n || longsBack[1] !== 22n) {{
            throw new Error("bindHandle BigInt64Array roundtrip failed");
        }}
        const hObj = 0xb400007a90008888n;
        emu.jni.bindHandle(hObj, {{ className: "com/whatif/Box", fields: {{ secret: "alpha", count: 7 }} }});
        const desc = emu.jni.describeObject(hObj);
        if (!desc || desc.refBigInt !== hObj || desc.refHex !== "0xb400007a90008888" || desc.className !== "com/whatif/Box") {{
            throw new Error("describeObject 64-bit mismatch: " + JSON.stringify(desc, (_, v) => typeof v === "bigint" ? v.toString() : v));
        }}
        if (emu.jni.getField(hObj, "count") !== 7) {{
            throw new Error("bindHandle fields.count mismatch");
        }}
        emu.jni.setField(hObj, "count", 99);
        if (emu.jni.getField(hObj, "count") !== 99) {{
            throw new Error("setField on 64-bit TBI handle failed");
        }}

        // hook.replace 接管未映射外部 PC（不映射 4KB 哑页），并在 resetCapture() 后依然有效，detach() 后立即恢复录播！
        let customVal = 30n;
        const repHandle = emu.hook.replace(0x0000007b00810000n, () => customVal);

        // jni.hook 触发 FindClass("com/whatif/Secret") 自动路由到桌面 JniVm
        emu.jni.hook("com/whatif/Secret", {{
            calc() {{ return 5; }}
        }});

        // Run 1: 200 (__memcpy_chk HLE) + 30 (replace hook) + 5 (JNI FindClass+CallStaticInt) = 235
        const r1 = emu.resume();
        if (r1.x0BigInt !== 235n) {{
            throw new Error("Run 1 expected 235n, got " + r1.x0BigInt);
        }}
        if (r1.stats.hleEscapes !== 1 || r1.stats.jniVmEscapes !== 3) {{
            throw new Error("Run 1 stats mismatch: " + JSON.stringify(r1.stats));
        }}

        // Run 2: resetCapture() 还原内存为 100，replace hook 仍生效并改为返回 50 -> 100 + 50 + 5 = 155
        emu.resetCapture();
        customVal = 50n;
        const r2 = emu.resume();
        if (r2.x0BigInt !== 155n) {{
            throw new Error("Run 2 after resetCapture expected 155n, got " + r2.x0BigInt);
        }}

        // Run 3: detach() 卸载外部 replace hook -> resetCapture() 后自动恢复真机录播值 7 -> 100 + 7 + 5 = 112
        repHandle.detach();
        emu.resetCapture();
        const r3 = emu.resume();
        if (r3.x0BigInt !== 112n) {{
            throw new Error("Run 3 after detach expected 112n, got " + r3.x0BigInt);
        }}
        "#,
        rcap = rcap_str
    );
    runidbg_arm64_emu_tracer::script::JsRunner::run_source_with_args(&script, &[])
        .expect("JS TBI + replace + FindClass hook test failed");

    #[cfg(feature = "mcp")]
    {
        use runidbg_arm64_emu_tracer::script::mcp::McpServer;
        use serde_json::json;

        let mut mcp = McpServer::new(std::path::Path::new("."), None).expect("McpServer::new");
        let call = |mcp: &mut McpServer, id: u64, name: &str, arguments: serde_json::Value| -> serde_json::Value {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            });
            let resp_raw = mcp.handle_message(&req.to_string()).expect("mcp response");
            let resp: serde_json::Value = serde_json::from_str(&resp_raw).expect("parse resp");
            assert_ne!(resp["result"]["isError"], json!(true), "MCP {name} failed: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).expect("parse MCP tool JSON")
        };

        let loaded = call(
            &mut mcp,
            1,
            "emu_load_capture",
            json!({ "path": rcap_str, "mode": "hybrid" }),
        );
        let emu_id = loaded["emuId"].as_u64().unwrap();
        let regs = call(&mut mcp, 2, "emu_regs", json!({ "emuId": emu_id }));
        assert_eq!(regs["x0"], json!("0xb400007a60000010"));

        let mem = call(
            &mut mcp,
            3,
            "emu_mem_read",
            json!({ "emuId": emu_id, "addr": "0xb400007a60000010", "format": "u64" }),
        );
        assert_eq!(mem["value"], json!("100"));
    }

    let _ = std::fs::remove_file(&rcap_path);
}

#[test]
fn timetravel_rcap_tbi_external_write_watch_and_tail_call_escape() {
    let code_base = 0x0000_007a_0007_0000u64;
    let data_base = 0x0000_007a_7000_0000u64;
    let tagged_data = 0xb400_007a_7000_0000u64;
    let stack_base = 0x0000_007f_8600_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_6000u64;
    let ext_fill_pc = 0x0000_007b_0090_0000u64;
    let ext_tail_pc = 0x0000_007b_0091_0000u64;

    // 1) 调用 ext_fill_pc 外部写 data_base[0..4] = 0xCAFE_0001（无 Guest STR！）
    // 2) Guest 通过 TBI 指针 0xb4... 读取该值加 2
    // 3) 尾调用 b/br ext_tail_pc（LR == sentinel，发生在 cur_insn == end_insn！）返回 0xCAFE_9999
    let asm = r#"
        stp x29, x30, [sp, #-32]!
        mov x19, x0             // tagged_data (0xb4...)
        mov x20, x1             // ext_fill_pc
        mov x21, x2             // ext_tail_pc
        blr x20                 // insn 4: ExternalEscape writes data_base[0..4]
        ldr w0, [x19]           // insn 5: TBI data read!
        add w0, w0, #2
        ldp x29, x30, [sp], #32
        br x21                  // tail-call ExternalEscape with LR == sentinel!
    "#;

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[0] = tagged_data;
    entry_cpu.x[1] = ext_fill_pc;
    entry_cpu.x[2] = ext_tail_pc;
    entry_cpu.x[30] = sentinel;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libtt_tbi.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(
                data_base,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: vec![(tagged_data, data_base)],
        jni_meta: None,
        events: vec![
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 0,
                insn_count: 5,
                caller_pc: code_base + 16,
                target_pc: ext_fill_pc,
                lr: code_base + 20,
                symbol: Some("ext_fill".into()),
                lib_name: None,
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x: [0; 9],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: vec![CaptureMemPatch {
                    canonical_addr: data_base,
                    bytes: 0xCAFE_0001u32.to_le_bytes().to_vec(),
                }],
                // 含全零稀疏 new_pages（data.is_empty()）验证 .rtape 编解码与零页物化！
                new_pages: vec![CapturePage::from_array(
                    data_base + 0x2000,
                    RCAP_PERM_READ | RCAP_PERM_WRITE,
                    false,
                    &[0u8; RCAP_PAGE_SIZE],
                )],
                nonlocal_return: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 1,
                insn_count: 9,
                caller_pc: code_base + 32,
                target_pc: ext_tail_pc,
                lr: sentinel,
                symbol: Some("ext_tail".into()),
                lib_name: None,
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x: [0xCAFE_9999, 0, 0, 0, 0, 0, 0, 0, 0],
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
        ],
    };

    let rtape_path = temp_file("tt_tbi_tail", "rtape");
    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Deterministic,
            policy: None,
            package_name: None,
        },
    )
    .unwrap();
    emu.start_time_travel_record(RecordConfig {
        keyframe_interval: 3,
        max_insns: 0,
        capture_jni: false,
    })
    .unwrap();
    let res = emu.resume_captured(CaptureResumeOptions::default()).unwrap();
    assert_eq!(res.x0, 0xCAFE_9999);
    emu.stop_time_travel_record(&rtape_path).unwrap();

    // 打开 .rtape：验证 TBI 读取、尾调用逃逸、以及反向观察点精准命中 ExternalEscape 内存写！
    let mut player = TimeTravelPlayer::open(&rtape_path).expect("open tt_tbi_tail");
    player
        .verify_determinism()
        .expect("determinism with TBI & tail-call escape");

    let end = player.total_insns();
    player.seek_insn(end).unwrap();
    assert_eq!(
        player
            .emu()
            .cpu()
            .reg_read(unicorn_engine::RegisterARM64::X0)
            .unwrap(),
        0xCAFE_9999
    );

    let hit = player
        .find_prev_mem_access(data_base, 4, WatchKind::Write)
        .expect("reverse watch on ExternalEscape write")
        .expect("must hit ExternalEscape write to data_base");
    assert!(hit.is_write);
    assert_eq!(hit.pc, code_base + 16); // blr x20
    assert_eq!(hit.value as u32, 0xCAFE_0001);

    let _ = std::fs::remove_file(&rtape_path);
}

#[test]
fn codec_rejects_malformed_rcap_seq_tbi_and_vmop() {
    // 1. 非法 TBI 别名（canonical 与 untag_tbi(tagged) 不一致）
    let bad_tbi = CaptureArchive {
        tbi_aliases: vec![(0xb400_007a_1000_0000, 0x0000_007a_2000_0000)],
        ..Default::default()
    };
    let bytes = bad_tbi.encode_bytes().unwrap();
    assert!(
        CaptureArchive::decode_bytes(&bytes).is_err(),
        "mismatched TBI alias must be rejected"
    );

    // 2. 重复/非严格递增 seq
    let mk_esc = |seq: u64| {
        CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
            seq,
            insn_count: 1,
            caller_pc: 0x1000,
            target_pc: 0x2000,
            lr: 0x1004,
            symbol: None,
            lib_name: None,
            jni_slot: None,
            args_x: [0; 9],
            args_q: [[0; 2]; 8],
            ret_x: [0; 9],
            ret_q: [[0; 2]; 8],
            ret_nzcv: 0,
            mem_writes: Vec::new(),
            new_pages: Vec::new(),
            nonlocal_return: false,
        }))
    };
    let dup_seq = CaptureArchive {
        events: vec![mk_esc(1), mk_esc(1)],
        ..Default::default()
    };
    let dup_bytes = dup_seq.encode_bytes().unwrap();
    assert!(
        CaptureArchive::decode_bytes(&dup_bytes).is_err(),
        "duplicate event seq must be rejected"
    );

    // 3. 非法 CaptureVmOp prot > 7
    let bad_vmop = CaptureArchive {
        events: vec![CaptureEvent::Svc(Box::new(CaptureSvcEvent {
            seq: 0,
            insn_count: 1,
            svc_pc: 0x1000,
            nr: 222,
            args_x: [0; 6],
            ret_x0: 0,
            mem_writes: Vec::new(),
            new_pages: Vec::new(),
            vm_ops: vec![runidbg_arm64_emu_tracer::capture::CaptureVmOp::Mprotect {
                addr: 0x10000,
                len: 0x1000,
                prot: 0x7f,
            }],
            terminate: false,
        }))],
        ..Default::default()
    };
    let bad_vmop_bytes = bad_vmop.encode_bytes().unwrap();
    assert!(
        CaptureArchive::decode_bytes(&bad_vmop_bytes).is_err(),
        "invalid vm_op prot > 7 must be rejected"
    );

    // 4. 非法页权限位 (perms & !0x7) != 0 必须被拒绝
    let bad_perm_page = CaptureArchive {
        initial_pages: vec![CapturePage::from_array(
            0x0000_007a_0001_0000,
            0x80 | RCAP_PERM_READ,
            false,
            &[0u8; RCAP_PAGE_SIZE],
        )],
        ..Default::default()
    };
    let bad_perm_bytes = bad_perm_page.encode_bytes().unwrap();
    assert!(
        CaptureArchive::decode_bytes(&bad_perm_bytes).is_err(),
        "invalid page perms > 7 must be rejected"
    );
}

#[test]
fn sparse_mremap_nonlocal_return_rtape_and_hybrid_rtape_rejection() {
    use std::process::Command;
    use unicorn_engine::RegisterARM64;

    let code_base = 0x0000_007a_0009_0000u64;
    let old_base = 0x0000_007a_8000_0000u64;
    let new_base = 0x0000_007a_9000_0000u64;
    let stack_base = 0x0000_007f_8900_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_9000u64;
    let ext_nonlocal_pc = 0x0000_007b_0099_0000u64;

    // 1) SVC mremap (nr=216) 搬移 3 页稀疏区间（page 0 映射, page 1 空洞, page 2 映射）到 new_base
    // 2) 读 new_base[0] 与 new_base[0x2000] 相加放进 callee-saved w21，再 blr ext_nonlocal_pc（nonlocal_return=true 终止）
    let asm = r#"
        mov x8, #216
        svc #0
        ldr w9, [x0]
        ldr w10, [x0, #0x2000]
        add w21, w9, w10
        blr x19
        mov x0, #0xdead
        ret
    "#;
    let mut page0 = [0u8; RCAP_PAGE_SIZE];
    page0[0..4].copy_from_slice(&0x1111_0000u32.to_le_bytes());
    let mut page2 = [0u8; RCAP_PAGE_SIZE];
    page2[0..4].copy_from_slice(&0x0000_2222u32.to_le_bytes());

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[19] = ext_nonlocal_pc;
    entry_cpu.x[30] = sentinel;

    let mut ret_x = [0u64; 9];
    ret_x[0] = 0x7777_8888;
    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.mremap.test".into(),
            hook_name: "sparse_mremap".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libmremap.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(old_base, RCAP_PERM_READ | RCAP_PERM_WRITE, false, &page0),
            // 故意省略 old_base + 0x1000 制造稀疏空洞页！
            CapturePage::from_array(
                old_base + 0x2000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &page2,
            ),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: Vec::new(),
        jni_meta: None,
        events: vec![
            CaptureEvent::Svc(Box::new(CaptureSvcEvent {
                seq: 0,
                insn_count: 1,
                svc_pc: code_base + 4,
                nr: 216,
                args_x: [old_base, 0x3000, 0x3000, 1, 0, 0],
                ret_x0: new_base,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                vm_ops: vec![runidbg_arm64_emu_tracer::capture::CaptureVmOp::Mremap {
                    old_addr: old_base,
                    old_len: 0x3000,
                    new_addr: new_base,
                    new_len: 0x3000,
                }],
                terminate: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 1,
                insn_count: 5,
                caller_pc: code_base + 20,
                target_pc: ext_nonlocal_pc,
                lr: code_base + 24,
                symbol: Some("longjmp_exit".into()),
                lib_name: Some("libc.so".into()),
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x,
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: true,
            })),
        ],
    };

    // 1. 验证 Hybrid 模式禁止 start_time_travel_record
    let mut hybrid_emu = AndroidEmulator::from_loaded_capture(
        archive.clone(),
        CaptureLoadOptions {
            mode: CaptureReplayMode::Hybrid,
            policy: None,
            package_name: None,
        },
    )
    .unwrap();
    assert!(
        hybrid_emu
            .start_time_travel_record(RecordConfig::default())
            .is_err(),
        "Hybrid capture must reject start_time_travel_record"
    );

    // 2. 验证 CLI --mode hybrid --to-rtape 被拒绝，--capacity 0 被拒绝
    let rcap_path = temp_file("sparse_mremap", "rcap");
    let bad_rtape = temp_file("bad_hybrid", "rtape");
    archive.save_file(&rcap_path).unwrap();
    let cli = env!("CARGO_BIN_EXE_runidbg-cli");
    let bad_out = Command::new(cli)
        .args([
            "capture",
            "replay",
            rcap_path.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--to-rtape",
            bad_rtape.to_str().unwrap(),
        ])
        .output()
        .expect("run cli hybrid --to-rtape");
    assert!(!bad_out.status.success(), "--mode hybrid --to-rtape must fail");
    let bad_cap = Command::new(cli)
        .args([
            "capture",
            "replay",
            rcap_path.to_str().unwrap(),
            "--capacity",
            "0",
        ])
        .output()
        .expect("run cli --capacity 0");
    assert!(!bad_cap.status.success(), "--capacity 0 must fail");

    // 3. Deterministic 回放 + 转 .rtape：验证稀疏 Mremap 页 0/2 均完整拷贝，且 nonlocal_return 不会落入 `mov x0, #0xdead`
    let rtape_path = temp_file("sparse_mremap", "rtape");
    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Deterministic,
            policy: None,
            package_name: None,
        },
    )
    .unwrap();
    emu.start_time_travel_record(RecordConfig {
        keyframe_interval: 2,
        max_insns: 0,
        capture_jni: false,
    })
    .unwrap();
    let res = emu.resume_captured(CaptureResumeOptions::default()).unwrap();
    assert_eq!(res.x0, 0x7777_8888, "nonlocal_return must terminate without running mov x0, #0xdead");
    let x21 = emu.cpu().reg_read(RegisterARM64::X21).unwrap();
    assert_eq!(x21, 0x1111_2222, "sparse mremap must copy both page 0 and page 2 across hole");
    emu.stop_time_travel_record(&rtape_path).unwrap();

    // 4. 离线 TimeTravelPlayer 打开 .rtape 验证 sparse Mremap 与 nonlocal_return 终止完全 bit-exact！
    let mut player = TimeTravelPlayer::open(&rtape_path).expect("open sparse mremap .rtape");
    player
        .verify_determinism()
        .expect("sparse mremap + nonlocal_return .rtape must be bit-exact deterministic");
    let end = player.total_insns();
    player.seek_insn(end).unwrap();
    assert_eq!(player.emu().cpu().reg_read(RegisterARM64::X0).unwrap(), 0x7777_8888);
    assert_eq!(player.emu().cpu().reg_read(RegisterARM64::X21).unwrap(), 0x1111_2222);

    let _ = std::fs::remove_file(&rcap_path);
    let _ = std::fs::remove_file(&rtape_path);
    let _ = std::fs::remove_file(&bad_rtape);
}

#[cfg(feature = "js")]
#[test]
fn js_and_mcp_external_read_replace_syscall_chain_attach_and_tbi_scan() {
    let code_base = 0x0000_007a_000a_0000u64;
    let ext_ro_page = 0x0000_007b_00aa_0000u64;
    let ext_fn_a = ext_ro_page + 0x10;
    let ext_fn_b = ext_ro_page + 0x40;
    let data_base = 0x0000_007a_6000_0000u64;
    let data_tbi = 0xb400_007a_6000_0000u64;
    let stack_base = 0x0000_007f_8a00_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_a000u64;

    // Guest:
    // 1) blr x19 (ext_fn_a on Prot::READ external page)
    // 2) mov x21, x0
    // 3) blr x20 (ext_fn_b on same Prot::READ external page)
    // 4) add x21, x21, x0
    // 5) mov x8, #172 (getpid SVC) -> svc #0
    // 6) add x0, x21, x0 -> ret
    let asm = r#"
        stp x29, x30, [sp, #-32]!
        blr x19
        mov x21, x0
        blr x20
        add x21, x21, x0
        mov x8, #172
        svc #0
        add x0, x21, x0
        ldp x29, x30, [sp], #32
        ret
    "#;

    let mut ro_bytes = [0u8; RCAP_PAGE_SIZE];
    ro_bytes[0x10..0x14].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    let mut data_bytes = [0u8; RCAP_PAGE_SIZE];
    data_bytes[0x20..0x24].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[19] = ext_fn_a;
    entry_cpu.x[20] = ext_fn_b;
    entry_cpu.x[30] = sentinel;

    let mut ret_a = [0u64; 9];
    ret_a[0] = 10;
    let mut ret_b = [0u64; 9];
    ret_b[0] = 20;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.edge.test".into(),
            hook_name: "edge_hooks".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libedge.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            // 外部函数页仅含 READ 权限（无 EXEC）：用于测试反 Hook 检查与 external_replace_hooks 路由
            CapturePage::from_array(ext_ro_page, RCAP_PERM_READ, false, &ro_bytes),
            CapturePage::from_array(data_base, RCAP_PERM_READ | RCAP_PERM_WRITE, false, &data_bytes),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: vec![(data_tbi, data_base)],
        jni_meta: None,
        events: vec![
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 0,
                insn_count: 1,
                caller_pc: code_base + 4,
                target_pc: ext_fn_a,
                lr: code_base + 8,
                symbol: Some("ext_a".into()),
                lib_name: Some("libext.so".into()),
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x: ret_a,
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
                seq: 1,
                insn_count: 3,
                caller_pc: code_base + 12,
                target_pc: ext_fn_b,
                lr: code_base + 16,
                symbol: Some("ext_b".into()),
                lib_name: Some("libext.so".into()),
                jni_slot: None,
                args_x: [0; 9],
                args_q: [[0; 2]; 8],
                ret_x: ret_b,
                ret_q: [[0; 2]; 8],
                ret_nzcv: 0,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                nonlocal_return: false,
            })),
            CaptureEvent::Svc(Box::new(CaptureSvcEvent {
                seq: 2,
                insn_count: 6,
                svc_pc: code_base + 24,
                nr: 172,
                args_x: [0; 6],
                ret_x0: 300,
                mem_writes: Vec::new(),
                new_pages: Vec::new(),
                vm_ops: Vec::new(),
                terminate: false,
            })),
        ],
    };

    let rcap_path = temp_file("edge_hooks", "rcap");
    archive.save_file(&rcap_path).unwrap();

    // 1. JS 端全套回归验证
    let script = format!(
        r#"
        const emu = Emu.loadCapture({path:?}, {{ mode: "hybrid", escapePolicy: {{ svc: "replay" }} }});
        if (emu.captureSummary.exitInsnCount !== null) {{
            throw new Error("expected exitInsnCount === null, got " + emu.captureSummary.exitInsnCount);
        }}

        // A. emu.resume 严格参数校验
        let badThrew = 0;
        for (const bad of [{{ maxInstructions: -1 }}, {{ verify: true, verifyExit: false }}, "invalid"]) {{
            try {{ emu.resume(bad); }} catch (_) {{ badThrew++; }}
        }}
        if (badThrew !== 3) throw new Error("expected 3 bad resume() throws, got " + badThrew);

        // B. 外部 Prot::READ 页 replace 绝不覆盖页字节，且二次 replace 后卸载首个句柄不误删新句柄
        const h1 = emu.hook.replace(0x{ext_fn_a:x}n, () => 111);
        const h2 = emu.hook.replace(0x{ext_fn_a:x}n, () => 100);
        if (emu.mem.readU32(0x{ext_fn_a:x}n) !== 0x11223344) {{
            throw new Error("Prot::READ external page bytes were mutated by replace!");
        }}
        h1.detach(); // 绝不能删掉 h2！

        // C. emu.hook.syscall 放行 (返回 undefined) 时必须链式委派回 .rcap SVC replay (返回 300)
        let svcSeen = 0;
        const sh = emu.hook.syscall(172, (_ctx, nr) => {{ svcSeen = nr; return undefined; }});

        // D. emu.hook.attach 顶层入口 onLeave 必须在 emu.resume() 返回哨兵时触发并能改写 X0
        let enterHits = 0;
        let leaveHits = 0;
        const ah = emu.hook.attach(0x{code_base:x}n, {{
            onEnter() {{ enterHits++; }},
            onLeave(ctx) {{
                leaveHits++;
                ctx.setReg("x0", ctx.reg64("x0") + 5n);
            }},
        }});

        const r1 = emu.resume();
        // 100 (h2 on ext_fn_a) + 20 (recorded ext_fn_b) + 300 (delegated .rcap SVC) + 5 (onLeave) = 425
        if (r1.x0BigInt !== 425n || svcSeen !== 172 || enterHits !== 1 || leaveHits !== 1) {{
            throw new Error(`unexpected r1=${{r1.x0BigInt}} svc=${{svcSeen}} enter=${{enterHits}} leave=${{leaveHits}}`);
        }}
        h2.detach();
        sh.detach();
        ah.detach();

        // E. 64-bit TBI mem.scan 保留 0xb4 顶字节并返回 BigInt
        const hits = emu.mem.scan(0x{data_tbi:x}n, 0x1000, "de ad be ef");
        if (hits.length !== 1 || typeof hits[0] !== "bigint" || hits[0] !== 0x{data_tbi_hit:x}n) {{
            throw new Error("TBI mem.scan mismatch: " + hits.map(x => typeof x + ":" + x.toString(16)));
        }}

        // F. 64-bit BigInt bindHandle 写入对象字段（无 sig）并经 getField/getObjectArray 无损读回
        const hChild = 0xb400007a12345678n;
        emu.jni.bindHandle(hChild, {{ className: "com/test/Child" }});
        const hParent = emu.jni.newObject("com/test/Parent", {{ child: hChild }});
        const gotChild = emu.jni.getField(hParent, "child");
        if (typeof gotChild !== "bigint" || gotChild !== 0xb400007a12345678n) {{
            throw new Error("64-bit handle field roundtrip mismatch: " + typeof gotChild + " " + gotChild);
        }}
        const arrRef = emu.jni.newObjectArray([hChild]);
        const gotArr = emu.jni.getObjectArray(arrRef);
        if (!gotArr || gotArr.length !== 1 || gotArr[0] !== 0xb400007a12345678n) {{
            throw new Error("64-bit handle objectArray roundtrip mismatch");
        }}
        "#,
        path = rcap_path.display().to_string(),
        ext_fn_a = ext_fn_a,
        code_base = code_base,
        data_tbi = data_tbi,
        data_tbi_hit = data_tbi + 0x20,
    );
    runidbg_arm64_emu_tracer::script::JsRunner::run_source_with_args(&script, &[])
        .expect("JS edge regression failed");

    // 2. MCP 64-bit TBI scan / disasm / conflicting verify 回归验证
    #[cfg(feature = "mcp")]
    {
        use runidbg_arm64_emu_tracer::script::mcp::McpServer;
        use serde_json::json;

        let mut mcp = McpServer::new(std::path::Path::new("."), None).expect("McpServer::new");
        let call_raw = |mcp: &mut McpServer, id: u64, name: &str, arguments: serde_json::Value| -> serde_json::Value {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            });
            let resp_raw = mcp.handle_message(&req.to_string()).expect("mcp response");
            serde_json::from_str(&resp_raw).expect("parse resp")
        };
        let call_ok = |mcp: &mut McpServer, id: u64, name: &str, arguments: serde_json::Value| -> serde_json::Value {
            let resp = call_raw(mcp, id, name, arguments);
            assert_ne!(resp["result"]["isError"], json!(true), "MCP {name} failed: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).expect("parse MCP tool JSON")
        };

        let loaded = call_ok(
            &mut mcp,
            1,
            "emu_load_capture",
            json!({
                "path": rcap_path.to_string_lossy(),
                "mode": "deterministic"
            }),
        );
        let emu_id = loaded["emuId"].as_u64().unwrap();

        let scan_res = call_ok(
            &mut mcp,
            2,
            "emu_mem_scan",
            json!({
                "emuId": emu_id,
                "start": format!("0x{data_tbi:x}"),
                "len": 0x1000,
                "pattern": "de ad be ef"
            }),
        );
        assert_eq!(scan_res["total"], 1);
        assert_eq!(
            scan_res["hits"][0]["hex"],
            format!("0x{:x}", data_tbi + 0x20)
        );

        let dis_res = call_ok(
            &mut mcp,
            3,
            "emu_disasm",
            json!({
                "emuId": emu_id,
                "addr": format!("0x{:x}", 0xb400_0000_0000_0000u64 | code_base),
                "count": 2
            }),
        );
        assert_eq!(dis_res["count"], 2);

        let conflict_resp = call_raw(
            &mut mcp,
            4,
            "emu_resume_capture",
            json!({
                "emuId": emu_id,
                "verify": true,
                "verifyExit": false
            }),
        );
        assert_eq!(
            conflict_resp["result"]["isError"],
            json!(true),
            "MCP emu_resume_capture must reject conflicting verify and verifyExit"
        );
    }

    let _ = std::fs::remove_file(&rcap_path);
}

#[test]
fn timetravel_rcap_tbi_rx_code_fetch_and_external_ro_page_escape() {
    use unicorn_engine::RegisterARM64;

    let code_base = 0x0000_007a_000b_0000u64;
    let helper_pc = code_base + 0x100;
    let helper_tbi_pc = 0xb400_0000_0000_0000u64 | helper_pc;
    let ext_ro_page = 0x0000_007b_00bb_0000u64;
    let ext_ro_tbi_pc = 0xb400_0000_0000_0000u64 | (ext_ro_page + 0x20);
    let stack_base = 0x0000_007f_8b00_0000u64;
    let stack_sp = stack_base + 0x3f00;
    let sentinel = 0x0000_007f_9999_b000u64;

    // 1) blr x19 跳转到带 0xb4 TBI 标签的本模块 RX 代码页 helper_tbi_pc（验证不会触发 tbi_state 自死锁）
    // 2) blr x20 跳转到带 0xb4 TBI 标签的外部 Prot::READ 页 ext_ro_tbi_pc（验证不会误提升为 RX，而是准确回放外部逃逸）
    let main_code = assemble(
        r#"
        stp x29, x30, [sp, #-32]!
        blr x19
        mov x21, x0
        blr x20
        add x0, x21, x0
        ldp x29, x30, [sp], #32
        ret
        "#,
        code_base,
    )
    .unwrap();
    let helper_code = assemble(
        r#"
        mov x0, #0x100
        ret
        "#,
        helper_pc,
    )
    .unwrap();
    let mut code_page = [0u8; RCAP_PAGE_SIZE];
    code_page[..main_code.len()].copy_from_slice(&main_code);
    code_page[0x100..0x100 + helper_code.len()].copy_from_slice(&helper_code);

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[19] = helper_tbi_pc;
    entry_cpu.x[20] = ext_ro_tbi_pc;
    entry_cpu.x[30] = sentinel;

    let mut ret_x = [0u64; 9];
    ret_x[0] = 0x23;
    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.tbi.rx.test".into(),
            hook_name: "tbi_rx_tt".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libtbi_rx.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            CapturePage::from_array(
                code_base,
                RCAP_PERM_READ | RCAP_PERM_EXEC,
                false,
                &code_page,
            ),
            CapturePage::from_array(ext_ro_page, RCAP_PERM_READ, false, &[0x11u8; RCAP_PAGE_SIZE]),
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: Vec::new(),
        jni_meta: None,
        events: vec![CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
            seq: 0,
            insn_count: 5,
            caller_pc: code_base + 12,
            target_pc: ext_ro_tbi_pc,
            lr: code_base + 16,
            symbol: Some("ext_ro_fn".into()),
            lib_name: Some("libext.so".into()),
            jni_slot: None,
            args_x: [0; 9],
            args_q: [[0; 2]; 8],
            ret_x,
            ret_q: [[0; 2]; 8],
            ret_nzcv: 0,
            mem_writes: Vec::new(),
            new_pages: Vec::new(),
            nonlocal_return: false,
        }))],
    };

    let rtape_path = temp_file("tbi_rx_tt", "rtape");
    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Deterministic,
            policy: None,
            package_name: None,
        },
    )
    .unwrap();
    emu.start_time_travel_record(RecordConfig {
        keyframe_interval: 3,
        max_insns: 0,
        capture_jni: false,
    })
    .unwrap();
    let res = emu.resume_captured(CaptureResumeOptions::default()).unwrap();
    assert_eq!(res.x0, 0x123);
    emu.stop_time_travel_record(&rtape_path).unwrap();

    let mut player = TimeTravelPlayer::open(&rtape_path).expect("open tbi_rx_tt.rtape");
    player
        .verify_determinism()
        .expect("TBI RX code fetch + external RO escape must replay without deadlock");
    let end = player.total_insns();
    player.seek_insn(end).unwrap();
    assert_eq!(player.emu().cpu().reg_read(RegisterARM64::X0).unwrap(), 0x123);

    let _ = std::fs::remove_file(&rtape_path);
}

#[test]
fn third_audit_regressions_vmop_cap_zero_new_page_ro_write_stack_tt_and_js_jni_tbi() {
    use std::process::Command;
    use unicorn_engine::RegisterARM64;

    // 1. 编解码器安全上限：超大 CaptureVmOp::Mmap len (> 256 MiB) 必须被拒绝
    let huge_vmop = CaptureArchive {
        events: vec![CaptureEvent::Svc(Box::new(CaptureSvcEvent {
            seq: 0,
            insn_count: 1,
            svc_pc: 0x1000,
            nr: 222,
            args_x: [0; 6],
            ret_x0: 0x20000,
            mem_writes: Vec::new(),
            new_pages: Vec::new(),
            vm_ops: vec![runidbg_arm64_emu_tracer::capture::CaptureVmOp::Mmap {
                addr: 0x20000,
                len: runidbg_arm64_emu_tracer::capture::MAX_RCAP_VM_OP_LEN + 0x1000,
                prot: RCAP_PERM_READ | RCAP_PERM_WRITE,
            }],
            terminate: false,
        }))],
        ..Default::default()
    };
    let huge_bytes = huge_vmop.encode_bytes().unwrap();
    assert!(
        CaptureArchive::decode_bytes(&huge_bytes).is_err(),
        "CaptureVmOp len > MAX_RCAP_VM_OP_LEN must be rejected"
    );

    // 2. .rcap -> .rtape 组合回归：
    //    (a) 栈向下增长 2 页（跨越初始快照未包含的 emu_stack 页）；
    //    (b) 写入初始仅含 RCAP_PERM_READ 的 canonical 数据页（触发 WRITE_PROT 写升级）
    //        AND 通过预映射的只读 TBI 别名写入另一只读页（验证 TBI WRITE_PROT 不被 TLB_DISCARD_WRITE 静默吞掉）；
    //    (c) 外部逃逸返回空载荷 new_pages（全零页）覆盖已有脏页，验证桌面回放与 TimeTravelPlayer 一致清零！
    let code_base = 0x0000_007a_000c_0000u64;
    let ro_data_page = 0x0000_007a_7000_0000u64;
    let ro_tbi_page = 0x0000_007a_7200_0000u64;
    let ro_tbi_alias = 0xb400_0000_0000_0000u64 | ro_tbi_page;
    let dirty_page = 0x0000_007a_7100_0000u64;
    let stack_base = 0x0000_007f_8c00_0000u64;
    let stack_sp = stack_base + 0x3f00; // 仅映射顶部第 3 页，前 3 页由 map_initial_pages 预映射！
    let sentinel = 0x0000_007f_9999_c000u64;
    let ext_zero_pc = 0x0000_007b_00cc_0000u64;

    let asm = r#"
        stp x29, x30, [sp, #-16]!
        sub sp, sp, #0x2000
        mov w9, #0x42
        str w9, [sp]
        ldr w10, [sp]
        str w10, [x19]
        ldr w13, [x22]
        add w13, w13, #0x10
        str w13, [x22]
        blr x20
        ldr w11, [x21]
        ldr w12, [x19]
        ldr w14, [x22]
        add w0, w11, w12
        add w0, w0, w14
        add sp, sp, #0x2000
        ldp x29, x30, [sp], #16
        ret
    "#;
    let mut dirty_bytes = [0u8; RCAP_PAGE_SIZE];
    dirty_bytes[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());

    let mut entry_cpu = CaptureCpuState {
        sp: stack_sp,
        pc: code_base,
        ..Default::default()
    };
    entry_cpu.x[19] = ro_data_page;
    entry_cpu.x[20] = ext_zero_pc;
    entry_cpu.x[21] = dirty_page;
    entry_cpu.x[22] = ro_tbi_alias;
    entry_cpu.x[30] = sentinel;

    let archive = CaptureArchive {
        meta: CaptureMeta {
            package_name: "com.third.audit".into(),
            hook_name: "third_audit".into(),
            return_sentinel: sentinel,
            emu_stack_base: stack_base,
            emu_stack_size: 0x4000,
            ..Default::default()
        },
        entry_cpu,
        exit_cpu: None,
        modules: vec![CaptureModule {
            name: "libthird.so".into(),
            base: code_base,
            end: code_base + 0x1000,
            rx_ranges: vec![(code_base, code_base + 0x1000)],
            is_emulated: true,
        }],
        initial_pages: vec![
            make_code_page(code_base, asm),
            CapturePage::from_array(ro_data_page, RCAP_PERM_READ, false, &[0u8; RCAP_PAGE_SIZE]),
            CapturePage::from_array(ro_tbi_page, RCAP_PERM_READ, false, &[0u8; RCAP_PAGE_SIZE]),
            CapturePage::from_array(dirty_page, RCAP_PERM_READ | RCAP_PERM_WRITE, false, &dirty_bytes),
            // 故意只放栈顶页 stack_base + 0x3000，测试 emu_stack 预映射
            CapturePage::from_array(
                stack_base + 0x3000,
                RCAP_PERM_READ | RCAP_PERM_WRITE,
                false,
                &[0u8; RCAP_PAGE_SIZE],
            ),
        ],
        tbi_aliases: vec![(ro_tbi_alias, ro_tbi_page)],
        jni_meta: None,
        events: vec![CaptureEvent::NativeEscape(Box::new(CaptureNativeEscape {
            seq: 0,
            insn_count: 9,
            caller_pc: code_base + 36,
            target_pc: ext_zero_pc,
            lr: code_base + 40,
            symbol: Some("ext_zero_page".into()),
            lib_name: Some("libext.so".into()),
            jni_slot: None,
            args_x: [0; 9],
            args_q: [[0; 2]; 8],
            ret_x: [0; 9],
            ret_q: [[0; 2]; 8],
            ret_nzcv: 0,
            mem_writes: Vec::new(),
            // 空载荷代表全零页：必须把 dirty_page (0xDEADBEEF) 清零为 0！
            new_pages: vec![CapturePage {
                canonical_addr: dirty_page,
                perms: RCAP_PERM_READ | RCAP_PERM_WRITE,
                is_shadow: false,
                data: Vec::new(),
            }],
            nonlocal_return: false,
        }))],
    };

    let rtape_path = temp_file("third_audit_tt", "rtape");
    let rcap_path = temp_file("third_audit_tt", "rcap");
    archive.save_file(&rcap_path).unwrap();

    let mut emu = AndroidEmulator::from_loaded_capture(
        archive,
        CaptureLoadOptions {
            mode: CaptureReplayMode::Deterministic,
            policy: None,
            package_name: None,
        },
    )
    .unwrap();
    emu.start_time_travel_record(RecordConfig {
        keyframe_interval: 3,
        max_insns: 0,
        capture_jni: false,
    })
    .unwrap();
    let res = emu.resume_captured(CaptureResumeOptions::default()).unwrap();
    // dirty_page 被全零 new_pages 清零 (0) + ro_data_page (0x42) + ro_tbi_alias (0x10) = 0x52
    assert_eq!(res.x0, 0x52);
    emu.stop_time_travel_record(&rtape_path).unwrap();

    let mut player = TimeTravelPlayer::open(&rtape_path).expect("open third_audit .rtape");
    player
        .verify_determinism()
        .expect("stack growth + canonical/TBI RO write upgrade + zero new_pages must be bit-exact in TimeTravelPlayer");
    let end = player.total_insns();
    player.seek_insn(end).unwrap();
    assert_eq!(player.emu().cpu().reg_read(RegisterARM64::X0).unwrap(), 0x52);

    // 2b. reset_capture() 必须排空泄漏的 JNI local_frames（并回收帧内临时 LocalRef）且回绕 mmap_cursor
    emu.jni_mut().objects.push_local_frame();
    let leaked_local = emu
        .jni_mut()
        .objects
        .add_local(runidbg_arm64_emu_tracer::jni::types::JObject::String(
            "leaked_between_runs".into(),
        ));
    assert!(emu.jni().objects.get(leaked_local).is_some());
    emu.reset_capture().expect("reset_capture after leaked JNI frame");
    assert!(
        emu.jni().objects.get(leaked_local).is_none(),
        "reset_capture() must drain leaked JNI local_frames and reclaim frame-only LocalRefs"
    );

    // 3. CLI `capture --help` 必须退出码 0
    let cli = env!("CARGO_BIN_EXE_runidbg-cli");
    let help_out = Command::new(cli)
        .args(["capture", "--help"])
        .output()
        .expect("run capture --help");
    assert!(help_out.status.success(), "capture --help must exit 0");

    // 4. JS/MCP 回归：escapePolicy 未知键 & 空 mode 拒绝、hook.attach 拒绝外部 PC & 接受 TBI PC、
    //    hook.mem TBI unmapped===false、jni.hook 64-bit TBI this/arg 无损 + 回调内重入 bindHandle、
    //    MCP emu_jni_set_field 64-bit 大整数无损
    #[cfg(feature = "js")]
    {
        let script = format!(
            r#"
            // A. 严格校验空 mode 与未知 escapePolicy 键
            let rejected = 0;
            try {{ Emu.loadCapture({path:?}, {{ mode: "  " }}); }} catch (_) {{ rejected++; }}
            try {{ Emu.loadCapture({path:?}, {{ mode: "hybrid", escapePolicy: {{ default_external: "hle" }} }}); }} catch (_) {{ rejected++; }}
            if (rejected !== 2) throw new Error("expected 2 loadCapture rejections, got " + rejected);

            const emu = Emu.loadCapture({path:?}, {{ mode: "hybrid" }});
            // B. hook.attach 拒绝外部逃逸 PC，接受带 TBI 标签的模拟模块内 PC
            let extAttachRejected = false;
            try {{ emu.hook.attach(0x{ext_zero_pc:x}n, {{ onEnter() {{}} }}); }} catch (_) {{ extAttachRejected = true; }}
            if (!extAttachRejected) throw new Error("hook.attach must reject external .rcap PC");
            const ahTbi = emu.hook.attach(0x{code_tbi:x}n, {{ onEnter() {{}} }});
            ahTbi.detach();

            // C. hook.mem 在已映射 .rcap 页的 TBI 区间不应误报 unmapped
            const mh = emu.hook.mem([0x{dirty_tbi:x}n, 0x{dirty_tbi_end:x}n], {{ bigInt: true }}, () => {{}});
            if (mh.unmapped) throw new Error("hook.mem falsely flagged TBI mapped capture page as unmapped");
            mh.detach();

            // D. jni.hook 回调内 64-bit TBI 句柄无损透传 + 重入调用 jni.bindHandle + 64-bit jlong 读回无损
            const bigLong = 1700000000123456789n;
            const hObj = 0xb400007a90002222n;
            emu.jni.bindHandle(hObj, {{ className: "com/audit/Box", fields: {{ ts: bigLong }} }});
            const gotTs = emu.jni.getField(hObj, "ts");
            if (typeof gotTs !== "bigint" || gotTs !== bigLong) {{
                throw new Error("64-bit jlong getField mismatch: " + typeof gotTs + " " + gotTs);
            }}
            "#,
            path = rcap_path.display().to_string(),
            ext_zero_pc = ext_zero_pc,
            code_tbi = 0xb400_0000_0000_0000u64 | code_base,
            dirty_tbi = 0xb400_0000_0000_0000u64 | dirty_page,
            dirty_tbi_end = (0xb400_0000_0000_0000u64 | dirty_page) + 0x10,
        );
        runidbg_arm64_emu_tracer::script::JsRunner::run_source_with_args(&script, &[])
            .expect("JS third audit regression failed");
    }

    #[cfg(feature = "mcp")]
    {
        use runidbg_arm64_emu_tracer::script::mcp::McpServer;
        use serde_json::json;

        let mut mcp = McpServer::new(std::path::Path::new("."), None).expect("McpServer::new");
        let call_ok = |mcp: &mut McpServer, id: u64, name: &str, arguments: serde_json::Value| -> serde_json::Value {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": arguments }
            });
            let resp_raw = mcp.handle_message(&req.to_string()).expect("mcp response");
            let resp: serde_json::Value = serde_json::from_str(&resp_raw).expect("parse resp");
            assert_ne!(resp["result"]["isError"], json!(true), "MCP {name} failed: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            serde_json::from_str(text).expect("parse MCP tool JSON")
        };
        let loaded = call_ok(
            &mut mcp,
            1,
            "emu_load_capture",
            json!({ "path": rcap_path.to_string_lossy(), "mode": "hybrid" }),
        );
        let emu_id = loaded["emuId"].as_u64().unwrap();
        let set_res = call_ok(
            &mut mcp,
            2,
            "emu_jni_set_field",
            json!({
                "emuId": emu_id,
                "className": "com/audit/Time",
                "fieldName": "ns",
                "value": 1700000000123456789u64,
                "sig": "J"
            }),
        );
        assert_eq!(set_res["value"], json!("1700000000123456789"));
    }

    let _ = std::fs::remove_file(&rtape_path);
    let _ = std::fs::remove_file(&rcap_path);
}
