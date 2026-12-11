---
name: runidbg
description: >-
  Reverse-engineer, emulate, trace, and deobfuscate Android ARM64 (aarch64)
  native shared libraries (.so) using runidbg v0.7.0 (runidbg-cli, QuickJS
  scripting, MCP server, and runidbg-zygisk on-device Unicorn/QBDI tracer).
  Use when emulating Android .so libraries offline, capturing live on-device
  traces with register/memory/string filters or hot-controlled probes, or
  analyzing .rtrace/.trace/.rtape files via triage, crypto-scan, calltree,
  regs, mem, taint, decompile (--fold-rodata --verify-trace --smt2),
  vm (--merge-by-bcmem), batch-diff, or time-travel debugging.
---

# runidbg — Android ARM64 Emulation & Trace Analysis Skill

Use `runidbg` (v0.7.0) to analyze stripped, obfuscated, or VMP-protected **Android ARM64 (`aarch64`) `.so` libraries** through a repeatable, evidence-driven workflow—either **100% offline** on macOS/Linux or **on-device** via `runidbg-zygisk` / Frida `librunidbg_agent.so`.

---

## 1. Choose the Right Acquisition Mode

| Target Characteristics | Recommended Mode | Entry Reference |
|---|---|---|
| Self-contained `.so` (`libc`/`libdl`/`libm`/`liblog`, few Android framework deps) | **Offline QuickJS Emulation** (`runidbg-cli run --freeze-layout`) | [references/js-emulation.md](./references/js-emulation.md) |
| Tightly coupled to `libsscronet.so`, Binder/TEE/Keystore, live ART objects, or kernel signal stacks (`SIGRTMAX` + `siglongjmp`) | **On-Device Hybrid Tracing** (`runidbg-zygisk` + `scripts/zygisk-trace.sh`) | [references/zygisk-ondevice.md](./references/zygisk-ondevice.md) |
| Already have `.rtrace` / `.trace` (+ `.ext`) / `.rtape` files | **Offline 4-Stage Trace Funnel** (`runidbg-cli` or `runidbg-cli mcp`) | [references/cli-reference.md](./references/cli-reference.md) |

---

## 2. The 4-Stage Analysis Funnel (Never Read Assembly Linearly from `#0`)

### Stage 1: Macro Triage (Build the Map First)
Before inspecting any single instruction, map every trace and locate candidate windows:
```bash
# 1. Batch-summarize all traces in a directory (insn counts, inline SVCs, crypto hits)
runidbg-cli triage ./traces/ --top 20

# 2. Identify cryptographic windows (SHA-256, MD5, SM3, AES, Simon-128, RC4, CRC32 tables)
runidbg-cli crypto-scan target.rtrace

# 3. Slice 100k–4M instruction traces into major call intervals
runidbg-cli calltree target.rtrace --max-depth 5 --min-insns 2000

# 4. Rank functions & surface decrypted runtime strings
runidbg-cli funcs target.rtrace --elf ./libtarget.so --sort insns --top 25
runidbg-cli strings target.rtrace --only-writes --min-len 4 --limit 100
```

### Stage 2: Denoise & Falsify Labels
Filter obfuscation noise before trusting automated tags:
1. **Treat `crypto-scan` hits as hypotheses**: verify with `mem --addr <in/out> --len <N> --at <seq> --hexdump` to confirm real ciphertext vs. stack-based RC4 string decryption or lookup noise.
2. **Exclude init string decryptors & RC4 S-Box noise**: hundreds of one-shot `.bss` writes or 256B ascending ASCII stack writes (`0x20..0x7e`) are runtime string decryptors; inspect their final output buffers rather than stepping through their loops.
3. **Skip opaque predicates & MBA bloat**: quadratic non-residue predicates (`(4x^2 + 4) % 19 != 0`), `lrand48()`-fed dead branches, and MBA arithmetic (`2*(a|b)-(a^b)`) disappear automatically in dynamic traces and `decompile --fold-rodata`.
4. **Check inline `SVC #0` and `.text` integrity checks**: run `dump --seq-range a..b` (auto-decodes ARM64 `SVC #0` names/paths) and check for `MEM_READ` events inside `.text` (code CRC self-checks).

### Stage 3: Targeted Deep-Dive Router
Pick the exact playbook for what Stage 1 uncovered (full command recipes in [references/reversing-playbooks.md](./references/reversing-playbooks.md)):

| Finding | Next Action |
|---|---|
| **Custom Bytecode VM / VMP** | **Pierce first, lift second**: frame 1 VM call or 1 round (`--from-seq`..`--at`) and run `decompile --fold-rodata` (with `--verify-trace <ref>`). If branches prevent direct piercing or you need ISA/VM-Exit visibility, run `vm --seq-range a..b --merge-by-bcmem` to merge distributed `br` dispatchers, auto-infer `--base-reg` / `--layout`, and inspect Section 4 VM-Exit calls. |
| **Unknown Protocol / Envelope Framing** | Capture ≥3 traces across varying inputs/timestamps, locate the encoding/encryption boundary (`search --pc libtarget.so+0xoff` + `regs --at <seq>`), and run `batch-diff` to auto-segment every byte into `CONST` / `MONO` / `ENUM` / `DYN`. |
| **Output Origin or Input Flow** | Locate last write via `search --addr <out> --only-writes` (eliminates heap-reuse tail ghosts), then run `taint --mode backward` (or `--mode forward` from a known key/input). |
| **Modified Standard Crypto** | Find state-array overwrite cadence via `search --addr <state> --only-writes`, frame **1 single round**, and run `dump` + `decompile --fold-rodata --smt2`. |
| **Unreached Static Subsystems** | Extract one confirmed runtime fingerprint (e.g., `ROR32(word ^ 0xdeadbeef, 23)` string cipher, VMP interpreter address, or `svc #0` / `br Xn` opcodes) and batch-scan `.rodata` / `.text` offline. |

### Stage 4: Bit-Exact Verification Discipline
- Never trust conclusions drawn from a single trace: monotonic counters (`seq=2`) and dynamic masks (`xor_mask=0x93`) look identical to hardcoded constants until compared across multiple requests via `batch-diff` or `--verify-trace`.
- Validate every recovered step with an independent, read-only Python verification script asserting bit-exact equality against concrete bytes dumped from ≥2 traces.

---

## 3. Critical Semantics & Pitfalls

1. **Always use 64-bit `BigInt` register APIs in QuickJS**: `ctx.reg("x8")` truncates above `2^53 - 1`. Use `ctx.reg64("x8")` / `emu.regs.get64("x8")` and `value64` in memory hooks.
2. **Always pass `--freeze-layout` (or `freezeLayout: true`) for repeatable probes/diffs**: isolates host `emu.mem.alloc()` into `[host-scratch]` so guest `malloc` addresses never drift between runs.
3. **JNI objects, `[B`/`[C`/`[I`/`[J` arrays, & field/method hooks (never intercept JNI vtable slots manually)**:
   - `emu.jni.newObject(cls, fields)` accepts JNI handles (`newIntArray`/`newCharArray`/`newByteArray`/`newString`), JS strings, `TypedArray`s (`Uint8Array`/`Uint16Array`/`Int32Array`/`BigInt64Array`), numbers, booleans, and `BigInt`s; child object fields are kept alive by container reachability (cascade-reclaimed when the parent is freed) so native `GetObjectField` / `Get*Field` reads them directly. Use `emu.jni.setField(obj, name, val, sig?)` / `setStaticField(cls, name, val, sig?)` when an explicit JNI signature (e.g. `"[C"` from a JS string, or plain JS `Array` like `[1, 2, 3]` with `"[I"`) is needed.
   - `emu.jni.getBytes(ref)` (`Uint8Array | null`), `getChars(ref)` (`Uint16Array | null`), `getCharArray(ref)` (`string`), `getInts(ref)`, and `getLongs(ref)` read **both JS-created and native-created** (`NewByteArray` / `NewCharArray` / `Set*ArrayRegion` / `Release*ArrayElements`) arrays, including inside reentrant hooks. If a reader returns `null`, call `emu.jni.describeObject(ref)` first to verify the actual object kind (e.g. `kind: "directBuffer"` vs `kind: "byte[]"`, or an un-released `GetByteArrayElements` buffer).
   - `[C` (`jcharArray`) is fully supported across JNIEnv slots (`NewCharArray`, `Get/ReleaseCharArrayElements` including `JNI_COMMIT`, `Get/SetCharArrayRegion` with OOB exceptions, `GetPrimitiveArrayCritical`, `[[C`, `Cloneable`/`Serializable`), built-in Java methods (`String.toCharArray`/`getChars`/`valueOf([CII)`/`copyValueOf`, `StringBuilder`, `System.arraycopy`, `Arrays.copyOf`/`copyOfRange`/`equals`/`fill`, `array.clone()`), and JS field/method hooks (`[C` fields and `()[C` methods auto-convert returned JS strings to `jcharArray`). Prefer `emu.jni.hookField` / `emu.jni.hookMethod` over raw vtable hooking.
4. **Nanosecond virtual clock & byte-exact stock C `zlib 1.4` HLE**:
   - Control deterministic time at exact nanosecond resolution via `Emu.create({ timeNs, timeMs, timeSecs, clockStepNs, bootTimeNs, realtimeOffsetNs, realClock })` or `emu.vfs.setTimeNanos(ns)` / `setClockStepNanos(0n)` / `advanceTimeNanos(delta)` / `emu.vfs.timeInfo()` (or MCP `emu_set_time` / `emu_get_time`) — synchronized across syscalls, HLE libc, built-in JNI clocks, snapshots, and `.rtape`.
   - Built-in `zlib` HLE (`compress*`/`uncompress*`/`deflate*`/`inflate*`/`crc32`/`adler32`) compiles stock C `zlib 1.4` statically (`-DZ_PREFIX`) with Android/Linux gzip `OS_CODE = 0x03`, matching Android `libz.so` byte-for-byte across macOS/Linux/Windows.
5. **Trace level & `.ext` pairing**:
   - Only `level: "full"` produces `.ext` memory/HLE events required by `taint`, `decompile`, `mem`, `vm`, `strings`, and `search --addr/--bytes`.
   - In JS `emu.trace.start({ output })`, offline CLI/JS/MCP auto-detect compressed `.rtrace` archives vs raw `.idx` traces strictly by `RTRC` file header magic (so raw `.trace`, `.idx`, and even raw `.rtrace` + `.rtrace.ext` auto-load sibling `.ext` and `.modules`), and `triage <dir>` / `batch-diff <dir>` scan `.rtrace`, `.trace`, and `.idx`. Pack raw traces with `Trace.pack(...)` / `runidbg-cli pack` for compact sharing.
   - Always check `const st = emu.trace.stop(); if (st.truncated) ...` and increase `capacity` (default `262144`) when truncated.
6. **Module-relative `--pc` in multi-module traces**: `--pc +0x1234` resolves against the first module in `.modules`. When multiple `.so` files are loaded, specify `--pc libtarget.so+0x1234`.
7. **Global libc data symbols & unimplemented `STT_OBJECT`s**: `runidbg` automatically populates built-in libc data symbols (`environ` with Android env strings, `__sF`, `stdin`/`stdout`/`stderr`, `__stack_chk_guard`, `optind`/`tzname`/`__progname`, `_ctype_`) in a dedicated RW HLE data region (`0x1020_0000`) and allocates RW zeroed fallback memory (with a `WARN`) for any unimplemented `STT_OBJECT` instead of filling an executable trampoline. Only patch a GOT slot manually if a target requires non-zero custom data before `.init_array`.
8. **Prevent false constant folding & `verify=UNCHECKED` in `decompile`**: pass `--verify-trace <second.rtrace>` whenever using `--fold-rodata` so dynamic per-request variables are never folded into constants, and pass `--elf <lib.so>[@base]` (or JS `elf: "<lib.so>"`) when `.rodata` constants need ELF read-only segment folding/backfill. Use `strings --final-only` / `--dedup-addr` to filter RC4 S-Box swap noise.
9. **On-device `.rcap` Snapshot → Desktop Replay & What-If Re-execution**: enable `"capture_replay": true` (or `"mode": "capture"` / hot control `capture <pat>`) in Unicorn mode on Android to capture touched 4 KiB pristine pages, TBI aliases, `JNIEnv*` vtable slots, and `NativeEscape`/`SVC` memory diffs into `.rcap`; pull to desktop for 1:1 `--verify` replay, `.rtrace`/`.rtape` export, or `Emu.loadCapture(path, { mode: "hybrid" })` + `emu.resetCapture()` + `emu.jni.bindHandle(64bitBigInt, ...)` + `emu.resume()` What-If input sweeps without patching Android env.
10. **On-device APatch/Zygisk binary pulls**: never use `adb exec-out "su -c 'cat ...'"` (APatch `su` allocates a PTY and corrupts `\n` -> `\r\n`). Use [`scripts/zygisk-trace.sh pull`](../../scripts/zygisk-trace.sh) or `su -c 'cp ... /data/local/tmp/'` + `adb pull`.

---

## 4. Reference Index (Load On Demand)

- **Offline CLI, `--json`, macOS GUI, & 49 MCP Tools**: [references/cli-reference.md](./references/cli-reference.md)
- **QuickJS Offline Emulation, JNI Objects/Arrays, Clock, `EnvDiag`, Hooks & `.rtape` Time-Travel**: [references/js-emulation.md](./references/js-emulation.md)
- **On-Device `runidbg-zygisk` (Unicorn/QBDI, Filters, Probe Mode, Hot Control)**: [references/zygisk-ondevice.md](./references/zygisk-ondevice.md)
- **Battle-Tested ARM64 Reversing Playbooks (VMP, Crypto, `batch-diff`, Anti-Debug)**: [references/reversing-playbooks.md](./references/reversing-playbooks.md)
