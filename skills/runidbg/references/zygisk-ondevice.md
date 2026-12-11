# On-Device Android Tracing with `runidbg-zygisk` & Frida (v0.7.0)

Use `runidbg-zygisk` when a target `.so` depends heavily on live Android components (`libsscronet.so`, Binder/TEE/Keystore, live ART objects, or kernel signal stacks like `SIGRTMAX` + `siglongjmp`) that are expensive to stub offline.

---

## 1. Build & Install

```bash
# Produces flashable Magisk / KernelSU / APatch Zygisk v4 module Zip (~1.3 MB)
./scripts/build-zygisk.sh
```

### Dual Backend Selection (`unicorn` vs `qbdi`)
Configure per-hook `"backend"` in `/data/adb/runidbg/config.json`:
- **`"unicorn"`**: best for one-shot cold-start paths (`JNI_OnLoad`). Avoids LLVM MCJIT cold-compile overhead; uses executable ARM64 return sentinel (`runidbg_emulation_return_sentinel`) so `SIGRTMAX` + `siglongjmp` non-local returns exit cleanly (`status=NONLOCAL_NATIVE_RETURN`).
- **`"qbdi"`**: best for hot, latency-sensitive business callbacks. Lower overhead on repeated invocations; automatically checks `getauxval(AT_HWCAP/AT_HWCAP2)` for PAC/BTI compatibility on ARMv8.0–8.2 chips.
- Both backends leave target `.text` pristine (Shadow Pristine Pages), so inline `SVC #0` instruction-hash self-checks pass untouched.

---

## 2. Production `config.json` Patterns (`/data/adb/runidbg/config.json`)

### Pattern A: Multi-Entry Library (Dual Backend)
```json
{
  "package_name": "com.example.target",
  "backend": "qbdi",
  "target_libs": ["libtarget.so"],
  "auto_include_app_deps": false,
  "hooks": [
    { "lib": "libtarget.so", "symbol": "JNI_OnLoad", "backend": "unicorn" },
    { "lib": "libtarget.so", "offset": "0x106d34", "backend": "qbdi" },
    { "lib": "libtarget.so", "offset": "0xde358", "backend": "qbdi" }
  ],
  "trace_level": "full",
  "max_insns": 2500000,
  "max_hits": 80,
  "error_fallback": "native",
  "shadow_return": false,
  "stealth": true
}
```

### Pattern B: Single-Entry Multi-Command Dispatcher (Noise Filtering + Probe Mode)
When init, telemetry, and signing all share one JNI dispatcher (e.g., `+0x120be0` routed by `w2`), use `filter`, `unique_reg`, `mem_filter`, `str_filter`, and `"mode": "probe"` to eliminate high-frequency init noise before capturing full traces:
```json
{
  "package_name": "com.example.target",
  "target_libs": ["libdispatcher.so"],
  "auto_include_app_deps": true,
  "start_paused": true,
  "hooks": [
    {
      "lib": "libdispatcher.so",
      "offset": "0x120be0",
      "backend": "qbdi",
      "filter": "w2 != 0x04000001",
      "unique_reg": "w2",
      "max_hits": 40,
      "mode": "probe"
    },
    {
      "lib": "libdispatcher.so",
      "offset": "0x97eb8",
      "backend": "qbdi",
      "str_filter": "x0 contains /api/order",
      "mem_filter": "[x1+0] != 0x30",
      "max_hits": 10
    }
  ],
  "trace_level": "full",
  "max_insns": 2500000,
  "error_fallback": "native",
  "shadow_return": true,
  "stealth": true
}
```

### Key Filter & Safety Fields (v0.6.1+)
- `mode`: `"trace"` (default), `"probe"` (logs `[PROBE]` `tid`/`LR`/`X0..X3` + safe ASCII preview with zero emulation overhead and without consuming trace `max_hits`), or `"capture"` (Unicorn-only `.rcap` on-device snapshot & Escape/SVC capture skipping `.rtrace` overhead).
- `capture_replay` (default `false`): emit a companion `.rcap` desktop-replayable snapshot alongside `.rtrace` in Unicorn mode (captures pre-first-touch 4 KiB pristine pages, TBI aliases, `JNIEnv*` vtable slots, and MTE-safe `pipe2` pre/post Escape & SVC memory diffs; hot-switchable via `capture <pat>` or `capture_trace <pat>`).
- `filter`: pre-emulation register condition (`w2 != 0x04000001`, `x0 == 0x1`, etc.).
- `unique_reg`: deduplicate hits per unique register value (`"w2"`).
- `mem_filter` / `str_filter` (`str_reg` + `str_contains`): seccomp-safe (`pipe2` kernel copy on Android 8–15, zero `SIGSYS`/`SIGSEGV`, MTE/TBI-safe) memory/string trigger filters up to 2048B.
- `skip_reentrant` (default `true`): prevents recursive re-entry deadlocks; absorbed inner hooks are reported as `absorbed=inner:N` in `.rtrace` notes and `runidbg-cli triage`.

---

## 3. Live Hot-Control & Binary-Safe Pull (`scripts/zygisk-trace.sh`)

Control recording, toggle hooks between `probe` and `trace`, and pull `.rtrace` archives **without restarting the app**:

```bash
# Clean old traces, force-stop, and launch target app
./scripts/zygisk-trace.sh launch com.example.target

# Inspect remote config, control state, PID, latest_dir, and captured .rtrace files
./scripts/zygisk-trace.sh status com.example.target

# Switch all hooks to zero-overhead probe mode, navigate to target screen, then arm specific hook for full trace
./scripts/zygisk-trace.sh probe '*' com.example.target
./scripts/zygisk-trace.sh trace +0xde358 com.example.target
./scripts/zygisk-trace.sh start com.example.target

# Or send multi-line directives atomically
./scripts/zygisk-trace.sh cmd "probe *\ntrace +0x1264b0\nstart" com.example.target

# Pause recording, reset hit/dedup counters, or enable/disable hooks live
./scripts/zygisk-trace.sh stop com.example.target
./scripts/zygisk-trace.sh reset com.example.target
./scripts/zygisk-trace.sh disable +0x106d34 com.example.target

# Binary-safe pull (merges Root Companion output_dir + app cache fallback with mtime dedup) + auto-triage!
./scripts/zygisk-trace.sh pull com.example.target ./traces_out
./scripts/zygisk-trace.sh triage com.example.target ./traces_out
```

### APatch / Android Pull Warning
Never pull binary `.rtrace` files via `adb exec-out "su -c 'cat /path/file.rtrace'"` on APatch/Magisk/KernelSU—`su` PTY allocation corrupts `\n` into `\r\n` (~0.3% inflation, breaking archive decoding). Always use `scripts/zygisk-trace.sh pull` (which stages via `cp` + `adb pull` for 100% binary fidelity).

---

## 4. Frida Integration (Scheme A & Scheme B)

Use Frida for app spawning (`frida -U -f`), Java/ART hooks, SSL pinning bypass, and triggering target calls, while letting `runidbg` handle fast native ARM64 tracing (do NOT attach Frida `Interceptor` to the exact same native address hooked by `runidbg`).

### Scheme A: Zygisk + Frida Zero-Export Stealth Orchestration (`ctrl.shm`, 0 ms latency)
`runidbg-zygisk` keeps strictly 2 exported symbols (`zygisk_module_entry`, `zygisk_companion_entry`) and automatically maps a 4 KB `MAP_SHARED` Seqlock control page at `<app_cache>/runidbg/ctrl.shm`. `scripts/frida-runidbg.js` writes commands directly to `ctrl.shm` (bypassing the 200 ms file poll interval) so `runidbg.withTrace()` wraps single calls in <1 ms:
```bash
# Spawn target app with Frida + auto-injected runidbg bridge (compatible with Frida 16 & 17)
./scripts/zygisk-trace.sh frida com.example.target -- -l my_java_hook.js

# Or attach to an already-running app
./scripts/zygisk-trace.sh frida-attach com.example.target -- -l my_java_hook.js
```
Inside `my_java_hook.js`:
```js
Java.perform(() => {
  const Signer = Java.use("com.example.Signer");
  Signer.sign.implementation = function (url) {
    // 0 ms Seqlock reset -> call -> stop (zero extra exports in librunidbg_zygisk.so)
    return runidbg.withTrace(() => this.sign(url), { hook: "+0x120be0" });
  };
});
```

### Scheme B: Standalone No-Zygisk `librunidbg_agent.so` (`dlopen` from Frida)
When Zygisk is unavailable (or you want zero-reboot iteration), build or download `librunidbg_agent-*.so` (exports strictly 7 `runidbg_agent_*` C ABI functions; supports `--with-qbdi` too):
```bash
# Build standalone Android ARM64 agent (standard Unicorn or dual Unicorn+QBDI)
./scripts/build-zygisk.sh --agent
./scripts/build-zygisk.sh --agent --with-qbdi

# Push to app sandbox (auto chown/chmod/chcon apk_data_file) and spawn via Frida
./scripts/zygisk-trace.sh agent dist/librunidbg_agent-v0.7.0.so com.example.target ./local_config.json -- -l my_hook.js

# Pull and triage captured .rtrace files identically to Zygisk mode
./scripts/zygisk-trace.sh triage com.example.target ./traces_out
```
Runtime JS helpers available in Scheme B:
- `runidbg.loadAgent(soPath, configObjOrJson, optionalJniEnvPtr)` (uses `libdl.so` `dlopen`/`dlsym` directly to avoid Frida 17 `Module.load` `/data/user/0` vs `/data/data` path mismatch on Android 15, and auto-detects `JNIEnv*` when `Java.available`)
- `runidbg.hookAddr(name, targetPtr, probeOnly)` (dynamically hooks any live ARM64 address and auto-registers its module/RX range in `MemoryRouter`)
- `runidbg.scanHooks()` / `runidbg.status()` / `runidbg.withTrace(fn, opts)` / `runidbg.probe(pat)` / `runidbg.trace(pat)`
- Standard Frida `rpc.exports` (`runidbgStart`, `runidbgStop`, `runidbgReset`, `runidbgCmd`, `runidbgLoadAgent`, `runidbgHookAddr`, `runidbgScanHooks`, `runidbgStatus`, `runidbgConnectZygisk`) for Python `frida` automation.
