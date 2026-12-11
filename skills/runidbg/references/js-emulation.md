# QuickJS Offline Emulation, Hooks & `.rtape` Time-Travel Reference

Run scripts with:
```bash
runidbg-cli --log-level info run --freeze-layout probe.js -- arg1 arg2
```
Generate TypeScript declarations anytime via `runidbg-cli init-types .` (writes `runidbg.d.ts`).

---

## 1. Minimal Boot & Environment Diagnostics Template

```javascript
const emu = Emu.create({
  backend: "unicorn",            // unicorn (trace/hooks/GDB) | dynarmic | hypervisor | kvm
  packageName: "com.example.app",
  searchPaths: ["./libs"],
  device: "pixel8pro",           // pixel5 | pixel8pro | s24ultra | xiaomi14 | custom object
  realClock: false,              // deterministic clock for reproducible diffs
  timeNs: 1700000000123456789n,  // optional exact ns virtual timestamp (or timeMs / timeSecs)
  clockStepNs: 1000n,            // per-read monotonic increment in ns (0n = frozen)
  freezeLayout: true,            // isolate host allocs into [host-scratch]
});
// Runtime nanosecond clock control (synced across syscalls, HLE libc, and JNI clocks):
emu.vfs.setTimeNanos(1700000000123456789n); // or emu.vfs.setTime(1700000000)
emu.vfs.setClockStepNanos(0n);              // freeze clock for exact deterministic replay
emu.vfs.advanceTimeNanos(5_000_000n);       // fast-forward +5ms
// emu.vfs.setBootTimeNanos(...); emu.vfs.setRealtimeOffsetNanos(...); emu.vfs.timeInfo();
emu.diag.enable();
emu.setLimits({ timeoutMs: 30000, maxInstructions: 0 });

emu.jni.onUnhandled((info) => {
  console.log(`[JNI] ${info.kind} ${info.className}.${info.name}${info.sig}`);
  return 0;
});

const mod = emu.load("./libs/libtarget.so");
try {
  const ver = emu.jniOnLoad(mod);
  console.log("JNI_OnLoad =", ver ? "0x" + ver.toString(16) : null);
} catch (e) {
  console.error(emu.lastCrash()?.formatted || e);
}
console.log("RegisteredNatives:", JSON.stringify(emu.jni.registeredNatives()));
console.log("EnvDiag:", JSON.stringify(emu.diag.report(), null, 2));
```

### Patching Missing Environment Reported by `EnvDiag`
- `missingFiles`: `emu.vfs.writeFile(path, content)` or `emu.vfs.mountOverlay(guestDir, hostDir)`
- `missingProperties`: `emu.vfs.setProperty(key, val)` or `emu.vfs.setDevice(...)`
- `missingSyscalls`: `emu.hook.syscall(nr, (ctx, nr) => retVal)`
- `missingJni`: `emu.jni.hook("pkg/Class", { method(a, b) { ... } })`
- Auto-generate stub boilerplate: `console.log(emu.diag.generatePatchJs())`

### Built-in libc Data Symbols (`STT_OBJECT`), Byte-Exact `zlib`, & Registered Natives
Common libc data symbols (`environ`, `__sF`, `stdin`/`stdout`/`stderr`, `__stack_chk_guard`, `optind`, `tzname`, `__progname`, `_ctype_`) are automatically backed by valid RW memory in `HLE_DATA_BASE (0x1020_0000)` (and `getenv()` reads directly from `*environ`), while any unimplemented `STT_OBJECT` receives RW zeroed memory with a `WARN` instead of an executable trampoline. Built-in `zlib` HLE (`compress*`, `uncompress*`, `deflate*`, `inflate*`, `crc32`, `adler32`) links vendored stock C `zlib 1.4` (`-DZ_PREFIX`) with Android/Linux gzip `OS_CODE = 0x03`, matching Android `libz.so` byte-for-byte without loading an external `libz.so`. Only defer `.init_array` (`emu.load(so, { runInit: false })`) if a target expects non-zero custom contents in an unimplemented global object.

After `emu.jniOnLoad(mod)`, inspect registered JNI methods directly (including resolved `module` and `offset`):
```javascript
const mod = emu.load("./libs/libtarget.so");
emu.jniOnLoad(mod);
for (const m of emu.jni.registeredNatives()) {
  console.log(`${m.className}.${m.name}${m.sig} -> ${m.module}+0x${m.offset?.toString(16)}`);
}
```

---

## 2. JNI Objects, Arrays (`[B`/`[C`/`[I`/`[J`), Fields, Hooks & Built-in JDK Models

Never intercept raw JNIEnv vtable slots manually for normal fields, arrays, or Java callbacks—use the high-level `emu.jni` APIs directly:

```javascript
// 1. Create Java arrays & strings (both JS-created and native-created handles share the same ObjectTable)
const intArr  = emu.jni.newIntArray([10, 20, 30]);
const charArr = emu.jni.newCharArray("AB中");             // accepts string | Uint16Array | number[]
const byteArr = emu.jni.newByteArray(new Uint8Array([1, 2, 3]));
const strRef  = emu.jni.newString("hello");

// 2. Pre-populate instance fields directly in newObject (supports handles, strings, TypedArrays, numbers, booleans, BigInt)
//    Child object fields are kept alive by container reachability (cascade-reclaimed on parent free) and readable via JNI GetObjectField / Get*Field.
const inst = emu.jni.newObject("pkg/TargetObj", {
  j: intArr,                                  // [I handle -> JValue::Object
  f: "0e",                                    // string -> jstring
  c: charArr,                                 // [C handle -> jcharArray
  rawChars: new Uint16Array([0x41, 0x42]),    // TypedArray -> jcharArray ([C)
  rawBytes: new Uint8Array([0xde, 0xad]),     // TypedArray -> jbyteArray ([B)
  count: 42,                                  // coerced for GetByte/Char/Short/Int/LongField
  ratio: 1.5,                                 // coerced for GetFloat/DoubleField
  flag: true,
});
// Or set/update fields explicitly with optional JNI signature (e.g. convert JS string directly to [C):
emu.jni.setField(inst, "pin", "1234", "[C");
emu.jni.setStaticField("pkg/Config", "TABLE", "0123456789abcdef", "[C");

// 3. Call registered native instance/static methods and read native-created byte[] / char[] / int[] / long[] / String
const retRef = emu.jni.callNativeOn(inst, "pkg/TargetObj", "sign", [byteArr]);
// Equivalent: emu.jni.callNative("pkg/TargetObj", "sign", [byteArr], { this: inst })
// Or direct pointer call: emu.call(fnPtr, emu.jni.envPtr, inst, byteArr)

// Read native-created NewByteArray / NewCharArray / NewIntArray / NewLongArray / NewStringUTF handles:
const outBytes = emu.jni.getBytes(retRef);      // Uint8Array | null (also getByteArray(ref) -> number[])
const outChars = emu.jni.getChars(retRef);      // Uint16Array | null (also getCharArray(ref) -> string)
const outInts  = emu.jni.getInts(retRef);       // Int32Array | null  (also getIntArray(ref) -> number[])
const outLongs = emu.jni.getLongs(retRef);      // BigInt64Array | null
const outStr   = emu.jni.getString(retRef);     // string | null
// Debug unknown/null handles anytime:
console.log(emu.jni.describeObject(retRef));    // { ref, className: "[B", kind: "byte[]" } (or null if invalid/released)

// 4. Scoped field vs method hooks (no name collision between same-named field & method)
emu.jni.hookField("pkg/Config", { "g:[C"() { return "SECRET"; } });   // auto-converts string -> [C
emu.jni.hookMethod("pkg/TargetObj", {
  "getKey()[C"() { return "XYZ"; },                                   // ()[C auto-converts string -> [C
  "getTag()Ljava/lang/String;"() { return "v1"; },
});

// 5. Auto-load DEX/APK metadata & <clinit> static field/array constants (including [C/[B/[I tables)
// emu.loadDex("./classes.dex");  // or emu.loadApk("./app.apk");
```

### Built-in JNI Array & JDK Semantics (No Manual Stubs Needed)
- **Full primitive & 2D array support**: `New*Array`, `GetArrayLength`, `Get/Release*ArrayElements` (including `JNI_COMMIT` writeback without premature free), `Get/Set*ArrayRegion` (with `ArrayIndexOutOfBoundsException` on negative/OOB ranges), `Get/ReleasePrimitiveArrayCritical`, typed `NewObjectArray` (`[[C`, `[Ljava/lang/String;`), and `Cloneable`/`Serializable` `IsInstanceOf`/`IsAssignableFrom`.
- **Built-in JDK & Kotlin models**: `String` (`toCharArray`, `getChars`, `getBytes`, `valueOf`/`copyValueOf` including `([CII)` slicing, `new String([C)`/`([CII)`/`([B)`/`([BII)`), `StringBuilder`/`StringBuffer`, `System.arraycopy` (overlap-safe), `Arrays.copyOf`/`copyOfRange`/`equals`/`fill`, `array.clone()`, `ArrayList`/`HashMap`, `Base64`, `Random`, `Date`, `System.currentTimeMillis`/`nanoTime`, `SystemClock.*`, `Settings$Secure`, `kotlin/Lazy`, `kotlin/Pair`/`Triple`, `CollectionsKt`, `StringsKt`.
- **Troubleshooting `getBytes(ref) === null`**: check `emu.jni.describeObject(ref)` — `getBytes` reads committed `JObject::ByteArray` (`[B`) handles; `NewDirectByteBuffer` objects report `{ className: "java/nio/DirectByteBuffer", kind: "directBuffer" }` (read via `emu.mem.readBytes`), and writes through `GetByteArrayElements` only flush back on `ReleaseByteArrayElements` (`0` or `JNI_COMMIT`).

### On-Device `.rcap` Desktop Replay & What-If Re-execution
```javascript
const summary = Emu.inspectCapture("./sign_hit0.rcap");
// 1. 1:1 deterministic replay (zero Android env setup, bit-exact exit verification)
const det = Emu.loadCapture("./sign_hit0.rcap", { mode: "deterministic" });
const r0 = det.resume({ verifyExit: true });
console.log("1:1 x0 =", r0.x0Hex, "verified =", r0.verify?.matched);

// 2. What-If / Hybrid re-execution: libc/zlib -> desktop HLE, bound/new JNI handles -> desktop JniVm,
//    unmodified opaque ART handles -> recorded fallback
const emu = Emu.loadCapture("./sign_hit0.rcap", { mode: "hybrid" });
for (const payload of [new Uint8Array([1, 2, 3]), new Uint8Array([9, 8, 7, 6])]) {
  emu.resetCapture(); // <1ms in-place 4KB page & register restore
  emu.jni.bindHandle(0xb400007a90002222n, payload); // 64-bit BigInt safe!
  const res = emu.resume();
  console.log("what-if x0 =", res.x0Hex, res.stats);
}
```

---

## 3. Full Trace Capture & Offline JS Querying

```javascript
// Scope [start, end] to target module; HLE memcpy/memset/malloc/free/rand/srand are still recorded in .ext!
emu.trace.start({
  output: "./run.trace",         // writes ./run.trace + ./run.trace.ext + ./run.modules
  level: "full",                 // fast | reg_delta | full (required for .ext)
  start: mod.base,
  end: mod.base + mod.size,
  capacity: 4000000,             // default 262144; raise for large calls
  paused: false,                 // optional: toggle with emu.trace.resume()/pause() inside hooks
});

const cls = emu.jni.findClass("pkg/TargetClass");
const ret = emu.jni.withLocalFrame(() => {
  const arg = emu.jni.newString("input_payload");
  return emu.call(mod.base + 0x12340, emu.jni.envPtr, cls, 301, 0, arg);
});

const st = emu.trace.stop();
if (st.truncated) console.warn("Trace truncated! Increase capacity:", st);

// Optionally pack into a single-file compressed .rtrace archive
Trace.pack("./run.trace", "./run.rtrace", { baseAddr: mod.base, note: "cmd=301" });

// Programmatic omniscient query in JS
const tr = Trace.open("./run.rtrace");
const strs   = tr.scanStrings({ minLen: 4, onlyWrites: true, limit: 200 });
const writes = tr.findWrites(0xdeadbeefn, { width: 4 }); // lossless BigInt
const snap   = tr.reconstructMem(0x50006470, 32);        // { bytes: Uint8Array, hex, knownBytes, ... }
const pseudo = tr.taintToC({ addr: 0x50006470, len: 16, fromIdx: 1000, foldRodata: true, emitSmt2: true });
tr.close();
```

---

## 4. Fast Rust-Side Hooks, Online VM Watcher & `good64` Patching

```javascript
// 1. Lossless 64-bit register/memory watchpoint (use reg64() & val64 BigInt!)
const mh = emu.hook.mem(
  [buf, buf + 64],
  { write: true, value: 0xdeadbeefn, size: 4, pcRange: [mod.base, mod.base + mod.size], bigInt: true },
  (ctx, access, addr, size, val, val64) => {
    console.log(`pc=0x${ctx.pc.toString(16)} x8=0x${ctx.reg64("x8").toString(16)} val=0x${val64.toString(16)}`);
  }
);
if (mh.unmapped) console.warn("Target memory not mapped yet!");

// 2. Online custom-VM register-file watcher (auto-tracks stack frame relocations)
const watcher = emu.vm.watchRegfile({
  baseReg: "x25",
  count: 32,
  size: 8,
  dispatcherPc: mod.base + 0x12340,
  bcReg: "x23",                  // set bcDeref: true if [x23] stores bytecode PC
  layout: { op: [6, 6], fields: [12, 17, 22, 27] },
});
emu.call(mod.base + 0x10000);
console.log(watcher.format(100));
watcher.detach();

// 3. Built-in good64 ARM64 hot-patching & inline jump
const stub = Emu.asm("paciasp; mov x0, #0x42; autiasp; ret", 0x40001000);
const reloc = Emu.relocateAsm(stub, 0x40001000, 0x80001000);
emu.mem.patchAsm(mod.base + 0x1000, "mov x0, #1; ret");
emu.mem.inlineJump(mod.base + 0x2000, mod.base + 0x1000);
```

---

## 5. `.rtape` Cross-Backend Relay & Time-Travel Debugging

Fast-forward expensive initialization on `dynarmic` or `hypervisor`, save a checkpoint tape, then replay on `unicorn` for full tracing or reverse watchpoints:

```javascript
// Stage A: Fast-forward init on Dynarmic / Hypervisor
const fast = Emu.create({ backend: "dynarmic", packageName: "com.example.app", freezeLayout: true });
const mod = fast.load("./libs/libtarget.so");
fast.jniOnLoad(mod);
fast.saveTape("./init.rtape", "after_init");

// Stage B: Relay to Unicorn for time-travel recording
const uc = Emu.loadTape("./init.rtape", { backend: "unicorn", checkpoint: "after_init" });
uc.record.start({ keyframeInterval: 10000, captureJni: true });
uc.call(mod.base + 0x12340, ...);
uc.record.bookmark("done");
uc.record.stop("./sign_tt.rtape");

// Stage C: Offline reverse watchpoint (or attach GDB via `runidbg-cli debug --tape sign_tt.rtape`)
const tt = Emu.openTimeTravel("./sign_tt.rtape");
tt.seekBookmark("done");
const writer = tt.findPrevWrite(dstAddr, 8);
tt.close();
```

---

## 6. Multi-Core HTTP / JSON-RPC Service Mode

Expose an initialized emulator script as a multi-worker local service:
```bash
runidbg-cli serve ./worker.js --listen 127.0.0.1:8080 --workers auto --timeout-ms 30000
```
