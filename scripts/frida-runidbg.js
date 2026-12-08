"use strict";

/**
 * runidbg <-> Frida 统一联动胶水脚本（兼容 Frida 16 & 17，支持方案 A 与方案 B 双模式）：
 *
 * - 方案 A（Zygisk + Frida 零导出隐蔽联动）：
 *     通过 `<app_cache>/runidbg/ctrl.shm`（4KB MAP_SHARED Seqlock 页）与已注入的 `runidbg-zygisk`
 *     零延迟通信（~1ns 原子读，无需向 `librunidbg_zygisk.so` 导出任何额外符号）：
 *       globalThis.runidbg.start();
 *       globalThis.runidbg.withTrace(() => this.sign(url));
 *       globalThis.runidbg.probe("*");
 *       globalThis.runidbg.trace("+0x120be0");
 *
 * - 方案 B（免 Zygisk 独立 `librunidbg_agent.so` 动态加载模式）：
 *     直接通过 `Module.load()` 加载 `librunidbg_agent.so`（不依赖 Zygisk / 无需重启手机）：
 *       globalThis.runidbg.loadAgent("/data/user/0/<pkg>/cache/runidbg/librunidbg_agent.so", {
 *         target_libs: ["libtarget.so"],
 *         hooks: ["libtarget.so+0x120be0"],
 *         trace_level: "full",
 *         start_paused: true
 *       });
 *       globalThis.runidbg.withTrace(() => this.sign(url));
 *
 * 约定：Frida 负责 spawn/attach、Java/ART 层 Hook、SSL Pinning/反调试绕过与精准触发；
 *      Native 目标函数的指令/访存 Trace 交给 runidbg，请勿用 Interceptor.attach 同时 Hook 同一 Native 地址。
 */
(function () {
  const SHM_MAGIC = 0x4d485352; // "RSHM" little-endian
  const SHM_VERSION = 1;
  const SHM_PAGE_SIZE = 4096;
  const SHM_MAX_CMD_LEN = 236;
  const MAP_FAILED = ptr(0).sub(1);

  function findExportIn(modName, symName) {
    try {
      const m = Process.findModuleByName(modName);
      if (m) {
        const p = m.findExportByName(symName);
        if (p) return p;
      }
    } catch (_) {}
    if (typeof Module.findGlobalExportByName === "function") {
      return Module.findGlobalExportByName(symName);
    }
    return Module.findExportByName(null, symName);
  }

  function findLibcExport(name) {
    return findExportIn("libc.so", name);
  }

  let _libc = null;
  function libc() {
    if (_libc) return _libc;
    const openPtr = findLibcExport("open");
    const closePtr = findLibcExport("close");
    const readPtr = findLibcExport("read");
    const ftruncatePtr = findLibcExport("ftruncate");
    const mmapPtr = findLibcExport("mmap");
    const munmapPtr = findLibcExport("munmap");
    const mkdirPtr = findLibcExport("mkdir");
    const getuidPtr = findLibcExport("getuid");
    const getpidPtr = findLibcExport("getpid");
    const mutexInitPtr = findLibcExport("pthread_mutex_init");
    const mutexLockPtr = findLibcExport("pthread_mutex_lock");
    const mutexUnlockPtr = findLibcExport("pthread_mutex_unlock");

    let barrierMutex = null;
    const lockFn = mutexLockPtr ? new NativeFunction(mutexLockPtr, "int", ["pointer"]) : null;
    const unlockFn = mutexUnlockPtr ? new NativeFunction(mutexUnlockPtr, "int", ["pointer"]) : null;
    if (mutexInitPtr && lockFn && unlockFn) {
      try {
        const initFn = new NativeFunction(mutexInitPtr, "int", ["pointer", "pointer"]);
        const mem = Memory.alloc(64);
        if (initFn(mem, ptr(0)) === 0) {
          barrierMutex = mem;
        }
      } catch (_) {
        barrierMutex = null;
      }
    }

    _libc = {
      // 显式声明变参 "..." 以严格遵守 ARM64 / SysV x86_64 变参 ABI（兼容 Frida 16 & 17）
      open: openPtr ? new NativeFunction(openPtr, "int", ["pointer", "int", "...", "int"]) : null,
      close: closePtr ? new NativeFunction(closePtr, "int", ["int"]) : null,
      read: readPtr ? new NativeFunction(readPtr, "long", ["int", "pointer", "ulong"]) : null,
      ftruncate: ftruncatePtr ? new NativeFunction(ftruncatePtr, "int", ["int", "long"]) : null,
      mmap: mmapPtr
        ? new NativeFunction(mmapPtr, "pointer", ["pointer", "ulong", "int", "int", "int", "long"])
        : null,
      munmap: munmapPtr ? new NativeFunction(munmapPtr, "int", ["pointer", "ulong"]) : null,
      mkdir: mkdirPtr ? new NativeFunction(mkdirPtr, "int", ["pointer", "int"]) : null,
      getuid: getuidPtr ? new NativeFunction(getuidPtr, "uint", []) : null,
      getpid: getpidPtr ? new NativeFunction(getpidPtr, "int", []) : null,
      // 借用私有 pthread_mutex lock/unlock 提供 ARM64 完整 Acquire/Release 内存屏障（~10ns，零 W^X 依赖）
      memoryBarrier() {
        if (barrierMutex && lockFn && unlockFn) {
          lockFn(barrierMutex);
          unlockFn(barrierMutex);
        }
      },
    };
    return _libc;
  }

  function currentUserId() {
    const c = libc();
    if (!c.getuid) return 0;
    try {
      return Math.floor(Number(c.getuid()) / 100000);
    } catch (_) {
      return 0;
    }
  }

  function currentPid() {
    const c = libc();
    if (!c.getpid) return 0;
    try {
      return Number(c.getpid()) >>> 0;
    } catch (_) {
      return 0;
    }
  }

  function detectPackageName() {
    try {
      const c = libc();
      if (!c.open || !c.read || !c.close) return null;
      const O_CLOEXEC = 0x80000;
      const fd = c.open(Memory.allocUtf8String("/proc/self/cmdline"), O_CLOEXEC, 0);
      if (fd < 0) return null;
      const buf = Memory.alloc(256);
      const n = Number(c.read(fd, buf, 255));
      c.close(fd);
      if (n <= 0) return null;
      buf.add(n).writeU8(0);
      const raw = buf.readUtf8String() || "";
      const pkg = raw.split(":")[0].trim();
      // 拒绝 frida -f 极早期尚未 setArgV0 时的 `<pre-initialized>` / `zygote64` 等占位名
      if (
        !pkg ||
        pkg.startsWith("<") ||
        pkg.startsWith("/") ||
        pkg === "zygote" ||
        pkg === "zygote64" ||
        pkg === "app_process" ||
        pkg === "app_process64"
      ) {
        return null;
      }
      return pkg;
    } catch (_) {
      return null;
    }
  }

  function encodeUtf8Strict(str) {
    const tmp = Memory.allocUtf8String(String(str));
    const out = [];
    for (let i = 0; i <= SHM_MAX_CMD_LEN; i++) {
      const b = tmp.add(i).readU8();
      if (b === 0) break;
      if (i === SHM_MAX_CMD_LEN) {
        throw new Error(
          "runidbg: 控制指令超出 ctrl.shm 单次上限 (" + SHM_MAX_CMD_LEN + " 字节)，请拆分为多次 cmd() 调用"
        );
      }
      out.push(b);
    }
    return out;
  }

  function mkdirParentForPkg(pkg) {
    const c = libc();
    const userId = currentUserId();
    const base = "/data/user/" + userId + "/" + pkg;
    const cacheDir = base + "/cache/runidbg";
    if (c.mkdir) {
      c.mkdir(Memory.allocUtf8String(base + "/cache"), 0o700);
      c.mkdir(Memory.allocUtf8String(cacheDir), 0o700);
    }
    return cacheDir + "/ctrl.shm";
  }

  const state = {
    mode: "zygisk", // "zygisk" | "agent"
    shmPath: null,
    shmPtr: null,
    agentMod: null,
    agentApi: null,
  };

  function mapShmAtPath(path) {
    const c = libc();
    if (!c.open || !c.mmap || !c.close || !c.ftruncate) {
      throw new Error("runidbg: 无法解析 libc open/mmap/ftruncate/close");
    }
    const O_RDWR = 2;
    const O_CREAT = 0x40;
    const O_CLOEXEC = 0x80000;
    const O_NOFOLLOW = Process.arch === "arm64" ? 0x8000 : 0x20000;
    const fd = c.open(Memory.allocUtf8String(path), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600);
    if (fd < 0) {
      throw new Error("runidbg: 打开共享内存控制页失败: " + path);
    }
    if (c.ftruncate(fd, SHM_PAGE_SIZE) !== 0) {
      c.close(fd);
      throw new Error("runidbg: ftruncate 共享内存控制页失败: " + path);
    }
    const PROT_RW = 3;
    const MAP_SHARED = 1;
    const mapped = c.mmap(ptr(0), SHM_PAGE_SIZE, PROT_RW, MAP_SHARED, fd, 0);
    c.close(fd);
    if (mapped.isNull() || mapped.equals(MAP_FAILED)) {
      throw new Error("runidbg: mmap 共享内存控制页失败: " + path);
    }
    const myPid = currentPid();
    const curMagic = mapped.readU32();
    const curVer = mapped.add(4).readU32();
    const curOwner = mapped.add(256).readU32();
    if (
      curMagic !== SHM_MAGIC ||
      curVer !== SHM_VERSION ||
      (curOwner !== 0 && myPid !== 0 && curOwner !== myPid)
    ) {
      mapped.add(16).writeU32(0);
      mapped.add(8).writeU64(uint64(0));
      mapped.add(256).writeU32(myPid);
      mapped.add(4).writeU32(SHM_VERSION);
      c.memoryBarrier();
      mapped.writeU32(SHM_MAGIC);
      c.memoryBarrier();
    } else if (curOwner === 0 && myPid !== 0) {
      mapped.add(256).writeU32(myPid);
    }
    return mapped;
  }

  function ensureShmMapped(explicitPath) {
    if (!explicitPath && state.shmPtr && !state.shmPtr.isNull()) {
      return state.shmPtr;
    }
    let path = explicitPath || state.shmPath;
    if (!path) {
      const pkg = detectPackageName();
      if (!pkg) {
        throw new Error("runidbg: 无法自动识别包名（可能处于早期 spawn 阶段），请显式调用 runidbg.connectZygisk(pkgOrShmPath)");
      }
      path = mkdirParentForPkg(pkg);
    }
    const mapped = mapShmAtPath(path);
    const prev = state.shmPtr;
    state.shmPath = path;
    state.shmPtr = mapped;
    if (prev && !prev.isNull() && !prev.equals(mapped)) {
      const c = libc();
      if (c.munmap) {
        try {
          c.munmap(prev, SHM_PAGE_SIZE);
        } catch (_) {}
      }
    }
    return mapped;
  }

  function writeShmCommand(directive) {
    const mapped = ensureShmMapped(null);
    const bytes = encodeUtf8Strict(directive);
    const c = libc();
    let cur = mapped.add(8).readU64();
    if (!cur.and(1).equals(0)) {
      cur = cur.add(1);
    }
    const writing = cur.add(1);
    // Seqlock: odd -> barrier -> payload & len -> barrier -> even
    mapped.add(8).writeU64(writing);
    c.memoryBarrier();
    if (bytes.length > 0) {
      mapped.add(20).writeByteArray(bytes);
    }
    mapped.add(16).writeU32(bytes.length);
    c.memoryBarrier();
    mapped.add(8).writeU64(writing.add(1));
    c.memoryBarrier();
    return true;
  }

  function loadSharedLibrary(soPath) {
    // 若当前进程已加载同名库（例如重复 agent-attach），直接复用已有模块，杜绝双实例 GLOBAL_RUNTIME 与 GOT 竞态！
    try {
      const baseName = String(soPath).split("/").pop();
      if (baseName) {
        const existing = Process.findModuleByName(baseName);
        if (existing) {
          return {
            handle: existing.base,
            findExport(name) {
              return existing.findExportByName(name);
            },
          };
        }
      }
    } catch (_) {}
    // 优先直接走 libdl.so dlopen(RTLD_NOW) + dlsym(handle, sym)：
    // 规避 Frida 17 在 Android 15 上因 `/data/user/0/...` -> `/data/data/...` 路径规范化导致 `Module.load()` 空指针崩溃！
    const dlopenPtr = findExportIn("libdl.so", "dlopen");
    const dlsymPtr = findExportIn("libdl.so", "dlsym");
    const dlerrorPtr = findExportIn("libdl.so", "dlerror");
    if (dlopenPtr && dlsymPtr) {
      const dlopen = new NativeFunction(dlopenPtr, "pointer", ["pointer", "int"]);
      const dlsym = new NativeFunction(dlsymPtr, "pointer", ["pointer", "pointer"]);
      const dlerror = dlerrorPtr ? new NativeFunction(dlerrorPtr, "pointer", []) : null;
      const RTLD_NOW = 2;
      const handle = dlopen(Memory.allocUtf8String(soPath), RTLD_NOW);
      if (handle.isNull()) {
        const errPtr = dlerror ? dlerror() : ptr(0);
        const errMsg = errPtr && !errPtr.isNull() ? errPtr.readUtf8String() : "unknown dlopen error";
        throw new Error("dlopen(" + soPath + ") 失败: " + errMsg);
      }
      return {
        handle: handle,
        findExport(name) {
          const p = dlsym(handle, Memory.allocUtf8String(name));
          return p && !p.isNull() ? p : null;
        },
      };
    }
    const mod = Module.load(soPath);
    return {
      handle: mod.base,
      findExport(name) {
        return mod.findExportByName(name);
      },
    };
  }

  function bindAgentApi(lib) {
    function req(name, ret, args) {
      const p = lib.findExport(name);
      if (!p) throw new Error("runidbg_agent 缺少导出符号: " + name);
      return new NativeFunction(p, ret, args);
    }
    return {
      version: req("runidbg_agent_version", "pointer", []),
      init: req("runidbg_agent_init", "int", ["pointer"]),
      initWithEnv: req("runidbg_agent_init_with_env", "int", ["pointer", "pointer"]),
      control: req("runidbg_agent_control", "int", ["pointer"]),
      hookAddr: req("runidbg_agent_hook_addr", "int", ["pointer", "uint64", "int"]),
      scanHooks: req("runidbg_agent_scan_hooks", "int", []),
      statusJson: req("runidbg_agent_status_json", "long", ["pointer", "ulong"]),
    };
  }

  function tryInitWithCurrentJavaEnv(api, cfgBuf) {
    if (typeof Java === "undefined" || !Java || !Java.available) {
      return null;
    }
    let result = null;
    try {
      Java.performNow(function () {
        const env = Java.vm && typeof Java.vm.tryGetEnv === "function" ? Java.vm.tryGetEnv() : null;
        if (env && env.handle && !env.handle.isNull()) {
          result = api.initWithEnv(cfgBuf, env.handle);
        }
      });
    } catch (_) {
      return null;
    }
    return result;
  }

  const runidbg = {
    /** 显式连接 Zygisk 模式的 0ms 共享内存控制页（传包名或完整 ctrl.shm 路径） */
    connectZygisk(pkgOrPath) {
      let targetPath = null;
      if (pkgOrPath && String(pkgOrPath).indexOf("/") >= 0) {
        targetPath = String(pkgOrPath);
      } else if (pkgOrPath) {
        targetPath = mkdirParentForPkg(String(pkgOrPath));
      }
      // 先成功映射再切换 state.mode，失败时不破坏当前活跃会话
      ensureShmMapped(targetPath);
      state.mode = "zygisk";
      console.log("[runidbg] connected Zygisk ctrl.shm -> " + state.shmPath);
      return this;
    },

    /** 方案 B：免 Zygisk 直接加载独立 librunidbg_agent.so（优先 libdl dlopen/dlsym，兼容 Android 15 + Frida 16/17） */
    loadAgent(soPath, configObjOrJson, jniEnvPtr) {
      const lib = loadSharedLibrary(String(soPath));
      const api = bindAgentApi(lib);
      const cfgStr =
        typeof configObjOrJson === "string"
          ? configObjOrJson
          : JSON.stringify(configObjOrJson || {});
      const cfgBuf = Memory.allocUtf8String(cfgStr);
      let rc;
      if (jniEnvPtr) {
        rc = api.initWithEnv(cfgBuf, ptr(jniEnvPtr));
      } else {
        const javaRc = tryInitWithCurrentJavaEnv(api, cfgBuf);
        rc = javaRc !== null ? javaRc : api.init(cfgBuf);
      }
      if (rc !== 0) {
        throw new Error("runidbg_agent_init 失败，返回码=" + rc);
      }
      state.mode = "agent";
      state.agentMod = lib;
      state.agentApi = api;
      const ver = api.version().readUtf8String();
      console.log("[runidbg] loaded standalone agent v" + ver + " from " + soPath);
      return this;
    },

    /** 发送原始控制指令（支持多行，如 "probe *\ntrace +0x120be0\nstart"） */
    cmd(directive) {
      const text = String(directive || "").trim();
      if (!text) return false;
      if (state.mode === "agent" && state.agentApi) {
        const rc = state.agentApi.control(Memory.allocUtf8String(text));
        if (rc !== 0) {
          throw new Error("runidbg_agent_control 失败，rc=" + rc);
        }
        return true;
      }
      return writeShmCommand(text);
    },

    start() {
      return this.cmd("start");
    },
    stop() {
      return this.cmd("stop");
    },
    reset() {
      return this.cmd("reset");
    },
    probe(pattern) {
      return this.cmd("probe " + (pattern || "*"));
    },
    trace(pattern) {
      return this.cmd("trace " + (pattern || "*"));
    },
    enable(pattern) {
      return this.cmd("enable " + (pattern || "*"));
    },
    disable(pattern) {
      return this.cmd("disable " + (pattern || "*"));
    },

    /**
     * 精准包裹单次调用录制（同时支持同步与 async/Promise 函数）：进入前立即开启，返回/结束后立即暂停。
     * 示例: runidbg.withTrace(() => this.sign(url), { hook: "+0x120be0" })
     */
    withTrace(fn, opts) {
      const o = opts || {};
      const lines = [];
      if (o.hook) {
        lines.push("trace " + o.hook);
      }
      lines.push(o.reset === false ? "start" : "reset");
      this.cmd(lines.join("\n"));
      const self = this;
      const safeStop = function () {
        try {
          self.cmd("stop");
        } catch (stopErr) {
          console.error("[runidbg] withTrace stop failed:", stopErr);
        }
      };
      let isAsync = false;
      try {
        const res = fn();
        if (res && typeof res.then === "function") {
          isAsync = true;
          return res.then(
            function (val) {
              safeStop();
              return val;
            },
            function (err) {
              safeStop();
              throw err;
            }
          );
        }
        return res;
      } finally {
        if (!isAsync) {
          safeStop();
        }
      }
    },

    /** 方案 B 专属：运行期直接按绝对地址安装 Inline Hook（无需预先写进 config.json） */
    hookAddr(name, targetAddr, probeOnly) {
      if (state.mode !== "agent" || !state.agentApi) {
        throw new Error("hookAddr() 仅在独立 Agent 模式（runidbg.loadAgent）下可用");
      }
      const rc = state.agentApi.hookAddr(
        Memory.allocUtf8String(String(name)),
        uint64(targetAddr.toString()),
        probeOnly ? 1 : 0
      );
      if (rc !== 0) {
        throw new Error("runidbg_agent_hook_addr 失败，rc=" + rc);
      }
      return true;
    },

    /** 方案 B 专属：重新扫描 /proc/self/maps 并挂载延迟加载的目标库 Hook */
    scanHooks() {
      if (state.mode !== "agent" || !state.agentApi) {
        throw new Error("scanHooks() 仅在独立 Agent 模式（runidbg.loadAgent）下可用");
      }
      return state.agentApi.scanHooks();
    },

    /** 查询当前状态（自动处理大 JSON 动态扩容） */
    status() {
      if (state.mode === "agent" && state.agentApi) {
        let cap = 4096;
        let buf = Memory.alloc(cap);
        let n = Number(state.agentApi.statusJson(buf, cap));
        if (n < 0) {
          const need = Number(state.agentApi.statusJson(ptr(0), 0));
          if (need > 0) {
            cap = need + 1;
            buf = Memory.alloc(cap);
            n = Number(state.agentApi.statusJson(buf, cap));
          }
        }
        if (n > 0) {
          return JSON.parse(buf.readUtf8String(n));
        }
        return { mode: "agent" };
      }
      return {
        mode: "zygisk",
        shmPath: state.shmPath,
        connected: Boolean(state.shmPtr && !state.shmPtr.isNull()),
      };
    },
  };

  globalThis.runidbg = runidbg;

  // 若通过脚本环境变量/配置文件预置了免 Zygisk Agent 自动加载参数（由 `zygisk-trace.sh agent` 注入），自动引导加载
  if (typeof globalThis.__RUNIDBG_AGENT_BOOTSTRAP__ === "object" && globalThis.__RUNIDBG_AGENT_BOOTSTRAP__) {
    const boot = globalThis.__RUNIDBG_AGENT_BOOTSTRAP__;
    try {
      runidbg.loadAgent(boot.soPath, boot.configJson || boot.config || {}, boot.jniEnv || null);
    } catch (e) {
      console.error("[runidbg] auto loadAgent failed:", e);
    }
  } else {
    console.log(
      "[runidbg] Frida bridge loaded. Use runidbg.start() / runidbg.stop() / runidbg.withTrace(fn) (Zygisk 0ms shm) or runidbg.loadAgent(soPath, cfg) (standalone)."
    );
  }

  // 同时暴露标准 Frida RPC 接口，便于 Python frida 脚本远程控制
  if (typeof rpc !== "undefined" && rpc) {
    rpc.exports = Object.assign(rpc.exports || {}, {
      runidbgConnectZygisk: function (pkgOrPath) {
        runidbg.connectZygisk(pkgOrPath);
        return true;
      },
      runidbgCmd: function (d) {
        return runidbg.cmd(d);
      },
      runidbgStart: function () {
        return runidbg.start();
      },
      runidbgStop: function () {
        return runidbg.stop();
      },
      runidbgReset: function () {
        return runidbg.reset();
      },
      runidbgProbe: function (pat) {
        return runidbg.probe(pat);
      },
      runidbgTrace: function (pat) {
        return runidbg.trace(pat);
      },
      runidbgLoadAgent: function (soPath, cfgJson, jniEnvPtr) {
        runidbg.loadAgent(soPath, cfgJson, jniEnvPtr || null);
        return true;
      },
      runidbgHookAddr: function (name, addr, probeOnly) {
        return runidbg.hookAddr(name, addr, Boolean(probeOnly));
      },
      runidbgScanHooks: function () {
        return runidbg.scanHooks();
      },
      runidbgStatus: function () {
        return runidbg.status();
      },
    });
  }
})();
