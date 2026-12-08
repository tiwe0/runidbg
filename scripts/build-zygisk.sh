#!/usr/bin/env bash
set -euo pipefail

# 一键交叉编译 Android ARM64:
#   - 默认模式: `librunidbg_zygisk.so` 并打包为标准 Magisk / KernelSU / APatch Zygisk 模块 Zip
#   - `--agent` 模式: 免 Zygisk 独立 `librunidbg_agent.so`（供 Frida Module.load() 注入）
# 用法:
#   ./scripts/build-zygisk.sh [--with-qbdi] [OUT_ZIP]
#   ./scripts/build-zygisk.sh --agent [--with-qbdi] [OUT_SO]
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

STAGE_DIR=""
QBDI_UNPACK_TMP=""
QBDI_STAGE_TMP=""
QBDI_TMP_TAR=""
cleanup() {
  if [ -n "$STAGE_DIR" ]; then rm -rf "$STAGE_DIR"; fi
  if [ -n "$QBDI_UNPACK_TMP" ]; then rm -rf "$QBDI_UNPACK_TMP"; fi
  if [ -n "$QBDI_STAGE_TMP" ]; then rm -rf "$QBDI_STAGE_TMP"; fi
  if [ -n "$QBDI_TMP_TAR" ]; then rm -f "$QBDI_TMP_TAR"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

WITH_QBDI="${WITH_QBDI:-0}"
AGENT_MODE="${AGENT_MODE:-0}"
RAW_OUT_PATH=""
for arg in "$@"; do
  case "$arg" in
    --with-qbdi)
      WITH_QBDI=1
      ;;
    --agent)
      AGENT_MODE=1
      ;;
    -h|--help)
      echo "Usage: $0 [--agent] [--with-qbdi] [out.zip|out.so]"
      exit 0
      ;;
    -*)
      echo "ERROR: unknown option: $arg" >&2
      echo "Usage: $0 [--agent] [--with-qbdi] [out.zip|out.so]" >&2
      exit 1
      ;;
    *)
      if [ -z "$RAW_OUT_PATH" ]; then
        RAW_OUT_PATH="$arg"
      else
        echo "ERROR: unexpected argument: $arg" >&2
        exit 1
      fi
      ;;
  esac
done

# 仅在启用 --with-qbdi 且调用方显式指定了 QBDI_DIR 时校验并解析为绝对路径，避免残留环境变量干扰标准构建
if [ "$WITH_QBDI" = "1" ] && [ -n "${QBDI_DIR:-}" ]; then
  if [ ! -d "$QBDI_DIR" ]; then
    echo "ERROR: QBDI_DIR does not exist: $QBDI_DIR" >&2
    exit 1
  fi
  QBDI_DIR="$(cd "$QBDI_DIR" && pwd)"
  export QBDI_DIR
fi

# 从 module.prop 读取默认版本号，避免发版后滞后回退
PROP_FILE="$ROOT_DIR/crates/runidbg-zygisk/module/module.prop"
DEFAULT_VER="$(grep -E '^version=' "$PROP_FILE" | head -n1 | cut -d= -f2 || echo v0.6.0)"
DEFAULT_CODE="$(grep -E '^versionCode=' "$PROP_FILE" | head -n1 | cut -d= -f2 || echo 600)"

MODULE_VERSION="${MODULE_VERSION:-$DEFAULT_VER}"
if [ -n "${MODULE_VERSION_CODE:-}" ]; then
  :
elif [[ "$MODULE_VERSION" =~ ^v?([0-9]+)\.([0-9]+)\.([0-9]+) ]]; then
  MODULE_VERSION_CODE="$((10#${BASH_REMATCH[1]} * 10000 + 10#${BASH_REMATCH[2]} * 100 + 10#${BASH_REMATCH[3]}))"
else
  MODULE_VERSION_CODE="$DEFAULT_CODE"
fi

# 先将输出路径解析为绝对路径，避免 cd "$STAGE_DIR" 后相对路径失效！
if [ -z "$RAW_OUT_PATH" ]; then
  if [ "$AGENT_MODE" = "1" ]; then
    if [ "$WITH_QBDI" = "1" ]; then
      RAW_OUT_PATH="$ROOT_DIR/dist/librunidbg_agent-qbdi-${MODULE_VERSION}.so"
    else
      RAW_OUT_PATH="$ROOT_DIR/dist/librunidbg_agent-${MODULE_VERSION}.so"
    fi
  else
    if [ "$WITH_QBDI" = "1" ]; then
      RAW_OUT_PATH="$ROOT_DIR/dist/runidbg-zygisk-qbdi-${MODULE_VERSION}.zip"
    else
      RAW_OUT_PATH="$ROOT_DIR/dist/runidbg-zygisk-${MODULE_VERSION}.zip"
    fi
  fi
fi
if [ -d "$RAW_OUT_PATH" ]; then
  echo "ERROR: output path is an existing directory: $RAW_OUT_PATH" >&2
  exit 1
fi
mkdir -p "$(dirname "$RAW_OUT_PATH")"
OUT_PATH="$(cd "$(dirname "$RAW_OUT_PATH")" && pwd)/$(basename "$RAW_OUT_PATH")"

cd "$ROOT_DIR"

API_LEVEL="${ANDROID_API_LEVEL:-29}"

detect_ndk() {
  for cand in \
    "${ANDROID_NDK_HOME:-}" \
    "${ANDROID_NDK_LATEST_HOME:-}" \
    "${ANDROID_NDK_ROOT:-}"; do
    if [ -n "$cand" ] && [ -d "$cand/toolchains/llvm/prebuilt" ]; then
      echo "$cand"
      return 0
    fi
  done
  # 通配搜索时按版本号倒序优先选择最新 NDK
  local latest=""
  for base in \
    /opt/homebrew/share/android-commandlinetools/ndk \
    "$HOME/Library/Android/sdk/ndk" \
    "$HOME/Android/Sdk/ndk"; do
    if [ -d "$base" ]; then
      local pick
      pick="$(ls -1 "$base" 2>/dev/null | sort -V | tail -n 1 || true)"
      if [ -n "$pick" ] && [ -d "$base/$pick/toolchains/llvm/prebuilt" ]; then
        latest="$base/$pick"
        break
      fi
    fi
  done
  if [ -n "$latest" ]; then
    echo "$latest"
    return 0
  fi
  return 1
}

NDK_DIR="$(detect_ndk)" || {
  echo "ERROR: Android NDK not found. Set ANDROID_NDK_HOME or install NDK via sdkmanager." >&2
  exit 1
}

HOST_TAG=""
for tag in darwin-x86_64 darwin-arm64 linux-x86_64; do
  if [ -d "$NDK_DIR/toolchains/llvm/prebuilt/$tag/bin" ]; then
    HOST_TAG="$tag"
    break
  fi
done
if [ -z "$HOST_TAG" ]; then
  echo "ERROR: Could not locate LLVM prebuilt toolchain inside $NDK_DIR" >&2
  exit 1
fi

TOOLCHAIN_ROOT="$NDK_DIR/toolchains/llvm/prebuilt/$HOST_TAG"
TOOLCHAIN_BIN="$TOOLCHAIN_ROOT/bin"
TOOLCHAIN_SYSROOT="$TOOLCHAIN_ROOT/sysroot"
CLANG_CC="$TOOLCHAIN_BIN/aarch64-linux-android${API_LEVEL}-clang"
CLANG_CXX="$TOOLCHAIN_BIN/aarch64-linux-android${API_LEVEL}-clang++"
LLVM_AR="$TOOLCHAIN_BIN/llvm-ar"
LLVM_STRIP="$TOOLCHAIN_BIN/llvm-strip"
LLVM_NM="$TOOLCHAIN_BIN/llvm-nm"
LLVM_READELF="$TOOLCHAIN_BIN/llvm-readelf"

echo "==> Using NDK: $NDK_DIR ($HOST_TAG, API $API_LEVEL)"

mkdir -p "$ROOT_DIR/target"
TOOLCHAIN_WRAPPER="$ROOT_DIR/target/android-arm64-toolchain.cmake"
cat > "$TOOLCHAIN_WRAPPER" << EOF
set(ANDROID_ABI "arm64-v8a" CACHE STRING "" FORCE)
set(ANDROID_PLATFORM "android-${API_LEVEL}" CACHE STRING "" FORCE)
include("${NDK_DIR}/build/cmake/android.toolchain.cmake")
EOF

export CC_aarch64_linux_android="$CLANG_CC"
export CXX_aarch64_linux_android="$CLANG_CXX"
export AR_aarch64_linux_android="$LLVM_AR"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG_CC"
export CMAKE_TOOLCHAIN_FILE_aarch64_linux_android="$TOOLCHAIN_WRAPPER"
export CFLAGS_aarch64_linux_android="-fPIC"
export CXXFLAGS_aarch64_linux_android="-fPIC"
export BINDGEN_EXTRA_CLANG_ARGS_aarch64_linux_android="--sysroot=$TOOLCHAIN_SYSROOT -target aarch64-linux-android${API_LEVEL}"

CARGO_FEATURES=()
if [ "$AGENT_MODE" = "1" ]; then
  CARGO_FEATURES+=(agent)
fi
if [ "$WITH_QBDI" = "1" ]; then
  QBDI_VERSION="${QBDI_VERSION:-0.12.1}"
  DEFAULT_QBDI_DIR="$ROOT_DIR/target/qbdi/aarch64-linux-android-${QBDI_VERSION}"
  LEGACY_QBDI_DIR="$ROOT_DIR/target/qbdi/aarch64-linux-android"
  if [ -z "${QBDI_DIR:-}" ]; then
    # 优先复用版本化缓存目录；若默认版本 0.12.1 存在未带版本号的本地预编译目录也自动复用
    if [ ! -f "$DEFAULT_QBDI_DIR/lib/libQBDI.a" ] || [ ! -f "$DEFAULT_QBDI_DIR/include/QBDI.h" ]; then
      if [ "$QBDI_VERSION" = "0.12.1" ] \
        && [ -f "$LEGACY_QBDI_DIR/lib/libQBDI.a" ] \
        && [ -f "$LEGACY_QBDI_DIR/include/QBDI.h" ]; then
        DEFAULT_QBDI_DIR="$LEGACY_QBDI_DIR"
      fi
    fi
    if [ ! -f "$DEFAULT_QBDI_DIR/lib/libQBDI.a" ] || [ ! -f "$DEFAULT_QBDI_DIR/include/QBDI.h" ]; then
      echo "==> Downloading prebuilt QBDI v${QBDI_VERSION} (android-AARCH64)..."
      mkdir -p "$ROOT_DIR/target/qbdi/downloads"
      QBDI_TAR="$ROOT_DIR/target/qbdi/downloads/QBDI-${QBDI_VERSION}-android-AARCH64.tar.gz"
      QBDI_TMP_TAR="${QBDI_TAR}.tmp.$$"
      QBDI_URL="https://github.com/QBDI/QBDI/releases/download/v${QBDI_VERSION}/QBDI-${QBDI_VERSION}-android-AARCH64.tar.gz"
      EXPECTED_SHA256="${QBDI_SHA256:-}"
      if [ -z "$EXPECTED_SHA256" ] && [ "$QBDI_VERSION" = "0.12.1" ]; then
        EXPECTED_SHA256="c72ee67c5939cff32f047b32012b6cbd879324c3272fa788a1b1d686b10a8e8d"
      fi
      if [ -z "$EXPECTED_SHA256" ] && [ "${QBDI_ALLOW_UNVERIFIED:-0}" != "1" ]; then
        echo "ERROR: QBDI_VERSION=${QBDI_VERSION} has no pinned SHA256; set QBDI_SHA256 (or QBDI_ALLOW_UNVERIFIED=1)" >&2
        exit 1
      fi
      curl -fsSL -o "$QBDI_TMP_TAR" "$QBDI_URL"
      if [ -n "$EXPECTED_SHA256" ]; then
        if command -v sha256sum >/dev/null 2>&1; then
          echo "${EXPECTED_SHA256}  ${QBDI_TMP_TAR}" | sha256sum -c -
        else
          echo "${EXPECTED_SHA256}  ${QBDI_TMP_TAR}" | shasum -a 256 -c -
        fi
      fi
      mv -f "$QBDI_TMP_TAR" "$QBDI_TAR"
      QBDI_TMP_TAR=""
      QBDI_UNPACK_TMP="$(mktemp -d)"
      tar -xzf "$QBDI_TAR" -C "$QBDI_UNPACK_TMP"
      QBDI_HDR="$(find "$QBDI_UNPACK_TMP" -type f -name 'QBDI.h' | head -n 1 || true)"
      QBDI_LIB="$(find "$QBDI_UNPACK_TMP" -type f -name 'libQBDI.a' | head -n 1 || true)"
      if [ -z "$QBDI_HDR" ] || [ -z "$QBDI_LIB" ]; then
        echo "ERROR: unpacked QBDI archive missing QBDI.h or libQBDI.a" >&2
        exit 1
      fi
      QBDI_STAGE_TMP="${DEFAULT_QBDI_DIR}.staging.$$"
      rm -rf "$QBDI_STAGE_TMP"
      mkdir -p "$QBDI_STAGE_TMP"
      cp -R "$(dirname "$QBDI_HDR")" "$QBDI_STAGE_TMP/include"
      cp -R "$(dirname "$QBDI_LIB")" "$QBDI_STAGE_TMP/lib"
      rm -rf "$DEFAULT_QBDI_DIR"
      mv "$QBDI_STAGE_TMP" "$DEFAULT_QBDI_DIR"
      QBDI_STAGE_TMP=""
      rm -rf "$QBDI_UNPACK_TMP"
      QBDI_UNPACK_TMP=""
    fi
    export QBDI_DIR="$DEFAULT_QBDI_DIR"
  fi
  echo "==> Enabling QBDI backend from: $QBDI_DIR"
  CARGO_FEATURES+=(qbdi)
fi

CARGO_EXTRA_ARGS=()
if [ "${#CARGO_FEATURES[@]}" -gt 0 ]; then
  FEATURES_CSV="$(IFS=,; echo "${CARGO_FEATURES[*]}")"
  CARGO_EXTRA_ARGS+=(--features "$FEATURES_CSV")
fi

cargo build \
  -p runidbg-zygisk \
  --target aarch64-linux-android \
  --release \
  ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}

TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT_DIR/target}"
SO_PATH="$TARGET_DIR/aarch64-linux-android/release/librunidbg_zygisk.so"
if [ ! -f "$SO_PATH" ]; then
  echo "ERROR: Expected built library at $SO_PATH" >&2
  exit 1
fi

STAGE_DIR="$(mktemp -d)"

if [ "$AGENT_MODE" = "1" ]; then
  TARGET_SO="$STAGE_DIR/librunidbg_agent.so"
  cp "$SO_PATH" "$TARGET_SO"
  "$LLVM_STRIP" --strip-unneeded "$TARGET_SO"

  echo "==> Verifying exported standalone Agent C ABI symbols (exact .dynsym check):"
  DEFINED_SYMS="$("$LLVM_NM" -D --defined-only "$TARGET_SO")"
  echo "$DEFINED_SYMS"
  for sym in \
    runidbg_agent_version \
    runidbg_agent_init \
    runidbg_agent_init_with_env \
    runidbg_agent_control \
    runidbg_agent_hook_addr \
    runidbg_agent_scan_hooks \
    runidbg_agent_status_json; do
    echo "$DEFINED_SYMS" | grep -Eq " T ${sym}$" || { echo "ERROR: missing ${sym}" >&2; exit 1; }
  done
  EXTRA_SYMS="$(echo "$DEFINED_SYMS" | awk '{print $3}' | grep -Ev '^runidbg_agent_(version|init|init_with_env|control|hook_addr|scan_hooks|status_json)$' || true)"
  if [ -n "$EXTRA_SYMS" ]; then
    echo "ERROR: unexpected exported symbols in agent .dynsym: $EXTRA_SYMS" >&2
    exit 1
  fi
else
  mkdir -p "$STAGE_DIR/zygisk" "$STAGE_DIR/META-INF/com/google/android"
  cp "$SO_PATH" "$STAGE_DIR/zygisk/arm64-v8a.so"
  "$LLVM_STRIP" --strip-unneeded "$STAGE_DIR/zygisk/arm64-v8a.so"

  if [[ ! "$MODULE_VERSION_CODE" =~ ^[0-9]+$ ]]; then
    echo "ERROR: MODULE_VERSION_CODE must be digits only, got: $MODULE_VERSION_CODE" >&2
    exit 1
  fi
  if [[ "$MODULE_VERSION" == *$'\n'* || "$MODULE_VERSION" == *$'\r'* ]]; then
    echo "ERROR: MODULE_VERSION must not contain newlines" >&2
    exit 1
  fi
  SAFE_VER="${MODULE_VERSION//\\/\\\\}"
  SAFE_VER="${SAFE_VER//|/\\|}"
  SAFE_VER="${SAFE_VER//&/\\&}"
  sed \
    -e "s|^version=.*|version=${SAFE_VER}|" \
    -e "s|^versionCode=.*|versionCode=${MODULE_VERSION_CODE}|" \
    "$ROOT_DIR/crates/runidbg-zygisk/module/module.prop" > "$STAGE_DIR/module.prop"
  cp "$ROOT_DIR/crates/runidbg-zygisk/module/customize.sh" "$STAGE_DIR/"
  cp "$ROOT_DIR/crates/runidbg-zygisk/module/config.example.json" "$STAGE_DIR/"

  # 标准 Magisk module_installer.sh 兼容壳（Magisk App / KernelSU / APatch / TWRP 通用）
  cat > "$STAGE_DIR/META-INF/com/google/android/update-binary" << 'EOF'
#!/sbin/sh
umask 022
ui_print() { echo "$1"; }
require_new_magisk() {
  ui_print "*******************************"
  ui_print " Please install Magisk v20.4+! "
  ui_print "*******************************"
  exit 1
}
OUTFD=$2
ZIPFILE=$3
mount /data 2>/dev/null || true
[ -f /data/adb/magisk/util_functions.sh ] || require_new_magisk
. /data/adb/magisk/util_functions.sh
[ "$MAGISK_VER_CODE" -lt 20400 ] && require_new_magisk
install_module
exit 0
EOF
  chmod +x "$STAGE_DIR/META-INF/com/google/android/update-binary"
  echo "#MAGISK" > "$STAGE_DIR/META-INF/com/google/android/updater-script"

  TARGET_SO="$STAGE_DIR/zygisk/arm64-v8a.so"

  echo "==> Verifying exported Zygisk API v4 symbols (exact .dynsym check):"
  DEFINED_SYMS="$("$LLVM_NM" -D --defined-only "$TARGET_SO")"
  echo "$DEFINED_SYMS"
  echo "$DEFINED_SYMS" | grep -Eq ' T zygisk_module_entry$' || { echo "ERROR: missing zygisk_module_entry" >&2; exit 1; }
  echo "$DEFINED_SYMS" | grep -Eq ' T zygisk_companion_entry$' || { echo "ERROR: missing zygisk_companion_entry" >&2; exit 1; }
  EXTRA_SYMS="$(echo "$DEFINED_SYMS" | awk '{print $3}' | grep -Ev '^(zygisk_module_entry|zygisk_companion_entry)$' || true)"
  if [ -n "$EXTRA_SYMS" ]; then
    echo "ERROR: unexpected exported symbols in .dynsym: $EXTRA_SYMS" >&2
    exit 1
  fi
fi

echo "==> Verifying DT_NEEDED dependencies (strict allowlist):"
"$LLVM_READELF" -d "$TARGET_SO" | grep NEEDED || true
BAD_NEEDED="$("$LLVM_READELF" -d "$TARGET_SO" | awk '/\(NEEDED\)/{print $NF}' | tr -d '[]' | grep -Ev '^(libc|libdl|liblog|libm)\.so$' || true)"
if [ -n "$BAD_NEEDED" ]; then
  echo "ERROR: unexpected DT_NEEDED libraries: $BAD_NEEDED" >&2
  exit 1
fi

echo "==> Verifying 16KB ELF PT_LOAD alignment (Android 15 16KB page compatibility):"
LOAD_LINES="$("$LLVM_READELF" -lW "$TARGET_SO" | awk '$1 == "LOAD"')"
if [ -z "$LOAD_LINES" ]; then
  echo "ERROR: no PT_LOAD segments found in $TARGET_SO!" >&2
  exit 1
fi
echo "$LOAD_LINES"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  align_hex="$(echo "$line" | awk '{print $NF}')"
  if [ "$((align_hex))" -lt 16384 ]; then
    echo "ERROR: PT_LOAD alignment $align_hex < 16384 (0x4000)!" >&2
    exit 1
  fi
done <<< "$LOAD_LINES"

if [ "$AGENT_MODE" = "1" ]; then
  cp -f "$TARGET_SO" "$OUT_PATH"
  chmod 755 "$OUT_PATH"
  echo "==> Built standalone Agent library: $OUT_PATH ($(du -h "$OUT_PATH" | awk '{print $1}'))"
else
  rm -f "$OUT_PATH"
  (cd "$STAGE_DIR" && zip -qr "$OUT_PATH" .)
  echo "==> Packaged Zygisk module: $OUT_PATH ($(du -h "$OUT_PATH" | awk '{print $1}'))"
fi
