#!/usr/bin/env bash
# Build a real Android ARM64 Bionic dynamic-PIE binary for klm-vm on gigul2 (or any Linux x86_64 host)
# without needing SSH access from the phone.
#
# Why this script exists (verified on Redmi Note 8 Pro / MIUI / Android 11 API 30):
#   1. MIUI/Android execs every ELF through /system/bin/linker64, so static musl ET_EXEC and
#      static-PIE binaries both fail (e_type: 2 or corrupt TLS from linker64's auxv AT_PHDR).
#   2. Linking NDK's bionic libc.so as an object file (-Dbionic_libc=...) emits a proper
#      dynamically linked PIE (PT_INTERP /system/bin/linker64, DT_NEEDED libc.so) while keeping
#      Zig's own syscall runtime intact.
#   3. Patching a private copy of Zig 0.17.1's lib/std/start.zig (never touching ~/.local/zig)
#      makes tls.initStatic() read program headers from __ehdr_start instead of linker64's auxv.
#
# Environment overrides:
#   ZIG_STOCK       Stock Zig 0.17.1 dir     (default: $HOME/.local/zig)
#   ZIG_ANDROID_DIR Patched Zig copy dir     (default: $HOME/build/zig-android)
#   ANDROID_NDK     Android NDK root         (default: $HOME/build/ndk/android-ndk-r27c)
#   ANDROID_API     Bionic API level         (default: 30)
#   KLM_ANDROID_CPU Optional Zig -Dcpu=...   (default: baseline for universal ARM64 portability)
#   OUT_BIN         Output binary path       (default: <klm-vm>/zig-out-android-bionic/bin/klm-vm-android-arm64-bionic)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KLM_VM_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PATCH_FILE="$KLM_VM_DIR/patches/zig-0.17.1-android-start.patch"

ZIG_STOCK="${ZIG_STOCK:-$HOME/.local/zig}"
ZIG_ANDROID_DIR="${ZIG_ANDROID_DIR:-$HOME/build/zig-android}"
ANDROID_NDK="${ANDROID_NDK:-$HOME/build/ndk/android-ndk-r27c}"
ANDROID_API="${ANDROID_API:-30}"
KLM_ANDROID_CPU="${KLM_ANDROID_CPU:-baseline}"
OUT_DIR="$KLM_VM_DIR/zig-out-android-bionic"
OUT_BIN="${OUT_BIN:-$OUT_DIR/bin/klm-vm-android-arm64-bionic}"

NDK_PREBUILT="$ANDROID_NDK/toolchains/llvm/prebuilt/linux-x86_64"
LIBC_SO="$NDK_PREBUILT/sysroot/usr/lib/aarch64-linux-android/$ANDROID_API/libc.so"
LLVM_STRIP="$NDK_PREBUILT/bin/llvm-strip"

if [[ ! -f "$LIBC_SO" ]]; then
  echo "ERROR: Android NDK Bionic libc.so not found at: $LIBC_SO" >&2
  echo "Set ANDROID_NDK=/path/to/android-ndk-r27c (or download android-ndk-r27c-linux.zip)." >&2
  exit 1
fi

if [[ ! -x "$ZIG_ANDROID_DIR/zig" ]]; then
  if [[ ! -x "$ZIG_STOCK/zig" ]]; then
    echo "ERROR: Stock Zig 0.17.1 not found at $ZIG_STOCK/zig and $ZIG_ANDROID_DIR/zig does not exist." >&2
    exit 1
  fi
  echo "==> Bootstrapping private patched Zig copy at $ZIG_ANDROID_DIR (stock $ZIG_STOCK stays untouched)"
  mkdir -p "$(dirname "$ZIG_ANDROID_DIR")"
  cp -a "$ZIG_STOCK/." "$ZIG_ANDROID_DIR"
  patch -d "$ZIG_ANDROID_DIR" -p1 < "$PATCH_FILE"
fi

if ! grep -q "__ehdr_start" "$ZIG_ANDROID_DIR/lib/std/start.zig"; then
  echo "ERROR: $ZIG_ANDROID_DIR/lib/std/start.zig is missing the Android __ehdr_start phdr patch!" >&2
  echo "Apply: patch -d \"$ZIG_ANDROID_DIR\" -p1 < \"$PATCH_FILE\"" >&2
  exit 1
fi

echo "==> Building klm-vm for aarch64-linux-android (API $ANDROID_API, cpu=$KLM_ANDROID_CPU)"
echo "    ZIG:  $ZIG_ANDROID_DIR/zig ($("$ZIG_ANDROID_DIR/zig" version))"
echo "    LIBC: $LIBC_SO"

BUILD_ARGS=(
  build
  -Dcpu_only=true
  -Dtarget=aarch64-linux-android
  -Doptimize=ReleaseFast
  "-Dbionic_libc=$LIBC_SO"
  --prefix "$OUT_DIR"
)
if [[ -n "$KLM_ANDROID_CPU" && "$KLM_ANDROID_CPU" != "baseline" ]]; then
  BUILD_ARGS+=("-Dcpu=$KLM_ANDROID_CPU")
fi

(cd "$KLM_VM_DIR" && "$ZIG_ANDROID_DIR/zig" "${BUILD_ARGS[@]}")

RAW_BIN="$OUT_DIR/bin/klm-vm"
mkdir -p "$(dirname "$OUT_BIN")"
cp -f "$RAW_BIN" "$OUT_BIN"
if [[ -x "$LLVM_STRIP" ]]; then
  "$LLVM_STRIP" --strip-debug "$OUT_BIN"
else
  echo "WARN: $LLVM_STRIP not found; leaving debug info unstripped." >&2
fi
chmod +x "$OUT_BIN"

echo "==> Verifying ELF structure of $OUT_BIN"
file "$OUT_BIN"
READELF_OUT="$(readelf -hlSdW "$OUT_BIN")"
grep -q "Type:[[:space:]]*DYN" <<< "$READELF_OUT" || { echo "FAIL: not ET_DYN PIE" >&2; exit 1; }
grep -q "Requesting program interpreter: /system/bin/linker64" <<< "$READELF_OUT" || { echo "FAIL: missing PT_INTERP /system/bin/linker64" >&2; exit 1; }
grep -q "Flags: NOW PIE" <<< "$READELF_OUT" || { echo "FAIL: missing FLAGS_1 NOW PIE" >&2; exit 1; }
grep -E "^[[:space:]]+TLS[[:space:]].*0x40$" <<< "$READELF_OUT" >/dev/null || { echo "FAIL: PT_TLS alignment < 0x40" >&2; exit 1; }

echo "    [OK] ET_DYN PIE | PT_INTERP /system/bin/linker64 | FLAGS_1 NOW PIE | PT_TLS align 0x40"
ls -lh "$OUT_BIN"
sha256sum "$OUT_BIN"
