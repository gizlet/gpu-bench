#!/bin/sh
# scripts/package.sh [OUT] [TARGET]: builds GPU Bench for TARGET and packs its .gzl.
# Adapted from gizlet/hop-relay and gizlet/overeaten (MIT).
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$root/dist/gpu-bench}
target=${2:-aarch64-unknown-linux-gnu}
python=${PYTHON:-python3}
cd "$root"
version=$("$python" -c 'import tomllib; print(tomllib.load(open("gizlet.toml", "rb"))["version"])')
export GIZLET_APP_VERSION="$version"

if [ "$target" = wasm32-unknown-emscripten ]; then
  bash scripts/web.sh
  rm -rf "$out"
  mkdir -p "$out"
  cp -R dist/web/. "$out/"
  "$python" scripts/pack.py "$out" "$target"
  exit 0
fi

if [ "$target" = aarch64-unknown-linux-gnu ]; then
  : "${GIZLET_RAYLIB_LIB:?set GIZLET_RAYLIB_LIB to the folder holding runtime 1 libraylib.so}"
  [ -f "$GIZLET_RAYLIB_LIB/libraylib.so" ] || { echo "no libraylib.so in $GIZLET_RAYLIB_LIB" >&2; exit 1; }
  zig_lib=$(zig env | sed -n -e 's/.*\.lib_dir = "\(.*\)".*/\1/p' -e 's/.*"lib_dir": *"\([^"]*\)".*/\1/p')
  inc=$zig_lib/libc/include
  [ -d "$inc/generic-glibc" ] || { echo "zig's glibc headers are missing under $inc" >&2; exit 1; }
  export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$root/scripts/zig-cc"
  export CC_aarch64_unknown_linux_gnu="$root/scripts/zig-cc"
  export BINDGEN_EXTRA_CLANG_ARGS_aarch64_unknown_linux_gnu="-isystem $inc/aarch64-linux-gnu -isystem $inc/generic-glibc -isystem $inc/any-linux-any"
  cargo build --release --locked --target "$target" --features gizlet-os
else
  cargo build --release --locked --target "$target"
fi

rm -rf "$out"
mkdir -p "$out/bin" "$out/licenses"
binary=gpu-bench
[ "$target" != x86_64-pc-windows-msvc ] || binary=gpu-bench.exe
cp "target/$target/release/$binary" "$out/bin/$binary"
cp LICENSE "$out/licenses/gpu-bench-MIT.txt"
"$python" scripts/pack.py "$out" "$target"
