#!/usr/bin/env bash
# scripts/web.sh: builds the browser version into dist/web with Emscripten.
# Adapted from gizlet/rayui and gizlet/hop-relay (MIT).
set -euo pipefail
command -v emcc >/dev/null || { echo "emcc is not on PATH: activate Emscripten 7.0.1 with emsdk_env.sh" >&2; exit 1; }
target=wasm32-unknown-emscripten
sysroot=$(em-config CACHE)/sysroot
# bindgen reads raylib.h for wasm: give it Emscripten's headers, not the host's.
export BINDGEN_EXTRA_CLANG_ARGS_wasm32_unknown_emscripten="--sysroot=$sysroot -isystem $sysroot/include"
# raylib-sys builds raylib with these and refuses to build without them; Rust links with emcc, which reads them too.
export EMCC_CFLAGS="-O3 -sUSE_GLFW=3 -sGL_ENABLE_GET_PROC_ADDRESS=1 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1048576"
metadata=$(cargo metadata --locked --format-version=1 --filter-platform "$target")
dir_of() {
  dirname "$("${PYTHON:-python3}" -c 'import json, sys; print(next(p["manifest_path"] for p in json.load(sys.stdin)["packages"] if p["name"] == sys.argv[1]))' "$1" <<<"$metadata")"
}
device_input=$(dir_of gizlet-device-input)
rayui=$(dir_of rayui)
cargo rustc --release --locked --target "$target" --bin gpu-bench -- \
  -C link-arg=--js-library -C "link-arg=$PWD/web/bench.js" \
  -C link-arg=--js-library -C "link-arg=$device_input/web/src/emscripten.js"
rm -rf dist/web
mkdir -p dist/web/licenses
cp "target/$target/release/gpu-bench.js" "target/$target/release/gpu_bench.wasm" dist/web/
cp web/player.js web/handheld.js web/handheld.css dist/web/
sed "s|\"/sdk/input/1.js\"|\"${GIZLET_INPUT_URL:-/sdk/input/1.js}\"|" web/index.html > dist/web/index.html
cp LICENSE dist/web/licenses/gpu-bench-MIT.txt
cp "$device_input/LICENSE" dist/web/licenses/gizlet-device-input-MIT.txt
cp "$rayui/LICENSE" dist/web/licenses/rayui-MIT.txt
cp "$rayui"/fonts/*.txt dist/web/licenses/
