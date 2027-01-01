#!/usr/bin/env bash
# scripts/shots.sh [SAVE_DIR]: captures the Store screenshots (1024x768), cover
# (1920x1080) and icon (1024x1024) from the running app in hidden windows.
# The result, home, ranking and compare screens show the results in SAVE_DIR
# (default ./save); store/README.md says which device made the committed ones.
set -euo pipefail
cd "$(dirname "$0")/.."
save=${1:-$PWD/save}
cargo build --locked --release
scale=1
if [[ $(uname) == Darwin ]] && system_profiler SPDisplaysDataType 2>/dev/null | grep -q Retina; then scale=2; fi
shot() { # file scene width height [env...]
  local file=$1 scene=$2 w=$3 h=$4
  shift 4
  env GIZLET_SAVE_DIR="$save" GIZLET_LANG="${SHOT_LANG:-zh-CN}" GPU_BENCH_WINDOW="$((w / scale))x$((h / scale))" \
    GPU_BENCH_SCENE="$scene" GPU_BENCH_CAPTURE="$PWD/store/$file" "$@" \
    perl -e 'alarm 240; exec @ARGV' ./target/release/gpu-bench
  echo "store/$file"
}
shot result.png result 1024 768
shot ranking.png rank 1024 768
shot run.png run 1024 768 GPU_BENCH_AT=5
shot compare.png compare 1024 768
shot features.png features 1024 768
shot home.png home 1024 768
shot stress.png stress 1024 768
shot cover.png cover 1920 1080
shot icon.png icon 1024 1024
