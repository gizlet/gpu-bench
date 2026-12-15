#!/usr/bin/env bash
# The project's commands; README.md describes each. Adapted from gizlet/hop-relay (MIT).
set -euo pipefail
cd "$(dirname "$0")/.."
command=${1:-run}
if (($#)); then shift; fi
case "$command" in
  run) exec cargo run --locked --release -- "$@" ;;
  test) exec cargo test --locked "$@" ;;
  build) exec cargo build --locked --release "$@" ;;
  package)
    if (($# == 0)); then set -- aarch64-unknown-linux-gnu; fi
    for target in "$@"; do
      ./scripts/package.sh "$PWD/dist/$target" "$target"
    done ;;
  web) exec bash scripts/web.sh ;;
  test-web)
    # gizlet-input as Cargo.lock pins gizlet-device-input: the page loads it from /sdk/input/.
    if [[ -z ${GIZLET_INPUT_SDK:-} ]]; then
      manifest=$(cargo metadata --locked --format-version=1 --filter-platform wasm32-unknown-emscripten | "${PYTHON:-python3}" -c \
        'import json, sys; print(next(p["manifest_path"] for p in json.load(sys.stdin)["packages"] if p["name"] == "gizlet-device-input"))')
      export GIZLET_INPUT_SDK="$(dirname "$manifest")/web/src"
    fi
    node web/playtest.mjs "$@"
    exec node web/playtest-hosted.mjs ;;
  shots) exec bash scripts/shots.sh "$@" ;;
  *) echo "Unknown command: $command (run, test, build, package [TARGET...], web, test-web, shots)" >&2; exit 2 ;;
esac
