# GPU Bench (`io.gizlet.gpu-bench`) — Agent Guide

- One Rust + raylib 6.0 binary for Gizlet OS (`gizlet-os` feature, Runtime 1's `libraylib.so.600`, OpenGL ES 3.0), desktop (OpenGL 3.3) and the browser (WebGL 1). Shaders get a header per dialect from `src/gl.rs`; keep bodies on the `ATTR`/`VARY`/`TEX`/`FRAG` macros and GLSL ES 1.00 features.
- `src/work.rs` holds the six workloads and their verification passes; `src/bench.rs` the timing engine. Timed work never presents: batches of passes between two GPU waits. Do not draw into an off-screen target inside `BeginDrawing`.
- Any change to a workload's drawing, size or count changes the measure: bump `BENCH_VERSION` in `src/score.rs`. Calibrating the reference values changes `REFERENCE`, not `BENCH_VERSION`.
- Each verification pass must stay predictable on the CPU (exact texel centers, opaque colors, `Lit` checks for shaded surfaces). Run `GPU_BENCH_DEBUG=1 ./target/release/gpu-bench --run-all --seconds 1` after touching a workload, and `./scripts/dev.sh test-web` for WebGL.
- Keep `src/score.rs`, `src/result.rs`, `src/device.rs` parsing and the CPU side of `src/work.rs` free of window state so `./scripts/dev.sh test` runs headless.
- Never record serial numbers, MAC or IP addresses, SSIDs or user names in results.
- Desktop test runs must not open visible windows: command-line runs and captures use hidden windows.
- Keep `gizlet.toml` and `Cargo.toml` versions aligned; pushing to `main` publishes a dev release, pushing tag `vX.Y.Z` publishes the stable release via `.github/workflows/store-ci.yml`.
