# GPU Bench · 显卡跑分

A repeatable OpenGL ES GPU benchmark for Gizlet OS handhelds, with the same tests on macOS, Windows and in the browser. It scores every device on one scale so handhelds, drivers and systems can be compared side by side.

Runs on: Gizlet OS handhelds (`aarch64-unknown-linux-gnu`), macOS on Apple silicon and Intel, Windows x64, and the gizlet.io player (`wasm32-unknown-emscripten`, **Play online**).

## The tests

Every test draws into a 640×480 off-screen target, whatever the screen, and never presents while timed, so the display's 60 Hz limit does not cap the result. All pictures come from integer hashes: every device draws the same frames.

| Key | Test | Workload | Measure | Weight |
| --- | --- | --- | --- | --- |
| `fillrate` | Fill rate | 8 full-screen blended texture layers | MPix/s | 20% |
| `shader_alu` | Shader ALU | 24-term procedural height field with lighting, almost no texture reads | MPix/s | 20% |
| `geom_3d` | 3D geometry | 68 instances of a 352-triangle mesh from static buffers (23,936 triangles a frame), depth test, culling | MTris/s | 20% |
| `batch_2d` | 2D batching | 3,584 dynamic vertices in 32 scissor regions through raylib's 24-buffer batch | K verts/s | 15% |
| `tex_bw` | Texture bandwidth | Two mipmapped 1024² textures, 4 trilinear samples per pixel | MTexels/s | 10% |
| `combined_scene` | Combined scene | Ground, 64 instanced rocks (16k triangles), 320 additive sparks and a HUD; plus 4 seconds at the screen's own resolution | FPS | 15% |

How a test runs:

1. **Warm-up** for 0.8 s, doubling the passes per batch until a batch takes about 0.1 s, so clocks rise and timing overhead stays small.
2. **Timed batches** for 5 s: wait for the GPU (`glFinish`; a one-pixel read in browsers, which ignore `glFinish`), draw the batch into two alternating targets, wait again. A preview frame between batches is not timed.
3. **Pixel check**: a verification pass whose pixels the CPU predicts (exact texels, blended layers, the ALU formula, quad colors, lit rock colors, sky and HUD). A test that fails it scores 0 and voids the composite.
4. **Native run** (combined scene only): frame times at the screen's own resolution and refresh rate, reported as average FPS, 1% low and 99th-percentile frame time. Not part of the score.

A test's score is `1000 × value / reference`; the composite is the weighted geometric mean of the six. The reference values are provisional estimates for an R36S V30 on Gizlet OS (`REFERENCE = "provisional-1"` in `src/score.rs`) until they are calibrated on that handheld. Ratios between devices do not depend on them, and scores are always recomputed from the raw values, so a later calibration rescales old results too. `BENCH_VERSION` changes whenever a workload changes; results from different versions are not compared.

The thermal stress test runs the combined scene off-screen for 3 minutes and charts frame rate and temperature every 5 seconds.

## Controls

| Gizlet button | Default keys | Does |
| --- | --- | --- |
| D-pad | Arrows, W A S D | Move through menus; ← → change the result in a compare slot, ↑ ↓ switch slots |
| A | Space, Enter, K | Run the selected test; compare from the result screen |
| B | Backspace, J | Back; cancel a run; quit from the menu (not in browsers) |
| Y | U | Swap the two results being compared |
| Select | O | Switch between Chinese and English |

Keys and controllers are read through [gizlet-device-input](https://github.com/gizlet/device-input), so the Launchers' and gizlet.io's controller settings apply.

## Comparing devices

Every run is saved as one JSON file:

| Where | Results |
| --- | --- |
| Gizlet OS | `$GIZLET_SAVE_DIR/results/` and a copy in `~/Gizlet GPU Bench/` in the profile's home folder. Copy other devices' files into that folder (Gizlet for macOS and Windows reach it from their TF card and handheld pages) and they appear in Compare. |
| macOS and Windows | `$GIZLET_SAVE_DIR/results/` (`./save/results/` outside a Launcher); drop other devices' files there. |
| Browser | The player's storage for this browser; only results run there. |

Compare warns when the two results differ in benchmark version, platform, OS or driver version, or when one used a software renderer, because then the gap is not only the hardware.

A result records the platform, board model (the device tree's `model` on Linux), OS and Gizlet OS version, kernel, CPU cores and top clock, GPU top clock, memory, the GL vendor, renderer and version, the screen's size and refresh rate, raw values, batch timings and temperatures. It never records serial numbers, network addresses or anything about the owner.

## Command line

The window still opens (hidden on desktops): the tests need the GPU.

```sh
gpu-bench --run-all [--seconds 5] [--no-native] [--json result.json]
gpu-bench --test geom_3d --seconds 10 --json geom.json
gpu-bench --stress 180 --json thermal.json
gpu-bench --compare a.json b.json      # prints a table, no window
gpu-bench --list                       # saved results, no window
```

The exit status is 3 when a pixel check failed. `GPU_BENCH_DEBUG=1` prints the failing pixels.

## Development

| Command | Does |
| --- | --- |
| `./scripts/dev.sh run` | Desktop build with keyboard and controllers |
| `./scripts/dev.sh test` | Unit tests: scoring, result files, input mapping, device parsing, meshes, verification maths |
| `./scripts/dev.sh package [TARGET...]` | Packages into `dist/`; the Gizlet OS package needs zig 0.17.1 and `GIZLET_RAYLIB_LIB` pointing at Runtime 1's `libraylib.so` (`bazel build --config=r36s //runtime:raylib` in gizlet/os) |
| `./scripts/dev.sh web` | Browser build into `dist/web` (Emscripten 7.0.1 on `PATH`) |
| `./scripts/dev.sh test-web` | Runs the whole benchmark in Chromium (SwiftShader) on a page of its own and inside a sandboxed player frame |
| `./scripts/dev.sh shots` | Store screenshots, cover and icon from the running app, in hidden windows |

`scripts/package.sh` and `scripts/pack.py` need Python 3.11 or newer; set `PYTHON` if `python3` is older (macOS ships 3.9). CI (`.github/workflows/store-ci.yml`) tests and packages all five targets and publishes through the Gizlet Store channels.

## License

MIT. The packages also carry the licenses of rayui and its fonts, and of gizlet-device-input.
