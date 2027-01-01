## Multi-API GPU Benchmark & Instruction Coverage

Most handhelds cap on-screen rendering at 60 FPS whether their GPU can push 61 frames or 300. GPU Bench renders off-screen into a **4-FBO anti-cheat ring**, switches seamlessly across **GLES 2.0**, **GLES 3.0**, and **Vulkan 1.x** with **L1 / R1**, and isolates every test in its own worker process so a driver crash or GPU hang never takes down the app.

## Two Suites: Basic (6) & Full (64)

- **Basic Benchmark (6 tests)**: Fill rate, Shader ALU, 3D geometry, 2D batching, Texture bandwidth, and Combined scene (plus native-resolution FPS & 1% lows).
- **Full Coverage & Perf (16 groups, 64 tests)**: Exercises FP32 transcendentals, divergent 2×2 branching, dynamic loops, nested `inout`/struct functions, ternary & short-circuit logic, GLSL preprocessor & macro expansion, 32-bit integer/bitwise ALU, 4 KiB `std140` UBOs, 64-bone skinning, 8-unit NPOT textures, R8/RG8/SRGB8/RGBA16F formats + swizzle, explicit mipmaps/arrays/cubemaps, blend equations, two-sided stencil + scissors, discard Early-Z + screen derivatives, 4-MRT + Blit, TBDR Keep-Load, hardware instancing, 32-bit indexed primitive restart, framebuffer-fetch/subpass nonlinear blend, chained sub-rect image copies, constant-color/dual-source blending with real game fallbacks, a 12-pass engine frame-graph, framebuffer-to-texture atlas copies sampled straight back with RGB-only scissored blending, dynamic compact VBO streaming across 32 draws, a high-register-pressure bitmask ubershader, 80 simultaneously live registers, 4× MSAA resolve, hardware ETC2 + ASTC sampling, 3D / array / cube textures with shadow-map PCF, compute shaders with SSBO + image store, program pipelines, updates of single texture layers, multisample textures, indirect draws, occlusion queries and texel buffers.
- **What games do all the time**: loading textures in many formats, mipmap generation, streaming frames, pixel readback, GPU round trips, shader compilation, minified pictures, state changes, client-side vertex arrays, points and lines, screen grabs, shadow maps, HDR light, uniform streaming, compute shaders that read and write images, chains of small dispatches and transform feedback particles.
- **Every API command**: All 142 commands of OpenGL ES 2.0, 314 of ES 3.1 and 137 of Vulkan 1.0 are called and judged by what they did. The report names each one that is missing or wrong.
- **Every extension**: Each extension and optional feature that a driver offers is put to use, up to 193 on OpenGL ES and 199 on Vulkan. Only those that are seen to work count, and the report says what is wrong with the others.

Every test verifies its rendered pixels against exact CPU references and checks the 4-FBO feedback chain. Failures report exact pixel coordinates (`x, y`), crash signals (`SIGSEGV`/`SIGABRT`), or watchdog timeouts (`TIMEOUT`).

## Rank GPUs, Drivers & Devices

Press **A** after a run to see the ranking: the best run of every GPU, driver and device, side by side for the same tests. Press **Y** to make one of them the baseline, and the others show how many percent faster or slower they are. If a test failed, only the tests that both runs passed are compared. A few reference results are included, so your first run already has company. To see what another driver changes, run the benchmark once with each.

Results save as Schema v2 JSON files (also copied to **Gizlet GPU Bench** in your handheld's home folder). Copy the files of other devices into that folder and they join the ranking. There, **A** opens the comparison of two runs, and **X** shows item-by-item coverage diffs (`CRASH→PASS`, `REGRESSED`), failed pixel coordinates, and throughput percentages. Press **X** once more to see which extensions and optional features are at work with only one of the two drivers, which ones are offered but broken, and which uses of formats and wider limits only one of them has.

The **Thermal stress** test runs sustained off-screen load and charts frame rate and temperature over time.

## Tips

- Press **L1 / R1** to switch between **GLES 2.0**, **GLES 3.0**, and **Vulkan**. Unavailable APIs explain the exact reason without crashing.
- Press **X** on the Result screen to inspect pixel deltas and worker stderr diagnostics.
- Press **Select** to switch between Chinese and English.

## Credits

Built with [raylib](https://www.raylib.com/), [rayui](https://github.com/gizlet/rayui), [naga](https://github.com/gfx-rs/wgpu), and [gizlet-device-input](https://github.com/gizlet/device-input). Source: [github.com/gizlet/gpu-bench](https://github.com/gizlet/gpu-bench) (MIT).
