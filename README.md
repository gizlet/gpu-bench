# GPU Bench · 显卡跑分

A deterministic, crash-isolated multi-API (**GLES 2.0**, **GLES 3.0**, **Vulkan 1.0**) GPU benchmark and instruction-coverage suite for Gizlet OS handhelds, Linux, macOS, Windows and the browser. It scores hardware GPUs on one unified scale and surfaces exact pixel mismatches, shader compiler bugs, driver crashes (`SIGSEGV`/`SIGABRT`) and GPU hangs (`TIMEOUT`). A ranking puts the results of different GPUs, drivers and handhelds in order, and any two of them (e.g. Mesa Panfrost/PanVK and a custom driver) can be compared side by side.

Runs on: Gizlet OS handhelds (`aarch64-unknown-linux-gnu`), macOS (Apple Silicon & Intel), Windows x64, and the gizlet.io player (`wasm32-unknown-emscripten`, **Play online**).

## Graphics APIs & Hardware-Only Policy

Press **L1 / R1** in the UI (or pass `--api gles2|gles3|vulkan|all`) to switch APIs:

| API | Linux / Gizlet OS | macOS / Windows | Browser (Web) |
| --- | --- | --- | --- |
| **GLES 2.0** | Headless EGL (`EGL_PLATFORM_SURFACELESS_MESA` → GBM render node → default), GLSL ES 1.00 | Hidden OpenGL 3.3 Core emulating ES 2.0 | WebGL 1 in-page |
| **GLES 3.0** | Headless EGL + `GLES3`, GLSL ES 3.00 | Hidden OpenGL 3.3 Core emulating ES 3.0 | `UNAVAILABLE` |
| **Vulkan 1.0** | Runtime `dlopen("libvulkan.so.1")` (zero link-time `-lvulkan`), target Vulkan 1.0 / embedded SPIR-V 1.0 (requires Vulkan 1.0.0+ driver) | Runtime `dlopen` (`libvulkan.1.dylib` / `vulkan-1.dll`) when loader & hardware GPU exist | `UNAVAILABLE` |

- **Zero link-time Vulkan dependency & crash isolation**: `libvulkan.so.1` is loaded only at runtime inside an isolated probe/worker child process. If the loader is missing, `vkCreateInstance` fails, or an ICD crashes/hangs, Vulkan cleanly reports `UNAVAILABLE` with the exact `VkResult`/signal while GLES 2.0 and GLES 3.0 continue working normally.
- **Hardware-only by default**: Software rasterizers (`llvmpipe`, `Lavapipe`, `softpipe`, `swrast`, `SwiftShader`, `VK_PHYSICAL_DEVICE_TYPE_CPU`) are rejected by default so CPU fallbacks never masquerade as GPU scores. Pass `--allow-software` explicitly for headless CI smoke tests.
- **In the browser** all 41 GLES 2.0 tests run in the page, one batch per animation frame. WebGL 1 forbids a few things that the GLES 2.0 drivers of devices allow, so some tests go another way to the same pixels. The fragment shaders of `mem_ubo_std140` and `fbo_keep_load` search for their array entries with loops, because WebGL 1 takes only constants and loop counters as an index there. That is more work per pixel than the direct access in the app. `rop_stencil_scissor` gives both faces one reference value and different operations, and `client_arrays` puts its vertices into buffers.

## Suites: Basic (6) & Full (16 Groups / 64 Tests)

Every timed test renders into a **4-FBO ring** (`640×480` off-screen) with an in-pass `8×8` feedback chain stamp sampling 3 pseudo-random pixels from the previous ring slot plus a batch-end pixel readback fence. Skipping passes, stalling the pipeline, or ignoring `glFinish` breaks the chain and fails the test. After timing, a clean probe pass checks deterministic CPU-predicted pixels (failing pixels record exact `(x, y)`, expected vs actual RGB, and max Δ).

### Basic Suite (6 core throughput tests)

| Key | Test | Workload | Unit | Weight |
| --- | --- | --- | --- | --- |
| `fillrate` | Fill rate | 8 full-screen blended texture layers | MPix/s | 20% |
| `shader_alu` | Shader ALU | 24-term procedural height field & lighting | MPix/s | 20% |
| `geom_3d` | 3D geometry | 68 instanced 352-triangle rocks (~24k tris/pass), depth + cull | MTris/s | 20% |
| `batch_2d` | 2D batching | 3,584 dynamic vertices across 32 scissor regions | K verts/s | 15% |
| `tex_bw` | Texture bandwidth | Two mipmapped 1024² textures, 4 trilinear samples/pixel | MTexels/s | 10% |
| `combined_scene` | Combined scene | 3D ground, 64 rocks, 320 additive sparks, HUD (+ native FPS in UI) | FPS | 15% |

### Full Suite (16 groups, 64 coverage + throughput tests)

| Group | Weight | Test Key | ES2 | ES3 | VK 1.0 | Unit | Coverage Focus |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 FP32 Math | 5.70% | `alu_fp32_trans` | CORE | CORE | CORE | MPix/s | `sin`/`cos`/`atan`/`exp2`/`log2`/`pow`/`inversesqrt`/`smoothstep` |
| | | `alu_fp32_special` | CORE | CORE | CORE | MPix/s | FMA chain, `step`/`sign`/`abs`, safe `normalize`, `mat3`/`mat4` |
| G2 Branch & Loop | 5.70% | `cf_branch_div` | CORE | CORE | CORE | MPix/s | 4-level nested `if/else` forcing 2×2 quad divergence |
| | | `cf_loop_dynamic` | REDUCED | CORE | CORE | MPix/s | Dynamic uniform-bounded loop with `break`/`continue` |
| G3 Funcs, Ternary & PP | 4.44% | `cf_func_inout` | CORE | CORE | CORE | MPix/s | 4-deep functions, `in`/`out`/`inout`, structs, overloads, local arrays |
| | | `cf_ternary_select` | CORE | CORE | CORE | MPix/s | Nested `?:`, `lessThan`/`any`/`all`, `&&`/`||` short-circuit isolation |
| | | `cf_preprocessor` | CORE | CORE | N/A | MPix/s | GLSL preprocessor: empty/object/fn/nested macros, comma args, `F (x)` vs `F(x)`, non-recursive expansion, `defined`, `#if`/`#elif`/`#ifdef`/`#ifndef`/`#undef`, `\` line splice, unknown `#extension : warn`/`: disable` (Vulkan uses precompiled SPIR-V) |
| G4 Int & Bitwise | 5.07% | `alu_int_arith` | N/A | CORE | CORE | MPix/s | 32-bit `int`/`uint` `+ - * / %`, signed negatives, VS→FS `flat` int |
| | | `alu_bitwise_pack` | N/A | CORE | CORE | MPix/s | `& \| ^ ~`, signed/unsigned `<< >>`, `floatBitsToUint`/`uintBitsToFloat` |
| G5 UBO & Skinning | 5.70% | `mem_ubo_std140` | REDUCED | CORE | CORE | MPix/s | 4 KiB `std140` UBO mixed alignment + VS/FS dynamic indexing |
| | | `mem_skinning_bones` | REDUCED | CORE | CORE | MTris/s | 64×`mat4` 4-bone vertex skinning (8,000 tris) + depth test |
| G6 Textures & Mips | 6.97% | `tex_multi_sampler` | CORE | CORE | CORE | MTexels/s | 8 concurrent `sampler2D` units, `REPEAT`/`CLAMP`/`MIRRORED`, 192×144 NPOT |
| | | `tex_formats_swizzle` | N/A | CORE | CORE | MTexels/s | `R8`/`RG8`/`RGBA8`/`SRGB8_ALPHA8`/`RGBA16F` + BGRA/R001 swizzle |
| | | `tex_mipmap_lod` | REDUCED | CORE | CORE | MTexels/s | `textureLod`/`textureGrad`/`texelFetch`, `sampler2DArray`, `samplerCube` |
| | | `compact_tex_fbo_mip` | N/A | CORE | CORE | MTexels/s | `R8`/`RG8`/`RGB565`/`SRGB8_A8` FBOs, `RGBA16F` HDR sample, mid-frame unattached `R8`/`RG8`/`RGB565`/`RGBA4444` uploads & mip 0..3 generation (`glGenerateMipmap` / `vkCmdBlitImage`) |
| G7 ROP & Derivatives | 6.34% | `rop_blend_modes` | REDUCED | CORE | CORE | MPix/s | Separate RGB/A blend factors, `ADD`/`SUB`/`REV_SUB`/`MIN`/`MAX`, `colorMask` |
| | | `rop_stencil_scissor` | CORE | CORE | CORE | MPix/s | Two-sided stencil (`REPLACE`/`INCR`/`INVERT`) + depth + 16 scissors |
| | | `rop_discard_deriv` | REDUCED | CORE | CORE | MPix/s | Alpha-cutout `discard` Early-Z safety + `dFdx`/`dFdy`/`fwidth` |
| G8 FBO/MRT/KeepLoad | 5.70% | `fbo_mrt_blit` | N/A | CORE | CORE | MPix/s | 4-MRT (3×`RGBA8` + `RG16F`) resolve + FBO/Image Blit 2× scale |
| | | `fbo_keep_load` | CORE | CORE | CORE | MPix/s | TBDR cross-pass `LOAD_OP_LOAD` color+depth preservation |
| G9 Instancing & Geom | 3.80% | `geom_instancing_id` | N/A | CORE | CORE | MTris/s | `gl_InstanceID`/`VertexID`, divisor 1 & 2, `FLOAT`/`HALF_FLOAT`/`UNORM8` |
| | | `geom_indexed_restart` | REDUCED | CORE | CORE | MTris/s | 32-bit/16-bit indices, Primitive Restart strip gaps, CW/CCW backface cull |
| | | `u32_index_multivbo_fmt` | N/A | CORE | CORE | MTris/s | >65,536-vertex `u32` index buffer + 4 SoA VBOs (`HALF_FLOAT×4`, `SNORM16×4`, `UNORM16×2`, instanced `UNORM8×4`) |
| G10 Extensions & Fallbacks | 6.97% | `ext_fbfetch_blend` | CORE | CORE | CORE | MPix/s | 4-layer nonlinear FB-dependent blend: `EXT_shader_framebuffer_fetch` / 5-subpass `subpassLoad` single-pass, else 2-FBO ping-pong fallback |
| | | `ext_copy_subrect` | CORE | CORE | CORE | MPix/s | 12 chained non-aligned/overlapping sub-rect copies: `CopyImageSubData` / `vkCmdCopyImage`, else `glBlitFramebuffer` / ES2 quad fallback |
| | | `rop_blend_extended` | CORE | CORE | CORE | MPix/s | 6-layer 4-quadrant constant-color/alpha & dual-source blend: 1-draw `EXT_blend_func_extended` / `dualSrcBlend`, else 2-draw fallback |
| G11 Frame-Graph & Streaming | 6.97% | `fbo_multipass_chain` | CORE | CORE | CORE | MPix/s | 12-pass engine frame-graph: 3D scene → downsample → bright pass → 4-pass Gaussian blur → Keep-Load bloom & depth overlay → scissored grade → upscale |
| | | `stream_dynamic_draw` | CORE | CORE | CORE | MTris/s | Per-pass 28B compact dynamic VBO streaming (`SNORM8` normals) across 32 indexed draws with 4-texture & uniform churn |
| | | `shader_ubershader` | REDUCED | CORE | CORE | MPix/s | High-register-pressure ubershader (16 tiles / 6,144 tris) cycling 4 runtime feature bitmasks (4-bone skinning, 3 lights, dual-lobe spec/Fresnel, exp fog, 3×3 grade) |
| | | `fbo_feedback_atlas` | CORE | CORE | CORE | MPix/s | 480×272 producer → 864×272 atlas → 6 framebuffer→texture sub-rect copies (257×137 … 129×64; `glCopyTexSubImage2D` / `vkCmdCopyImage`) each sampled straight back into the same atlas with RGB-only writes, scissor and replace / `ONE,ONE` / `ONE,CONSTANT_COLOR` blends → alpha-folding composite into the ring |
| | | `stream_split_indexed` | CORE | CORE | CORE | MTris/s | 32 indexed draws with two dynamic vertex streams, five or six attributes, dense and sparse u16 elements and changing ranges |
| | | `packed16_fbo_es2` | CORE | CORE | CORE | MPix/s | 16-bit packed textures (`565`/`4444`/`5551`), offscreen `RGB565` FBO, 6 unpacked vertex streams, versionless GLSL ES 1.00, `gl_FragColor` read-after-write, `mat3` column assignment & `distance()` |
| | | `multisampler_dynamic_rop` | CORE | CORE | CORE | MPix/s | 3 `COMBINED_IMAGE_SAMPLER` bindings (`A8B8G8R8_UNORM_PACK32` + 1-layer `2D_ARRAY` FBO view), `BOTTOM_OF_PIPE` + `MEMORY_READ\|WRITE` dep, dynamic blend constants & stencil ref, `TRIANGLE_FAN` |
| | | `voxel_compact_instanced` | N/A | CORE | CORE | MTris/s | 16 static + 2 per-frame dynamic terrain chunks (12B compact unnormalized integer attrs on ES3; mandatory `SINT16×4`/`UINT8×2`/`UINT8×4` on VK), `flat`/cutout `discard`, 24 instanced boxes (`gl_InstanceID`) in same FBO pass + HUD bars |
| G12 Hardware Features | 8.64% | `shader_reg_pressure` | CORE | CORE | CORE | MPix/s | >64 (80) simultaneously live independent floats × 6 non-linear permuted rounds (register allocation / spill); full 640×480 frame submitted as 30 × 16-row scissor bands |
| | | `fbo_msaa_resolve` | N/A | CORE | CORE | MPix/s | 4× MSAA RGBA8 + depth: depth-tested opaque + blended half-pixel-edge rects, hardware resolve (`glBlitFramebuffer` / subpass resolve attachment) |
| | | `tex_compressed` | CORE | CORE | CORE | MTexels/s | Hardware compressed texture sampling (ES2: `GL_ETC1_RGB8_OES` pure ETC1, or S3TC DXT1 on GPUs without ETC1; ES3/VK: ETC2 RGB8 + ASTC 4×4 LDR; no CPU decode) |
| | | `tex_3d_array_cube` | N/A | CORE | CORE | MTexels/s | 3D trilinear, 2D array, cube, and depth-compare `sampler2DShadow` 3×3 PCF on a shadow map re-rendered every pass |
| | | `compute_ssbo` | N/A | CORE¹ | CORE | MPix/s | Compute SSBO write → barrier → cross-workgroup gather + shared-memory exchange → `imageStore` → fragment `texelFetch` |
| G13 API Commands | 8% | `api_commands` | CORE | CORE | CORE | K draws/s | Every command of the API is called and judged by what it did (ES 2.0: 142, ES 3.1: 314, Vulkan 1.0: 137), then 768 draws per pass, each with uniforms or push constants of its own |
| | | `api_extensions` | CORE³ | CORE³ | CORE | features | Every extension and optional feature that the driver offers is used once and judged by what it did (GLES and EGL: up to 193, Vulkan: up to 199); the value is how many work |
| | | `program_pipeline` | N/A | CORE¹ | N/A | K draws/s | 4 vertex and 6 fragment programs from `glCreateShaderProgramv`, combined by 24 program pipelines and by `glUseProgramStages` between draws, `glProgramUniform*`, `glActiveShaderProgram` |
| | | `tex_layer_update` | N/A | CORE | CORE | MTexels/s | Partial ETC2 updates of 8 array layers (`glCompressedTexSubImage3D` / `vkCmdCopyBufferToImage`), clears of single layers (`glFramebufferTextureLayer` / `vkCmdClearColorImage`), copies into layers (`glCopyTexSubImage3D` / `vkCmdCopyImage`) |
| | | `fbo_ms_texture` | N/A | CORE¹ | CORE | MPix/s | 4× multisample texture (`glTexStorage2DMultisample`): the sample mask gives each sample its own picture, the shader reads all four with `texelFetch` |
| | | `draw_indirect` | N/A | CORE¹ | CORE | K draws/s | 384 indirect draws of 2 instances, every other one indexed, each with another vertex buffer binding (`glBindVertexBuffer` + `glVertexAttribFormat`, `vkCmdBindVertexBuffers`) |
| | | `query_fence` | N/A | CORE | CORE | K queries/s | 256 occlusion queries per pass. GLES reads the results four passes later behind a fence and streams them into an unsynchronized mapping, Vulkan copies them on the GPU (`vkCmdCopyQueryPoolResults`) |
| | | `texel_buffer` | N/A | N/A | CORE | MTexels/s | A buffer read as texels (`vkCreateBufferView`) and changed by `vkCmdCopyBuffer`, `vkCmdUpdateBuffer` and `vkCmdFillBuffer`; the depth image is cleared by `vkCmdClearDepthStencilImage` |
| G14 Loading & Sync | 8% | `tex_load_formats` | CORE | CORE | CORE | MTexels/s | New 256² textures in 8 (ES2) or 12 (ES3, VK) formats per pass: created, uploaded, drawn and deleted; on Vulkan also their views and descriptor sets |
| | | `tex_load_mipmaps` | CORE | CORE | CORE | MTexels/s | Four new 512² textures per pass with all mipmaps made by the driver (`glGenerateMipmap` / a chain of `vkCmdBlitImage`); the first five levels are checked |
| | | `tex_stream_frame` | CORE | CORE | CORE | MTexels/s | New `RGB565`, `RGB5_A1` and `RGBA8` pictures of up to 320×240 for existing textures, as emulators and video players do; ES3 sends one of them through a pixel buffer |
| | | `fbo_readback` | CORE | CORE | CORE | MPix/s | A 320×240 picture that is drawn, read back (ES3: half of it through a pixel buffer), changed by the CPU and uploaded again |
| | | `gpu_roundtrip` | CORE | CORE | CORE | K trips/s | 16 tiny draws per pass, each submitted, waited for and read before its result decides the next one: latency, not throughput |
| | | `shader_compile` | CORE | CORE | CORE | programs/s | Two heavy programs per pass (lighting, picture grading) with a constant that no run used before, so that no cache can help, compiled, linked and used at once |
| G15 Everyday Draw Paths | 8% | `tex_minify` | CORE | CORE | CORE | MPix/s | Two 1024×768 pictures without mipmaps, shown 1.5 times smaller with linear filtering and mixed |
| | | `state_churn` | CORE | CORE | CORE | K draws/s | 768 draws per pass, each of which names its texture, scissor, depth, stencil, blend and wrap state; some have to stay hidden |
| | | `client_arrays` | CORE² | CORE² | N/A | K draws/s | 768 fans, strips and indexed draws whose vertices and indices lie in the memory of the program |
| | | `geom_points_lines` | CORE | CORE | CORE | MPrims/s | 1,024 points of 6×6 pixels with `gl_PointCoord` and 6,144 lines from vertices that every pass uploads; Vulkan needs `largePoints` |
| | | `fbo_copy_grab` | CORE | CORE | CORE | K copies/s | 47 times per pass: a part of the screen that was just drawn is copied to a texture and drawn next to it (`glCopyTexSubImage2D` / `vkCmdCopyImage` between two render passes) |
| | | `fbo_shadow_map` | REDUCED | CORE | CORE | MPix/s | 96 casters in a 1024² depth map without colors, with polygon offset, then lookups with a depth comparison; ES2 packs the depth into `RGBA8` |
| | | `fbo_hdr_blend` | N/A | CORE | CORE | MPix/s | Six layers of light added up in `RGBA16F`, downsampled (ES3: to `R11F_G11F_B10F`) and tone mapped |
| | | `ubo_stream` | N/A | CORE | CORE | K draws/s | 768 draws with a new uniform block each: `glBufferSubData`, `glBufferData`, mapping and a ring of ranges in turn; on Vulkan dynamic offsets, push constants and new descriptor sets |
| G16 Compute & Feedback | 4% | `compute_image` | N/A | CORE¹ | CORE | MPix/s | Four compute steps over images: fill `RGBA8`, blur with five `imageLoad`, write `R32F`, change it in place; then drawn |
| | | `compute_dispatches` | N/A | CORE¹ | CORE | K dispatches/s | 128 dispatches of one workgroup per pass, each of which reads what the last one wrote; the buffer then holds the colors of 768 instances |
| | | `transform_feedback` | N/A | CORE | N/A | K verts/s | 24 systems of 128 particles that a vertex shader moves and writes to a buffer, drawn as points |

The groups G14 to G16 take a fifth of the composite; the older groups keep their balance to each other, and the reference values of their tests are unchanged. ¹ needs an OpenGL ES 3.1 context (on desktop OpenGL 4.3 for the compute tests, 4.1 for `program_pipeline`, 4.0 for `draw_indirect`, 3.3 for `fbo_ms_texture`); GLES 3.0-only drivers report these tests as `FAIL` (`capability_missing`). ² `REDUCED` with buffers on desktop OpenGL and in the browser, where programs cannot hand over their own memory. ³ N/A on macOS, on Windows and in browsers, where OpenGL or WebGL stands in for a driver of OpenGL ES and has other extensions. G12 never substitutes software or reduced paths: a missing feature (4× samples, ETC2/ASTC, sampled depth format, compute queue, …) fails the test with the exact missing capability, and the formats actually used are logged as `[g12] …` lines on the worker's stderr.

Version 6 restores workgroup execution scope for GLSL `barrier()` in the generated Vulkan compute shader. The entire 8×8 workgroup must see shared writes before the peer exchange. The older generated shader could read a zero from a neighboring invocation. After timing, GLES and Vulkan check all 307,200 pixels of the clean compute frame at the original tolerance. Re-run `compute_ssbo` and Full on both drivers to compare v6 scores.

Version 5 splits each register-pressure frame into 30 full-width tile rows. Version 4 used 15 taller bands, which could exceed the scheduler timeout on a Mali-G31. The shader, resolution and probes are unchanged, and the timing includes all submissions. Vulkan MSAA now requests transient color and depth images with `VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT` (0x40). Compare runs from the same benchmark version when assessing throughput.

`fbo_multipass_chain` checks all 307,200 RGB pixels after timing on GLES 2, GLES 3 and Vulkan. The CPU reference reconstructs the four lit pyramids and three depth layers, models the bloom and depth-tested overlay, then filters the graded image at output pixel centers. The check covers both sides of the scissor, occlusion boundaries and the bloom halo. The timed twelve passes, feedback chain and tolerance of 6 are unchanged.

`stream_dynamic_draw` checks all 307,200 RGB pixels after timing. The phase-zero reference covers 32 indexed draws, including each 72×108 textured rectangle and the cleared margins in its 80×120 cell. It computes nearest-neighbor texels from pixel centers and applies per-draw normal, color and lighting values. Earlier v8 builds checked 16 centers. The tolerance stays at 6 and the timed workload still uses 192 indices per draw. This test varies vertex data and uniforms with a static index buffer. It does not exercise growing or shrinking index batches.

`stream_split_indexed` (G11, `bench_version: 10`) adds 32 draws per pass with 28- or 36-byte primary records, 8-byte secondary records, and 96 to 9,600 indices per draw. Each pass draws 8,576 triangles. Eight draws skip one record per quad. Four phases alternate vertex colors and change the referenced range every other pass. GLES alternates two VBO/EBO pairs. It uploads a packed vertex store and a u16 element store with two `glBufferSubData` calls per pass, then selects distinct offsets for both input streams and the indices of each draw. Vulkan uses distinct slices of coherent mapped memory, with at most four passes recorded before a fence. Both paths upload the same bytes in two contiguous blocks. The CPU derives all 307,200 probe pixels from their positions without reading the streams or index lists. `GPU_BENCH_TEST_FAULT=stale_index` selects the other copy of the first patch, changing 600 pixels. `skip_pass` tests the feedback chain separately. The provisional 1.0 MTris/s target in `r36s-v30-v4.3` has not been calibrated on the reference board. Existing raw references and group weights are unchanged. G11 now divides its share across five workloads. Compare v10 scores only against v10 results. The development-only v9 variant rewrote the same stores after every draw. Its timings measure a different synchronization pattern.

`fbo_feedback_atlas` (G11; added in `bench_version: 7`, current geometry since `bench_version: 8`) models the post-processing pattern of emulator-style renderers: copy part of the framebuffer into a separate texture with `glCopyTexSubImage2D` (GLES 2.0 / 3.0) or `vkCmdCopyImage` (Vulkan, with explicit `TRANSFER_SRC` / `TRANSFER_DST` / `SHADER_READ_ONLY` barriers), then immediately sample it back into the same framebuffer. The six sample-back draws use 80 / 24 / 30 / 24 / 80 / 80 indexed triangles; rounds 1, 2, 5 and 6 draw geometry that exactly covers their region inside a broad 480×272 scissor (as engines do), so triangle bounds alone decide coverage, while rounds 3 and 4 overrun by 2 px and rely on a tight scissor. Each of the six rounds copies a region that the previous round just drew, the producer samples its source with a different texel shift on every timed pass (0 only on the probe frame), and the atlas alpha is never rewritten (RGB-only colour mask) and is folded into the final RGB. A skipped, misplaced or reordered copy, an ignored scissor, pixels rasterised outside the triangle bounds or a colour-mask leak therefore changes the frame. Instead of probes, the whole 640×480 probe frame (307,200 pixels, tolerance 6) is compared against an independent CPU model of every copy, blend and 8-bit rounding (`src/cpu_ref_atlas.rs`). The atlas has another size than the final image, so some of its samples land beside the edge of a texel. Within 1/16 of a texel either neighbour counts as right, because the APIs promise only 4 bits of precision below a pixel; `GPU_BENCH_TEST_FAULT=skip_copy` drops one copy as a self-test of that check, and the usual `skip_pass` fault breaks the ring chain. The route is recorded as `render_path` `copy_tex_sub_image` (GLES) or `copy_image` (Vulkan); both are `CORE`. Its 45 MPix/s reference (≈1.374 MPix written and 2,226 indexed triangles per pass) is provisional and not yet calibrated on hardware; reference set `r36s-v30-v4.2` reflects the 33-test distribution, with every earlier reference unchanged.

### Every API command (`api_commands`, `bench_version: 13`)

A driver can hand out an address for a command that it does not have: libglvnd returns a stub that does nothing. So `api_commands` calls each command and looks at what it did. A command works when a pixel that it drew, a value that it wrote or the error that the specification asks for can be seen. This happens before the timed part, in a context or on a device of its own.

- The report names the commands that fail, and why. A command that can only be seen through another one that fails is listed as `needs …`, so the list points at the culprit.
- If a command does not work, the test is a `FAIL` of the kind `commands_missing` and the timed part is skipped. The result file has the numbers and names in `commands` (`version`, `total`, `working`, `failed`, `unclear`). The result screen, Compare and the CLI show them.
- GLES 2.0 is judged by its 142 commands, GLES 3.x by those of the version that the driver offers up to ES 3.1 (314), and Vulkan by the 137 of version 1.0 (`src/backend/gles_table.rs` and `vulkan_table.rs`, generated from Khronos' XML). Desktop OpenGL is judged by the ES commands that its version has, 291 for OpenGL 4.1. Browsers skip this part.
- A few commands promise nothing that can be seen, such as `glFlush` or `vkDestroyBuffer`. They count as working when they are there and do no harm.

Two ignored tests check the check, also on a software driver. They replace every command by a stub, one at a time, and the sweep has to blame that command and no other:

```sh
cargo test -- --ignored the_gles_sweep_notices_every_stub
cargo test -- --ignored the_vulkan_sweep_notices_every_stub
```

### Every extension (`api_extensions`, `bench_version: 15`)

A name in a list of extensions is a claim. `api_extensions` takes each extension and each optional feature of Vulkan 1.0 that the driver offers, uses it, and looks at what it did: a picture of 16×16 pixels, numbers that a shader wrote, memory that another object took in, or what a query says afterwards. Each check is made so that it only comes out right with the extension. For example, the pipeline says that nothing is drawn, and the command of the extension says otherwise. The value is the number of those that work.

- The result file has the names in `extensions`: `working`, `broken` with what went wrong, `unclear` for those that cannot be judged here (a surface of a window system that is not running, say), and `absent` for those that the driver does not offer. **X** on the result screen shows them, and so do the CLI and Compare.
- Broken extensions do not make the test a `FAIL`, because most drivers have a few. They just do not count.
- Another process tries them and tells how it goes. When the driver crashes or hangs, the extension in question is broken, and a new process goes on with the next one.
- Each extension of Vulkan gets a device of its own, on which only that extension and what it needs are switched on. It is a device of Vulkan 1.0: what later versions took into their core is used under the name of its extension, and extensions that need Vulkan 1.1 are not tried.
- `GPU_BENCH_ONLY` leaves only the names that contain it: `GPU_BENCH_ONLY=multiview gpu-bench --test api_extensions --api vulkan`.

The reference of 175 is what Mesa 26.3.2 reaches with GLES 3.0 on a Mali-G31. It offers 191 there, and eleven of them cannot be judged without a window. Of those that do not work, `EGL_KHR_gl_texture_cubemap_image` and `EGL_KHR_gl_texture_3D_image` always show the first layer, and GLSL does not know `GL_NV_draw_buffers`. On the same GPU, PanVK's `logicOp` loses what it should combine with, because the pixels below are thrown away as if they were covered, and its subgroup operations end in an invalid instruction.

The references of G13 to G16 come from an R36MAX2 with Mesa (GLES 26.3.2, PanVK 26.2.8) at 1008 MHz (CPU) and 480 MHz (GPU): 1000 points are what Mesa reaches there with GLES 3.0, or with Vulkan for `texel_buffer`. PanVK fails `draw_indirect` on Bifrost GPUs such as the Mali-G31. It fetches attributes that advance per instance `stride × firstVertex` bytes too far, so draws whose first vertex is not 0 get the values of other instances. That is a bug of the driver, not of the test, and the reason why Full on Vulkan has no official composite there.

OpenGL on macOS fails `cf_ternary_select` for the same kind of reason: Apple's compiler carries out the right side of `&&` although the left side is false. Browsers on the same Mac draw with Metal and pass.

The other G13 tests measure the commands that no other test uses. All of their shapes lie on whole pixels, and after timing all 307,200 pixels are compared with a CPU model (`src/cpu_ref_g13.rs`) at a tolerance of 1 (2 for `fbo_ms_texture`). `tex_layer_update` records in `hw_route.layers` whether the layers were ETC2 or RGBA8: OpenGL before 4.3 and Vulkan devices without `textureCompressionETC2` get the same picture as RGBA8.

### G12 and other notes

G12 requirements and per-API differences (since `bench_version: 12`, reference `r36s-v30-v4.5`). All five tests are `CORE` wherever they run and verify the same pixels, but the hardware route differs between APIs and drivers (resolve method, depth format, filter, band submission), so each result records it in `hw_route`; Compare shows `PATH DIFF` instead of a percentage when two runs took different routes. `shader_reg_pressure`'s reference (0.10 MPix/s) was calibrated on R36MAX2 with Mesa 26.3.2 (Panfrost GLES 0.067–0.091, PanVK 0.191 MPix/s); other G12 references are provisional:

| Test | GLES 2.0 | GLES 3.0 / 3.1 | Vulkan 1.0 | Differences between APIs |
| --- | --- | --- | --- | --- |
| `shader_reg_pressure` | ES 2.0 (GLSL ES 1.00) | ES 3.0 | 1.0 core | All 307,200 RGB pixels are checked after timing, using the same 80 values and 6 rounds. ES2 uses tolerance 6 (mediump-safe), ES3/VK 4. GLES submits 30 scissored bands with `glFlush`. Vulkan uses one full-surface clear pass and 30 LOAD/STORE band render passes. |
| `fbo_msaa_resolve` | N/A | ES 3.0, `GL_MAX_SAMPLES ≥ 4`, RGBA8 + DEPTH24_STENCIL8 renderbuffers | `framebufferColor/DepthSampleCounts` include 4× | GLES resolves with `glBlitFramebuffer` (+ `glInvalidateFramebuffer`); Vulkan resolves via the subpass resolve attachment (MSAA images transient, `DONT_CARE` store). After timing, all 307,200 RGB pixels are checked against per-sample depth, 8-bit blending and resolve. The reference assumes the standard 4× layout with one sample per quadrant at half-pixel boundaries. |
| `tex_compressed` | ES 2.0, `GL_OES_compressed_ETC1_RGB8_texture` (`GL_ETC1_RGB8_OES` pure individual+differential blocks, 8 taps/px), or else `GL_EXT_texture_compression_s3tc` | ES 3.0 (ETC2 core) + `GL_KHR_texture_compression_astc_ldr` | `textureCompressionETC2` + `textureCompressionASTC_LDR` features + sampled format support | ES 2.0 samples 8 taps/px from a 256×256 pure-ETC1 texture (no ETC2-only modes). The GPUs of PCs have no ETC1; there, and in browsers that do not offer it, the texture holds S3TC DXT1 with blocks of the same size, and `hw_route.blocks` says `s3tc_dxt1`; ES 3.0 and Vulkan sample 4 ETC2 + 4 ASTC taps/px. The CPU verifies all 307,200 RGB pixels after timing for each API. |
| `tex_3d_array_cube` | N/A | ES 3.0, `DEPTH_COMPONENT16` compare texture | sampled + depth-attachment format: `D16_UNORM` → `D24_UNORM_S8_UINT` (depth-only view) → `D32_SFLOAT` | After timing, the CPU checks all 307,200 RGB pixels, including layer changes, cube faces and PCF edges. The expected colors are the same for every depth format because compare references stay at least 0.05 from caster depths. Earlier v8 builds checked 16 points. `check.probes_total` identifies the coverage. |
| `compute_ssbo` | N/A | **ES 3.1** (OpenGL 4.3 desktop); ES 3.0-only contexts FAIL `capability_missing` | 1.0 core compute on the graphics queue family | GLES uses `glMemoryBarrier`; Vulkan uses pipeline barriers with explicit `GENERAL` ↔ `SHADER_READ_ONLY` transitions. |

The worker requests an ES 3.1 context only for `compute_ssbo`, `compute_image`, `compute_dispatches`, `program_pipeline`, `fbo_ms_texture`, `draw_indirect` and the command checks of `api_commands` (falling back to 3.0, which then reports the missing capability); every other test keeps its ES 2.0 / 3.0 context, so `api_version`/driver labels for other tests are unchanged.

G10 records the actual `render_path` in the result JSON after pipeline creation. The handheld and CLI show `REDUCED` for ping-pong rendering, blits, textured quads and two-draw blending. These paths still run the GPU workload and verify its pixels. Their scores describe that route and do not certify the corresponding extension. Comparisons show `PATH DIFF` when the routes differ or only one file records a route. A GL error left by a measured batch fails verification even if the clean probe succeeds.

G12 records its selected hardware route in `hw_route` (`resolve`: `blit` / `subpass_resolve`, `samples`, `depth_format`: `d16_unorm` / `d24_unorm_s8_uint` / `d32_sfloat` / `d32_sfloat_s8_uint`, `filter`: `linear` / `nearest`, `bands`, `blocks`: `s3tc_dxt1`). These are all native paths: the GLES `glBlitFramebuffer` 4× resolve stays `CORE` (it is not the G10 `Blit` fallback). The CLI result line, the handheld result card and Compare show the route (e.g. `CORE · 4x blit resolve D24S8`, `CORE · D16 linear`), and Compare reports `PATH DIFF` when two passing runs used different routes. Older result files without `hw_route` still load.

Each applicable test runs in its own isolated `--worker` child process with a watchdog timeout (`max(seconds + 13s, 15s)` default for Full — `max(seconds + 45s, 50s)` for `shader_reg_pressure`, `240s` for `api_extensions`, which watches over its own processes — `seconds + 15s` for Basic, `SIGKILL` process group on timeout) and classifies outcomes into `PASS`, `FAIL`, `CRASH`, `TIMEOUT`, or `UNSUPPORTED`.

- Official `composite` is computed only when 100% of applicable tests `PASS`.
- For Full runs with partial failures (e.g. driver bring-up), `partial_composite` records the weighted geometric mean of passing tests alongside the `passed/applicable` coverage ratio.

## Controls

| Gizlet button | Default keys | Action |
| --- | --- | --- |
| D-pad | Arrows, W A S D | Navigate menus, tests, places of the ranking, result diagnostics and comparison slots/rows |
| L1 / R1 | Q / E | Switch graphics API (`GLES 2.0 / GLES 3.0 / Vulkan 1.0`) or filter Compare by API |
| A | Space, Enter, K | Run selected suite/test; Result: open the ranking (a single test goes to Compare); Ranking: compare the selected place with the baseline |
| B | Backspace, J | Back; cancel and kill active worker; quit from Home (native) |
| X | I | Single Test and Ranking: Basic/Full toggle; Result: expand diagnostic log; Compare: item-by-item diff |
| Y | U | Ranking: make the selected place the baseline; Compare: swap slots A and B |
| Select | O | Switch between Chinese and English |

## Command Line (Headless)

All native CLI runs execute completely headless via isolated `--worker` child processes (no visible desktop window opens).

```sh
gpu-bench --probe-apis [--json] [--allow-software]
gpu-bench --list-tests [--api gles2|gles3|vulkan] [--suite basic|full]
gpu-bench --run-all [--api gles2|gles3|vulkan|all] [--suite basic|full] \
                    [--seconds 2] [--timeout 15] [--json out.json | --json-dir ./out] [--allow-software]
gpu-bench --test alu_int_arith --api gles3 --seconds 2 --json int.json
gpu-bench --stress 180 --api vulkan --json thermal.json
gpu-bench --rank [results/ a.json ...] [--api gles3] [--suite full]
gpu-bench --compare a.json b.json
gpu-bench --list
```

Exit codes: `0` all applicable `PASS`; `1` fatal I/O error; `2` invalid arguments or requested `--api` unavailable; `3` one or more tests `FAIL`; `4` one or more workers `CRASH` or `TIMEOUT`.

### The ranking

After a run, or from **Ranking & Compare** in the menu, the ranking lists whole runs of one API and one suite. `--rank` prints the same as text, for the saved results or for files and folders.

- Each combination of GPU, driver version, device and clock limits (CPU, GPU and memory, such as `1008/480/328 MHz`) has one place, held by its best run. So runs with other clock settings or with another driver stand side by side. The run that was just made always has a place of its own. A driver that does not tell its version, like G31, is told apart by the version of the system.
- Runs that passed every test come first, by their official composite. Runs with failed or missing tests follow, by the mean of the tests that they passed, in amber.
- Percentages compare a run with the baseline: over the tests that both runs passed in the same way, with the weights of the composite. So a failed test neither hides nor distorts the difference, and the number of shared tests is shown when it is not all of them. The baseline is the run that was just made, or, from the menu, the place of this device's newest run. **Y** makes another place the baseline.
- To compare several devices, copy their `.json` files into the results folder: `~/Gizlet GPU Bench` on Gizlet OS, `save/results` next to the desktop app, or `$GIZLET_SAVE_DIR/results`.
- The app packs a few reference results, so that a first run already has something to be compared with. They are marked as reference and were made in the app itself.

Results of older versions count for the tests that have not changed since (`BenchTest::since`). Basic is the same since app 0.2 (`bench_version: 2`), so all of its results since then are ranked together. Full of app 0.3 (`bench_version: 12`) has 39 of today's 63 tests on GLES 3.0, that of app 0.4 (`bench_version: 13`) has 45, and that of app 0.5 (`bench_version: 14`) has 62, because these versions only added tests: G13, G14 to G16, and `api_extensions`. Older runs of Full are left out. Only results since app 0.4 tell the memory clock.

### What only one driver offers

`api_commands` also asks the driver what it offers beyond the commands: the extensions of OpenGL ES and EGL or of the Vulkan instance and device, the optional features of Vulkan 1.0, what can be done with each format (sampled, filtered, drawn to, blended, read and written by shaders, used by vertices, …), and the limits. That is what the driver says. What is behind the names of the extensions comes from `api_extensions`. On the Compare screen, **X** goes from the summary to the single tests and then to this page. Side by side, it lists the extensions and features that are at work in one run and not in the other, those that a driver offers although they do not work, and the formats and limits that only A or only B has. `--compare` prints the same lists. Results since app 0.5 (`bench_version: 14`) have the lists of the drivers, and those since app 0.6 (`bench_version: 15`) also know what works.

### Reading comparisons

For two hardware runs on the same API, `--compare` highlights the largest measured slowdown in A relative to B among compatible, verified tests. Check this row alongside the composite. For instance, a fast fill rate can mask slow framebuffer copies in an emulator. Small differences need repeated runs under the same conditions. When both files record different CPU or GPU clock limits, the CLI and Compare screen display them in A/B order. A limit describes the configured maximum. Live clocks may be lower. The OS or kernel warning remains visible in the CLI even when the driver has also changed.

The CLI and Compare screen keep raw measurements visible. `VER DIFF` means the test has changed between the benchmark versions of the two runs. `SET DIFF` means the suites or sets of passing tests differ, even when the pass counts match; a line of its own then compares the tests that both runs passed. `PATH DIFF` covers different test modes and hardware routes. `UNIT DIFF` marks mismatched units, `UNVERIFIED` marks unusable performance samples, and `SIZE DIFF` applies to native runs at different display resolutions. These labels replace the affected performance percentage. The CLI still reports failures and status transitions.

## Schema v2 Results & Privacy

Results are saved as `<suite>-<api>-<device>-<YYYYMMDD>-<HHMMSS>.json` (`schema: 2`, `bench_version: 15`, backward-compatible with `schema: 1` files in Compare). Results record hardware/driver metadata, coverage counters, per-test metrics, check summaries and crash diagnostics — never serial numbers, MAC/IP addresses, SSIDs, or usernames.

## Development

| Command | Does |
| --- | --- |
| `./scripts/dev.sh run` | Desktop build with keyboard and controllers |
| `./scripts/dev.sh test` | Headless unit tests (scoring, Schema v2/v1, CPU analytical refs, 4-FBO chain, input, device parsing, CJK glyph coverage) |
| `./scripts/dev.sh package [TARGET...]` | Packages `.gzl` into `dist/` (Vulkan SPIR-V shaders compile in pure Rust via `naga` in `build.rs`, zero external `glslc` needed) |
| `./scripts/dev.sh web` | Browser build into `dist/web` (Emscripten 7.0.1) |
| `./scripts/dev.sh test-web` | Playwright Chromium (SwiftShader) end-to-end verification: Basic and Full on a page of its own, Basic in a sandboxed player |
| `./scripts/dev.sh shots` | Captures Store screenshots, cover and icon in hidden windows |
| `./scripts/ext-shaders.sh` | Compiles the shaders of `shaders/ext`, which use extensions that `naga` does not know. Needs `glslang` and SPIRV-Tools, so the results are committed |
| `./scripts/references.py RESULT.json...` | Packs whole runs into `src/references.json`, the reference results of the ranking |

## License

MIT. Packages include licenses for `rayui` (and its fonts) and `gizlet-device-input`.
