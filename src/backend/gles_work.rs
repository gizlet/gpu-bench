//! Complete GLES 2.0 / GLES 3.0 / Desktop GL 3.3 off-screen benchmark engine:
//! 4-FBO anti-cheat ring + same-RenderPass 8×8 feedback chain + all 6 Basic
//! and 21 Full instruction/pipeline coverage workloads.

#![allow(clippy::too_many_arguments)]

use crate::api::{ApiInfo, GraphicsApi, TestMode};
use crate::backend::gles_ffi::{self, GlContext, GlFns, *};
use crate::backend::gles_shaders as sh;
use crate::backend::{
    build_pass_or_fail_result, downsample_rgba_to_rgb24_topdown, fail_result, injected_fault, RunCallbacks, WorkerStage,
};
use crate::cpu_ref::{self, Probe, H, W};
use crate::result::TestResult;
use crate::score::{BenchTest, FullTestId, TestId};
use std::ffi::c_void;
use std::time::Instant;

const BATCH_TARGET: f64 = 0.1;
const MAX_BATCH: u32 = 20_000;
const RING_LEN: usize = 4;

// ============================================================================
// 4-FBO Anti-Cheat Ring + Chain Stamp
// ============================================================================

struct FboRing {
    fbos: [GLuint; RING_LEN],
    texs: [GLuint; RING_LEN],
    rbs: [GLuint; RING_LEN],
    stencils: [GLuint; RING_LEN],
    chain_prog: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_prev: GLint,
    u_s01: GLint,
    u_s2s: GLint,
    u_mix: GLint,
    quad_vbo: GLuint,
    quad_ebo: GLuint,
}

impl FboRing {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let mut fbos = [0; RING_LEN];
        let mut texs = [0; RING_LEN];
        let mut rbs = [0; RING_LEN];
        let mut stencils = [0; RING_LEN];
        unsafe {
            (gl.gen_framebuffers)(RING_LEN as GLsizei, fbos.as_mut_ptr());
            (gl.gen_textures)(RING_LEN as GLsizei, texs.as_mut_ptr());
            (gl.gen_renderbuffers)(RING_LEN as GLsizei, rbs.as_mut_ptr());
            if !ctx.has_packed_depth_stencil {
                (gl.gen_renderbuffers)(RING_LEN as GLsizei, stencils.as_mut_ptr());
            }
            for i in 0..RING_LEN {
                (gl.bind_texture)(GL_TEXTURE_2D, texs[i]);
                let internal = if ctx.dialect.is_es2() { GL_RGBA as GLint } else { GL_RGBA8 as GLint };
                (gl.tex_image_2d)(GL_TEXTURE_2D, 0, internal, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);

                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbos[i]);
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texs[i], 0);
                #[cfg(target_os = "emscripten")]
                {
                    (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbs[i]);
                    (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_STENCIL, W, H);
                    (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbs[i]);
                }
                #[cfg(not(target_os = "emscripten"))]
                if ctx.has_packed_depth_stencil {
                    (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbs[i]);
                    (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, W, H);
                    (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbs[i]);
                    (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbs[i]);
                } else {
                    (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbs[i]);
                    (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, W, H);
                    (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbs[i]);
                    (gl.bind_renderbuffer)(GL_RENDERBUFFER, stencils[i]);
                    (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_STENCIL_INDEX8, W, H);
                    (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, stencils[i]);
                }
                let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
                if st != GL_FRAMEBUFFER_COMPLETE {
                    return Err(format!("4-FBO ring slot {i} incomplete: 0x{st:x}"));
                }
                // Clear initial contents so first chain read is deterministic
                (gl.viewport)(0, 0, W, H);
                (gl.clear_color)(0.2, 0.3, 0.4, 1.0);
                (gl.clear)(GL_COLOR_BUFFER_BIT);
            }
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
        }

        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::CHAIN_FS);
        let chain_prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let (quad_vbo, quad_ebo) = make_unit_quad(gl);
        Ok(Self {
            fbos,
            texs,
            rbs,
            stencils,
            u_pos: gl.uloc(chain_prog, c"uPosScaleBias"),
            u_uv: gl.uloc(chain_prog, c"uUvLayer"),
            u_z: gl.uloc(chain_prog, c"uZ"),
            u_prev: gl.uloc(chain_prog, c"uPrev"),
            u_s01: gl.uloc(chain_prog, c"uSample01"),
            u_s2s: gl.uloc(chain_prog, c"uSample2S"),
            u_mix: gl.uloc(chain_prog, c"uSeqMix"),
            chain_prog,
            quad_vbo,
            quad_ebo,
        })
    }

    fn bind_slot(&self, gl: &GlFns, slot: usize) {
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[slot % RING_LEN]);
            (gl.viewport)(0, 0, W, H);
        }
    }

    /// Draws the `8×8` feedback chain stamp into the ALREADY-BOUND RenderPass
    /// (`slot`), sampling the previous ring slot `(slot + 3) % 4` without switching FBOs.
    fn stamp_in_pass(&self, gl: &GlFns, slot: usize, seq: u64) {
        let prev_tex = self.texs[(slot + RING_LEN - 1) % RING_LEN];
        let uvs = cpu_ref::chain_sample_uvs(seq);
        let mix_v = cpu_ref::chain_seq_mix(seq);
        // Bottom-left 8×8 pixels in NDC: [-1, -1 + 16/W] x [-1, -1 + 16/H]
        let sx = 8.0 / W as f32;
        let sy = 8.0 / H as f32;
        let bx = -1.0 + sx;
        let by = -1.0 + sy;
        unsafe {
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_STENCIL_TEST);
            (gl.disable)(GL_SCISSOR_TEST);
            (gl.disable)(GL_BLEND);
            (gl.disable)(GL_CULL_FACE);
            (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (gl.viewport)(0, 0, W, H);
            (gl.use_program)(self.chain_prog);
            (gl.uniform4fv)(self.u_pos, 1, [sx, sy, bx, by].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.uniform4fv)(self.u_s01, 1, [uvs[0][0], uvs[0][1], uvs[1][0], uvs[1][1]].as_ptr());
            (gl.uniform4fv)(self.u_s2s, 1, [uvs[2][0], uvs[2][1], 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_mix, 1, [mix_v[0], mix_v[1], mix_v[2], 0.0].as_ptr());
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, prev_tex);
            (gl.uniform1i)(self.u_prev, 0);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);
        }
    }

    fn read_stamp(&self, gl: &GlFns, slot: usize) -> [u8; 3] {
        let mut px = [0u8; 8 * 8 * 4];
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[slot % RING_LEN]);
            (gl.pixel_storei)(GL_PACK_ALIGNMENT, 1);
            (gl.read_pixels)(0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, px.as_mut_ptr().cast());
        }
        let i = (4 * 8 + 4) * 4;
        [px[i], px[i + 1], px[i + 2]]
    }

    fn read_pixel(&self, gl: &GlFns, slot: usize, x: i32, y: i32) -> [u8; 3] {
        let mut px = [0u8; 4];
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[slot % RING_LEN]);
            (gl.pixel_storei)(GL_PACK_ALIGNMENT, 1);
            (gl.read_pixels)(
                x.clamp(0, W - 1),
                y.clamp(0, H - 1),
                1,
                1,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                px.as_mut_ptr().cast(),
            );
        }
        [px[0], px[1], px[2]]
    }

    fn read_preview(&self, gl: &GlFns, slot: usize) -> Vec<u8> {
        let mut rgba = vec![0u8; (W * H * 4) as usize];
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[slot % RING_LEN]);
            (gl.pixel_storei)(GL_PACK_ALIGNMENT, 1);
            (gl.read_pixels)(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, rgba.as_mut_ptr().cast());
        }
        downsample_rgba_to_rgb24_topdown(&rgba, W as usize, H as usize)
    }

    fn verify_ring_link(&self, gl: &GlFns, last_slot: usize, last_seq: u64) -> bool {
        let links = (last_seq as usize).min(RING_LEN - 1);
        for back in 0..links {
            let cur_seq = last_seq - back as u64;
            let cur_slot = (last_slot + RING_LEN - back) % RING_LEN;
            let prev_slot = (cur_slot + RING_LEN - 1) % RING_LEN;
            let actual = self.read_stamp(gl, cur_slot);
            let prev_stamp = self.read_stamp(gl, prev_slot);
            let uvs = cpu_ref::chain_sample_uvs(cur_seq);
            let sample = |uv: [f32; 2]| {
                let x = (uv[0] * W as f32).floor() as i32;
                let y = (uv[1] * H as f32).floor() as i32;
                self.read_pixel(gl, prev_slot, x, y)
            };
            let p1 = sample(uvs[0]);
            let p2 = sample(uvs[1]);
            let p3 = sample(uvs[2]);
            if !cpu_ref::chain_link_valid(actual, prev_stamp, p1, p2, p3, cur_seq) {
                return false;
            }
        }
        links > 0
    }

    fn destroy(&self, gl: &GlFns) {
        unsafe {
            (gl.delete_framebuffers)(RING_LEN as GLsizei, self.fbos.as_ptr());
            (gl.delete_textures)(RING_LEN as GLsizei, self.texs.as_ptr());
            (gl.delete_renderbuffers)(RING_LEN as GLsizei, self.rbs.as_ptr());
            if self.stencils[0] != 0 {
                (gl.delete_renderbuffers)(RING_LEN as GLsizei, self.stencils.as_ptr());
            }
            (gl.delete_program)(self.chain_prog);
            (gl.delete_buffers)(1, &self.quad_vbo);
            (gl.delete_buffers)(1, &self.quad_ebo);
        }
    }
}

fn make_unit_quad(gl: &GlFns) -> (GLuint, GLuint) {
    // Interleaved [x, y, u, v] for 4 corners
    const VERTS: [f32; 16] = [-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0];
    const IDX: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let (mut vbo, mut ebo) = (0, 0);
    unsafe {
        (gl.gen_buffers)(1, &mut vbo);
        (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
        (gl.buffer_data)(
            GL_ARRAY_BUFFER,
            std::mem::size_of_val(&VERTS) as GLsizeiptr,
            VERTS.as_ptr().cast(),
            GL_STATIC_DRAW,
        );
        (gl.gen_buffers)(1, &mut ebo);
        (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
        (gl.buffer_data)(
            GL_ELEMENT_ARRAY_BUFFER,
            std::mem::size_of_val(&IDX) as GLsizeiptr,
            IDX.as_ptr().cast(),
            GL_STATIC_DRAW,
        );
    }
    (vbo, ebo)
}

unsafe fn draw_unit_quad(gl: &GlFns, vbo: GLuint, ebo: GLuint) {
    (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
    (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
    (gl.enable_vertex_attrib_array)(0);
    (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, std::ptr::null());
    (gl.enable_vertex_attrib_array)(1);
    (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);
    (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null());
    (gl.disable_vertex_attrib_array)(0);
    (gl.disable_vertex_attrib_array)(1);
}

fn reset_state(gl: &GlFns) {
    unsafe {
        (gl.disable)(GL_DEPTH_TEST);
        (gl.disable)(GL_STENCIL_TEST);
        (gl.disable)(GL_SCISSOR_TEST);
        (gl.disable)(GL_BLEND);
        (gl.disable)(GL_CULL_FACE);
        (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        (gl.depth_mask)(GL_TRUE);
        (gl.stencil_mask)(0xFF);
        (gl.front_face)(GL_CCW);
        (gl.cull_face)(GL_BACK);
        (gl.viewport)(0, 0, W, H);
    }
}

fn clear_rgba(gl: &GlFns, c: [u8; 4], bits: GLbitfield) {
    unsafe {
        (gl.clear_color)(c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0);
        gl.clear_depth_val(1.0);
        (gl.clear_stencil)(0);
        (gl.clear)(bits);
    }
}

fn make_rgba_tex(gl: &GlFns, w: u32, h: u32, data: &[u8], mipmaps: bool, filter: GLenum, wrap: GLenum) -> GLuint {
    let mut tex = 0;
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(GL_TEXTURE_2D, tex);
        (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
        (gl.tex_image_2d)(
            GL_TEXTURE_2D,
            0,
            GL_RGBA as GLint,
            w as GLsizei,
            h as GLsizei,
            0,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            data.as_ptr().cast(),
        );
        if mipmaps {
            (gl.generate_mipmap)(GL_TEXTURE_2D);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR as GLint);
        } else {
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter as GLint);
        }
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter as GLint);
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap as GLint);
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap as GLint);
    }
    tex
}

fn drain_gl_errors(gl: &GlFns) -> Option<GLenum> {
    let mut first = None;
    for _ in 0..16 {
        let e = unsafe { (gl.get_error)() };
        if e == GL_NO_ERROR {
            break;
        }
        if first.is_none() {
            first = Some(e);
        }
    }
    first
}

// ============================================================================
// Workload Trait & Public Entry Points
// ============================================================================

trait GlesWorkload {
    fn mode(&self) -> TestMode {
        TestMode::Core
    }
    fn per_pass(&self) -> f64;
    /// Draws one pass into `target_fbo` (already bound with viewport 640×480).
    /// Must leave `target_fbo` bound on return so the same-pass 8×8 chain stamp works.
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64);
    /// Draws the verification frame into `target_fbo` and returns CPU-predicted probes.
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe>;
    fn destroy(&mut self, gl: &GlFns);
}

pub fn run_single(
    api: GraphicsApi,
    test: BenchTest,
    seconds: f64,
    warmup: f64,
    allow_software: bool,
    cb: &mut RunCallbacks<'_>,
) -> (Option<ApiInfo>, TestResult) {
    (cb.on_stage)(WorkerStage::Load);
    let mode_default = test.mode_for(api);
    let ctx = match gles_ffi::create_context(api, allow_software) {
        Ok(c) => c,
        Err((en, _)) => {
            return (None, fail_result(test, mode_default, "api_error", "Load", en, None));
        }
    };
    let info = ctx.info.clone();
    let ring = match FboRing::new(&ctx) {
        Ok(r) => r,
        Err(e) => {
            return (Some(info), fail_result(test, mode_default, "api_error", "Load", e, None));
        }
    };
    let mut work = match create_workload(&ctx, test) {
        Ok(w) => w,
        Err(e) => {
            ring.destroy(&ctx.gl);
            return (Some(info), fail_result(test, mode_default, "shader_error", "Load", e, None));
        }
    };
    let mode = work.mode();
    let fault = injected_fault();
    let skip_pass_fault = fault.as_deref() == Some("skip_pass");

    // Warm-up
    (cb.on_stage)(WorkerStage::Warmup);
    let warm_start = Instant::now();
    let mut batch: u32 = 1;
    let mut seq: u64 = 0;
    let mut last_slot: usize = 0;
    let mut last_preview = Instant::now();

    loop {
        let t = run_batch(&ctx, &ring, work.as_mut(), batch, &mut seq, &mut last_slot, false);
        if last_preview.elapsed().as_millis() >= 250 {
            let prev = ring.read_preview(&ctx.gl, last_slot);
            (cb.on_preview)(&prev);
            last_preview = Instant::now();
        }
        if t < BATCH_TARGET * 0.5 && batch < MAX_BATCH && warm_start.elapsed().as_secs_f64() < warmup {
            batch = (batch * 2).min(MAX_BATCH);
        } else if warm_start.elapsed().as_secs_f64() >= warmup {
            let n = (batch as f64 * BATCH_TARGET / t.max(1e-6)).round();
            batch = n.clamp(1.0, MAX_BATCH as f64) as u32;
            break;
        }
    }

    // Measure
    (cb.on_stage)(WorkerStage::Measure);
    let mut timed = 0.0f64;
    let mut passes = 0u64;
    let mut batch_ms = Vec::new();
    let mut batch_stamps: Vec<[u8; 3]> = Vec::new();

    while timed < seconds {
        let n = batch;
        let t = run_batch(&ctx, &ring, work.as_mut(), n, &mut seq, &mut last_slot, skip_pass_fault);
        let stamp = ring.read_stamp(&ctx.gl, last_slot);
        batch_stamps.push(stamp);
        timed += t;
        passes += n as u64;
        batch_ms.push(t * 1000.0 / n as f64);

        let prog = (timed / seconds.max(1e-6)).min(1.0) as f32;
        let live = Some(work.per_pass() * passes as f64 / timed.max(1e-9));
        (cb.on_progress)(prog, live, batch, seq);
        if last_preview.elapsed().as_millis() >= 250 {
            let prev = ring.read_preview(&ctx.gl, last_slot);
            (cb.on_preview)(&prev);
            last_preview = Instant::now();
        }
    }

    // Verify 4-FBO ring chain before running the clean Probe pass
    let chain_live = cpu_ref::chain_batches_live(&batch_stamps);
    let ring_link_ok = seq >= 2 && ring.verify_ring_link(&ctx.gl, last_slot, seq - 1);
    let chain_ok = chain_live && ring_link_ok;

    // Probe
    (cb.on_stage)(WorkerStage::Probe);
    let probe_slot = (last_slot + 1) % RING_LEN;
    ring.bind_slot(&ctx.gl, probe_slot);
    reset_state(&ctx.gl);
    let _ = drain_gl_errors(&ctx.gl);
    let probes = work.probe(&ctx, ring.fbos[probe_slot]);
    unsafe { (ctx.gl.finish)() };
    let gl_err = drain_gl_errors(&ctx.gl);
    let check = cpu_ref::evaluate_probes(&probes, chain_ok, |x, y| ring.read_pixel(&ctx.gl, probe_slot, x, y));

    // Send final preview of the verification frame
    let final_prev = ring.read_preview(&ctx.gl, probe_slot);
    (cb.on_preview)(&final_prev);

    let per_pass = work.per_pass();
    work.destroy(&ctx.gl);
    ring.destroy(&ctx.gl);

    (cb.on_stage)(WorkerStage::Done);
    if let Some(err) = gl_err {
        return (
            Some(info),
            fail_result(
                test,
                mode,
                "api_error",
                "Probe",
                format!("OpenGL error 0x{err:x} reported during probe"),
                Some(check),
            ),
        );
    }
    (Some(info), build_pass_or_fail_result(test, mode, per_pass, passes, timed, &batch_ms, check))
}

fn run_batch(
    ctx: &GlContext,
    ring: &FboRing,
    work: &mut dyn GlesWorkload,
    n: u32,
    seq: &mut u64,
    last_slot: &mut usize,
    skip_pass_fault: bool,
) -> f64 {
    let gl = &ctx.gl;
    // Sync before batch start via 1px readback + glFinish
    let _ = ring.read_pixel(gl, *last_slot, 0, 0);
    unsafe { (gl.finish)() };

    let start = Instant::now();
    for k in 0..n {
        let cur_seq = *seq;
        let slot = (cur_seq as usize) % RING_LEN;
        *last_slot = slot;
        *seq += 1;
        // Fault injection: skip intermediate passes to prove 4-FBO ring catches it!
        if skip_pass_fault && ((n > 1 && k + 1 < n) || (n == 1 && cur_seq % 2 == 1)) {
            continue;
        }
        ring.bind_slot(gl, slot);
        reset_state(gl);
        work.pass(ctx, ring.fbos[slot], cur_seq);
        ring.stamp_in_pass(gl, slot, cur_seq);
    }
    // Batch-end 8×8 readback acts as true hardware fence even if driver ignores glFinish
    let _ = ring.read_stamp(gl, *last_slot);
    unsafe { (gl.finish)() };
    start.elapsed().as_secs_f64()
}

pub fn run_stress(
    api: GraphicsApi,
    seconds: f64,
    allow_software: bool,
    on_sample: &mut dyn FnMut(f64, f64),
    on_preview: &mut dyn FnMut(&[u8]),
) -> Result<(ApiInfo, f64, u64), String> {
    let ctx = gles_ffi::create_context(api, allow_software).map_err(|(en, _)| en)?;
    let info = ctx.info.clone();
    let ring = FboRing::new(&ctx)?;
    let mut work = create_workload(&ctx, BenchTest::Basic(TestId::Scene))?;
    let mut seq = 0u64;
    let mut last_slot = 0usize;
    let mut batch = 2u32;
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 0.8 {
        let t = run_batch(&ctx, &ring, work.as_mut(), batch, &mut seq, &mut last_slot, false);
        if t < 0.05 && batch < 256 {
            batch *= 2;
        }
    }
    let mut timed = 0.0;
    let mut total_passes = 0u64;
    let mut win_t = 0.0;
    let mut win_p = 0u64;
    let mut last_prev = Instant::now();
    while timed < seconds {
        let t = run_batch(&ctx, &ring, work.as_mut(), batch, &mut seq, &mut last_slot, false);
        timed += t;
        total_passes += batch as u64;
        win_t += t;
        win_p += batch as u64;
        if win_t >= 5.0 || timed >= seconds {
            on_sample(timed, win_p as f64 / win_t.max(1e-9));
            win_t = 0.0;
            win_p = 0;
        }
        if last_prev.elapsed().as_millis() >= 250 {
            on_preview(&ring.read_preview(&ctx.gl, last_slot));
            last_prev = Instant::now();
        }
    }
    work.destroy(&ctx.gl);
    ring.destroy(&ctx.gl);
    Ok((info, timed, total_passes))
}

fn create_workload(ctx: &GlContext, test: BenchTest) -> Result<Box<dyn GlesWorkload>, String> {
    match test {
        BenchTest::Basic(TestId::Fill) => Ok(Box::new(BasicFill::new(ctx)?)),
        BenchTest::Basic(TestId::Alu) => Ok(Box::new(SimpleQuadWork::new(
            ctx,
            sh::BASIC_ALU_FS,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 512) as f32 * 0.05, W as f32 / H as f32, 0.0, 0.0],
            [0.0, W as f32 / H as f32, 0.0, 0.0],
            cpu_ref::basic_alu_probes(),
            TestMode::Core,
        )?)),
        BenchTest::Basic(TestId::Geom) => Ok(Box::new(BasicGeom::new(ctx)?)),
        BenchTest::Basic(TestId::Batch) => Ok(Box::new(BasicBatch::new(ctx)?)),
        BenchTest::Basic(TestId::Tex) => Ok(Box::new(BasicTex::new(ctx)?)),
        BenchTest::Basic(TestId::Scene) => Ok(Box::new(BasicScene::new(ctx)?)),

        BenchTest::Full(FullTestId::AluFp32Trans) => Ok(Box::new(SimpleQuadWork::new(
            ctx,
            sh::G1_TRANS_FS,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.01, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g1_fp32_trans_probes(ctx.info.api),
            TestMode::Core,
        )?)),
        BenchTest::Full(FullTestId::AluFp32Special) => Ok(Box::new(SimpleQuadWork::new(
            ctx,
            sh::G1_SPECIAL_FS,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.01, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g1_fp32_special_probes(),
            TestMode::Core,
        )?)),
        BenchTest::Full(FullTestId::CfBranchDiv) => Ok(Box::new(SimpleQuadWork::new(
            ctx,
            sh::G2_BRANCH_FS,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.013, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g2_branch_div_probes(),
            TestMode::Core,
        )?)),
        BenchTest::Full(FullTestId::CfLoopDynamic) => {
            if ctx.dialect.is_es2() {
                Ok(Box::new(SimpleQuadWork::new(
                    ctx,
                    sh::G2_LOOP_ES2_FS,
                    (W * H) as f64 / 1e6,
                    |seq| [20.0 + (seq % 9) as f32, 0.0, 0.0, 0.0],
                    [24.0, 0.0, 0.0, 0.0],
                    cpu_ref::g2_loop_dynamic_probes(),
                    TestMode::Reduced,
                )?))
            } else {
                Ok(Box::new(SimpleQuadWork::new_raw_es3(
                    ctx,
                    sh::G2_LOOP_ES3_FS,
                    (W * H) as f64 / 1e6,
                    |seq| [20.0 + (seq % 9) as f32, 0.0, 0.0, 0.0],
                    [24.0, 0.0, 0.0, 0.0],
                    cpu_ref::g2_loop_dynamic_probes(),
                    TestMode::Core,
                )?))
            }
        }
        BenchTest::Full(FullTestId::CfFuncInout) => Ok(Box::new(SimpleQuadWork::new(
            ctx,
            sh::G3_FUNC_FS,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.017, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g3_func_inout_probes(),
            TestMode::Core,
        )?)),
        BenchTest::Full(FullTestId::CfTernarySelect) => Ok(Box::new(SimpleQuadWork::new(
            ctx,
            sh::G3_TERNARY_FS,
            (W * H) as f64 / 1e6,
            |seq| [(seq % 256) as f32 * 0.019, 0.0, 0.0, 0.0],
            [0.0; 4],
            cpu_ref::g3_ternary_select_probes(),
            TestMode::Core,
        )?)),
        BenchTest::Full(FullTestId::CfPreprocessor) => {
            let fs = sh::g3_preprocessor_fs(ctx.dialect);
            Ok(Box::new(SimpleQuadWork::new_full_fs(
                ctx,
                &fs,
                (W * H) as f64 / 1e6,
                |seq| [(seq % 256) as f32 * 0.023, 0.0, 0.0, 0.0],
                [0.0; 4],
                cpu_ref::g3_preprocessor_probes(),
                TestMode::Core,
            )?))
        }
        BenchTest::Full(FullTestId::AluIntArith) => Ok(Box::new(G4IntArith::new(ctx)?)),
        BenchTest::Full(FullTestId::AluBitwisePack) => {
            let fs = sh::g4_bitwise_fs(ctx.dialect);
            Ok(Box::new(SimpleQuadWork::new_full_fs(
                ctx,
                &fs,
                (W * H) as f64 / 1e6,
                |seq| [(seq % 64) as f32, 0.0, 0.0, 0.0],
                [0.0; 4],
                cpu_ref::g4_bitwise_pack_probes(),
                TestMode::Core,
            )?))
        }
        BenchTest::Full(FullTestId::MemUboStd140) => Ok(Box::new(G5UboStd140::new(ctx)?)),
        BenchTest::Full(FullTestId::MemSkinningBones) => Ok(Box::new(G5Skinning::new(ctx)?)),
        BenchTest::Full(FullTestId::TexMultiSampler) => Ok(Box::new(G6MultiSampler::new(ctx)?)),
        BenchTest::Full(FullTestId::TexFormatsSwizzle) => Ok(Box::new(G6FormatsSwizzle::new(ctx)?)),
        BenchTest::Full(FullTestId::TexMipmapLod) => Ok(Box::new(G6MipmapLod::new(ctx)?)),
        BenchTest::Full(FullTestId::RopBlendModes) => Ok(Box::new(G7BlendModes::new(ctx)?)),
        BenchTest::Full(FullTestId::RopStencilScissor) => Ok(Box::new(G7StencilScissor::new(ctx)?)),
        BenchTest::Full(FullTestId::RopDiscardDeriv) => Ok(Box::new(G7DiscardDeriv::new(ctx)?)),
        BenchTest::Full(FullTestId::FboMrtBlit) => Ok(Box::new(G8MrtBlit::new(ctx)?)),
        BenchTest::Full(FullTestId::FboKeepLoad) => Ok(Box::new(G8KeepLoad::new(ctx)?)),
        BenchTest::Full(FullTestId::GeomInstancingId) => Ok(Box::new(G9InstancingId::new(ctx)?)),
        BenchTest::Full(FullTestId::GeomIndexedRestart) => Ok(Box::new(G9IndexedRestart::new(ctx)?)),
    }
}

// ============================================================================
// Reusable Full-Screen Quad Workload (Basic ALU, G1, G2, G3, G4.2)
// ============================================================================

struct SimpleQuadWork {
    prog: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    per_pass: f64,
    param_fn: fn(u64) -> [f32; 4],
    probe_params: [f32; 4],
    probes: Vec<Probe>,
    mode: TestMode,
}

impl SimpleQuadWork {
    fn new(
        ctx: &GlContext,
        fs_body: &str,
        per_pass: f64,
        param_fn: fn(u64) -> [f32; 4],
        probe_params: [f32; 4],
        probes: Vec<Probe>,
        mode: TestMode,
    ) -> Result<Self, String> {
        let fs = format!("{}{fs_body}", sh::fs_header(ctx.dialect));
        Self::new_full_fs(ctx, &fs, per_pass, param_fn, probe_params, probes, mode)
    }

    fn new_raw_es3(
        ctx: &GlContext,
        fs_body: &str,
        per_pass: f64,
        param_fn: fn(u64) -> [f32; 4],
        probe_params: [f32; 4],
        probes: Vec<Probe>,
        mode: TestMode,
    ) -> Result<Self, String> {
        let fs = format!("{}{fs_body}", sh::fs_es3_raw_header(ctx.dialect));
        Self::new_full_fs(ctx, &fs, per_pass, param_fn, probe_params, probes, mode)
    }

    fn new_full_fs(
        ctx: &GlContext,
        fs_full: &str,
        per_pass: f64,
        param_fn: fn(u64) -> [f32; 4],
        probe_params: [f32; 4],
        probes: Vec<Probe>,
        mode: TestMode,
    ) -> Result<Self, String> {
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let prog = ctx.gl.compile_program(&vs, fs_full, &[(0, "aPos"), (1, "aUv")])?;
        let (vbo, ebo) = make_unit_quad(&ctx.gl);
        Ok(Self {
            u_pos: ctx.gl.uloc(prog, c"uPosScaleBias"),
            u_uv: ctx.gl.uloc(prog, c"uUvLayer"),
            u_z: ctx.gl.uloc(prog, c"uZ"),
            u_params: ctx.gl.uloc(prog, c"uParams"),
            prog,
            vbo,
            ebo,
            per_pass,
            param_fn,
            probe_params,
            probes,
            mode,
        })
    }

    fn draw_params(&self, gl: &GlFns, params: [f32; 4]) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            if self.u_params >= 0 {
                (gl.uniform4fv)(self.u_params, 1, params.as_ptr());
            }
            draw_unit_quad(gl, self.vbo, self.ebo);
        }
    }
}

impl GlesWorkload for SimpleQuadWork {
    fn mode(&self) -> TestMode {
        self.mode
    }
    fn per_pass(&self) -> f64 {
        self.per_pass
    }
    fn pass(&mut self, ctx: &GlContext, _target_fbo: GLuint, seq: u64) {
        self.draw_params(&ctx.gl, (self.param_fn)(seq));
    }
    fn probe(&mut self, ctx: &GlContext, _target_fbo: GLuint) -> Vec<Probe> {
        self.draw_params(&ctx.gl, self.probe_params);
        self.probes.clone()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// Basic 1: Fill Rate
// ============================================================================

struct BasicFill {
    prog: GLuint,
    tex: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_tex: GLint,
    u_tint: GLint,
}

impl BasicFill {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::BASIC_FILL_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let mut data = Vec::with_capacity((cpu_ref::FILL_SIZE * cpu_ref::FILL_SIZE * 4) as usize);
        for y in 0..cpu_ref::FILL_SIZE {
            for x in 0..cpu_ref::FILL_SIZE {
                data.extend_from_slice(&cpu_ref::fill_texel(x, y));
            }
        }
        let tex = make_rgba_tex(gl, cpu_ref::FILL_SIZE, cpu_ref::FILL_SIZE, &data, false, GL_LINEAR, GL_REPEAT);
        let (vbo, ebo) = make_unit_quad(gl);
        Ok(Self {
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_tex: gl.uloc(prog, c"uTex"),
            u_tint: gl.uloc(prog, c"uTint"),
            prog,
            tex,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, layer_fn: impl Fn(u32) -> [f32; 4]) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.enable)(GL_BLEND);
            (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex);
            (gl.uniform1i)(self.u_tex, 0);
            for l in 0..cpu_ref::FILL_LAYERS {
                let tint = cpu_ref::fill_layer_tint(l);
                let layer = layer_fn(l);
                (gl.uniform4fv)(self.u_uv, 1, layer.as_ptr());
                (gl.uniform4fv)(self.u_tint, 1, [tint[0], tint[1], tint[2], cpu_ref::FILL_ALPHA].as_ptr());
                draw_unit_quad(gl, self.vbo, self.ebo);
            }
            (gl.disable)(GL_BLEND);
        }
    }
}

impl GlesWorkload for BasicFill {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * cpu_ref::FILL_LAYERS as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        let t = (seq % 4096) as f32 / 4096.0;
        self.draw(&ctx.gl, |l| {
            let lf = l as f32;
            [
                cpu_ref::hash(l * 31 + 1) + t * (1.3 + 0.21 * lf),
                cpu_ref::hash(l * 17 + 5) - t * (0.7 + 0.17 * lf),
                1.6 + 0.12 * lf,
                1.2 + 0.09 * lf,
            ]
        });
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        let size = cpu_ref::FILL_SIZE as f32;
        self.draw(&ctx.gl, |l| {
            let (ox, oy) = cpu_ref::fill_probe_offsets(l);
            [ox as f32 / size, oy as f32 / size, W as f32 / size, H as f32 / size]
        });
        cpu_ref::fill_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(1, &self.tex);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// Basic 3: 3D Instanced Geometry (+ Shared Rocks helper)
// ============================================================================

struct GlesRocks {
    prog: GLuint,
    pos_vbo: GLuint,
    nrm_vbo: GLuint,
    off_vbo: GLuint,
    col_vbo: GLuint,
    ebo: GLuint,
    idx_count: GLsizei,
    instances: Vec<cpu_ref::RockInstance>,
    instanced: bool,
    tris: usize,
    u_vp: GLint,
    u_time: GLint,
    u_eye: GLint,
    u_sky: GLint,
    u_inst_off: GLint,
    u_inst_col: GLint,
}

impl GlesRocks {
    fn new(ctx: &GlContext, segments: u32, rings: u32, instances: Vec<cpu_ref::RockInstance>) -> Result<Self, String> {
        let gl = &ctx.gl;
        let instanced = ctx.has_instancing;
        let vs_body = if instanced { sh::ROCK_INST_VS } else { sh::ROCK_UNIFORM_VS };
        let vs = format!("{}{vs_body}", sh::vs_header(ctx.dialect));
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::ROCK_FS);
        let prog = if instanced {
            gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aNrm"), (2, "aInstOffset"), (3, "aInstColor")])?
        } else {
            gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aNrm")])?
        };
        let (pos, nrm, idx) = cpu_ref::rock_mesh(segments, rings, 7);
        let offsets: Vec<f32> = instances.iter().flat_map(|i| i.0).collect();
        let colors: Vec<f32> = instances.iter().flat_map(|i| i.1).collect();
        let mut bufs = [0u32; 5];
        unsafe {
            (gl.gen_buffers)(5, bufs.as_mut_ptr());
            let up = |b: GLuint, data: &[f32]| {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, b);
                (gl.buffer_data)(
                    GL_ARRAY_BUFFER,
                    std::mem::size_of_val(data) as GLsizeiptr,
                    data.as_ptr().cast(),
                    GL_STATIC_DRAW,
                );
            };
            up(bufs[0], &pos);
            up(bufs[1], &nrm);
            up(bufs[2], &offsets);
            up(bufs[3], &colors);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[4]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(idx.as_slice()) as GLsizeiptr,
                idx.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        let tris = idx.len() / 3 * instances.len();
        Ok(Self {
            u_vp: gl.uloc(prog, c"uViewProj"),
            u_time: gl.uloc(prog, c"uTime"),
            u_eye: gl.uloc(prog, c"uEye"),
            u_sky: gl.uloc(prog, c"uSky"),
            u_inst_off: gl.uloc(prog, c"uInstOffset"),
            u_inst_col: gl.uloc(prog, c"uInstColor"),
            prog,
            pos_vbo: bufs[0],
            nrm_vbo: bufs[1],
            off_vbo: bufs[2],
            col_vbo: bufs[3],
            ebo: bufs[4],
            idx_count: idx.len() as GLsizei,
            instances,
            instanced,
            tris,
        })
    }

    fn draw(&self, ctx: &GlContext, vp: &cpu_ref::Mat4, eye: [f32; 3], angle: f32, fog: f32) {
        let gl = &ctx.gl;
        let sky = cpu_ref::SKY_BG.map(|c| c as f32 / 255.0);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform_matrix4fv)(self.u_vp, 1, GL_FALSE, vp.as_ptr());
            (gl.uniform4fv)(self.u_time, 1, [angle, 0.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_eye, 1, [eye[0], eye[1], eye[2], fog].as_ptr());
            (gl.uniform4fv)(self.u_sky, 1, sky.as_ptr());

            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.pos_vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.nrm_vbo);
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);

            if self.instanced {
                if let (Some(draw_inst), Some(div)) = (gl.draw_elements_instanced, gl.vertex_attrib_divisor) {
                    (gl.bind_buffer)(GL_ARRAY_BUFFER, self.off_vbo);
                    (gl.enable_vertex_attrib_array)(2);
                    (gl.vertex_attrib_pointer)(2, 4, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
                    div(2, 1);
                    (gl.bind_buffer)(GL_ARRAY_BUFFER, self.col_vbo);
                    (gl.enable_vertex_attrib_array)(3);
                    (gl.vertex_attrib_pointer)(3, 4, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
                    div(3, 1);
                    draw_inst(
                        GL_TRIANGLES,
                        self.idx_count,
                        GL_UNSIGNED_SHORT,
                        std::ptr::null(),
                        self.instances.len() as GLsizei,
                    );
                    div(2, 0);
                    div(3, 0);
                    (gl.disable_vertex_attrib_array)(2);
                    (gl.disable_vertex_attrib_array)(3);
                }
            } else {
                for (off, col) in &self.instances {
                    (gl.uniform4fv)(self.u_inst_off, 1, off.as_ptr());
                    (gl.uniform4fv)(self.u_inst_col, 1, col.as_ptr());
                    (gl.draw_elements)(GL_TRIANGLES, self.idx_count, GL_UNSIGNED_SHORT, std::ptr::null());
                }
            }
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }

    fn destroy(&self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(5, [self.pos_vbo, self.nrm_vbo, self.off_vbo, self.col_vbo, self.ebo].as_ptr());
        }
    }
}

struct BasicGeom {
    rocks: GlesRocks,
}

impl BasicGeom {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        Ok(Self { rocks: GlesRocks::new(ctx, 16, 12, cpu_ref::geom_instances())? })
    }
    fn draw(&self, ctx: &GlContext, angle: f32) {
        let gl = &ctx.gl;
        clear_rgba(gl, cpu_ref::SKY_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        let vp = cpu_ref::view_proj_gl(cpu_ref::GEOM_EYE, cpu_ref::GEOM_TARGET, cpu_ref::GEOM_FOV, W as f32 / H as f32);
        unsafe {
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.enable)(GL_CULL_FACE);
        }
        self.rocks.draw(ctx, &vp, cpu_ref::GEOM_EYE, angle, 0.0);
        unsafe {
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_CULL_FACE);
        }
    }
}

impl GlesWorkload for BasicGeom {
    fn mode(&self) -> TestMode {
        if self.rocks.instanced {
            TestMode::Core
        } else {
            TestMode::Reduced
        }
    }
    fn per_pass(&self) -> f64 {
        self.rocks.tris as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(ctx, (seq % 720) as f32 * std::f32::consts::TAU / 720.0);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(ctx, 0.0);
        cpu_ref::geom_probes(&self.rocks.instances)
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.rocks.destroy(gl);
    }
}

// ============================================================================
// Basic 4: 2D Batching (3,584 dynamic verts, 32 scissor regions)
// ============================================================================

struct BasicBatch {
    prog: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    verts: Vec<f32>,
}

impl BasicBatch {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])?;
        let mut indices: Vec<u16> = Vec::with_capacity((cpu_ref::BATCH_QUADS * 6) as usize);
        for q in 0..cpu_ref::BATCH_QUADS as u16 {
            let b = q * 4;
            indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let (mut vbo, mut ebo) = (0, 0);
        unsafe {
            (gl.gen_buffers)(1, &mut vbo);
            (gl.gen_buffers)(1, &mut ebo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(indices.as_slice()) as GLsizeiptr,
                indices.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self { prog, vbo, ebo, verts: Vec::with_capacity((cpu_ref::BATCH_QUADS * 4 * 7) as usize) })
    }

    fn draw(&mut self, gl: &GlFns, seed: u32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        let nx = |x: f32| x / W as f32 * 2.0 - 1.0;
        let ny = |y: f32| 1.0 - y / H as f32 * 2.0;
        unsafe {
            (gl.use_program)(self.prog);
            (gl.enable)(GL_SCISSOR_TEST);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.enable_vertex_attrib_array)(1);
            for r in 0..cpu_ref::BATCH_REGIONS {
                let (rx, ry, rw, rh) = cpu_ref::batch_region(r);
                (gl.scissor)(rx, H - ry - rh, rw, rh);
                self.verts.clear();
                for q in 0..cpu_ref::BATCH_QUADS {
                    let (x, y, w, h, c) = cpu_ref::batch_quad(seed, r, q);
                    let [cr, cg, cb] = c.map(|v| v as f32 / 255.0);
                    let (x0, y0, x1, y1) = (nx(x), ny(y), nx(x + w), ny(y + h));
                    for (px, py) in [(x0, y0), (x0, y1), (x1, y1), (x1, y0)] {
                        self.verts.extend_from_slice(&[px, py, 0.0, cr, cg, cb, 1.0]);
                    }
                }
                (gl.buffer_data)(
                    GL_ARRAY_BUFFER,
                    std::mem::size_of_val(self.verts.as_slice()) as GLsizeiptr,
                    self.verts.as_ptr().cast(),
                    GL_DYNAMIC_DRAW,
                );
                (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
                (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
                (gl.draw_elements)(
                    GL_TRIANGLES,
                    (cpu_ref::BATCH_QUADS * 6) as GLsizei,
                    GL_UNSIGNED_SHORT,
                    std::ptr::null(),
                );
            }
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
            (gl.disable)(GL_SCISSOR_TEST);
        }
    }
}

impl GlesWorkload for BasicBatch {
    fn per_pass(&self) -> f64 {
        (cpu_ref::BATCH_REGIONS * cpu_ref::BATCH_QUADS * 4) as f64 / 1000.0
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 65_536) as u32);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0);
        cpu_ref::batch_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// Basic 5: Texture Bandwidth
// ============================================================================

struct BasicTex {
    prog: GLuint,
    tex_a: GLuint,
    tex_b: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_ta: GLint,
    u_tb: GLint,
    u_scale: GLint,
    u_off_a: GLint,
    u_off_b: GLint,
}

impl BasicTex {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::BASIC_TEX_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let gen = |f: fn(u32, u32) -> [u8; 4]| {
            let mut d = Vec::with_capacity((cpu_ref::TEX_SIZE * cpu_ref::TEX_SIZE * 4) as usize);
            for y in 0..cpu_ref::TEX_SIZE {
                for x in 0..cpu_ref::TEX_SIZE {
                    d.extend_from_slice(&f(x, y));
                }
            }
            make_rgba_tex(gl, cpu_ref::TEX_SIZE, cpu_ref::TEX_SIZE, &d, true, GL_LINEAR, GL_REPEAT)
        };
        let tex_a = gen(cpu_ref::tex_a_texel);
        let tex_b = gen(cpu_ref::tex_b_texel);
        let (vbo, ebo) = make_unit_quad(gl);
        Ok(Self {
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_ta: gl.uloc(prog, c"uTexA"),
            u_tb: gl.uloc(prog, c"uTexB"),
            u_scale: gl.uloc(prog, c"uScale"),
            u_off_a: gl.uloc(prog, c"uOffA"),
            u_off_b: gl.uloc(prog, c"uOffB"),
            prog,
            tex_a,
            tex_b,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, scale: [f32; 4], off_a: [f32; 4], off_b: [f32; 4]) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.uniform4fv)(self.u_scale, 1, scale.as_ptr());
            (gl.uniform4fv)(self.u_off_a, 1, off_a.as_ptr());
            (gl.uniform4fv)(self.u_off_b, 1, off_b.as_ptr());
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_a);
            (gl.uniform1i)(self.u_ta, 0);
            (gl.active_texture)(GL_TEXTURE0 + 1);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_b);
            (gl.uniform1i)(self.u_tb, 1);
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.active_texture)(GL_TEXTURE0);
        }
    }
}

impl GlesWorkload for BasicTex {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * 4.0 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        let t = (seq % 997) as f32;
        let (sx, sy) = (W as f32 * 1.6 / cpu_ref::TEX_SIZE as f32, H as f32 * 1.6 / cpu_ref::TEX_SIZE as f32);
        self.draw(
            &ctx.gl,
            [sx, sy, sx * 1.07, sy * 1.07],
            [t * 0.0137, t * 0.0071, 0.31 + t * 0.0093, 0.62 - t * 0.0057],
            [0.17 - t * 0.0061, 0.44 + t * 0.0113, 0.83 + t * 0.0049, 0.08 + t * 0.0089],
        );
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        let size = cpu_ref::TEX_SIZE as f32;
        let o = |i: usize| [cpu_ref::TEX_PROBE_OFFS[i].0 as f32 / size, cpu_ref::TEX_PROBE_OFFS[i].1 as f32 / size];
        let (sx, sy) = (W as f32 / size, H as f32 / size);
        self.draw(
            &ctx.gl,
            [sx, sy, sx, sy],
            [o(0)[0], o(0)[1], o(1)[0], o(1)[1]],
            [o(2)[0], o(2)[1], o(3)[0], o(3)[1]],
        );
        cpu_ref::tex_bw_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(1, &self.tex_a);
            (gl.delete_textures)(1, &self.tex_b);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// Basic 6: Combined Scene (Ground + 64 Rocks + 320 Additive Sparks + HUD)
// ============================================================================

struct BasicScene {
    rocks: GlesRocks,
    ground_prog: GLuint,
    ground_vbo: GLuint,
    ground_ebo: GLuint,
    g_vp: GLint,
    g_eye: GLint,
    g_sky: GLint,
    solid_prog: GLuint,
    dyn_vbo: GLuint,
    dyn_ebo: GLuint,
    verts: Vec<f32>,
}

impl BasicScene {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let rocks = GlesRocks::new(ctx, 14, 10, cpu_ref::scene_instances())?;
        let gvs = format!("{}{}", sh::vs_header(ctx.dialect), sh::GROUND_VS);
        let gfs = format!("{}{}", sh::fs_header(ctx.dialect), sh::GROUND_FS);
        let ground_prog = gl.compile_program(&gvs, &gfs, &[(0, "aPos")])?;
        let svs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let sfs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let solid_prog = gl.compile_program(&svs, &sfs, &[(0, "aPos"), (1, "aColor")])?;

        let s = 40.0f32;
        let gpos: [f32; 12] = [-s, 0.0, -s, s, 0.0, -s, s, 0.0, s, -s, 0.0, s];
        let gidx: [u16; 6] = [0, 2, 1, 0, 3, 2];
        let max_quads = (cpu_ref::SCENE_PARTICLES + 24) as u16;
        let mut didx = Vec::with_capacity(max_quads as usize * 6);
        for q in 0..max_quads {
            let b = q * 4;
            didx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let mut bufs = [0u32; 4];
        unsafe {
            (gl.gen_buffers)(4, bufs.as_mut_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[0]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&gpos) as GLsizeiptr,
                gpos.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[1]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(&gidx) as GLsizeiptr,
                gidx.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[3]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(didx.as_slice()) as GLsizeiptr,
                didx.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self {
            g_vp: gl.uloc(ground_prog, c"uViewProj"),
            g_eye: gl.uloc(ground_prog, c"uEye"),
            g_sky: gl.uloc(ground_prog, c"uSky"),
            rocks,
            ground_prog,
            ground_vbo: bufs[0],
            ground_ebo: bufs[1],
            solid_prog,
            dyn_vbo: bufs[2],
            dyn_ebo: bufs[3],
            verts: Vec::with_capacity(max_quads as usize * 4 * 7),
        })
    }

    fn push_rect(verts: &mut Vec<f32>, x: f32, y_top: f32, rw: f32, rh: f32, c: [f32; 4]) {
        let x0 = x / W as f32 * 2.0 - 1.0;
        let x1 = (x + rw) / W as f32 * 2.0 - 1.0;
        let y0 = 1.0 - y_top / H as f32 * 2.0;
        let y1 = 1.0 - (y_top + rh) / H as f32 * 2.0;
        for (px, py) in [(x0, y0), (x0, y1), (x1, y1), (x1, y0)] {
            verts.extend_from_slice(&[px, py, 0.0, c[0], c[1], c[2], c[3]]);
        }
    }

    fn draw_2d(&self, gl: &GlFns, count_quads: usize) {
        unsafe {
            (gl.use_program)(self.solid_prog);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.dyn_vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(self.verts.as_slice()) as GLsizeiptr,
                self.verts.as_ptr().cast(),
                GL_DYNAMIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.dyn_ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.draw_elements)(GL_TRIANGLES, (count_quads * 6) as GLsizei, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }

    fn render(&mut self, ctx: &GlContext, seq: u64) {
        let gl = &ctx.gl;
        clear_rgba(gl, cpu_ref::SKY_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        let (eye, target) = cpu_ref::scene_camera(seq);
        let vp = cpu_ref::view_proj_gl(eye, target, cpu_ref::SCENE_FOV, W as f32 / H as f32);
        let sky = cpu_ref::SKY_BG.map(|c| c as f32 / 255.0);
        unsafe {
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.enable)(GL_CULL_FACE);
            (gl.use_program)(self.ground_prog);
            (gl.uniform_matrix4fv)(self.g_vp, 1, GL_FALSE, vp.as_ptr());
            (gl.uniform4fv)(self.g_eye, 1, [eye[0], eye[1], eye[2], 1.0].as_ptr());
            (gl.uniform4fv)(self.g_sky, 1, sky.as_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.ground_vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ground_ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
        }
        self.rocks.draw(ctx, &vp, eye, (seq % 720) as f32 * 0.004, 1.0);
        unsafe {
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_CULL_FACE);
            (gl.enable)(GL_BLEND);
            (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE, GL_ONE, GL_ONE);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
        }
        self.verts.clear();
        for n in 0..cpu_ref::SCENE_PARTICLES {
            let speed = 0.6 + 1.4 * cpu_ref::hash3(n, 51, 0);
            let x = (cpu_ref::hash3(n, 52, 0) * 560.0 + seq as f32 * speed) % 560.0;
            let y = 30.0 + (cpu_ref::hash3(n, 53, 0) * 190.0 + seq as f32 * 0.35 * speed) % 190.0;
            let s = 3.0 + 4.0 * cpu_ref::hash3(n, 54, 0);
            let g = (170.0 + 70.0 * cpu_ref::hash3(n, 55, 0)) / 255.0;
            let b = (80.0 + 70.0 * cpu_ref::hash3(n, 56, 0)) / 255.0;
            Self::push_rect(&mut self.verts, x, y, s, s, [1.0, g, b, 150.0 / 255.0]);
        }
        self.draw_2d(gl, cpu_ref::SCENE_PARTICLES as usize);

        unsafe {
            (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        }
        self.verts.clear();
        let [pr, pg, pb] = cpu_ref::HUD_PANEL.map(|c| c as f32 / 255.0);
        Self::push_rect(&mut self.verts, 12.0, H as f32 - 64.0, 220.0, 52.0, [pr, pg, pb, 1.0]);
        Self::push_rect(
            &mut self.verts,
            24.0,
            H as f32 - 52.0,
            120.0,
            10.0,
            [163.0 / 255.0, 230.0 / 255.0, 53.0 / 255.0, 1.0],
        );
        Self::push_rect(&mut self.verts, 12.0, 12.0, 150.0, 30.0, [0.0, 0.0, 0.0, 120.0 / 255.0]);
        for b in 0..10u32 {
            let bh = 8.0 + 34.0 * cpu_ref::hash3(b, (seq / 6) as u32, 61);
            Self::push_rect(
                &mut self.verts,
                440.0 + b as f32 * 19.0,
                H as f32 - 14.0 - bh,
                14.0,
                bh,
                [34.0 / 255.0, 211.0 / 255.0, 238.0 / 255.0, 200.0 / 255.0],
            );
        }
        self.draw_2d(gl, 13);
        unsafe { (gl.disable)(GL_BLEND) };
    }
}

impl GlesWorkload for BasicScene {
    fn mode(&self) -> TestMode {
        if self.rocks.instanced {
            TestMode::Core
        } else {
            TestMode::Reduced
        }
    }
    fn per_pass(&self) -> f64 {
        1.0
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.render(ctx, seq);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.render(ctx, 0);
        cpu_ref::scene_probes(&self.rocks.instances)
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.rocks.destroy(gl);
        unsafe {
            (gl.delete_program)(self.ground_prog);
            (gl.delete_program)(self.solid_prog);
            (gl.delete_buffers)(4, [self.ground_vbo, self.ground_ebo, self.dyn_vbo, self.dyn_ebo].as_ptr());
        }
    }
}

// ============================================================================
// G4.1: 32-bit Integer Arithmetic + Flat VS->FS Int Varying
// ============================================================================

struct G4IntArith {
    prog: GLuint,
    pos_vbo: GLuint,
    cell_vbo: GLuint,
    ebo: GLuint,
    u_params: GLint,
}

impl G4IntArith {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_es3_raw_header(ctx.dialect), sh::G4_INT_VS);
        let fs = format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G4_INT_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aCell")])?;
        let mut pos = Vec::new();
        let mut cell = Vec::new();
        let mut idx = Vec::new();
        for r in 0..4i32 {
            for c in 0..4i32 {
                let x0 = c as f32 * 0.5 - 1.0;
                let x1 = x0 + 0.5;
                let y0 = r as f32 * 0.5 - 1.0;
                let y1 = y0 + 0.5;
                let base = (pos.len() / 2) as u16;
                let flat_id = r * 4 + c;
                for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                    pos.extend_from_slice(&[px, py]);
                    cell.extend_from_slice(&[c, r, flat_id, 0]);
                }
                idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        let mut bufs = [0u32; 3];
        unsafe {
            (gl.gen_buffers)(3, bufs.as_mut_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[0]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(pos.as_slice()) as GLsizeiptr,
                pos.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[1]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(cell.as_slice()) as GLsizeiptr,
                cell.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[2]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(idx.as_slice()) as GLsizeiptr,
                idx.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self { u_params: gl.uloc(prog, c"uParams"), prog, pos_vbo: bufs[0], cell_vbo: bufs[1], ebo: bufs[2] })
    }

    fn draw(&self, gl: &GlFns, seed: i32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_params, 1, [seed as f32, 0.0, 0.0, 0.0].as_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.pos_vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.cell_vbo);
            (gl.enable_vertex_attrib_array)(1);
            if let Some(ip) = gl.vertex_attrib_ipointer {
                ip(1, 4, GL_INT, 0, std::ptr::null());
            }
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            (gl.draw_elements)(GL_TRIANGLES, 16 * 6, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }
}

impl GlesWorkload for G4IntArith {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 64) as i32);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0);
        cpu_ref::g4_int_arith_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(3, [self.pos_vbo, self.cell_vbo, self.ebo].as_ptr());
        }
    }
}

// ============================================================================
// G5.1: 4 KiB std140 UBO Dynamic Indexing (ES2 Reduced: vec4[64])
// ============================================================================

struct G5UboStd140 {
    prog: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    ubo: GLuint,
    es2: bool,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_data: GLint,
    u_params: GLint,
    es2_data: Vec<f32>,
}

impl G5UboStd140 {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let es2 = ctx.dialect.is_es2();
        let (vbo, ebo) = make_unit_quad(gl);
        if es2 {
            let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
            let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::G5_UBO_ES2_FS);
            let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
            let mut d = vec![0.0f32; 64 * 4];
            for i in 0..16 {
                d[i * 4] = 0.15 + 0.75 * cpu_ref::hash(i as u32 * 37 + 1);
                d[i * 4 + 1] = 0.15 + 0.75 * cpu_ref::hash(i as u32 * 53 + 2);
                d[i * 4 + 2] = 0.15 + 0.75 * cpu_ref::hash(i as u32 * 71 + 3);
                d[i * 4 + 3] = 1.0;
            }
            for i in 0..32 {
                d[(16 + i) * 4] = 0.4 + 0.55 * cpu_ref::hash(i as u32 * 89 + 5);
            }
            for i in 0..15 {
                let b = (48 + i) * 4;
                d[b] = 0.10 + 0.15 * cpu_ref::hash(i as u32 * 139 + 19);
                d[b + 1] = 0.10 + 0.15 * cpu_ref::hash(i as u32 * 149 + 23);
                d[b + 2] = 0.10 + 0.15 * cpu_ref::hash(i as u32 * 151 + 29);
                d[b + 3] = 1.0;
            }
            Ok(Self {
                u_pos: gl.uloc(prog, c"uPosScaleBias"),
                u_uv: gl.uloc(prog, c"uUvLayer"),
                u_z: gl.uloc(prog, c"uZ"),
                u_data: gl.uloc(prog, c"uData"),
                u_params: gl.uloc(prog, c"uParams"),
                prog,
                vbo,
                ebo,
                ubo: 0,
                es2: true,
                es2_data: d,
            })
        } else {
            let vs = format!("{}{}", sh::vs_es3_raw_header(ctx.dialect), sh::G5_UBO_ES3_VS);
            let fs = format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G5_UBO_ES3_FS);
            let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
            let mut ubo = 0;
            unsafe {
                (gl.gen_buffers)(1, &mut ubo);
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, ubo);
                let data = cpu_ref::g5_ubo_buffer(0);
                (gl.buffer_data)(GL_UNIFORM_BUFFER, 4096, data.as_ptr().cast(), GL_DYNAMIC_DRAW);
                if let (Some(idx_fn), Some(bind_fn)) = (gl.get_uniform_block_index, gl.uniform_block_binding) {
                    let bi = idx_fn(prog, c"LargeUbo".as_ptr());
                    if bi != GL_INVALID_INDEX {
                        bind_fn(prog, bi, 0);
                    }
                }
            }
            Ok(Self {
                prog,
                vbo,
                ebo,
                ubo,
                es2: false,
                u_pos: -1,
                u_uv: -1,
                u_z: -1,
                u_data: -1,
                u_params: -1,
                es2_data: Vec::new(),
            })
        }
    }

    fn draw(&self, gl: &GlFns, phase: u32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            if self.es2 {
                (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
                (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
                if self.u_z >= 0 {
                    (gl.uniform1f)(self.u_z, 0.0);
                }
                (gl.uniform4fv)(self.u_data, 64, self.es2_data.as_ptr());
                (gl.uniform4fv)(self.u_params, 1, [phase as f32, 0.0, 0.0, 0.0].as_ptr());
            } else {
                let data = cpu_ref::g5_ubo_buffer(phase);
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, self.ubo);
                (gl.buffer_sub_data)(GL_UNIFORM_BUFFER, 0, 4096, data.as_ptr().cast());
                if let Some(bb) = gl.bind_buffer_base {
                    bb(GL_UNIFORM_BUFFER, 0, self.ubo);
                }
            }
            draw_unit_quad(gl, self.vbo, self.ebo);
        }
    }
}

impl GlesWorkload for G5UboStd140 {
    fn mode(&self) -> TestMode {
        if self.es2 {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 16) as u32);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0);
        cpu_ref::g5_ubo_probes(ctx.info.api)
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
            if self.ubo != 0 {
                (gl.delete_buffers)(1, &self.ubo);
            }
        }
    }
}

// ============================================================================
// G5.2: 64-Bone 4-Weight Skinning (ES2 Reduced: 32 bones vec4[96])
// ============================================================================

struct G5Skinning {
    prog: GLuint,
    bufs: [GLuint; 6], // pos, nrm, bidx, bw, col, ebo
    ubo: GLuint,
    u_bones: GLint,
    num_bones: usize,
    idx_count: GLsizei,
    es2: bool,
}

impl G5Skinning {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let es2 = ctx.dialect.is_es2();
        let num_bones = if es2 { 32 } else { 64 };
        let mesh = cpu_ref::build_skin_mesh(num_bones);
        let prog = if es2 {
            let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::G5_SKIN_ES2_VS);
            let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::G5_SKIN_FS);
            gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aNrm"), (2, "aBoneIdx"), (3, "aBoneW"), (4, "aColor")])?
        } else {
            let vs = format!("{}{}", sh::vs_es3_raw_header(ctx.dialect), sh::G5_SKIN_ES3_VS);
            let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::G5_SKIN_FS);
            gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aNrm"), (2, "aBoneIdx"), (3, "aBoneW"), (4, "aColor")])?
        };
        let mut bufs = [0u32; 6];
        let mut ubo = 0;
        unsafe {
            (gl.gen_buffers)(6, bufs.as_mut_ptr());
            let up = |b: GLuint, d: &[f32]| {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, b);
                (gl.buffer_data)(
                    GL_ARRAY_BUFFER,
                    std::mem::size_of_val(d) as GLsizeiptr,
                    d.as_ptr().cast(),
                    GL_STATIC_DRAW,
                );
            };
            up(bufs[0], &mesh.pos);
            up(bufs[1], &mesh.nrm);
            up(bufs[2], &mesh.bone_idx);
            up(bufs[3], &mesh.bone_w);
            up(bufs[4], &mesh.color);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[5]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(mesh.indices.as_slice()) as GLsizeiptr,
                mesh.indices.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            if !es2 {
                (gl.gen_buffers)(1, &mut ubo);
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, ubo);
                let init = vec![0.0f32; 64 * 16];
                (gl.buffer_data)(GL_UNIFORM_BUFFER, 64 * 64, init.as_ptr().cast(), GL_DYNAMIC_DRAW);
                if let (Some(idx_fn), Some(bind_fn)) = (gl.get_uniform_block_index, gl.uniform_block_binding) {
                    let bi = idx_fn(prog, c"BoneUbo".as_ptr());
                    if bi != GL_INVALID_INDEX {
                        bind_fn(prog, bi, 0);
                    }
                }
            }
        }
        Ok(Self {
            u_bones: if es2 { gl.uloc(prog, c"uBones") } else { -1 },
            prog,
            bufs,
            ubo,
            num_bones,
            idx_count: mesh.indices.len() as GLsizei,
            es2,
        })
    }

    fn draw(&self, gl: &GlFns, phase: f32) {
        clear_rgba(gl, cpu_ref::SKY_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        let mats = cpu_ref::skin_bones(self.num_bones, phase);
        unsafe {
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.use_program)(self.prog);
            if self.es2 {
                let mut rows = Vec::with_capacity(self.num_bones * 12);
                for m in &mats {
                    // Row 0, Row 1, Row 2 of column-major mat4
                    rows.extend_from_slice(&[m[0], m[4], m[8], m[12]]);
                    rows.extend_from_slice(&[m[1], m[5], m[9], m[13]]);
                    rows.extend_from_slice(&[m[2], m[6], m[10], m[14]]);
                }
                (gl.uniform4fv)(self.u_bones, (self.num_bones * 3) as GLsizei, rows.as_ptr());
            } else {
                let flat: Vec<f32> = mats.iter().flat_map(|m| *m).collect();
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, self.ubo);
                (gl.buffer_sub_data)(GL_UNIFORM_BUFFER, 0, (flat.len() * 4) as GLsizeiptr, flat.as_ptr().cast());
                if let Some(bb) = gl.bind_buffer_base {
                    bb(GL_UNIFORM_BUFFER, 0, self.ubo);
                }
            }
            for (loc, (b, comps)) in [(0, 3), (1, 3), (2, 4), (3, 4), (4, 3)].into_iter().enumerate() {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, self.bufs[b]);
                (gl.enable_vertex_attrib_array)(loc as GLuint);
                (gl.vertex_attrib_pointer)(loc as GLuint, comps, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            }
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.bufs[5]);
            (gl.draw_elements)(GL_TRIANGLES, self.idx_count, GL_UNSIGNED_SHORT, std::ptr::null());
            for loc in 0..5 {
                (gl.disable_vertex_attrib_array)(loc);
            }
            (gl.disable)(GL_DEPTH_TEST);
        }
    }
}

impl GlesWorkload for G5Skinning {
    fn mode(&self) -> TestMode {
        if self.es2 {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn per_pass(&self) -> f64 {
        (self.idx_count / 3) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 256) as f32 * 0.04);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g5_skinning_probes(self.num_bones)
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(6, self.bufs.as_ptr());
            if self.ubo != 0 {
                (gl.delete_buffers)(1, &self.ubo);
            }
        }
    }
}

// ============================================================================
// G6.1: 8-Unit Multi-Sampler + NPOT Wrap Modes
// ============================================================================

struct G6MultiSampler {
    prog: GLuint,
    texs: [GLuint; 8],
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    u_t: [GLint; 8],
}

impl G6MultiSampler {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::G6_MULTI_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let mut texs = [0u32; 8];
        for u in 0..8u32 {
            let (tw, th, wrap) = match u {
                0 | 1 => (cpu_ref::MULTI_POT, cpu_ref::MULTI_POT, GL_REPEAT),
                2 | 3 => (cpu_ref::MULTI_POT, cpu_ref::MULTI_POT, GL_MIRRORED_REPEAT),
                4 | 5 => (cpu_ref::MULTI_POT, cpu_ref::MULTI_POT, GL_CLAMP_TO_EDGE),
                _ => (cpu_ref::MULTI_NPOT_W, cpu_ref::MULTI_NPOT_H, GL_CLAMP_TO_EDGE),
            };
            let mut data = Vec::with_capacity((tw * th * 4) as usize);
            for y in 0..th {
                for x in 0..tw {
                    data.extend_from_slice(&cpu_ref::multi_sampler_texel(u, x, y));
                }
            }
            texs[u as usize] = make_rgba_tex(gl, tw, th, &data, false, GL_NEAREST, wrap);
        }
        let (vbo, ebo) = make_unit_quad(gl);
        let names = [c"uT0", c"uT1", c"uT2", c"uT3", c"uT4", c"uT5", c"uT6", c"uT7"];
        Ok(Self {
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_params: gl.uloc(prog, c"uParams"),
            u_t: names.map(|n| gl.uloc(prog, n)),
            prog,
            texs,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, phase: f32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.uniform4fv)(self.u_params, 1, [phase, 0.0, 0.0, 0.0].as_ptr());
            for i in 0..8 {
                (gl.active_texture)(GL_TEXTURE0 + i as GLenum);
                (gl.bind_texture)(GL_TEXTURE_2D, self.texs[i]);
                (gl.uniform1i)(self.u_t[i], i as GLint);
            }
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.active_texture)(GL_TEXTURE0);
        }
    }
}

impl GlesWorkload for G6MultiSampler {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 * 8.0 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 256) as f32 * 0.015);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g6_multi_sampler_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(8, self.texs.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// G6.2: Multi Texture Formats (R8/RG8/RGBA8/SRGB8_ALPHA8/RGBA16F) + Swizzle
// ============================================================================

struct G6FormatsSwizzle {
    prog: GLuint,
    texs: [GLuint; 5],
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    u_t: [GLint; 5],
}

impl G6FormatsSwizzle {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G6_FORMATS_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let s = cpu_ref::FMT_SIZE;
        let mut texs = [0u32; 5];
        unsafe {
            (gl.gen_textures)(5, texs.as_mut_ptr());
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            let setup = |t: GLuint, swz: [GLenum; 4]| {
                (gl.bind_texture)(GL_TEXTURE_2D, t);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, swz[0] as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, swz[1] as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, swz[2] as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, swz[3] as GLint);
            };
            // 0: R8 with R001 swizzle
            let mut d0 = Vec::with_capacity((s * s) as usize);
            for y in 0..s {
                for x in 0..s {
                    d0.push(cpu_ref::fmt_r8_texel(x, y));
                }
            }
            setup(texs[0], [GL_RED, GL_ZERO, GL_ZERO, GL_ONE]);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_R8 as GLint,
                s as GLsizei,
                s as GLsizei,
                0,
                GL_RED,
                GL_UNSIGNED_BYTE,
                d0.as_ptr().cast(),
            );

            // 1: RG8 with GR01 swizzle
            let mut d1 = Vec::with_capacity((s * s * 2) as usize);
            for y in 0..s {
                for x in 0..s {
                    d1.extend_from_slice(&cpu_ref::fmt_rg8_texel(x, y));
                }
            }
            setup(texs[1], [GL_GREEN, GL_RED, GL_ZERO, GL_ONE]);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RG8 as GLint,
                s as GLsizei,
                s as GLsizei,
                0,
                GL_RG,
                GL_UNSIGNED_BYTE,
                d1.as_ptr().cast(),
            );

            // 2: RGBA8 with BGRA swizzle
            let mut d2 = Vec::with_capacity((s * s * 4) as usize);
            for y in 0..s {
                for x in 0..s {
                    d2.extend_from_slice(&cpu_ref::fmt_rgba8_texel(x, y));
                }
            }
            setup(texs[2], [GL_BLUE, GL_GREEN, GL_RED, GL_ALPHA]);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8 as GLint,
                s as GLsizei,
                s as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                d2.as_ptr().cast(),
            );

            // 3: SRGB8_ALPHA8
            let mut d3 = Vec::with_capacity((s * s * 4) as usize);
            for y in 0..s {
                for x in 0..s {
                    d3.extend_from_slice(&cpu_ref::fmt_srgb_texel(x, y));
                }
            }
            setup(texs[3], [GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA]);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_SRGB8_ALPHA8 as GLint,
                s as GLsizei,
                s as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                d3.as_ptr().cast(),
            );

            // 4: RGBA16F HDR
            let mut d4: Vec<u16> = Vec::with_capacity((s * s * 4) as usize);
            for y in 0..s {
                for x in 0..s {
                    for c in cpu_ref::fmt_rgba16f_texel(x, y) {
                        d4.push(cpu_ref::f32_to_f16(c));
                    }
                }
            }
            setup(texs[4], [GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA]);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA16F as GLint,
                s as GLsizei,
                s as GLsizei,
                0,
                GL_RGBA,
                GL_HALF_FLOAT,
                d4.as_ptr().cast(),
            );
        }
        let (vbo, ebo) = make_unit_quad(gl);
        let names = [c"uR8", c"uRG8", c"uRGBA8", c"uSRGB", c"uF16"];
        Ok(Self {
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_params: gl.uloc(prog, c"uParams"),
            u_t: names.map(|n| gl.uloc(prog, n)),
            prog,
            texs,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, phase: f32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.uniform4fv)(self.u_params, 1, [phase, 0.0, 0.0, 0.0].as_ptr());
            for i in 0..5 {
                (gl.active_texture)(GL_TEXTURE0 + i as GLenum);
                (gl.bind_texture)(GL_TEXTURE_2D, self.texs[i]);
                (gl.uniform1i)(self.u_t[i], i as GLint);
            }
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.active_texture)(GL_TEXTURE0);
        }
    }
}

impl GlesWorkload for G6FormatsSwizzle {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 256) as f32 * 0.01);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g6_formats_swizzle_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(5, self.texs.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// G6.3: Mipmap LOD / Grad / texelFetch / 2D Array / Cubemap
// ============================================================================

struct G6MipmapLod {
    prog: GLuint,
    tex_mip: GLuint,
    tex_arr: GLuint,
    tex_cube: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    es2: bool,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    u_mip: GLint,
    u_arr: GLint,
    u_cube: GLint,
}

impl G6MipmapLod {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let es2 = ctx.dialect.is_es2();
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = if es2 {
            format!("{}{}", sh::fs_header(ctx.dialect), sh::G6_MIPMAP_ES2_FS)
        } else {
            format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G6_MIPMAP_ES3_FS)
        };
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let mut tex_mip = 0;
        let mut tex_arr = 0;
        let mut tex_cube = 0;
        unsafe {
            (gl.gen_textures)(1, &mut tex_mip);
            (gl.bind_texture)(GL_TEXTURE_2D, tex_mip);
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            // Upload manual 32x32 -> 1x1 mip chain (levels 0..5) with distinct colors
            for lvl in 0..6u32 {
                let sz = (32u32 >> lvl).max(1);
                let col = cpu_ref::MIP_LEVEL_COLORS[(lvl as usize).min(4)];
                let mut d = Vec::with_capacity((sz * sz * 4) as usize);
                for _ in 0..(sz * sz) {
                    d.extend_from_slice(&col);
                }
                (gl.tex_image_2d)(
                    GL_TEXTURE_2D,
                    lvl as GLint,
                    GL_RGBA as GLint,
                    sz as GLsizei,
                    sz as GLsizei,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    d.as_ptr().cast(),
                );
            }
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT as GLint);
            if !es2 {
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 5);
            }

            // 6-face cubemap (16x16 per face)
            (gl.gen_textures)(1, &mut tex_cube);
            (gl.bind_texture)(GL_TEXTURE_CUBE_MAP, tex_cube);
            for face in 0..6u32 {
                let col = cpu_ref::CUBE_FACE_COLORS[face as usize];
                let mut d = Vec::with_capacity(16 * 16 * 4);
                for _ in 0..(16 * 16) {
                    d.extend_from_slice(&col);
                }
                (gl.tex_image_2d)(
                    GL_TEXTURE_CUBE_MAP_POSITIVE_X + face,
                    0,
                    GL_RGBA as GLint,
                    16,
                    16,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    d.as_ptr().cast(),
                );
            }
            (gl.tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);

            // 4-layer 2D texture array (ES3 / GL33 only)
            if !es2 {
                if let Some(ti3d) = gl.tex_image_3d {
                    (gl.gen_textures)(1, &mut tex_arr);
                    (gl.bind_texture)(GL_TEXTURE_2D_ARRAY, tex_arr);
                    let mut d = Vec::with_capacity(16 * 16 * 4 * 4);
                    for layer in 0..4 {
                        let col = cpu_ref::ARRAY_LAYER_COLORS[layer];
                        for _ in 0..(16 * 16) {
                            d.extend_from_slice(&col);
                        }
                    }
                    ti3d(
                        GL_TEXTURE_2D_ARRAY,
                        0,
                        GL_RGBA8 as GLint,
                        16,
                        16,
                        4,
                        0,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        d.as_ptr().cast(),
                    );
                    (gl.tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                    (gl.tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
                    (gl.tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
                    (gl.tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);
                }
            }
        }
        let (vbo, ebo) = make_unit_quad(gl);
        Ok(Self {
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_params: gl.uloc(prog, c"uParams"),
            u_mip: gl.uloc(prog, c"uMip"),
            u_arr: gl.uloc(prog, c"uArr"),
            u_cube: gl.uloc(prog, c"uCube"),
            prog,
            tex_mip,
            tex_arr,
            tex_cube,
            vbo,
            ebo,
            es2,
        })
    }

    fn draw(&self, gl: &GlFns, phase: f32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.uniform4fv)(self.u_params, 1, [phase, 0.0, 0.0, 0.0].as_ptr());
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_mip);
            (gl.uniform1i)(self.u_mip, 0);
            if !self.es2 && self.tex_arr != 0 {
                (gl.active_texture)(GL_TEXTURE0 + 1);
                (gl.bind_texture)(GL_TEXTURE_2D_ARRAY, self.tex_arr);
                (gl.uniform1i)(self.u_arr, 1);
            }
            (gl.active_texture)(GL_TEXTURE0 + 2);
            (gl.bind_texture)(GL_TEXTURE_CUBE_MAP, self.tex_cube);
            (gl.uniform1i)(self.u_cube, 2);
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.active_texture)(GL_TEXTURE0);
        }
    }
}

impl GlesWorkload for G6MipmapLod {
    fn mode(&self) -> TestMode {
        if self.es2 {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 256) as f32 * 0.02);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g6_mipmap_lod_probes(ctx.info.api)
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(1, &self.tex_mip);
            (gl.delete_textures)(1, &self.tex_cube);
            if self.tex_arr != 0 {
                (gl.delete_textures)(1, &self.tex_arr);
            }
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// G7.1: Blend Equations, Separate RGB/A Blend & ColorMask
// ============================================================================

struct G7BlendModes {
    prog: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    es2: bool,
}

impl G7BlendModes {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])?;
        let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let (mut vbo, mut ebo) = (0, 0);
        unsafe {
            (gl.gen_buffers)(1, &mut vbo);
            (gl.gen_buffers)(1, &mut ebo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.buffer_data)(GL_ELEMENT_ARRAY_BUFFER, 12, idx.as_ptr().cast(), GL_STATIC_DRAW);
        }
        Ok(Self { prog, vbo, ebo, es2: ctx.dialect.is_es2() })
    }

    fn draw_cell_quad(&self, gl: &GlFns, cell: usize, col: [f32; 4]) {
        let c = (cell % 4) as f32;
        let r = (cell / 4) as f32;
        let x0 = c * 0.5 - 1.0;
        let x1 = x0 + 0.5;
        let y0 = r * (2.0 / 3.0) - 1.0;
        let y1 = y0 + (2.0 / 3.0);
        let verts: [f32; 28] = [
            x0, y0, 0.0, col[0], col[1], col[2], col[3], x1, y0, 0.0, col[0], col[1], col[2], col[3], x1, y1, 0.0,
            col[0], col[1], col[2], col[3], x0, y1, 0.0, col[0], col[1], col[2], col[3],
        ];
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&verts) as GLsizeiptr,
                verts.as_ptr().cast(),
                GL_DYNAMIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }

    fn draw(&self, gl: &GlFns, jitter: f32) {
        clear_rgba(gl, cpu_ref::BLEND_BG, GL_COLOR_BUFFER_BIT);
        let src = [
            (cpu_ref::BLEND_SRC[0] as f32 / 255.0 + jitter).clamp(0.0, 1.0),
            cpu_ref::BLEND_SRC[1] as f32 / 255.0,
            cpu_ref::BLEND_SRC[2] as f32 / 255.0,
            cpu_ref::BLEND_SRC[3] as f32 / 255.0,
        ];
        unsafe {
            (gl.use_program)(self.prog);
            (gl.enable)(GL_BLEND);
            for cell in 0..12 {
                (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                match cell {
                    0 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    1 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ZERO);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    2 => {
                        (gl.blend_equation_separate)(GL_FUNC_SUBTRACT, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ZERO);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    3 => {
                        (gl.blend_equation_separate)(GL_FUNC_REVERSE_SUBTRACT, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ZERO);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    4 => {
                        if self.es2 {
                            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                            (gl.blend_func_separate)(GL_DST_COLOR, GL_ZERO, GL_ONE, GL_ZERO);
                        } else {
                            (gl.blend_equation_separate)(GL_MIN, GL_FUNC_ADD);
                            (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ZERO);
                        }
                        self.draw_cell_quad(gl, cell, src);
                    }
                    5 => {
                        if self.es2 {
                            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                            (gl.blend_func_separate)(GL_ONE_MINUS_DST_COLOR, GL_ONE, GL_ONE, GL_ZERO);
                        } else {
                            (gl.blend_equation_separate)(GL_MAX, GL_FUNC_ADD);
                            (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ZERO);
                        }
                        self.draw_cell_quad(gl, cell, src);
                    }
                    6 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_REVERSE_SUBTRACT);
                        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ONE);
                        self.draw_cell_quad(gl, cell, src);
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_DST_ALPHA, GL_ZERO, GL_ONE, GL_ZERO);
                        self.draw_cell_quad(gl, cell, [1.0, 1.0, 1.0, 1.0]);
                    }
                    7 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ONE);
                        self.draw_cell_quad(gl, cell, src);
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_DST_ALPHA, GL_ZERO, GL_ONE, GL_ZERO);
                        self.draw_cell_quad(gl, cell, [0.6, 0.8, 0.4, 1.0]);
                    }
                    8 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ZERO);
                        (gl.color_mask)(GL_TRUE, GL_FALSE, GL_FALSE, GL_TRUE);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    9 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ZERO);
                        (gl.color_mask)(GL_FALSE, GL_TRUE, GL_FALSE, GL_TRUE);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    10 => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ZERO);
                        (gl.color_mask)(GL_FALSE, GL_FALSE, GL_TRUE, GL_TRUE);
                        self.draw_cell_quad(gl, cell, src);
                    }
                    _ => {
                        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ZERO);
                        (gl.color_mask)(GL_TRUE, GL_TRUE, GL_FALSE, GL_TRUE);
                        self.draw_cell_quad(gl, cell, src);
                    }
                }
            }
            (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (gl.disable)(GL_BLEND);
        }
    }
}

impl GlesWorkload for G7BlendModes {
    fn mode(&self) -> TestMode {
        if self.es2 {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, ((seq % 32) as f32) * 0.004);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g7_blend_modes_probes(ctx.info.api)
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// G7.2: Two-Sided Stencil Test (REPLACE/INCR/INVERT) + 16 Scissor Regions
// ============================================================================

struct G7StencilScissor {
    prog: GLuint,
    vbo: GLuint,
    ebo_ccw: GLuint,
    ebo_cw: GLuint,
}

impl G7StencilScissor {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])?;
        let ccw: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let cw: [u16; 6] = [0, 2, 1, 0, 3, 2];
        let mut bufs = [0u32; 3];
        unsafe {
            (gl.gen_buffers)(3, bufs.as_mut_ptr());
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[1]);
            (gl.buffer_data)(GL_ELEMENT_ARRAY_BUFFER, 12, ccw.as_ptr().cast(), GL_STATIC_DRAW);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[2]);
            (gl.buffer_data)(GL_ELEMENT_ARRAY_BUFFER, 12, cw.as_ptr().cast(), GL_STATIC_DRAW);
        }
        Ok(Self { prog, vbo: bufs[0], ebo_ccw: bufs[1], ebo_cw: bufs[2] })
    }

    fn draw_quad(&self, gl: &GlFns, x0: f32, y0: f32, x1: f32, y1: f32, z: f32, col: [f32; 4], cw: bool) {
        let verts: [f32; 28] = [
            x0, y0, z, col[0], col[1], col[2], col[3], x1, y0, z, col[0], col[1], col[2], col[3], x1, y1, z, col[0],
            col[1], col[2], col[3], x0, y1, z, col[0], col[1], col[2], col[3],
        ];
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&verts) as GLsizeiptr,
                verts.as_ptr().cast(),
                GL_DYNAMIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, if cw { self.ebo_cw } else { self.ebo_ccw });
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }

    fn draw(&self, gl: &GlFns, jitter: f32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        let to_f = |rgb: [u8; 3]| [rgb[0] as f32 / 255.0 + jitter, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0, 1.0];
        unsafe {
            (gl.use_program)(self.prog);
            (gl.enable)(GL_STENCIL_TEST);
            (gl.enable)(GL_SCISSOR_TEST);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LEQUAL);
            (gl.front_face)(GL_CCW);
            (gl.disable)(GL_CULL_FACE);

            for r in 0..4i32 {
                for c in 0..4i32 {
                    let x0 = c * 160;
                    let y0 = r * 120;
                    (gl.scissor)(x0 + 10, y0 + 10, 140, 100);
                    let nx0 = x0 as f32 / W as f32 * 2.0 - 1.0;
                    let nx1 = (x0 + 160) as f32 / W as f32 * 2.0 - 1.0;
                    let ny0 = y0 as f32 / H as f32 * 2.0 - 1.0;
                    let ny1 = (y0 + 120) as f32 / H as f32 * 2.0 - 1.0;

                    // Phase 1: Stencil write (color write masked off)
                    (gl.color_mask)(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    (gl.stencil_mask)(0xFF);
                    match r {
                        0 => {
                            (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_ALWAYS, 1, 0xFF);
                            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_REPLACE);
                            self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, [1.0; 4], false);
                        }
                        1 => {
                            (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_ALWAYS, 1, 0xFF);
                            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_REPLACE);
                            self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, [1.0; 4], false);
                            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_INCR);
                            self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, [1.0; 4], false);
                        }
                        2 => {
                            (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_ALWAYS, 1, 0xFF);
                            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_REPLACE);
                            self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, [1.0; 4], false);
                            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_INVERT);
                            self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, [1.0; 4], false);
                        }
                        _ => {
                            // Two-sided stencil: front writes 1, back writes 3; draw CW back-facing quad!
                            (gl.stencil_func_separate)(GL_FRONT, GL_ALWAYS, 1, 0xFF);
                            (gl.stencil_op_separate)(GL_FRONT, GL_KEEP, GL_KEEP, GL_REPLACE);
                            (gl.stencil_func_separate)(GL_BACK, GL_ALWAYS, 3, 0xFF);
                            (gl.stencil_op_separate)(GL_BACK, GL_KEEP, GL_KEEP, GL_REPLACE);
                            self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, [1.0; 4], true);
                        }
                    }

                    // Phase 2: Color fill gated by exact stencil equality
                    (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    (gl.stencil_mask)(0x00);
                    let (want_ref, col) = match r {
                        0 => (1, to_f(cpu_ref::STENCIL_C_REF1)),
                        1 => (2, to_f(cpu_ref::STENCIL_C_REF2)),
                        2 => (0xFE, to_f(cpu_ref::STENCIL_C_INV)),
                        _ => (3, to_f(cpu_ref::STENCIL_C_BACK)),
                    };
                    (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_EQUAL, want_ref, 0xFF);
                    (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_KEEP);
                    self.draw_quad(gl, nx0, ny0, nx1, ny1, 0.0, col, false);
                }
            }
            (gl.stencil_mask)(0xFF);
            (gl.disable)(GL_STENCIL_TEST);
            (gl.disable)(GL_SCISSOR_TEST);
            (gl.disable)(GL_DEPTH_TEST);
        }
    }
}

impl GlesWorkload for G7StencilScissor {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, ((seq % 32) as f32) * 0.002);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g7_stencil_scissor_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(3, [self.vbo, self.ebo_ccw, self.ebo_cw].as_ptr());
        }
    }
}

// ============================================================================
// G7.3: Alpha-Cutout Discard + Early-Z Safety + dFdx/dFdy/fwidth
// ============================================================================

struct G7DiscardDeriv {
    disc_prog: GLuint,
    deriv_prog: GLuint,
    solid_prog: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    solid_vbo: GLuint,
    es2_reduced: bool,
    u_disc_pos: GLint,
    u_disc_uv: GLint,
    u_disc_z: GLint,
    u_disc_p: GLint,
    u_deriv_pos: GLint,
    u_deriv_uv: GLint,
    u_deriv_z: GLint,
    u_deriv_p: GLint,
}

impl G7DiscardDeriv {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let qvs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let disc_fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::G7_DISCARD_FS);
        let deriv_fs = sh::g7_deriv_fs(ctx.dialect, ctx.has_oes_derivatives);
        let disc_prog = gl.compile_program(&qvs, &disc_fs, &[(0, "aPos"), (1, "aUv")])?;
        let deriv_prog = gl.compile_program(&qvs, &deriv_fs, &[(0, "aPos"), (1, "aUv")])?;
        let svs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let sfs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let solid_prog = gl.compile_program(&svs, &sfs, &[(0, "aPos"), (1, "aColor")])?;
        let (vbo, ebo) = make_unit_quad(gl);
        let mut solid_vbo = 0;
        let [r, g, b] = cpu_ref::DISCARD_BG.map(|v| v as f32 / 255.0);
        // Left-half background quad at z_ndc = +0.4 (depth = 0.70, BEHIND front z_ndc = -0.6 / depth = 0.20!)
        let bg_verts: [f32; 28] = [
            -1.0, -1.0, 0.4, r, g, b, 1.0, 0.0, -1.0, 0.4, r, g, b, 1.0, 0.0, 1.0, 0.4, r, g, b, 1.0, -1.0, 1.0, 0.4,
            r, g, b, 1.0,
        ];
        unsafe {
            (gl.gen_buffers)(1, &mut solid_vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, solid_vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&bg_verts) as GLsizeiptr,
                bg_verts.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self {
            u_disc_pos: gl.uloc(disc_prog, c"uPosScaleBias"),
            u_disc_uv: gl.uloc(disc_prog, c"uUvLayer"),
            u_disc_z: gl.uloc(disc_prog, c"uZ"),
            u_disc_p: gl.uloc(disc_prog, c"uParams"),
            u_deriv_pos: gl.uloc(deriv_prog, c"uPosScaleBias"),
            u_deriv_uv: gl.uloc(deriv_prog, c"uUvLayer"),
            u_deriv_z: gl.uloc(deriv_prog, c"uZ"),
            u_deriv_p: gl.uloc(deriv_prog, c"uParams"),
            disc_prog,
            deriv_prog,
            solid_prog,
            vbo,
            ebo,
            solid_vbo,
            es2_reduced: ctx.dialect.is_es2(),
        })
    }

    fn draw(&self, gl: &GlFns, phase: f32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        unsafe {
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.depth_mask)(GL_TRUE);

            // 1. Front cutout quad on left half [-1, 0] at z_ndc = -0.6 (depth = 0.2)
            (gl.use_program)(self.disc_prog);
            (gl.uniform4fv)(self.u_disc_pos, 1, [0.5f32, 1.0, -0.5, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_disc_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_disc_z >= 0 {
                (gl.uniform1f)(self.u_disc_z, -0.6);
            }
            (gl.uniform4fv)(self.u_disc_p, 1, [phase, 0.0, 0.0, 0.0].as_ptr());
            draw_unit_quad(gl, self.vbo, self.ebo);

            // 2. Green background quad behind cutout at z_ndc = +0.4 (depth = 0.7): MUST show through discarded holes!
            (gl.use_program)(self.solid_prog);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.solid_vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);

            // 3. Right half [0, 1]: dFdx/dFdy/fwidth bands
            (gl.disable)(GL_DEPTH_TEST);
            (gl.use_program)(self.deriv_prog);
            (gl.uniform4fv)(self.u_deriv_pos, 1, [0.5f32, 1.0, 0.5, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_deriv_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_deriv_z >= 0 {
                (gl.uniform1f)(self.u_deriv_z, 0.0);
            }
            (gl.uniform4fv)(self.u_deriv_p, 1, [phase * 0.1, 0.0, 0.0, 0.0].as_ptr());
            draw_unit_quad(gl, self.vbo, self.ebo);
        }
    }
}

impl GlesWorkload for G7DiscardDeriv {
    fn mode(&self) -> TestMode {
        if self.es2_reduced {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 64) as f32 * 4.0);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        cpu_ref::g7_discard_deriv_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.disc_prog);
            (gl.delete_program)(self.deriv_prog);
            (gl.delete_program)(self.solid_prog);
            (gl.delete_buffers)(3, [self.vbo, self.ebo, self.solid_vbo].as_ptr());
        }
    }
}

// ============================================================================
// G8.1: 4-MRT (3×RGBA8 + 1×RG16F) Resolve + FBO Blit 2× Scale
// ============================================================================

struct G8MrtBlit {
    write_prog: GLuint,
    res_prog: GLuint,
    mrt_fbo: GLuint,
    mrt_texs: [GLuint; 4],
    res_fbo: GLuint,
    res_tex: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    u_w_pos: GLint,
    u_w_uv: GLint,
    u_w_z: GLint,
    u_w_p: GLint,
    u_r_pos: GLint,
    u_r_uv: GLint,
    u_r_z: GLint,
    u_mrt: [GLint; 4],
}

impl G8MrtBlit {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let qvs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let wfs = format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G8_MRT_WRITE_FS);
        let rfs = format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G8_MRT_RESOLVE_FS);
        let write_prog = gl.compile_program(&qvs, &wfs, &[(0, "aPos"), (1, "aUv")])?;
        let res_prog = gl.compile_program(&qvs, &rfs, &[(0, "aPos"), (1, "aUv")])?;
        let (mw, mh) = (W / 2, H / 2);
        let mut mrt_fbo = 0;
        let mut mrt_texs = [0u32; 4];
        let mut res_fbo = 0;
        let mut res_tex = 0;
        unsafe {
            (gl.gen_framebuffers)(1, &mut mrt_fbo);
            (gl.gen_textures)(4, mrt_texs.as_mut_ptr());
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, mrt_fbo);
            for (i, &tex) in mrt_texs.iter().enumerate() {
                (gl.bind_texture)(GL_TEXTURE_2D, tex);
                if i < 3 {
                    (gl.tex_image_2d)(
                        GL_TEXTURE_2D,
                        0,
                        GL_RGBA8 as GLint,
                        mw,
                        mh,
                        0,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        std::ptr::null(),
                    );
                } else {
                    (gl.tex_image_2d)(
                        GL_TEXTURE_2D,
                        0,
                        GL_RG16F as GLint,
                        mw,
                        mh,
                        0,
                        GL_RG,
                        GL_HALF_FLOAT,
                        std::ptr::null(),
                    );
                }
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i as GLenum, GL_TEXTURE_2D, tex, 0);
            }
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            if st != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!("4-MRT FBO incomplete (3xRGBA8 + RG16F): 0x{st:x}"));
            }

            (gl.gen_framebuffers)(1, &mut res_fbo);
            (gl.gen_textures)(1, &mut res_tex);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, res_fbo);
            (gl.bind_texture)(GL_TEXTURE_2D, res_tex);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8 as GLint,
                mw,
                mh,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                std::ptr::null(),
            );
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GLint);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, res_tex, 0);
            let st2 = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            if st2 != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!("MRT resolve FBO incomplete: 0x{st2:x}"));
            }
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
        }
        let (vbo, ebo) = make_unit_quad(gl);
        let names = [c"uMrt0", c"uMrt1", c"uMrt2", c"uMrt3"];
        Ok(Self {
            u_w_pos: gl.uloc(write_prog, c"uPosScaleBias"),
            u_w_uv: gl.uloc(write_prog, c"uUvLayer"),
            u_w_z: gl.uloc(write_prog, c"uZ"),
            u_w_p: gl.uloc(write_prog, c"uParams"),
            u_r_pos: gl.uloc(res_prog, c"uPosScaleBias"),
            u_r_uv: gl.uloc(res_prog, c"uUvLayer"),
            u_r_z: gl.uloc(res_prog, c"uZ"),
            u_mrt: names.map(|n| gl.uloc(res_prog, n)),
            write_prog,
            res_prog,
            mrt_fbo,
            mrt_texs,
            res_fbo,
            res_tex,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, phase: f32) {
        let (mw, mh) = (W / 2, H / 2);
        let attachments =
            [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1, GL_COLOR_ATTACHMENT0 + 2, GL_COLOR_ATTACHMENT0 + 3];
        unsafe {
            // Pass 1: 4-MRT write (320×240)
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.mrt_fbo);
            if let Some(db) = gl.draw_buffers {
                db(4, attachments.as_ptr());
            }
            (gl.viewport)(0, 0, mw, mh);
            (gl.use_program)(self.write_prog);
            (gl.uniform4fv)(self.u_w_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_w_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_w_z >= 0 {
                (gl.uniform1f)(self.u_w_z, 0.0);
            }
            (gl.uniform4fv)(self.u_w_p, 1, [phase, 0.0, 0.0, 0.0].as_ptr());
            draw_unit_quad(gl, self.vbo, self.ebo);

            // Pass 2: Deferred resolve (320×240)
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.res_fbo);
            if let Some(db) = gl.draw_buffers {
                db(1, attachments.as_ptr());
            }
            (gl.viewport)(0, 0, mw, mh);
            (gl.use_program)(self.res_prog);
            (gl.uniform4fv)(self.u_r_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_r_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_r_z >= 0 {
                (gl.uniform1f)(self.u_r_z, 0.0);
            }
            for i in 0..4 {
                (gl.active_texture)(GL_TEXTURE0 + i as GLenum);
                (gl.bind_texture)(GL_TEXTURE_2D, self.mrt_texs[i]);
                (gl.uniform1i)(self.u_mrt[i], i as GLint);
            }
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.active_texture)(GL_TEXTURE0);

            // Pass 3: 2× Linear Blit resolve_fbo -> target_fbo
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, self.res_fbo);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, target_fbo);
            if let Some(blit) = gl.blit_framebuffer {
                blit(0, 0, mw, mh, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_LINEAR);
            }
            // Restore target_fbo binding for same-pass chain stamp
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
        }
    }
}

impl GlesWorkload for G8MrtBlit {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, (seq % 256) as f32 * 0.013);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0.0);
        cpu_ref::g8_mrt_blit_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.write_prog);
            (gl.delete_program)(self.res_prog);
            (gl.delete_framebuffers)(1, &self.mrt_fbo);
            (gl.delete_framebuffers)(1, &self.res_fbo);
            (gl.delete_textures)(4, self.mrt_texs.as_ptr());
            (gl.delete_textures)(1, &self.res_tex);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_buffers)(1, &self.ebo);
        }
    }
}

// ============================================================================
// G8.2: TBDR Keep-Load (LOAD_OP_LOAD Color + Depth Preserved Across FBO Switch)
// ============================================================================

struct G8KeepLoad {
    base_prog: GLuint,
    solid_prog: GLuint,
    scratch_fbo: GLuint,
    scratch_tex: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    ov_vbo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    u_colors: GLint,
    colors: Vec<f32>,
}

impl G8KeepLoad {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let qvs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let bfs = format!("{}{}", sh::fs_header(ctx.dialect), sh::G8_KEEP_BASE_FS);
        let base_prog = gl.compile_program(&qvs, &bfs, &[(0, "aPos"), (1, "aUv")])?;
        let svs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let sfs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let solid_prog = gl.compile_program(&svs, &sfs, &[(0, "aPos"), (1, "aColor")])?;

        let mut scratch_fbo = 0;
        let mut scratch_tex = 0;
        unsafe {
            (gl.gen_framebuffers)(1, &mut scratch_fbo);
            (gl.gen_textures)(1, &mut scratch_tex);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, scratch_fbo);
            (gl.bind_texture)(GL_TEXTURE_2D, scratch_tex);
            let internal = if ctx.dialect.is_es2() { GL_RGBA as GLint } else { GL_RGBA8 as GLint };
            (gl.tex_image_2d)(GL_TEXTURE_2D, 0, internal, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, scratch_tex, 0);
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            if st != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!("keep-load scratch FBO incomplete: 0x{st:x}"));
            }
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
        }

        let (vbo, ebo) = make_unit_quad(gl);
        let [or, og, ob] = cpu_ref::KEEP_LOAD_OVERLAY.map(|c| c as f32 / 255.0);
        // Central band x in [160..480] => NDC [-0.5, +0.5], y in [-1, 1], at z_ndc = 0.0 (depth = 0.5)
        let ov_verts: [f32; 28] = [
            -0.5, -1.0, 0.0, or, og, ob, 0.5, 0.5, -1.0, 0.0, or, og, ob, 0.5, 0.5, 1.0, 0.0, or, og, ob, 0.5, -0.5,
            1.0, 0.0, or, og, ob, 0.5,
        ];
        let mut ov_vbo = 0;
        unsafe {
            (gl.gen_buffers)(1, &mut ov_vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, ov_vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&ov_verts) as GLsizeiptr,
                ov_verts.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }

        let mut colors = Vec::with_capacity(16 * 4);
        for r in 0..4 {
            for c in 0..4 {
                let rgb = cpu_ref::g8_keep_load_base(c, r);
                colors.extend_from_slice(&[rgb[0] as f32 / 255.0, rgb[1] as f32 / 255.0, rgb[2] as f32 / 255.0, 1.0]);
            }
        }
        Ok(Self {
            u_pos: gl.uloc(base_prog, c"uPosScaleBias"),
            u_uv: gl.uloc(base_prog, c"uUvLayer"),
            u_z: gl.uloc(base_prog, c"uZ"),
            u_params: gl.uloc(base_prog, c"uParams"),
            u_colors: gl.uloc(base_prog, c"uColors"),
            base_prog,
            solid_prog,
            scratch_fbo,
            scratch_tex,
            vbo,
            ebo,
            ov_vbo,
            colors,
        })
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, jitter: f32) {
        unsafe {
            // Pass 1: FBO A — clear + draw 4×4 color grid with depth staircase (bottom=0.75, top=0.25)
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_ALWAYS);
            (gl.depth_mask)(GL_TRUE);
            (gl.use_program)(self.base_prog);
            (gl.uniform4fv)(self.u_colors, 16, self.colors.as_ptr());
            (gl.uniform4fv)(self.u_params, 1, [0.0f32, jitter, 0.0, 0.0].as_ptr());
            // Bottom half: y in [-1, 0], v in [0, 0.5], z_ndc = +0.5 => depth = 0.75
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 0.5, 0.0, -0.5].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 0.5].as_ptr());
            (gl.uniform1f)(self.u_z, 0.5);
            draw_unit_quad(gl, self.vbo, self.ebo);
            // Top half: y in [0, 1], v in [0.5, 1.0], z_ndc = -0.5 => depth = 0.25
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 0.5, 0.0, 0.5].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.5, 1.0, 0.5].as_ptr());
            (gl.uniform1f)(self.u_z, -0.5);
            draw_unit_quad(gl, self.vbo, self.ebo);

            // Pass 2: Switch to FBO B and draw full-screen to force TBDR flush of FBO A tiles
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.scratch_fbo);
            (gl.disable)(GL_DEPTH_TEST);
            clear_rgba(gl, [30, 40, 50, 255], GL_COLOR_BUFFER_BIT);
            (gl.uniform4fv)(self.u_params, 1, [1.0f32, jitter, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            (gl.uniform1f)(self.u_z, 0.0);
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.flush)();

            // Pass 3: Rebind FBO A WITHOUT glClear! Preserved color + depth must survive!
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.depth_mask)(GL_FALSE);
            (gl.enable)(GL_BLEND);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
            (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO);
            (gl.use_program)(self.solid_prog);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.ov_vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
            (gl.depth_mask)(GL_TRUE);
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_BLEND);
        }
    }
}

impl GlesWorkload for G8KeepLoad {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, (seq % 128) as f32 * 0.01);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0.0);
        cpu_ref::g8_keep_load_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.base_prog);
            (gl.delete_program)(self.solid_prog);
            (gl.delete_framebuffers)(1, &self.scratch_fbo);
            (gl.delete_textures)(1, &self.scratch_tex);
            (gl.delete_buffers)(3, [self.vbo, self.ebo, self.ov_vbo].as_ptr());
        }
    }
}

// ============================================================================
// G9.1: Hardware Instancing (gl_InstanceID/gl_VertexID, divisor 1 & 2, mixed formats)
// ============================================================================

struct G9InstancingId {
    prog: GLuint,
    bufs: [GLuint; 5], // pos(f32), half_off(f16), inst_col(u8), pair_tint(f32), ebo
    idx_count: GLsizei,
}

impl G9InstancingId {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_es3_raw_header(ctx.dialect), sh::G9_INST_VS);
        let fs = format!("{}{}", sh::fs_es3_raw_header(ctx.dialect), sh::G9_INST_FS);
        let prog =
            gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aHalfOff"), (2, "aInstColor"), (3, "aPairTint")])?;

        // 32-triangle solid filled disc (center + 32 ring vertices)
        const SLICES: usize = 32;
        let mut pos = vec![0.0f32, 0.0];
        let mut half_off = vec![cpu_ref::f32_to_f16(0.0), cpu_ref::f32_to_f16(0.0)];
        for s in 0..SLICES {
            let a = s as f32 * std::f32::consts::TAU / SLICES as f32;
            pos.extend_from_slice(&[a.cos() * 0.85, a.sin() * 0.85]);
            half_off.extend_from_slice(&[cpu_ref::f32_to_f16(0.05 * a.cos()), cpu_ref::f32_to_f16(0.05 * a.sin())]);
        }
        let mut idx = Vec::with_capacity(SLICES * 3);
        for s in 0..SLICES as u16 {
            idx.extend_from_slice(&[0, 1 + s, 1 + ((s + 1) % SLICES as u16)]);
        }
        let mut inst_col = Vec::with_capacity(cpu_ref::INST_TOTAL * 4);
        for i in 0..cpu_ref::INST_TOTAL {
            inst_col.extend_from_slice(&cpu_ref::g9_inst_color_unorm8(i));
        }
        let mut pair_tint = Vec::with_capacity((cpu_ref::INST_TOTAL / 2) * 4);
        for p in 0..(cpu_ref::INST_TOTAL / 2) {
            pair_tint.extend_from_slice(&cpu_ref::g9_inst_pair_tint(p));
        }
        let mut bufs = [0u32; 5];
        unsafe {
            (gl.gen_buffers)(5, bufs.as_mut_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[0]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(pos.as_slice()) as GLsizeiptr,
                pos.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[1]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(half_off.as_slice()) as GLsizeiptr,
                half_off.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[2]);
            (gl.buffer_data)(GL_ARRAY_BUFFER, inst_col.len() as GLsizeiptr, inst_col.as_ptr().cast(), GL_STATIC_DRAW);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[3]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(pair_tint.as_slice()) as GLsizeiptr,
                pair_tint.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[4]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(idx.as_slice()) as GLsizeiptr,
                idx.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self { prog, bufs, idx_count: idx.len() as GLsizei })
    }

    fn draw(&self, gl: &GlFns, repeats: u32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        let (Some(draw_inst), Some(div)) = (gl.draw_elements_instanced, gl.vertex_attrib_divisor) else {
            return;
        };
        unsafe {
            (gl.use_program)(self.prog);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.bufs[0]);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.bufs[1]);
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_HALF_FLOAT, GL_FALSE, 0, std::ptr::null());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.bufs[2]);
            (gl.enable_vertex_attrib_array)(2);
            (gl.vertex_attrib_pointer)(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, std::ptr::null());
            div(2, 1);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.bufs[3]);
            (gl.enable_vertex_attrib_array)(3);
            (gl.vertex_attrib_pointer)(3, 4, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
            div(3, 2);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.bufs[4]);
            for _ in 0..repeats {
                draw_inst(
                    GL_TRIANGLES,
                    self.idx_count,
                    GL_UNSIGNED_SHORT,
                    std::ptr::null(),
                    cpu_ref::INST_TOTAL as GLsizei,
                );
            }
            div(2, 0);
            div(3, 0);
            for l in 0..4 {
                (gl.disable_vertex_attrib_array)(l);
            }
        }
    }
}

impl GlesWorkload for G9InstancingId {
    fn per_pass(&self) -> f64 {
        (self.idx_count as f64 / 3.0) * cpu_ref::INST_TOTAL as f64 * 4.0 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, _seq: u64) {
        self.draw(&ctx.gl, 4);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 1);
        cpu_ref::g9_instancing_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(5, self.bufs.as_ptr());
        }
    }
}

// ============================================================================
// G9.2: 32-Bit Indexed Geometry + Primitive Restart + CW/CCW Backface Culling
// ============================================================================

struct G9IndexedRestart {
    prog: GLuint,
    strip_vbo: GLuint,
    strip_ebo32: GLuint,
    strip_ebo16: GLuint,
    cull_vbo: GLuint,
    cull_ebo: GLuint,
    strip_idx_count: GLsizei,
    strip_segs: usize,
    es2: bool,
    gl33: bool,
}

impl G9IndexedRestart {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])?;
        let nx = |x: f32| x / W as f32 * 2.0 - 1.0;
        let ny = |y: f32| y / H as f32 * 2.0 - 1.0;
        let [sr, sg, sb] = cpu_ref::STRIP_COLOR.map(|v| v as f32 / 255.0);

        // 4 horizontal strips on left half [20..300], 64 segments per strip (= 512 tris across 4 strips)
        const SEGS: usize = 64;
        let bands = [(30.0f32, 90.0f32), (140.0, 200.0), (250.0, 310.0), (360.0, 420.0)];
        let mut s_verts = Vec::new();
        let mut s_idx32: Vec<u32> = Vec::new();
        let mut s_idx16: Vec<u16> = Vec::new();
        for (bi, &(y0, y1)) in bands.iter().enumerate() {
            let base = (s_verts.len() / 7) as u32;
            for i in 0..=SEGS {
                let x = 20.0 + (280.0 * i as f32 / SEGS as f32);
                s_verts.extend_from_slice(&[nx(x), ny(y0), 0.0, sr, sg, sb, 1.0]);
                s_verts.extend_from_slice(&[nx(x), ny(y1), 0.0, sr, sg, sb, 1.0]);
                let v0 = base + (i * 2) as u32;
                let v1 = v0 + 1;
                s_idx32.push(v0);
                s_idx32.push(v1);
                s_idx16.push(v0 as u16);
                s_idx16.push(v1 as u16);
            }
            if bi + 1 < bands.len() {
                s_idx32.push(0xFFFF_FFFF); // Primitive Restart sentinel!
            }
        }

        // Right half culling quads: 2 pairs (bottom: CCW left, CW right; top: CW left, CCW right)
        let [cr, cg, cb] = cpu_ref::CULL_SURVIVE_COLOR.map(|v| v as f32 / 255.0);
        let mut c_verts = Vec::new();
        let mut c_idx: Vec<u16> = Vec::new();
        let mut add_quad = |x0: f32, y0: f32, x1: f32, y1: f32, ccw: bool| {
            let b = (c_verts.len() / 7) as u16;
            for (px, py) in [(nx(x0), ny(y0)), (nx(x1), ny(y0)), (nx(x1), ny(y1)), (nx(x0), ny(y1))] {
                c_verts.extend_from_slice(&[px, py, 0.0, cr, cg, cb, 1.0]);
            }
            if ccw {
                c_idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            } else {
                c_idx.extend_from_slice(&[b, b + 2, b + 1, b, b + 3, b + 2]);
            }
        };
        add_quad(350.0, 40.0, 460.0, 200.0, true); // Bottom-left: CCW -> survives under GL_CCW
        add_quad(490.0, 40.0, 600.0, 200.0, false); // Bottom-right: CW -> culled under GL_CCW
        add_quad(350.0, 260.0, 460.0, 420.0, false); // Top-left: CW -> survives under GL_CW
        add_quad(490.0, 260.0, 600.0, 420.0, true); // Top-right: CCW -> culled under GL_CW

        let mut bufs = [0u32; 5];
        unsafe {
            (gl.gen_buffers)(5, bufs.as_mut_ptr());
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[0]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(s_verts.as_slice()) as GLsizeiptr,
                s_verts.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[1]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(s_idx32.as_slice()) as GLsizeiptr,
                s_idx32.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[2]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(s_idx16.as_slice()) as GLsizeiptr,
                s_idx16.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, bufs[3]);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(c_verts.as_slice()) as GLsizeiptr,
                c_verts.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, bufs[4]);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(c_idx.as_slice()) as GLsizeiptr,
                c_idx.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
        }
        Ok(Self {
            prog,
            strip_vbo: bufs[0],
            strip_ebo32: bufs[1],
            strip_ebo16: bufs[2],
            cull_vbo: bufs[3],
            cull_ebo: bufs[4],
            strip_idx_count: s_idx32.len() as GLsizei,
            strip_segs: SEGS,
            es2: ctx.dialect.is_es2(),
            gl33: ctx.dialect.is_gl33(),
        })
    }

    fn draw(&self, gl: &GlFns, repeats: u32) {
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
        let per_strip = ((self.strip_segs + 1) * 2) as GLsizei;
        unsafe {
            (gl.use_program)(self.prog);
            (gl.disable)(GL_CULL_FACE);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.strip_vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);

            if self.es2 {
                (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.strip_ebo16);
                for _ in 0..repeats {
                    for s in 0..4 {
                        let byte_off = (s * per_strip as usize * 2) as *const c_void;
                        (gl.draw_elements)(GL_TRIANGLE_STRIP, per_strip, GL_UNSIGNED_SHORT, byte_off);
                    }
                }
            } else {
                if self.gl33 {
                    (gl.enable)(GL_PRIMITIVE_RESTART);
                    if let Some(pri) = gl.primitive_restart_index {
                        pri(0xFFFF_FFFF);
                    }
                } else {
                    (gl.enable)(GL_PRIMITIVE_RESTART_FIXED_INDEX);
                }
                (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.strip_ebo32);
                for _ in 0..repeats {
                    (gl.draw_elements)(GL_TRIANGLE_STRIP, self.strip_idx_count, GL_UNSIGNED_INT, std::ptr::null());
                }
                if self.gl33 {
                    (gl.disable)(GL_PRIMITIVE_RESTART);
                } else {
                    (gl.disable)(GL_PRIMITIVE_RESTART_FIXED_INDEX);
                }
            }

            // Right half: CW/CCW backface culling toggle
            (gl.enable)(GL_CULL_FACE);
            (gl.cull_face)(GL_BACK);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.cull_vbo);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
            (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.cull_ebo);
            (gl.front_face)(GL_CCW);
            (gl.draw_elements)(GL_TRIANGLES, 12, GL_UNSIGNED_SHORT, std::ptr::null());
            (gl.front_face)(GL_CW);
            (gl.draw_elements)(GL_TRIANGLES, 12, GL_UNSIGNED_SHORT, (12 * 2) as *const c_void);
            (gl.front_face)(GL_CCW);
            (gl.disable)(GL_CULL_FACE);
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }
}

impl GlesWorkload for G9IndexedRestart {
    fn mode(&self) -> TestMode {
        if self.es2 {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn per_pass(&self) -> f64 {
        ((self.strip_segs * 2 * 4) * 16 + 8) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, _seq: u64) {
        self.draw(&ctx.gl, 16);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 1);
        cpu_ref::g9_indexed_restart_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(
                5,
                [self.strip_vbo, self.strip_ebo32, self.strip_ebo16, self.cull_vbo, self.cull_ebo].as_ptr(),
            );
        }
    }
}

#[cfg(target_os = "emscripten")]
pub struct WebGlesStepper {
    ctx: GlContext,
    ring: FboRing,
    work: Box<dyn GlesWorkload>,
    test: BenchTest,
    mode: TestMode,
    seconds: f64,
    warmup: f64,
    stage: WorkerStage,
    warm_start: Instant,
    pub batch: u32,
    pub seq: u64,
    last_slot: usize,
    pub timed: f64,
    pub passes: u64,
    batch_ms: Vec<f64>,
    batch_stamps: Vec<[u8; 3]>,
}

#[cfg(target_os = "emscripten")]
impl WebGlesStepper {
    pub fn start(test: BenchTest, seconds: f64, warmup: f64) -> Result<(ApiInfo, Self), TestResult> {
        let mode_default = test.mode_for(GraphicsApi::Gles2);
        let ctx = gles_ffi::create_context(GraphicsApi::Gles2, true)
            .map_err(|(en, _)| fail_result(test, mode_default, "api_error", "Load", en, None))?;
        let info = ctx.info.clone();
        let ring = FboRing::new(&ctx).map_err(|e| fail_result(test, mode_default, "api_error", "Load", e, None))?;
        let work = match create_workload(&ctx, test) {
            Ok(w) => w,
            Err(e) => {
                ring.destroy(&ctx.gl);
                restore_raylib_gl(&ctx.gl);
                return Err(fail_result(test, mode_default, "shader_error", "Load", e, None));
            }
        };
        let mode = work.mode();
        restore_raylib_gl(&ctx.gl);
        Ok((
            info,
            Self {
                ctx,
                ring,
                work,
                test,
                mode,
                seconds,
                warmup,
                stage: WorkerStage::Warmup,
                warm_start: Instant::now(),
                batch: 1,
                seq: 0,
                last_slot: 0,
                timed: 0.0,
                passes: 0,
                batch_ms: Vec::new(),
                batch_stamps: Vec::new(),
            },
        ))
    }

    pub fn stage(&self) -> WorkerStage {
        self.stage
    }

    pub fn progress(&self) -> f32 {
        match self.stage {
            WorkerStage::Load | WorkerStage::Warmup => 0.0,
            WorkerStage::Measure => (self.timed / self.seconds.max(1e-6)).min(1.0) as f32,
            WorkerStage::Probe | WorkerStage::Done => 1.0,
        }
    }

    pub fn live_value(&self) -> Option<f64> {
        (self.stage == WorkerStage::Measure && self.timed > 0.0)
            .then(|| self.work.per_pass() * self.passes as f64 / self.timed)
    }

    pub fn preview_texture(&self) -> Option<raylib_sys::Texture2D> {
        (self.seq > 0).then(|| raylib_sys::Texture2D {
            id: self.ring.texs[self.last_slot],
            width: W,
            height: H,
            mipmaps: 1,
            format: raylib_sys::PixelFormat::PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 as i32,
        })
    }

    /// Runs one non-blocking animation-frame step; returns `Some(TestResult)` when finished.
    pub fn step_frame(&mut self) -> Option<TestResult> {
        let out = match self.stage {
            WorkerStage::Warmup => {
                let t = run_batch(
                    &self.ctx,
                    &self.ring,
                    self.work.as_mut(),
                    self.batch,
                    &mut self.seq,
                    &mut self.last_slot,
                    false,
                );
                if t < BATCH_TARGET * 0.5
                    && self.batch < MAX_BATCH
                    && self.warm_start.elapsed().as_secs_f64() < self.warmup
                {
                    self.batch = (self.batch * 2).min(MAX_BATCH);
                } else if self.warm_start.elapsed().as_secs_f64() >= self.warmup {
                    let n = (self.batch as f64 * BATCH_TARGET / t.max(1e-6)).round();
                    self.batch = n.clamp(1.0, MAX_BATCH as f64) as u32;
                    self.stage = WorkerStage::Measure;
                }
                None
            }
            WorkerStage::Measure => {
                let n = self.batch;
                let t =
                    run_batch(&self.ctx, &self.ring, self.work.as_mut(), n, &mut self.seq, &mut self.last_slot, false);
                let stamp = self.ring.read_stamp(&self.ctx.gl, self.last_slot);
                self.batch_stamps.push(stamp);
                self.timed += t;
                self.passes += n as u64;
                self.batch_ms.push(t * 1000.0 / n as f64);
                if self.timed >= self.seconds {
                    self.stage = WorkerStage::Probe;
                }
                None
            }
            WorkerStage::Probe => {
                let chain_live = cpu_ref::chain_batches_live(&self.batch_stamps);
                let ring_link_ok =
                    self.seq >= 2 && self.ring.verify_ring_link(&self.ctx.gl, self.last_slot, self.seq - 1);
                let chain_ok = chain_live && ring_link_ok;
                let probe_slot = (self.last_slot + 1) % RING_LEN;
                self.ring.bind_slot(&self.ctx.gl, probe_slot);
                reset_state(&self.ctx.gl);
                let _ = drain_gl_errors(&self.ctx.gl);
                let probes = self.work.probe(&self.ctx, self.ring.fbos[probe_slot]);
                let _ = self.ring.read_pixel(&self.ctx.gl, probe_slot, 0, 0);
                let gl_err = drain_gl_errors(&self.ctx.gl);
                let check = cpu_ref::evaluate_probes(&probes, chain_ok, |x, y| {
                    self.ring.read_pixel(&self.ctx.gl, probe_slot, x, y)
                });
                self.last_slot = probe_slot;
                self.seq += 1;
                self.stage = WorkerStage::Done;
                let res = if let Some(err) = gl_err {
                    fail_result(
                        self.test,
                        self.mode,
                        "api_error",
                        "Probe",
                        format!("OpenGL error 0x{err:x} reported during probe"),
                        Some(check),
                    )
                } else {
                    build_pass_or_fail_result(
                        self.test,
                        self.mode,
                        self.work.per_pass(),
                        self.passes,
                        self.timed,
                        &self.batch_ms,
                        check,
                    )
                };
                Some(res)
            }
            WorkerStage::Load | WorkerStage::Done => None,
        };
        restore_raylib_gl(&self.ctx.gl);
        out
    }
}

#[cfg(target_os = "emscripten")]
impl Drop for WebGlesStepper {
    fn drop(&mut self) {
        self.work.destroy(&self.ctx.gl);
        self.ring.destroy(&self.ctx.gl);
        restore_raylib_gl(&self.ctx.gl);
    }
}

#[cfg(target_os = "emscripten")]
fn restore_raylib_gl(gl: &GlFns) {
    unsafe {
        (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
        (gl.bind_buffer)(GL_ARRAY_BUFFER, 0);
        (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
        (gl.use_program)(0);
        for u in 0..8 {
            (gl.active_texture)(GL_TEXTURE0 + u);
            (gl.bind_texture)(GL_TEXTURE_2D, 0);
        }
        (gl.active_texture)(GL_TEXTURE0);
        (gl.disable)(GL_DEPTH_TEST);
        (gl.disable)(GL_STENCIL_TEST);
        (gl.disable)(GL_SCISSOR_TEST);
        (gl.enable)(GL_BLEND);
        (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
        (gl.enable)(GL_CULL_FACE);
        (gl.cull_face)(GL_BACK);
        (gl.front_face)(GL_CCW);
        (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        (gl.depth_mask)(GL_TRUE);
        (gl.stencil_mask)(0xFF);
        (gl.viewport)(0, 0, raylib_sys::GetRenderWidth(), raylib_sys::GetRenderHeight());
        raylib_sys::rlEnableShader(raylib_sys::rlGetShaderIdDefault());
    }
}
