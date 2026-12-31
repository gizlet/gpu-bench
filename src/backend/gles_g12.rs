//! G12 GLES workloads (child module of `gles_work`): register pressure, 4x MSAA
//! resolve, ETC2/ASTC hardware sampling, 3D/array/cube/shadow-PCF and GLES 3.1
//! compute + SSBO. Missing capabilities return `CAP_PREFIX` errors (reported as
//! `capability_missing` FAIL) — there are no software or reduced substitutes.

use super::*;
use crate::cpu_ref_g12::{self as g12, CAP_PREFIX};
use crate::result::{BlockFormat, DepthFormat, ResolveRoute, SampleFilter};

fn cap(msg: impl Into<String>) -> String {
    format!("{CAP_PREFIX}{}", msg.into())
}

fn ver_label(ctx: &GlContext) -> String {
    let (a, b) = ctx.gl_version;
    if ctx.dialect.is_gl33() {
        format!("OpenGL {a}.{b}")
    } else {
        format!("OpenGL ES {a}.{b}")
    }
}

fn upload_array_buffer(gl: &GlFns, data: &[f32]) -> GLuint {
    let mut b = 0;
    unsafe {
        (gl.gen_buffers)(1, &mut b);
        (gl.bind_buffer)(GL_ARRAY_BUFFER, b);
        (gl.buffer_data)(
            GL_ARRAY_BUFFER,
            std::mem::size_of_val(data) as GLsizeiptr,
            data.as_ptr().cast(),
            GL_STATIC_DRAW,
        );
    }
    b
}

unsafe fn draw_solid(gl: &GlFns, vbo: GLuint, first: i32, count: i32) {
    (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
    (gl.enable_vertex_attrib_array)(0);
    (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 28, std::ptr::null());
    (gl.enable_vertex_attrib_array)(1);
    (gl.vertex_attrib_pointer)(1, 4, GL_FLOAT, GL_FALSE, 28, 12 as *const c_void);
    (gl.draw_arrays)(GL_TRIANGLES, first, count);
    (gl.disable_vertex_attrib_array)(0);
    (gl.disable_vertex_attrib_array)(1);
}

fn solid_program(ctx: &GlContext) -> Result<GLuint, String> {
    let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::SOLID_2D_VS);
    let fs = format!("{}{}", sh::fs_header(ctx.dialect), sh::SOLID_FS);
    ctx.gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])
}

fn require_es3(ctx: &GlContext, what: &str) -> Result<(), String> {
    if ctx.dialect.is_es2() {
        return Err(cap(format!("{what} requires GLES 3.0 (context is {})", ver_label(ctx))));
    }
    Ok(())
}

pub(super) fn create(ctx: &GlContext, id: FullTestId) -> Result<Box<dyn GlesWorkload>, String> {
    match id {
        FullTestId::ShaderRegPressure => {
            let fs = format!("{}{}", sh::fs_header(ctx.dialect), g12::regp_gles_fs_body());
            let inner = SimpleQuadWork::new_full_fs(
                ctx,
                &fs,
                (W * H) as f64 / 1e6,
                |seq| [g12::regp_phase(seq), 0.0, 0.0, 0.0],
                [0.0; 4],
                g12::g12_regp_probes(ctx.info.api),
                TestMode::Core,
            )?;
            eprintln!(
                "[g12] shader_reg_pressure: {} bands x {} rows, full viewport, glFlush per band",
                g12::regp_bands().len(),
                g12::REGP_BAND_ROWS
            );
            Ok(Box::new(G12RegP { inner }))
        }
        FullTestId::FboMsaaResolve => Ok(Box::new(G12Msaa::new(ctx)?)),
        FullTestId::TexCompressed => Ok(Box::new(G12TexCompressed::new(ctx)?)),
        FullTestId::Tex3dArrayCube => Ok(Box::new(G12Tex3d::new(ctx)?)),
        FullTestId::ComputeSsbo => Ok(Box::new(G12Compute::new(ctx)?)),
        _ => Err(format!("{} is not a G12 test", id.key())),
    }
}

// ============================================================================
// G12.1 shader_reg_pressure (banded submission of the full 640x480 workload)
// ============================================================================

struct G12RegP {
    inner: SimpleQuadWork,
}

impl G12RegP {
    fn draw_banded(&self, gl: &GlFns, params: [f32; 4]) {
        unsafe {
            (gl.viewport)(0, 0, W, H);
            (gl.enable)(GL_SCISSOR_TEST);
            for (y0, rows) in g12::regp_bands() {
                (gl.scissor)(0, y0, W, rows);
                // Scissored clear + full-viewport quad: identical pixels to the unsplit pass
                self.inner.draw_params(gl, params);
                (gl.flush)();
            }
            (gl.disable)(GL_SCISSOR_TEST);
        }
    }
}

impl GlesWorkload for G12RegP {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute { bands: Some(g12::regp_bands().len() as u32), ..Default::default() })
    }
    fn mode(&self) -> TestMode {
        self.inner.mode
    }
    fn per_pass(&self) -> f64 {
        self.inner.per_pass
    }
    fn pass(&mut self, ctx: &GlContext, _target_fbo: GLuint, seq: u64) {
        self.draw_banded(&ctx.gl, (self.inner.param_fn)(seq));
    }
    fn probe(&mut self, ctx: &GlContext, _target_fbo: GLuint) -> Vec<Probe> {
        self.draw_banded(&ctx.gl, self.inner.probe_params);
        self.inner.probes.clone()
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.inner.destroy(gl);
    }
}

// ============================================================================
// G12.2 fbo_msaa_resolve
// ============================================================================

struct G12Msaa {
    fbo: GLuint,
    rb_color: GLuint,
    rb_depth: GLuint,
    prog: GLuint,
    vbo: GLuint,
    n_opaque: i32,
    n_alpha: i32,
    samples: u32,
}

impl G12Msaa {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        require_es3(ctx, "4x MSAA renderbuffers")?;
        let (Some(rbms), Some(_)) = (gl.renderbuffer_storage_multisample, gl.blit_framebuffer) else {
            return Err(cap("glRenderbufferStorageMultisample / glBlitFramebuffer unavailable"));
        };
        let query = gl.get_renderbuffer_parameteriv.ok_or_else(|| cap("cannot query actual renderbuffer samples"))?;
        let mut max_samples = 0;
        unsafe { (gl.get_integerv)(GL_MAX_SAMPLES, &mut max_samples) };
        if max_samples < g12::MSAA_SAMPLES as GLint {
            return Err(cap(format!("GL_MAX_SAMPLES = {max_samples} < 4")));
        }
        let (mut fbo, mut rbs) = (0, [0u32; 2]);
        let _ = drain_gl_errors(gl);
        let (samples, depth_samples) = unsafe {
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.gen_renderbuffers)(2, rbs.as_mut_ptr());
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbs[0]);
            rbms(GL_RENDERBUFFER, 4, GL_RGBA8, W, H);
            let mut got = 0;
            query(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &mut got);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbs[1]);
            rbms(GL_RENDERBUFFER, 4, GL_DEPTH24_STENCIL8, W, H);
            let mut depth_count = 0;
            query(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &mut depth_count);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbs[0]);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbs[1]);
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            let err = drain_gl_errors(gl);
            if st != GL_FRAMEBUFFER_COMPLETE || err.is_some() {
                (gl.delete_framebuffers)(1, &fbo);
                (gl.delete_renderbuffers)(2, rbs.as_ptr());
                return Err(cap(format!("4x MSAA RGBA8+D24S8 framebuffer unusable (status 0x{st:x}, error {err:?})")));
            }
            (got, depth_count)
        };
        if samples != g12::MSAA_SAMPLES as GLint || depth_samples != samples {
            unsafe {
                (gl.delete_framebuffers)(1, &fbo);
                (gl.delete_renderbuffers)(2, rbs.as_ptr());
            }
            return Err(cap(format!(
                "4x sample count required, driver allocated color={samples}, depth={depth_samples}"
            )));
        }
        eprintln!(
            "[g12] fbo_msaa_resolve: GLES RGBA8 + DEPTH24_STENCIL8 renderbuffers, {samples} samples, blit resolve"
        );
        let prog = solid_program(ctx)?;
        let (verts, n_opaque, n_alpha) = g12::g12_msaa_verts(false);
        let vbo = upload_array_buffer(gl, &verts);
        Ok(Self {
            fbo,
            rb_color: rbs[0],
            rb_depth: rbs[1],
            prog,
            vbo,
            n_opaque: n_opaque as i32,
            n_alpha: n_alpha as i32,
            samples: samples as u32,
        })
    }

    fn draw(&self, ctx: &GlContext, target_fbo: GLuint) {
        let gl = &ctx.gl;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.depth_mask)(GL_TRUE);
            clear_rgba(gl, g12::MSAA_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.use_program)(self.prog);
            draw_solid(gl, self.vbo, 0, self.n_opaque);
            (gl.depth_mask)(GL_FALSE);
            (gl.enable)(GL_BLEND);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
            (gl.blend_func_separate)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
            draw_solid(gl, self.vbo, self.n_opaque, self.n_alpha);
            (gl.disable)(GL_BLEND);
            (gl.depth_mask)(GL_TRUE);
            (gl.disable)(GL_DEPTH_TEST);

            // Multisample resolve into the ring target
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, self.fbo);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, target_fbo);
            (gl.blit_framebuffer.unwrap())(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            if let Some(inv) = gl.invalidate_framebuffer {
                let atts = [GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT];
                inv(GL_READ_FRAMEBUFFER, 2, atts.as_ptr());
            }
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
        }
    }
}

impl GlesWorkload for G12Msaa {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute {
            resolve: Some(ResolveRoute::Blit),
            samples: Some(self.samples),
            depth_format: Some(DepthFormat::D24UnormS8Uint),
            ..Default::default()
        })
    }
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, _seq: u64) {
        self.draw(ctx, target_fbo);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(ctx, target_fbo);
        g12::g12_msaa_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_framebuffers)(1, &self.fbo);
            (gl.delete_renderbuffers)(2, [self.rb_color, self.rb_depth].as_ptr());
        }
    }
}

// ============================================================================
// G12.3 tex_compressed (ES2: ETC1 RGB8 OES, on the GPUs of PCs S3TC DXT1; ES3/GL33: ETC2 RGB8 + ASTC 4x4 LDR)
// ============================================================================

const TEXC_ES2_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uEtc;
uniform vec4 uParams;
vec3 tapE(vec2 p, vec2 o) {
    vec2 t = mod(p + o, 256.0);
    return TEX(uEtc, (t + 0.5) / 256.0).rgb;
}
void main() {
    vec2 p = floor(gl_FragCoord.xy) + vec2(uParams.y, 0.0);
    vec3 e = tapE(p, vec2(0.0, 0.0)) + tapE(p, vec2(97.0, 31.0)) + tapE(p, vec2(53.0, 149.0)) + tapE(p, vec2(211.0, 77.0))
           + tapE(p, vec2(13.0, 190.0)) + tapE(p, vec2(150.0, 9.0)) + tapE(p, vec2(71.0, 71.0)) + tapE(p, vec2(230.0, 201.0));
    FRAG = vec4(e * 0.125, 1.0);
}
";

const TEXC_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uEtc;
uniform sampler2D uAstc;
uniform vec4 uParams;
vec3 tapE(ivec2 p, ivec2 o) {
    ivec2 t = (p + o) % ivec2(256);
    return TEX(uEtc, (vec2(t) + 0.5) / 256.0).rgb;
}
vec3 tapA(ivec2 p, ivec2 o) {
    ivec2 t = (p + o) % ivec2(256);
    return TEX(uAstc, (vec2(t) + 0.5) / 256.0).rgb;
}
void main() {
    ivec2 p = ivec2(floor(gl_FragCoord.xy)) + ivec2(int(uParams.y), 0);
    vec3 e = tapE(p, ivec2(0, 0)) + tapE(p, ivec2(97, 31)) + tapE(p, ivec2(53, 149)) + tapE(p, ivec2(211, 77));
    vec3 a = tapA(p, ivec2(13, 190)) + tapA(p, ivec2(150, 9)) + tapA(p, ivec2(71, 71)) + tapA(p, ivec2(230, 201));
    FRAG = vec4(e * 0.125 + a * 0.125, 1.0);
}
";

struct G12TexCompressed {
    /// One texture in place of two.
    es2: bool,
    /// GLES 2.0 without ETC1: the texture holds S3TC.
    s3tc: bool,
    prog: GLuint,
    tex: [GLuint; 2],
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    u_etc: GLint,
    u_astc: GLint,
}

impl G12TexCompressed {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let Some(ctex) = gl.compressed_tex_image_2d else {
            return Err(cap("glCompressedTexImage2D unavailable"));
        };
        let es2 = ctx.dialect.is_es2();
        let s3tc = es2 && !has_extension_token(&ctx.extensions, "GL_OES_compressed_ETC1_RGB8_texture");
        let mut tex = [0u32; 2];
        let _ = drain_gl_errors(gl);
        if es2 {
            if s3tc && !has_extension_token(&ctx.extensions, "GL_EXT_texture_compression_s3tc") {
                return Err(cap(format!(
                    "{} lacks ETC1 (GL_OES_compressed_ETC1_RGB8_texture) and S3TC (GL_EXT_texture_compression_s3tc)",
                    ver_label(ctx)
                )));
            }
            let (format, name, data) = if s3tc {
                (GL_COMPRESSED_RGB_S3TC_DXT1_EXT, "S3TC DXT1", g12::dxt1_texture_bytes())
            } else {
                (GL_ETC1_RGB8_OES, "ETC1 RGB8", g12::etc1_texture_bytes())
            };
            unsafe {
                (gl.gen_textures)(1, &mut tex[0]);
                (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
                (gl.bind_texture)(GL_TEXTURE_2D, tex[0]);
                ctex(GL_TEXTURE_2D, 0, format, 256, 256, 0, data.len() as GLsizei, data.as_ptr().cast());
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT as GLint);
                if let Some(err) = drain_gl_errors(gl) {
                    (gl.delete_textures)(1, &tex[0]);
                    return Err(cap(format!("glCompressedTexImage2D({name}) rejected with 0x{err:x}")));
                }
            }
            eprintln!("[g12] tex_compressed: {name} 256x256 (8 taps/px), LINEAR");
        } else {
            let etc2_ok = !ctx.dialect.is_gl33()
                || has_extension_token(&ctx.extensions, "GL_ARB_ES3_compatibility")
                || ctx.gl_version >= (4, 3);
            let astc_ok = has_extension_token(&ctx.extensions, "GL_KHR_texture_compression_astc_ldr")
                || has_extension_token(&ctx.extensions, "GL_OES_texture_compression_astc");
            if !etc2_ok || !astc_ok {
                let mut missing = Vec::new();
                if !etc2_ok {
                    missing.push("ETC2 (GL_COMPRESSED_RGB8_ETC2)");
                }
                if !astc_ok {
                    missing.push("ASTC LDR (GL_KHR_texture_compression_astc_ldr)");
                }
                return Err(cap(format!("{} lacks {}", ver_label(ctx), missing.join(" and "))));
            }
            unsafe {
                (gl.gen_textures)(2, tex.as_mut_ptr());
                (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
                for (i, (fmt, data)) in [
                    (GL_COMPRESSED_RGB8_ETC2, g12::etc2_texture_bytes()),
                    (GL_COMPRESSED_RGBA_ASTC_4X4_KHR, g12::astc_texture_bytes()),
                ]
                .into_iter()
                .enumerate()
                {
                    (gl.bind_texture)(GL_TEXTURE_2D, tex[i]);
                    ctex(GL_TEXTURE_2D, 0, fmt, 256, 256, 0, data.len() as GLsizei, data.as_ptr().cast());
                    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GLint);
                    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GLint);
                    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT as GLint);
                    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT as GLint);
                    if let Some(err) = drain_gl_errors(gl) {
                        (gl.delete_textures)(2, tex.as_ptr());
                        let name = if i == 0 { "ETC2 RGB8" } else { "ASTC 4x4" };
                        return Err(cap(format!("glCompressedTexImage2D({name}) rejected with 0x{err:x}")));
                    }
                }
            }
            eprintln!(
                "[g12] tex_compressed: GL_COMPRESSED_RGB8_ETC2 + GL_COMPRESSED_RGBA_ASTC_4x4_KHR 256x256, LINEAR"
            );
        }
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs_body = if es2 { TEXC_ES2_FS } else { TEXC_FS };
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), fs_body);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let (vbo, ebo) = make_unit_quad(gl);
        Ok(Self {
            es2,
            s3tc,
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_params: gl.uloc(prog, c"uParams"),
            u_etc: gl.uloc(prog, c"uEtc"),
            u_astc: if es2 { -1 } else { gl.uloc(prog, c"uAstc") },
            prog,
            tex,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, shift: f32) {
        unsafe {
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.uniform4fv)(self.u_params, 1, [0.0, shift, 0.0, 0.0].as_ptr());
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex[0]);
            (gl.uniform1i)(self.u_etc, 0);
            if !self.es2 {
                (gl.active_texture)(GL_TEXTURE0 + 1);
                (gl.bind_texture)(GL_TEXTURE_2D, self.tex[1]);
                (gl.uniform1i)(self.u_astc, 1);
            }
            draw_unit_quad(gl, self.vbo, self.ebo);
            (gl.active_texture)(GL_TEXTURE0);
        }
    }
}

impl GlesWorkload for G12TexCompressed {
    fn hw_route(&self) -> Option<HwRoute> {
        let blocks = self.s3tc.then_some(BlockFormat::S3tcDxt1);
        Some(HwRoute { filter: Some(SampleFilter::Linear), blocks, ..Default::default() })
    }
    fn frame_verifier(&self) -> Option<FrameVerifier> {
        self.s3tc.then_some(g12::verify_texc_s3tc_frame)
    }
    fn per_pass(&self) -> f64 {
        g12::texc_taps_per_pass() / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, _fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, (seq % 7) as f32);
    }
    fn probe(&mut self, ctx: &GlContext, _fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, 0.0);
        g12::g12_texc_probes_for(ctx.info.api)
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            if self.es2 {
                (gl.delete_textures)(1, &self.tex[0]);
            } else {
                (gl.delete_textures)(2, self.tex.as_ptr());
            }
            (gl.delete_buffers)(2, [self.vbo, self.ebo].as_ptr());
        }
    }
}

// ============================================================================
// G12.4 tex_3d_array_cube
// ============================================================================

const TEX3D_FS: &str = "
precision highp sampler3D;
precision highp sampler2DShadow;
precision highp samplerCube;
precision highp sampler2DArray;
VARY vec2 vUv;
uniform sampler3D u3d;
uniform sampler2DArray uArr;
uniform samplerCube uCube;
uniform sampler2DShadow uShadow;
uniform vec4 uParams;
uniform vec4 uOrigin;
uniform vec4 uRefs;
vec3 cubeDir(int face, int i, int j) {
    float sc = (float(i) + 0.5) / 16.0 - 1.0;
    float tc = (float(j) + 0.5) / 16.0 - 1.0;
    if (face == 0) { return vec3(1.0, -tc, -sc); }
    else if (face == 1) { return vec3(-1.0, -tc, sc); }
    else if (face == 2) { return vec3(sc, 1.0, tc); }
    else if (face == 3) { return vec3(sc, -1.0, -tc); }
    else if (face == 4) { return vec3(sc, -tc, 1.0); }
    return vec3(-sc, -tc, -1.0);
}
void main() {
    ivec2 p = ivec2(floor(gl_FragCoord.xy - uOrigin.xy));
    int sh = int(uParams.y);
    int mode = int(uParams.x + 0.5);
    vec3 col = vec3(0.0);
    if (mode == 0) {
        for (int k = 0; k < 4; k++) {
            int tx = (p.x + 7 * k + sh) % 32;
            int ty = (p.y + 11 * k) % 32;
            int tz = (p.x / 32 + p.y / 32 + 3 * k) % 15;
            vec3 c = vec3(float(tx) + 0.75, float(ty) + 0.5, float(tz) + 1.0) / vec3(32.0, 32.0, 16.0);
            col += texture(u3d, c).rgb;
        }
        col *= 0.25;
    } else if (mode == 1) {
        for (int k = 0; k < 4; k++) {
            int tx = (p.x + 13 * k + sh) % 64;
            int ty = (p.y + 5 * k) % 64;
            int layer = (p.x / 16 + p.y / 16 + 3 * k) % 8;
            col += texture(uArr, vec3((float(tx) + 1.0) / 64.0, (float(ty) + 0.75) / 64.0, float(layer))).rgb;
        }
        col *= 0.25;
    } else if (mode == 2) {
        for (int k = 0; k < 4; k++) {
            int face = (k + p.x / 40 + p.y / 40) % 6;
            int i = (p.x + 5 * k + sh) % 32;
            int j = (p.y + 9 * k) % 32;
            col += texture(uCube, cubeDir(face, i, j)).rgb;
        }
        col *= 0.25;
    } else {
        int band = p.x / 80;
        float r = uRefs.x;
        if (band == 1) { r = uRefs.y; } else if (band == 2) { r = uRefs.z; } else if (band == 3) { r = uRefs.w; }
        int tx = (p.x * 2 / 5 + sh) % 128;
        int ty = p.y * 8 / 15;
        float lit = 0.0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                ivec2 t = clamp(ivec2(tx + dx, ty + dy), ivec2(0), ivec2(127));
                lit += texture(uShadow, vec3((vec2(t) + 0.5) / 128.0, r));
            }
        }
        lit = lit / 9.0;
        col = mix(vec3(0.10, 0.12, 0.20), vec3(0.95, 0.85, 0.55), lit);
    }
    FRAG = vec4(col, 1.0);
}
";

struct G12Tex3d {
    prog: GLuint,
    caster_prog: GLuint,
    tex: [GLuint; 4], // 3D, array, cube, shadow depth
    shadow_fbo: GLuint,
    caster_vbo: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_params: GLint,
    u_origin: GLint,
    u_refs: GLint,
    u_samplers: [GLint; 4],
}

impl G12Tex3d {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        require_es3(ctx, "3D / array / shadow textures")?;
        let (Some(tex3d), Some(draw_bufs)) = (gl.tex_image_3d, gl.draw_buffers) else {
            return Err(cap("glTexImage3D / glDrawBuffers unavailable"));
        };
        let mut tex = [0u32; 4];
        let mut shadow_fbo = 0;
        let _ = drain_gl_errors(gl);
        unsafe {
            (gl.gen_textures)(4, tex.as_mut_ptr());
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            let params = |target: GLenum, filter: GLenum, wrap: GLenum| {
                (gl.tex_parameteri)(target, GL_TEXTURE_MIN_FILTER, filter as GLint);
                (gl.tex_parameteri)(target, GL_TEXTURE_MAG_FILTER, filter as GLint);
                (gl.tex_parameteri)(target, GL_TEXTURE_WRAP_S, wrap as GLint);
                (gl.tex_parameteri)(target, GL_TEXTURE_WRAP_T, wrap as GLint);
                (gl.tex_parameteri)(target, GL_TEXTURE_WRAP_R, wrap as GLint);
            };
            // 3D 32x32x16
            let mut d3 = Vec::with_capacity((32 * 32 * 16 * 4) as usize);
            for z in 0..g12::T3D_D {
                for y in 0..g12::T3D_W {
                    for x in 0..g12::T3D_W {
                        d3.extend_from_slice(&g12::t3d_texel(x, y, z));
                    }
                }
            }
            (gl.bind_texture)(GL_TEXTURE_3D, tex[0]);
            tex3d(GL_TEXTURE_3D, 0, GL_RGBA8 as GLint, 32, 32, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, d3.as_ptr().cast());
            params(GL_TEXTURE_3D, GL_LINEAR, GL_REPEAT);
            // 2D array 64x64x8
            let mut da = Vec::with_capacity((64 * 64 * 8 * 4) as usize);
            for l in 0..g12::TARR_LAYERS {
                for y in 0..g12::TARR_W {
                    for x in 0..g12::TARR_W {
                        da.extend_from_slice(&g12::tarr_texel(x, y, l));
                    }
                }
            }
            (gl.bind_texture)(GL_TEXTURE_2D_ARRAY, tex[1]);
            tex3d(
                GL_TEXTURE_2D_ARRAY,
                0,
                GL_RGBA8 as GLint,
                64,
                64,
                8,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                da.as_ptr().cast(),
            );
            params(GL_TEXTURE_2D_ARRAY, GL_LINEAR, GL_REPEAT);
            // Cube 6 x 32x32
            (gl.bind_texture)(GL_TEXTURE_CUBE_MAP, tex[2]);
            for f in 0..6u32 {
                let mut dc = Vec::with_capacity(32 * 32 * 4);
                for j in 0..g12::TCUBE_W {
                    for i in 0..g12::TCUBE_W {
                        dc.extend_from_slice(&g12::tcube_texel(f, i, j));
                    }
                }
                (gl.tex_image_2d)(
                    GL_TEXTURE_CUBE_MAP_POSITIVE_X + f,
                    0,
                    GL_RGBA8 as GLint,
                    32,
                    32,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    dc.as_ptr().cast(),
                );
            }
            params(GL_TEXTURE_CUBE_MAP, GL_LINEAR, GL_CLAMP_TO_EDGE);
            // Shadow map: 128x128 DEPTH_COMPONENT16 compare texture
            (gl.bind_texture)(GL_TEXTURE_2D, tex[3]);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_DEPTH_COMPONENT16 as GLint,
                128,
                128,
                0,
                GL_DEPTH_COMPONENT,
                GL_UNSIGNED_SHORT,
                std::ptr::null(),
            );
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL as GLint);
            (gl.gen_framebuffers)(1, &mut shadow_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, shadow_fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex[3], 0);
            let none = [GL_NONE];
            draw_bufs(1, none.as_ptr());
            if let Some(rb) = gl.read_buffer {
                rb(GL_NONE);
            }
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            let err = drain_gl_errors(gl);
            if st != GL_FRAMEBUFFER_COMPLETE || err.is_some() {
                (gl.delete_textures)(4, tex.as_ptr());
                (gl.delete_framebuffers)(1, &shadow_fbo);
                return Err(cap(format!(
                    "3D/array/cube/DEPTH_COMPONENT16 shadow setup failed (fbo 0x{st:x}, error {err:?})"
                )));
            }
        }
        eprintln!("[g12] tex_3d_array_cube: GLES RGBA8 3D/array/cube + DEPTH_COMPONENT16 compare (LEQUAL, LINEAR)");
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), TEX3D_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let caster_prog = solid_program(ctx)?;
        let caster_vbo = upload_array_buffer(gl, &g12::shadow_caster_verts(false));
        let (vbo, ebo) = make_unit_quad(gl);
        Ok(Self {
            u_pos: gl.uloc(prog, c"uPosScaleBias"),
            u_uv: gl.uloc(prog, c"uUvLayer"),
            u_z: gl.uloc(prog, c"uZ"),
            u_params: gl.uloc(prog, c"uParams"),
            u_origin: gl.uloc(prog, c"uOrigin"),
            u_refs: gl.uloc(prog, c"uRefs"),
            u_samplers: [
                gl.uloc(prog, c"u3d"),
                gl.uloc(prog, c"uArr"),
                gl.uloc(prog, c"uCube"),
                gl.uloc(prog, c"uShadow"),
            ],
            prog,
            caster_prog,
            tex,
            shadow_fbo,
            caster_vbo,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, shift: f32) {
        unsafe {
            // Shadow map re-rendered every pass
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.shadow_fbo);
            (gl.viewport)(0, 0, g12::SHADOW_W as i32, g12::SHADOW_W as i32);
            (gl.depth_mask)(GL_TRUE);
            gl.clear_depth_val(1.0);
            (gl.clear)(GL_DEPTH_BUFFER_BIT);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.use_program)(self.caster_prog);
            draw_solid(gl, self.caster_vbo, 0, (g12::SHADOW_CASTERS.len() * 6) as i32);
            (gl.disable)(GL_DEPTH_TEST);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.use_program)(self.prog);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            let r = g12::SHADOW_REFS;
            (gl.uniform4fv)(self.u_refs, 1, r.as_ptr());
            for (unit, (&target, &t)) in [GL_TEXTURE_3D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_2D]
                .iter()
                .zip(self.tex.iter())
                .enumerate()
            {
                (gl.active_texture)(GL_TEXTURE0 + unit as GLenum);
                (gl.bind_texture)(target, t);
                (gl.uniform1i)(self.u_samplers[unit], unit as GLint);
            }
            for (mode, &(ox, oy)) in g12::T3D_ORIGINS.iter().enumerate() {
                (gl.viewport)(ox, oy, 320, 240);
                (gl.uniform4fv)(self.u_params, 1, [mode as f32, shift, 0.0, 0.0].as_ptr());
                (gl.uniform4fv)(self.u_origin, 1, [ox as f32, oy as f32, 0.0, 0.0].as_ptr());
                draw_unit_quad(gl, self.vbo, self.ebo);
            }
            (gl.active_texture)(GL_TEXTURE0);
            (gl.viewport)(0, 0, W, H);
        }
    }
}

impl GlesWorkload for G12Tex3d {
    fn hw_route(&self) -> Option<HwRoute> {
        Some(HwRoute {
            depth_format: Some(DepthFormat::D16Unorm),
            filter: Some(SampleFilter::Linear),
            ..Default::default()
        })
    }
    fn per_pass(&self) -> f64 {
        g12::t3d_taps_per_pass() / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, (seq % 5) as f32);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0.0);
        g12::g12_t3d_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_program)(self.caster_prog);
            (gl.delete_textures)(4, self.tex.as_ptr());
            (gl.delete_framebuffers)(1, &self.shadow_fbo);
            (gl.delete_buffers)(3, [self.caster_vbo, self.vbo, self.ebo].as_ptr());
        }
    }
}

// ============================================================================
// G12.5 compute_ssbo (GLES 3.1 / GL 4.3)
// ============================================================================

const CS_BLIT_FS: &str = "
VARY vec2 vUv;
uniform highp sampler2D uImg;
void main() {
    FRAG = vec4(texelFetch(uImg, ivec2(floor(gl_FragCoord.xy)), 0).rgb, 1.0);
}
";

struct G12Compute {
    cs1: GLuint,
    cs2: GLuint,
    blit: GLuint,
    ssbo: GLuint,
    img: GLuint,
    vbo: GLuint,
    ebo: GLuint,
    u_cs_params: GLint,
    u_pos: GLint,
    u_uv: GLint,
    u_z: GLint,
    u_img: GLint,
}

impl G12Compute {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let need = if ctx.dialect.is_gl33() { (4, 3) } else { (3, 1) };
        if ctx.dialect.is_es2() || ctx.gl_version < need {
            return Err(cap(format!(
                "compute shaders require {} {}.{} (context is {})",
                if ctx.dialect.is_gl33() { "OpenGL" } else { "OpenGL ES" },
                need.0,
                need.1,
                ver_label(ctx)
            )));
        }
        let (Some(_), Some(_), Some(bind_img), Some(storage), Some(bbb)) =
            (gl.dispatch_compute, gl.memory_barrier, gl.bind_image_texture, gl.tex_storage_2d, gl.bind_buffer_base)
        else {
            return Err(cap(format!("{} is missing compute entry points", ver_label(ctx))));
        };
        let (s1, s2) = g12::cs_gles_sources(!ctx.dialect.is_gl33());
        let cs1 = gl.compile_compute_program(&s1)?;
        let cs2 = gl.compile_compute_program(&s2)?;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), sh::QUAD_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), CS_BLIT_FS);
        let blit = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let (mut ssbo, mut img) = (0, 0);
        let _ = drain_gl_errors(gl);
        unsafe {
            (gl.gen_buffers)(1, &mut ssbo);
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, ssbo);
            (gl.buffer_data)(GL_SHADER_STORAGE_BUFFER, (W * H * 16) as GLsizeiptr, std::ptr::null(), GL_DYNAMIC_COPY);
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, 0);
            bbb(GL_SHADER_STORAGE_BUFFER, 1, ssbo);
            (gl.gen_textures)(1, &mut img);
            (gl.bind_texture)(GL_TEXTURE_2D, img);
            storage(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            bind_img(2, img, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
            if let Some(err) = drain_gl_errors(gl) {
                (gl.delete_buffers)(1, &ssbo);
                (gl.delete_textures)(1, &img);
                return Err(cap(format!("SSBO / image-store setup rejected with 0x{err:x}")));
            }
        }
        eprintln!("[g12] compute_ssbo: {} compute, std430 SSBO {} B, rgba8 image store", ver_label(ctx), W * H * 16);
        let (vbo, ebo) = make_unit_quad(gl);
        Ok(Self {
            u_cs_params: gl.uloc(cs1, c"uParams"),
            u_pos: gl.uloc(blit, c"uPosScaleBias"),
            u_uv: gl.uloc(blit, c"uUvLayer"),
            u_z: gl.uloc(blit, c"uZ"),
            u_img: gl.uloc(blit, c"uImg"),
            cs1,
            cs2,
            blit,
            ssbo,
            img,
            vbo,
            ebo,
        })
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, phase: f32) {
        let dispatch = gl.dispatch_compute.unwrap();
        let barrier = gl.memory_barrier.unwrap();
        unsafe {
            // Order against the previous pass' SSBO reads / image fetches
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            gl.bind_buffer_base.unwrap()(GL_SHADER_STORAGE_BUFFER, 1, self.ssbo);
            (gl.use_program)(self.cs1);
            (gl.uniform4fv)(self.u_cs_params, 1, [phase, 0.0, 0.0, 0.0].as_ptr());
            dispatch(W as u32 / g12::CS_GROUP, H as u32 / g12::CS_GROUP, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            (gl.use_program)(self.cs2);
            gl.bind_image_texture.unwrap()(2, self.img, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
            dispatch(W as u32 / g12::CS_GROUP, H as u32 / g12::CS_GROUP, 1);
            barrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.use_program)(self.blit);
            (gl.uniform4fv)(self.u_pos, 1, [1.0f32, 1.0, 0.0, 0.0].as_ptr());
            (gl.uniform4fv)(self.u_uv, 1, [0.0f32, 0.0, 1.0, 1.0].as_ptr());
            if self.u_z >= 0 {
                (gl.uniform1f)(self.u_z, 0.0);
            }
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.img);
            (gl.uniform1i)(self.u_img, 0);
            draw_unit_quad(gl, self.vbo, self.ebo);
        }
    }
}

impl GlesWorkload for G12Compute {
    fn per_pass(&self) -> f64 {
        (W * H) as f64 / 1e6
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, g12::cs_phase(seq));
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0.0);
        g12::g12_cs_probes()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.cs1);
            (gl.delete_program)(self.cs2);
            (gl.delete_program)(self.blit);
            (gl.delete_buffers)(3, [self.ssbo, self.vbo, self.ebo].as_ptr());
            (gl.delete_textures)(1, &self.img);
        }
    }
}
