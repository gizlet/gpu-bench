//! G11.7 `multisampler_dynamic_rop` on GLES 2.0 / 3.0 / GL 3.3 (child module of `gles_work`).
//!
//! Mirrors the Vulkan PPSSPP workload: 3 combined samplers, offscreen FBO with stencil,
//! 6-vertex `GL_TRIANGLE_FAN` draws, dynamic `glStencilFuncSeparate` reference +
//! `glBlendColor` constant-color blending, and a 3-sampler composite into the 4-FBO ring.

use super::*;
use crate::multisampler_rop as mrop;

const MROP_VS: &str = "
ATTR vec2 aPos;
ATTR vec2 aUv;
VARY vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
";

const MROP_PASS1_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform sampler2D uTexC;
uniform vec4 uParams;
void main() {
    vec2 p = floor(gl_FragCoord.xy) + vec2(uParams.x, 0.0);
    vec3 col;
    if (uParams.y < 0.5) {
        vec3 ca = TEX(uTexA, (mod(p, 128.0) + 0.5) / 128.0).rgb;
        vec3 cb = TEX(uTexB, (mod(p + vec2(19.0, 31.0), 128.0) + 0.5) / 128.0).rgb;
        vec3 cc = TEX(uTexC, (mod(p + vec2(41.0, 13.0), 128.0) + 0.5) / 128.0).rgb;
        col = ca * 0.45 + cb * 0.35 + cc * 0.20;
    } else {
        vec3 ca = TEX(uTexA, (mod(p + vec2(59.0, 17.0), 128.0) + 0.5) / 128.0).rgb;
        vec3 cb = TEX(uTexB, (mod(p + vec2(7.0, 67.0), 128.0) + 0.5) / 128.0).rgb;
        vec3 cc = TEX(uTexC, (mod(p + vec2(83.0, 29.0), 128.0) + 0.5) / 128.0).rgb;
        col = ca * 0.35 + cb * 0.45 + cc * 0.20;
    }
    FRAG = vec4(clamp(col, 0.0, 1.0), 1.0);
}
";

const MROP_COMP_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform sampler2D uOff;
uniform vec4 uParams;
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec3 cOff = TEX(uOff, (p + 0.5) / vec2(640.0, 480.0)).rgb;
    vec2 q = mod(p + vec2(32.0, 24.0), vec2(640.0, 480.0));
    vec3 cOff2 = TEX(uOff, (q + 0.5) / vec2(640.0, 480.0)).rgb;
    vec2 ps = p + vec2(uParams.x, 0.0);
    vec3 ca = TEX(uTexA, (mod(ps + vec2(11.0, 7.0), 128.0) + 0.5) / 128.0).rgb;
    vec3 cb = TEX(uTexB, (mod(ps + vec2(29.0, 43.0), 128.0) + 0.5) / 128.0).rgb;
    vec3 col = clamp(cOff * 0.60 + cOff2 * 0.15 + ca * 0.15 + cb * 0.10, 0.0, 1.0);
    FRAG = vec4(col, 1.0);
}
";

pub(super) struct GlesMultisamplerRop {
    prog1: GLuint,
    prog2: GLuint,
    vbo: GLuint,
    tex_a: GLuint,
    tex_b: GLuint,
    tex_c: GLuint,
    off_fbo: GLuint,
    off_tex: GLuint,
    off_rb_ds: GLuint,
    off_rb_s: GLuint,
    u1_a: GLint,
    u1_b: GLint,
    u1_c: GLint,
    u1_params: GLint,
    u2_a: GLint,
    u2_b: GLint,
    u2_off: GLint,
    u2_params: GLint,
}

impl GlesMultisamplerRop {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), MROP_VS);
        let fs1 = format!("{}{}", sh::fs_header(ctx.dialect), MROP_PASS1_FS);
        let fs2 = format!("{}{}", sh::fs_header(ctx.dialect), MROP_COMP_FS);
        let prog1 = gl.compile_program(&vs, &fs1, &[(0, "aPos"), (1, "aUv")])?;
        let prog2 = gl.compile_program(&vs, &fs2, &[(0, "aPos"), (1, "aUv")]).inspect_err(|_| unsafe {
            (gl.delete_program)(prog1);
        })?;

        let tex_a =
            make_rgba_tex(gl, mrop::TEX_SIZE, mrop::TEX_SIZE, mrop::tex_a_rgba8(), false, GL_NEAREST, GL_REPEAT);
        let tex_b =
            make_rgba_tex(gl, mrop::TEX_SIZE, mrop::TEX_SIZE, mrop::tex_b_rgba8(), false, GL_NEAREST, GL_REPEAT);
        let tex_c =
            make_rgba_tex(gl, mrop::TEX_SIZE, mrop::TEX_SIZE, mrop::tex_c_rgba8(), false, GL_NEAREST, GL_REPEAT);

        let g = mrop::geometry();
        let mut vbo = 0u32;
        let mut off_fbo = 0u32;
        let mut off_tex = 0u32;
        let mut off_rb_ds = 0u32;
        let mut off_rb_s = 0u32;
        let _ = drain_gl_errors(gl);

        unsafe {
            (gl.gen_buffers)(1, &mut vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(g.verts.as_slice()) as GLsizeiptr,
                g.verts.as_ptr().cast(),
                GL_STATIC_DRAW,
            );

            (gl.gen_textures)(1, &mut off_tex);
            (gl.bind_texture)(GL_TEXTURE_2D, off_tex);
            let internal = if ctx.dialect.is_es2() { GL_RGBA as GLint } else { GL_RGBA8 as GLint };
            (gl.tex_image_2d)(GL_TEXTURE_2D, 0, internal, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);

            (gl.gen_framebuffers)(1, &mut off_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, off_fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, off_tex, 0);
            #[cfg(target_os = "emscripten")]
            {
                (gl.gen_renderbuffers)(1, &mut off_rb_ds);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, off_rb_ds);
                (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_STENCIL, W, H);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, off_rb_ds);
            }
            #[cfg(not(target_os = "emscripten"))]
            if ctx.has_packed_depth_stencil {
                (gl.gen_renderbuffers)(1, &mut off_rb_ds);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, off_rb_ds);
                (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, W, H);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, off_rb_ds);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, off_rb_ds);
            } else {
                (gl.gen_renderbuffers)(1, &mut off_rb_ds);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, off_rb_ds);
                (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, W, H);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, off_rb_ds);
                (gl.gen_renderbuffers)(1, &mut off_rb_s);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, off_rb_s);
                (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_STENCIL_INDEX8, W, H);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, off_rb_s);
            }
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            let err = drain_gl_errors(gl);
            if st != GL_FRAMEBUFFER_COMPLETE || err.is_some() {
                (gl.delete_framebuffers)(1, &off_fbo);
                (gl.delete_renderbuffers)(1, &off_rb_ds);
                if off_rb_s != 0 {
                    (gl.delete_renderbuffers)(1, &off_rb_s);
                }
                (gl.delete_textures)(4, [tex_a, tex_b, tex_c, off_tex].as_ptr());
                (gl.delete_buffers)(1, &vbo);
                (gl.delete_program)(prog1);
                (gl.delete_program)(prog2);
                return Err(format!("multisampler_dynamic_rop offscreen FBO incomplete: 0x{st:x}, err {err:?}"));
            }
        }

        Ok(Self {
            u1_a: gl.uloc(prog1, c"uTexA"),
            u1_b: gl.uloc(prog1, c"uTexB"),
            u1_c: gl.uloc(prog1, c"uTexC"),
            u1_params: gl.uloc(prog1, c"uParams"),
            u2_a: gl.uloc(prog2, c"uTexA"),
            u2_b: gl.uloc(prog2, c"uTexB"),
            u2_off: gl.uloc(prog2, c"uOff"),
            u2_params: gl.uloc(prog2, c"uParams"),
            prog1,
            prog2,
            vbo,
            tex_a,
            tex_b,
            tex_c,
            off_fbo,
            off_tex,
            off_rb_ds,
            off_rb_s,
        })
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, shift: f32) {
        let g = mrop::geometry();
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, std::ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            // Pass 1: offscreen FBO stencil-write fans + dynamic constant-blend fans
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.off_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.stencil_mask)(0xFF);
            clear_rgba(gl, mrop::MROP_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

            (gl.use_program)(self.prog1);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_a);
            (gl.uniform1i)(self.u1_a, 0);
            (gl.active_texture)(GL_TEXTURE0 + 1);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_b);
            (gl.uniform1i)(self.u1_b, 1);
            (gl.active_texture)(GL_TEXTURE0 + 2);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_c);
            (gl.uniform1i)(self.u1_c, 2);

            (gl.uniform4fv)(self.u1_params, 1, [shift, 0.0, 0.0, 0.0].as_ptr());
            (gl.enable)(GL_STENCIL_TEST);
            (gl.disable)(GL_BLEND);
            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_REPLACE);
            for (sref, first_fan, count) in g.groups {
                (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_ALWAYS, sref as GLint, 0xFF);
                for k in 0..count {
                    (gl.draw_arrays)(GL_TRIANGLE_FAN, ((first_fan + k) * 6) as GLint, 6);
                }
            }

            // Dynamic stencil reference + dynamic blend constants (CONSTANT_COLOR)
            (gl.uniform4fv)(self.u1_params, 1, [shift, 1.0, 0.0, 0.0].as_ptr());
            (gl.stencil_mask)(0x00);
            (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_KEEP);
            (gl.enable)(GL_BLEND);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
            (gl.blend_func_separate)(GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_COLOR, GL_ONE, GL_ZERO);
            for (idx, sref) in [1u32, 2, 3].into_iter().enumerate() {
                let bc = mrop::BLEND_CONSTS[idx];
                (gl.blend_color)(bc[0], bc[1], bc[2], bc[3]);
                (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_EQUAL, sref as GLint, 0xFF);
                (gl.draw_arrays)(GL_TRIANGLE_FAN, g.fullscreen_first as GLint, 6);
            }
            (gl.disable)(GL_BLEND);
            (gl.disable)(GL_STENCIL_TEST);
            (gl.stencil_mask)(0xFF);

            // Pass 2: composite into 4-FBO ring target using 3 combined samplers + TRIANGLE_FAN
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.use_program)(self.prog2);
            (gl.uniform4fv)(self.u2_params, 1, [shift, 0.0, 0.0, 0.0].as_ptr());
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_a);
            (gl.uniform1i)(self.u2_a, 0);
            (gl.active_texture)(GL_TEXTURE0 + 1);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_b);
            (gl.uniform1i)(self.u2_b, 1);
            (gl.active_texture)(GL_TEXTURE0 + 2);
            (gl.bind_texture)(GL_TEXTURE_2D, self.off_tex);
            (gl.uniform1i)(self.u2_off, 2);
            (gl.draw_arrays)(GL_TRIANGLE_FAN, g.fullscreen_first as GLint, 6);

            (gl.active_texture)(GL_TEXTURE0);
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }
}

impl GlesWorkload for GlesMultisamplerRop {
    fn per_pass(&self) -> f64 {
        mrop::mpix_per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, (seq % 11) as f32);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0.0);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog1);
            (gl.delete_program)(self.prog2);
            (gl.delete_buffers)(1, &self.vbo);
            (gl.delete_textures)(4, [self.tex_a, self.tex_b, self.tex_c, self.off_tex].as_ptr());
            (gl.delete_framebuffers)(1, &self.off_fbo);
            (gl.delete_renderbuffers)(1, &self.off_rb_ds);
            if self.off_rb_s != 0 {
                (gl.delete_renderbuffers)(1, &self.off_rb_s);
            }
        }
    }
}
