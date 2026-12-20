//! G11.4 `fbo_feedback_atlas` on GLES 2.0 / 3.0 (child module of `gles_work`).
//! Every sub-rect copy is a real `glCopyTexSubImage2D` from the bound atlas
//! framebuffer into a separate texture, sampled straight back into the same
//! atlas FBO with RGB-only writes, scissor and blending. The op list and
//! the CPU frame model live in `cpu_ref_atlas`.

use super::*;
use crate::cpu_ref_atlas::{self as fa, Blend, DrawOp, Op, Source, Target};

const ATLAS_VS: &str = "
ATTR vec2 aPos;
ATTR vec2 aUv;
uniform vec4 uShift;
VARY vec2 vUv;
void main() {
    vUv = aUv + uShift.xy;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
";

const ATLAS_FS: &str = "
VARY vec2 vUv;
uniform sampler2D uTex;
uniform vec4 uK;
void main() {
    vec4 t = TEX(uTex, vUv);
    FRAG = vec4(t.rgb * uK.x + vec3(t.a * uK.y), t.a);
}
";

pub(super) struct G11FeedbackAtlas {
    prog: GLuint,
    u_shift: GLint,
    u_k: GLint,
    u_tex: GLint,
    src_tex: GLuint,
    copy_tex: GLuint,
    prod: OffscreenFbo,
    atlas: OffscreenFbo,
    vbo: GLuint,
    ebo: GLuint,
    /// `GPU_BENCH_TEST_FAULT=skip_copy`: drop the third sub-rect copy (verifier self-test).
    skip_copy: bool,
}

impl G11FeedbackAtlas {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let vs = format!("{}{}", sh::vs_header(ctx.dialect), ATLAS_VS);
        let fs = format!("{}{}", sh::fs_header(ctx.dialect), ATLAS_FS);
        let prog = gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aUv")])?;
        let _ = drain_gl_errors(gl);
        let src_tex = make_rgba_tex(
            gl,
            fa::SRC_W as u32,
            fa::SRC_H as u32,
            &fa::src_texture_bytes(),
            false,
            GL_NEAREST,
            GL_CLAMP_TO_EDGE,
        );
        let zeros = vec![0u8; (fa::ATLAS_W * fa::ATLAS_H * 4) as usize];
        let copy_tex =
            make_rgba_tex(gl, fa::ATLAS_W as u32, fa::ATLAS_H as u32, &zeros, false, GL_NEAREST, GL_CLAMP_TO_EDGE);
        let prod = OffscreenFbo::new(ctx, fa::PROD_W, fa::PROD_H, false, GL_NEAREST)?;
        let atlas = OffscreenFbo::new(ctx, fa::ATLAS_W, fa::ATLAS_H, false, GL_NEAREST)?;
        let g = fa::geometry();
        let (mut vbo, mut ebo) = (0, 0);
        unsafe {
            (gl.gen_buffers)(1, &mut vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(g.verts.as_slice()) as GLsizeiptr,
                g.verts.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.gen_buffers)(1, &mut ebo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(g.indices.as_slice()) as GLsizeiptr,
                g.indices.as_ptr().cast(),
                GL_STATIC_DRAW,
            );
            (gl.bind_buffer)(GL_ARRAY_BUFFER, 0);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
        }
        eprintln!(
            "[g11] fbo_feedback_atlas: glCopyTexSubImage2D x6 into a separate texture, {} indexed tris/pass, {:.3} MPix/pass",
            fa::triangles_per_pass(),
            fa::mpix_per_pass()
        );
        if let Some(err) = drain_gl_errors(gl) {
            return Err(format!("fbo_feedback_atlas setup raised GL error 0x{err:x}"));
        }
        Ok(Self {
            u_shift: gl.uloc(prog, c"uShift"),
            u_k: gl.uloc(prog, c"uK"),
            u_tex: gl.uloc(prog, c"uTex"),
            prog,
            src_tex,
            copy_tex,
            prod,
            atlas,
            vbo,
            ebo,
            skip_copy: injected_fault().as_deref() == Some("skip_copy"),
        })
    }

    fn bind_target(&self, gl: &GlFns, t: Target, ring: GLuint) {
        let (fbo, w, h) = match t {
            Target::Producer => (self.prod.fbo, fa::PROD_W, fa::PROD_H),
            Target::Atlas => (self.atlas.fbo, fa::ATLAS_W, fa::ATLAS_H),
            Target::Ring => (ring, W, H),
        };
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.viewport)(0, 0, w, h);
        }
    }

    unsafe fn draw(&self, gl: &GlFns, d: &DrawOp, shift: i32, ring: GLuint) {
        self.bind_target(gl, d.target, ring);
        match d.scissor {
            Some((x, y, w, h)) => {
                (gl.enable)(GL_SCISSOR_TEST);
                (gl.scissor)(x, y, w, h);
            }
            None => (gl.disable)(GL_SCISSOR_TEST),
        }
        let a = if d.write_alpha { GL_TRUE } else { GL_FALSE };
        (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, a);
        match d.blend {
            Blend::Replace => (gl.disable)(GL_BLEND),
            Blend::Add | Blend::AddConst => {
                (gl.enable)(GL_BLEND);
                (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                if d.blend == Blend::Add {
                    (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
                } else {
                    let c = fa::BLEND_CONST.map(|v| v as f32 / 255.0);
                    (gl.blend_color)(c[0], c[1], c[2], c[3]);
                    (gl.blend_func_separate)(GL_ONE, GL_CONSTANT_COLOR, GL_ZERO, GL_ONE);
                }
            }
        }
        let tex = match d.source {
            Source::Src => self.src_tex,
            Source::Prod => self.prod.tex,
            Source::CopyTex => self.copy_tex,
            Source::Atlas => self.atlas.tex,
        };
        (gl.use_program)(self.prog);
        (gl.active_texture)(GL_TEXTURE0);
        (gl.bind_texture)(GL_TEXTURE_2D, tex);
        (gl.uniform1i)(self.u_tex, 0);
        let su = if d.shifted { shift as f32 / fa::SRC_W as f32 } else { 0.0 };
        (gl.uniform4fv)(self.u_shift, 1, [su, 0.0, 0.0, 0.0].as_ptr());
        (gl.uniform4fv)(self.u_k, 1, [d.k[0], d.k[1], 0.0, 0.0].as_ptr());
        (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
        (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
        (gl.enable_vertex_attrib_array)(0);
        (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, std::ptr::null());
        (gl.enable_vertex_attrib_array)(1);
        (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);
        (gl.draw_elements)(
            GL_TRIANGLES,
            d.index_count as GLsizei,
            GL_UNSIGNED_SHORT,
            (d.first_index as usize * 2) as *const c_void,
        );
    }

    fn run(&self, ctx: &GlContext, ring: GLuint, shift: i32) {
        let gl = &ctx.gl;
        unsafe {
            let mut copy_no = 0;
            for op in &fa::geometry().ops {
                match op {
                    Op::ClearAtlas => {
                        self.bind_target(gl, Target::Atlas, ring);
                        (gl.disable)(GL_SCISSOR_TEST);
                        (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                        clear_rgba(gl, fa::ATLAS_CLEAR, GL_COLOR_BUFFER_BIT);
                    }
                    Op::Copy(c) => {
                        copy_no += 1;
                        if self.skip_copy && copy_no == 3 {
                            continue;
                        }
                        // Atlas FBO is the read framebuffer; copy into the separate texture.
                        (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.atlas.fbo);
                        (gl.active_texture)(GL_TEXTURE0);
                        (gl.bind_texture)(GL_TEXTURE_2D, self.copy_tex);
                        (gl.copy_tex_sub_image_2d)(
                            GL_TEXTURE_2D,
                            0,
                            c.dst.0,
                            c.dst.1,
                            c.src.0,
                            c.src.1,
                            c.size.0,
                            c.size.1,
                        );
                    }
                    Op::Draw(d) => self.draw(gl, d, shift, ring),
                }
            }
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, 0);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
            (gl.disable)(GL_BLEND);
            (gl.disable)(GL_SCISSOR_TEST);
            (gl.color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ring);
            (gl.viewport)(0, 0, W, H);
        }
    }
}

impl GlesWorkload for G11FeedbackAtlas {
    fn render_path(&self) -> Option<RenderPath> {
        Some(RenderPath::CopyTexSubImage)
    }
    fn per_pass(&self) -> f64 {
        fa::mpix_per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.run(ctx, target_fbo, fa::atlas_shift(seq, false));
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.run(ctx, target_fbo, fa::atlas_shift(0, true));
        // The whole frame is verified by `cpu_ref_atlas::verify_atlas_frame`.
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(2, [self.src_tex, self.copy_tex].as_ptr());
            (gl.delete_buffers)(2, [self.vbo, self.ebo].as_ptr());
        }
        self.prod.destroy(gl);
        self.atlas.destroy(gl);
    }
}
