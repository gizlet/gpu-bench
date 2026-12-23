//! G11.6 `packed16_fbo_es2` on GLES 2.0 / 3.0 / GL 3.3 (child module of `gles_work`).
//!
//! On native GLES 2.0 (`GlDialect::Es2`), shaders intentionally omit any `#version`
//! directive (relying on default GLSL ES 1.00), read `gl_FragColor` back after writing,
//! assign `mat3` columns (`m[col] = vec3(...)`), call `distance()`, bind six unpacked
//! vertex attribute streams, sample 565 / 4444 / 5551 packed 16-bit textures, and render
//! Pass 1 into an offscreen `RGB565` FBO before compositing into the 4-FBO ring target.

use super::*;
use crate::packed16_fbo as p16;

fn pass1_vs(dialect: GlDialect) -> String {
    // Native GLES 2.0 deliberately omits `#version 100` (real-game GLSL ES 1.00 default).
    let hdr = match dialect {
        GlDialect::Es2 => "precision highp float;\n#define ATTR attribute\n#define VARY varying\n",
        GlDialect::Es3 => "#version 300 es\nprecision highp float;\n#define ATTR in\n#define VARY out\n",
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => "#version 330 core\n#define ATTR in\n#define VARY out\n",
    };
    format!(
        "{hdr}
ATTR vec3 aPos;
ATTR vec2 aUv;
ATTR vec4 aColor;
ATTR vec3 aNormal;
ATTR vec3 aTangent;
ATTR vec4 aWeights;
VARY vec2 vUv;
VARY vec3 vShade;
VARY vec3 vMeta;
void main() {{
    mat3 basis = mat3(1.0);
    basis[0] = normalize(aNormal + vec3(0.2, 0.05, 0.0));
    basis[1] = normalize(aTangent + vec3(0.05, 0.2, 0.0));
    basis[2] = normalize(cross(basis[0], basis[1]) + vec3(0.0, 0.0, 0.35));
    vec3 warped = abs(basis * aWeights.xyz);
    float d = distance(aNormal, aTangent);
    vec3 tint = clamp(
        aColor.rgb * 0.45
            + clamp(warped, 0.0, 1.0) * 0.35
            + vec3(aColor.a * 0.10, aWeights.w * 0.10, clamp(d * 0.35, 0.0, 0.20)),
        0.0,
        1.0
    );
    vUv = aUv;
    vShade = tint;
    vMeta = vec3(aPos.z, clamp(d * 0.5, 0.0, 1.0), aWeights.w);
    gl_Position = vec4(aPos.xy, 0.0, 1.0);
}}
"
    )
}

fn fs_prefix(dialect: GlDialect) -> &'static str {
    match dialect {
        // Deliberately NO `#version` line on native GLES 2.0.
        GlDialect::Es2 => {
            "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif\n#define VARY varying\n#define TEX texture2D\n#define FRAG gl_FragColor\n"
        }
        GlDialect::Es3 => {
            "#version 300 es\nprecision highp float;\n#define VARY in\n#define TEX texture\nout vec4 fragOut;\n#define FRAG fragOut\n"
        }
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => {
            "#version 330 core\n#define VARY in\n#define TEX texture\nout vec4 fragOut;\n#define FRAG fragOut\n"
        }
    }
}

fn pass1_fs(dialect: GlDialect) -> String {
    format!(
        "{}
VARY vec2 vUv;
VARY vec3 vShade;
VARY vec3 vMeta;
uniform sampler2D uTex565;
uniform sampler2D uTex4444;
uniform sampler2D uTex5551;
uniform vec4 uParams;
void main() {{
    vec2 p = floor(vUv * vec2(640.0, 480.0)) + vec2(uParams.x, 0.0);
    vec4 c565 = TEX(uTex565, (mod(p, 128.0) + 0.5) / 128.0);
    vec4 c4444 = TEX(uTex4444, (mod(p + vec2(37.0, 19.0), 128.0) + 0.5) / 128.0);
    vec4 c5551 = TEX(uTex5551, (mod(p + vec2(73.0, 53.0), 128.0) + 0.5) / 128.0);
    mat3 cm = mat3(1.0);
    cm[0] = vec3(0.55, 0.15, 0.10);
    cm[1] = vec3(0.10, 0.55, 0.15);
    cm[2] = vec3(0.15, 0.10, 0.55);
    vec3 mixed = cm * (c565.rgb * 0.40 + c4444.rgb * 0.35 + c5551.rgb * 0.25);
    float distUv = distance(vUv, vec2(0.5, 0.5));
    float alphaGate = c4444.a * 0.60 + c5551.a * 0.40;
    FRAG = vec4(mixed, alphaGate);
    FRAG.rgb = mix(FRAG.rgb, vShade, 0.35);
    FRAG.a = clamp(FRAG.r * 0.45 + FRAG.a * 0.35 + distUv * 0.20, 0.0, 1.0);
    FRAG.rgb = clamp(FRAG.rgb * (0.70 + 0.30 * FRAG.a) + vec3(0.08 * vMeta.x, 0.08 * vMeta.y, 0.08 * vMeta.z), 0.0, 1.0);
}}
",
        fs_prefix(dialect)
    )
}

fn pass2_vs(dialect: GlDialect) -> String {
    let hdr = match dialect {
        GlDialect::Es2 => "precision highp float;\n#define ATTR attribute\n#define VARY varying\n",
        GlDialect::Es3 => "#version 300 es\nprecision highp float;\n#define ATTR in\n#define VARY out\n",
        GlDialect::Gl33CompatEs2 | GlDialect::Gl33CompatEs3 => "#version 330 core\n#define ATTR in\n#define VARY out\n",
    };
    format!(
        "{hdr}
ATTR vec2 aPos;
ATTR vec2 aUv;
VARY vec2 vUv;
void main() {{
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}}
"
    )
}

fn pass2_fs(dialect: GlDialect) -> String {
    format!(
        "{}
VARY vec2 vUv;
uniform sampler2D uFbo565;
void main() {{
    vec2 p = floor(vUv * vec2(640.0, 480.0));
    vec3 a = TEX(uFbo565, (p + 0.5) / vec2(640.0, 480.0)).rgb;
    vec2 q = mod(p + vec2(17.0, 11.0), vec2(640.0, 480.0));
    vec3 b = TEX(uFbo565, (q + 0.5) / vec2(640.0, 480.0)).rgb;
    float d = distance(vUv, vec2(0.25, 0.75));
    FRAG = vec4(a * 0.55 + b * 0.25, clamp(d, 0.0, 1.0));
    FRAG.rgb = clamp(FRAG.rgb + vec3(0.06 * FRAG.a, 0.05 * FRAG.r, 0.07 * FRAG.g) + vec3(0.08, 0.06, 0.09), 0.0, 1.0);
    FRAG.a = 1.0;
}}
",
        fs_prefix(dialect)
    )
}

pub(super) struct GlesPacked16Fbo {
    prog1: GLuint,
    prog2: GLuint,
    vbos: [GLuint; 6],
    ebo: GLuint,
    quad_vbo: GLuint,
    quad_ebo: GLuint,
    texs: [GLuint; 3], // 565, 4444, 5551
    fbo_565: GLuint,
    tex_fbo_565: GLuint,
    index_count: GLsizei,
    u1_565: GLint,
    u1_4444: GLint,
    u1_5551: GLint,
    u1_params: GLint,
    u2_fbo: GLint,
}

impl GlesPacked16Fbo {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let prog1 = gl.compile_program(
            &pass1_vs(ctx.dialect),
            &pass1_fs(ctx.dialect),
            &[(0, "aPos"), (1, "aUv"), (2, "aColor"), (3, "aNormal"), (4, "aTangent"), (5, "aWeights")],
        )?;
        let prog2 = gl
            .compile_program(&pass2_vs(ctx.dialect), &pass2_fs(ctx.dialect), &[(0, "aPos"), (1, "aUv")])
            .inspect_err(|_| unsafe { (gl.delete_program)(prog1) })?;

        let m = p16::mesh();
        let mut vbos = [0u32; 6];
        let mut ebo = 0u32;
        let mut texs = [0u32; 3];
        let mut fbo_565 = 0u32;
        let mut tex_fbo_565 = 0u32;
        let _ = drain_gl_errors(gl);

        unsafe {
            (gl.gen_buffers)(6, vbos.as_mut_ptr());
            let upload_f32 = |id: GLuint, data: &[f32]| {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, id);
                (gl.buffer_data)(
                    GL_ARRAY_BUFFER,
                    std::mem::size_of_val(data) as GLsizeiptr,
                    data.as_ptr().cast(),
                    GL_STATIC_DRAW,
                );
            };
            upload_f32(vbos[0], &m.pos);
            upload_f32(vbos[1], &m.uv);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbos[2]);
            (gl.buffer_data)(GL_ARRAY_BUFFER, m.color.len() as GLsizeiptr, m.color.as_ptr().cast(), GL_STATIC_DRAW);
            upload_f32(vbos[3], &m.normal);
            upload_f32(vbos[4], &m.tangent);
            upload_f32(vbos[5], &m.weights);

            (gl.gen_buffers)(1, &mut ebo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.buffer_data)(
                GL_ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(m.indices.as_slice()) as GLsizeiptr,
                m.indices.as_ptr().cast(),
                GL_STATIC_DRAW,
            );

            // Three 16-bit packed textures: RGB565, RGBA4444, RGB5A1
            (gl.gen_textures)(3, texs.as_mut_ptr());
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            let rgb565_ifmt = if ctx.dialect == GlDialect::Es3 { GL_RGB565 as GLint } else { GL_RGB as GLint };
            let specs: [(GLint, GLenum, GLenum, &[u16]); 3] = [
                (rgb565_ifmt, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, p16::tex565_words()),
                (GL_RGBA as GLint, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, p16::tex4444_words()),
                (GL_RGBA as GLint, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, p16::tex5551_words()),
            ];
            for (i, (ifmt, fmt, ty, words)) in specs.into_iter().enumerate() {
                (gl.bind_texture)(GL_TEXTURE_2D, texs[i]);
                (gl.tex_image_2d)(
                    GL_TEXTURE_2D,
                    0,
                    ifmt,
                    p16::TEX_SIZE as GLsizei,
                    p16::TEX_SIZE as GLsizei,
                    0,
                    fmt,
                    ty,
                    words.as_ptr().cast(),
                );
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT as GLint);
            }

            // Offscreen RGB565 color-renderable FBO
            (gl.gen_textures)(1, &mut tex_fbo_565);
            (gl.bind_texture)(GL_TEXTURE_2D, tex_fbo_565);
            (gl.tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                rgb565_ifmt,
                W,
                H,
                0,
                GL_RGB,
                GL_UNSIGNED_SHORT_5_6_5,
                std::ptr::null(),
            );
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
            (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);

            (gl.gen_framebuffers)(1, &mut fbo_565);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_565);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_fbo_565, 0);
            let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            let err = drain_gl_errors(gl);
            if st != GL_FRAMEBUFFER_COMPLETE || err.is_some() {
                (gl.delete_framebuffers)(1, &fbo_565);
                (gl.delete_textures)(1, &tex_fbo_565);
                (gl.delete_textures)(3, texs.as_ptr());
                (gl.delete_buffers)(6, vbos.as_ptr());
                (gl.delete_buffers)(1, &ebo);
                (gl.delete_program)(prog1);
                (gl.delete_program)(prog2);
                return Err(format!("RGB565 offscreen FBO setup failed (status 0x{st:x}, gl_err {err:?})"));
            }
        }
        let (quad_vbo, quad_ebo) = make_unit_quad(gl);
        Ok(Self {
            u1_565: gl.uloc(prog1, c"uTex565"),
            u1_4444: gl.uloc(prog1, c"uTex4444"),
            u1_5551: gl.uloc(prog1, c"uTex5551"),
            u1_params: gl.uloc(prog1, c"uParams"),
            u2_fbo: gl.uloc(prog2, c"uFbo565"),
            prog1,
            prog2,
            vbos,
            ebo,
            quad_vbo,
            quad_ebo,
            texs,
            fbo_565,
            tex_fbo_565,
            index_count: m.indices.len() as GLsizei,
        })
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, shift: f32) {
        unsafe {
            // Pass 1: 6 unpacked vertex streams + 565/4444/5551 textures -> offscreen RGB565 FBO
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo_565);
            (gl.viewport)(0, 0, W, H);
            clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
            (gl.use_program)(self.prog1);
            (gl.uniform4fv)(self.u1_params, 1, [shift, 0.0, 0.0, 0.0].as_ptr());
            for (unit, (&tex, &loc)) in
                self.texs.iter().zip([self.u1_565, self.u1_4444, self.u1_5551].iter()).enumerate()
            {
                (gl.active_texture)(GL_TEXTURE0 + unit as GLenum);
                (gl.bind_texture)(GL_TEXTURE_2D, tex);
                (gl.uniform1i)(loc, unit as GLint);
            }
            let attribs: [(GLuint, GLint, GLenum, GLboolean, GLsizei); 6] = [
                (0, 3, GL_FLOAT, GL_FALSE, 12),
                (1, 2, GL_FLOAT, GL_FALSE, 8),
                (2, 4, GL_UNSIGNED_BYTE, GL_TRUE, 4),
                (3, 3, GL_FLOAT, GL_FALSE, 12),
                (4, 3, GL_FLOAT, GL_FALSE, 12),
                (5, 4, GL_FLOAT, GL_FALSE, 16),
            ];
            for (loc, comps, ty, norm, stride) in attribs {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbos[loc as usize]);
                (gl.enable_vertex_attrib_array)(loc);
                (gl.vertex_attrib_pointer)(loc, comps, ty, norm, stride, std::ptr::null());
            }
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, self.ebo);
            (gl.draw_elements)(GL_TRIANGLES, self.index_count, GL_UNSIGNED_SHORT, std::ptr::null());
            for loc in 0..6u32 {
                (gl.disable_vertex_attrib_array)(loc);
            }

            // Pass 2: sample RGB565 offscreen FBO into 4-FBO ring target
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.use_program)(self.prog2);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.tex_fbo_565);
            (gl.uniform1i)(self.u2_fbo, 0);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);
        }
    }
}

impl GlesWorkload for GlesPacked16Fbo {
    fn per_pass(&self) -> f64 {
        p16::mpix_per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, (seq % 13) as f32);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0.0);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog1);
            (gl.delete_program)(self.prog2);
            (gl.delete_buffers)(6, self.vbos.as_ptr());
            (gl.delete_buffers)(3, [self.ebo, self.quad_vbo, self.quad_ebo].as_ptr());
            (gl.delete_textures)(3, self.texs.as_ptr());
            (gl.delete_textures)(1, &self.tex_fbo_565);
            (gl.delete_framebuffers)(1, &self.fbo_565);
        }
    }
}
