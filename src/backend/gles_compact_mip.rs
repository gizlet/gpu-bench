//! G6.4 `compact_tex_fbo_mip` on GLES 3.0 / GL 3.3 Core (child module of `gles_work`).

use super::*;
use crate::compact_tex_mip as cm;

fn quad_vs(dialect: GlDialect) -> String {
    let hdr = sh::vs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec2 aPos;
in vec2 aUv;
out vec2 vUv;
void main() {{
    vUv = aUv;
    gl_Position = vec4(aPos, 0.0, 1.0);
}}
"
    )
}

fn prod_fs(dialect: GlDialect) -> String {
    let hdr = sh::fs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec2 vUv;
uniform int uMode;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
out vec4 fragOut;
void main() {{
    vec2 p = (floor(vUv * 128.0) + 0.5) / 128.0;
    vec4 a = texture(uTexA, p);
    vec4 b = texture(uTexB, p);
    if (uMode == 0) {{
        fragOut = vec4(a.r, 0.0, 0.0, 1.0);
    }} else if (uMode == 1) {{
        fragOut = vec4(a.r, a.g, 0.0, 1.0);
    }} else {{
        fragOut = vec4(a.r, b.g * b.a, a.b, 1.0);
    }}
}}
"
    )
}

fn srgb_fs(dialect: GlDialect) -> String {
    let hdr = sh::fs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec2 vUv;
uniform sampler2D uHdr;
out vec4 fragOut;
void main() {{
    vec2 p = (floor(vUv * 64.0) + 0.5) / 64.0;
    vec3 hdr = texture(uHdr, p).rgb;
    fragOut = vec4(clamp(hdr * 0.5, 0.0, 1.0), 1.0);
}}
"
    )
}

fn comp_fs(dialect: GlDialect) -> String {
    let hdr = sh::fs_es3_raw_header(dialect);
    format!(
        "{hdr}
in vec2 vUv;
uniform sampler2D uR8;
uniform sampler2D uRg8;
uniform sampler2D u565;
uniform sampler2D uSrgb;
out vec4 fragOut;
void main() {{
    vec2 fpx = floor(vUv * vec2(640.0, 480.0));
    float qx = (fpx.x >= 320.0) ? 1.0 : 0.0;
    float qy = (fpx.y >= 240.0) ? 1.0 : 0.0;
    float lod = qy * 2.0 + qx;
    vec2 lpx = mod(fpx, vec2(320.0, 240.0));
    float scale = exp2(lod);
    float mipSz = 128.0 / scale;
    vec2 tid = mod(floor(lpx / scale), vec2(mipSz));
    vec2 uv = (tid + 0.5) / mipSz;

    float rF = textureLod(uR8, uv, lod).r;
    vec2 rgF = textureLod(uRg8, uv, lod).rg;
    vec3 c565 = textureLod(u565, uv, lod).rgb;
    vec3 srgbF = textureLod(uSrgb, uv, lod).rgb;

    vec3 outCol = vec3(
        0.45 * rF + 0.30 * c565.r + 0.25 * srgbF.r,
        0.45 * rgF.g + 0.30 * c565.g + 0.25 * srgbF.g,
        0.45 * c565.b + 0.30 * rgF.r + 0.25 * srgbF.b
    );
    fragOut = vec4(clamp(outCol, 0.0, 1.0), 1.0);
}}
"
    )
}

unsafe fn alloc_tex_2d(
    gl: &GlFns,
    tex: GLuint,
    w: GLsizei,
    h: GLsizei,
    ifmt: GLint,
    fmt: GLenum,
    ty: GLenum,
    data: *const c_void,
    min_filter: GLenum,
) {
    (gl.bind_texture)(GL_TEXTURE_2D, tex);
    (gl.tex_image_2d)(GL_TEXTURE_2D, 0, ifmt, w, h, 0, fmt, ty, data);
    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min_filter as GLint);
    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as GLint);
    (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE as GLint);
}

pub(super) struct GlesCompactTexMip {
    prod_prog: GLuint,
    srgb_prog: GLuint,
    comp_prog: GLuint,
    u_mode: GLint,
    u_a: GLint,
    u_b: GLint,
    u_hdr: GLint,
    u_c_r8: GLint,
    u_c_rg8: GLint,
    u_c_565: GLint,
    u_c_srgb: GLint,
    fbos: [GLuint; 4],     // R8, RG8, RGB565, SRGB8_ALPHA8
    fbo_texs: [GLuint; 4], // mipmapped 128×128
    dyn_r8: [GLuint; 2],
    dyn_rg8: [GLuint; 2],
    dyn_565: [GLuint; 2],
    dyn_4444: [GLuint; 2],
    hdr_tex: GLuint,
    quad_vbo: GLuint,
    quad_ebo: GLuint,
    is_gl33: bool,
}

impl GlesCompactTexMip {
    pub(super) fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let is_es3 = ctx.dialect == GlDialect::Es3;
        let is_gl33 = ctx.dialect.is_gl33();
        let exts = if is_gl33 { gl.extensions_core() } else { gl.string(GL_EXTENSIONS) };
        let has_cb_half = exts.contains("EXT_color_buffer_half_float") || exts.contains("EXT_color_buffer_float");
        let _ = drain_gl_errors(gl);

        let vs = quad_vs(ctx.dialect);
        let prod_prog = gl.compile_program(&vs, &prod_fs(ctx.dialect), &[(0, "aPos"), (1, "aUv")])?;
        let srgb_prog = gl
            .compile_program(&vs, &srgb_fs(ctx.dialect), &[(0, "aPos"), (1, "aUv")])
            .inspect_err(|_| unsafe { (gl.delete_program)(prod_prog) })?;
        let comp_prog =
            gl.compile_program(&vs, &comp_fs(ctx.dialect), &[(0, "aPos"), (1, "aUv")]).inspect_err(|_| unsafe {
                (gl.delete_program)(prod_prog);
                (gl.delete_program)(srgb_prog);
            })?;

        let mut fbos = [0u32; 4];
        let mut fbo_texs = [0u32; 4];
        let mut dyn_r8 = [0u32; 2];
        let mut dyn_rg8 = [0u32; 2];
        let mut dyn_565 = [0u32; 2];
        let mut dyn_4444 = [0u32; 2];
        let mut hdr_tex = 0u32;

        let sz = cm::FBO_SZ as GLsizei;
        let hsz = cm::HDR_SZ as GLsizei;
        let rgb565_ifmt = if is_es3 { GL_RGB565 as GLint } else { GL_RGBA8 as GLint };
        let rgb565_tex_ifmt = if is_es3 { GL_RGB565 as GLint } else { GL_RGB as GLint };
        let rgba4_ifmt = if is_es3 { GL_RGBA4 as GLint } else { GL_RGBA as GLint };
        let r8_0 = cm::dyn_r8_bytes(0);
        let rg8_0 = cm::dyn_rg8_bytes(0);
        let c565_0 = cm::dyn_565_words(0);
        let c4444_0 = cm::dyn_4444_words(0);

        unsafe {
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            (gl.gen_framebuffers)(4, fbos.as_mut_ptr());
            (gl.gen_textures)(4, fbo_texs.as_mut_ptr());
            let fbo_specs: [(GLint, GLenum, GLenum); 4] = [
                (GL_R8 as GLint, GL_RED, GL_UNSIGNED_BYTE),
                (GL_RG8 as GLint, GL_RG, GL_UNSIGNED_BYTE),
                (
                    rgb565_ifmt,
                    if is_es3 { GL_RGB } else { GL_RGBA },
                    if is_es3 { GL_UNSIGNED_SHORT_5_6_5 } else { GL_UNSIGNED_BYTE },
                ),
                (GL_SRGB8_ALPHA8 as GLint, GL_RGBA, GL_UNSIGNED_BYTE),
            ];
            for (i, (ifmt, fmt, ty)) in fbo_specs.into_iter().enumerate() {
                alloc_tex_2d(gl, fbo_texs[i], sz, sz, ifmt, fmt, ty, std::ptr::null(), GL_NEAREST_MIPMAP_NEAREST);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, (cm::MIPS - 1) as GLint);
                (gl.generate_mipmap)(GL_TEXTURE_2D);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbos[i]);
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fbo_texs[i], 0);
                let st = (gl.check_framebuffer_status)(GL_FRAMEBUFFER);
                if st != GL_FRAMEBUFFER_COMPLETE {
                    (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
                    (gl.delete_framebuffers)(4, fbos.as_ptr());
                    (gl.delete_textures)(4, fbo_texs.as_ptr());
                    (gl.delete_program)(prod_prog);
                    (gl.delete_program)(srgb_prog);
                    (gl.delete_program)(comp_prog);
                    return Err(format!("compact_tex_fbo_mip FBO[{i}] incomplete: 0x{st:x}"));
                }
            }
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);

            (gl.gen_textures)(2, dyn_r8.as_mut_ptr());
            (gl.gen_textures)(2, dyn_rg8.as_mut_ptr());
            (gl.gen_textures)(2, dyn_565.as_mut_ptr());
            (gl.gen_textures)(2, dyn_4444.as_mut_ptr());
            for b in 0..2 {
                alloc_tex_2d(
                    gl,
                    dyn_r8[b],
                    sz,
                    sz,
                    GL_R8 as GLint,
                    GL_RED,
                    GL_UNSIGNED_BYTE,
                    r8_0.as_ptr().cast(),
                    GL_NEAREST,
                );
                alloc_tex_2d(
                    gl,
                    dyn_rg8[b],
                    sz,
                    sz,
                    GL_RG8 as GLint,
                    GL_RG,
                    GL_UNSIGNED_BYTE,
                    rg8_0.as_ptr().cast(),
                    GL_NEAREST,
                );
                alloc_tex_2d(
                    gl,
                    dyn_565[b],
                    sz,
                    sz,
                    rgb565_tex_ifmt,
                    GL_RGB,
                    GL_UNSIGNED_SHORT_5_6_5,
                    c565_0.as_ptr().cast(),
                    GL_NEAREST,
                );
                alloc_tex_2d(
                    gl,
                    dyn_4444[b],
                    sz,
                    sz,
                    rgba4_ifmt,
                    GL_RGBA,
                    GL_UNSIGNED_SHORT_4_4_4_4,
                    c4444_0.as_ptr().cast(),
                    GL_NEAREST,
                );
            }

            (gl.gen_textures)(1, &mut hdr_tex);
            alloc_tex_2d(
                gl,
                hdr_tex,
                hsz,
                hsz,
                GL_RGBA16F as GLint,
                GL_RGBA,
                GL_HALF_FLOAT,
                cm::hdr16f_bytes().as_ptr().cast(),
                GL_NEAREST,
            );
            if let Some(err) = drain_gl_errors(gl) {
                (gl.delete_framebuffers)(4, fbos.as_ptr());
                (gl.delete_textures)(4, fbo_texs.as_ptr());
                (gl.delete_textures)(2, dyn_r8.as_ptr());
                (gl.delete_textures)(2, dyn_rg8.as_ptr());
                (gl.delete_textures)(2, dyn_565.as_ptr());
                (gl.delete_textures)(2, dyn_4444.as_ptr());
                (gl.delete_textures)(1, &hdr_tex);
                (gl.delete_program)(prod_prog);
                (gl.delete_program)(srgb_prog);
                (gl.delete_program)(comp_prog);
                return Err(format!("compact_tex_fbo_mip GL error during init: 0x{err:x}"));
            }
        }
        eprintln!(
            "[g6] compact_tex_fbo_mip: fbos=(R8,RG8,{},SRGB8_A8), dyn_4444={}, ext_cb_half={}",
            if is_es3 { "RGB565" } else { "RGBA8" },
            if is_es3 { "RGBA4" } else { "RGBA" },
            has_cb_half
        );
        let (quad_vbo, quad_ebo) = make_unit_quad(gl);
        Ok(Self {
            u_mode: gl.uloc(prod_prog, c"uMode"),
            u_a: gl.uloc(prod_prog, c"uTexA"),
            u_b: gl.uloc(prod_prog, c"uTexB"),
            u_hdr: gl.uloc(srgb_prog, c"uHdr"),
            u_c_r8: gl.uloc(comp_prog, c"uR8"),
            u_c_rg8: gl.uloc(comp_prog, c"uRg8"),
            u_c_565: gl.uloc(comp_prog, c"u565"),
            u_c_srgb: gl.uloc(comp_prog, c"uSrgb"),
            prod_prog,
            srgb_prog,
            comp_prog,
            fbos,
            fbo_texs,
            dyn_r8,
            dyn_rg8,
            dyn_565,
            dyn_4444,
            hdr_tex,
            quad_vbo,
            quad_ebo,
            is_gl33,
        })
    }

    fn upload_bank(&self, gl: &GlFns, bank: usize, shift: u32) {
        let sz = cm::DYN_SZ as GLsizei;
        let r8 = cm::dyn_r8_bytes(shift);
        let rg8 = cm::dyn_rg8_bytes(shift);
        let c565 = cm::dyn_565_words(shift);
        let c4444 = cm::dyn_4444_words(shift);
        unsafe {
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 1);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_r8[bank]);
            (gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, sz, sz, GL_RED, GL_UNSIGNED_BYTE, r8.as_ptr().cast());
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_rg8[bank]);
            (gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, sz, sz, GL_RG, GL_UNSIGNED_BYTE, rg8.as_ptr().cast());
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_565[bank]);
            (gl.tex_sub_image_2d)(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                sz,
                sz,
                GL_RGB,
                GL_UNSIGNED_SHORT_5_6_5,
                c565.as_ptr().cast(),
            );
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_4444[bank]);
            (gl.tex_sub_image_2d)(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                sz,
                sz,
                GL_RGBA,
                GL_UNSIGNED_SHORT_4_4_4_4,
                c4444.as_ptr().cast(),
            );
        }
    }

    fn draw(&self, gl: &GlFns, target_fbo: GLuint, seq: u64, probe: bool) {
        let sz = cm::FBO_SZ as GLsizei;
        let cur = (seq as usize) % 2;
        let nxt = 1 - cur;
        let nxt_shift = if probe { 0 } else { (seq % 16) as u32 };
        if probe {
            self.upload_bank(gl, cur, 0);
        }

        unsafe {
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_BLEND);
            (gl.disable)(GL_CULL_FACE);

            // Pass 1a: R8 FBO
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[0]);
            (gl.viewport)(0, 0, sz, sz);
            (gl.use_program)(self.prod_prog);
            (gl.uniform1i)(self.u_mode, 0);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_r8[cur]);
            (gl.uniform1i)(self.u_a, 0);
            (gl.active_texture)(GL_TEXTURE0 + 1);
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_4444[cur]);
            (gl.uniform1i)(self.u_b, 1);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);

            // Mid-frame unattached texture uploads (M2 before_change stall trap) while R8 pass is pending!
            self.upload_bank(gl, nxt, nxt_shift);

            // Pass 1b: RG8 FBO
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[1]);
            (gl.viewport)(0, 0, sz, sz);
            (gl.use_program)(self.prod_prog);
            (gl.uniform1i)(self.u_mode, 1);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_rg8[cur]);
            (gl.uniform1i)(self.u_a, 0);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);

            // Pass 1c: RGB565 FBO sampling RGB565 + RGBA4444
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[2]);
            (gl.viewport)(0, 0, sz, sz);
            (gl.use_program)(self.prod_prog);
            (gl.uniform1i)(self.u_mode, 2);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_565[cur]);
            (gl.uniform1i)(self.u_a, 0);
            (gl.active_texture)(GL_TEXTURE0 + 1);
            (gl.bind_texture)(GL_TEXTURE_2D, self.dyn_4444[cur]);
            (gl.uniform1i)(self.u_b, 1);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);

            // Pass 1d: SRGB8_ALPHA8 FBO sampling RGBA16F HDR texture
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, self.fbos[3]);
            (gl.viewport)(0, 0, sz, sz);
            if self.is_gl33 {
                (gl.enable)(GL_FRAMEBUFFER_SRGB);
            }
            (gl.use_program)(self.srgb_prog);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.bind_texture)(GL_TEXTURE_2D, self.hdr_tex);
            (gl.uniform1i)(self.u_hdr, 0);
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);
            if self.is_gl33 {
                (gl.disable)(GL_FRAMEBUFFER_SRGB);
            }

            // Generate mipmaps on all 4 freshly rendered FBO textures
            (gl.active_texture)(GL_TEXTURE0);
            for tex in self.fbo_texs {
                (gl.bind_texture)(GL_TEXTURE_2D, tex);
                (gl.generate_mipmap)(GL_TEXTURE_2D);
            }

            // Pass 2: 4-quadrant composite sampling mip levels 0..3 into target ring FBO
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, target_fbo);
            (gl.viewport)(0, 0, W, H);
            (gl.use_program)(self.comp_prog);
            for (u, (&tex, &loc)) in
                self.fbo_texs.iter().zip([self.u_c_r8, self.u_c_rg8, self.u_c_565, self.u_c_srgb].iter()).enumerate()
            {
                (gl.active_texture)(GL_TEXTURE0 + u as GLenum);
                (gl.bind_texture)(GL_TEXTURE_2D, tex);
                (gl.uniform1i)(loc, u as GLint);
            }
            draw_unit_quad(gl, self.quad_vbo, self.quad_ebo);
            (gl.active_texture)(GL_TEXTURE0);
        }
    }
}

impl GlesWorkload for GlesCompactTexMip {
    fn per_pass(&self) -> f64 {
        cm::mtexels_per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, target_fbo: GLuint, seq: u64) {
        self.draw(&ctx.gl, target_fbo, seq, false);
    }
    fn probe(&mut self, ctx: &GlContext, target_fbo: GLuint) -> Vec<Probe> {
        self.draw(&ctx.gl, target_fbo, 0, true);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prod_prog);
            (gl.delete_program)(self.srgb_prog);
            (gl.delete_program)(self.comp_prog);
            (gl.delete_framebuffers)(4, self.fbos.as_ptr());
            (gl.delete_textures)(4, self.fbo_texs.as_ptr());
            (gl.delete_textures)(2, self.dyn_r8.as_ptr());
            (gl.delete_textures)(2, self.dyn_rg8.as_ptr());
            (gl.delete_textures)(2, self.dyn_565.as_ptr());
            (gl.delete_textures)(2, self.dyn_4444.as_ptr());
            (gl.delete_textures)(1, &self.hdr_tex);
            (gl.delete_buffers)(2, [self.quad_vbo, self.quad_ebo].as_ptr());
        }
    }
}
