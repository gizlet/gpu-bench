//! The 142 commands of OpenGL ES 2.0.

use super::*;

pub(super) const PARTS: &[Part] = &[
    ("strings, errors and switches", basics),
    ("state", state),
    ("stencil state", stencil),
    ("clear, draw and read", draw),
    ("buffers", buffers),
    ("textures", textures),
    ("texture parameters", parameters),
    ("copies to textures", copies),
    ("compressed textures", compressed),
    ("framebuffers", framebuffers),
    ("shaders", shaders),
    ("programs", programs),
    ("names in programs", names_in_programs),
    ("uniforms", |s| uniforms(s, false)),
    ("vertex attributes", attributes),
];

fn basics(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let version = string_at(gl!(s, glGetString(GL_VERSION)));
    s.judge("glGetString", !version.is_empty(), || "no version".into());

    // An unknown capability raises an error, and reading the error clears it.
    unsafe { (gl.enable)(0xFFFF) };
    let (first, second) = (gl!(s, glGetError()), gl!(s, glGetError()));
    s.quiet();
    s.judge("glGetError", (first, second) == (GL_INVALID_ENUM, GL_NO_ERROR), || {
        format!("0x{first:x}, then 0x{second:x} after an unknown capability")
    });

    let mut units = [UNSET; 16];
    gl!(s, glGetIntegerv(0x8B4D, units.as_mut_ptr())); // GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS
    s.judge("glGetIntegerv", units[0] >= 8, || format!("{} texture units", units[0]));
    unsafe { (gl.enable)(GL_BLEND) };
    let on = gl!(s, glIsEnabled(GL_BLEND));
    let mut b = [9 as GLboolean; 16];
    gl!(s, glGetBooleanv(GL_BLEND, b.as_mut_ptr()));
    unsafe { (gl.disable)(GL_BLEND) };
    let off = gl!(s, glIsEnabled(GL_BLEND));
    s.judge("glIsEnabled", (on, off) == (GL_TRUE, GL_FALSE), || format!("{on} for on and {off} for off"));
    s.judge("glGetBooleanv", b[0] == GL_TRUE, || format!("{} for blending that is on", b[0]));
    gl!(s, glEnable(GL_BLEND));
    let on = s.int(GL_BLEND) == 1;
    s.judge("glEnable", on, || "blending stays off".into());
    unsafe { (gl.enable)(GL_BLEND) };
    gl!(s, glDisable(GL_BLEND));
    let off = s.int(GL_BLEND) == 0;
    s.judge("glDisable", off, || "blending stays on".into());

    gl!(s, glActiveTexture(GL_TEXTURE0 + 3));
    s.state("glActiveTexture", &[(0x84E0, &[(GL_TEXTURE0 + 3) as f32])]);
}

fn state(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let mut f = [UNSET as f32; 16];
    unsafe { (gl.clear_color)(0.5, 0.75, 1.0, 0.25) };
    gl!(s, glGetFloatv(0x0C22, f.as_mut_ptr()));
    s.judge("glGetFloatv", f[..4] == [0.5, 0.75, 1.0, 0.25], || format!("clear color {:?}", &f[..4]));

    gl!(s, glClearColor(0.25, 0.5, 0.75, 1.0));
    s.state("glClearColor", &[(0x0C22, &[0.25, 0.5, 0.75, 1.0])]);
    if s.due("glClearDepthf") {
        gl!(s, glClearDepthf(0.5));
        s.state("glClearDepthf", &[(0x0B73, &[0.5])]);
        gl!(s, glClearDepthf(1.0));
        gl!(s, glDepthRangef(0.25, 0.75));
        s.state("glDepthRangef", &[(0x0B70, &[0.25, 0.75])]);
        gl!(s, glDepthRangef(0.0, 1.0));
    }
    gl!(s, glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_FALSE));
    s.state("glColorMask", &[(0x0C23, &[1.0, 0.0, 1.0, 0.0])]);

    gl!(s, glBlendColor(0.125, 0.25, 0.5, 0.75));
    s.state("glBlendColor", &[(0x8005, &[0.125, 0.25, 0.5, 0.75])]);
    let (rgb, alpha) = (0x8009, 0x883D);
    gl!(s, glBlendEquation(GL_FUNC_SUBTRACT));
    s.state("glBlendEquation", &[(rgb, &[GL_FUNC_SUBTRACT as f32]), (alpha, &[GL_FUNC_SUBTRACT as f32])]);
    gl!(s, glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_REVERSE_SUBTRACT));
    s.state("glBlendEquationSeparate", &[(rgb, &[GL_FUNC_ADD as f32]), (alpha, &[GL_FUNC_REVERSE_SUBTRACT as f32])]);
    let (src_rgb, dst_rgb, src_alpha, dst_alpha) = (0x80C9, 0x80C8, 0x80CB, 0x80CA);
    let (one, zero) = (GL_ONE as f32, GL_ZERO as f32);
    gl!(s, glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA));
    let (sa, oa) = (GL_SRC_ALPHA as f32, GL_ONE_MINUS_SRC_ALPHA as f32);
    s.state("glBlendFunc", &[(src_rgb, &[sa]), (dst_rgb, &[oa]), (src_alpha, &[sa]), (dst_alpha, &[oa])]);
    gl!(s, glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE));
    s.state("glBlendFuncSeparate", &[(src_rgb, &[one]), (dst_rgb, &[one]), (src_alpha, &[zero]), (dst_alpha, &[one])]);
    unsafe {
        (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
        (gl.blend_func_separate)(GL_ONE, GL_ZERO, GL_ONE, GL_ZERO);
    }

    gl!(s, glCullFace(GL_FRONT));
    s.state("glCullFace", &[(0x0B45, &[GL_FRONT as f32])]);
    gl!(s, glCullFace(GL_BACK));
    gl!(s, glFrontFace(GL_CW));
    s.state("glFrontFace", &[(0x0B46, &[GL_CW as f32])]);
    gl!(s, glFrontFace(GL_CCW));
    gl!(s, glDepthFunc(GL_GEQUAL));
    s.state("glDepthFunc", &[(0x0B74, &[GL_GEQUAL as f32])]);
    gl!(s, glDepthFunc(GL_LESS));
    gl!(s, glDepthMask(GL_FALSE));
    s.state("glDepthMask", &[(0x0B72, &[0.0])]);

    // GL_GENERATE_MIPMAP_HINT is gone from desktop core, and the hint for
    // derivatives is not in ES 2.0.
    let hint = if s.es >= 30 || s.desktop.is_some() { 0x8B8B } else { 0x8192 };
    gl!(s, glHint(hint, 0x1102)); // GL_NICEST
    s.state("glHint", &[(hint, &[0x1102 as f32])]);
    gl!(s, glLineWidth(0.5)); // desktop core refuses more than 1
    s.state("glLineWidth", &[(0x0B21, &[0.5])]);
    gl!(s, glLineWidth(1.0));
    gl!(s, glPixelStorei(GL_UNPACK_ALIGNMENT, 2));
    s.state("glPixelStorei", &[(GL_UNPACK_ALIGNMENT, &[2.0])]);
    gl!(s, glPolygonOffset(1.5, -2.5));
    s.state("glPolygonOffset", &[(0x8038, &[1.5]), (0x2A00, &[-2.5])]);
    gl!(s, glPolygonOffset(0.0, 0.0));
    gl!(s, glSampleCoverage(0.5, GL_TRUE));
    s.state("glSampleCoverage", &[(0x80AA, &[0.5]), (0x80AB, &[1.0])]);
    gl!(s, glSampleCoverage(1.0, GL_FALSE));
    gl!(s, glScissor(1, 2, 3, 4));
    s.state("glScissor", &[(0x0C10, &[1.0, 2.0, 3.0, 4.0])]);
    gl!(s, glViewport(5, 6, 7, 8));
    s.state("glViewport", &[(0x0BA2, &[5.0, 6.0, 7.0, 8.0])]);
}

fn stencil(s: &mut Sweep) {
    // Without a stencil buffer the reference value reads as 0.
    let gl = &s.ctx.gl;
    let (at, format) = if s.ctx.dialect == GlDialect::Es2 {
        (GL_STENCIL_ATTACHMENT, GL_STENCIL_INDEX8)
    } else {
        (GL_DEPTH_STENCIL_ATTACHMENT, GL_DEPTH24_STENCIL8)
    };
    let mut rb = 0;
    unsafe {
        (gl.gen_renderbuffers)(1, &mut rb);
        (gl.bind_renderbuffer)(GL_RENDERBUFFER, rb);
        (gl.renderbuffer_storage)(GL_RENDERBUFFER, format, SIZE, SIZE);
        (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, at, GL_RENDERBUFFER, rb);
    }
    // What the state is called for the front and for the back.
    let check = |s: &mut Sweep, name: &'static str, front: &[(GLenum, GLenum)], back: &[(GLenum, GLenum)]| {
        let values: Vec<_> = front.iter().chain(back).map(|&(q, v)| (q, [v as f32])).collect();
        let want: Vec<(GLenum, &[f32])> = values.iter().map(|(q, v)| (*q, v.as_slice())).collect();
        s.state(name, &want);
    };
    let both = GL_FRONT_AND_BACK;
    let front = |f, r, m| [(0x0B92, f), (0x0B97, r), (0x0B93, m)];
    let back = |f, r, m| [(0x8800, f), (0x8CA3, r), (0x8CA4, m)];
    gl!(s, glStencilFunc(GL_EQUAL, 3, 0x0F));
    check(s, "glStencilFunc", &front(GL_EQUAL, 3, 0x0F), &back(GL_EQUAL, 3, 0x0F));
    unsafe { (gl.stencil_func_separate)(both, GL_EQUAL, 3, 0x0F) };
    gl!(s, glStencilFuncSeparate(GL_BACK, GL_LESS, 5, 0x3F));
    check(s, "glStencilFuncSeparate", &front(GL_EQUAL, 3, 0x0F), &back(GL_LESS, 5, 0x3F));
    gl!(s, glStencilMask(0x3C));
    check(s, "glStencilMask", &[(0x0B98, 0x3C)], &[(0x8CA5, 0x3C)]);
    unsafe { (gl.stencil_mask)(0x3C) };
    gl!(s, glStencilMaskSeparate(GL_FRONT, 0x11));
    check(s, "glStencilMaskSeparate", &[(0x0B98, 0x11)], &[(0x8CA5, 0x3C)]);
    // on failure, on depth failure and on success
    let front = |a, b, c| [(0x0B94, a), (0x0B95, b), (0x0B96, c)];
    let back = |a, b, c| [(0x8801, a), (0x8802, b), (0x8803, c)];
    let (a, b, c) = (GL_REPLACE, GL_INCR, GL_INVERT);
    gl!(s, glStencilOp(a, b, c));
    check(s, "glStencilOp", &front(a, b, c), &back(a, b, c));
    unsafe { (gl.stencil_op_separate)(both, a, b, c) };
    gl!(s, glStencilOpSeparate(GL_FRONT, GL_KEEP, GL_KEEP, GL_REPLACE));
    check(s, "glStencilOpSeparate", &front(GL_KEEP, GL_KEEP, GL_REPLACE), &back(a, b, c));
    gl!(s, glClearStencil(5));
    check(s, "glClearStencil", &[(0x0B91, 5)], &[]);

    unsafe {
        (gl.clear_stencil)(0);
        (gl.stencil_func_separate)(both, GL_ALWAYS, 0, !0);
        (gl.stencil_op_separate)(both, GL_KEEP, GL_KEEP, GL_KEEP);
        (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, at, GL_RENDERBUFFER, 0);
        (gl.delete_renderbuffers)(1, &rb);
    }
}

fn draw(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    unsafe { (gl.clear_color)(0.0, 0.0, 1.0, 1.0) };
    gl!(s, glClear(GL_COLOR_BUFFER_BIT));
    let p = s.pixel(3, 3);
    s.judge("glClear", p == BLUE, || wrong_pixel(p, BLUE));
    s.clear(BLUE_F);
    let mut p = [0u8; 4];
    gl!(s, glReadPixels(3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p.as_mut_ptr().cast()));
    s.judge("glReadPixels", p == BLUE, || wrong_pixel(p, BLUE));

    // The left half through an array, the right one through indices.
    s.color(GREEN_F, 0.0);
    s.bind_quad();
    unsafe { (gl.viewport)(0, 0, SIZE / 2, SIZE) };
    gl!(s, glDrawArrays(GL_TRIANGLE_STRIP, 0, 4));
    let (left, right) = (s.pixel(3, 3), s.pixel(12, 12));
    s.judge("glDrawArrays", (left, right) == (GREEN, BLUE), || wrong_pixel(left, GREEN));
    let indices = s.make_buffer(GL_ELEMENT_ARRAY_BUFFER, bytes_of(&[0u16, 1, 2, 2, 1, 3]));
    unsafe { (gl.viewport)(SIZE / 2, 0, SIZE / 2, SIZE) };
    gl!(s, glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, std::ptr::null()));
    let right = s.pixel(12, 12);
    s.judge("glDrawElements", right == GREEN, || wrong_pixel(right, GREEN));
    unsafe {
        (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
        (gl.delete_buffers)(1, &indices);
    }
    // Fences show later what these two do. ES 2.0 has none.
    gl!(s, glFlush());
    s.judge("glFlush", true, String::new);
    gl!(s, glFinish());
    s.judge("glFinish", true, String::new);
}

/// `Is…` has to say no before the first use of a name and yes after it.
pub(super) fn judge_is(s: &mut Sweep, name: &'static str, before: GLboolean, after: GLboolean) {
    s.judge(name, (before, after) == (GL_FALSE, GL_TRUE), || {
        format!("{before} before the first use and {after} after it")
    });
}

pub(super) fn judge_bound(s: &mut Sweep, name: &'static str, query: GLenum, want: GLuint) {
    let bound = s.int(query);
    s.judge(name, bound == want as GLint, || format!("{bound} is bound, not {want}"));
}

/// What is bound when it goes away leaves nothing bound.
pub(super) fn judge_gone(s: &mut Sweep, name: &'static str, query: GLenum) {
    let bound = s.int(query);
    s.judge(name, bound == 0, || format!("{bound} is still bound"));
}

fn buffers(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (target, binding) = (GL_ARRAY_BUFFER, 0x8894);
    let mut b = [0u32; 2];
    gl!(s, glGenBuffers(2, b.as_mut_ptr()));
    let b = s.named("glGenBuffers", b, gl.gen_buffers);
    let before = gl!(s, glIsBuffer(b[1]));
    gl!(s, glBindBuffer(target, b[1]));
    judge_bound(s, "glBindBuffer", binding, b[1]);
    unsafe { (gl.bind_buffer)(target, b[1]) };
    let after = gl!(s, glIsBuffer(b[1]));
    judge_is(s, "glIsBuffer", before, after);

    let data = [[0.0; 8], STRIP].concat();
    gl!(s, glBufferData(target, 64, data.as_ptr().cast(), GL_STATIC_DRAW));
    let p = s.strip_in(b[1], 32);
    s.judge("glBufferData", p == GREEN, || wrong_pixel(p, GREEN));
    unsafe {
        (gl.bind_buffer)(target, b[1]);
        (gl.buffer_data)(target, 64, std::ptr::null(), GL_DYNAMIC_DRAW);
    }
    let (mut size, mut usage) = (UNSET, UNSET);
    gl!(s, glGetBufferParameteriv(target, 0x8764, &mut size));
    gl!(s, glGetBufferParameteriv(target, 0x8765, &mut usage));
    s.judge("glGetBufferParameteriv", (size, usage) == (64, GL_DYNAMIC_DRAW as GLint), || {
        format!("size {size} and usage 0x{usage:x}")
    });
    gl!(s, glBufferSubData(target, 32, 32, STRIP.as_ptr().cast()));
    let p = s.strip_in(b[1], 32);
    s.judge("glBufferSubData", p == GREEN, || wrong_pixel(p, GREEN));
    unsafe { (gl.bind_buffer)(target, b[1]) };
    gl!(s, glDeleteBuffers(2, b.as_ptr()));
    judge_gone(s, "glDeleteBuffers", binding);
}

/// A program that shows a texture, and where its sampler is.
pub(super) fn textured(s: &Sweep) -> Result<(GLuint, GLint), String> {
    let vs =
        "ATTR vec2 aPos; VARY vec2 vUv; void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let fs = "VARY vec2 vUv; uniform sampler2D uTex; void main() { FRAG = TEX(uTex, vUv); }";
    let prog = s.program(vs, fs, &[(0, "aPos")])?;
    Ok((prog, s.ctx.gl.uloc(prog, c"uTex")))
}

fn textures(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (target, binding) = (GL_TEXTURE_2D, 0x8069);
    let mut t = [0u32; 2];
    gl!(s, glGenTextures(2, t.as_mut_ptr()));
    let t = s.named("glGenTextures", t, gl.gen_textures);
    let before = gl!(s, glIsTexture(t[1]));
    gl!(s, glBindTexture(target, t[1]));
    judge_bound(s, "glBindTexture", binding, t[1]);
    unsafe { (gl.bind_texture)(target, t[1]) };
    let after = gl!(s, glIsTexture(t[1]));
    judge_is(s, "glIsTexture", before, after);

    // A red square of 8 by 8 with a green corner.
    let (rgba, byte) = (GL_RGBA, GL_UNSIGNED_BYTE);
    let (red, green) = (solid_bytes(RED, 64), solid_bytes(GREEN, 16));
    let at = [(1, 1), (5, 5)];
    gl!(s, glTexImage2D(target, 0, rgba as GLint, 8, 8, 0, rgba, byte, red.as_ptr().cast()));
    let got = s.texels(t[1], 0, at);
    s.judge("glTexImage2D", got == [RED; 2], || wrong_pixel(got[0], RED));
    unsafe { (gl.tex_image_2d)(target, 0, rgba as GLint, 8, 8, 0, rgba, byte, red.as_ptr().cast()) };
    gl!(s, glTexSubImage2D(target, 0, 4, 4, 4, 4, rgba, byte, green.as_ptr().cast()));
    let got = s.texels(t[1], 0, at);
    s.judge("glTexSubImage2D", got == [RED, GREEN], || format!("the texture shows {got:?}"));
    unsafe { (gl.tex_sub_image_2d)(target, 0, 4, 4, 4, 4, rgba, byte, green.as_ptr().cast()) };

    // The smallest level is the average. ES 2.0 cannot attach it to a
    // framebuffer, so a shader has to look at it.
    match textured(s) {
        Ok((prog, sampler)) => {
            unsafe { (gl.tex_parameteri)(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST as GLint) };
            gl!(s, glGenerateMipmap(target));
            s.canvas();
            unsafe {
                (gl.use_program)(prog);
                (gl.uniform1i)(sampler, 0);
                (gl.viewport)(0, 0, 1, 1);
            }
            s.fill();
            let (p, average) = (s.pixel(0, 0), [191, 64, 0, 255]);
            s.judge("glGenerateMipmap", near(p, average), || wrong_pixel(p, average));
            unsafe { (gl.delete_program)(prog) };
        }
        Err(e) => s.give_up(&["glGenerateMipmap"], &e),
    }
    unsafe { (gl.bind_texture)(target, t[1]) };
    gl!(s, glDeleteTextures(2, t.as_ptr()));
    judge_gone(s, "glDeleteTextures", binding);
}

fn parameters(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let target = GL_TEXTURE_2D;
    let (min, mag) = (GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER);
    let (wrap_s, wrap_t) = (GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T);
    let mut tex = 0;
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
        (gl.tex_parameteri)(target, min, GL_NEAREST as GLint);
    }
    let get = |s: &Sweep, what: GLenum| {
        let mut v = [UNSET; 4];
        gl!(s, glGetTexParameteriv(target, what, v.as_mut_ptr()));
        v[0] as GLenum
    };
    let got = get(s, min);
    s.judge("glGetTexParameteriv", got == GL_NEAREST, || format!("0x{got:x} for the filter"));
    let mut f = [UNSET as f32; 4];
    gl!(s, glGetTexParameterfv(target, min, f.as_mut_ptr()));
    s.judge("glGetTexParameterfv", f[0] == GL_NEAREST as f32, || format!("{} for the filter", f[0]));

    let setters = ["glTexParameteri", "glTexParameterf", "glTexParameteriv", "glTexParameterfv"];
    if !s.blocked(&setters, &["glGetTexParameteriv"]) {
        gl!(s, glTexParameteri(target, min, GL_LINEAR as GLint));
        gl!(s, glTexParameterf(target, wrap_s, GL_MIRRORED_REPEAT as f32));
        gl!(s, glTexParameteriv(target, mag, &(GL_NEAREST as GLint)));
        gl!(s, glTexParameterfv(target, wrap_t, &(GL_CLAMP_TO_EDGE as f32)));
        let want = [(min, GL_LINEAR), (wrap_s, GL_MIRRORED_REPEAT), (mag, GL_NEAREST), (wrap_t, GL_CLAMP_TO_EDGE)];
        for (name, (what, want)) in setters.iter().zip(want) {
            let got = get(s, what);
            s.judge(name, got == want, || format!("the value is 0x{got:x}, not 0x{want:x}"));
        }
    }
    unsafe { (gl.delete_textures)(1, &tex) };
}

fn copies(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (target, rgba) = (GL_TEXTURE_2D, GL_RGBA);
    // The lower half of the picture is green and the upper one blue.
    s.paint(BLUE_F, 0.0);
    unsafe { (gl.viewport)(0, 0, SIZE, SIZE / 2) };
    s.paint(GREEN_F, 0.0);
    let mut tex = 0;
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
    }
    gl!(s, glCopyTexImage2D(target, 0, rgba, 0, 4, 8, 8, 0));
    let got = s.texels(tex, 0, [(2, 1), (2, 6)]);
    s.judge("glCopyTexImage2D", got == [GREEN, BLUE], || format!("the texture shows {got:?}"));
    let red = solid_bytes(RED, 64);
    unsafe { (gl.tex_image_2d)(target, 0, rgba as GLint, 8, 8, 0, rgba, GL_UNSIGNED_BYTE, red.as_ptr().cast()) };
    gl!(s, glCopyTexSubImage2D(target, 0, 4, 0, 0, 12, 4, 4));
    let got = s.texels(tex, 0, [(2, 1), (6, 1)]);
    s.judge("glCopyTexSubImage2D", got == [RED, BLUE], || format!("the texture shows {got:?}"));
    unsafe { (gl.delete_textures)(1, &tex) };
}

/// A block of 4 by 4 texels in one color, for the compressed format that this
/// context has. The second value is the color that it shows.
pub(super) fn compressed_block(s: &Sweep, green: bool) -> Option<(GLenum, Vec<u8>, [u8; 4])> {
    const ASTC: GLenum = GL_COMPRESSED_RGBA_ASTC_4X4_KHR;
    const DXT1: GLenum = GL_COMPRESSED_RGB_S3TC_DXT1_EXT;
    let count = s.int(GL_NUM_COMPRESSED_TEXTURE_FORMATS).clamp(0, 512) as usize;
    let mut formats = vec![0; count + 16];
    unsafe { (s.ctx.gl.get_integerv)(GL_COMPRESSED_TEXTURE_FORMATS, formats.as_mut_ptr()) };
    let has = |f: GLenum| formats[..count].contains(&(f as GLint));
    let etc2 = s.es >= 30 && s.desktop.is_none_or(|v| v >= 43);
    if etc2 || has(GL_COMPRESSED_RGB8_ETC2) {
        // one base color of four bits per channel, and 2 added to each texel
        let bytes = if green { [0, 0xFF, 0, 0, 0, 0, 0, 0] } else { [0xFF, 0, 0, 0, 0, 0, 0, 0] };
        let shown = if green { [2, 255, 2, 255] } else { [255, 2, 2, 255] };
        Some((GL_COMPRESSED_RGB8_ETC2, bytes.to_vec(), shown))
    } else if has(ASTC) {
        // a block that holds a single color
        let (r, g) = if green { (0, 0xFF) } else { (0xFF, 0) };
        let bytes = [0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, r, r, g, g, 0, 0, 0xFF, 0xFF];
        Some((ASTC, bytes.to_vec(), if green { GREEN } else { RED }))
    } else if has(DXT1) {
        let color: u16 = if green { 0x07E0 } else { 0xF800 };
        let [lo, hi] = color.to_le_bytes();
        Some((DXT1, vec![lo, hi, 0, 0, 0, 0, 0, 0], if green { GREEN } else { RED }))
    } else {
        None
    }
}

fn compressed(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = ["glCompressedTexImage2D", "glCompressedTexSubImage2D"];
    let (target, level) = (GL_TEXTURE_2D, 0);
    let (Some((format, red, red_shown)), Some((_, green, green_shown))) =
        (compressed_block(s, false), compressed_block(s, true))
    else {
        // Without any format there is only the error to look at.
        let zeros = [0u8; 32];
        gl!(s, glCompressedTexImage2D(target, level, 0x1234, 8, 8, 0, 32, zeros.as_ptr().cast()));
        s.judge_error(names[0], &[GL_INVALID_ENUM]);
        gl!(s, glCompressedTexSubImage2D(target, level, 0, 0, 4, 4, 0x1234, 8, zeros.as_ptr().cast()));
        s.judge_error(names[1], &[GL_INVALID_ENUM, GL_INVALID_OPERATION]);
        return;
    };
    let (prog, sampler) = match textured(s) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let mut tex = 0;
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(target, tex);
        (gl.tex_parameteri)(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
        (gl.tex_parameteri)(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
        (gl.use_program)(prog);
        (gl.uniform1i)(sampler, 0);
    }
    let four = red.repeat(4);
    gl!(s, glCompressedTexImage2D(target, level, format, 8, 8, 0, four.len() as GLsizei, four.as_ptr().cast()));
    s.fill();
    let p = s.pixel(12, 12);
    s.judge(names[0], near(p, red_shown), || wrong_pixel(p, red_shown));
    if !s.blocked(&names[1..], &names[..1]) {
        let len = green.len() as GLsizei;
        gl!(s, glCompressedTexSubImage2D(target, level, 4, 4, 4, 4, format, len, green.as_ptr().cast()));
        s.fill();
        let (old, new) = (s.pixel(3, 3), s.pixel(12, 12));
        s.judge(names[1], near(old, red_shown) && near(new, green_shown), || wrong_pixel(new, green_shown));
    }
    unsafe {
        (gl.delete_textures)(1, &tex);
        (gl.delete_program)(prog);
    }
}

fn framebuffers(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let (fb, rb) = (GL_FRAMEBUFFER, GL_RENDERBUFFER);
    let (color, depth) = (GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT);
    let mut f = [0u32; 2];
    gl!(s, glGenFramebuffers(2, f.as_mut_ptr()));
    let f = s.named("glGenFramebuffers", f, gl.gen_framebuffers);
    let before = gl!(s, glIsFramebuffer(f[1]));
    gl!(s, glBindFramebuffer(fb, f[1]));
    judge_bound(s, "glBindFramebuffer", 0x8CA6, f[1]);
    unsafe { (gl.bind_framebuffer)(fb, f[1]) };
    let after = gl!(s, glIsFramebuffer(f[1]));
    judge_is(s, "glIsFramebuffer", before, after);
    let mut r = [0u32; 2];
    gl!(s, glGenRenderbuffers(2, r.as_mut_ptr()));
    let r = s.named("glGenRenderbuffers", r, gl.gen_renderbuffers);
    let before = gl!(s, glIsRenderbuffer(r[1]));
    gl!(s, glBindRenderbuffer(rb, r[1]));
    judge_bound(s, "glBindRenderbuffer", 0x8CA7, r[1]);
    unsafe { (gl.bind_renderbuffer)(rb, r[1]) };
    let after = gl!(s, glIsRenderbuffer(r[1]));
    judge_is(s, "glIsRenderbuffer", before, after);

    // Whether the framebuffer is complete tells what is attached to it:
    // nothing, a texture, or a renderbuffer that has no storage yet.
    let complete = GL_FRAMEBUFFER_COMPLETE;
    let status = |s: &Sweep| unsafe { (s.ctx.gl.check_framebuffer_status)(fb) };
    let empty = gl!(s, glCheckFramebufferStatus(fb));
    gl!(s, glFramebufferTexture2D(fb, color, GL_TEXTURE_2D, s.tex, 0));
    let now = status(s);
    s.judge("glFramebufferTexture2D", now == complete, || format!("status 0x{now:x} with a texture"));
    unsafe { (gl.framebuffer_texture_2d)(fb, color, GL_TEXTURE_2D, s.tex, 0) };
    let full = gl!(s, glCheckFramebufferStatus(fb));
    s.judge("glCheckFramebufferStatus", empty != complete && full == complete, || {
        format!("0x{empty:x} without a texture and 0x{full:x} with one")
    });
    gl!(s, glFramebufferRenderbuffer(fb, depth, rb, r[1]));
    let now = status(s);
    s.judge("glFramebufferRenderbuffer", now != complete, || "nothing is attached".into());
    unsafe { (gl.framebuffer_renderbuffer)(fb, depth, rb, r[1]) };
    gl!(s, glRenderbufferStorage(rb, GL_DEPTH_COMPONENT16, SIZE, SIZE));
    let now = status(s);
    s.judge("glRenderbufferStorage", now == complete, || format!("status 0x{now:x} with storage"));
    unsafe { (gl.renderbuffer_storage)(rb, GL_DEPTH_COMPONENT16, SIZE, SIZE) };
    let (mut width, mut bits) = (UNSET, UNSET);
    gl!(s, glGetRenderbufferParameteriv(rb, 0x8D42, &mut width));
    gl!(s, glGetRenderbufferParameteriv(rb, 0x8D54, &mut bits));
    s.judge("glGetRenderbufferParameteriv", width == SIZE && bits >= 16, || {
        format!("width {width} and {bits} bits of depth")
    });
    let attached = [(color, 0x1702, s.tex), (depth, rb, r[1])].map(|(at, kind, name)| {
        let mut got = [UNSET; 2];
        gl!(s, glGetFramebufferAttachmentParameteriv(fb, at, 0x8CD0, &mut got[0]));
        gl!(s, glGetFramebufferAttachmentParameteriv(fb, at, 0x8CD1, &mut got[1]));
        (got, got == [kind as GLint, name as GLint])
    });
    s.judge("glGetFramebufferAttachmentParameteriv", attached[0].1 && attached[1].1, || {
        format!("kinds and names {:x?} and {:x?}", attached[0].0, attached[1].0)
    });
    gl!(s, glDeleteRenderbuffers(2, r.as_ptr()));
    judge_gone(s, "glDeleteRenderbuffers", 0x8CA7);
    gl!(s, glDeleteFramebuffers(2, f.as_ptr()));
    judge_gone(s, "glDeleteFramebuffers", 0x8CA6);
}

/// A shader with its source, not compiled yet.
fn sourced(s: &Sweep, kind: GLenum, body: &str) -> GLuint {
    let source = CString::new(body).unwrap();
    unsafe {
        let shader = (s.ctx.gl.create_shader)(kind);
        (s.ctx.gl.shader_source)(shader, 1, &source.as_ptr(), std::ptr::null());
        shader
    }
}

fn compiled(s: &Sweep, kind: GLenum) -> GLuint {
    let body = match kind {
        GL_VERTEX_SHADER => format!("{}{SOLID_VS}", sh::vs_header(s.ctx.dialect)),
        _ => format!("{}{SOLID_FS}", sh::fs_header(s.ctx.dialect)),
    };
    let shader = sourced(s, kind, &body);
    unsafe { (s.ctx.gl.compile_shader)(shader) };
    shader
}

const BROKEN: &str = "void main() { this is no shader }";

fn shaders(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let info = |s: &Sweep, shader: GLuint, what: GLenum| {
        let mut v = UNSET;
        unsafe { (s.ctx.gl.get_shaderiv)(shader, what, &mut v) };
        v
    };
    let (vertex, fragment) = (GL_VERTEX_SHADER, GL_FRAGMENT_SHADER);
    let vs = gl!(s, glCreateShader(vertex));
    let kind = info(s, vs, 0x8B4F);
    s.quiet();
    s.judge("glCreateShader", kind == vertex as GLint, || format!("{vs} is no vertex shader"));

    let body = format!("{}{SOLID_VS}", sh::vs_header(s.ctx.dialect));
    let source = CString::new(body.as_str()).unwrap();
    let vs = unsafe { (gl.create_shader)(vertex) };
    gl!(s, glShaderSource(vs, 1, &source.as_ptr(), std::ptr::null()));
    let len = info(s, vs, 0x8B88);
    s.judge("glShaderSource", len == body.len() as GLint + 1, || format!("a source of {len} characters"));
    unsafe { (gl.shader_source)(vs, 1, &source.as_ptr(), std::ptr::null()) };
    let (mut back, mut len) = (vec![0u8; body.len() + 64], UNSET);
    gl!(s, glGetShaderSource(vs, back.len() as GLsizei, &mut len, back.as_mut_ptr().cast()));
    s.judge("glGetShaderSource", text(&back) == body, || format!("{len} characters that differ"));
    gl!(s, glCompileShader(vs));
    let status = info(s, vs, GL_COMPILE_STATUS);
    s.judge("glCompileShader", status == 1, || "the shader does not compile".into());

    // A mistake has to be found, and the log has to say something about it.
    let (good, bad) = (compiled(s, vertex), sourced(s, fragment, BROKEN));
    unsafe { (gl.compile_shader)(bad) };
    let got = [(good, 0x8B4F), (good, GL_COMPILE_STATUS), (bad, GL_COMPILE_STATUS)].map(|(shader, what)| {
        let mut v = UNSET;
        gl!(s, glGetShaderiv(shader, what, &mut v));
        v
    });
    s.judge("glGetShaderiv", got == [vertex as GLint, 1, 0], || format!("kind and status are {got:?}"));
    let (mut log, mut len) = ([0u8; 256], UNSET);
    gl!(s, glGetShaderInfoLog(bad, 256, &mut len, log.as_mut_ptr().cast()));
    s.judge("glGetShaderInfoLog", len > 0 && !text(&log).is_empty(), || format!("a log of {len} characters"));
    let is = (gl!(s, glIsShader(good)), gl!(s, glIsShader(good + 1000)));
    s.judge("glIsShader", is == (GL_TRUE, GL_FALSE), || format!("{is:?} for a shader and for none"));
    gl!(s, glDeleteShader(good));
    info(s, good, 0x8B4F); // the name means nothing any more
    s.judge_error("glDeleteShader", &[GL_INVALID_VALUE]);
    unsafe {
        (gl.delete_shader)(vs);
        (gl.delete_shader)(bad);
    }

    if s.due("glGetShaderPrecisionFormat") {
        let (mut range, mut precision) = ([UNSET; 2], UNSET);
        gl!(s, glGetShaderPrecisionFormat(vertex, 0x8DF2, range.as_mut_ptr(), &mut precision));
        s.judge("glGetShaderPrecisionFormat", range[0] >= 62 && range[1] >= 62 && precision >= 16, || {
            format!("range {range:?} and precision {precision} for highp float")
        });
        let (shader, bytes) = (unsafe { (gl.create_shader)(vertex) }, [0u8; 16]);
        gl!(s, glShaderBinary(1, &shader, 0x1234, bytes.as_ptr().cast(), 16));
        s.judge_error("glShaderBinary", &[GL_INVALID_ENUM, GL_INVALID_OPERATION]);
        unsafe { (gl.delete_shader)(shader) };
        // Nothing can be seen of the release, but the compiler has to come back.
        gl!(s, glReleaseShaderCompiler());
        let again = compiled(s, vertex);
        let status = info(s, again, GL_COMPILE_STATUS);
        s.judge("glReleaseShaderCompiler", status == 1, || "no shader compiles after it".into());
        unsafe { (gl.delete_shader)(again) };
    }
}

fn programs(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let attached = 0x8B85;
    let info = |s: &Sweep, prog: GLuint, what: GLenum| {
        let mut v = UNSET;
        unsafe { (s.ctx.gl.get_programiv)(prog, what, &mut v) };
        v
    };
    let prog = gl!(s, glCreateProgram());
    let none = info(s, prog, attached);
    s.quiet();
    s.judge("glCreateProgram", prog != 0 && none == 0, || format!("{prog} is no program"));

    let prog = unsafe { (gl.create_program)() };
    let shaders = [compiled(s, GL_VERTEX_SHADER), compiled(s, GL_FRAGMENT_SHADER)];
    for shader in shaders {
        gl!(s, glAttachShader(prog, shader));
    }
    let count = info(s, prog, attached);
    s.judge("glAttachShader", count == 2, || format!("{count} shaders, not 2"));
    for shader in shaders.iter().filter(|_| count != 2) {
        unsafe { (gl.attach_shader)(prog, *shader) };
    }
    let (mut count, mut list) = (UNSET, [0u32; 4]);
    gl!(s, glGetAttachedShaders(prog, 4, &mut count, list.as_mut_ptr()));
    let listed = count == 2 && shaders.iter().all(|s| list.contains(s));
    s.judge("glGetAttachedShaders", listed, || format!("{count} shaders: {list:?}"));

    gl!(s, glLinkProgram(prog));
    let linked = info(s, prog, GL_LINK_STATUS);
    s.judge("glLinkProgram", linked == 1, || "the program does not link".into());
    unsafe { (gl.link_program)(prog) };
    let got = [GL_LINK_STATUS, attached].map(|what| {
        let mut v = UNSET;
        gl!(s, glGetProgramiv(prog, what, &mut v));
        v
    });
    s.judge("glGetProgramiv", got == [1, 2], || format!("status and number of shaders are {got:?}"));
    unsafe { (gl.use_program)(0) };
    gl!(s, glUseProgram(prog));
    judge_bound(s, "glUseProgram", 0x8B8D, prog);
    unsafe { (gl.use_program)(prog) };
    gl!(s, glValidateProgram(prog));
    let valid = info(s, prog, 0x8B83);
    s.judge("glValidateProgram", valid == 1, || format!("status {valid} for a program that can run"));
    gl!(s, glDetachShader(prog, shaders[0]));
    let count = info(s, prog, attached);
    s.judge("glDetachShader", count == 1, || format!("{count} shaders are left, not 1"));

    // A program without a vertex shader does not link. The log may be empty.
    let bad = unsafe { (gl.create_program)() };
    unsafe {
        (gl.attach_shader)(bad, shaders[1]);
        (gl.link_program)(bad);
    }
    s.quiet();
    let (mut log, mut len) = ([0u8; 256], UNSET);
    gl!(s, glGetProgramInfoLog(bad, 256, &mut len, log.as_mut_ptr().cast()));
    s.judge("glGetProgramInfoLog", (0..256).contains(&len), || format!("a log of {len} characters"));
    let is = (gl!(s, glIsProgram(bad)), gl!(s, glIsProgram(bad + 1000)));
    s.judge("glIsProgram", is == (GL_TRUE, GL_FALSE), || format!("{is:?} for a program and for none"));
    gl!(s, glDeleteProgram(bad));
    info(s, bad, attached); // the name means nothing any more
    s.judge_error("glDeleteProgram", &[GL_INVALID_VALUE]);
    unsafe {
        (gl.use_program)(s.solid.prog);
        (gl.delete_program)(prog);
        (gl.delete_shader)(shaders[0]);
        (gl.delete_shader)(shaders[1]);
    }
}

fn names_in_programs(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let names = [
        "glBindAttribLocation",
        "glGetAttribLocation",
        "glGetUniformLocation",
        "glGetActiveAttrib",
        "glGetActiveUniform",
    ];
    let prog = match s.program(SOLID_VS, SOLID_FS, &[(3, "aPos")]) {
        Ok(p) => p,
        Err(e) => return s.give_up(&names, &e),
    };
    let at = [c"aPos", c"aNone"].map(|n| gl!(s, glGetAttribLocation(prog, n.as_ptr())));
    s.judge(names[1], at == [3, -1], || format!("{at:?} for an attribute and for none"));
    gl!(s, glBindAttribLocation(prog, 5, c"aPos".as_ptr()));
    let at = unsafe {
        (gl.link_program)(prog);
        (gl.get_attrib_location)(prog, c"aPos".as_ptr())
    };
    s.judge(names[0], at == 5, || format!("location {at}, not 5"));
    let at = [c"uColor", c"uNone"].map(|n| gl!(s, glGetUniformLocation(prog, n.as_ptr())));
    let want = [gl.uloc(prog, c"uColor"), -1];
    s.judge(names[2], at == want, || format!("{at:?} for a uniform and for none"));

    type Found = (String, GLint, GLenum);
    let (mut len, mut size, mut kind, mut name) = (UNSET, UNSET, 0, [0u8; 64]);
    gl!(s, glGetActiveAttrib(prog, 0, 64, &mut len, &mut size, &mut kind, name.as_mut_ptr().cast()));
    let found: Found = (text(&name), size, kind);
    s.judge(names[3], found == ("aPos".into(), 1, 0x8B50), || format!("{found:x?}"));
    let mut found: Vec<Found> = Vec::new();
    for i in 0..2 {
        let (mut len, mut size, mut kind, mut name) = (UNSET, UNSET, 0, [0u8; 64]);
        gl!(s, glGetActiveUniform(prog, i, 64, &mut len, &mut size, &mut kind, name.as_mut_ptr().cast()));
        found.push((text(&name), size, kind));
    }
    found.sort();
    let want: [Found; 2] = [("uColor".into(), 1, 0x8B52), ("uZ".into(), 1, GL_FLOAT)];
    s.judge(names[4], found == want, || format!("{found:x?}"));
    unsafe { (gl.delete_program)(prog) };
}

/// Sets a uniform of the program in use, or directly in a program that is not.
macro_rules! set {
    ($s:expr, $direct:expr, $plain:ident, $program:ident, $at:expr, $($arg:expr),*) => {
        match $direct {
            Some(p) => {
                gl!($s, $program(p, $at, $($arg),*));
                stringify!($program)
            }
            None => {
                gl!($s, $plain($at, $($arg),*));
                stringify!($plain)
            }
        }
    };
}
pub(super) use set;

/// Draws with a program that sets one bit of its red channel for each uniform
/// without the right value.
fn wrong_uniforms(s: &Sweep, prog: GLuint) -> [u8; 4] {
    s.canvas();
    unsafe { (s.ctx.gl.use_program)(prog) };
    s.fill();
    s.pixel(8, 8)
}

/// Every uniform has to have the right value.
pub(super) fn arrived(s: &mut Sweep, prog: GLuint, setters: &[&'static str]) {
    let p = wrong_uniforms(s, prog);
    for (i, name) in setters.iter().enumerate() {
        s.judge(name, p[1] == 255 && p[0] >> i & 1 == 0, || match p[1] {
            255 => "the shader sees another value".into(),
            _ => wrong_pixel(p, GREEN),
        });
    }
}

/// The setters have just written zeros, so every uniform has to be wrong now.
pub(super) fn emptied(s: &mut Sweep, prog: GLuint, setters: &[&'static str]) {
    let p = wrong_uniforms(s, prog);
    for (i, name) in setters.iter().enumerate() {
        s.judge(name, p[1] == 255 && p[0] >> i & 1 == 1, || "leaves the old value".into());
    }
}

const PLAIN_VS: &str = "ATTR vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }";

const VECTORS_FS: &str = "
uniform float f1; uniform vec2 f2; uniform vec3 f3; uniform vec4 f4;
uniform int i1; uniform ivec2 i2; uniform ivec3 i3; uniform ivec4 i4;
void main() {
    float bad = 0.0;
    if (f1 != 1.5) bad += 1.0;
    if (f2 != vec2(2.5, -3.5)) bad += 2.0;
    if (f3 != vec3(4.5, 5.5, -6.5)) bad += 4.0;
    if (f4 != vec4(7.5, -8.5, 9.5, 10.5)) bad += 8.0;
    if (i1 != 11) bad += 16.0;
    if (i2 != ivec2(-12, 13)) bad += 32.0;
    if (i3 != ivec3(14, -15, 16)) bad += 64.0;
    if (i4 != ivec4(17, 18, -19, 20)) bad += 128.0;
    FRAG = vec4(bad / 255.0, 1.0, 0.0, 1.0);
}
";

const MATRICES_FS: &str = "
uniform mat2 m2; uniform mat3 m3; uniform mat4 m4;
void main() {
    float bad = 0.0;
    if (m2[0] != vec2(1.0, 2.0) || m2[1] != vec2(3.0, 4.0)) bad += 1.0;
    if (m3[0] != vec3(1.0, 2.0, 3.0) || m3[1] != vec3(4.0, 5.0, 6.0) || m3[2] != vec3(7.0, 8.0, 9.0)) bad += 2.0;
    if (m4[0] != vec4(1.0, 2.0, 3.0, 4.0) || m4[1] != vec4(5.0, 6.0, 7.0, 8.0)
        || m4[2] != vec4(9.0, 10.0, 11.0, 12.0) || m4[3] != vec4(13.0, 14.0, 15.0, 16.0)) bad += 4.0;
    FRAG = vec4(bad / 255.0, 1.0, 0.0, 1.0);
}
";

/// All ways to set a uniform that ES 2.0 has. With `direct` through the
/// commands of ES 3.1 that name the program.
pub(super) fn uniforms(s: &mut Sweep, direct: bool) {
    let gl = &s.ctx.gl;
    let at = [(0, "aPos")];
    let (vectors, matrices) = match (s.program(PLAIN_VS, VECTORS_FS, &at), s.program(PLAIN_VS, MATRICES_FS, &at)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            let names = if direct { family(31, "glProgramUniform") } else { family(20, "glUniform") };
            return s.give_up(&names, &e);
        }
    };
    let l = [c"f1", c"f2", c"f3", c"f4", c"i1", c"i2", c"i3", c"i4"].map(|n| gl.uloc(vectors, n));
    if !direct {
        let (mut f, mut i) = ([UNSET as f32; 16], [UNSET; 16]);
        unsafe {
            (gl.use_program)(vectors);
            (gl.uniform4fv)(l[3], 1, [7.5f32, -8.5, 9.5, 10.5].as_ptr());
            (gl.uniform1i)(l[4], 11);
        }
        gl!(s, glGetUniformfv(vectors, l[3], f.as_mut_ptr()));
        gl!(s, glGetUniformiv(vectors, l[4], i.as_mut_ptr()));
        s.judge("glGetUniformfv", f[..4] == [7.5, -8.5, 9.5, 10.5], || format!("{:?}", &f[..4]));
        s.judge("glGetUniformiv", i[0] == 11, || format!("{}, not 11", i[0]));
        unsafe {
            (gl.uniform4fv)(l[3], 1, [0.0f32; 4].as_ptr());
            (gl.uniform1i)(l[4], 0);
        }
    }

    // First one value at a time, then from memory.
    let in_use = if direct { s.solid.prog } else { vectors };
    let d = direct.then_some(vectors);
    unsafe { (gl.use_program)(in_use) };
    let one = [
        set!(s, d, glUniform1f, glProgramUniform1f, l[0], 1.5),
        set!(s, d, glUniform2f, glProgramUniform2f, l[1], 2.5, -3.5),
        set!(s, d, glUniform3f, glProgramUniform3f, l[2], 4.5, 5.5, -6.5),
        set!(s, d, glUniform4f, glProgramUniform4f, l[3], 7.5, -8.5, 9.5, 10.5),
        set!(s, d, glUniform1i, glProgramUniform1i, l[4], 11),
        set!(s, d, glUniform2i, glProgramUniform2i, l[5], -12, 13),
        set!(s, d, glUniform3i, glProgramUniform3i, l[6], 14, -15, 16),
        set!(s, d, glUniform4i, glProgramUniform4i, l[7], 17, 18, -19, 20),
    ];
    arrived(s, vectors, &one);
    let many = |s: &Sweep, f: [&[f32]; 4], i: [&[GLint]; 4]| {
        unsafe { (s.ctx.gl.use_program)(in_use) };
        [
            set!(s, d, glUniform1fv, glProgramUniform1fv, l[0], 1, f[0].as_ptr()),
            set!(s, d, glUniform2fv, glProgramUniform2fv, l[1], 1, f[1].as_ptr()),
            set!(s, d, glUniform3fv, glProgramUniform3fv, l[2], 1, f[2].as_ptr()),
            set!(s, d, glUniform4fv, glProgramUniform4fv, l[3], 1, f[3].as_ptr()),
            set!(s, d, glUniform1iv, glProgramUniform1iv, l[4], 1, i[0].as_ptr()),
            set!(s, d, glUniform2iv, glProgramUniform2iv, l[5], 1, i[1].as_ptr()),
            set!(s, d, glUniform3iv, glProgramUniform3iv, l[6], 1, i[2].as_ptr()),
            set!(s, d, glUniform4iv, glProgramUniform4iv, l[7], 1, i[3].as_ptr()),
        ]
    };
    let names = many(s, [&[0.0; 4]; 4], [&[0; 4]; 4]);
    if one.iter().all(|name| s.fine(name)) {
        emptied(s, vectors, &names);
    }
    let f: [&[f32]; 4] = [&[1.5], &[2.5, -3.5], &[4.5, 5.5, -6.5], &[7.5, -8.5, 9.5, 10.5]];
    many(s, f, [&[11], &[-12, 13], &[14, -15, 16], &[17, 18, -19, 20]]);
    arrived(s, vectors, &names);

    let l = [c"m2", c"m3", c"m4"].map(|n| gl.uloc(matrices, n));
    let d = direct.then_some(matrices);
    let m: [f32; 16] = std::array::from_fn(|i| i as f32 + 1.0);
    unsafe { (gl.use_program)(if direct { s.solid.prog } else { matrices }) };
    let names = [
        set!(s, d, glUniformMatrix2fv, glProgramUniformMatrix2fv, l[0], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix3fv, glProgramUniformMatrix3fv, l[1], 1, GL_FALSE, m.as_ptr()),
        set!(s, d, glUniformMatrix4fv, glProgramUniformMatrix4fv, l[2], 1, GL_FALSE, m.as_ptr()),
    ];
    arrived(s, matrices, &names);
    unsafe {
        (gl.delete_program)(vectors);
        (gl.delete_program)(matrices);
    }
}

fn attributes(s: &mut Sweep) {
    let gl = &s.ctx.gl;
    let vs = "ATTR vec2 aPos; ATTR vec4 aColor; VARY vec4 vColor;
void main() { vColor = aColor; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let fs = "VARY vec4 vColor; void main() { FRAG = vColor; }";
    let prog = match s.program(vs, fs, &[(0, "aPos"), (1, "aColor")]) {
        Ok(p) => p,
        Err(e) => {
            let names = [family(20, "glVertexAttrib"), family(20, "glGetVertexAttrib")].concat();
            return s.give_up(&names, &e);
        }
    };
    let picture = |s: &Sweep| {
        s.canvas();
        unsafe { (s.ctx.gl.use_program)(prog) };
        s.fill();
        s.pixel(8, 8)
    };
    // Attribute 1 has no array, so all vertices see the value that is set here.
    let constant = |s: &mut Sweep, name: &'static str, want: [f32; 4]| {
        let shown = want.map(|c| (c * 255.0).round() as u8);
        let p = picture(s);
        s.judge(name, near(p, shown), || wrong_pixel(p, shown));
        if near(p, shown) {
            let mut v = [UNSET as f32; 4];
            gl!(s, glGetVertexAttribfv(1, 0x8626, v.as_mut_ptr()));
            s.judge("glGetVertexAttribfv", v == want, || format!("{v:?}, not {want:?}"));
        }
    };
    gl!(s, glVertexAttrib1f(1, 1.0));
    constant(s, "glVertexAttrib1f", [1.0, 0.0, 0.0, 1.0]);
    gl!(s, glVertexAttrib2f(1, 0.0, 1.0));
    constant(s, "glVertexAttrib2f", [0.0, 1.0, 0.0, 1.0]);
    gl!(s, glVertexAttrib3f(1, 0.0, 0.0, 1.0));
    constant(s, "glVertexAttrib3f", [0.0, 0.0, 1.0, 1.0]);
    gl!(s, glVertexAttrib4f(1, 1.0, 1.0, 0.0, 0.5));
    constant(s, "glVertexAttrib4f", [1.0, 1.0, 0.0, 0.5]);
    let v = [0.25f32, 0.5, 0.75, 1.0];
    gl!(s, glVertexAttrib1fv(1, v.as_ptr()));
    constant(s, "glVertexAttrib1fv", [0.25, 0.0, 0.0, 1.0]);
    gl!(s, glVertexAttrib2fv(1, v.as_ptr()));
    constant(s, "glVertexAttrib2fv", [0.25, 0.5, 0.0, 1.0]);
    gl!(s, glVertexAttrib3fv(1, v.as_ptr()));
    constant(s, "glVertexAttrib3fv", [0.25, 0.5, 0.75, 1.0]);
    gl!(s, glVertexAttrib4fv(1, [0.75f32, 0.25, 0.5, 0.25].as_ptr()));
    constant(s, "glVertexAttrib4fv", [0.75, 0.25, 0.5, 0.25]);

    // Four red and then four green vertices.
    let (byte, green) = (GL_UNSIGNED_BYTE, 16 as *const c_void);
    let colors = s.make_buffer(GL_ARRAY_BUFFER, &[solid_bytes(RED, 4), solid_bytes(GREEN, 4)].concat());
    unsafe {
        (gl.vertex_attrib_pointer)(1, 4, byte, GL_TRUE, 4, std::ptr::null());
        (gl.enable_vertex_attrib_array)(1);
    }
    gl!(s, glVertexAttribPointer(1, 4, byte, GL_TRUE, 4, green));
    let p = picture(s);
    s.judge("glVertexAttribPointer", p == GREEN, || wrong_pixel(p, GREEN));
    unsafe {
        (gl.bind_buffer)(GL_ARRAY_BUFFER, colors);
        (gl.vertex_attrib_pointer)(1, 4, byte, GL_TRUE, 4, green);
    }
    // enabled, size, stride, type, normalized
    let got = [0x8622, 0x8623, 0x8624, 0x8625, 0x886A].map(|what| {
        let mut v = [UNSET; 4];
        gl!(s, glGetVertexAttribiv(1, what, v.as_mut_ptr()));
        v[0]
    });
    s.judge("glGetVertexAttribiv", got == [1, 4, 4, byte as GLint, 1], || format!("{got:?}"));
    let mut pointer: *mut c_void = std::ptr::null_mut();
    gl!(s, glGetVertexAttribPointerv(1, 0x8645, &mut pointer));
    s.judge("glGetVertexAttribPointerv", pointer as usize == 16, || format!("offset {}, not 16", pointer as usize));
    gl!(s, glDisableVertexAttribArray(1));
    let p = picture(s);
    s.judge("glDisableVertexAttribArray", p != GREEN, || "the array stays on".into());
    unsafe { (gl.disable_vertex_attrib_array)(1) };
    gl!(s, glEnableVertexAttribArray(1));
    let p = picture(s);
    s.judge("glEnableVertexAttribArray", p == GREEN, || "the array stays off".into());
    unsafe {
        (gl.disable_vertex_attrib_array)(1);
        (gl.delete_buffers)(1, &colors);
        (gl.delete_program)(prog);
    }
}
