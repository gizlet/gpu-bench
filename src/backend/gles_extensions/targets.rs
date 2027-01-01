//! Extensions that are about framebuffers: what can be drawn into, how it is
//! blended and tested, samples, and how pixels are read back.

use super::*;

pub(super) const CHECKS: &[Check] = &[
    ("GL_OES_rgb8_rgba8", 20, eight_bits),
    ("GL_OES_depth24", 20, deep),
    ("GL_OES_packed_depth_stencil", 20, depth_with_stencil),
    ("GL_OES_stencil8", 20, stencil),
    ("GL_OES_fbo_render_mipmap", 20, into_a_level),
    ("GL_OES_surfaceless_context", 20, without_surface),
    ("GL_EXT_discard_framebuffer", 20, discard),
    ("GL_EXT_draw_buffers", 20, two_pictures),
    ("GL_NV_draw_buffers", 20, two_pictures),
    ("GL_NV_fbo_color_attachments", 20, second_attachment),
    ("GL_EXT_draw_buffers_indexed", 30, state_for_each),
    ("GL_OES_draw_buffers_indexed", 30, state_for_each),
    ("GL_EXT_color_buffer_half_float", 20, |r| floats(r, &[GL_RGBA16F])),
    ("GL_EXT_color_buffer_float", 30, |r| floats(r, &[0x8814, GL_RGBA16F])),
    ("GL_EXT_float_blend", 30, blended_floats),
    ("GL_EXT_render_snorm", 30, negative_colors),
    ("GL_EXT_sRGB_write_control", 20, srgb_or_not),
    ("GL_EXT_blend_minmax", 20, smaller_and_larger),
    ("GL_EXT_blend_func_extended", 20, two_sources),
    ("GL_KHR_blend_equation_advanced", 30, |r| multiplied(r, false)),
    ("GL_KHR_blend_equation_advanced_coherent", 30, |r| multiplied(r, true)),
    ("GL_EXT_shader_framebuffer_fetch", 20, |r| fetched(r, true)),
    ("GL_EXT_shader_framebuffer_fetch_non_coherent", 20, |r| fetched(r, false)),
    ("GL_EXT_shader_pixel_local_storage", 30, pixel_storage),
    ("GL_EXT_multisampled_render_to_texture", 20, smooth_edge),
    ("GL_EXT_multisampled_render_to_texture2", 30, smooth_edge_in_the_second),
    ("GL_OES_texture_storage_multisample_2d_array", 31, samples_in_a_layer),
    ("GL_OES_sample_shading", 30, one_call_for_each_sample),
    ("GL_OES_sample_variables", 30, number_of_a_sample),
    ("GL_OES_shader_multisample_interpolation", 30, between_samples),
    ("GL_EXT_read_format_bgra", 20, read_blue_first),
    ("GL_NV_pack_subimage", 20, read_into_a_part),
    ("GL_ANGLE_pack_reverse_row_order", 20, read_upside_down),
    ("GL_NV_read_buffer", 20, read_the_second),
    ("GL_NV_read_depth", 20, read_depth),
    ("GL_NV_read_stencil", 20, read_stencil),
    ("GL_NV_read_depth_stencil", 20, read_both),
    ("GL_EXT_clip_control", 20, other_clip_space),
    ("GL_EXT_depth_clamp", 20, beyond_the_far_plane),
    ("GL_EXT_polygon_offset_clamp", 20, limited_offset),
    ("GL_MESA_framebuffer_flip_y", 30, flipped),
    ("GL_INTEL_blackhole_render", 30, swallowed),
];

const SECOND: GLenum = GL_COLOR_ATTACHMENT0 + 1;
const DEPTH24_STENCIL8: GLenum = 0x88F0;
const ONE: GLenum = GL_ONE;

fn eight_bits(r: &Rig) -> Outcome {
    for (format, alpha) in [(GL_RGBA8, 204), (0x8051, 255)] {
        r.framebuffer(0);
        r.renderbuffer(GL_COLOR_ATTACHMENT0, format);
        r.complete()?;
        r.paint([0.2, 0.4, 0.6, 0.8], 0.0)?;
        same(r.pixel(8, 8), [51, 102, 153, alpha])?;
    }
    Ok(())
}

/// Three layers that lie so close together that 16 bits cannot tell them apart.
fn deep(r: &Rig) -> Outcome {
    r.canvas();
    r.renderbuffer(GL_DEPTH_ATTACHMENT, GL_DEPTH_COMPONENT24);
    r.complete()?;
    unsafe {
        (r.gl.clear)(GL_DEPTH_BUFFER_BIT);
        (r.gl.enable)(GL_DEPTH_TEST);
    }
    let step = 1.0 / (1 << 19) as f32;
    r.paint(RED_F, 0.0)?;
    r.paint(GREEN_F, -step)?;
    r.paint(BLUE_F, step)?;
    same(r.pixel(8, 8), GREEN)
}

/// Sets the stencil to 1 on the left half and keeps the other half out.
fn left_half(r: &Rig) {
    unsafe {
        (r.gl.clear_stencil)(1);
        (r.gl.clear)(GL_STENCIL_BUFFER_BIT);
        (r.gl.enable)(GL_SCISSOR_TEST);
        (r.gl.scissor)(SIZE / 2, 0, SIZE / 2, SIZE);
        (r.gl.clear_stencil)(0);
        (r.gl.clear)(GL_STENCIL_BUFFER_BIT);
        (r.gl.disable)(GL_SCISSOR_TEST);
        (r.gl.enable)(GL_STENCIL_TEST);
        for face in [GL_FRONT, GL_BACK] {
            (r.gl.stencil_func_separate)(face, GL_EQUAL, 1, 0xFF);
        }
    }
}

fn depth_with_stencil(r: &Rig) -> Outcome {
    r.canvas();
    let rb = r.renderbuffer(GL_DEPTH_ATTACHMENT, DEPTH24_STENCIL8);
    unsafe {
        (r.gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb);
    }
    r.complete()?;
    left_half(r);
    unsafe {
        (r.gl.clear)(GL_DEPTH_BUFFER_BIT);
        (r.gl.enable)(GL_DEPTH_TEST);
    }
    r.paint(RED_F, 0.5)?;
    r.paint(GREEN_F, 0.0)?;
    r.paint(BLUE_F, 0.9)?;
    same(r.pixel(3, 8), GREEN)?;
    same(r.pixel(12, 8), BLACK)
}

fn stencil(r: &Rig) -> Outcome {
    r.canvas();
    r.renderbuffer(GL_STENCIL_ATTACHMENT, GL_STENCIL_INDEX8);
    r.complete()?;
    left_half(r);
    r.paint(GREEN_F, 0.0)?;
    same(r.pixel(3, 8), GREEN)?;
    same(r.pixel(12, 8), BLACK)
}

fn into_a_level(r: &Rig) -> Outcome {
    let t = r.bare(GL_TEXTURE_2D);
    for level in 0..5 {
        let (side, rgba) = (SIZE >> level, GL_RGBA);
        let data = vec![RED; (side * side) as usize];
        let (kind, data) = (GL_UNSIGNED_BYTE, data.as_ptr().cast());
        unsafe { (r.gl.tex_image_2d)(GL_TEXTURE_2D, level, rgba as GLint, side, side, 0, rgba, kind, data) };
    }
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    r.framebuffer(0);
    unsafe {
        (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 1);
        (r.gl.viewport)(0, 0, SIZE / 2, SIZE / 2);
    }
    r.complete()?;
    r.paint(GREEN_F, 0.0)?;
    // Two texels for each pixel: that is level 1.
    let body = "color = texture2D(s, gl_FragCoord.xy / 8.0);";
    same(r.shown(r.filling(100, "", "uniform highp sampler2D s;", body)?), GREEN)
}

fn without_surface(r: &Rig) -> Outcome {
    let undefined = 0x8219;
    unsafe { (r.gl.bind_framebuffer)(GL_FRAMEBUFFER, 0) };
    let status = unsafe { (r.gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
    so(status == undefined, || format!("0x{status:x} for no framebuffer, not GL_FRAMEBUFFER_UNDEFINED_OES"))?;
    r.canvas();
    r.paint(GREEN_F, 0.0)?;
    same(r.pixel(8, 8), GREEN)
}

/// What is not discarded stays. A target that does not exist is an error.
fn discard(r: &Rig) -> Outcome {
    let discard = cmd!(r, "glDiscardFramebuffer", (GLenum, GLsizei, *const GLenum));
    r.canvas();
    r.renderbuffer(GL_DEPTH_ATTACHMENT, GL_DEPTH_COMPONENT16);
    r.complete()?;
    unsafe {
        (r.gl.clear)(GL_DEPTH_BUFFER_BIT);
        (r.gl.enable)(GL_DEPTH_TEST);
    }
    r.paint(GREEN_F, 0.0)?;
    unsafe { discard(GL_FRAMEBUFFER, 1, &GL_DEPTH_ATTACHMENT) };
    same(r.pixel(8, 8), GREEN)?;
    so(r.error() == GL_NO_ERROR, || "an error for the depth attachment".into())?;
    unsafe { discard(GL_TEXTURE_2D, 1, &GL_DEPTH_ATTACHMENT) };
    so(r.error() != GL_NO_ERROR, || "no error for a wrong target".into())
}

/// Another picture as the second attachment, and a framebuffer that only has this one.
fn second_picture(r: &Rig) -> [GLuint; 2] {
    let t = r.texture::<u8>(SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, &[]);
    let alone = r.framebuffer(t);
    r.canvas();
    unsafe { (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, SECOND, GL_TEXTURE_2D, t, 0) };
    [t, alone]
}

/// The same pixel of both pictures.
fn both(r: &Rig, alone: GLuint) -> [[u8; 4]; 2] {
    [r.fbo, alone].map(|fbo| {
        unsafe { (r.gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo) };
        r.pixel(8, 8)
    })
}

fn two_pictures(r: &Rig) -> Outcome {
    let buffers = cmd!(r, "glDrawBuffers", (GLsizei, *const GLenum));
    let [_, alone] = second_picture(r);
    r.complete()?;
    unsafe { buffers(2, [GL_COLOR_ATTACHMENT0, SECOND].as_ptr()) };
    let prog = r.program(
        "#version 100\nattribute vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }",
        &format!(
            "#version 100\n{}precision mediump float;
void main() {{ gl_FragData[0] = vec4(0.0, 1.0, 0.0, 1.0); gl_FragData[1] = vec4(0.0, 0.0, 1.0, 1.0); }}",
            r.on()
        ),
    )?;
    r.draw(prog);
    let [first, second] = both(r, alone);
    same(first, GREEN)?;
    same(second, BLUE)
}

fn second_attachment(r: &Rig) -> Outcome {
    let get = core!(r, "glGetFramebufferAttachmentParameteriv", (GLenum, GLenum, GLenum, *mut GLint));
    let most = r.int(0x8CDF); // GL_MAX_COLOR_ATTACHMENTS_NV
    so(most >= 2, || format!("at most {most} attachments"))?;
    let [t, _] = second_picture(r);
    r.complete()?;
    let mut name = -1;
    unsafe { get(GL_FRAMEBUFFER, SECOND, 0x8CD1, &mut name) }; // GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME
    so(name == t as GLint, || format!("the second attachment is {name}, not {t}"))
}

/// The first picture blends. The second one does not, and only takes green.
fn state_for_each(r: &Rig) -> Outcome {
    let buffers = core!(r, "glDrawBuffers", (GLsizei, *const GLenum));
    let enable = cmd!(r, "glEnablei", (GLenum, GLuint));
    let disable = cmd!(r, "glDisablei", (GLenum, GLuint));
    let blend = cmd!(r, "glBlendFunci", (GLuint, GLenum, GLenum));
    let equation = cmd!(r, "glBlendEquationi", (GLuint, GLenum));
    let mask = cmd!(r, "glColorMaski", (GLuint, GLboolean, GLboolean, GLboolean, GLboolean));
    let enabled = cmd!(r, "glIsEnabledi", (GLenum, GLuint) -> GLboolean);
    let [_, alone] = second_picture(r);
    r.complete()?;
    unsafe { buffers(2, [GL_COLOR_ATTACHMENT0, SECOND].as_ptr()) };
    r.clear([0.2; 4]);
    let prog = r.program(
        "#version 300 es\nin vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }",
        "#version 300 es\nprecision highp float; layout(location = 0) out vec4 a; layout(location = 1) out vec4 b;
void main() { a = b = vec4(0.4); }",
    )?;
    let states = unsafe {
        enable(GL_BLEND, 0);
        enable(GL_BLEND, 1);
        disable(GL_BLEND, 1);
        equation(0, GL_FUNC_ADD);
        blend(0, ONE, ONE);
        mask(1, 0, 1, 0, 0);
        [enabled(GL_BLEND, 0), enabled(GL_BLEND, 1)]
    };
    so(states == [1, 0], || format!("blending is {states:?}, not [1, 0]"))?;
    r.draw(prog);
    let [first, second] = both(r, alone);
    same(first, [153; 4])?;
    same(second, [51, 102, 51, 51])
}

/// A pixel of the framebuffer that is bound, as floats.
fn exact_pixel(r: &Rig) -> [f32; 4] {
    let mut p = [-77.0f32; 4];
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, GL_RGBA, GL_FLOAT, p.as_mut_ptr().cast()) };
    p
}

fn floats(r: &Rig, formats: &[GLenum]) -> Outcome {
    for &format in formats {
        r.framebuffer(0);
        r.renderbuffer(GL_COLOR_ATTACHMENT0, format);
        r.complete()?;
        let want = [2.5, -1.0, 1000.0, 0.25];
        r.paint(want, 0.0)?;
        let got = exact_pixel(r);
        so(got == want, || format!("format 0x{format:x} has {got:?}, not {want:?}"))?;
    }
    Ok(())
}

fn blended_floats(r: &Rig) -> Outcome {
    r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, 0x8814); // GL_RGBA32F
    r.complete()?;
    r.clear([1.5, 2.0, -3.0, 0.5]);
    unsafe {
        (r.gl.enable)(GL_BLEND);
        (r.gl.blend_func_separate)(ONE, ONE, ONE, ONE);
    }
    r.paint([2.5, 0.25, 1.0, 1.0], 0.0)?;
    let (got, want) = (exact_pixel(r), [4.0, 2.25, -2.0, 1.5]);
    so(got == want, || format!("the sum is {got:?}, not {want:?}"))
}

fn negative_colors(r: &Rig) -> Outcome {
    r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, 0x8F97); // GL_RGBA8_SNORM
    r.complete()?;
    r.paint([-1.0, 0.5, -0.25, 1.0], 0.0)?;
    let mut got = [77i8; 4];
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, GL_RGBA, GL_BYTE, got.as_mut_ptr().cast()) };
    let want = [-127i8, 64, -32, 127];
    so(got.iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1), || format!("the pixel is {got:?}, not {want:?}"))
}

fn srgb_or_not(r: &Rig) -> Outcome {
    let switch = 0x8DB9;
    r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, GL_SRGB8_ALPHA8);
    r.complete()?;
    r.paint([0.5, 1.0, 0.0, 0.5], 0.0)?;
    same(r.pixel(8, 8), [188, 255, 0, 128])?;
    unsafe { (r.gl.disable)(switch) };
    r.paint([0.5, 1.0, 0.0, 0.5], 0.0)?;
    same(r.pixel(8, 8), [128, 255, 0, 128])
}

fn smaller_and_larger(r: &Rig) -> Outcome {
    unsafe {
        (r.gl.enable)(GL_BLEND);
        // The factors play no role.
        (r.gl.blend_func_separate)(GL_ZERO, GL_ZERO, GL_ZERO, GL_ZERO);
    }
    for (equation, want) in [(GL_MIN, [51, 102, 102, 255]), (GL_MAX, [102, 204, 153, 255])] {
        r.canvas();
        r.clear([0.2, 0.8, 0.4, 1.0]);
        unsafe { (r.gl.blend_equation_separate)(equation, equation) };
        r.paint([0.4, 0.4, 0.6, 1.0], 0.0)?;
        same(r.pixel(8, 8), want)?;
    }
    Ok(())
}

/// The second color says how much of the picture stays.
fn two_sources(r: &Rig) -> Outcome {
    let body = "gl_FragColor = vec4(0.1, 0.0, 0.2, 0.0); gl_SecondaryFragColorEXT = vec4(0.5, 0.25, 0.0, 1.0);";
    let prog = r.filling(100, &r.on(), "", body)?;
    r.clear([0.4, 0.8, 1.0, 1.0]);
    unsafe {
        (r.gl.enable)(GL_BLEND);
        (r.gl.blend_func_separate)(ONE, GL_SRC1_COLOR_EXT, ONE, GL_SRC1_ALPHA_EXT);
    }
    r.draw(prog);
    same(r.pixel(8, 8), [77, 51, 51, 255])
}

fn multiplied(r: &Rig, coherent: bool) -> Outcome {
    let (multiply, coherence) = (0x9294, 0x9285);
    let declare = "layout(blend_support_multiply) out;";
    let prog = r.filling(
        300,
        "#extension GL_KHR_blend_equation_advanced : require\n",
        declare,
        "color = vec4(0.5, 0.8, 1.0, 1.0);",
    )?;
    let equation = core!(r, "glBlendEquation", (GLenum));
    r.clear([1.0, 0.5, 0.4, 1.0]);
    unsafe {
        (r.gl.enable)(GL_BLEND);
        equation(multiply);
    }
    if coherent {
        unsafe { (r.gl.enable)(coherence) };
    } else {
        // Without coherence two layers only add up with a barrier between them.
        let barrier = cmd!(r, "glBlendBarrier", ());
        if r.offers("GL_KHR_blend_equation_advanced_coherent") {
            unsafe { (r.gl.disable)(coherence) };
        }
        r.draw(prog);
        unsafe { barrier() };
        r.draw(prog);
        return same(r.pixel(8, 8), [64, 82, 102, 255]);
    }
    // Two layers in one draw.
    let twice = [
        STRIP[0], STRIP[1], STRIP[2], STRIP[3], STRIP[4], STRIP[5], STRIP[4], STRIP[5], STRIP[2], STRIP[3], STRIP[6],
        STRIP[7],
    ];
    r.buffer(GL_ARRAY_BUFFER, &[twice, twice].concat());
    unsafe {
        (r.gl.use_program)(prog);
        (r.gl.enable_vertex_attrib_array)(0);
        (r.gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, std::ptr::null());
        (r.gl.draw_arrays)(GL_TRIANGLES, 0, 12);
    }
    same(r.pixel(8, 8), [64, 82, 102, 255])
}

/// Each layer halves what lies below it and adds some blue.
fn fetched(r: &Rig, coherent: bool) -> Outcome {
    let declare = if coherent { "" } else { "layout(noncoherent) mediump vec4 gl_LastFragData[gl_MaxDrawBuffers];" };
    let prog = match r.filling(100, &r.on(), declare, "color = gl_LastFragData[0] * 0.5 + vec4(0.0, 0.0, 0.5, 0.5);") {
        Ok(prog) => prog,
        Err(e) if r.es < 30 => return Err(e),
        // A driver may only know it in the words of OpenGL ES 3.0.
        Err(_) => {
            let layout = if coherent { "location = 0" } else { "noncoherent, location = 0" };
            r.program(
                "#version 300 es\nin vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }",
                &format!(
                    "#version 300 es\n{}precision highp float; layout({layout}) inout vec4 color;
void main() {{ color = color * 0.5 + vec4(0.0, 0.0, 0.5, 0.5); }}",
                    r.on()
                ),
            )?
        }
    };
    r.clear([0.8, 0.4, 0.0, 1.0]);
    for _ in 0..2 {
        if !coherent {
            let barrier = cmd!(r, "glFramebufferFetchBarrier", ());
            unsafe { barrier() };
        }
        r.draw(prog);
    }
    same(r.pixel(8, 8), [51, 26, 191, 255])
}

/// One program leaves numbers with the pixel, and the next one makes a color of them.
fn pixel_storage(r: &Rig) -> Outcome {
    let storage = 0x8F64;
    let data = "Data { layout(rgba8) highp vec4 first; layout(r32f) highp float second; } data;";
    let program = |fs: &str| {
        r.program(
            "#version 300 es\nin vec2 aPos; void main() { gl_Position = vec4(aPos, 0.0, 1.0); }",
            &format!("#version 300 es\n{}precision highp float; {fs}", r.on()),
        )
    };
    let write = program(&format!(
        "__pixel_local_outEXT {data} void main() {{ data.first = vec4(0.2, 0.4, 0.6, 0.5); data.second = 2.0; }}"
    ))?;
    let read = program(&format!(
        "__pixel_local_inEXT {data} layout(location = 0) out vec4 color; void main() {{ color = data.first.bgra * data.second * 0.5; }}"
    ))?;
    r.canvas();
    unsafe { (r.gl.enable)(storage) };
    r.draw(write);
    r.draw(read);
    unsafe { (r.gl.disable)(storage) };
    same(r.pixel(8, 8), [153, 102, 51, 128])
}

/// Draws green up to the middle of a column of pixels, which is half covered then.
fn to_the_middle(r: &Rig, outputs: &str, body: &str) -> Outcome {
    let prog = r.program(
        "#version 300 es\nin vec2 aPos; void main() { gl_Position = vec4(aPos.x * 0.53125 - 0.46875, aPos.y, 0.0, 1.0); }",
        &format!("#version 300 es\nprecision highp float; {outputs} void main() {{ {body} }}"),
    );
    let prog = match prog {
        Ok(prog) => prog,
        Err(e) if r.es >= 30 => return Err(e),
        Err(_) => r.program(
            "#version 100\nattribute vec2 aPos; void main() { gl_Position = vec4(aPos.x * 0.53125 - 0.46875, aPos.y, 0.0, 1.0); }",
            "#version 100\nprecision mediump float; void main() { gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0); }",
        )?,
    };
    r.draw(prog);
    Ok(())
}

/// The texture that is bound has a smooth edge.
fn has_smooth_edge(r: &Rig) -> Outcome {
    same(r.texel(3.5 / 16.0, 0.5)?, GREEN).map_err(|e| format!("where it is filled, {e}"))?;
    same(r.texel(12.5 / 16.0, 0.5)?, BLACK)?;
    let edge = r.texel(8.5 / 16.0, 0.5)?;
    so((60..=195).contains(&edge[1]), || format!("the edge shows {edge:?}, which has no samples"))
}

fn smooth_edge(r: &Rig) -> Outcome {
    let attach = cmd!(r, "glFramebufferTexture2DMultisample", (GLenum, GLenum, GLenum, GLuint, GLint, GLsizei));
    let t = r.texture::<u8>(SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, &[]);
    r.framebuffer(0);
    unsafe { attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, 4) };
    r.complete()?;
    r.clear([0.0; 4]);
    to_the_middle(r, "layout(location = 0) out vec4 a;", "a = vec4(0.0, 1.0, 0.0, 1.0);")?;
    has_smooth_edge(r)
}

fn smooth_edge_in_the_second(r: &Rig) -> Outcome {
    type Attach = unsafe extern "system" fn(GLenum, GLenum, GLenum, GLuint, GLint, GLsizei);
    let p = (r.ctx.load)(c"glFramebufferTexture2DMultisampleEXT");
    so(!p.is_null(), || "glFramebufferTexture2DMultisampleEXT is missing".into())?;
    let attach: Attach = unsafe { std::mem::transmute(p) };
    let buffers = core!(r, "glDrawBuffers", (GLsizei, *const GLenum));
    let first = r.texture::<u8>(SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, &[]);
    let second = r.texture::<u8>(SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, &[]);
    r.framebuffer(0);
    unsafe {
        attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, first, 0, 4);
        attach(GL_FRAMEBUFFER, SECOND, GL_TEXTURE_2D, second, 0, 4);
    }
    r.complete()?;
    unsafe { buffers(2, [GL_COLOR_ATTACHMENT0, SECOND].as_ptr()) };
    r.clear([0.0; 4]);
    let outputs = "layout(location = 0) out vec4 a; layout(location = 1) out vec4 b;";
    to_the_middle(r, outputs, "a = vec4(1.0, 0.0, 0.0, 1.0); b = vec4(0.0, 1.0, 0.0, 1.0);")?;
    has_smooth_edge(r)?;
    unsafe { (r.gl.bind_texture)(GL_TEXTURE_2D, first) };
    same(r.texel(3.5 / 16.0, 0.5)?, RED).map_err(|e| format!("in the first one, {e}"))
}

fn samples_in_a_layer(r: &Rig) -> Outcome {
    let store = cmd!(r, "glTexStorage3DMultisample", (GLenum, GLsizei, GLenum, i32, i32, i32, GLboolean));
    let attach = core!(r, "glFramebufferTextureLayer", (GLenum, GLenum, GLuint, GLint, GLint));
    let target = 0x9102;
    let mut t = 0;
    unsafe {
        (r.gl.gen_textures)(1, &mut t);
        (r.gl.bind_texture)(target, t);
        store(target, 4, GL_RGBA8, SIZE, SIZE, 2, 1);
    }
    for (layer, color) in [RED_F, GREEN_F].into_iter().enumerate() {
        r.framebuffer(0);
        unsafe { attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, layer as GLint) };
        r.complete()?;
        r.clear(color);
    }
    let body = "color = texelFetch(s, ivec3(4, 4, 1), 3);";
    same(r.shown(r.filling(310, &r.on(), "uniform highp sampler2DMSArray s;", body)?), GREEN)
}

/// A picture with four samples for each pixel, which is drawn and then resolved.
fn with_samples(r: &Rig, prog: GLuint) -> Result<[u8; 4], String> {
    let store = core!(r, "glRenderbufferStorageMultisample", (GLenum, GLsizei, GLenum, GLsizei, GLsizei));
    let blit = core!(r, "glBlitFramebuffer", (i32, i32, i32, i32, i32, i32, i32, i32, GLbitfield, GLenum));
    let fbo = r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, GL_RGBA8);
    unsafe { store(GL_RENDERBUFFER, 4, GL_RGBA8, SIZE, SIZE) };
    r.complete()?;
    r.clear([0.0; 4]);
    r.draw(prog);
    unsafe {
        (r.gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, r.fbo);
        (r.gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
        blit(0, 0, SIZE, SIZE, 0, 0, SIZE, SIZE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        (r.gl.bind_framebuffer)(GL_FRAMEBUFFER, r.fbo);
    }
    Ok(r.pixel(8, 8))
}

/// With a call for each sample, every call only covers its own one.
fn one_call_for_each_sample(r: &Rig) -> Outcome {
    let least = cmd!(r, "glMinSampleShading", (GLfloat));
    let body = "highp int covered = gl_SampleMaskIn[0];
color = covered != 0 && (covered & (covered - 1)) == 0 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);";
    let prog = r.filling(300, "#extension GL_OES_sample_variables : require\n", "", body)?;
    same(with_samples(r, prog)?, RED)?;
    unsafe {
        (r.gl.enable)(0x8C36); // GL_SAMPLE_SHADING_OES
        least(1.0);
    }
    same(with_samples(r, prog)?, GREEN)
}

/// Only one of the four samples is green.
fn number_of_a_sample(r: &Rig) -> Outcome {
    let body = "color = gl_SampleID == 2 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(0.0);";
    same(with_samples(r, r.filling(300, &r.on(), "", body)?)?, [0, 64, 0, 64])
}

/// A quarter of a pixel to the right, `uv` is that much larger.
fn between_samples(r: &Rig) -> Outcome {
    let step = "vec2 d = (interpolateAtOffset(uv, vec2(0.25, 0.0)) - interpolateAtOffset(uv, vec2(0.0))) * 16.0;";
    r.proof(300, "", step, "abs(d.x - 0.25) < 0.02 && abs(d.y) < 0.02")
}

fn read_blue_first(r: &Rig) -> Outcome {
    r.clear([0.2, 0.4, 0.6, 1.0]);
    let mut p = [77u8; 4];
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, 0x80E1, GL_UNSIGNED_BYTE, p.as_mut_ptr().cast()) };
    same(p, [153, 102, 51, 255])
}

/// Into the middle of nine pixels.
fn read_into_a_part(r: &Rig) -> Outcome {
    r.clear(GREEN_F);
    for (what, value) in [(0x0D02, 3), (0x0D03, 1), (0x0D04, 1)] {
        unsafe { (r.gl.pixel_storei)(what, value) };
    }
    let mut p = [RED; 9];
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p.as_mut_ptr().cast()) };
    let mut want = [RED; 9];
    want[4] = GREEN;
    so(p == want, || format!("the nine pixels are {p:?}"))
}

fn read_upside_down(r: &Rig) -> Outcome {
    r.clear(GREEN_F);
    unsafe {
        (r.gl.enable)(GL_SCISSOR_TEST);
        (r.gl.scissor)(0, 0, SIZE, 1);
    }
    r.clear(RED_F);
    let mut p = [BLACK; SIZE as usize];
    unsafe {
        (r.gl.pixel_storei)(0x93A4, 1);
        (r.gl.read_pixels)(8, 0, 1, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, p.as_mut_ptr().cast());
    }
    same(p[0], GREEN)?;
    same(p[SIZE as usize - 1], RED)
}

fn read_the_second(r: &Rig) -> Outcome {
    let choose = cmd!(r, "glReadBuffer", (GLenum));
    let [_, alone] = second_picture(r);
    unsafe { (r.gl.bind_framebuffer)(GL_FRAMEBUFFER, alone) };
    r.clear(GREEN_F);
    unsafe { (r.gl.bind_framebuffer)(GL_FRAMEBUFFER, r.fbo) };
    same(r.pixel(8, 8), BLACK)?;
    unsafe { choose(SECOND) };
    same(r.pixel(8, 8), GREEN)
}

/// A picture with a depth of 0.75, or with a stencil of 0xA5, or both.
fn filled_depth(r: &Rig, format: GLenum) -> Outcome {
    r.canvas();
    let stencil = format != GL_DEPTH_COMPONENT16;
    let rb =
        r.renderbuffer(if format == GL_STENCIL_INDEX8 { GL_STENCIL_ATTACHMENT } else { GL_DEPTH_ATTACHMENT }, format);
    if format == DEPTH24_STENCIL8 {
        unsafe { (r.gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb) };
    }
    r.complete()?;
    r.gl.clear_depth_val(0.75);
    unsafe {
        (r.gl.clear_stencil)(0xA5);
        (r.gl.clear)(GL_DEPTH_BUFFER_BIT | if stencil { GL_STENCIL_BUFFER_BIT } else { 0 });
    }
    Ok(())
}

fn read_depth(r: &Rig) -> Outcome {
    filled_depth(r, GL_DEPTH_COMPONENT16)?;
    let mut depth = [77u16; 2];
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, depth.as_mut_ptr().cast()) };
    so(depth[0].abs_diff(49151) <= 1, || format!("the depth is {}, not 49151", depth[0]))
}

fn read_stencil(r: &Rig) -> Outcome {
    filled_depth(r, GL_STENCIL_INDEX8)?;
    let mut stencil = [77u8; 4];
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, 0x1901, GL_UNSIGNED_BYTE, stencil.as_mut_ptr().cast()) };
    so(stencil[0] == 0xA5, || format!("the stencil is {}, not 165", stencil[0]))
}

fn read_both(r: &Rig) -> Outcome {
    filled_depth(r, DEPTH24_STENCIL8)?;
    let mut both = 77u32;
    unsafe { (r.gl.read_pixels)(8, 8, 1, 1, 0x84F9, 0x84FA, (&raw mut both).cast()) };
    let (depth, stencil) = (both >> 8, both & 0xFF);
    so(depth.abs_diff(0xBF_FFFF) <= 1 && stencil == 0xA5, || format!("depth 0x{depth:x} and stencil 0x{stencil:x}"))
}

/// Draws into the upper half of clip space at some depth.
fn upper_half(r: &Rig, z: f32) -> Outcome {
    let prog = r.program(
        &format!("#version 100\nattribute vec2 aPos; void main() {{ gl_Position = vec4(aPos.x, aPos.y * 0.5 + 0.5, {z:?}, 1.0); }}"),
        "#version 100\nprecision mediump float; void main() { gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0); }",
    )?;
    r.draw(prog);
    Ok(())
}

/// Y goes down, and depths below 0 lie outside.
fn other_clip_space(r: &Rig) -> Outcome {
    let control = cmd!(r, "glClipControl", (GLenum, GLenum));
    let (upper_left, zero_to_one) = (0x8CA2, 0x935F);
    upper_half(r, -0.5)?;
    same(r.pixel(8, 12), GREEN)?;
    r.canvas();
    unsafe { control(upper_left, zero_to_one) };
    upper_half(r, 0.5)?;
    same(r.pixel(8, 4), GREEN)?;
    same(r.pixel(8, 12), BLACK)?;
    r.canvas();
    upper_half(r, -0.5)?;
    same(r.pixel(8, 4), BLACK)
}

fn beyond_the_far_plane(r: &Rig) -> Outcome {
    r.paint(RED_F, 1.5)?;
    same(r.pixel(8, 8), BLACK)?;
    unsafe { (r.gl.enable)(0x864F) };
    r.paint(GREEN_F, 1.5)?;
    same(r.pixel(8, 8), GREEN)
}

/// An offset that is large enough to come to the front, but has a limit.
fn limited_offset(r: &Rig) -> Outcome {
    let offset = cmd!(r, "glPolygonOffsetClamp", (GLfloat, GLfloat, GLfloat));
    for (limit, want) in [(0.0, GREEN), (-0.001, RED)] {
        r.canvas();
        r.renderbuffer(GL_DEPTH_ATTACHMENT, GL_DEPTH_COMPONENT16);
        r.complete()?;
        unsafe {
            (r.gl.clear)(GL_DEPTH_BUFFER_BIT);
            (r.gl.enable)(GL_DEPTH_TEST);
            (r.gl.disable)(GL_POLYGON_OFFSET_FILL);
        }
        r.paint(RED_F, 0.0)?;
        unsafe {
            (r.gl.enable)(GL_POLYGON_OFFSET_FILL);
            offset(0.0, -10_000.0, limit);
        }
        // The depth is larger by 0.05, and the offset makes it smaller by about 0.15.
        r.paint(GREEN_F, 0.1)?;
        same(r.pixel(8, 8), want)?;
    }
    Ok(())
}

fn flipped(r: &Rig) -> Outcome {
    let parameter = cmd!(r, "glFramebufferParameteri", (GLenum, GLenum, GLint));
    let flip = 0x8BBB;
    r.canvas();
    unsafe { parameter(GL_FRAMEBUFFER, flip, 1) };
    upper_half(r, 0.0)?;
    same(r.pixel(8, 12), GREEN)?;
    unsafe { parameter(GL_FRAMEBUFFER, flip, 0) };
    same(r.pixel(8, 4), GREEN)?;
    same(r.pixel(8, 12), BLACK)
}

fn swallowed(r: &Rig) -> Outcome {
    let hole = 0x83FC;
    unsafe { (r.gl.enable)(hole) };
    r.paint(RED_F, 0.0)?;
    unsafe { (r.gl.disable)(hole) };
    same(r.pixel(8, 8), BLACK)?;
    r.paint(GREEN_F, 0.0)?;
    same(r.pixel(8, 8), GREEN)
}
