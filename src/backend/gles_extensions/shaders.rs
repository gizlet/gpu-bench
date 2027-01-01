//! Extensions that are about what shaders can say.

use super::*;

pub(super) const CHECKS: &[Check] = &[
    ("GL_OES_standard_derivatives", 20, derivatives),
    ("GL_EXT_shader_texture_lod", 20, chosen_level),
    ("GL_EXT_frag_depth", 20, own_depth),
    ("GL_EXT_shadow_samplers", 20, compared_depth),
    ("GL_EXT_conservative_depth", 30, larger_depth),
    ("GL_EXT_shader_integer_mix", 30, mixed_integers),
    ("GL_EXT_shader_implicit_conversions", 31, conversions),
    ("GL_EXT_gpu_shader5", 31, shader5),
    ("GL_OES_gpu_shader5", 31, shader5),
    ("GL_EXT_shader_io_blocks", 31, blocks),
    ("GL_OES_shader_io_blocks", 31, blocks),
    ("GL_MESA_shader_integer_functions", 30, integer_functions),
    ("GL_NV_shader_noperspective_interpolation", 30, without_perspective),
    ("GL_NV_image_formats", 31, two_channel_image),
    ("GL_OES_shader_image_atomic", 31, counted_in_an_image),
    ("GL_EXT_shader_clock", 31, |r| clock(r, "clock2x32EXT")),
    ("GL_EXT_shader_realtime_clock", 31, |r| clock(r, "clockRealtime2x32EXT")),
];

fn derivatives(r: &Rig) -> Outcome {
    let before = "vec2 p = gl_FragCoord.xy * vec2(1.0, 3.0);";
    r.proof(
        100,
        "",
        before,
        "abs(dFdx(p.x) - 1.0) < 0.01 && abs(dFdy(p.y) - 3.0) < 0.01 && abs(fwidth(p.x + p.y) - 4.0) < 0.01",
    )
}

/// A level of the texture that the size of the picture would not choose.
fn chosen_level(r: &Rig) -> Outcome {
    r.bare(GL_TEXTURE_2D);
    for (level, color) in [RED, BLUE, GREEN, RED, RED].into_iter().enumerate() {
        let (side, rgba) = (SIZE >> level, GL_RGBA);
        let (data, kind) = (vec![color; (side * side) as usize], GL_UNSIGNED_BYTE);
        let (level, data) = (level as GLint, data.as_ptr().cast());
        unsafe { (r.gl.tex_image_2d)(GL_TEXTURE_2D, level, rgba as GLint, side, side, 0, rgba, kind, data) };
    }
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    let declare = "uniform highp sampler2D s;";
    let by_number = r.filling(100, &r.on(), declare, "color = texture2DLodEXT(s, uv, 2.0);")?;
    same(r.shown(by_number), GREEN)?;
    let body = "color = texture2DGradEXT(s, uv, vec2(0.125, 0.0), vec2(0.0, 0.125));";
    same(r.shown(r.filling(100, &r.on(), declare, body)?), BLUE)
}

/// Gives the picture a depth buffer.
fn with_depth(r: &Rig) -> Outcome {
    r.canvas();
    r.renderbuffer(GL_DEPTH_ATTACHMENT, GL_DEPTH_COMPONENT16);
    unsafe {
        (r.gl.clear)(GL_DEPTH_BUFFER_BIT);
        (r.gl.enable)(GL_DEPTH_TEST);
    }
    r.complete()
}

/// Lies at 0.5 and says 0.25, so that nothing at 0.4 covers it.
fn own_depth(r: &Rig) -> Outcome {
    with_depth(r)?;
    r.draw(r.filling(100, &r.on(), "", "color = vec4(0.0, 1.0, 0.0, 1.0); gl_FragDepthEXT = 0.25;")?);
    r.paint(RED_F, -0.2)?;
    same(r.pixel(8, 8), GREEN)
}

/// Lies at 0.5 and says 0.75, so that something at 0.6 covers it.
fn larger_depth(r: &Rig) -> Outcome {
    with_depth(r)?;
    let declare = "layout(depth_greater) out highp float gl_FragDepth;";
    let body = "color = vec4(1.0, 0.0, 0.0, 1.0); gl_FragDepth = gl_FragCoord.z + 0.25;";
    r.draw(r.filling(300, &r.on(), declare, body)?);
    same(r.pixel(8, 8), RED)?;
    r.paint(GREEN_F, 0.2)?;
    same(r.pixel(8, 8), GREEN)
}

fn compared_depth(r: &Rig) -> Outcome {
    let (mode, function, reference) = (0x884C, 0x884D, 0x884E);
    r.texture(1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, &[0x8000u16, 0]);
    r.parameter(GL_TEXTURE_2D, mode, reference);
    r.parameter(GL_TEXTURE_2D, function, GL_LEQUAL);
    let body = "color = vec4(shadow2DEXT(s, vec3(uv, 0.6)), shadow2DEXT(s, vec3(uv, 0.4)), 0.0, 1.0);";
    same(r.shown(r.filling(100, &r.on(), "uniform mediump sampler2DShadow s;", body)?), GREEN)
}

fn mixed_integers(r: &Rig) -> Outcome {
    r.proof(300, "", "", "mix(ivec2(1, 2), ivec2(3, 4), bvec2(true, false)) == ivec2(3, 2)")
}

fn conversions(r: &Rig) -> Outcome {
    let before = "int i = 2; float f = 3; uint u = uint(5); f = f * i + u;";
    r.proof(310, "", before, "f == 11.0")
}

/// One rounding less for a sum of products, an array of textures that a
/// uniform chooses from, and a neighbour that a uniform points to.
fn shader5(r: &Rig) -> Outcome {
    let first = r.texture(1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[RED]);
    let second =
        r.texture(4, 4, GL_RGBA, GL_UNSIGNED_BYTE, &std::array::from_fn::<_, 16, _>(|i| [i as u8 * 10, 0, 0, 255]));
    unsafe {
        (r.gl.active_texture)(GL_TEXTURE0 + 1);
        (r.gl.bind_texture)(GL_TEXTURE_2D, second);
        (r.gl.active_texture)(GL_TEXTURE0);
        (r.gl.bind_texture)(GL_TEXTURE_2D, first);
    }
    let declare = "uniform highp sampler2D s[2]; uniform int which;";
    // The four texels around the middle, moved by one to the right and up.
    let body = "precise float f = fma(2.0, 3.0, 4.0);
vec4 near = textureGatherOffset(s[which], vec2(0.5), ivec2(which, which)) * 255.0;
color = f == 10.0 && all(lessThan(abs(near - vec4(140.0, 150.0, 110.0, 100.0)), vec4(0.5)))
    ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);";
    let prog = r.filling(310, &r.on(), declare, body)?;
    unsafe {
        (r.gl.use_program)(prog);
        (r.gl.uniform1i)(r.gl.uloc(prog, c"s[0]"), 0);
        (r.gl.uniform1i)(r.gl.uloc(prog, c"s[1]"), 1);
        (r.gl.uniform1i)(r.gl.uloc(prog, c"which"), 1);
    }
    same(r.shown(prog), GREEN)
}

fn blocks(r: &Rig) -> Outcome {
    let on = r.on();
    let prog = r.program(
        &format!(
            "#version 310 es\n{on}in vec2 aPos; out Block {{ vec2 place; flat int number; }} o;
void main() {{ o.place = aPos; o.number = 42; gl_Position = vec4(aPos, 0.0, 1.0); }}"
        ),
        &format!(
            "#version 310 es\n{on}precision highp float; precision highp int; in Block {{ vec2 place; flat int number; }} i;
layout(location = 0) out vec4 color;
void main() {{ color = i.number == 42 && abs(i.place.x * 8.0 + 8.0 - gl_FragCoord.x) < 0.1 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }}"
        ),
    )?;
    same(r.shown(prog), GREEN)
}

fn integer_functions(r: &Rig) -> Outcome {
    let before = "uint high, low, carry; umulExtended(0x80000000u, 6u, high, low); uint sum = uaddCarry(0xFFFFFFFFu, 2u, carry);";
    let right = "bitCount(uint(uv.x * 0.0) + 0xF7u) == 7 && findMSB(300) == 8 && findLSB(40) == 3
&& bitfieldReverse(1u) == 0x80000000u && bitfieldExtract(0xABCDu, 4, 8) == 0xBCu && high == 3u && low == 0u && sum == 1u && carry == 1u";
    r.proof(300, "", before, right)
}

/// The right edge is three times as far away as the left one.
fn without_perspective(r: &Rig) -> Outcome {
    let on = r.on();
    let prog = r.program(
        &format!(
            "#version 300 es\n{on}in vec2 aPos; noperspective out highp float flat_x; out highp float deep_x;
void main() {{ flat_x = deep_x = aPos.x * 0.5 + 0.5; float w = aPos.x + 2.0; gl_Position = vec4(aPos * w, 0.0, w); }}"
        ),
        &format!(
            "#version 300 es\n{on}precision highp float; noperspective in highp float flat_x; in highp float deep_x; out vec4 color;
void main() {{ color = abs(flat_x - gl_FragCoord.x / 16.0) < 0.02 && flat_x - deep_x > 0.1 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }}"
        ),
    )?;
    same(r.shown(prog), GREEN)
}

/// A texture that a compute shader can write, in one unit of both kinds.
fn image(r: &Rig, format: GLenum) -> Outcome {
    let store = r.gl.tex_storage_2d.ok_or("glTexStorage2D is missing")?;
    let bind = r.gl.bind_image_texture.ok_or("glBindImageTexture is missing")?;
    let t = r.bare(GL_TEXTURE_2D);
    unsafe {
        store(GL_TEXTURE_2D, 1, format, 1, 1);
        bind(0, t, 0, 0, 0, 0x88BA, format); // GL_READ_WRITE
    }
    Ok(())
}

fn compute(r: &Rig, declare: &str, body: &str) -> Outcome {
    let dispatch = r.gl.dispatch_compute.ok_or("glDispatchCompute is missing")?;
    let barrier = r.gl.memory_barrier.ok_or("glMemoryBarrier is missing")?;
    let prog = r.gl.compile_compute_program(&format!(
        "#version 310 es\n{}layout(local_size_x = 4) in;\n{declare}\nvoid main() {{ {body} }}",
        r.on()
    ))?;
    unsafe {
        (r.gl.use_program)(prog);
        dispatch(1, 1, 1);
        barrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    Ok(())
}

fn two_channel_image(r: &Rig) -> Outcome {
    image(r, GL_RG8)?;
    compute(
        r,
        "layout(rg8, binding = 0) writeonly uniform highp image2D i;",
        "imageStore(i, ivec2(0), vec4(0.4, 0.8, 0.0, 0.0));",
    )?;
    same(r.texel(0.5, 0.5)?, [102, 204, 0, 255])
}

/// Four calls add 1, 2, 3 and 4.
fn counted_in_an_image(r: &Rig) -> Outcome {
    image(r, GL_R32UI)?;
    unsafe {
        let data = [1000u32];
        (r.gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 1, 1, 0x8D94, GL_UNSIGNED_INT, data.as_ptr().cast());
    }
    compute(
        r,
        "layout(r32ui, binding = 0) coherent uniform highp uimage2D i;",
        "imageAtomicAdd(i, ivec2(0), gl_LocalInvocationIndex + 1u);",
    )?;
    let body = "color = texture(s, uv).r == 1010u ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);";
    same(r.shown(r.filling(310, "", "uniform highp usampler2D s;", body)?), GREEN)
}

/// It runs on while the shader works.
fn clock(r: &Rig, now: &str) -> Outcome {
    let before = format!(
        "highp uvec2 a = {now}(); highp float x = uv.x; for (int i = 0; i < 200; i++) x = fract(x * 1.37 + 0.11); highp uvec2 b = {now}();"
    );
    r.proof(310, "", &before, "x >= 0.0 && a != uvec2(0u) && (b.y > a.y || (b.y == a.y && b.x >= a.x))")
}
