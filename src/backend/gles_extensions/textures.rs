//! Extensions that are about textures: formats, compression, how they are read and filled.

use super::*;
use crate::backend::blocks::{self, half};

pub(super) const CHECKS: &[Check] = &[
    ("GL_OES_texture_npot", 20, odd_sizes),
    ("GL_OES_texture_3D", 20, volume),
    ("GL_OES_texture_float", 20, |r| floats(r, GL_FLOAT)),
    ("GL_OES_texture_half_float", 20, |r| floats(r, HALF_FLOAT_OES)),
    ("GL_OES_texture_float_linear", 20, |r| between_floats(r, GL_FLOAT)),
    ("GL_OES_texture_half_float_linear", 20, |r| between_floats(r, HALF_FLOAT_OES)),
    ("GL_OES_depth_texture", 20, depth),
    ("GL_OES_depth_texture_cube_map", 20, depth_of_a_cube),
    ("GL_OES_texture_stencil8", 31, stencil),
    ("GL_OES_required_internalformat", 20, sizes_by_name),
    ("GL_EXT_texture_format_BGRA8888", 20, blue_first),
    ("GL_MESA_bgra", 20, blue_first_in_rgb),
    ("GL_EXT_texture_type_2_10_10_10_REV", 20, ten_bits),
    ("GL_EXT_texture_rg", 20, one_and_two_channels),
    ("GL_EXT_texture_norm16", 30, sixteen_bits),
    ("GL_EXT_sRGB", 20, srgb),
    ("GL_EXT_texture_sRGB_R8", 30, |r| srgb_channels(r, 0x8FBD, GL_RED, [128, 0, 0, 255])),
    ("GL_EXT_texture_sRGB_RG8", 30, |r| srgb_channels(r, 0x8FBE, GL_RG, [128, 128, 0, 255])),
    ("GL_EXT_texture_sRGB_decode", 20, srgb_undecoded),
    ("GL_NV_generate_mipmap_sRGB", 20, srgb_levels),
    ("GL_EXT_texture_filter_anisotropic", 20, anisotropic),
    ("GL_EXT_texture_border_clamp", 20, border),
    ("GL_OES_texture_border_clamp", 20, border),
    ("GL_EXT_texture_mirror_clamp_to_edge", 20, mirrored_once),
    ("GL_APPLE_texture_max_level", 20, last_level),
    ("GL_EXT_texture_storage", 20, storage),
    ("GL_EXT_texture_storage_compression", 30, storage_without_compression),
    ("GL_EXT_texture_view", 31, view),
    ("GL_OES_texture_view", 31, view),
    ("GL_EXT_texture_buffer", 31, texels_in_a_buffer),
    ("GL_OES_texture_buffer", 31, texels_in_a_buffer),
    ("GL_EXT_copy_image", 30, copy),
    ("GL_OES_copy_image", 30, copy),
    ("GL_EXT_clear_texture", 31, clear),
    ("GL_EXT_unpack_subimage", 20, part_of_an_image),
    ("GL_NV_pixel_buffer_object", 20, pixels_in_a_buffer),
    ("GL_MESA_sampler_objects", 20, samplers),
    ("GL_OES_compressed_ETC1_RGB8_texture", 20, etc1),
    ("GL_EXT_compressed_ETC1_RGB8_sub_texture", 20, etc1_in_parts),
    ("GL_EXT_texture_compression_dxt1", 20, |r| halves(r, 0x83F0, &blocks::BC1, RED, GREEN)),
    ("GL_ANGLE_texture_compression_dxt3", 20, |r| halves(r, 0x83F2, &blocks::bc2(), RED, [0, 255, 0, 136])),
    ("GL_ANGLE_texture_compression_dxt5", 20, |r| halves(r, 0x83F3, &blocks::bc3(), RED, [0, 255, 0, 0])),
    ("GL_EXT_texture_compression_s3tc", 20, s3tc),
    ("GL_EXT_texture_compression_s3tc_srgb", 20, s3tc_srgb),
    ("GL_EXT_texture_compression_rgtc", 30, rgtc),
    ("GL_EXT_texture_compression_bptc", 30, bptc),
    ("GL_KHR_texture_compression_astc_ldr", 20, astc),
    ("GL_KHR_texture_compression_astc_hdr", 20, astc_with_range),
    ("GL_KHR_texture_compression_astc_sliced_3d", 30, astc_slices),
    ("GL_EXT_texture_compression_astc_decode_mode", 30, astc_precision),
];

const HALF_FLOAT_OES: GLenum = 0x8D61;
const GL_BGR_EXT: GLenum = 0x80E0;
const GL_BGRA_EXT: GLenum = 0x80E1;
const GL_TEXTURE_3D: GLenum = 0x806F;
const GL_TEXTURE_WRAP_R: GLenum = 0x8072;
const ASTC_4X4: GLenum = 0x93B0;
const COLORS: [[u8; 4]; 3] = [RED, GREEN, BLUE];

/// Without the extension a texture of such a size neither repeats nor has levels.
fn odd_sizes(r: &Rig) -> Outcome {
    r.texture(3, 1, GL_RGBA, GL_UNSIGNED_BYTE, &COLORS);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    same(r.texel(1.5, 0.5)?, GREEN)?;
    r.texture(6, 6, GL_RGBA, GL_UNSIGNED_BYTE, &[GREEN; 36]);
    unsafe { (r.gl.generate_mipmap)(GL_TEXTURE_2D) };
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST);
    same(r.texel(0.5, 0.5)?, GREEN)
}

fn volume(r: &Rig) -> Outcome {
    let image = cmd!(r, "glTexImage3D", (GLenum, GLint, GLenum, i32, i32, i32, GLint, GLenum, GLenum, *const c_void));
    let part =
        cmd!(r, "glTexSubImage3D", (GLenum, GLint, GLint, GLint, GLint, i32, i32, i32, GLenum, GLenum, *const c_void));
    let attach = cmd!(r, "glFramebufferTexture3D", (GLenum, GLenum, GLenum, GLuint, GLint, GLint));
    let t = r.bare(GL_TEXTURE_3D);
    r.parameter(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    unsafe {
        image(GL_TEXTURE_3D, 0, GL_RGBA, 1, 1, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, [RED, RED].as_ptr().cast());
        part(GL_TEXTURE_3D, 0, 0, 0, 1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, GREEN.as_ptr().cast());
    }
    let body = "color = texture3D(s, vec3(0.5, 0.5, uv.x < 0.25 ? 0.25 : 0.75));";
    let prog = r.filling(100, &r.on(), "uniform highp sampler3D s;", body)?;
    same(r.shown(prog), GREEN)?;
    same(r.pixel(1, 8), RED)?;
    let fbo = r.framebuffer(0);
    unsafe { attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, t, 0, 1) };
    r.complete()?;
    let got = r.pixel(0, 0);
    unsafe { (r.gl.delete_framebuffers)(1, &fbo) };
    same(got, GREEN)
}

/// Values that no other texture of OpenGL ES 2.0 can have.
fn floats(r: &Rig, kind: GLenum) -> Outcome {
    let values = [0.25f32, 2.5, -1.0, 1.0];
    match kind {
        GL_FLOAT => r.texture(1, 1, GL_RGBA, kind, &values),
        _ => r.texture(1, 1, GL_RGBA, kind, &values.map(half)),
    };
    r.holds(0.5, 0.5, values, 0.0)
}

fn between_floats(r: &Rig, kind: GLenum) -> Outcome {
    let values = [0.0f32, 0.0, -2.0, 1.0, 0.0, 4.0, 0.0, 1.0];
    match kind {
        GL_FLOAT => r.texture(2, 1, GL_RGBA, kind, &values),
        _ => r.texture(2, 1, GL_RGBA, kind, &values.map(half)),
    };
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    r.holds(0.5, 0.5, [0.0, 2.0, -1.0, 1.0], 0.05)
}

fn depth(r: &Rig) -> Outcome {
    for kind in [GL_UNSIGNED_SHORT, GL_UNSIGNED_INT] {
        let t = r.texture::<u8>(SIZE, SIZE, GL_DEPTH_COMPONENT, kind, &[]);
        r.canvas();
        unsafe {
            (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t, 0);
            (r.gl.clear)(GL_DEPTH_BUFFER_BIT);
            (r.gl.enable)(GL_DEPTH_TEST);
        }
        r.complete()?;
        r.paint(GREEN_F, 0.5)?;
        unsafe {
            (r.gl.disable)(GL_DEPTH_TEST);
            (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, 0, 0);
        }
        // What the other channels hold differs between the versions of OpenGL ES.
        let got = r.texel(0.5, 0.5)?;
        so(got[0].abs_diff(191) <= 2, || format!("the depth is {}, not 191 of 255", got[0]))?;
    }
    Ok(())
}

fn depth_of_a_cube(r: &Rig) -> Outcome {
    let t = r.bare(GL_TEXTURE_CUBE_MAP);
    let (format, kind) = (GL_DEPTH_COMPONENT, GL_UNSIGNED_INT);
    for face in GL_TEXTURE_CUBE_MAP_POSITIVE_X..GL_TEXTURE_CUBE_MAP_POSITIVE_X + 6 {
        unsafe { (r.gl.tex_image_2d)(face, 0, format as GLint, SIZE, SIZE, 0, format, kind, std::ptr::null()) };
    }
    r.canvas();
    let attach = |face, t| unsafe { (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, face, t, 0) };
    for face in GL_TEXTURE_CUBE_MAP_POSITIVE_X..GL_TEXTURE_CUBE_MAP_POSITIVE_X + 6 {
        attach(face, t);
        unsafe { (r.gl.clear)(GL_DEPTH_BUFFER_BIT) };
    }
    r.complete()?;
    // The last face that was cleared, -Z, is the only one with something in it.
    unsafe { (r.gl.enable)(GL_DEPTH_TEST) };
    r.paint(GREEN_F, 0.5)?;
    unsafe { (r.gl.disable)(GL_DEPTH_TEST) };
    attach(GL_TEXTURE_2D, 0);
    let body = "color = vec4(textureCube(s, vec3(0.0, 0.0, -1.0)).r, textureCube(s, vec3(0.0, 1.0, 0.0)).r, 0.0, 1.0);";
    same(r.shown(r.filling(100, "", "uniform highp samplerCube s;", body)?), [191, 255, 0, 255])
}

fn stencil(r: &Rig) -> Outcome {
    let store = core!(r, "glTexStorage2D", (GLenum, GLsizei, GLenum, GLsizei, GLsizei));
    let t = r.bare(GL_TEXTURE_2D);
    unsafe { store(GL_TEXTURE_2D, 1, GL_STENCIL_INDEX8, SIZE, SIZE) };
    r.canvas();
    unsafe {
        (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, t, 0);
        (r.gl.clear_stencil)(0xA5);
        (r.gl.clear)(GL_STENCIL_BUFFER_BIT);
    }
    r.complete()?;
    unsafe { (r.gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0, 0) };
    let body = "color = texture(s, uv).r == 0xA5u ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);";
    same(r.shown(r.filling(310, "", "uniform highp usampler2D s;", body)?), GREEN)
}

fn sizes_by_name(r: &Rig) -> Outcome {
    r.sized(1, 1, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, &[[10u8, 20, 30, 40]]);
    same(r.texel(0.5, 0.5)?, [10, 20, 30, 40])?;
    r.sized(1, 1, GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, &[0x07E0u16]);
    same(r.texel(0.5, 0.5)?, GREEN)?;
    r.sized(1, 1, GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, &[0x08F4u16]);
    same(r.texel(0.5, 0.5)?, [0, 136, 255, 68])?;
    // GL_LUMINANCE8_ALPHA8_OES
    r.sized(1, 1, 0x8045, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, &[[100u8, 200]]);
    same(r.texel(0.5, 0.5)?, [100, 100, 100, 200])
}

fn blue_first(r: &Rig) -> Outcome {
    r.texture(1, 1, GL_BGRA_EXT, GL_UNSIGNED_BYTE, &[[250u8, 100, 50, 200]]);
    same(r.texel(0.5, 0.5)?, [50, 100, 250, 200])
}

fn blue_first_in_rgb(r: &Rig) -> Outcome {
    r.sized(1, 1, GL_RGBA, GL_BGRA_EXT, GL_UNSIGNED_BYTE, &[[250u8, 100, 50, 200]]);
    same(r.texel(0.5, 0.5)?, [50, 100, 250, 200])?;
    r.sized(1, 1, GL_RGB, GL_BGR_EXT, GL_UNSIGNED_BYTE, &[[250u8, 100, 50, 0]]);
    same(r.texel(0.5, 0.5)?, [50, 100, 250, 255])
}

fn ten_bits(r: &Rig) -> Outcome {
    // Red lies in the lowest ten bits and alpha in the highest two.
    let (red, green, blue) = (1u32, 514u32, 1023u32);
    r.texture(1, 1, GL_RGBA, 0x8368, &[red | green << 10 | blue << 20 | 2 << 30]);
    // The driver may store fewer bits than that.
    r.holds(0.5, 0.5, [1.0 / 1023.0, 514.0 / 1023.0, 1.0, 2.0 / 3.0], 0.0025)
}

fn one_and_two_channels(r: &Rig) -> Outcome {
    r.texture(1, 1, GL_RED, GL_UNSIGNED_BYTE, &[[200u8, 0, 0, 0]]);
    same(r.texel(0.5, 0.5)?, [200, 0, 0, 255])?;
    r.texture(1, 1, GL_RG, GL_UNSIGNED_BYTE, &[[200u8, 100, 0, 0]]);
    same(r.texel(0.5, 0.5)?, [200, 100, 0, 255])?;
    let fbo = r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, GL_RG8);
    r.complete()?;
    r.paint([0.2, 0.4, 0.6, 0.8], 0.0)?;
    let got = r.pixel(8, 8);
    unsafe { (r.gl.delete_framebuffers)(1, &fbo) };
    same(got, [51, 102, 0, 255])
}

fn sixteen_bits(r: &Rig) -> Outcome {
    // GL_R16_EXT and GL_RGBA16_EXT. Eight bits cannot tell these numbers from their neighbours.
    r.sized(1, 1, 0x822A, GL_RED, GL_UNSIGNED_SHORT, &[[4097u16, 0]]);
    r.holds(0.5, 0.5, [4097.0 / 65535.0, 0.0, 0.0, 1.0], 0.000_01)?;
    let texel = [4097u16, 8193, 40001, 65534];
    r.sized(1, 1, 0x805B, GL_RGBA, GL_UNSIGNED_SHORT, &[texel]);
    r.holds(0.5, 0.5, texel.map(|v| f32::from(v) / 65535.0), 0.000_01)
}

/// 188 is half as bright as white.
fn srgb(r: &Rig) -> Outcome {
    let (srgb_alpha, srgb8_alpha8) = (0x8C42, 0x8C43);
    r.texture(1, 1, srgb_alpha, GL_UNSIGNED_BYTE, &[[188u8, 255, 0, 188]]);
    same(r.texel(0.5, 0.5)?, [128, 255, 0, 188])?;
    let fbo = r.framebuffer(0);
    r.renderbuffer(GL_COLOR_ATTACHMENT0, srgb8_alpha8);
    r.complete()?;
    r.paint([0.5, 1.0, 0.0, 0.5], 0.0)?;
    let got = r.pixel(8, 8);
    unsafe { (r.gl.delete_framebuffers)(1, &fbo) };
    same(got, [188, 255, 0, 128])
}

fn srgb_channels(r: &Rig, internal: GLenum, format: GLenum, want: [u8; 4]) -> Outcome {
    r.sized(1, 1, internal, format, GL_UNSIGNED_BYTE, &[[188u8; 4]]);
    same(r.texel(0.5, 0.5)?, want)
}

/// A texture in sRGB, in the words of this version of OpenGL ES.
fn srgb_texture(r: &Rig, w: GLsizei, h: GLsizei, data: &[[u8; 4]]) -> GLuint {
    let (internal, format) = if r.es >= 30 { (0x8C43, GL_RGBA) } else { (0x8C42, 0x8C42) };
    r.sized(w, h, internal, format, GL_UNSIGNED_BYTE, data)
}

fn srgb_undecoded(r: &Rig) -> Outcome {
    let (decode, skip) = (0x8A48, 0x8A4A);
    srgb_texture(r, 1, 1, &[[188, 255, 0, 255]]);
    same(r.texel(0.5, 0.5)?, [128, 255, 0, 255])?;
    r.parameter(GL_TEXTURE_2D, decode, skip);
    same(r.texel(0.5, 0.5)?, [188, 255, 0, 255])
}

fn srgb_levels(r: &Rig) -> Outcome {
    srgb_texture(r, 2, 2, &[[255; 4], [0, 0, 0, 255], [0, 0, 0, 255], [255; 4]]);
    unsafe { (r.gl.generate_mipmap)(GL_TEXTURE_2D) };
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    // One texel for the whole picture. The mean of white and black is 128 in
    // linear light; a driver may also take it from the numbers, which is 55.
    let body = "color = texture2D(s, uv * 32.0);";
    let got = r.shown(r.filling(100, "", "uniform highp sampler2D s;", body)?);
    so((50..=133).contains(&got[0]) && got[0] == got[1], || format!("the last level has {got:?}"))
}

/// Levels of a square texture, each in one color.
fn levels(r: &Rig, size: GLsizei, colors: &[[u8; 4]]) {
    r.bare(GL_TEXTURE_2D);
    for (level, &color) in colors.iter().enumerate() {
        let (side, rgba) = ((size >> level).max(1), GL_RGBA);
        let data = vec![color; (side * side) as usize];
        let (level, kind) = (level as GLint, GL_UNSIGNED_BYTE);
        unsafe {
            (r.gl.tex_image_2d)(GL_TEXTURE_2D, level, rgba as GLint, side, side, 0, rgba, kind, data.as_ptr().cast())
        };
    }
}

/// From pixel to pixel it is eight texels to the right and one down. Without
/// the extension such a pixel sees level 3. With enough samples it sees level 0.
fn anisotropic(r: &Rig) -> Outcome {
    let (max_anisotropy, limit) = (0x84FE, r.int(0x84FF).clamp(1, 8) as u32);
    let sharp = 3 - limit.ilog2() as usize;
    let mut colors = [BLUE; 8];
    (colors[sharp], colors[3]) = (GREEN, RED);
    levels(r, 128, &colors);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST);
    let body = "color = texture2D(s, gl_FragCoord.xy * vec2(8.0, 1.0) / 128.0);";
    let prog = r.filling(100, "", "uniform highp sampler2D s;", body)?;
    so(limit >= 2, || format!("at most {limit} samples"))?;
    same(r.shown(prog), RED)?;
    r.parameter(GL_TEXTURE_2D, max_anisotropy, limit);
    same(r.shown(prog), GREEN)
}

fn border(r: &Rig) -> Outcome {
    let parameters = core!(r, "glTexParameterfv", (GLenum, GLenum, *const GLfloat));
    let (border_color, clamp_to_border) = (0x1004, 0x812D);
    r.texture(1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[RED]);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, clamp_to_border);
    unsafe { parameters(GL_TEXTURE_2D, border_color, [0.2f32, 1.0, 0.4, 0.6].as_ptr()) };
    same(r.texel(0.5, 0.5)?, RED)?;
    same(r.texel(1.5, 0.5)?, [51, 255, 102, 153])
}

/// Mirrored to the left of 0, and the last texel from 1 on.
fn mirrored_once(r: &Rig) -> Outcome {
    r.texture(2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[RED, GREEN]);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, 0x8743);
    same(r.texel(-0.75, 0.5)?, GREEN)?;
    same(r.texel(-0.25, 0.5)?, RED)?;
    same(r.texel(1.75, 0.5)?, GREEN)
}

/// Two levels where 4 texels need three.
fn last_level(r: &Rig) -> Outcome {
    levels(r, 4, &[RED, GREEN]);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    r.parameter(GL_TEXTURE_2D, 0x813D, 1);
    let body = "color = texture2D(s, uv * 64.0);";
    same(r.shown(r.filling(100, "", "uniform highp sampler2D s;", body)?), GREEN)
}

fn texture_parameter(r: &Rig, what: GLenum) -> Result<GLint, String> {
    let get = core!(r, "glGetTexParameteriv", (GLenum, GLenum, *mut GLint));
    let mut v = -77;
    unsafe { get(GL_TEXTURE_2D, what, &mut v) };
    Ok(v)
}

fn upload(r: &Rig, color: [u8; 4]) {
    let (data, kind) = (color.as_ptr().cast(), GL_UNSIGNED_BYTE);
    unsafe { (r.gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, kind, data) };
}

fn storage(r: &Rig) -> Outcome {
    let store = cmd!(r, "glTexStorage2D", (GLenum, GLsizei, GLenum, GLsizei, GLsizei));
    r.bare(GL_TEXTURE_2D);
    unsafe { store(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1) };
    upload(r, GREEN);
    same(r.texel(0.5, 0.5)?, GREEN)?;
    let fixed = texture_parameter(r, 0x912F)?;
    so(fixed == 1, || format!("GL_TEXTURE_IMMUTABLE_FORMAT_EXT is {fixed}"))
}

fn storage_without_compression(r: &Rig) -> Outcome {
    let store = cmd!(r, "glTexStorageAttribs2D", (GLenum, GLsizei, GLenum, GLsizei, GLsizei, *const GLint));
    let (compression, none) = (0x96C0, 0x96C1);
    r.bare(GL_TEXTURE_2D);
    unsafe { store(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1, [compression, none, 0].as_ptr()) };
    upload(r, GREEN);
    same(r.texel(0.5, 0.5)?, GREEN)?;
    let got = texture_parameter(r, compression as GLenum)?;
    so(got == none, || format!("the compression is 0x{got:x}, not GL_SURFACE_COMPRESSION_FIXED_RATE_NONE_EXT"))
}

/// The second layer of a texture, whose bytes are seen as one number.
fn view(r: &Rig) -> Outcome {
    let store = core!(r, "glTexStorage3D", (GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLsizei));
    let part =
        core!(r, "glTexSubImage3D", (GLenum, GLint, GLint, GLint, GLint, i32, i32, i32, GLenum, GLenum, *const c_void));
    let view = cmd!(r, "glTextureView", (GLuint, GLenum, GLuint, GLenum, GLuint, GLuint, GLuint, GLuint));
    let array = r.bare(GL_TEXTURE_2D_ARRAY);
    let data = [RED, [0x44, 0x33, 0x22, 0x11]];
    let mut t = 0;
    unsafe {
        store(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 1, 1, 2);
        part(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 1, 1, 2, GL_RGBA, GL_UNSIGNED_BYTE, data.as_ptr().cast());
        (r.gl.gen_textures)(1, &mut t);
        view(t, GL_TEXTURE_2D, array, GL_R32UI, 0, 1, 1, 1);
        (r.gl.bind_texture)(GL_TEXTURE_2D, t);
    }
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    r.parameter(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    let body = "uint v = texture(s, uv).r;
color = v == 0x11223344u ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);";
    same(r.shown(r.filling(310, "", "uniform highp usampler2D s;", body)?), GREEN)
}

fn texels_in_a_buffer(r: &Rig) -> Outcome {
    let whole = cmd!(r, "glTexBuffer", (GLenum, GLenum, GLuint));
    let range = cmd!(r, "glTexBufferRange", (GLenum, GLenum, GLuint, GLintptr, GLsizeiptr));
    let target = 0x8C2A;
    let first = r.int(0x919F).clamp(4, 4096) as usize; // GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT
    let mut data = vec![RED; first / 4 + 4];
    (data[1], data[first / 4 + 1]) = (GREEN, BLUE);
    let b = r.buffer(target, &data);
    let mut t = 0;
    unsafe {
        (r.gl.gen_textures)(1, &mut t);
        (r.gl.bind_texture)(target, t);
        whole(target, GL_RGBA8, b);
    }
    let prog = r.filling(310, &r.on(), "uniform highp samplerBuffer s;", "color = texelFetch(s, 1);")?;
    same(r.shown(prog), GREEN)?;
    unsafe { range(target, GL_RGBA8, b, first as GLintptr, 16) };
    same(r.shown(prog), BLUE)
}

fn copy(r: &Rig) -> Outcome {
    let copy = cmd!(
        r,
        "glCopyImageSubData",
        (GLuint, GLenum, GLint, GLint, GLint, GLint, GLuint, GLenum, GLint, GLint, GLint, GLint, i32, i32, i32)
    );
    let from = r.texture(3, 1, GL_RGBA, GL_UNSIGNED_BYTE, &COLORS);
    let to = r.texture(2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[RED; 2]);
    unsafe { copy(from, GL_TEXTURE_2D, 0, 1, 0, 0, to, GL_TEXTURE_2D, 0, 1, 0, 0, 1, 1, 1) };
    same(r.texel(0.25, 0.5)?, RED)?;
    same(r.texel(0.75, 0.5)?, GREEN)
}

fn clear(r: &Rig) -> Outcome {
    let all = cmd!(r, "glClearTexImage", (GLuint, GLint, GLenum, GLenum, *const c_void));
    let part = cmd!(
        r,
        "glClearTexSubImage",
        (GLuint, GLint, GLint, GLint, GLint, i32, i32, i32, GLenum, GLenum, *const c_void)
    );
    let t = r.texture(2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[RED; 2]);
    unsafe {
        all(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, BLUE.as_ptr().cast());
        part(t, 0, 1, 0, 0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, GREEN.as_ptr().cast());
    }
    same(r.texel(0.25, 0.5)?, BLUE)?;
    same(r.texel(0.75, 0.5)?, GREEN)
}

/// The third texel in the second row of an image that is four texels wide.
fn part_of_an_image(r: &Rig) -> Outcome {
    let mut data = [RED; 8];
    data[6] = GREEN;
    let (row_length, skip_rows, skip_pixels) = (0x0CF2, 0x0CF3, 0x0CF4);
    for (what, value) in [(row_length, 4), (skip_rows, 1), (skip_pixels, 2)] {
        unsafe { (r.gl.pixel_storei)(what, value) };
    }
    r.texture(1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &data);
    same(r.texel(0.5, 0.5)?, GREEN)
}

/// A pixel goes from the picture into a buffer, and from there into a texture.
fn pixels_in_a_buffer(r: &Rig) -> Outcome {
    let (pack, unpack) = (0x88EB, 0x88EC);
    let b = r.buffer(pack, &[RED; 4]);
    r.canvas();
    r.clear([0.2, 0.4, 0.6, 1.0]);
    let second = 4 as *mut c_void;
    unsafe {
        (r.gl.read_pixels)(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, second);
        (r.gl.bind_buffer)(pack, 0);
    }
    r.texture::<u8>(1, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[]);
    unsafe {
        (r.gl.bind_buffer)(unpack, b);
        (r.gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, second);
        (r.gl.bind_buffer)(unpack, 0);
    }
    same(r.texel(0.5, 0.5)?, [51, 102, 153, 255])
}

/// A sampler that repeats wins against a texture that does not.
fn samplers(r: &Rig) -> Outcome {
    let gen = core!(r, "glGenSamplers", (GLsizei, *mut GLuint));
    let bind = core!(r, "glBindSampler", (GLuint, GLuint));
    let parameter = core!(r, "glSamplerParameteri", (GLuint, GLenum, GLint));
    r.texture(2, 1, GL_RGBA, GL_UNSIGNED_BYTE, &[GREEN, RED]);
    same(r.texel(1.25, 0.5)?, RED)?;
    let mut s = 0;
    unsafe {
        gen(1, &mut s);
        for what in [GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER] {
            parameter(s, what, GL_NEAREST as GLint);
        }
        parameter(s, GL_TEXTURE_WRAP_S, GL_REPEAT as GLint);
        bind(0, s);
    }
    same(r.texel(1.25, 0.5)?, GREEN)
}

// ---- Compressed textures ----

/// A texture of one block. It stays bound.
fn block(r: &Rig, format: GLenum, data: &[u8]) -> Outcome {
    let image = r.gl.compressed_tex_image_2d.ok_or("glCompressedTexImage2D is missing")?;
    r.bare(GL_TEXTURE_2D);
    unsafe { image(GL_TEXTURE_2D, 0, format, 4, 4, 0, data.len() as GLsizei, data.as_ptr().cast()) };
    Ok(())
}

fn halves(r: &Rig, format: GLenum, data: &[u8], left: [u8; 4], right: [u8; 4]) -> Outcome {
    block(r, format, data)?;
    same(r.texel(0.25, 0.5)?, left)?;
    same(r.texel(0.75, 0.5)?, right)
}

fn etc1(r: &Rig) -> Outcome {
    halves(r, 0x8D64, &blocks::ETC1, RED, GREEN)
}

fn etc1_in_parts(r: &Rig) -> Outcome {
    let part = core!(r, "glCompressedTexSubImage2D", (GLenum, i32, i32, i32, i32, i32, GLenum, i32, *const c_void));
    block(r, 0x8D64, &[0; 8])?;
    unsafe { part(GL_TEXTURE_2D, 0, 0, 0, 4, 4, 0x8D64, 8, blocks::ETC1.as_ptr().cast()) };
    same(r.texel(0.25, 0.5)?, RED)?;
    same(r.texel(0.75, 0.5)?, GREEN)
}

fn s3tc(r: &Rig) -> Outcome {
    halves(r, 0x83F1, &blocks::BC1, RED, GREEN)?;
    halves(r, 0x83F2, &blocks::bc2(), RED, [0, 255, 0, 136])?;
    halves(r, 0x83F3, &blocks::bc3(), RED, [0, 255, 0, 0])
}

/// A red of 23 in 31 is 189 in 255, which is half as bright as white.
fn s3tc_srgb(r: &Rig) -> Outcome {
    let data = [0x00, 0xB8, 0xE0, 0x07, 0x50, 0x50, 0x50, 0x50];
    halves(r, 0x8C4C, &data, [130, 0, 0, 255], GREEN)?;
    halves(r, 0x8C4F, &blocks::behind(blocks::one_channel(true), data), [130, 0, 0, 255], [0, 255, 0, 0])
}

fn rgtc(r: &Rig) -> Outcome {
    halves(r, 0x8DBB, &blocks::one_channel(true), RED, [0, 0, 0, 255])?;
    halves(r, 0x8DBD, &blocks::bc5(), RED, GREEN)
}

fn bptc(r: &Rig) -> Outcome {
    halves(r, 0x8E8C, &blocks::bc7(), RED, GREEN)?;
    block(r, 0x8E8F, &blocks::bc6h())?;
    r.holds(0.25, 0.5, [1.0, 0.0, 0.0, 1.0], 0.01)?;
    r.holds(0.75, 0.5, [0.0, 2.0, 0.0, 1.0], 0.01)
}

fn astc(r: &Rig) -> Outcome {
    let color = [51u8, 255, 102, 204];
    block(r, ASTC_4X4, &blocks::astc_color(color))?;
    same(r.texel(0.5, 0.5)?, color)
}

fn astc_with_range(r: &Rig) -> Outcome {
    let color = [0.5f32, 2.0, 16.0, 1.0];
    block(r, ASTC_4X4, &blocks::astc(true, color.map(half)))?;
    r.holds(0.5, 0.5, color, 0.01)
}

/// A texture in three dimensions whose slices are compressed one by one.
fn astc_slices(r: &Rig) -> Outcome {
    let image = core!(r, "glCompressedTexImage3D", (GLenum, GLint, GLenum, i32, i32, i32, GLint, i32, *const c_void));
    let data = [RED, GREEN].map(blocks::astc_color).concat();
    r.bare(GL_TEXTURE_3D);
    r.parameter(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    unsafe { image(GL_TEXTURE_3D, 0, ASTC_4X4, 4, 4, 2, 0, 32, data.as_ptr().cast()) };
    let body = "color = texture(s, vec3(uv, 0.75));";
    same(r.shown(r.filling(300, "", "uniform highp sampler3D s;", body)?), GREEN)
}

fn astc_precision(r: &Rig) -> Outcome {
    let precision = 0x8F69;
    block(r, ASTC_4X4, &blocks::astc_color(GREEN))?;
    r.parameter(GL_TEXTURE_2D, precision, GL_RGBA8);
    let got = texture_parameter(r, precision)?;
    so(got == GL_RGBA8 as GLint, || format!("the precision is 0x{got:x}, not GL_RGBA8"))?;
    same(r.texel(0.5, 0.5)?, GREEN)
}
