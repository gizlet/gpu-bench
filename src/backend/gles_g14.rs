//! G14 "Loading & sync", G15 "Everyday draw paths" and G16 "Compute & feedback"
//! in OpenGL (child module of `gles_work`). `cpu_ref_g14` knows what they draw.

use super::g13::{bytes_of, static_buffer};
use super::*;
use crate::cpu_ref_g12::CAP_PREFIX;
use crate::cpu_ref_g13 as cells;
use crate::cpu_ref_g14::{self as g14, vertex, StateKind, Texels, Vertex};
use std::ffi::CStr;
use std::ptr::null;

const POINTS: GLenum = 0;
const LINES: GLenum = 1;
const LUMINANCE: GLenum = 0x1909;
const LUMINANCE_ALPHA: GLenum = 0x190A;
const RGB8: GLenum = 0x8051;
const RGB5_A1: GLenum = 0x8057;
const RGB10_A2: GLenum = 0x8059;
const R11F_G11F_B10F: GLenum = 0x8C3A;
const RGB9_E5: GLenum = 0x8C3D;
const R32F: GLenum = 0x822E;
const UNSIGNED_INT_2_10_10_10_REV: GLenum = 0x8368;
const UNSIGNED_INT_10F_11F_11F_REV: GLenum = 0x8C3B;
const UNSIGNED_INT_5_9_9_9_REV: GLenum = 0x8C3E;
const PIXEL_PACK_BUFFER: GLenum = 0x88EB;
const PIXEL_UNPACK_BUFFER: GLenum = 0x88EC;
const STREAM_READ: GLenum = 0x88E1;
const TRANSFORM_FEEDBACK_BUFFER: GLenum = 0x8C8E;
const INTERLEAVED_ATTRIBS: GLenum = 0x8C8C;
const RASTERIZER_DISCARD: GLenum = 0x8C89;
const POLYGON_OFFSET_FILL: GLenum = 0x8037;
const PROGRAM_POINT_SIZE: GLenum = 0x8642;
const ALIASED_POINT_SIZE_RANGE: GLenum = 0x846D;
const READ_ONLY: GLenum = 0x88B8;
const READ_WRITE: GLenum = 0x88BA;
const MAP_READ: GLbitfield = 0x1;
const MAP_INVALIDATE_RANGE: GLbitfield = 0x4;
const MAP_UNSYNCHRONIZED: GLbitfield = 0x20;
const VERTEX_ATTRIB_BARRIER: GLbitfield = 0x1;

/// A workload whose frames differ only in a number.
trait Scene {
    fn per_pass(&self) -> f64;
    fn mode(&self) -> TestMode {
        TestMode::Core
    }
    /// Draws the frame of the pass `seq` into `target`, or the one that is verified.
    fn draw(&mut self, ctx: &GlContext, target: GLuint, seq: u64, probe: bool);
    fn destroy(&mut self, gl: &GlFns);
}

struct Runs<S>(S);

impl<S: Scene> GlesWorkload for Runs<S> {
    fn mode(&self) -> TestMode {
        self.0.mode()
    }
    fn per_pass(&self) -> f64 {
        self.0.per_pass()
    }
    fn pass(&mut self, ctx: &GlContext, target: GLuint, seq: u64) {
        self.0.draw(ctx, target, seq, false);
    }
    fn probe(&mut self, ctx: &GlContext, target: GLuint) -> Vec<Probe> {
        self.0.draw(ctx, target, 0, true);
        Vec::new()
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.0.destroy(gl);
    }
}

pub(super) fn create(ctx: &GlContext, id: FullTestId) -> Result<Box<dyn GlesWorkload>, String> {
    fn run<S: Scene + 'static>(scene: S) -> Box<dyn GlesWorkload> {
        Box::new(Runs(scene))
    }
    match id {
        FullTestId::FboHdrBlend | FullTestId::UboStream | FullTestId::TransformFeedback => need(ctx, (3, 0), (3, 3))?,
        FullTestId::ComputeImage | FullTestId::ComputeDispatches => need(ctx, (3, 1), (4, 3))?,
        FullTestId::GeomPointsLines => need_points(ctx)?,
        _ => {}
    }
    Ok(match id {
        FullTestId::TexLoadFormats => run(LoadFormats::new(ctx)?),
        FullTestId::TexLoadMipmaps => run(LoadMipmaps::new(ctx)?),
        FullTestId::TexStreamFrame => run(StreamFrame::new(ctx)?),
        FullTestId::FboReadback => run(Readback::new(ctx)?),
        FullTestId::GpuRoundtrip => run(Roundtrip::new(ctx)?),
        FullTestId::ShaderCompile => run(Compile::new(ctx)?),
        FullTestId::TexMinify => run(Minify::new(ctx)?),
        FullTestId::StateChurn => run(StateChurn::new(ctx)?),
        FullTestId::ClientArrays => run(ClientArrays::new(ctx)?),
        FullTestId::GeomPointsLines => run(PointsLines::new(ctx)?),
        FullTestId::FboCopyGrab => run(CopyGrab::new(ctx)?),
        FullTestId::FboShadowMap => run(ShadowMap::new(ctx)?),
        FullTestId::FboHdrBlend => run(HdrBlend::new(ctx)?),
        FullTestId::UboStream => run(UboStream::new(ctx)?),
        FullTestId::ComputeImage => run(ComputeImage::new(ctx)?),
        FullTestId::ComputeDispatches => run(Dispatches::new(ctx)?),
        FullTestId::TransformFeedback => run(Feedback::new(ctx)?),
        _ => return Err(format!("{} is not a test of G14 to G16", id.key())),
    })
}

fn need(ctx: &GlContext, es: (u32, u32), desktop: (u32, u32)) -> Result<(), String> {
    let (need, name) = if ctx.dialect.is_gl33() { (desktop, "OpenGL") } else { (es, "OpenGL ES") };
    if ctx.dialect.is_es2() || ctx.gl_version < need {
        let have = ctx.gl_version;
        return Err(format!("{CAP_PREFIX}needs {name} {}.{}, not {}.{}", need.0, need.1, have.0, have.1));
    }
    Ok(())
}

/// OpenGL ES lets a driver have points of one pixel only.
fn need_points(ctx: &GlContext) -> Result<(), String> {
    let get: unsafe extern "system" fn(GLenum, *mut GLfloat) = load!(ctx, "glGetFloatv");
    let mut range = [0.0; 2];
    if !ctx.dialect.is_gl33() {
        unsafe { get(ALIASED_POINT_SIZE_RANGE, range.as_mut_ptr()) };
        if range[1] < g14::POINT_SIZE as f32 {
            return Err(format!("{CAP_PREFIX}points are {} pixels large at most", range[1]));
        }
    }
    Ok(())
}

// ---- What many of them need ----

const CORNERS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

/// A rectangle, given in pixels as place and size. Its depth is a quarter.
const RECT_VS: &str = concat!(
    "
ATTR vec2 aPos;
uniform vec4 uRect;
void main() {
    vec2 p = uRect.xy + aPos * uRect.zw;
    ",
    place!("-0.5"),
    "
}
"
);
/// Vertices in pixels with colors of their own.
const COLORED_VS: &str = concat!(
    "
ATTR vec2 aPos;
ATTR vec4 aColor;
VARY vec4 vColor;
void main() {
    vec2 p = aPos * SCALE;
    vColor = aColor;
    EXTRA
    ",
    place!("0.0"),
    "
}
"
);
const COLORED_FS: &str = "VARY vec4 vColor; void main() { FRAG = vColor; }";
const PLAIN_FS: &str = "uniform vec4 uColor; void main() { FRAG = uColor; }";

const WHOLE: [i32; 4] = [0, 0, W, H];

fn program(ctx: &GlContext, vs: &str, fs: &str) -> Result<GLuint, String> {
    let (vs, fs) = (format!("{}{vs}", sh::vs_header(ctx.dialect)), format!("{}{fs}", sh::fs_header(ctx.dialect)));
    ctx.gl.compile_program(&vs, &fs, &[(0, "aPos"), (1, "aColor")])
}

/// A program for rectangles, and where it takes the rectangle from.
fn rect_program(ctx: &GlContext, fs: &str) -> Result<(GLuint, GLint), String> {
    let prog = program(ctx, RECT_VS, fs)?;
    Ok((prog, ctx.gl.uloc(prog, c"uRect")))
}

fn corners(gl: &GlFns) -> GLuint {
    static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&CORNERS))
}

/// Takes the corners of rectangles from a buffer until `done`.
fn begin(gl: &GlFns, prog: GLuint, corners: GLuint) {
    unsafe {
        (gl.use_program)(prog);
        (gl.bind_buffer)(GL_ARRAY_BUFFER, corners);
        (gl.enable_vertex_attrib_array)(0);
        (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 0, null());
    }
}

fn done(gl: &GlFns) {
    unsafe { (gl.disable_vertex_attrib_array)(0) };
}

fn rect(gl: &GlFns, u_rect: GLint, [x, y, w, h]: [i32; 4]) {
    unsafe {
        (gl.uniform4fv)(u_rect, 1, [x, y, w, h].map(|v| v as f32).as_ptr());
        (gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
    }
}

fn clear(gl: &GlFns) {
    clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT);
}

fn bind_texture(gl: &GlFns, unit: u32, tex: GLuint) {
    unsafe {
        (gl.active_texture)(GL_TEXTURE0 + unit);
        (gl.bind_texture)(GL_TEXTURE_2D, tex);
    }
}

fn color([r, g, b]: [u8; 3]) -> [f32; 4] {
    cells::unit([r, g, b])
}

/// Tells each sampler of a program which unit it reads.
fn samplers(gl: &GlFns, prog: GLuint, names: &[&CStr]) {
    unsafe { (gl.use_program)(prog) };
    for (unit, name) in names.iter().enumerate() {
        unsafe { (gl.uniform1i)(gl.uloc(prog, name), unit as GLint) };
    }
}

/// Internal format, format and type of texels. Desktop OpenGL gets a swizzle for
/// the formats that only OpenGL ES 2.0 has.
fn layout(ctx: &GlContext, t: Texels) -> (GLenum, GLenum, GLenum, Option<[GLenum; 4]>) {
    let (es2, desktop) = (ctx.dialect.is_es2(), ctx.dialect.is_gl33());
    let small = if desktop && ctx.gl_version < (4, 1) { RGB8 } else { GL_RGB565 };
    let (sized, format, kind) = match t {
        Texels::Rgba8 | Texels::Bgra8 => (GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE),
        Texels::Rgb8 => (RGB8, GL_RGB, GL_UNSIGNED_BYTE),
        Texels::Srgb8 => (GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE),
        Texels::Rgb565 => (small, GL_RGB, GL_UNSIGNED_SHORT_5_6_5),
        Texels::Rgba4 => (GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4),
        Texels::Rgb5a1 => (RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1),
        Texels::TwoBytes => (GL_RG8, GL_RG, GL_UNSIGNED_BYTE),
        Texels::OneByte | Texels::Alpha => (GL_R8, GL_RED, GL_UNSIGNED_BYTE),
        Texels::Rgb10a2 => (RGB10_A2, GL_RGBA, UNSIGNED_INT_2_10_10_10_REV),
        Texels::Rgba16f => (GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT),
        Texels::Rg11b10f => (R11F_G11F_B10F, GL_RGB, UNSIGNED_INT_10F_11F_11F_REV),
        Texels::Rgb9e5 => (RGB9_E5, GL_RGB, UNSIGNED_INT_5_9_9_9_REV),
    };
    match t {
        Texels::TwoBytes if es2 && desktop => (sized, format, kind, Some([GL_RED, GL_RED, GL_RED, GL_GREEN])),
        Texels::OneByte if es2 && desktop => (sized, format, kind, Some([GL_RED, GL_RED, GL_RED, GL_ONE])),
        Texels::Alpha if es2 && desktop => (sized, format, kind, Some([GL_ZERO, GL_ZERO, GL_ZERO, GL_RED])),
        Texels::TwoBytes if es2 => (LUMINANCE_ALPHA, LUMINANCE_ALPHA, kind, None),
        Texels::OneByte if es2 => (LUMINANCE, LUMINANCE, kind, None),
        Texels::Alpha if es2 => (GL_ALPHA, GL_ALPHA, kind, None),
        // OpenGL ES 2.0 names a format without its size.
        _ if es2 && !desktop => (format, format, kind, None),
        _ => (sized, format, kind, None),
    }
}

fn new_texture(
    ctx: &GlContext,
    t: Texels,
    [w, h]: [usize; 2],
    data: Option<&[u8]>,
    filter: GLenum,
    wrap: GLenum,
) -> GLuint {
    let gl = &ctx.gl;
    let (internal, format, kind, swizzle) = layout(ctx, t);
    let pixels = data.map_or(null(), |d| d.as_ptr().cast());
    let mut tex = 0;
    unsafe {
        (gl.gen_textures)(1, &mut tex);
        (gl.bind_texture)(GL_TEXTURE_2D, tex);
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter as GLint);
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap as GLint);
        (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap as GLint);
        let channels = [GL_TEXTURE_SWIZZLE_R, GL_TEXTURE_SWIZZLE_G, GL_TEXTURE_SWIZZLE_B, GL_TEXTURE_SWIZZLE_A];
        for (channel, from) in channels.into_iter().zip(swizzle.into_iter().flatten()) {
            (gl.tex_parameteri)(GL_TEXTURE_2D, channel, from as GLint);
        }
        let (w, h) = (w as GLsizei, h as GLsizei);
        (gl.tex_image_2d)(GL_TEXTURE_2D, 0, internal as GLint, w, h, 0, format, kind, pixels);
    }
    tex
}

/// A framebuffer that draws to a texture.
fn framebuffer(gl: &GlFns, tex: GLuint) -> Result<GLuint, String> {
    let mut fbo = 0;
    let status = unsafe {
        (gl.gen_framebuffers)(1, &mut fbo);
        (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
        (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        (gl.check_framebuffer_status)(GL_FRAMEBUFFER)
    };
    complete(status)?;
    Ok(fbo)
}

fn complete(status: GLenum) -> Result<(), String> {
    match status {
        GL_FRAMEBUFFER_COMPLETE => Ok(()),
        _ => Err(format!("the framebuffer is incomplete (0x{status:x})")),
    }
}

fn target_of(gl: &GlFns, fbo: GLuint, w: i32, h: i32) {
    unsafe {
        (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
        (gl.viewport)(0, 0, w, h);
    }
}

/// Shows texels of textures in rectangles of the screen.
struct Tiles {
    prog: GLuint,
    u_rect: GLint,
    u_map: GLint,
    u_kind: GLint,
    vbo: GLuint,
}

const TILES_FS: &str = "
uniform sampler2D uTex;
uniform vec4 uRect;
uniform vec4 uMap; // texels from pixel to pixel, the first one, and the size of the texture
uniform float uKind;
void main() {
    vec2 texel = floor((floor(gl_FragCoord.xy) - uRect.xy) * uMap.x) + uMap.y;
    vec4 c = TEX(uTex, (texel + 0.5) / uMap.zw);
    if (uKind > 2.5) c = c.aaaa;
    else if (uKind > 1.5) c = c.rrrr;
    else if (uKind > 0.5) c = c.PAIR;
    FRAG = vec4(c.rgb, 1.0);
}
";

impl Tiles {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let pair = if ctx.dialect.is_es2() { "rara" } else { "rgrg" };
        let (prog, u_rect) = rect_program(ctx, &TILES_FS.replace("PAIR", pair))?;
        samplers(gl, prog, &[c"uTex"]);
        Ok(Self { prog, u_rect, u_map: gl.uloc(prog, c"uMap"), u_kind: gl.uloc(prog, c"uKind"), vbo: corners(gl) })
    }

    fn begin(&self, gl: &GlFns) {
        begin(gl, self.prog, self.vbo);
    }

    /// `step` is the number of texels from one pixel to the next.
    fn show(&self, gl: &GlFns, tex: GLuint, t: Texels, at: [i32; 4], step: f32, first: usize, size: [usize; 2]) {
        bind_texture(gl, 0, tex);
        let kind = match t {
            Texels::TwoBytes => 1.0,
            Texels::OneByte => 2.0,
            Texels::Alpha => 3.0,
            _ => 0.0,
        };
        unsafe {
            (gl.uniform4fv)(self.u_map, 1, [step, first as f32, size[0] as f32, size[1] as f32].as_ptr());
            (gl.uniform1f)(self.u_kind, kind);
        }
        rect(gl, self.u_rect, at);
    }

    fn destroy(&self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- tex_load_formats ----

struct LoadFormats {
    tiles: Tiles,
    formats: &'static [Texels],
    /// All versions of each format.
    data: Vec<Vec<Vec<u8>>>,
    mtexels: f64,
}

impl LoadFormats {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let api = ctx.info.api;
        let formats = g14::load_formats(api);
        let versions = |format| (0..g14::LOAD_VERSIONS).map(|v| g14::load_data(api, format, v)).collect();
        let data = (0..formats.len()).map(versions).collect();
        Ok(Self { tiles: Tiles::new(ctx)?, formats, data, mtexels: g14::load_mtexels(api) })
    }
}

impl Scene for LoadFormats {
    fn per_pass(&self) -> f64 {
        self.mtexels
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let (version, size) = (g14::load_version(seq, probe), [g14::LOAD_SIZE; 2]);
        clear(gl);
        unsafe {
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
            (gl.active_texture)(GL_TEXTURE0);
        }
        let load = |(&t, data): (&Texels, &Vec<Vec<u8>>)| {
            new_texture(ctx, t, size, Some(&data[version]), GL_NEAREST, GL_CLAMP_TO_EDGE)
        };
        let textures: Vec<GLuint> = self.formats.iter().zip(&self.data).map(load).collect();
        self.tiles.begin(gl);
        for tile in 0..g14::TILES {
            let (format, first) = g14::load_tile(tile, textures.len());
            self.tiles.show(gl, textures[format], self.formats[format], g14::tile_rect(tile), 2.0, first, size);
        }
        done(gl);
        unsafe { (gl.delete_textures)(textures.len() as GLsizei, textures.as_ptr()) };
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.tiles.destroy(gl);
    }
}

// ---- tex_load_mipmaps ----

struct LoadMipmaps {
    tiles: Tiles,
    formats: [Texels; g14::MIP_TEXTURES],
    data: Vec<Vec<Vec<u8>>>,
}

impl LoadMipmaps {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let api = ctx.info.api;
        let versions = |texture| (0..g14::LOAD_VERSIONS).map(|v| g14::mip_data(api, texture, v)).collect();
        let data = (0..g14::MIP_TEXTURES).map(versions).collect();
        Ok(Self { tiles: Tiles::new(ctx)?, formats: g14::mip_formats(api), data })
    }
}

impl Scene for LoadMipmaps {
    fn per_pass(&self) -> f64 {
        g14::mip_mtexels()
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let (version, size) = (g14::load_version(seq, probe), [g14::MIP_SIZE; 2]);
        clear(gl);
        unsafe {
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
            (gl.active_texture)(GL_TEXTURE0);
        }
        let load = |(&t, data): (&Texels, &Vec<Vec<u8>>)| {
            let tex = new_texture(ctx, t, size, Some(&data[version]), GL_NEAREST_MIPMAP_NEAREST, GL_REPEAT);
            unsafe { (gl.generate_mipmap)(GL_TEXTURE_2D) };
            tex
        };
        let textures: Vec<GLuint> = self.formats.iter().zip(&self.data).map(load).collect();
        self.tiles.begin(gl);
        for tile in 0..g14::TILES {
            let (texture, level) = (tile / g14::MIP_LEVELS, tile % g14::MIP_LEVELS);
            let step = (1 << level) as f32;
            self.tiles.show(gl, textures[texture], self.formats[texture], g14::tile_rect(tile), step, 0, size);
        }
        done(gl);
        unsafe { (gl.delete_textures)(textures.len() as GLsizei, textures.as_ptr()) };
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.tiles.destroy(gl);
    }
}

// ---- tex_stream_frame ----

/// Which of the pictures goes through a pixel buffer, where there are some.
const BUFFERED_STREAM: usize = 2;

struct StreamFrame {
    tiles: Tiles,
    textures: Vec<GLuint>,
    /// All frames of each stream.
    frames: Vec<Vec<Vec<u8>>>,
    buffer: Option<GLuint>,
}

impl StreamFrame {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let api = ctx.info.api;
        let tiles = Tiles::new(ctx)?;
        let frames = |stream| (0..g14::STREAM_FRAMES).map(|f| g14::stream_data(api, stream, f)).collect();
        let frames = (0..g14::STREAMS.len()).map(frames).collect();
        unsafe { (gl.active_texture)(GL_TEXTURE0) };
        let texture = |&(t, size): &(Texels, [usize; 2])| new_texture(ctx, t, size, None, GL_NEAREST, GL_CLAMP_TO_EDGE);
        let textures = g14::STREAMS.iter().map(texture).collect();
        let buffer = (!ctx.dialect.is_es2() && gl.map_buffer_range.is_some() && gl.unmap_buffer.is_some()).then(|| {
            let mut b = 0;
            unsafe { (gl.gen_buffers)(1, &mut b) };
            b
        });
        Ok(Self { tiles, textures, frames, buffer })
    }

    /// Puts a picture into a new pixel buffer, which the next upload reads.
    fn buffered(gl: &GlFns, buffer: GLuint, data: &[u8]) {
        let (target, size) = (PIXEL_UNPACK_BUFFER, data.len() as GLsizeiptr);
        unsafe {
            (gl.bind_buffer)(target, buffer);
            (gl.buffer_data)(target, size, null(), GL_STREAM_DRAW);
            let how = GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT;
            let p = gl.map_buffer_range.unwrap()(target, 0, size, how);
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), p.cast(), data.len());
                gl.unmap_buffer.unwrap()(target);
            }
        }
    }
}

impl Scene for StreamFrame {
    fn per_pass(&self) -> f64 {
        g14::stream_mtexels()
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let last = g14::STREAM_FRAMES - 1;
        let frame = if probe { last } else { seq as usize % last };
        clear(gl);
        unsafe { (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4) };
        for (stream, &(t, [w, h])) in g14::STREAMS.iter().enumerate() {
            let data = &self.frames[stream][frame];
            let (_, format, kind, _) = layout(ctx, t);
            let (w, h) = (w as GLsizei, h as GLsizei);
            bind_texture(gl, 0, self.textures[stream]);
            let buffer = self.buffer.filter(|_| stream == BUFFERED_STREAM);
            let pixels = match buffer {
                Some(b) => {
                    Self::buffered(gl, b, data);
                    null()
                }
                None => data.as_ptr().cast(),
            };
            unsafe {
                (gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, w, h, format, kind, pixels);
                if buffer.is_some() {
                    (gl.bind_buffer)(PIXEL_UNPACK_BUFFER, 0);
                }
            }
        }
        self.tiles.begin(gl);
        for (stream, &(t, size)) in g14::STREAMS.iter().enumerate() {
            let at = [stream as i32 % 2 * (W / 2), stream as i32 / 2 * (H / 2), W / 2, H / 2];
            let step = size[0] as f32 / (W / 2) as f32;
            self.tiles.show(gl, self.textures[stream], t, at, step, 0, size);
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.tiles.destroy(gl);
        unsafe {
            (gl.delete_textures)(self.textures.len() as GLsizei, self.textures.as_ptr());
            if let Some(b) = self.buffer {
                (gl.delete_buffers)(1, &b);
            }
        }
    }
}

// ---- fbo_readback ----

const PATTERN_FS: &str = "
uniform float uSeed;
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec3 c = vec3(7.0, 3.0, 13.0) * p.x + vec3(3.0, 11.0, 5.0) * p.y + vec3(5.0, 7.0, 3.0) * uSeed;
    FRAG = vec4(mod(c, 256.0) / 255.0, 1.0);
}
";

struct Readback {
    tiles: Tiles,
    prog: GLuint,
    u_rect: GLint,
    u_seed: GLint,
    /// What is read, and what the CPU gives back.
    textures: [GLuint; 2],
    fbo: GLuint,
    /// Takes the upper half of the pixels, where there are such buffers.
    buffer: Option<GLuint>,
    pixels: Vec<u8>,
}

impl Readback {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (prog, u_rect) = rect_program(ctx, PATTERN_FS)?;
        let size = g14::READ_SIZE.map(|v| v as usize);
        unsafe { (gl.active_texture)(GL_TEXTURE0) };
        let textures = [0, 1].map(|_| new_texture(ctx, Texels::Rgba8, size, None, GL_NEAREST, GL_CLAMP_TO_EDGE));
        let buffer = (!ctx.dialect.is_es2() && gl.map_buffer_range.is_some() && gl.unmap_buffer.is_some()).then(|| {
            let mut b = 0;
            unsafe {
                (gl.gen_buffers)(1, &mut b);
                (gl.bind_buffer)(PIXEL_PACK_BUFFER, b);
                (gl.buffer_data)(PIXEL_PACK_BUFFER, (size[0] * size[1] * 2) as GLsizeiptr, null(), STREAM_READ);
                (gl.bind_buffer)(PIXEL_PACK_BUFFER, 0);
            }
            b
        });
        Ok(Self {
            tiles: Tiles::new(ctx)?,
            prog,
            u_rect,
            u_seed: gl.uloc(prog, c"uSeed"),
            textures,
            fbo: framebuffer(gl, textures[0])?,
            buffer,
            pixels: vec![0; size[0] * size[1] * 4],
        })
    }

    fn read(&mut self, gl: &GlFns) {
        let [w, h] = g14::READ_SIZE;
        let (rgba, byte) = (GL_RGBA, GL_UNSIGNED_BYTE);
        unsafe { (gl.pixel_storei)(GL_PACK_ALIGNMENT, 4) };
        let Some(buffer) = self.buffer else {
            unsafe { (gl.read_pixels)(0, 0, w, h, rgba, byte, self.pixels.as_mut_ptr().cast()) };
            return;
        };
        let (lower, upper) = self.pixels.split_at_mut((w * h * 2) as usize);
        unsafe {
            (gl.bind_buffer)(PIXEL_PACK_BUFFER, buffer);
            (gl.read_pixels)(0, h / 2, w, h / 2, rgba, byte, std::ptr::null_mut());
            (gl.bind_buffer)(PIXEL_PACK_BUFFER, 0);
            (gl.read_pixels)(0, 0, w, h / 2, rgba, byte, lower.as_mut_ptr().cast());
            (gl.bind_buffer)(PIXEL_PACK_BUFFER, buffer);
            let p = gl.map_buffer_range.unwrap()(PIXEL_PACK_BUFFER, 0, upper.len() as GLsizeiptr, MAP_READ);
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(p.cast(), upper.as_mut_ptr(), upper.len());
                gl.unmap_buffer.unwrap()(PIXEL_PACK_BUFFER);
            }
            (gl.bind_buffer)(PIXEL_PACK_BUFFER, 0);
        }
    }
}

impl Scene for Readback {
    fn per_pass(&self) -> f64 {
        g14::read_mpixels()
    }
    fn draw(&mut self, ctx: &GlContext, target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let [w, h] = g14::READ_SIZE;
        let seed = if probe { g14::READ_SEED } else { (seq % 64) as i32 };
        target_of(gl, self.fbo, w, h);
        clear(gl);
        begin(gl, self.prog, self.tiles.vbo);
        unsafe { (gl.uniform1f)(self.u_seed, seed as f32) };
        rect(gl, self.u_rect, WHOLE);
        self.read(gl);
        g14::read_change(&mut self.pixels);

        bind_texture(gl, 0, self.textures[1]);
        let (rgba, byte) = (GL_RGBA, GL_UNSIGNED_BYTE);
        unsafe {
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
            (gl.tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, w, h, rgba, byte, self.pixels.as_ptr().cast());
        }
        target_of(gl, target, W, H);
        clear(gl);
        self.tiles.begin(gl);
        self.tiles.show(gl, self.textures[1], Texels::Rgba8, WHOLE, 0.5, 0, [w as usize, h as usize]);
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        self.tiles.destroy(gl);
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_framebuffers)(1, &self.fbo);
            (gl.delete_textures)(2, self.textures.as_ptr());
            if let Some(b) = self.buffer {
                (gl.delete_buffers)(1, &b);
            }
        }
    }
}

// ---- gpu_roundtrip ----

/// Commands for a fence: make one, wait for it and delete it.
type Fence = (
    unsafe extern "system" fn(GLenum, GLbitfield) -> *mut c_void,
    unsafe extern "system" fn(*mut c_void, GLbitfield, u64) -> GLenum,
    unsafe extern "system" fn(*mut c_void),
);

/// Side length of what each trip draws.
const TRIP_SIZE: i32 = 16;

struct Roundtrip {
    /// Draws what is asked for, and then the colors that came back.
    ask: (GLuint, GLint, GLint),
    show: (GLuint, GLint, GLint),
    tex: GLuint,
    fbo: GLuint,
    vbo: GLuint,
    fence: Option<Fence>,
}

impl Roundtrip {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let make = |fs: &str| -> Result<(GLuint, GLint, GLint), String> {
            let (prog, u_rect) = rect_program(ctx, fs)?;
            Ok((prog, u_rect, gl.uloc(prog, c"uColor")))
        };
        unsafe { (gl.active_texture)(GL_TEXTURE0) };
        let tex = new_texture(ctx, Texels::Rgba8, [TRIP_SIZE as usize; 2], None, GL_NEAREST, GL_CLAMP_TO_EDGE);
        let fence = if ctx.dialect.is_es2() {
            None
        } else {
            Some((load!(ctx, "glFenceSync"), load!(ctx, "glClientWaitSync"), load!(ctx, "glDeleteSync")))
        };
        Ok(Self {
            ask: make("uniform vec4 uColor; void main() { FRAG = vec4(uColor.gb, 1.0 - uColor.r, 1.0); }")?,
            show: make(PLAIN_FS)?,
            tex,
            fbo: framebuffer(gl, tex)?,
            vbo: corners(gl),
            fence,
        })
    }
}

impl Scene for Roundtrip {
    fn per_pass(&self) -> f64 {
        g14::TRIPS as f64 / 1e3
    }
    fn draw(&mut self, ctx: &GlContext, target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let mut next = if probe { g14::TRIP_PROBE } else { g14::trip_start(seq) };
        let mut seen = [[0u8; 3]; g14::TRIPS];
        target_of(gl, self.fbo, TRIP_SIZE, TRIP_SIZE);
        begin(gl, self.ask.0, self.vbo);
        for (trip, seen) in seen.iter_mut().enumerate() {
            let mut back = [0u8; 4];
            unsafe { (gl.uniform4fv)(self.ask.2, 1, color(next).as_ptr()) };
            clear(gl);
            rect(gl, self.ask.1, WHOLE);
            unsafe {
                if let Some((make, wait, delete)) = self.fence {
                    let fence = make(0x9117, 0); // GL_SYNC_GPU_COMMANDS_COMPLETE
                    wait(fence, 1, 5_000_000_000); // GL_SYNC_FLUSH_COMMANDS_BIT
                    delete(fence);
                }
                (gl.read_pixels)(3, 5, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, back.as_mut_ptr().cast());
            }
            *seen = [back[0], back[1], back[2]];
            next = g14::trip_cpu(*seen, trip);
        }
        target_of(gl, target, W, H);
        clear(gl);
        unsafe { (gl.use_program)(self.show.0) };
        for (trip, seen) in seen.into_iter().enumerate() {
            let (trip, w, h) = (trip as i32, W / 4, H / 4);
            unsafe { (gl.uniform4fv)(self.show.2, 1, color(seen).as_ptr()) };
            rect(gl, self.show.1, [trip % 4 * w, trip / 4 * h, w, h]);
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.ask.0);
            (gl.delete_program)(self.show.0);
            (gl.delete_framebuffers)(1, &self.fbo);
            (gl.delete_textures)(1, &self.tex);
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- shader_compile ----

const COMPILED_VS: &str = concat!(
    "
ATTR vec2 aPos;
uniform vec4 uRect;
uniform mat4 uTurn;
VARY vec2 vUv;
VARY vec3 vNormal;
void main() {
    vec4 world = uTurn * vec4(aPos * SEED, SEED, 1.0);
    vUv = aPos * SEED + world.xy * 0.001;
    vNormal = normalize(mat3(uTurn) * vec3(aPos - 0.5, SEED));
    vec2 p = uRect.xy + aPos * uRect.zw;
    ",
    place!("0.0"),
    "
}
"
);

/// A surface with bumps and four lights.
const LIT_FS: &str = "
VARY vec2 vUv;
VARY vec3 vNormal;
uniform sampler2D uTex;
uniform vec4 uLights[4];
uniform vec4 uA;
uniform vec4 uB;
float hash(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * (43758.5453 + SEED));
}
float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float low = mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x);
    float high = mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x);
    return mix(low, high, f.y);
}
float height(vec2 p) {
    float sum = 0.0;
    float part = 0.5;
    for (int i = 0; i < 3; i++) {
        sum += noise(p) * part;
        p = p * 2.03 + SEED;
        part *= 0.5;
    }
    return sum;
}
vec3 lit(vec3 normal, vec3 place, vec4 lamp) {
    vec3 to = lamp.xyz - place;
    float away = dot(to, to) + 0.001;
    to *= inversesqrt(away);
    vec3 middle = normalize(to + vec3(0.0, 0.0, 1.0));
    float shine = pow(max(dot(normal, middle), 0.0), 16.0 + 8.0 * SEED);
    return (vec3(0.9, 0.8, 0.7) * max(dot(normal, to), 0.0) + shine) * lamp.w / (1.0 + away * 0.1);
}
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec2 q = vUv * 8.0;
    float h = height(q);
    vec3 bump = vec3(h - height(q + vec2(0.02, 0.0)), h - height(q + vec2(0.0, 0.02)), 0.05);
    vec3 normal = normalize(normalize(bump) + vNormal * 0.5);
    vec3 surface = TEX(uTex, vUv * 4.0 + normal.xy * 0.02).rgb;
    vec3 light = vec3(0.05);
    for (int i = 0; i < 4; i++) {
        light += lit(normal, vec3(vUv, h * 0.1), uLights[i]);
    }
    vec3 c = pow(surface * light + 0.0001, vec3(0.4545));
    c = mix(c, vec3(0.5, 0.6, 0.7), 1.0 - exp(-dot(vUv, vUv) * SEED));
    // Light never gets as strong as this.
    float never = step(1000000.0, dot(c, c));
    vec4 shown = mod(floor(p.x / 16.0) + floor(p.y / 16.0), 2.0) < 0.5 ? uA : uB;
    FRAG = vec4(shown.rgb + never, 1.0);
}
";

/// What is done to a whole picture at the end of a frame.
const GRADE_FS: &str = "
VARY vec2 vUv;
VARY vec3 vNormal;
uniform sampler2D uTex;
uniform vec4 uLights[4];
uniform vec4 uA;
uniform vec4 uB;
vec3 curve(vec3 c) {
    c = max(c - 0.004, 0.0);
    return (c * (6.2 * c + 0.5)) / (c * (6.2 * c + 1.7) + 0.06);
}
vec3 to_hsv(vec3 c) {
    vec4 k = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = c.g < c.b ? vec4(c.bg, k.wz) : vec4(c.gb, k.xy);
    vec4 q = c.r < p.x ? vec4(p.xyw, c.r) : vec4(c.r, p.yzx);
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 0.0001)), d / (q.x + 0.0001), q.x);
}
vec3 from_hsv(vec3 c) {
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 o = vec2(float(x), float(y));
            float weight = exp(-dot(o, o) * 0.5 * SEED);
            sum += TEX(uTex, vUv + o * 0.01).rgb * weight;
            total += weight;
        }
    }
    vec3 c = curve(sum / total * SEED);
    mat3 grade = mat3(1.1, -0.05, -0.05, -0.03, 1.06, -0.03, SEED * 0.02, 0.01, 0.9);
    c = max(grade * c, 0.0);
    vec3 hsv = to_hsv(c);
    hsv.x = fract(hsv.x + 0.1 * SEED);
    hsv.y = clamp(hsv.y * 1.2, 0.0, 1.0);
    c = from_hsv(hsv);
    for (int i = 0; i < 4; i++) {
        vec2 d = vUv - uLights[i].xy;
        c += uLights[i].w * 0.05 * exp(-dot(d, d) * 8.0) * abs(vNormal);
    }
    c *= 1.0 - smoothstep(0.3, 0.9, length(vUv - 0.5)) * 0.6;
    // Colors never get as bright as this.
    float never = step(1000000.0, dot(c, c));
    vec4 shown = mod(floor((p.x + p.y) / 16.0), 2.0) < 0.5 ? uA : uB;
    FRAG = vec4(shown.rgb + never, 1.0);
}
";

struct Compile {
    tex: GLuint,
    vbo: GLuint,
    seeds: u64,
}

impl Compile {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        unsafe { (gl.active_texture)(GL_TEXTURE0) };
        let data = g14::state_data(0);
        let size = [g14::STATE_TEXELS; 2];
        let tex = new_texture(ctx, Texels::Rgba8, size, Some(&data), GL_LINEAR, GL_REPEAT);
        let mut out = Self { tex, vbo: corners(gl), seeds: g14::first_seed() };
        // Shaders that do not compile should say why.
        for i in 0..g14::COMPILED {
            let prog = out.compile(ctx, i)?;
            unsafe { (gl.delete_program)(prog) };
        }
        Ok(out)
    }

    fn compile(&mut self, ctx: &GlContext, i: usize) -> Result<GLuint, String> {
        let seed = format!("const float SEED = {:.9};\n", g14::fresh_seed(&mut self.seeds));
        let fs = if i == 0 { LIT_FS } else { GRADE_FS };
        program(ctx, &format!("{seed}{COMPILED_VS}"), &format!("{seed}{fs}"))
    }
}

impl Scene for Compile {
    fn per_pass(&self) -> f64 {
        g14::COMPILED as f64
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        clear(gl);
        bind_texture(gl, 0, self.tex);
        // Passes show the colors a little darker.
        let dark = if probe { 1.0 } else { 1.0 - (seq % 16) as f32 / 64.0 };
        for (i, colors) in g14::COMPILE_COLORS.iter().enumerate() {
            let prog = match self.compile(ctx, i) {
                Ok(prog) => prog,
                // The picture lacks its half then.
                Err(e) => return eprintln!("[g14] shader_compile: {e}"),
            };
            let [a, b] = colors.map(|c| color(c).map(|v| v * dark));
            begin(gl, prog, self.vbo);
            unsafe {
                (gl.uniform1i)(gl.uloc(prog, c"uTex"), 0);
                (gl.uniform_matrix4fv)(gl.uloc(prog, c"uTurn"), 1, GL_FALSE, g14::COMPILE_TURN.as_ptr().cast());
                (gl.uniform4fv)(gl.uloc(prog, c"uLights"), 4, g14::COMPILE_LIGHTS.as_ptr().cast());
                (gl.uniform4fv)(gl.uloc(prog, c"uA"), 1, a.as_ptr());
                (gl.uniform4fv)(gl.uloc(prog, c"uB"), 1, b.as_ptr());
            }
            rect(gl, gl.uloc(prog, c"uRect"), [i as i32 * (W / 2), 0, W / 2, H]);
            unsafe { (gl.delete_program)(prog) };
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_textures)(1, &self.tex);
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- tex_minify ----

const MINIFY_FS: &str = "
uniform sampler2D uFar;
uniform sampler2D uNear;
uniform vec4 uShift;
void main() {
    vec2 uv = (gl_FragCoord.xy * 1.5 + uShift.xy) / vec2(1024.0, 768.0);
    FRAG = vec4((TEX(uFar, uv).rgb + TEX(uNear, uv).rgb) * 0.5, 1.0);
}
";

struct Minify {
    prog: GLuint,
    u_rect: GLint,
    u_shift: GLint,
    textures: [GLuint; 2],
    vbo: GLuint,
}

impl Minify {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (prog, u_rect) = rect_program(ctx, MINIFY_FS)?;
        samplers(gl, prog, &[c"uFar", c"uNear"]);
        unsafe {
            (gl.active_texture)(GL_TEXTURE0);
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
        }
        let textures = [0, 1].map(|picture| {
            let data = g14::big_data(picture);
            new_texture(ctx, Texels::Rgba8, g14::BIG, Some(&data), GL_LINEAR, GL_CLAMP_TO_EDGE)
        });
        Ok(Self { prog, u_rect, u_shift: gl.uloc(prog, c"uShift"), textures, vbo: corners(gl) })
    }
}

impl Scene for Minify {
    fn per_pass(&self) -> f64 {
        f64::from(W * H) / 1e6
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let [x, y] = if probe { g14::MINIFY_PROBE } else { g14::minify_shift(seq) }.map(|v| v as f32);
        clear(gl);
        bind_texture(gl, 1, self.textures[1]);
        bind_texture(gl, 0, self.textures[0]);
        begin(gl, self.prog, self.vbo);
        unsafe { (gl.uniform4fv)(self.u_shift, 1, [x, y, 0.0, 0.0].as_ptr()) };
        rect(gl, self.u_rect, WHOLE);
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(2, self.textures.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- state_churn ----

const STATE_FS: &str = "
uniform sampler2D uTex;
uniform vec4 uRect;
uniform float uTimes;
void main() {
    vec2 uv = (gl_FragCoord.xy - uRect.xy) / uRect.zw;
    FRAG = vec4(TEX(uTex, uv * uTimes).rgb, 1.0);
}
";

struct StateChurn {
    prog: GLuint,
    u_rect: GLint,
    u_times: GLint,
    textures: Vec<GLuint>,
    vbo: GLuint,
}

impl StateChurn {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (prog, u_rect) = rect_program(ctx, STATE_FS)?;
        samplers(gl, prog, &[c"uTex"]);
        unsafe {
            (gl.active_texture)(GL_TEXTURE0);
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
        }
        let texture = |i| {
            let data = g14::state_data(i);
            new_texture(ctx, Texels::Rgba8, [g14::STATE_TEXELS; 2], Some(&data), GL_NEAREST, GL_REPEAT)
        };
        let textures = (0..g14::STATE_TEXTURES).map(texture).collect();
        Ok(Self { prog, u_rect, u_times: gl.uloc(prog, c"uTimes"), textures, vbo: corners(gl) })
    }
}

impl Scene for StateChurn {
    fn per_pass(&self) -> f64 {
        cells::CELLS as f64 / 1e3
    }
    /// Every draw names all of its state, like an engine that does not keep track.
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let shift = if probe { 0 } else { seq as usize % 16 + 1 };
        clear_rgba(gl, cpu_ref::CLEAR_BG, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        begin(gl, self.prog, self.vbo);
        unsafe {
            (gl.active_texture)(GL_TEXTURE0);
            (gl.enable)(GL_SCISSOR_TEST);
            (gl.enable)(GL_DEPTH_TEST);
            (gl.enable)(GL_STENCIL_TEST);
        }
        for cell in 0..cells::CELLS {
            let kind = g14::state_kind(cell);
            let (x, y) = (cell as i32 % cells::COLS * cells::CELL, cell as i32 / cells::COLS * cells::CELL);
            let (left, low) = (x + g14::STATE_RECT[0], y + g14::STATE_RECT[1]);
            let (width, height) = match kind {
                StateKind::LeftHalf => (8, 16),
                StateKind::LowerHalf => (16, 8),
                _ => (16, 16),
            };
            let depth = if kind == StateKind::Behind { GL_GREATER } else { GL_LESS };
            let wrap = match kind {
                StateKind::Wrapped(1) => GL_CLAMP_TO_EDGE,
                StateKind::Wrapped(2) => GL_MIRRORED_REPEAT,
                _ => GL_REPEAT,
            };
            let times = if matches!(kind, StateKind::Wrapped(_)) { 2.0 } else { 1.0 };
            unsafe {
                (gl.scissor)(left, low, width, height);
                (gl.depth_func)(depth);
                (gl.stencil_func_separate)(GL_FRONT_AND_BACK, GL_EQUAL, (kind == StateKind::Masked) as GLint, 0xFF);
                (gl.stencil_op_separate)(GL_FRONT_AND_BACK, GL_KEEP, GL_KEEP, GL_INCR);
                if kind == StateKind::Added {
                    (gl.enable)(GL_BLEND);
                    (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
                    (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
                } else {
                    (gl.disable)(GL_BLEND);
                }
                (gl.bind_texture)(GL_TEXTURE_2D, self.textures[g14::state_texture(cell, shift)]);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap as GLint);
                (gl.uniform1f)(self.u_times, times);
            }
            rect(gl, self.u_rect, [left, low, 16, 16]);
        }
        unsafe {
            (gl.disable)(GL_SCISSOR_TEST);
            (gl.disable)(GL_DEPTH_TEST);
            (gl.disable)(GL_STENCIL_TEST);
            (gl.disable)(GL_BLEND);
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_textures)(self.textures.len() as GLsizei, self.textures.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- client_arrays ----

/// Takes places and colors from `at`, an address or the offset in a buffer.
fn vertices_at(gl: &GlFns, at: usize) {
    unsafe {
        (gl.vertex_attrib_pointer)(0, 2, GL_SHORT, GL_FALSE, 8, at as *const c_void);
        (gl.vertex_attrib_pointer)(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 8, (at + 4) as *const c_void);
    }
}

fn colored_program(ctx: &GlContext, scale: &str, extra: &str, fs: &str) -> Result<GLuint, String> {
    program(ctx, &COLORED_VS.replace("SCALE", scale).replace("EXTRA", extra), fs)
}

struct ClientArrays {
    prog: GLuint,
    vertices: Vec<Vertex>,
    /// The first vertex of each cell, and behind the last one.
    first: Vec<usize>,
    /// Buffers for vertices and indices where programs cannot hand over their memory.
    buffers: Option<[GLuint; 2]>,
}

/// Two triangles from the corners of a rectangle.
const ARRAY_INDICES: [u16; 6] = [0, 1, 2, 0, 2, 3];

impl ClientArrays {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (mut vertices, mut first) = (Vec::new(), Vec::new());
        for cell in 0..cells::CELLS {
            first.push(vertices.len());
            let (x, y) = (cell as i32 % cells::COLS * cells::CELL, cell as i32 / cells::COLS * cells::CELL);
            let [x0, y0, x1, y1] = g14::ARRAY_RECTS[cell % 3];
            let middle = (x0 + x1) / 2;
            let corners: &[(i32, i32)] = match cell % 3 {
                1 => &[(x0, y0), (x0, y1), (middle, y0), (middle, y1), (x1, y0), (x1, y1)],
                _ => &[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
            };
            vertices.extend(corners.iter().map(|(cx, cy)| vertex(x + cx, y + cy, [0; 3])));
        }
        first.push(vertices.len());
        let buffers = (WEBGL || ctx.dialect.is_gl33()).then(|| {
            let mut vbo = 0;
            unsafe { (gl.gen_buffers)(1, &mut vbo) };
            [vbo, static_buffer(gl, GL_ELEMENT_ARRAY_BUFFER, bytes_of(&ARRAY_INDICES))]
        });
        Ok(Self { prog: colored_program(ctx, "1.0", "", COLORED_FS)?, vertices, first, buffers })
    }
}

impl Scene for ClientArrays {
    fn per_pass(&self) -> f64 {
        cells::CELLS as f64 / 1e3
    }
    fn mode(&self) -> TestMode {
        if self.buffers.is_some() {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let shift = if probe { 0 } else { seq as usize % (cells::SHIFTS - 1) + 1 };
        for cell in 0..cells::CELLS {
            let [r, g, b] = cells::cell_colors()[cell + shift];
            self.vertices[self.first[cell]..self.first[cell + 1]].iter_mut().for_each(|v| v.1 = [r, g, b, 255]);
        }
        clear(gl);
        let (mut base, mut indices) = (self.vertices.as_ptr() as usize, ARRAY_INDICES.as_ptr() as usize);
        unsafe {
            (gl.use_program)(self.prog);
            if let Some([vbo, ebo]) = self.buffers {
                (base, indices) = (0, 0);
                let bytes = bytes_of(&self.vertices);
                (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
                (gl.buffer_data)(GL_ARRAY_BUFFER, bytes.len() as GLsizeiptr, bytes.as_ptr().cast(), GL_STREAM_DRAW);
                (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            } else {
                // Only the vertex array with the name 0 takes addresses.
                if let Some(bind) = gl.bind_vertex_array.filter(|_| ctx.default_vao != 0) {
                    bind(0);
                }
                (gl.bind_buffer)(GL_ARRAY_BUFFER, 0);
                (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, 0);
            }
            (gl.enable_vertex_attrib_array)(0);
            (gl.enable_vertex_attrib_array)(1);
            for (cell, first) in self.first[..cells::CELLS].iter().enumerate() {
                vertices_at(gl, base + first * 8);
                match cell % 3 {
                    0 => (gl.draw_arrays)(GL_TRIANGLE_FAN, 0, 4),
                    1 => (gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 6),
                    _ => (gl.draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, indices as *const c_void),
                }
            }
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
            if let Some(bind) = gl.bind_vertex_array.filter(|_| ctx.default_vao != 0) {
                bind(ctx.default_vao);
            }
        }
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            if let Some(buffers) = self.buffers {
                (gl.delete_buffers)(2, buffers.as_ptr());
            }
        }
    }
}

// ---- geom_points_lines ----

struct PointsLines {
    points: GLuint,
    lines: GLuint,
    vbo: GLuint,
    vertices: Vec<Vertex>,
    desktop: bool,
}

impl PointsLines {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let mut vbo = 0;
        unsafe { (gl.gen_buffers)(1, &mut vbo) };
        let fs = "VARY vec4 vColor; void main() { FRAG = gl_PointCoord.x < 0.5 ? vColor : vColor.gbra; }";
        Ok(Self {
            points: colored_program(ctx, "0.25", &format!("gl_PointSize = {}.0;", g14::POINT_SIZE), fs)?,
            lines: colored_program(ctx, "0.25", "", COLORED_FS)?,
            vbo,
            vertices: Vec::new(),
            desktop: ctx.dialect.is_gl33(),
        })
    }
}

impl Scene for PointsLines {
    fn per_pass(&self) -> f64 {
        g14::prims() as f64 / 1e6
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let shift = if probe { 0 } else { seq as usize % (cells::SHIFTS - 1) + 1 };
        let starts = g14::prim_vertices(shift, &mut self.vertices);
        let bytes = bytes_of(&self.vertices);
        clear(gl);
        unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.vbo);
            (gl.buffer_data)(GL_ARRAY_BUFFER, bytes.len() as GLsizeiptr, bytes.as_ptr().cast(), GL_STREAM_DRAW);
            (gl.enable_vertex_attrib_array)(0);
            (gl.enable_vertex_attrib_array)(1);
            vertices_at(gl, 0);
            if self.desktop {
                (gl.enable)(PROGRAM_POINT_SIZE);
            }
            for (mode, prog, starts) in [(POINTS, self.points, &starts[0]), (LINES, self.lines, &starts[1])] {
                (gl.use_program)(prog);
                for row in starts.windows(2) {
                    (gl.draw_arrays)(mode, row[0] as GLint, (row[1] - row[0]) as GLsizei);
                }
            }
            if self.desktop {
                (gl.disable)(PROGRAM_POINT_SIZE);
            }
            (gl.disable_vertex_attrib_array)(0);
            (gl.disable_vertex_attrib_array)(1);
        }
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.points);
            (gl.delete_program)(self.lines);
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- fbo_copy_grab ----

const GRAB_START_FS: &str = "
uniform float uShift;
void main() {
    vec2 p = floor(gl_FragCoord.xy);
    FRAG = vec4(p.x * 3.0, p.y * 3.0, p.x + p.y + uShift, 255.0) / 255.0;
}
";
const GRAB_FS: &str = "
uniform sampler2D uTex;
uniform vec4 uRect;
void main() {
    vec3 c = TEX(uTex, (gl_FragCoord.xy - uRect.xy) / uRect.zw).rgb;
    FRAG = vec4(c.gb, 1.0 - c.r, 1.0);
}
";

struct CopyGrab {
    start: (GLuint, GLint, GLint),
    next: (GLuint, GLint),
    tex: GLuint,
    vbo: GLuint,
}

impl CopyGrab {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (start, u_rect) = rect_program(ctx, GRAB_START_FS)?;
        let next = rect_program(ctx, GRAB_FS)?;
        samplers(gl, next.0, &[c"uTex"]);
        unsafe { (gl.active_texture)(GL_TEXTURE0) };
        let size = g14::GRAB.map(|v| v as usize);
        Ok(Self {
            start: (start, u_rect, gl.uloc(start, c"uShift")),
            next,
            tex: new_texture(ctx, Texels::Rgba8, size, None, GL_NEAREST, GL_CLAMP_TO_EDGE),
            vbo: corners(gl),
        })
    }
}

impl Scene for CopyGrab {
    fn per_pass(&self) -> f64 {
        g14::GRABS as f64 / 1e3
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let shift = if probe { 0.0 } else { (seq % 64 + 1) as f32 };
        clear(gl);
        begin(gl, self.start.0, self.vbo);
        unsafe { (gl.uniform1f)(self.start.2, shift) };
        rect(gl, self.start.1, g14::grab_rect(0));
        bind_texture(gl, 0, self.tex);
        unsafe { (gl.use_program)(self.next.0) };
        for tile in 1..=g14::GRABS {
            let [x, y, w, h] = g14::grab_rect(tile - 1);
            unsafe { (gl.copy_tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, x, y, w, h) };
            rect(gl, self.next.1, g14::grab_rect(tile));
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.start.0);
            (gl.delete_program)(self.next.0);
            (gl.delete_textures)(1, &self.tex);
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- fbo_shadow_map ----

const CASTER_VS: &str = "
ATTR vec3 aPos;
VARY float vDepth;
void main() {
    vDepth = aPos.z;
    gl_Position = vec4(aPos.xy / 512.0 - 1.0, aPos.z * 2.0 - 1.0, 1.0);
}
";
/// OpenGL ES 2.0 has no depth textures of its own, so programs spread the depth over four bytes.
const PACK_FS: &str = "
VARY float vDepth;
void main() {
    vec4 p = fract(vDepth * vec4(1.0, 255.0, 65025.0, 16581375.0));
    FRAG = p - p.yzww * vec4(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0, 0.0);
}
";
const UNPACK_FS: &str = "
uniform sampler2D uMap;
uniform vec4 uColor;
void main() {
    vec4 p = TEX(uMap, gl_FragCoord.xy * 1.6 / 1024.0);
    float depth = dot(p, vec4(1.0, 1.0 / 255.0, 1.0 / 65025.0, 1.0 / 16581375.0));
    FRAG = depth >= 0.5 ? uColor : uColor.gbra;
}
";
const COMPARE_FS: &str = "
uniform highp sampler2DShadow uMap;
uniform vec4 uColor;
void main() {
    float lit = texture(uMap, vec3(gl_FragCoord.xy * 1.6 / 1024.0, 0.5));
    FRAG = lit > 0.5 ? uColor : uColor.gbra;
}
";

struct ShadowMap {
    caster: GLuint,
    receiver: (GLuint, GLint, GLint),
    map: GLuint,
    fbo: GLuint,
    /// The depth beside a map that holds colors.
    depth: Option<GLuint>,
    casters: GLuint,
    count: GLsizei,
    vbo: GLuint,
    polygon_offset: unsafe extern "system" fn(GLfloat, GLfloat),
}

impl ShadowMap {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (es2, size) = (ctx.dialect.is_es2(), g14::SHADOW_SIZE);
        let caster = program(ctx, CASTER_VS, if es2 { PACK_FS } else { "void main() {}" })?;
        let (receiver, u_rect) = rect_program(ctx, if es2 { UNPACK_FS } else { COMPARE_FS })?;
        samplers(gl, receiver, &[c"uMap"]);
        let vertices = g14::caster_vertices();
        unsafe { (gl.active_texture)(GL_TEXTURE0) };
        let (map, fbo, depth) = if es2 {
            let map = new_texture(ctx, Texels::Rgba8, [size as usize; 2], None, GL_NEAREST, GL_CLAMP_TO_EDGE);
            let fbo = framebuffer(gl, map)?;
            let mut depth = 0;
            let status = unsafe {
                (gl.gen_renderbuffers)(1, &mut depth);
                (gl.bind_renderbuffer)(GL_RENDERBUFFER, depth);
                (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, size, size);
                (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
                (gl.check_framebuffer_status)(GL_FRAMEBUFFER)
            };
            complete(status)?;
            (map, fbo, Some(depth))
        } else {
            let (map, fbo) = Self::depth_texture(gl)?;
            (map, fbo, None)
        };
        Ok(Self {
            caster,
            receiver: (receiver, u_rect, gl.uloc(receiver, c"uColor")),
            map,
            fbo,
            depth,
            casters: static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&vertices)),
            count: vertices.len() as GLsizei,
            vbo: corners(gl),
            polygon_offset: load!(ctx, "glPolygonOffset"),
        })
    }

    /// A texture with depths that compares when it is read, and a framebuffer with nothing else.
    fn depth_texture(gl: &GlFns) -> Result<(GLuint, GLuint), String> {
        let (size, target) = (g14::SHADOW_SIZE, GL_TEXTURE_2D);
        let (mut map, mut fbo) = (0, 0);
        let status = unsafe {
            (gl.gen_textures)(1, &mut map);
            (gl.bind_texture)(target, map);
            for (name, value) in [
                (GL_TEXTURE_MIN_FILTER, GL_NEAREST),
                (GL_TEXTURE_MAG_FILTER, GL_NEAREST),
                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE),
                (GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL),
            ] {
                (gl.tex_parameteri)(target, name, value as GLint);
            }
            let (internal, format) = (GL_DEPTH_COMPONENT24 as GLint, GL_DEPTH_COMPONENT);
            (gl.tex_image_2d)(target, 0, internal, size, size, 0, format, GL_UNSIGNED_INT, null());
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, target, map, 0);
            if let (Some(draw), Some(read)) = (gl.draw_buffers, gl.read_buffer) {
                draw(1, [GL_NONE].as_ptr());
                read(GL_NONE);
            }
            (gl.check_framebuffer_status)(GL_FRAMEBUFFER)
        };
        complete(status)?;
        Ok((map, fbo))
    }
}

impl Scene for ShadowMap {
    fn per_pass(&self) -> f64 {
        g14::shadow_mpixels()
    }
    fn mode(&self) -> TestMode {
        if self.depth.is_some() {
            TestMode::Reduced
        } else {
            TestMode::Core
        }
    }
    fn draw(&mut self, ctx: &GlContext, target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let (size, colors) = (g14::SHADOW_SIZE, self.depth.is_some());
        target_of(gl, self.fbo, size, size);
        unsafe {
            (gl.enable)(GL_DEPTH_TEST);
            (gl.depth_func)(GL_LESS);
            (gl.enable)(POLYGON_OFFSET_FILL);
            (self.polygon_offset)(1.0, 1.0);
            clear_rgba(gl, [255; 4], GL_DEPTH_BUFFER_BIT | if colors { GL_COLOR_BUFFER_BIT } else { 0 });
            (gl.use_program)(self.caster);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.casters);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 3, GL_FLOAT, GL_FALSE, 0, null());
            (gl.draw_arrays)(GL_TRIANGLES, 0, self.count);
            (gl.disable)(POLYGON_OFFSET_FILL);
            (gl.disable)(GL_DEPTH_TEST);
        }
        target_of(gl, target, W, H);
        clear(gl);
        bind_texture(gl, 0, self.map);
        begin(gl, self.receiver.0, self.vbo);
        let dark = if probe { 1.0 } else { 1.0 - (seq % 16) as f32 / 64.0 };
        for tile in 0..48 {
            let c = color(g14::shadow_color(tile as usize)).map(|v| v * dark);
            unsafe { (gl.uniform4fv)(self.receiver.2, 1, c.as_ptr()) };
            rect(gl, self.receiver.1, [tile % 8 * 80, tile / 8 * 80, 80, 80]);
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.caster);
            (gl.delete_program)(self.receiver.0);
            (gl.delete_framebuffers)(1, &self.fbo);
            (gl.delete_textures)(1, &self.map);
            (gl.delete_buffers)(2, [self.casters, self.vbo].as_ptr());
            if let Some(depth) = self.depth {
                (gl.delete_renderbuffers)(1, &depth);
            }
        }
    }
}

// ---- fbo_hdr_blend ----

const LIGHT_FS: &str = "
uniform sampler2D uTex;
uniform float uStrength;
void main() {
    FRAG = vec4(TEX(uTex, (floor(gl_FragCoord.xy / 80.0) + 0.5) / vec2(8.0, 6.0)).rgb * uStrength, 1.0);
}
";
const HALF_FS: &str = "
uniform sampler2D uFull;
void main() { FRAG = vec4(texelFetch(uFull, ivec2(gl_FragCoord.xy) * 2, 0).rgb, 1.0); }
";
const TONE_FS: &str = "
uniform sampler2D uFull;
uniform sampler2D uHalf;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = p.x < 320 ? texelFetch(uHalf, p / 2, 0).rgb : texelFetch(uFull, p, 0).rgb;
    FRAG = vec4(c / (1.0 + c), 1.0);
}
";

struct HdrBlend {
    /// Adds a layer, makes the small picture, and maps both to the screen.
    progs: [(GLuint, GLint); 3],
    u_strength: GLint,
    layers: Vec<GLuint>,
    /// The full picture and the small one.
    targets: [(GLuint, GLuint); 2],
    vbo: GLuint,
}

impl HdrBlend {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        if !ctx.dialect.is_gl33() && !has_extension_token(&ctx.extensions, "GL_EXT_color_buffer_float") {
            return Err(format!("{CAP_PREFIX}GL_EXT_color_buffer_float is missing"));
        }
        let progs = [rect_program(ctx, LIGHT_FS)?, rect_program(ctx, HALF_FS)?, rect_program(ctx, TONE_FS)?];
        samplers(gl, progs[0].0, &[c"uTex"]);
        samplers(gl, progs[1].0, &[c"uFull"]);
        samplers(gl, progs[2].0, &[c"uFull", c"uHalf"]);
        unsafe {
            (gl.active_texture)(GL_TEXTURE0);
            (gl.pixel_storei)(GL_UNPACK_ALIGNMENT, 4);
        }
        let layer = |i| {
            let data = g14::hdr_data(i);
            let data = Some(bytes_of(&data));
            new_texture(ctx, Texels::Rgba16f, g14::HDR_TILES, data, GL_NEAREST, GL_CLAMP_TO_EDGE)
        };
        let layers = (0..g14::HDR_LAYERS).map(layer).collect();
        let picture = |t, size| new_texture(ctx, t, size, None, GL_NEAREST, GL_CLAMP_TO_EDGE);
        let full = picture(Texels::Rgba16f, [W as usize, H as usize]);
        let small = picture(Texels::Rg11b10f, [W as usize / 2, H as usize / 2]);
        Ok(Self {
            progs,
            u_strength: gl.uloc(progs[0].0, c"uStrength"),
            layers,
            targets: [(full, framebuffer(gl, full)?), (small, framebuffer(gl, small)?)],
            vbo: corners(gl),
        })
    }
}

impl Scene for HdrBlend {
    fn per_pass(&self) -> f64 {
        g14::hdr_mpixels()
    }
    fn draw(&mut self, ctx: &GlContext, target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let [light, half, tone] = self.progs;
        let [(full, full_fbo), (small, small_fbo)] = self.targets;
        let strength = if probe { 1.0 } else { 1.0 + (seq % 16 + 1) as f32 / 16.0 };
        target_of(gl, full_fbo, W, H);
        clear_rgba(gl, [0, 0, 0, 255], GL_COLOR_BUFFER_BIT);
        begin(gl, light.0, self.vbo);
        unsafe {
            (gl.uniform1f)(self.u_strength, strength);
            (gl.enable)(GL_BLEND);
            (gl.blend_equation_separate)(GL_FUNC_ADD, GL_FUNC_ADD);
            (gl.blend_func_separate)(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
        }
        for &layer in &self.layers {
            bind_texture(gl, 0, layer);
            rect(gl, light.1, WHOLE);
        }
        unsafe { (gl.disable)(GL_BLEND) };
        bind_texture(gl, 0, full);
        target_of(gl, small_fbo, W / 2, H / 2);
        clear_rgba(gl, [0, 0, 0, 255], GL_COLOR_BUFFER_BIT);
        unsafe { (gl.use_program)(half.0) };
        rect(gl, half.1, WHOLE);
        target_of(gl, target, W, H);
        clear(gl);
        bind_texture(gl, 1, small);
        bind_texture(gl, 0, full);
        unsafe { (gl.use_program)(tone.0) };
        rect(gl, tone.1, WHOLE);
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            for (prog, _) in self.progs {
                (gl.delete_program)(prog);
            }
            for (tex, fbo) in self.targets {
                (gl.delete_framebuffers)(1, &fbo);
                (gl.delete_textures)(1, &tex);
            }
            (gl.delete_textures)(self.layers.len() as GLsizei, self.layers.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- ubo_stream ----

/// Each draw takes this block: a color, a rectangle, and what else a material has.
const BLOCK: &str = "layout(std140) uniform Block { vec4 uColor; vec4 uRect; vec4 uMore[6]; };\n";
const BLOCK_BYTES: usize = 128;
/// From block to block in the ring. No driver asks for more.
const BLOCK_STEP: usize = 256;
/// A way gets a quarter of the cells.
const RING_BLOCKS: usize = cells::CELLS / 4;

type BindRange = unsafe extern "system" fn(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);

struct UboStream {
    prog: GLuint,
    /// A buffer for each way to hand over a block.
    blocks: [GLuint; 4],
    bind_range: BindRange,
    vbo: GLuint,
}

impl UboStream {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (Some(index), Some(binding)) = (gl.get_uniform_block_index, gl.uniform_block_binding) else {
            return Err(format!("{CAP_PREFIX}uniform blocks are missing"));
        };
        if gl.map_buffer_range.is_none() || gl.unmap_buffer.is_none() || gl.bind_buffer_base.is_none() {
            return Err(format!("{CAP_PREFIX}glMapBufferRange is missing"));
        }
        let vs = format!("{BLOCK}{}", RECT_VS.replace("uniform vec4 uRect;", ""));
        let fs = format!("{BLOCK}void main() {{ FRAG = uColor + uMore[5] * 0.5; }}");
        let prog = program(ctx, &vs, &fs)?;
        let mut blocks = [0; 4];
        unsafe {
            binding(prog, index(prog, c"Block".as_ptr()), 0);
            (gl.gen_buffers)(4, blocks.as_mut_ptr());
            for (way, &b) in blocks.iter().enumerate() {
                let size = if way == 3 { RING_BLOCKS * BLOCK_STEP } else { BLOCK_BYTES };
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, b);
                (gl.buffer_data)(GL_UNIFORM_BUFFER, size as GLsizeiptr, null(), GL_DYNAMIC_DRAW);
            }
        }
        Ok(Self { prog, blocks, bind_range: load!(ctx, "glBindBufferRange"), vbo: corners(gl) })
    }

    /// Writes a block into a mapped part of the buffer that is bound.
    fn write(gl: &GlFns, at: usize, how: GLbitfield, block: &[f32; BLOCK_BYTES / 4]) {
        let (target, at) = (GL_UNIFORM_BUFFER, at as GLintptr);
        unsafe {
            let p = gl.map_buffer_range.unwrap()(target, at, BLOCK_BYTES as GLsizeiptr, GL_MAP_WRITE_BIT | how);
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(block.as_ptr(), p.cast(), block.len());
                gl.unmap_buffer.unwrap()(target);
            }
        }
    }
}

impl Scene for UboStream {
    fn per_pass(&self) -> f64 {
        cells::CELLS as f64 / 1e3
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let shift = if probe { 0 } else { seq as usize % (cells::SHIFTS - 1) + 1 };
        clear(gl);
        begin(gl, self.prog, self.vbo);
        let (target, size) = (GL_UNIFORM_BUFFER, BLOCK_BYTES as GLsizeiptr);
        let (mut bound, mut ring) = (4, 0);
        for cell in 0..cells::CELLS {
            let (x, y) = (cell as i32 % cells::COLS * cells::CELL, cell as i32 / cells::COLS * cells::CELL);
            let [x0, y0, x1, y1] = g14::block_rect(cell);
            let mut block = [0.0; BLOCK_BYTES / 4];
            block[..4].copy_from_slice(&color(cells::cell_colors()[cell + shift]));
            block[4..8].copy_from_slice(&[x + x0, y + y0, x1 - x0, y1 - y0].map(|v| v as f32));
            let way = g14::block_way(cell);
            unsafe {
                if way != bound {
                    gl.bind_buffer_base.unwrap()(target, 0, self.blocks[way]);
                    bound = way;
                }
                match way {
                    0 => (gl.buffer_sub_data)(target, 0, size, block.as_ptr().cast()),
                    1 => (gl.buffer_data)(target, size, block.as_ptr().cast(), GL_STREAM_DRAW),
                    2 => Self::write(gl, 0, GL_MAP_INVALIDATE_BUFFER_BIT, &block),
                    _ => {
                        // The ring starts with new memory, and then nothing in it is in use.
                        let how = if ring == 0 {
                            GL_MAP_INVALIDATE_BUFFER_BIT
                        } else {
                            MAP_UNSYNCHRONIZED | MAP_INVALIDATE_RANGE
                        };
                        Self::write(gl, ring, how, &block);
                        (self.bind_range)(target, 0, self.blocks[way], ring as GLintptr, size);
                        ring += BLOCK_STEP;
                    }
                }
                (gl.draw_arrays)(GL_TRIANGLE_STRIP, 0, 4);
            }
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_buffers)(4, self.blocks.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- compute_image ----

fn compute_program(ctx: &GlContext, body: &str) -> Result<GLuint, String> {
    let header = if ctx.dialect.is_gl33() {
        "#version 430 core\n"
    } else {
        "#version 310 es\nprecision highp float;\nprecision highp int;\nprecision highp image2D;\n"
    };
    ctx.gl.compile_compute_program(&format!("{header}{body}"))
}

/// Fills the first image.
const IMAGE_FILL: &str = "
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) writeonly uniform image2D uOut;
uniform int uPhase;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec3 v = ivec3(p.x + uPhase, p.x / 3 + p.y, p.y + 3 * uPhase) & 15;
    imageStore(uOut, p, vec4(vec3(v * 16) / 255.0, 1.0));
}
";
/// Mixes each texel with its neighbors.
const IMAGE_BLUR: &str = "
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) readonly uniform image2D uIn;
layout(rgba8, binding = 1) writeonly uniform image2D uOut;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    vec3 c = imageLoad(uIn, p).rgb * 0.5;
    c += imageLoad(uIn, ivec2(max(p.x - 1, 0), p.y)).rgb * 0.125;
    c += imageLoad(uIn, ivec2(min(p.x + 1, 639), p.y)).rgb * 0.125;
    c += imageLoad(uIn, ivec2(p.x, max(p.y - 1, 0))).rgb * 0.125;
    c += imageLoad(uIn, ivec2(p.x, min(p.y + 1, 479))).rgb * 0.125;
    imageStore(uOut, p, vec4(c, 1.0));
}
";
/// Takes a channel into an image of floats.
const IMAGE_TAKE: &str = "
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) readonly uniform image2D uIn;
layout(r32f, binding = 1) writeonly uniform image2D uOut;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    imageStore(uOut, p, vec4(floor(imageLoad(uIn, p).b * 255.0 + 0.5)));
}
";
/// Changes that image in place.
const IMAGE_CHANGE: &str = "
layout(local_size_x = 8, local_size_y = 8) in;
layout(r32f, binding = 0) uniform image2D uBoth;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    imageStore(uBoth, p, vec4(imageLoad(uBoth, p).r * 2.0 + 1.0));
}
";
const IMAGE_SHOW_FS: &str = "
uniform highp sampler2D uMixed;
uniform highp sampler2D uFloats;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    FRAG = vec4(texelFetch(uMixed, p, 0).rg, mod(texelFetch(uFloats, p, 0).r, 256.0) / 255.0, 1.0);
}
";

struct ComputeImage {
    steps: [GLuint; 4],
    u_phase: GLint,
    show: (GLuint, GLint),
    images: [GLuint; 3],
    vbo: GLuint,
}

impl ComputeImage {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let (Some(storage), Some(_), Some(_), Some(_)) =
            (gl.tex_storage_2d, gl.bind_image_texture, gl.dispatch_compute, gl.memory_barrier)
        else {
            return Err(format!("{CAP_PREFIX}commands for compute shaders are missing"));
        };
        let steps = [
            compute_program(ctx, IMAGE_FILL)?,
            compute_program(ctx, IMAGE_BLUR)?,
            compute_program(ctx, IMAGE_TAKE)?,
            compute_program(ctx, IMAGE_CHANGE)?,
        ];
        let show = rect_program(ctx, IMAGE_SHOW_FS)?;
        samplers(gl, show.0, &[c"uMixed", c"uFloats"]);
        let mut images = [0; 3];
        unsafe {
            (gl.active_texture)(GL_TEXTURE0);
            (gl.gen_textures)(3, images.as_mut_ptr());
            for (&image, format) in images.iter().zip([GL_RGBA8, GL_RGBA8, R32F]) {
                (gl.bind_texture)(GL_TEXTURE_2D, image);
                storage(GL_TEXTURE_2D, 1, format, W, H);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as GLint);
                (gl.tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as GLint);
            }
        }
        Ok(Self { steps, u_phase: gl.uloc(steps[0], c"uPhase"), show, images, vbo: corners(gl) })
    }
}

impl Scene for ComputeImage {
    fn per_pass(&self) -> f64 {
        g14::image_mpixels()
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let phase = if probe { g14::IMAGE_PHASE } else { (seq % 8) as i32 };
        let [first, mixed, floats] = self.images;
        let (read, write, both) = (READ_ONLY, GL_WRITE_ONLY, READ_WRITE);
        // What each step binds: unit, image, access and format.
        let steps: [&[(GLuint, GLuint, GLenum, GLenum)]; 4] = [
            &[(0, first, write, GL_RGBA8)],
            &[(0, first, read, GL_RGBA8), (1, mixed, write, GL_RGBA8)],
            &[(0, mixed, read, GL_RGBA8), (1, floats, write, R32F)],
            &[(0, floats, both, R32F)],
        ];
        let group = g14::IMAGE_GROUP;
        unsafe {
            for (&prog, images) in self.steps.iter().zip(steps) {
                (gl.use_program)(prog);
                if prog == self.steps[0] {
                    (gl.uniform1i)(self.u_phase, phase);
                }
                for &(unit, image, access, format) in images {
                    gl.bind_image_texture.unwrap()(unit, image, 0, GL_FALSE, 0, access, format);
                }
                gl.dispatch_compute.unwrap()(W as GLuint / group, H as GLuint / group, 1);
                gl.memory_barrier.unwrap()(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            }
        }
        clear(gl);
        bind_texture(gl, 1, floats);
        bind_texture(gl, 0, mixed);
        begin(gl, self.show.0, self.vbo);
        rect(gl, self.show.1, WHOLE);
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            for prog in self.steps {
                (gl.delete_program)(prog);
            }
            (gl.delete_program)(self.show.0);
            (gl.delete_textures)(3, self.images.as_ptr());
            (gl.delete_buffers)(1, &self.vbo);
        }
    }
}

// ---- compute_dispatches ----

const DISPATCH_CS: &str = "
layout(local_size_x = 8) in;
layout(std430, binding = 0) buffer Words { uint v[]; };
uniform int uStep;
uniform int uSeed;
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint k = uint(uStep);
    uint u = k == 0u ? uint(uSeed) + i * 0x01000193u : v[(k - 1u) * 8u + ((i + 1u) & 7u)];
    v[k * 8u + i] = (u ^ (u >> 13u)) * 0x5BD1E995u + k * 0x9E3779B1u;
}
";
/// A square for each instance, in the color that the shaders left for it.
const INSTANCE_VS: &str = concat!(
    "
ATTR vec2 aPos;
ATTR vec4 aColor;
VARY vec4 vColor;
void main() {
    vec2 p = vec2(gl_InstanceID % 32, gl_InstanceID / 32) * 20.0 + 2.0 + aPos * 16.0;
    vColor = vec4(aColor.rgb, 1.0);
    ",
    place!("0.0"),
    "
}
"
);

struct Dispatches {
    prog: GLuint,
    u_step: GLint,
    u_seed: GLint,
    show: GLuint,
    words: GLuint,
    vbo: GLuint,
}

impl Dispatches {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let all = [gl.dispatch_compute.is_some(), gl.memory_barrier.is_some(), gl.bind_buffer_base.is_some()];
        if all.contains(&false) || gl.draw_arrays_instanced.is_none() || gl.vertex_attrib_divisor.is_none() {
            return Err(format!("{CAP_PREFIX}commands for compute shaders are missing"));
        }
        let prog = compute_program(ctx, DISPATCH_CS)?;
        let zeros = vec![0u32; g14::DISPATCHES * g14::DISPATCH_WORDS];
        Ok(Self {
            prog,
            u_step: gl.uloc(prog, c"uStep"),
            u_seed: gl.uloc(prog, c"uSeed"),
            show: program(ctx, INSTANCE_VS, COLORED_FS)?,
            words: static_buffer(gl, GL_SHADER_STORAGE_BUFFER, bytes_of(&zeros)),
            vbo: corners(gl),
        })
    }
}

impl Scene for Dispatches {
    fn per_pass(&self) -> f64 {
        g14::DISPATCHES as f64 / 1e3
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, seq: u64, probe: bool) {
        let gl = &ctx.gl;
        let seed = if probe { g14::DISPATCH_SEED } else { (seq % 4096) as u32 };
        let barrier = gl.memory_barrier.unwrap();
        unsafe {
            (gl.use_program)(self.prog);
            gl.bind_buffer_base.unwrap()(GL_SHADER_STORAGE_BUFFER, 0, self.words);
            (gl.uniform1i)(self.u_seed, seed as GLint);
            for step in 0..g14::DISPATCHES {
                (gl.uniform1i)(self.u_step, step as GLint);
                gl.dispatch_compute.unwrap()(1, 1, 1);
                barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
            barrier(VERTEX_ATTRIB_BARRIER);
            clear(gl);
            begin(gl, self.show, self.vbo);
            let divisor = gl.vertex_attrib_divisor.unwrap();
            (gl.bind_buffer)(GL_ARRAY_BUFFER, self.words);
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 4, null());
            divisor(1, 1);
            gl.draw_arrays_instanced.unwrap()(GL_TRIANGLE_STRIP, 0, 4, cells::CELLS as GLsizei);
            divisor(1, 0);
            (gl.disable_vertex_attrib_array)(1);
        }
        done(gl);
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.prog);
            (gl.delete_program)(self.show);
            (gl.delete_buffers)(2, [self.words, self.vbo].as_ptr());
        }
    }
}

// ---- transform_feedback ----

const MOVE_VS: &str = "
in vec4 aState;
out vec4 vState;
void main() {
    vState = vec4(mod(aState.xy + aState.zw, vec2(640.0, 480.0)), aState.zw);
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
";
const PARTICLE_VS: &str = concat!(
    "
in vec4 aState;
in vec4 aColor;
out vec4 vColor;
void main() {
    vec2 p = aState.xy;
    vColor = aColor;
    gl_PointSize = 4.0;
    ",
    place!("0.0"),
    "
}
"
);

/// Commands for transform feedback: where it writes, when it starts and when it ends.
type Capture = (BindRange, unsafe extern "system" fn(GLenum), unsafe extern "system" fn());

struct Feedback {
    mover: GLuint,
    show: GLuint,
    /// Place and speed of all particles. Each step reads one and writes the other.
    states: [GLuint; 2],
    colors: GLuint,
    capture: Capture,
    desktop: bool,
}

impl Feedback {
    const STATE: usize = 16;

    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = &ctx.gl;
        let varyings: unsafe extern "system" fn(GLuint, GLsizei, *const *const std::ffi::c_char, GLenum) =
            load!(ctx, "glTransformFeedbackVaryings");
        let (vs_header, fs_header) = (sh::vs_es3_raw_header(ctx.dialect), sh::fs_es3_raw_header(ctx.dialect));
        let nothing = format!("{fs_header}out vec4 color; void main() {{ color = vec4(0.0); }}");
        let mover = unsafe {
            let prog = (gl.create_program)();
            for (kind, text) in [(GL_VERTEX_SHADER, format!("{vs_header}{MOVE_VS}")), (GL_FRAGMENT_SHADER, nothing)] {
                let shader = gl.compile_shader(kind, &text)?;
                (gl.attach_shader)(prog, shader);
                (gl.delete_shader)(shader);
            }
            (gl.bind_attrib_location)(prog, 0, c"aState".as_ptr());
            varyings(prog, 1, &c"vState".as_ptr(), INTERLEAVED_ATTRIBS);
            (gl.link_program)(prog);
            let mut ok = 0;
            (gl.get_programiv)(prog, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                return Err("a program with transform feedback does not link".into());
            }
            prog
        };
        let fs = format!("{fs_header}in vec4 vColor; out vec4 color; void main() {{ color = vColor; }}");
        let vs = format!("{vs_header}{PARTICLE_VS}");
        let bytes = |i| {
            let [r, g, b] = g14::particle_color(i);
            [r, g, b, 255]
        };
        let colors: Vec<[u8; 4]> = (0..g14::SYSTEMS * g14::PARTICLES).map(bytes).collect();
        let start = g14::particles();
        Ok(Self {
            mover,
            show: gl.compile_program(&vs, &fs, &[(0, "aState"), (1, "aColor")])?,
            states: [0, 1].map(|_| static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&start))),
            colors: static_buffer(gl, GL_ARRAY_BUFFER, bytes_of(&colors)),
            capture: (
                load!(ctx, "glBindBufferRange"),
                load!(ctx, "glBeginTransformFeedback"),
                load!(ctx, "glEndTransformFeedback"),
            ),
            desktop: ctx.dialect.is_gl33(),
        })
    }

    /// Moves each system, one at a time, and draws it if asked for.
    fn step(&mut self, gl: &GlFns, show: bool) {
        let [from, to] = self.states;
        let (bind_range, start, end) = self.capture;
        let (target, count) = (TRANSFORM_FEEDBACK_BUFFER, g14::PARTICLES as GLsizei);
        let state = |buffer, first: usize| unsafe {
            (gl.bind_buffer)(GL_ARRAY_BUFFER, buffer);
            (gl.vertex_attrib_pointer)(0, 4, GL_FLOAT, GL_FALSE, 0, (first * Self::STATE) as *const c_void);
        };
        unsafe {
            (gl.enable_vertex_attrib_array)(0);
            for system in 0..g14::SYSTEMS {
                let first = system * g14::PARTICLES;
                let (at, size) = ((first * Self::STATE) as GLintptr, (g14::PARTICLES * Self::STATE) as GLsizeiptr);
                (gl.use_program)(self.mover);
                state(from, first);
                bind_range(target, 0, to, at, size);
                (gl.enable)(RASTERIZER_DISCARD);
                start(POINTS);
                (gl.draw_arrays)(POINTS, 0, count);
                end();
                (gl.disable)(RASTERIZER_DISCARD);
                if show {
                    (gl.use_program)(self.show);
                    state(to, first);
                    (gl.bind_buffer)(GL_ARRAY_BUFFER, self.colors);
                    (gl.enable_vertex_attrib_array)(1);
                    let colors = (first * 4) as *const c_void;
                    (gl.vertex_attrib_pointer)(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, colors);
                    (gl.draw_arrays)(POINTS, 0, count);
                    (gl.disable_vertex_attrib_array)(1);
                }
            }
            (gl.disable_vertex_attrib_array)(0);
        }
        self.states = [to, from];
    }
}

impl Scene for Feedback {
    fn per_pass(&self) -> f64 {
        (g14::SYSTEMS * g14::PARTICLES) as f64 / 1e3
    }
    fn draw(&mut self, ctx: &GlContext, _target: GLuint, _seq: u64, probe: bool) {
        let gl = &ctx.gl;
        clear(gl);
        if self.desktop {
            unsafe { (gl.enable)(PROGRAM_POINT_SIZE) };
        }
        if probe {
            let start = g14::particles();
            let bytes = bytes_of(&start);
            unsafe {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, self.states[0]);
                (gl.buffer_sub_data)(GL_ARRAY_BUFFER, 0, bytes.len() as GLsizeiptr, bytes.as_ptr().cast());
            }
            (1..g14::PARTICLE_STEPS).for_each(|_| self.step(gl, false));
        }
        self.step(gl, true);
        if self.desktop {
            unsafe { (gl.disable)(PROGRAM_POINT_SIZE) };
        }
    }
    fn destroy(&mut self, gl: &GlFns) {
        unsafe {
            (gl.delete_program)(self.mover);
            (gl.delete_program)(self.show);
            (gl.delete_buffers)(3, [self.states[0], self.states[1], self.colors].as_ptr());
        }
    }
}
