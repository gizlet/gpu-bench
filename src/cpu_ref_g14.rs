//! What the frames of three groups have to look like: G14 "Loading & sync",
//! G15 "Everyday draw paths" and G16 "Compute & feedback". They hold what games
//! do all the time beside drawing: load textures, wait for the GPU, compile
//! shaders, change state, move particles.
//!
//! Shapes lie on whole pixels and nearly all colors are bytes that no step has
//! to round, so a driver has little room. The y axis starts at the first row
//! that a readback returns, like in `cpu_ref_g13`.

use crate::api::GraphicsApi;
use crate::cpu_ref::{srgb_u8_to_linear, verify_rgb_frame, CLEAR_BG, H, W};
use crate::cpu_ref_g13::{cell_colors, CELL, CELLS, COLS, PIPELINE_RECTS};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

const BG: [u8; 3] = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];

pub fn verify(id: FullTestId, rgba: &[u8], chain_ok: bool, api: GraphicsApi) -> CheckSummary {
    verify_rgb_frame(id.tolerance_for(api), rgba, chain_ok, |x, y| pixel(id, api, x, y))
}

fn pixel(id: FullTestId, api: GraphicsApi, x: i32, y: i32) -> [u8; 3] {
    match id {
        FullTestId::TexLoadFormats => formats_pixel(api, x, y),
        FullTestId::TexLoadMipmaps => mipmaps_pixel(api, x, y),
        FullTestId::TexStreamFrame => stream_pixel(x, y),
        FullTestId::FboReadback => readback_pixel(x, y),
        FullTestId::GpuRoundtrip => roundtrip_pixel(x, y),
        FullTestId::ShaderCompile => compile_pixel(x, y),
        FullTestId::TexMinify => minify_pixel(x, y),
        FullTestId::StateChurn => state_pixel(x, y),
        FullTestId::ClientArrays => arrays_pixel(x, y),
        FullTestId::GeomPointsLines => prims_pixel(x, y),
        FullTestId::FboCopyGrab => grab_pixel(x, y),
        FullTestId::FboShadowMap => shadow_pixel(x, y),
        FullTestId::FboHdrBlend => hdr_pixel(x, y),
        FullTestId::UboStream => blocks_pixel(x, y),
        FullTestId::ComputeImage => image_pixel(x, y),
        FullTestId::ComputeDispatches => dispatch_pixel(x, y),
        FullTestId::TransformFeedback => particles_pixel(x, y),
        _ => unreachable!("{} is not a test of G14 to G16", id.key()),
    }
}

/// Four bytes that look random and come out the same everywhere.
pub fn noise(x: u32, y: u32, salt: u32) -> [u8; 4] {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ salt.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)).to_le_bytes()
}

/// The cell of a pixel in a grid, and where in the cell the pixel is.
fn grid(x: i32, y: i32, [w, h]: [i32; 2]) -> (usize, i32, i32) {
    ((y / h * (W / w) + x / w) as usize, x % w, y % h)
}

fn inside([x0, y0, x1, y1]: [i32; 4], x: i32, y: i32) -> bool {
    (x0..x1).contains(&x) && (y0..y1).contains(&y)
}

// ---- Texel formats ----

/// How the texels of a loaded texture lie in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texels {
    Rgba8,
    Bgra8,
    Rgb8,
    Srgb8,
    Rgb565,
    Rgba4,
    Rgb5a1,
    /// Luminance with alpha in OpenGL ES 2.0, red and green elsewhere.
    TwoBytes,
    /// Luminance in OpenGL ES 2.0, red elsewhere.
    OneByte,
    /// Only alpha, which only OpenGL ES 2.0 has.
    Alpha,
    Rgb10a2,
    Rgba16f,
    Rg11b10f,
    Rgb9e5,
}

impl Texels {
    /// Adds a texel. Vulkan has its own order of the channels in 16 bits.
    fn encode(self, vulkan: bool, [r, g, b, a]: [u8; 4], out: &mut Vec<u8>) {
        let [r5, g5, b5] = [r, g, b].map(|v| u16::from(v >> 3));
        let [r4, g4, b4, a4] = [r, g, b, a].map(|v| u16::from(v >> 4));
        let a1 = u16::from(a >> 7);
        let small = |bits: u32| move |v: u8| small_float(v >> 2, bits);
        match self {
            Texels::Rgba8 | Texels::Srgb8 => out.extend([r, g, b, a]),
            Texels::Bgra8 => out.extend([b, g, r, a]),
            Texels::Rgb8 => out.extend([r, g, b]),
            Texels::Rgb565 => out.extend((r5 << 11 | u16::from(g >> 2) << 5 | b5).to_ne_bytes()),
            Texels::Rgba4 if vulkan => out.extend((b4 << 12 | g4 << 8 | r4 << 4 | a4).to_ne_bytes()),
            Texels::Rgba4 => out.extend((r4 << 12 | g4 << 8 | b4 << 4 | a4).to_ne_bytes()),
            Texels::Rgb5a1 if vulkan => out.extend((a1 << 15 | r5 << 10 | g5 << 5 | b5).to_ne_bytes()),
            Texels::Rgb5a1 => out.extend((r5 << 11 | g5 << 6 | b5 << 1 | a1).to_ne_bytes()),
            Texels::TwoBytes => out.extend([r, g]),
            Texels::OneByte | Texels::Alpha => out.push(r),
            Texels::Rgb10a2 => {
                let [r, g, b] = [r, g, b].map(|v| u32::from(v) << 2 | u32::from(v >> 6));
                out.extend((u32::from(a >> 6) << 30 | b << 20 | g << 10 | r).to_ne_bytes());
            }
            Texels::Rgba16f => {
                out.extend([r, g, b, a].into_iter().flat_map(|v| half(f32::from(v) / 255.0).to_ne_bytes()))
            }
            Texels::Rg11b10f => {
                out.extend((small(5)(b) << 22 | small(6)(g) << 11 | small(6)(r)).to_ne_bytes());
            }
            Texels::Rgb9e5 => {
                // With an exponent of 15 the nine bits count 512ths.
                let [r, g, b] = [r, g, b].map(|v| u32::from(v >> 2) * 8);
                out.extend((15 << 27 | b << 18 | g << 9 | r).to_ne_bytes());
            }
        }
    }

    /// What a shader shows of a texel.
    fn shown(self, [r, g, b, _]: [u8; 4]) -> [u8; 3] {
        let bits = |v: u8, n: u32| {
            let max = (1u32 << n) - 1;
            (((u32::from(v) >> (8 - n)) * 510 + max) / (2 * max)) as u8
        };
        match self {
            Texels::Rgba8 | Texels::Bgra8 | Texels::Rgb8 | Texels::Rgb10a2 | Texels::Rgba16f => [r, g, b],
            Texels::Srgb8 => [r, g, b].map(|v| (srgb_u8_to_linear(v) * 255.0).round() as u8),
            Texels::Rgb565 => [bits(r, 5), bits(g, 6), bits(b, 5)],
            Texels::Rgba4 => [r, g, b].map(|v| bits(v, 4)),
            Texels::Rgb5a1 => [r, g, b].map(|v| bits(v, 5)),
            Texels::TwoBytes => [r, g, r],
            Texels::OneByte | Texels::Alpha => [r; 3],
            Texels::Rg11b10f | Texels::Rgb9e5 => [r, g, b].map(|v| (f32::from(v >> 2) / 64.0 * 255.0).round() as u8),
        }
    }
}

/// `k` 64ths as a float without a sign, with five bits of exponent and some of mantissa.
fn small_float(k: u8, mantissa: u32) -> u32 {
    match u32::from(k) {
        0 => 0,
        k => {
            let n = k.ilog2();
            (n + 9) << mantissa | (k - (1 << n)) << (mantissa - n)
        }
    }
}

/// A half float for a number from 0 to 1 that is not tiny.
fn half(v: f32) -> u16 {
    let bits = v.to_bits();
    if bits == 0 {
        return 0;
    }
    (((bits >> 23) - 112) << 10 | (bits >> 13) & 0x3FF) as u16 + (bits >> 12 & 1) as u16
}

fn encode_all(t: Texels, api: GraphicsApi, [w, h]: [usize; 2], texel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h as u32 {
        for x in 0..w as u32 {
            t.encode(api == GraphicsApi::Vulkan, texel(x, y), &mut out);
        }
    }
    out
}

// ---- tex_load_formats: new textures in all common formats ----

/// Side length of every texture that is loaded.
pub const LOAD_SIZE: usize = 256;
/// Passes take turns with two versions of each picture, the verified frame has a third one.
pub const LOAD_VERSIONS: usize = 3;
/// The screen shows 5 by 4 tiles.
pub const TILE: [i32; 2] = [128, 120];
pub const TILES: usize = 20;

pub fn tile_rect(tile: usize) -> [i32; 4] {
    let [w, h] = TILE;
    [tile as i32 % 5 * w, tile as i32 / 5 * h, w, h]
}

/// Which version of its data a frame loads.
pub fn load_version(seq: u64, probe: bool) -> usize {
    if probe {
        LOAD_VERSIONS - 1
    } else {
        seq as usize % (LOAD_VERSIONS - 1)
    }
}

pub fn load_formats(api: GraphicsApi) -> &'static [Texels] {
    use Texels::*;
    match api {
        GraphicsApi::Gles2 => &[Rgba8, Rgb8, Rgb565, Rgba4, Rgb5a1, TwoBytes, OneByte, Alpha],
        GraphicsApi::Gles3 => {
            &[Rgba8, Rgb8, Rgb565, Rgba4, Rgb5a1, TwoBytes, OneByte, Rgb10a2, Rgba16f, Rg11b10f, Rgb9e5, Srgb8]
        }
        GraphicsApi::Vulkan => {
            &[Rgba8, Bgra8, Rgb565, Rgba4, Rgb5a1, TwoBytes, OneByte, Rgb10a2, Rgba16f, Rg11b10f, Rgb9e5, Srgb8]
        }
    }
}

pub fn load_mtexels(api: GraphicsApi) -> f64 {
    (load_formats(api).len() * LOAD_SIZE * LOAD_SIZE) as f64 / 1e6
}

fn load_texel(format: usize, version: usize, x: u32, y: u32) -> [u8; 4] {
    noise(x, y, (1400 + format * LOAD_VERSIONS + version) as u32)
}

pub fn load_data(api: GraphicsApi, format: usize, version: usize) -> Vec<u8> {
    encode_all(load_formats(api)[format], api, [LOAD_SIZE; 2], |x, y| load_texel(format, version, x, y))
}

/// The texture of a tile, and the first of its texels, of which every second one is shown.
pub fn load_tile(tile: usize, formats: usize) -> (usize, usize) {
    (tile % formats, tile / formats % 2)
}

fn formats_pixel(api: GraphicsApi, x: i32, y: i32) -> [u8; 3] {
    let (tile, x, y) = grid(x, y, TILE);
    let formats = load_formats(api);
    let (format, first) = load_tile(tile, formats.len());
    let [x, y] = [x, y].map(|v| v as u32 * 2 + first as u32);
    formats[format].shown(load_texel(format, LOAD_VERSIONS - 1, x, y))
}

// ---- tex_load_mipmaps: new textures whose smaller levels the driver makes ----

pub const MIP_SIZE: usize = 512;
/// Squares of one color, so that the first levels are the same with every filter.
const MIP_BLOCK: u32 = 16;
pub const MIP_LEVELS: usize = 5;
pub const MIP_TEXTURES: usize = TILES / MIP_LEVELS;

pub fn mip_formats(api: GraphicsApi) -> [Texels; MIP_TEXTURES] {
    let last = if api == GraphicsApi::Gles2 { Texels::Rgb8 } else { Texels::OneByte };
    [Texels::Rgba8, Texels::Rgb565, Texels::TwoBytes, last]
}

pub fn mip_mtexels() -> f64 {
    (MIP_TEXTURES * MIP_SIZE * MIP_SIZE) as f64 / 1e6
}

fn mip_texel(texture: usize, version: usize, x: u32, y: u32) -> [u8; 4] {
    noise(x / MIP_BLOCK, y / MIP_BLOCK, (1450 + texture * LOAD_VERSIONS + version) as u32)
}

pub fn mip_data(api: GraphicsApi, texture: usize, version: usize) -> Vec<u8> {
    encode_all(mip_formats(api)[texture], api, [MIP_SIZE; 2], |x, y| mip_texel(texture, version, x, y))
}

/// Each row of tiles shows a texture, each column a level, one texel for each pixel.
fn mipmaps_pixel(api: GraphicsApi, x: i32, y: i32) -> [u8; 3] {
    let (tile, x, y) = grid(x, y, TILE);
    let (texture, level) = (tile / MIP_LEVELS, tile % MIP_LEVELS);
    let [x, y] = [x, y].map(|v| (v as u32 % (MIP_SIZE as u32 >> level)) << level);
    mip_formats(api)[texture].shown(mip_texel(texture, LOAD_VERSIONS - 1, x, y))
}

// ---- tex_stream_frame: frames of emulators and videos, new for every pass ----

/// Format and size of the picture in each quarter of the screen. The last one is shown twice as large.
pub const STREAMS: [(Texels, [usize; 2]); 4] = [
    (Texels::Rgb565, [320, 240]),
    (Texels::Rgb5a1, [320, 240]),
    (Texels::Rgba8, [320, 240]),
    (Texels::Rgba8, [160, 120]),
];
/// Frames for the passes, and one more that only the verified frame shows.
pub const STREAM_FRAMES: usize = 5;

pub fn stream_mtexels() -> f64 {
    STREAMS.iter().map(|(_, [w, h])| w * h).sum::<usize>() as f64 / 1e6
}

fn stream_texel(stream: usize, frame: usize, x: u32, y: u32) -> [u8; 4] {
    noise(x, y, (1470 + stream * STREAM_FRAMES + frame) as u32)
}

pub fn stream_data(api: GraphicsApi, stream: usize, frame: usize) -> Vec<u8> {
    let (format, size) = STREAMS[stream];
    encode_all(format, api, size, |x, y| stream_texel(stream, frame, x, y))
}

fn stream_pixel(x: i32, y: i32) -> [u8; 3] {
    let (stream, x, y) = grid(x, y, [W / 2, H / 2]);
    let (format, [w, _]) = STREAMS[stream];
    let scale = W / 2 / w as i32;
    format.shown(stream_texel(stream, STREAM_FRAMES - 1, (x / scale) as u32, (y / scale) as u32))
}

// ---- fbo_readback: pixels that the CPU reads, changes and gives back ----

pub const READ_SIZE: [i32; 2] = [320, 240];
/// The seed of the verified frame. Passes take smaller ones.
pub const READ_SEED: i32 = 77;
/// For each channel how much x, y and the seed count.
pub const READ_PATTERN: [[i32; 3]; 3] = [[7, 3, 5], [3, 11, 7], [13, 5, 3]];

pub fn read_mpixels() -> f64 {
    f64::from(READ_SIZE[0] * READ_SIZE[1]) / 1e6
}

fn read_pattern(x: i32, y: i32, seed: i32) -> [u8; 3] {
    READ_PATTERN.map(|[a, b, c]| ((a * x + b * y + c * seed) % 256) as u8)
}

/// What the CPU makes of the pixels.
pub fn read_change(rgba: &mut [u8]) {
    for p in rgba.as_chunks_mut::<4>().0 {
        let [r, g, b, _] = *p;
        *p = [b, 255 - r, g, 255];
    }
}

fn readback_pixel(x: i32, y: i32) -> [u8; 3] {
    let [r, g, b] = read_pattern(x / 2, y / 2, READ_SEED);
    let mut p = [r, g, b, 255];
    read_change(&mut p);
    [p[0], p[1], p[2]]
}

// ---- gpu_roundtrip: tiny jobs, each of which needs the result of the last one ----

pub const TRIPS: usize = 16;
/// The verified frame starts with a color that no pass starts with.
pub const TRIP_PROBE: [u8; 3] = [251, 91, 173];

pub fn trip_start(seq: u64) -> [u8; 3] {
    [(seq % 250) as u8, 91, 173]
}

/// What the GPU makes of a color.
fn trip_gpu([r, g, b]: [u8; 3]) -> [u8; 3] {
    [g, b, 255 - r]
}

/// What the CPU makes of the result before it asks again.
pub fn trip_cpu([r, g, b]: [u8; 3], trip: usize) -> [u8; 3] {
    [r.wrapping_add(37 + trip as u8), g.wrapping_mul(3), b ^ 0x5A]
}

fn roundtrip_pixel(x: i32, y: i32) -> [u8; 3] {
    static COLORS: OnceLock<[[u8; 3]; TRIPS]> = OnceLock::new();
    let colors = COLORS.get_or_init(|| {
        let mut next = TRIP_PROBE;
        std::array::from_fn(|trip| {
            let seen = trip_gpu(next);
            next = trip_cpu(seen, trip);
            seen
        })
    });
    colors[grid(x, y, [W / 4, H / 4]).0]
}

// ---- shader_compile: programs that no cache has seen ----

/// Two programs for each pass: one lights a surface, one is for a whole picture.
pub const COMPILED: usize = 2;
/// The two colors of each program.
pub const COMPILE_COLORS: [[[u8; 3]; 2]; COMPILED] = [[[208, 96, 48], [40, 72, 160]], [[72, 176, 88], [200, 192, 56]]];

/// Lights and a turn that the shaders work with. Nothing of it is seen.
pub const COMPILE_LIGHTS: [[f32; 4]; 4] =
    [[0.2, 0.3, 0.8, 1.0], [0.8, 0.2, 0.6, 0.7], [0.5, 0.9, 0.7, 0.8], [0.1, 0.7, 0.5, 0.6]];
pub const COMPILE_TURN: [[f32; 4]; 4] =
    [[1.0, 0.1, 0.0, 0.0], [-0.1, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// A number from 1 to 2 for the next shader. As far as anyone can tell no run has used it before.
pub fn fresh_seed(count: &mut u64) -> f32 {
    *count += 1;
    1.0 + (*count % (1 << 23)) as f32 / (1 << 23) as f32
}

/// Where the seeds of a run start.
pub fn first_seed() -> u64 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    now.map_or(1, |t| t.as_nanos() as u64 / 1000)
}

/// The left half has squares and the right half stripes. Everything else that
/// the shaders work out never gets large enough to be seen.
fn compile_pixel(x: i32, y: i32) -> [u8; 3] {
    let right = x >= W / 2;
    let odd = if right { (x + y) / 16 % 2 } else { (x / 16 + y / 16) % 2 };
    COMPILE_COLORS[right as usize][odd as usize]
}

// ---- tex_minify: large pictures that are shown smaller and have no mipmaps ----

pub const BIG: [usize; 2] = [1024, 768];
/// Texels from one pixel to the next.
pub const MINIFY: f32 = 1.5;

/// Where the verified frame starts, in texels.
pub const MINIFY_PROBE: [i32; 2] = [22, 14];

pub fn minify_shift(seq: u64) -> [i32; 2] {
    [(seq % 10) as i32 * 2, (seq % 6) as i32 * 2]
}

/// Waves along x and y for each channel. Their sum makes a smooth picture.
fn waves(picture: usize) -> &'static [[Vec<u8>; 3]; 2] {
    static WAVES: OnceLock<[[[Vec<u8>; 3]; 2]; 2]> = OnceLock::new();
    &WAVES.get_or_init(|| {
        std::array::from_fn(|picture| {
            std::array::from_fn(|axis| {
                std::array::from_fn(|c| {
                    let slow = 53.0 + (picture * 31 + axis * 17 + c * 23) as f32;
                    (0..BIG[axis]).map(|i| (63.5 + 60.0 * (i as f32 / slow + c as f32).sin()) as u8).collect()
                })
            })
        })
    })[picture]
}

fn big_texel(picture: usize, x: usize, y: usize) -> [u8; 3] {
    let [along_x, along_y] = waves(picture);
    std::array::from_fn(|c| along_x[c][x] + along_y[c][y])
}

pub fn big_data(picture: usize) -> Vec<u8> {
    let texel = |i: usize| {
        let [r, g, b] = big_texel(picture, i % BIG[0], i / BIG[0]);
        [r, g, b, 255]
    };
    (0..BIG[0] * BIG[1]).flat_map(texel).collect()
}

fn minify_pixel(x: i32, y: i32) -> [u8; 3] {
    let at = |v: i32, shift: i32| {
        let t = (v as f32 + 0.5) * MINIFY + shift as f32 - 0.5;
        (t.floor() as usize, t.fract())
    };
    let ((x, fx), (y, fy)) = (at(x, MINIFY_PROBE[0]), at(y, MINIFY_PROBE[1]));
    let mut sum = [0.0; 3];
    for picture in 0..2 {
        for (dx, dy, part) in
            [(0, 0, (1. - fx) * (1. - fy)), (1, 0, fx * (1. - fy)), (0, 1, (1. - fx) * fy), (1, 1, fx * fy)]
        {
            let texel = big_texel(picture, x + dx, y + dy);
            (0..3).for_each(|c| sum[c] += f32::from(texel[c]) * part * 0.5);
        }
    }
    sum.map(|v| v.round() as u8)
}

// ---- state_churn: every draw has its own texture and state ----

pub const STATE_TEXTURES: usize = 64;
/// Side length of these textures.
pub const STATE_TEXELS: usize = 4;
/// The square in a cell that a draw covers.
pub const STATE_RECT: [i32; 4] = [2, 2, 18, 18];

/// What is special about a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    /// The scissor leaves the left half, or the lower one.
    LeftHalf,
    LowerHalf,
    Plain,
    /// The depth test, or the stencil test, hides all of it.
    Behind,
    Masked,
    /// Adds its color to the background.
    Added,
    /// Shows its texture twice in each direction, with one of three ways to go on behind the edge.
    Wrapped(usize),
}

pub fn state_texture(cell: usize, shift: usize) -> usize {
    (cell * 5 + cell / 64 + shift) % STATE_TEXTURES
}

pub fn state_kind(cell: usize) -> StateKind {
    match (cell + cell / 32) % 8 {
        0 => StateKind::LeftHalf,
        1 => StateKind::LowerHalf,
        2 => StateKind::Behind,
        3 => StateKind::Masked,
        4 => StateKind::Added,
        5 | 6 => StateKind::Wrapped(cell / 8 % 3),
        _ => StateKind::Plain,
    }
}

fn state_texel(texture: usize, x: i32, y: i32) -> [u8; 3] {
    let [r, g, b, _] = noise((y * 4 + x) as u32, texture as u32, 1500);
    [r | 32, g | 32, b | 32]
}

pub fn state_data(texture: usize) -> Vec<u8> {
    let texel = |i: i32| {
        let [r, g, b] = state_texel(texture, i % 4, i / 4);
        [r, g, b, 255]
    };
    (0..16).flat_map(texel).collect()
}

fn state_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = grid(x, y, [CELL; 2]);
    if !inside(STATE_RECT, x, y) {
        return BG;
    }
    let (x, y, kind) = (x - 2, y - 2, state_kind(cell));
    match kind {
        StateKind::Behind | StateKind::Masked => return BG,
        StateKind::LeftHalf if x >= 8 => return BG,
        StateKind::LowerHalf if y >= 8 => return BG,
        _ => {}
    }
    let along = |v: i32| match kind {
        StateKind::Wrapped(0) => v / 2 % 4,
        StateKind::Wrapped(1) => (v / 2).min(3),
        StateKind::Wrapped(_) => (v / 2).min(7 - v / 2),
        _ => v / 4,
    };
    let c = state_texel(state_texture(cell, 0), along(x), along(y));
    if kind == StateKind::Added {
        [0, 1, 2].map(|i| c[i].saturating_add(BG[i]))
    } else {
        c
    }
}

// ---- client_arrays: vertices that lie in the memory of the program ----

/// What a draw covers in its cell: a fan, a strip, or triangles with indices.
pub const ARRAY_RECTS: [[i32; 4]; 3] = [[2, 2, 18, 18], [2, 6, 18, 14], [6, 2, 14, 18]];

fn arrays_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = grid(x, y, [CELL; 2]);
    if inside(ARRAY_RECTS[cell % 3], x, y) {
        cell_colors()[cell]
    } else {
        BG
    }
}

// ---- geom_points_lines: particles and wire frames ----

pub const PRIM_CELL: i32 = 10;
pub const PRIM_COLS: i32 = W / PRIM_CELL;
pub const PRIM_CELLS: usize = (PRIM_COLS * (H / PRIM_CELL)) as usize;
/// Side length of a point.
pub const POINT_SIZE: i32 = 6;
/// The rows, or columns, of a cell with a line.
pub const LINES: [i32; 3] = [2, 4, 6];

/// A point, three lines along x, or three lines along y.
pub fn prim_kind(cell: usize) -> usize {
    (cell + cell / PRIM_COLS as usize) % 3
}

pub fn prim_color(cell: usize, shift: usize) -> [u8; 3] {
    cell_colors()[cell % CELLS + shift]
}

pub fn prims() -> usize {
    (0..PRIM_CELLS).map(|cell| if prim_kind(cell) == 0 { 1 } else { LINES.len() }).sum()
}

/// Two numbers for the place, and a color.
pub type Vertex = ([i16; 2], [u8; 4]);

pub fn vertex(x: i32, y: i32, [r, g, b]: [u8; 3]) -> Vertex {
    ([x as i16, y as i16], [r, g, b, 255])
}

/// The vertices of all points, in quarters of pixels, and then those of all lines.
/// Also where each row of cells starts, for the points and for the lines.
///
/// Lines start and end a quarter behind the edge of a pixel. There it makes no difference
/// whether a driver draws them as thin rectangles or by the diamonds of the specification.
pub fn prim_vertices(shift: usize, out: &mut Vec<Vertex>) -> [Vec<usize>; 2] {
    out.clear();
    let (size, rows) = (PRIM_CELL, H / PRIM_CELL);
    [false, true].map(|lines| {
        let mut starts = Vec::with_capacity(rows as usize + 1);
        for row in 0..rows {
            starts.push(out.len());
            for col in 0..PRIM_COLS {
                let cell = (row * PRIM_COLS + col) as usize;
                let (x, y, c) = (col * size * 4, row * size * 4, prim_color(cell, shift));
                match (prim_kind(cell), lines) {
                    (0, false) => out.push(vertex(x + size * 2, y + size * 2, c)),
                    (1, true) => LINES.iter().for_each(|at| {
                        out.extend([5, 37].map(|end| vertex(x + end, y + at * 4 + 2, c)));
                    }),
                    (2, true) => LINES.iter().for_each(|at| {
                        out.extend([5, 37].map(|end| vertex(x + at * 4 + 2, y + end, c)));
                    }),
                    _ => {}
                }
            }
        }
        starts.push(out.len());
        starts
    })
}

fn prims_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = grid(x, y, [PRIM_CELL; 2]);
    let [r, g, b] = prim_color(cell, 0);
    match prim_kind(cell) {
        // The right half of a point has its channels moved on by one.
        0 if inside([2, 2, 8, 8], x, y) => {
            if x < 5 {
                [r, g, b]
            } else {
                [g, b, r]
            }
        }
        1 if LINES.contains(&y) && (1..9).contains(&x) => [r, g, b],
        2 if LINES.contains(&x) && (1..9).contains(&y) => [r, g, b],
        _ => BG,
    }
}

// ---- fbo_copy_grab: every draw needs what the last one has left on the screen ----

pub const GRAB: [i32; 2] = [80, 80];
pub const GRABS: usize = 47;

pub fn grab_rect(tile: usize) -> [i32; 4] {
    let ([w, h], tile) = (GRAB, tile as i32);
    [tile % (W / w) * w, tile / (W / w) * h, w, h]
}

/// The first tile has a pattern. Each of the others shows a changed copy of the one before.
fn grab_pixel(x: i32, y: i32) -> [u8; 3] {
    let (tile, x, y) = grid(x, y, GRAB);
    (0..tile).fold([x as u8 * 3, y as u8 * 3, (x + y) as u8], |[r, g, b], _| [g, b, 255 - r])
}

// ---- fbo_shadow_map: a pass without colors, and lookups that compare with it ----

/// Side length of the map. A pixel takes 1.6 of its texels.
pub const SHADOW_SIZE: i32 = 1024;
/// The depth of what gets the shadows.
pub const SHADOW_PLANE: f32 = 0.5;
const SHADOW_TILE: [i32; 2] = [80, 80];

pub fn shadow_mpixels() -> f64 {
    f64::from(SHADOW_SIZE * SHADOW_SIZE * 3 / 4 + W * H) / 1e6
}

/// Two rectangles for each tile, in texels of the map, and how deep they are.
pub fn casters() -> Vec<([i32; 4], f32)> {
    let mut out = Vec::new();
    for tile in 0..48 {
        for k in 0..2 {
            let [a, b, c, d] = noise(tile, k, 1510).map(i32::from);
            let (x, y) = (tile as i32 % 8 * 128 + a % 4 * 16, tile as i32 / 8 * 128 + b % 4 * 16);
            let depth = if d % 2 == 0 { 0.3 } else { 0.7 };
            out.push(([x, y, x + 32 + c % 3 * 16, y + 32 + c / 3 % 3 * 16], depth));
        }
    }
    out
}

/// The same as triangles: two places and the depth.
pub fn caster_vertices() -> Vec<[f32; 3]> {
    let triangles = |([x0, y0, x1, y1], z): ([i32; 4], f32)| {
        let corners = [(x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)];
        corners.map(|(x, y)| [x as f32, y as f32, z])
    };
    casters().into_iter().flat_map(triangles).collect()
}

pub fn shadow_color(tile: usize) -> [u8; 3] {
    cell_colors()[tile * 3]
}

fn shadow_pixel(x: i32, y: i32) -> [u8; 3] {
    static CASTERS: OnceLock<Vec<([i32; 4], f32)>> = OnceLock::new();
    let tile = grid(x, y, SHADOW_TILE).0;
    let [tx, ty] = [x, y].map(|v| ((v as f32 + 0.5) * 1.6) as i32);
    let shadow = CASTERS.get_or_init(casters).iter().any(|&(rect, depth)| depth < SHADOW_PLANE && inside(rect, tx, ty));
    let [r, g, b] = shadow_color(tile);
    if shadow {
        [g, b, r]
    } else {
        [r, g, b]
    }
}

// ---- fbo_hdr_blend: light that adds up beyond one ----

pub const HDR_LAYERS: usize = 6;
/// Each layer has one color for each of 8 by 6 tiles.
pub const HDR_TILES: [usize; 2] = [8, 6];

pub fn hdr_mpixels() -> f64 {
    (HDR_LAYERS as f64 + 1.25) * f64::from(W * H) / 1e6
}

/// Quarters, so that the sums fit into the floats with few bits.
fn hdr_light(layer: usize, tile: usize) -> [f32; 3] {
    let [r, g, b, _] = noise(tile as u32, layer as u32, 1520);
    [r, g, b].map(|v| f32::from(v % 4) * 0.25 + if layer == 5 && v > 127 { 2.0 } else { 0.0 })
}

/// The colors of a layer as half floats, row by row.
pub fn hdr_data(layer: usize) -> Vec<u16> {
    let texel = |tile| {
        let [r, g, b] = hdr_light(layer, tile).map(half);
        [r, g, b, half(1.0)]
    };
    (0..HDR_TILES[0] * HDR_TILES[1]).flat_map(texel).collect()
}

fn hdr_pixel(x: i32, y: i32) -> [u8; 3] {
    let tile = grid(x, y, [80, 80]).0;
    let mut sum = [0.0; 3];
    for layer in 0..HDR_LAYERS {
        let light = hdr_light(layer, tile);
        (0..3).for_each(|c| sum[c] += light[c]);
    }
    sum.map(|v: f32| (v / (1.0 + v) * 255.0).round() as u8)
}

// ---- ubo_stream: every draw has a new block of uniforms ----

/// Four ways to hand over a block, one for each row of cells in turn.
pub fn block_way(cell: usize) -> usize {
    cell / COLS as usize % 4
}

pub fn block_rect(cell: usize) -> [i32; 4] {
    PIPELINE_RECTS[cell / 3 % 4]
}

fn blocks_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = grid(x, y, [CELL; 2]);
    if inside(block_rect(cell), x, y) {
        cell_colors()[cell]
    } else {
        BG
    }
}

// ---- compute_image: shaders that read and write images ----

/// The phase of the verified frame. Passes take smaller ones.
pub const IMAGE_PHASE: i32 = 9;
/// Side length of a workgroup.
pub const IMAGE_GROUP: u32 = 8;

pub fn image_mpixels() -> f64 {
    4.0 * f64::from(W * H) / 1e6
}

/// Numbers from 0 to 15 for the three channels. The first image holds 16 times as much.
fn image_source(x: i32, y: i32) -> [i32; 3] {
    [(x + IMAGE_PHASE) & 15, (x / 3 + y) & 15, (y + 3 * IMAGE_PHASE) & 15]
}

/// The second image is the first one with its neighbors mixed in, half of it the
/// texel itself. The third one doubles a channel and adds one, in place.
fn image_pixel(x: i32, y: i32) -> [u8; 3] {
    let at = |dx: i32, dy: i32| image_source((x + dx).clamp(0, W - 1), (y + dy).clamp(0, H - 1));
    let (own, near) = (at(0, 0), [at(-1, 0), at(1, 0), at(0, -1), at(0, 1)]);
    let [r, g, b] = [0, 1, 2].map(|c| own[c] * 8 + near.iter().map(|n| n[c] * 2).sum::<i32>());
    [r as u8, g as u8, ((b * 2 + 1) % 256) as u8]
}

// ---- compute_dispatches: many small jobs, each of which reads what the last one wrote ----

pub const DISPATCHES: usize = 128;
/// Numbers that one of them writes.
pub const DISPATCH_WORDS: usize = 8;
/// The seed of the verified frame. Passes take smaller ones.
pub const DISPATCH_SEED: u32 = 4099;

fn dispatch_mix(v: u32, step: usize) -> u32 {
    (v ^ (v >> 13)).wrapping_mul(0x5BD1_E995).wrapping_add((step as u32).wrapping_mul(0x9E37_79B1))
}

fn dispatch_words() -> &'static [u32] {
    static WORDS: OnceLock<Vec<u32>> = OnceLock::new();
    WORDS.get_or_init(|| {
        let first = |i: usize| DISPATCH_SEED.wrapping_add((i as u32).wrapping_mul(0x0100_0193));
        let mut out: Vec<u32> = Vec::with_capacity(DISPATCHES * DISPATCH_WORDS);
        for step in 0..DISPATCHES {
            for i in 0..DISPATCH_WORDS {
                let from = (i + 1) % DISPATCH_WORDS;
                let v = if step == 0 { first(i) } else { out[(step - 1) * DISPATCH_WORDS + from] };
                out.push(dispatch_mix(v, step));
            }
        }
        out
    })
}

/// Each of the first numbers is the color of a cell.
fn dispatch_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = grid(x, y, [CELL; 2]);
    if !inside(STATE_RECT, x, y) {
        return BG;
    }
    let [r, g, b, _] = dispatch_words()[cell].to_le_bytes();
    [r, g, b]
}

// ---- transform_feedback: particles that the GPU moves ----

pub const SYSTEMS: usize = 24;
pub const PARTICLES: usize = 128;
/// Side length of a particle. They stay on a grid with this step.
pub const PARTICLE_SIZE: i32 = 4;
/// How often the verified frame moves them.
pub const PARTICLE_STEPS: usize = 3;

/// Place and speed of every particle at the start.
pub fn particles() -> Vec<[f32; 4]> {
    let particle = |i: usize| {
        let [a, b, c, d] = noise(i as u32, 0, 1530);
        let place = |v: u32, n: u32| (v % n * 4 + 2) as f32;
        let x = place(u32::from(a) * 7 + i as u32, W as u32 / 4);
        let y = place(u32::from(b) * 5 + i as u32 / 3, H as u32 / 4);
        [x, y, f32::from(c % 5) * 4.0 - 8.0, f32::from(d % 5) * 4.0 - 8.0]
    };
    (0..SYSTEMS * PARTICLES).map(particle).collect()
}

pub fn particle_color(particle: usize) -> [u8; 3] {
    cell_colors()[particle % CELLS]
}

fn particles_pixel(x: i32, y: i32) -> [u8; 3] {
    static SCREEN: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    let cols = W / PARTICLE_SIZE;
    let screen = SCREEN.get_or_init(|| {
        let mut out = vec![BG; (cols * (H / PARTICLE_SIZE)) as usize];
        for (i, [x, y, dx, dy]) in particles().into_iter().enumerate() {
            let end = |v: f32, d: f32, size: i32| (v + d * PARTICLE_STEPS as f32).rem_euclid(size as f32) as i32;
            let (x, y) = (end(x, dx, W) / PARTICLE_SIZE, end(y, dy, H) / PARTICLE_SIZE);
            // Later ones cover earlier ones.
            out[(y * cols + x) as usize] = particle_color(i);
        }
        out
    });
    screen[(y / PARTICLE_SIZE * cols + x / PARTICLE_SIZE) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::score::FullGroup;

    fn tests() -> impl Iterator<Item = FullTestId> {
        let new = [FullGroup::G14Loading, FullGroup::G15DrawPaths, FullGroup::G16Compute];
        FullTestId::ALL.into_iter().filter(move |t| new.contains(&t.spec().group))
    }

    fn frame(id: FullTestId, api: GraphicsApi) -> Vec<u8> {
        let rgba = |i: i32| {
            let [r, g, b] = pixel(id, api, i % W, i / W);
            [r, g, b, 255]
        };
        (0..W * H).flat_map(rgba).collect()
    }

    #[test]
    fn a_wrong_cell_does_not_pass() {
        assert_eq!(tests().count(), 17);
        for id in tests() {
            for api in GraphicsApi::ALL.into_iter().filter(|&api| id.mode_for(api).is_applicable()) {
                let good = frame(id, api);
                let check = verify(id, &good, true, api);
                assert_eq!((check.probes_passed, check.max_delta), (check.probes_total, 0), "{}", id.key());
                // One cell is missing.
                let mut bad = good.clone();
                for y in 200..220 {
                    let row = ((y * W + 200) * 4) as usize;
                    bad[row..row + 80].fill(1);
                }
                let check = verify(id, &bad, true, api);
                assert!(check.probes_passed < check.probes_total, "{}", id.key());
            }
        }
    }

    #[test]
    fn packed_texels_keep_what_they_show() {
        let c = [200, 100, 50, 255];
        let bytes = |t: Texels, vulkan| {
            let mut out = Vec::new();
            t.encode(vulkan, c, &mut out);
            out
        };
        let word = |t, vulkan| u16::from_ne_bytes(bytes(t, vulkan).try_into().unwrap());
        let long = |t| u32::from_ne_bytes(bytes(t, false).try_into().unwrap());
        assert_eq!(word(Texels::Rgb565, false), 25 << 11 | 25 << 5 | 6);
        assert_eq!((word(Texels::Rgba4, false), word(Texels::Rgba4, true)), (0xC63F, 0x36CF));
        assert_eq!(word(Texels::Rgb5a1, false), 25 << 11 | 12 << 6 | 6 << 1 | 1);
        assert_eq!(word(Texels::Rgb5a1, true), 1 << 15 | 25 << 10 | 12 << 5 | 6);
        assert_eq!(Texels::Rgb565.shown(c), [206, 101, 49]);
        assert_eq!(Texels::Rgba4.shown(c), [204, 102, 51]);
        // 10 bits that round to the byte again.
        let v = long(Texels::Rgb10a2);
        assert_eq!([0, 10, 20].map(|s| ((v >> s & 1023) as f32 / 1023.0 * 255.0).round() as u8), [200, 100, 50]);
        // Small floats and shared exponents hold 64ths.
        let v = long(Texels::Rg11b10f);
        let float =
            |v: u32, m: u32| (1.0 + (v & ((1 << m) - 1)) as f32 / (1 << m) as f32) * 2f32.powi((v >> m) as i32 - 15);
        assert_eq!(
            [float(v & 2047, 6), float(v >> 11 & 2047, 6), float(v >> 22, 5)],
            [50. / 64., 25. / 64., 12. / 64.]
        );
        let v = long(Texels::Rgb9e5);
        assert_eq!([0, 9, 18].map(|s| (v >> s & 511) as f32 / 512.0), [50. / 64., 25. / 64., 12. / 64.]);
        assert_eq!(v >> 27, 15);
        assert_eq!([0.0, 1.0, 0.5, 2.25].map(half), [0, 0x3C00, 0x3800, 0x4080]);
    }

    #[test]
    fn everything_stays_where_it_belongs() {
        for (rect, _) in casters() {
            assert!(rect[2] <= SHADOW_SIZE && rect[3] <= SHADOW_SIZE * 3 / 4, "{rect:?}");
            assert!(rect.iter().all(|v| v % 16 == 0), "edges between pixels: {rect:?}");
        }
        for [x, y, dx, dy] in particles() {
            assert!((0.0..W as f32).contains(&x) && (0.0..H as f32).contains(&y));
            assert!([x - 2.0, y - 2.0, dx, dy].iter().all(|v| v % 4.0 == 0.0));
        }
        // The largest picture is never read beyond its edge.
        let last = [W, H].map(|v| (v as f32 - 0.5) * MINIFY);
        let most = [0, 1].map(|i| (0..60).map(|s| minify_shift(s)[i]).max().unwrap().max(MINIFY_PROBE[i]) as f32);
        assert!(last[0] + most[0] < BIG[0] as f32 - 1.0 && last[1] + most[1] < BIG[1] as f32 - 1.0);
        // Hidden and special draws all occur.
        let kinds: Vec<StateKind> = (0..CELLS).map(state_kind).collect();
        for kind in
            [StateKind::Behind, StateKind::Masked, StateKind::Added, StateKind::Wrapped(0), StateKind::Wrapped(2)]
        {
            assert!(kinds.contains(&kind), "{kind:?}");
        }
    }
}
