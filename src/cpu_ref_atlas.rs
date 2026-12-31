//! G11.4 `fbo_feedback_atlas`: shared op list (consumed by the GLES and Vulkan
//! backends) and an independent CPU model of the whole frame.
//!
//! Workload shape (generic, modelled on emulator-style post chains): a
//! 480x272 producer pass, an 864x272 atlas built from it, then six rounds of
//! "copy an atlas sub-rect into a separate texture, then sample that copy back
//! into the same atlas with RGB-only writes, a scissor, and replace / additive /
//! constant-colour blending", and finally a composite of the atlas into the
//! 640x480 ring target that folds the preserved atlas alpha into RGB.
//!
//! All coordinates are framebuffer rows as seen by `gl_FragCoord` (row 0 is the
//! first row of the image in both GLES and Vulkan), so the same op list and
//! CPU model serve every API.

use crate::cpu_ref::{H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

pub const PROD_W: i32 = 480;
pub const PROD_H: i32 = 272;
pub const ATLAS_W: i32 = 864;
pub const ATLAS_H: i32 = 272;
/// Static source texture (sampled by the producer with a per-pass texel shift).
pub const SRC_W: i32 = 512;
pub const SRC_H: i32 = 272;
/// Atlas clear colour; its alpha stays in every atlas texel the producer does not cover.
pub const ATLAS_CLEAR: [u8; 4] = [24, 40, 56, 200];
/// Blend constant (`GL_CONSTANT_COLOR` / `VK_BLEND_FACTOR_CONSTANT_COLOR`), exact x/255 values.
pub const BLEND_CONST: [u8; 4] = [120, 160, 200, 255];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// No blending (`dst = src`).
    Replace,
    /// `ONE, ONE`.
    Add,
    /// `ONE, CONSTANT_COLOR`.
    AddConst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Producer,
    Atlas,
    Ring,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Static 512x272 source texture.
    Src,
    /// Producer colour texture (480x272).
    Prod,
    /// Separate 864x272 copy texture filled by the sub-rect copies.
    CopyTex,
    /// Atlas colour texture (only sampled while rendering the ring).
    Atlas,
}

impl Source {
    pub fn size(self) -> (i32, i32) {
        match self {
            Source::Src => (SRC_W, SRC_H),
            Source::Prod => (PROD_W, PROD_H),
            Source::CopyTex | Source::Atlas => (ATLAS_W, ATLAS_H),
        }
    }
}

/// Nearest-texel mapping `texel = floor((pixel + 0.5) * scale + offset)`, per axis.
#[derive(Clone, Copy, Debug)]
pub struct UvMap {
    pub scale: [f64; 2],
    pub offset: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct DrawOp {
    pub target: Target,
    pub source: Source,
    /// Geometry rectangle in target pixels `(x0, y0, x1, y1)` (may exceed the scissor).
    pub rect: (i32, i32, i32, i32),
    /// Tessellation cells; the draw is `2 * nx * ny` indexed triangles.
    pub grid: (u32, u32),
    pub map: UvMap,
    pub blend: Blend,
    pub write_alpha: bool,
    /// `(x, y, w, h)` in target pixels.
    pub scissor: Option<(i32, i32, i32, i32)>,
    /// `out.rgb = t.rgb * k[0] + t.a * k[1]`, `out.a = t.a`.
    pub k: [f32; 2],
    /// Producer only: the per-pass texel shift is added to the source x coordinate.
    pub shifted: bool,
    /// First index / index count inside [`geometry`].
    pub first_index: u32,
    pub index_count: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct CopyOp {
    /// Atlas source rect origin.
    pub src: (i32, i32),
    /// Destination origin inside the copy texture.
    pub dst: (i32, i32),
    pub size: (i32, i32),
}

#[derive(Clone, Debug)]
pub enum Op {
    /// Clear the whole atlas (all channels) to [`ATLAS_CLEAR`].
    ClearAtlas,
    Copy(CopyOp),
    Draw(DrawOp),
}

/// Rows of a copy-then-sample round.
struct Round {
    copy_src: (i32, i32),
    copy_dst: (i32, i32),
    draw_dst: (i32, i32),
    size: (i32, i32),
    blend: Blend,
    k: [f32; 2],
    grid: (u32, u32),
    /// `Some`: a broad 480x272 scissor around geometry that exactly covers the
    /// draw region, so the rasterised triangle bounds alone decide coverage.
    /// `None`: geometry overruns by 2 px and a tight scissor clips it.
    broad_scissor: Option<(i32, i32, i32, i32)>,
}

/// The six rounds (80/24/30/24/80/80 triangles). Each copy source overlaps
/// the previous round's draw, so the rounds form one chain.
const ROUNDS: [Round; 6] = [
    Round {
        copy_src: (40, 60),
        copy_dst: (0, 0),
        draw_dst: (500, 100),
        size: (257, 137),
        blend: Blend::Replace,
        k: [200.0 / 255.0, 40.0 / 255.0],
        grid: (8, 5),
        broad_scissor: Some((300, 0, 480, 272)),
    },
    Round {
        copy_src: (560, 140),
        copy_dst: (200, 40),
        draw_dst: (700, 20),
        size: (129, 69),
        blend: Blend::Replace,
        k: [160.0 / 255.0, 64.0 / 255.0],
        grid: (4, 3),
        broad_scissor: Some((384, 0, 480, 272)),
    },
    Round {
        copy_src: (720, 30),
        copy_dst: (240, 100),
        draw_dst: (300, 200),
        size: (60, 35),
        blend: Blend::AddConst,
        k: [96.0 / 255.0, 32.0 / 255.0],
        grid: (5, 3),
        broad_scissor: None,
    },
    Round {
        copy_src: (280, 190),
        copy_dst: (40, 120),
        draw_dst: (780, 220),
        size: (65, 30),
        blend: Blend::Add,
        k: [64.0 / 255.0, 16.0 / 255.0],
        grid: (4, 3),
        broad_scissor: None,
    },
    Round {
        copy_src: (740, 200),
        copy_dst: (300, 0),
        draw_dst: (20, 10),
        size: (124, 69),
        blend: Blend::AddConst,
        k: [112.0 / 255.0, 24.0 / 255.0],
        grid: (8, 5),
        broad_scissor: Some((0, 0, 480, 272)),
    },
    Round {
        copy_src: (10, 5),
        copy_dst: (100, 150),
        draw_dst: (600, 200),
        size: (129, 64),
        blend: Blend::Add,
        k: [48.0 / 255.0, 24.0 / 255.0],
        grid: (8, 5),
        broad_scissor: Some((256, 0, 480, 272)),
    },
];

fn identity_map(src_w: i32, dst_w: i32, src_h: i32, dst_h: i32) -> UvMap {
    UvMap { scale: [src_w as f64 / dst_w as f64, src_h as f64 / dst_h as f64], offset: [0.0, 0.0] }
}

fn build_ops() -> Vec<Op> {
    let mut ops = Vec::new();
    let draw = |target, source, rect, grid, map, blend, write_alpha, scissor, k, shifted| {
        Op::Draw(DrawOp {
            target,
            source,
            rect,
            grid,
            map,
            blend,
            write_alpha,
            scissor,
            k,
            shifted,
            first_index: 0,
            index_count: 0,
        })
    };
    let one = [1.0, 0.0];
    ops.push(draw(
        Target::Producer,
        Source::Src,
        (0, 0, PROD_W, PROD_H),
        (16, 9),
        UvMap { scale: [1.0, 1.0], offset: [0.0, 0.0] },
        Blend::Replace,
        true,
        None,
        one,
        true,
    ));
    ops.push(Op::ClearAtlas);
    let prod_rect = (0, 0, PROD_W, PROD_H);
    let prod_sc = Some((0, 0, PROD_W, PROD_H));
    ops.push(draw(
        Target::Atlas,
        Source::Prod,
        prod_rect,
        (15, 9),
        identity_map(PROD_W, PROD_W, PROD_H, PROD_H),
        Blend::Replace,
        true,
        prod_sc,
        one,
        false,
    ));
    ops.push(draw(
        Target::Atlas,
        Source::Prod,
        prod_rect,
        (15, 9),
        UvMap { scale: [1.0, 1.0], offset: [23.0, 9.0] },
        Blend::Add,
        false,
        prod_sc,
        [64.0 / 255.0, 0.0],
        false,
    ));
    for r in &ROUNDS {
        let (cdst, ddst, size) = (r.copy_dst, r.draw_dst, r.size);
        ops.push(Op::Copy(CopyOp { src: r.copy_src, dst: cdst, size }));
        let (rect, scissor) = match r.broad_scissor {
            Some(sc) => ((ddst.0, ddst.1, ddst.0 + size.0, ddst.1 + size.1), sc),
            None => {
                ((ddst.0 - 2, ddst.1 - 2, ddst.0 + size.0 + 2, ddst.1 + size.1 + 2), (ddst.0, ddst.1, size.0, size.1))
            }
        };
        ops.push(draw(
            Target::Atlas,
            Source::CopyTex,
            rect,
            r.grid,
            UvMap { scale: [1.0, 1.0], offset: [(cdst.0 - ddst.0) as f64, (cdst.1 - ddst.1) as f64] },
            r.blend,
            false,
            Some(scissor),
            r.k,
            false,
        ));
    }
    let ring_rect = (0, 0, W, H);
    let ring_map = identity_map(ATLAS_W, W, ATLAS_H, H);
    ops.push(draw(
        Target::Ring,
        Source::Atlas,
        ring_rect,
        (24, 12),
        ring_map,
        Blend::Replace,
        true,
        None,
        [176.0 / 255.0, 64.0 / 255.0],
        false,
    ));
    ops.push(draw(
        Target::Ring,
        Source::Atlas,
        ring_rect,
        (24, 12),
        ring_map,
        Blend::Add,
        false,
        None,
        [0.0, 40.0 / 255.0],
        false,
    ));
    ops
}

/// Interleaved `[ndc_x, ndc_y, u, v]` vertices and `u16` indices for every draw,
/// plus the op list with `first_index` / `index_count` filled in.
pub struct Geometry {
    pub verts: Vec<f32>,
    pub indices: Vec<u16>,
    pub ops: Vec<Op>,
}

fn target_size(t: Target) -> (i32, i32) {
    match t {
        Target::Producer => (PROD_W, PROD_H),
        Target::Atlas => (ATLAS_W, ATLAS_H),
        Target::Ring => (W, H),
    }
}

pub fn geometry() -> &'static Geometry {
    static G: OnceLock<Geometry> = OnceLock::new();
    G.get_or_init(|| {
        let mut ops = build_ops();
        let mut verts = Vec::new();
        let mut indices: Vec<u16> = Vec::new();
        for op in ops.iter_mut() {
            let Op::Draw(d) = op else { continue };
            let (tw, th) = target_size(d.target);
            let (sw, sh) = d.source.size();
            let base = (verts.len() / 4) as u32;
            let (nx, ny) = d.grid;
            let (x0, y0, x1, y1) = d.rect;
            for j in 0..=ny {
                for i in 0..=nx {
                    let px = x0 as f64 + (x1 - x0) as f64 * i as f64 / nx as f64;
                    let py = y0 as f64 + (y1 - y0) as f64 * j as f64 / ny as f64;
                    // texel coordinate t = p * scale + offset  =>  uv = t / size
                    let u = (px * d.map.scale[0] + d.map.offset[0]) / sw as f64;
                    let v = (py * d.map.scale[1] + d.map.offset[1]) / sh as f64;
                    verts.extend_from_slice(&[
                        (px / tw as f64 * 2.0 - 1.0) as f32,
                        (py / th as f64 * 2.0 - 1.0) as f32,
                        u as f32,
                        v as f32,
                    ]);
                }
            }
            d.first_index = indices.len() as u32;
            for j in 0..ny {
                for i in 0..nx {
                    let a = base + j * (nx + 1) + i;
                    let b = a + 1;
                    let c = a + nx + 1;
                    let e = c + 1;
                    for idx in [a, b, e, a, e, c] {
                        indices.push(u16::try_from(idx).expect("atlas geometry exceeds u16 indices"));
                    }
                }
            }
            d.index_count = indices.len() as u32 - d.first_index;
        }
        Geometry { verts, indices, ops }
    })
}

/// Texel shift used by the producer: 0 on the probe pass, 1..=31 on every timed pass,
/// so a skipped copy leaves visibly shifted (stale) content behind.
pub fn atlas_shift(seq: u64, probe: bool) -> i32 {
    if probe {
        0
    } else {
        1 + (seq % 31) as i32
    }
}

fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Static source texel (RGB 16..=175, A 64..=255).
pub fn src_texel(x: i32, y: i32) -> [u8; 4] {
    let h = mix32((x as u32).wrapping_mul(0x9e37_79b9) ^ (y as u32).wrapping_mul(0x85eb_ca6b) ^ 0x5a17_a5e5);
    [16 + (h % 160) as u8, 16 + ((h >> 8) % 160) as u8, 16 + ((h >> 16) % 160) as u8, 64 + ((h >> 24) % 192) as u8]
}

/// Source texture bytes (RGBA8, row 0 first).
pub fn src_texture_bytes() -> Vec<u8> {
    let mut v = Vec::with_capacity((SRC_W * SRC_H * 4) as usize);
    for y in 0..SRC_H {
        for x in 0..SRC_W {
            v.extend_from_slice(&src_texel(x, y));
        }
    }
    v
}

fn q(f: f32) -> u8 {
    (f.clamp(0.0, 1.0) * 255.0).round() as u8
}

struct Img {
    w: i32,
    h: i32,
    px: Vec<[u8; 4]>,
}

impl Img {
    fn new(w: i32, h: i32, c: [u8; 4]) -> Self {
        Self { w, h, px: vec![c; (w * h) as usize] }
    }
    fn get(&self, x: i32, y: i32) -> [u8; 4] {
        self.px[(y.clamp(0, self.h - 1) * self.w + x.clamp(0, self.w - 1)) as usize]
    }
    fn set(&mut self, x: i32, y: i32, c: [u8; 4]) {
        self.px[(y * self.w + x) as usize] = c;
    }
}

fn texel_index(p: i32, scale: f64, offset: f64) -> i32 {
    ((p as f64 + 0.5) * scale + offset).floor() as i32
}

/// Fault switches used by the unit tests to prove the frame check catches them.
#[derive(Clone, Copy, Default)]
struct Faults {
    skip_copy: Option<usize>,
    alpha_leak: bool,
    ignore_scissor: bool,
    copy_off_by_one: bool,
    /// Rasterises 1 px beyond every triangle's bounds (only the scissor clips it).
    loose_bounds: bool,
}

struct SimState {
    copy_tex: Img,
    /// The finished atlas, as the ring samples it.
    atlas: Img,
}

/// One pixel of a draw: the shader's color for the texel `t`, blended into `dst`.
fn shade(d: &DrawOp, t: [u8; 4], dst: [u8; 4], alpha_leak: bool) -> [u8; 4] {
    let [tf, df, bc] = [t, dst, BLEND_CONST].map(|p| p.map(|c| c as f32 / 255.0));
    let mut out = dst;
    for c in 0..3 {
        let s = tf[c] * d.k[0] + tf[3] * d.k[1];
        out[c] = q(match d.blend {
            Blend::Replace => s,
            Blend::Add => s + df[c],
            Blend::AddConst => s + df[c] * bc[c],
        });
    }
    if d.write_alpha || alpha_leak {
        out[3] = q(tf[3]);
    }
    out
}

fn simulate(shift: i32, faults: Faults, state: &mut SimState) -> Vec<[u8; 3]> {
    let src =
        Img { w: SRC_W, h: SRC_H, px: (0..SRC_H).flat_map(|y| (0..SRC_W).map(move |x| src_texel(x, y))).collect() };
    let mut prod = Img::new(PROD_W, PROD_H, [0; 4]);
    let mut atlas = Img::new(ATLAS_W, ATLAS_H, [0; 4]);
    let mut ring = Img::new(W, H, [0; 4]);
    let mut copy_no = 0usize;
    for op in &geometry().ops {
        match op {
            Op::ClearAtlas => atlas = Img::new(ATLAS_W, ATLAS_H, ATLAS_CLEAR),
            Op::Copy(c) => {
                let skip = faults.skip_copy == Some(copy_no);
                copy_no += 1;
                if skip {
                    continue;
                }
                let d = if faults.copy_off_by_one { 1 } else { 0 };
                for y in 0..c.size.1 {
                    for x in 0..c.size.0 {
                        let t = atlas.get(c.src.0 + x + d, c.src.1 + y);
                        state.copy_tex.set(c.dst.0 + x, c.dst.1 + y, t);
                    }
                }
            }
            Op::Draw(d) => {
                let (tw, th) = target_size(d.target);
                let (mut sx0, mut sy0, mut sx1, mut sy1) = match d.scissor {
                    Some((x, y, w, h)) => (x, y, x + w, y + h),
                    None => (0, 0, tw, th),
                };
                if faults.ignore_scissor && d.scissor.is_some() {
                    (sx0, sy0, sx1, sy1) = (0, 0, tw, th);
                }
                let g = if faults.loose_bounds { 1 } else { 0 };
                let x0 = (d.rect.0 - g).max(sx0).max(0);
                let y0 = (d.rect.1 - g).max(sy0).max(0);
                let x1 = (d.rect.2 + g).min(sx1).min(tw);
                let y1 = (d.rect.3 + g).min(sy1).min(th);
                let off_x = d.map.offset[0] + if d.shifted { shift as f64 } else { 0.0 };
                for y in y0..y1 {
                    for x in x0..x1 {
                        let tx = texel_index(x, d.map.scale[0], off_x);
                        let ty = texel_index(y, d.map.scale[1], d.map.offset[1]);
                        let t = match d.source {
                            Source::Src => src.get(tx, ty),
                            Source::Prod => prod.get(tx, ty),
                            Source::CopyTex => state.copy_tex.get(tx, ty),
                            Source::Atlas => atlas.get(tx, ty),
                        };
                        let img = match d.target {
                            Target::Producer => &mut prod,
                            Target::Atlas => &mut atlas,
                            Target::Ring => &mut ring,
                        };
                        img.set(x, y, shade(d, t, img.get(x, y), faults.alpha_leak));
                    }
                }
            }
        }
    }
    state.atlas = atlas;
    ring.px.iter().map(|p| [p[0], p[1], p[2]]).collect()
}

fn fresh_state() -> SimState {
    let atlas = || Img::new(ATLAS_W, ATLAS_H, [0; 4]);
    SimState { copy_tex: atlas(), atlas: atlas() }
}

/// The probe frame (shift 0), row 0 first, `W * H` RGB pixels, and the atlas behind it.
fn reference() -> &'static (Vec<[u8; 3]>, Img) {
    static F: OnceLock<(Vec<[u8; 3]>, Img)> = OnceLock::new();
    F.get_or_init(|| {
        let mut state = fresh_state();
        let frame = simulate(0, Faults::default(), &mut state);
        (frame, state.atlas)
    })
}

/// The color of the ring for one texel of the atlas: all of its draws take the same one.
fn ring_color(texel: [u8; 4]) -> [u8; 3] {
    let [r, g, b, _] = geometry().ops.iter().fold([0; 4], |dst, op| match op {
        Op::Draw(d) if d.target == Target::Ring => shade(d, texel, dst, false),
        _ => dst,
    });
    [r, g, b]
}

/// The atlas is wider and lower than the ring, so some samples lie closer than
/// this to the next texel (in texels). There a GPU may take either one: the APIs
/// promise only 4 bits below the pixel for a vertex, which moves a sample by up
/// to 0.042 texels, and coordinates of 16 bits, as SwiftShader has them, add 0.013.
const EDGE: f64 = 1.0 / 16.0;

/// The texels that a pixel of the ring may show along one axis.
fn texels_at(pixel: i32, atlas: i32, ring: i32) -> std::ops::RangeInclusive<i32> {
    let scale = atlas as f64 / ring as f64;
    texel_index(pixel, scale, -EDGE)..=texel_index(pixel, scale, EDGE)
}

/// Verifies every pixel of the clean probe frame (`rgba` row 0 = framebuffer row 0).
pub fn verify_atlas_frame(rgba: &[u8], chain_ok: bool) -> CheckSummary {
    let tol = FullTestId::FboFeedbackAtlas.spec().tolerance;
    let (frame, atlas) = reference();
    crate::cpu_ref::verify_rgb_frame(tol, rgba, chain_ok, |x, y| {
        let at = (y * W + x) as usize;
        let shown = |c: &[u8; 3]| c.iter().zip(&rgba[at * 4..]).all(|(a, b)| a.abs_diff(*b) <= tol);
        if shown(&frame[at]) {
            return frame[at];
        }
        let (columns, rows) = (texels_at(x, ATLAS_W, W), texels_at(y, ATLAS_H, H));
        let mut colors = rows.flat_map(|ty| columns.clone().map(move |tx| ring_color(atlas.get(tx, ty))));
        colors.find(shown).unwrap_or(frame[at])
    })
}

/// Pixels written per pass (producer, atlas clear + 2 base draws, 6 copies + 6
/// sampled-back draws, 2 composite draws) in millions.
pub fn mpix_per_pass() -> f64 {
    let rounds: i32 = ROUNDS.iter().map(|r| r.size.0 * r.size.1).sum();
    let px = PROD_W * PROD_H + ATLAS_W * ATLAS_H + 2 * PROD_W * PROD_H + 2 * rounds + 2 * W * H;
    px as f64 / 1e6
}

pub fn triangles_per_pass() -> u32 {
    geometry()
        .ops
        .iter()
        .filter_map(|o| match o {
            Op::Draw(d) => Some(d.index_count / 3),
            _ => None,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expected_frame() -> &'static [[u8; 3]] {
        &reference().0
    }

    fn bad_pixels(a: &[[u8; 3]], b: &[[u8; 3]]) -> usize {
        let tol = FullTestId::FboFeedbackAtlas.spec().tolerance as i32;
        a.iter().zip(b).filter(|(p, q)| (0..3).any(|c| (p[c] as i32 - q[c] as i32).abs() > tol)).count()
    }

    #[test]
    fn op_list_matches_workload_shape() {
        let g = geometry();
        let copies: Vec<_> =
            g.ops.iter().filter_map(|o| if let Op::Copy(c) = o { Some(c.size) } else { None }).collect();
        assert_eq!(copies, vec![(257, 137), (129, 69), (60, 35), (65, 30), (124, 69), (129, 64)]);
        let tris: Vec<u32> = g
            .ops
            .iter()
            .filter_map(|o| match o {
                Op::Draw(d) if d.source == Source::CopyTex => Some(d.index_count / 3),
                _ => None,
            })
            .collect();
        assert_eq!(tris, vec![80, 24, 30, 24, 80, 80]);
        for r in &ROUNDS {
            let (x, y) = r.draw_dst;
            if let Some((sx, sy, sw, sh)) = r.broad_scissor {
                assert_eq!((sw, sh), (480, 272));
                assert!(sx <= x && x + r.size.0 <= sx + sw && sy <= y && y + r.size.1 <= sy + sh);
                assert!(sw * sh > 3 * r.size.0 * r.size.1, "scissor must be much broader than the draw");
            }
        }
        assert_eq!(ROUNDS.iter().filter(|r| r.broad_scissor.is_some()).count(), 4);
        for o in &g.ops {
            if let Op::Copy(c) = o {
                assert!(c.src.0 >= 0 && c.src.0 + c.size.0 <= ATLAS_W && c.src.1 >= 0 && c.src.1 + c.size.1 <= ATLAS_H);
                assert!(c.dst.0 >= 0 && c.dst.0 + c.size.0 <= ATLAS_W && c.dst.1 >= 0 && c.dst.1 + c.size.1 <= ATLAS_H);
            }
            if let Op::Draw(d) = o {
                assert!(d.index_count > 0 && d.index_count % 3 == 0);
                if d.source == Source::CopyTex {
                    let tris = d.index_count / 3;
                    assert!((6..=80).contains(&tris), "{tris}");
                    assert!(!d.write_alpha);
                }
            }
        }
        // every round's copy reads what the previous round drew
        for w in ROUNDS.windows(2) {
            let (prev_dst, prev_sz) = (w[0].draw_dst, w[0].size);
            let (src, sz) = (w[1].copy_src, w[1].size);
            let ox = src.0.max(prev_dst.0) < (src.0 + sz.0).min(prev_dst.0 + prev_sz.0);
            let oy = src.1.max(prev_dst.1) < (src.1 + sz.1).min(prev_dst.1 + prev_sz.1);
            assert!(ox && oy, "round copies must chain");
        }
        assert!(g.indices.len() < 65536 && g.verts.len() / 4 < 65536);
        assert!(triangles_per_pass() > 1500);
        assert!((mpix_per_pass() - 1.374).abs() < 0.01, "{}", mpix_per_pass());
    }

    #[test]
    fn frame_has_structure_and_shift_changes_it() {
        let f = expected_frame();
        let distinct: std::collections::HashSet<_> = f.iter().collect();
        assert!(distinct.len() > 5000);
        let shifted = simulate(7, Faults::default(), &mut fresh_state());
        assert!(bad_pixels(f, &shifted) > 100_000);
    }

    #[test]
    fn every_copy_is_required() {
        for k in 0..ROUNDS.len() {
            // copy texture holds a previous timed pass (shift 1..=31)
            let mut st = fresh_state();
            simulate(1 + k as i32 * 5, Faults::default(), &mut st);
            let faulty = simulate(0, Faults { skip_copy: Some(k), ..Default::default() }, &mut st);
            let n = bad_pixels(expected_frame(), &faulty);
            assert!(n > 300, "skipping copy {k} only changes {n} pixels");
        }
    }

    #[test]
    fn alpha_mask_scissor_and_copy_offsets_are_checked() {
        let exp = expected_frame();
        for (name, f) in [
            ("alpha leak", Faults { alpha_leak: true, ..Default::default() }),
            ("scissor ignored", Faults { ignore_scissor: true, ..Default::default() }),
            ("copy off by one", Faults { copy_off_by_one: true, ..Default::default() }),
            ("loose triangle bounds", Faults { loose_bounds: true, ..Default::default() }),
        ] {
            let n = bad_pixels(exp, &simulate(0, f, &mut fresh_state()));
            assert!(n > 200, "{name}: only {n} pixels differ");
        }
    }

    #[test]
    fn samples_beside_the_edge_of_a_texel_may_take_the_next_one() {
        let (frame, atlas) = reference();
        // the ring of a GPU whose samples all land `off` texels beside their place
        let ring = |off: f64| -> Vec<[u8; 3]> {
            let (sx, sy) = (ATLAS_W as f64 / W as f64, ATLAS_H as f64 / H as f64);
            let texel = |i| atlas.get(texel_index(i % W, sx, off), texel_index(i / W, sy, off));
            (0..W * H).map(|i| ring_color(texel(i))).collect()
        };
        let missed = |ring: &[[u8; 3]]| {
            let rgba: Vec<u8> = ring.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
            (W * H) as u32 - verify_atlas_frame(&rgba, true).probes_passed
        };
        assert!(ring(0.0) == *frame);
        for off in [-0.05, 0.05] {
            let moved = ring(off);
            assert!(bad_pixels(&moved, frame) > 20_000, "{off} moves hardly any sample over an edge");
            assert_eq!(missed(&moved), 0, "{off}");
        }
        for off in [-0.2, 0.2, 1.0] {
            let n = missed(&ring(off));
            assert!(n > 40_000, "{off}: only {n} pixels are noticed");
        }
    }

    #[test]
    fn whole_frame_verifier_flags_single_pixel() {
        let exp = expected_frame();
        let mut rgba: Vec<u8> = exp.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        assert_eq!(verify_atlas_frame(&rgba, true).probes_passed, (W * H) as u32);
        let (x, y) = (501, 237);
        rgba[((y * W + x) * 4 + 1) as usize] ^= 0x40;
        let c = verify_atlas_frame(&rgba, true);
        assert_eq!(c.probes_passed, (W * H) as u32 - 1);
        assert_eq!(c.first_mismatch.map(|m| (m.x, m.y)), Some((x, y)));
    }
}
