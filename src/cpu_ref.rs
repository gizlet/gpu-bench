//! Pure CPU analytical reference evaluators, deterministic procedural textures,
//! geometry generators and 4-FBO anti-cheat chain verification for all 6 Basic
//! and the G1–G11 Full tests (G12 lives in `cpu_ref_g12.rs`). Zero GPU or window dependencies so `cargo test` verifies
//! every formula headlessly.

use crate::api::GraphicsApi;
use crate::result::{CheckSummary, PixelMismatch};
use crate::score::{FullTestId, OFFSCREEN};

pub const W: i32 = OFFSCREEN.0;
pub const H: i32 = OFFSCREEN.1;
pub const CLEAR_BG: [u8; 4] = [12, 16, 22, 255];
pub const SKY_BG: [u8; 4] = [104, 138, 170, 255];
pub const HUD_PANEL: [u8; 3] = [18, 26, 38];

/// Deterministic 32-bit hash mapped to `[0, 1)`.
#[inline]
pub fn hash(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x >> 8) as f32 / 16_777_216.0
}

#[inline]
pub fn hash3(a: u32, b: u32, c: u32) -> f32 {
    hash(a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77) ^ c.wrapping_mul(0xc2b2_ae3d))
}

#[inline]
pub fn to_u8_rgb(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

#[inline]
pub fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

#[inline]
pub fn fract(v: f32) -> f32 {
    v - v.floor()
}

#[inline]
pub fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn glsl_mod(x: f32, y: f32) -> f32 {
    x - y * (x / y).floor()
}

#[inline]
pub fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// IEC 61966-2-1 sRGB u8 to linear float.
pub fn srgb_u8_to_linear(u: u8) -> f32 {
    let c = u as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// IEEE 754 binary16 encoder (normal/subnormal/zero/clamp, finite inputs).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// IEEE 754 binary16 decoder.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

// ============================================================================
// Column-major Mat4 (OpenGL [-1,1] Z and Vulkan [0,1] Z)
// ============================================================================

/// Column-major 4x4 matrix (`m[col*4 + row]`).
pub type Mat4 = [f32; 16];

#[allow(dead_code)]
pub fn mat4_identity() -> Mat4 {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}

pub fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0f32;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

pub fn mat4_mul_vec4(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    ]
}

pub fn mat4_look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let s = normalize3(cross3(f, up));
    let u = cross3(s, f);
    [
        s[0],
        u[0],
        -f[0],
        0.0,
        s[1],
        u[1],
        -f[1],
        0.0,
        s[2],
        u[2],
        -f[2],
        0.0,
        -dot3(s, eye),
        -dot3(u, eye),
        dot3(f, eye),
        1.0,
    ]
}

/// Standard OpenGL right-handed perspective matrix (`z_ndc ∈ [-1, 1]`).
pub fn mat4_perspective_gl(fovy_deg: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fovy_deg.to_radians() * 0.5).tan();
    let nf = 1.0 / (near - far);
    [
        f / aspect,
        0.0,
        0.0,
        0.0,
        0.0,
        f,
        0.0,
        0.0,
        0.0,
        0.0,
        (far + near) * nf,
        -1.0,
        0.0,
        0.0,
        2.0 * far * near * nf,
        0.0,
    ]
}

/// Vulkan right-handed perspective matrix (`z_ndc ∈ [0, 1]`, matching OpenGL Y with positive viewport).
pub fn mat4_perspective_vk(fovy_deg: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fovy_deg.to_radians() * 0.5).tan();
    let nf = 1.0 / (near - far);
    [f / aspect, 0.0, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, far * nf, -1.0, 0.0, 0.0, far * near * nf, 0.0]
}

pub fn view_proj_gl(eye: [f32; 3], target: [f32; 3], fovy_deg: f32, aspect: f32) -> Mat4 {
    mat4_mul(mat4_perspective_gl(fovy_deg, aspect, 0.5, 120.0), mat4_look_at(eye, target, [0.0, 1.0, 0.0]))
}

pub fn view_proj_vk(eye: [f32; 3], target: [f32; 3], fovy_deg: f32, aspect: f32) -> Mat4 {
    mat4_mul(mat4_perspective_vk(fovy_deg, aspect, 0.5, 120.0), mat4_look_at(eye, target, [0.0, 1.0, 0.0]))
}

/// Projects world point `p` into `w × h` framebuffer coordinates (row 0 at bottom).
pub fn project_point(vp: &Mat4, p: [f32; 3], w: f32, h: f32) -> Option<(f32, f32, f32)> {
    let c = mat4_mul_vec4(vp, [p[0], p[1], p[2], 1.0]);
    if c[3] <= 0.01 {
        return None;
    }
    Some(((c[0] / c[3] * 0.5 + 0.5) * w, (c[1] / c[3] * 0.5 + 0.5) * h, c[3]))
}

// ============================================================================
// Probe Checks & Evaluation
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum Expect {
    /// Exact color within per-channel tolerance.
    Color([u8; 3], u8),
    /// Lit surface: proportional to base albedo within tolerance.
    Lit([f32; 3], u8),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Probe {
    pub x: i32,
    pub y: i32,
    pub expect: Expect,
}

impl Probe {
    pub fn color(x: i32, y: i32, rgb: [u8; 3], tol: u8) -> Self {
        Self { x, y, expect: Expect::Color(rgb, tol) }
    }

    pub fn lit(x: i32, y: i32, albedo: [f32; 3], tol: u8) -> Self {
        Self { x, y, expect: Expect::Lit(albedo, tol) }
    }

    pub fn expected_rgb(&self, actual: [u8; 3]) -> ([u8; 3], u32, u32) {
        match &self.expect {
            Expect::Color(c, tol) => {
                let d = (0..3).map(|i| (actual[i] as i32 - c[i] as i32).unsigned_abs()).max().unwrap_or(0);
                (*c, d, *tol as u32)
            }
            Expect::Lit(c, tol) => {
                let p = actual.map(|v| v as f32);
                let cc = c.map(|v| v * 255.0);
                let denom = (cc[0] * cc[0] + cc[1] * cc[1] + cc[2] * cc[2]).max(1e-6);
                let raw_k = (p[0] * cc[0] + p[1] * cc[1] + p[2] * cc[2]) / denom;
                let k = raw_k.clamp(0.2, 1.2);
                let exp = [0, 1, 2].map(|i| (k * cc[i]).clamp(0.0, 255.0).round() as u8);
                let d = (0..3).map(|i| (actual[i] as i32 - exp[i] as i32).unsigned_abs()).max().unwrap_or(0);
                let extra = if !(0.2..=1.2).contains(&raw_k) { 255 } else { d };
                (exp, extra, *tol as u32)
            }
        }
    }
}

/// Evaluates all probes against a pixel reader `(x, y) -> [u8; 3]`, returning a
/// structured `CheckSummary` including exact `max_delta` and `first_mismatch`.
pub fn evaluate_probes(probes: &[Probe], chain_ok: bool, read_px: impl FnMut(i32, i32) -> [u8; 3]) -> CheckSummary {
    evaluate_pixels(probes.iter().cloned(), chain_ok, read_px)
}

pub fn evaluate_pixels(
    probes: impl Iterator<Item = Probe>,
    chain_ok: bool,
    mut read_px: impl FnMut(i32, i32) -> [u8; 3],
) -> CheckSummary {
    let mut total = 0u32;
    let mut passed = 0u32;
    let mut max_delta = 0u32;
    let mut max_tol = 0u32;
    let mut first_mismatch = None;

    for p in probes {
        total += 1;
        let actual = read_px(p.x, p.y);
        let (expected, delta, tol) = p.expected_rgb(actual);
        max_delta = max_delta.max(delta);
        max_tol = max_tol.max(tol);
        if delta <= tol {
            passed += 1;
        } else if first_mismatch.is_none() {
            first_mismatch = Some(PixelMismatch { x: p.x, y: p.y, expected, actual });
        }
    }

    CheckSummary { probes_total: total, probes_passed: passed, max_delta, tolerance: max_tol, chain_ok, first_mismatch }
}

/// Compare the clean readback in framebuffer order without allocating a frame of probes.
pub(crate) fn verify_rgb_frame(
    tol: u8,
    rgba: &[u8],
    chain_ok: bool,
    expected: impl Fn(i32, i32) -> [u8; 3],
) -> CheckSummary {
    let expected = &expected;
    let pixels = (0..H).flat_map(|y| (0..W).map(move |x| Probe::color(x, y, expected(x, y), tol)));
    check_rgb_pixels(rgba, chain_ok, pixels)
}

pub(crate) fn check_rgb_pixels(rgba: &[u8], chain_ok: bool, pixels: impl Iterator<Item = Probe>) -> CheckSummary {
    assert_eq!(rgba.len(), (W * H * 4) as usize);
    evaluate_pixels(pixels, chain_ok, |x, y| {
        let i = ((y * W + x) * 4) as usize;
        [rgba[i], rgba[i + 1], rgba[i + 2]]
    })
}

// ============================================================================
// 4-FBO Anti-Cheat Chain Mathematics
// ============================================================================

/// The 3 interior sample UVs used by the `8×8` feedback chain stamp for pass `seq`.
/// Always stay in `[0.15, 0.85]` so they never overlap the `8×8` bottom-left stamp.
pub fn chain_sample_uvs(seq: u64) -> [[f32; 2]; 3] {
    let s = (seq & 0xFFFF) as u32;
    [
        [
            0.18 + 0.64 * hash(s.wrapping_mul(131).wrapping_add(7)),
            0.18 + 0.64 * hash(s.wrapping_mul(257).wrapping_add(19)),
        ],
        [
            0.18 + 0.64 * hash(s.wrapping_mul(389).wrapping_add(31)),
            0.18 + 0.64 * hash(s.wrapping_mul(521).wrapping_add(43)),
        ],
        [
            0.18 + 0.64 * hash(s.wrapping_mul(641).wrapping_add(59)),
            0.18 + 0.64 * hash(s.wrapping_mul(773).wrapping_add(71)),
        ],
    ]
}

/// Deterministic pass-sequence mix vector for the `8×8` chain stamp.
pub fn chain_seq_mix(seq: u64) -> [f32; 3] {
    let sf = (seq % 4096) as f32;
    [fract(sf * 0.137 + 0.19), fract(sf * 0.293 + 0.41), fract(sf * 0.419 + 0.67)]
}

/// Expected `8×8` chain stamp RGB given the previous FBO's stamp & 3 interior pixels.
pub fn chain_expected_rgb(prev_stamp: [u8; 3], p1: [u8; 3], p2: [u8; 3], p3: [u8; 3], seq: u64) -> [u8; 3] {
    let mix_v = chain_seq_mix(seq);
    let f = |u: u8| u as f32 / 255.0;
    let out = [0, 1, 2].map(|c| {
        let fold = fract(f(prev_stamp[c]) * 0.53 + f(p1[c]) * 0.17 + f(p2[c]) * 0.19 + f(p3[c]) * 0.23 + mix_v[c]);
        0.12 + 0.82 * fold
    });
    to_u8_rgb(out)
}

/// A sample this close to the edge of a texel, in texels, may get the one on
/// either side. The APIs promise a vertex only 4 bits below the pixel, which
/// shifts interpolated coordinates, and SwiftShader cuts a coordinate to 16 bits,
/// about 1/100 of a texel here.
const TEXEL_EDGE: f64 = 1.0 / 16.0;

/// The texels that a sample at `at` may get along one axis, both in texels.
pub fn texels_near(at: f64) -> std::ops::RangeInclusive<i32> {
    (at - TEXEL_EDGE).floor() as i32..=(at + TEXEL_EDGE).floor() as i32
}

/// Whether the stamp of pass `seq` was made from the previous image, whose pixels `prev` reads.
pub fn chain_link_matches(stamp: [u8; 3], seq: u64, mut prev: impl FnMut(i32, i32) -> [u8; 3]) -> bool {
    let prev_stamp = prev(4, 4);
    let samples = chain_sample_uvs(seq).map(|[u, v]| {
        let (columns, rows) = (texels_near(u as f64 * W as f64), texels_near(v as f64 * H as f64));
        rows.flat_map(|y| columns.clone().map(move |x| (x, y))).map(|(x, y)| prev(x, y)).collect::<Vec<_>>()
    });
    let [p1, p2, p3] = &samples;
    p1.iter().any(|&a| p2.iter().any(|&b| p3.iter().any(|&c| chain_link_valid(stamp, prev_stamp, a, b, c, seq))))
}

/// Verifies that `stamp` is live (non-zero, within active band) and matches the
/// chained output computed from the previous FBO's stamp + 3 interior points.
fn chain_link_valid(
    actual_stamp: [u8; 3],
    prev_stamp: [u8; 3],
    p1: [u8; 3],
    p2: [u8; 3],
    p3: [u8; 3],
    seq: u64,
) -> bool {
    if actual_stamp == [0, 0, 0] {
        return false;
    }
    if actual_stamp.iter().any(|&v| !(20..=250).contains(&v)) {
        return false;
    }
    let expected = chain_expected_rgb(prev_stamp, p1, p2, p3, seq);
    // Allow ±8 tolerance for bilinear sampling vs exact texel and 8-bit quantization.
    (0..3).all(|c| (actual_stamp[c] as i32 - expected[c] as i32).abs() <= 8)
}

/// Checks batch-level chain liveness across timed batches (detects frozen or zero stamps).
pub fn chain_batches_live(stamps: &[[u8; 3]]) -> bool {
    if stamps.is_empty() {
        return false;
    }
    if stamps.iter().any(|&s| s == [0, 0, 0] || s.iter().any(|&v| !(20..=250).contains(&v))) {
        return false;
    }
    if stamps.len() >= 2 && stamps.windows(2).all(|w| w[0] == w[1]) {
        return false;
    }
    true
}

// ============================================================================
// Basic 6 Workloads — Shared Procedural Data & Probes
// ============================================================================

pub const FILL_SIZE: u32 = 256;
pub const FILL_LAYERS: u32 = 8;
pub const FILL_ALPHA: f32 = 0.35;

pub fn fill_texel(x: u32, y: u32) -> [u8; 4] {
    let band = ((x + 2 * y) % 64) as f32 / 63.0;
    let tri = 1.0 - (band * 2.0 - 1.0).abs();
    let grain = hash3(x, y, 11);
    let r = 40.0 + 170.0 * tri + 40.0 * grain;
    let g = 70.0 + 120.0 * (1.0 - tri) + 50.0 * hash3(x, y, 12);
    let b = 110.0 + 100.0 * hash3(x / 8, y / 8, 13) + 40.0 * grain;
    let a = 140.0 + 115.0 * hash3(x, y, 14);
    [r, g, b, a].map(|v| v.min(255.0) as u8)
}

pub fn fill_layer_tint(l: u32) -> [f32; 3] {
    const TINTS: [[f32; 3]; 8] = [
        [1.0, 0.55, 0.35],
        [0.4, 0.9, 1.0],
        [0.75, 1.0, 0.4],
        [1.0, 0.85, 0.3],
        [0.6, 0.5, 1.0],
        [0.35, 1.0, 0.75],
        [1.0, 0.45, 0.7],
        [0.9, 0.9, 0.9],
    ];
    TINTS[l as usize % 8]
}

pub fn fill_probe_offsets(l: u32) -> (u32, u32) {
    ((l * 37) % FILL_SIZE, (l * 91 + 13) % FILL_SIZE)
}

pub fn fill_probes() -> Vec<Probe> {
    [(37, 41), (301, 222), (517, 97), (128, 433)]
        .into_iter()
        .map(|(x, y)| {
            let mut dst = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]].map(f32::from);
            for l in 0..FILL_LAYERS {
                let (ox, oy) = fill_probe_offsets(l);
                let t = fill_texel((x as u32 + ox) % FILL_SIZE, (y as u32 + oy) % FILL_SIZE);
                let tint = fill_layer_tint(l);
                let a = t[3] as f32 / 255.0 * FILL_ALPHA;
                for c in 0..3 {
                    dst[c] = (t[c] as f32 * tint[c] * a + dst[c] * (1.0 - a)).round();
                }
            }
            Probe::color(x, y, dst.map(|v| v as u8), 8)
        })
        .collect()
}

pub fn basic_alu_color(px: f32, py: f32, phase: f32) -> [f32; 3] {
    let aspect = W as f32 / H as f32;
    let p = ((px / W as f32 - 0.5) * aspect * 6.0, (py / H as f32 - 0.5) * 6.0);
    let (mut h, mut g, mut a) = (0.0f32, (0.0f32, 0.0f32), 0.5f32);
    for k in 0..24 {
        let fk = k as f32;
        let d = ((fk * 2.399963).cos(), (fk * 2.399963).sin());
        let f = 0.6 + 0.09 * fk;
        let s = (d.0 * p.0 + d.1 * p.1) * f + phase * (0.3 + 0.02 * fk) + fk * 1.7;
        h += a * s.sin();
        let w = a * f * s.cos();
        g.0 += w * d.0;
        g.1 += w * d.1;
        a *= 0.93;
    }
    let n = normalize3([-0.35 * g.0, -0.35 * g.1, 1.0]);
    let l = normalize3([0.4, 0.5, 0.75]);
    let diff = dot3(n, l).max(0.0);
    let hv = normalize3([l[0], l[1], l[2] + 1.0]);
    let spec = dot3(n, hv).max(0.0).powf(12.0);
    let lit = 0.25 + 0.75 * diff;
    [0.0f32, 2.1, 4.2].map(|o| (0.5 + 0.5 * (o + 1.3 * h).cos()) * lit + 0.3 * spec)
}

pub fn basic_alu_probes() -> Vec<Probe> {
    [(53, 61), (322, 240), (590, 77), (140, 420)]
        .into_iter()
        .map(|(x, y)| {
            let at = |dx: i32, dy: i32| to_u8_rgb(basic_alu_color((x + dx) as f32 + 0.5, (y + dy) as f32 + 0.5, 0.0));
            let center = at(0, 0);
            let spread = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .into_iter()
                .flat_map(|(dx, dy)| {
                    let n = at(dx, dy);
                    (0..3).map(move |c| (n[c] as i32 - center[c] as i32).unsigned_abs())
                })
                .max()
                .unwrap_or(0);
            Probe::color(x, y, center, (8 + spread).min(64) as u8)
        })
        .collect()
}

pub const GEOM_COLS: u32 = 12;
pub const GEOM_COUNT: u32 = 68;
pub const GEOM_SPACING: f32 = 2.6;
pub const ROCK_REACH: f32 = 1.15;
pub const GEOM_EYE: [f32; 3] = [0.0, 9.0, 16.0];
pub const GEOM_TARGET: [f32; 3] = [0.0, 0.0, -5.0];
pub const GEOM_FOV: f32 = 50.0;

pub const GEOM_PALETTE: [[f32; 3]; 6] = [
    [0.90, 0.30, 0.22],
    [0.25, 0.80, 0.35],
    [0.25, 0.45, 0.90],
    [0.88, 0.75, 0.20],
    [0.70, 0.30, 0.85],
    [0.20, 0.80, 0.80],
];

pub type RockInstance = ([f32; 4], [f32; 4]);

pub fn geom_instances() -> Vec<RockInstance> {
    (0..GEOM_COUNT)
        .map(|n| {
            let (row, col) = (n / GEOM_COLS, n % GEOM_COLS);
            let x = (col as f32 - (GEOM_COLS - 1) as f32 / 2.0) * GEOM_SPACING + (hash3(n, 1, 0) - 0.5) * 0.4;
            let z = -(row as f32) * GEOM_SPACING + (hash3(n, 2, 0) - 0.5) * 0.4;
            let scale = 0.7 + 0.3 * hash3(n, 3, 0);
            let c = GEOM_PALETTE[(n % 6) as usize];
            ([x, 0.0, z, scale], [c[0], c[1], c[2], hash3(n, 4, 0) * std::f32::consts::TAU])
        })
        .collect()
}

pub fn rock_mesh(segments: u32, rings: u32, seed: u32) -> (Vec<f32>, Vec<f32>, Vec<u16>) {
    let bump = |i: u32, j: u32| {
        let h = hash(seed.wrapping_mul(7919) ^ i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663));
        0.82 + 0.3 * h
    };
    let mut pos = Vec::new();
    for j in 0..=rings {
        let v = j as f32 / rings as f32;
        let theta = v * std::f32::consts::PI;
        for i in 0..=segments {
            let u = i as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            let r = if j == 0 || j == rings { 1.0 } else { bump(i % segments, j) };
            pos.extend_from_slice(&[r * theta.sin() * phi.cos(), r * theta.cos(), r * theta.sin() * phi.sin()]);
        }
    }
    let row = segments + 1;
    let mut idx = Vec::new();
    for j in 0..rings {
        for i in 0..segments {
            let a = (j * row + i) as u16;
            let b = (j * row + i + 1) as u16;
            let c = ((j + 1) * row + i) as u16;
            let d = ((j + 1) * row + i + 1) as u16;
            if j != 0 {
                idx.extend_from_slice(&[a, b, c]);
            }
            if j != rings - 1 {
                idx.extend_from_slice(&[b, d, c]);
            }
        }
    }
    let mut nrm = vec![0.0f32; pos.len()];
    for t in idx.chunks(3) {
        let p = |k: u16| {
            let k = k as usize * 3;
            [pos[k], pos[k + 1], pos[k + 2]]
        };
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = cross3(u, w);
        for &k in t {
            let k = k as usize * 3;
            for axis in 0..3 {
                nrm[k + axis] += n[axis];
            }
        }
    }
    for n in nrm.chunks_mut(3) {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
        n.iter_mut().for_each(|v| *v /= len);
    }
    (pos, nrm, idx)
}

pub fn geom_probes(instances: &[RockInstance]) -> Vec<Probe> {
    let vp = view_proj_gl(GEOM_EYE, GEOM_TARGET, GEOM_FOV, W as f32 / H as f32);
    let front: Vec<(i32, i32, [f32; 3])> = instances
        .iter()
        .take(GEOM_COLS as usize)
        .filter_map(|(o, c)| {
            let (x, y, _) = project_point(&vp, [o[0], o[1], o[2]], W as f32, H as f32)?;
            ((30.0..W as f32 - 30.0).contains(&x) && (30.0..H as f32 - 30.0).contains(&y)).then_some((
                x as i32,
                y as i32,
                [c[0], c[1], c[2]],
            ))
        })
        .collect();
    let step = (front.len() / 4).max(1);
    let mut probes: Vec<Probe> = front.iter().step_by(step).take(4).map(|&(x, y, c)| Probe::lit(x, y, c, 14)).collect();
    let focal = H as f32 / 2.0 / (GEOM_FOV.to_radians() / 2.0).tan();
    let corners = [(4, H - 4), (W - 4, H - 4), (W / 2, H - 4), (4, 4), (W - 4, 4)];
    if let Some((x, y)) = corners.into_iter().find(|&(x, y)| {
        instances.iter().all(|(o, _)| match project_point(&vp, [o[0], o[1], o[2]], W as f32, H as f32) {
            Some((px, py, cw)) => {
                let reach = ROCK_REACH * o[3] * focal / cw + 4.0;
                (px - x as f32).hypot(py - y as f32) > reach
            }
            None => true,
        })
    }) {
        probes.push(Probe::color(x, y, [SKY_BG[0], SKY_BG[1], SKY_BG[2]], 3));
    }
    probes
}

pub const BATCH_REGIONS: u32 = 32;
pub const BATCH_QUADS: u32 = 28;
pub const BATCH_COLS: u32 = 8;

pub fn batch_region(r: u32) -> (i32, i32, i32, i32) {
    let (w, h) = (W / BATCH_COLS as i32, H / (BATCH_REGIONS / BATCH_COLS) as i32);
    ((r % BATCH_COLS) as i32 * w, (r / BATCH_COLS) as i32 * h, w, h)
}

/// Quad `(x, y, w, h, rgb)` in top-down 2D coordinates (`y = 0` at top).
pub fn batch_quad(seed: u32, r: u32, q: u32) -> (f32, f32, f32, f32, [u8; 3]) {
    let (rx, ry, rw, rh) = batch_region(r);
    let k = r * 64 + q;
    let w = 14.0 + 30.0 * hash3(seed, k, 1);
    let h = 14.0 + 30.0 * hash3(seed, k, 2);
    let x = rx as f32 - 12.0 + (rw as f32 + 24.0 - w) * hash3(seed, k, 3);
    let y = ry as f32 - 12.0 + (rh as f32 + 24.0 - h) * hash3(seed, k, 4);
    let color = [5, 6, 7].map(|s| (30.0 + 220.0 * hash3(seed, k, s)) as u8);
    (x, y, w, h, color)
}

pub fn batch_probes() -> Vec<Probe> {
    let mut probes = Vec::new();
    for r in [3, 12, 21, 30] {
        let (rx, ry, rw, rh) = batch_region(r);
        for q in (0..BATCH_QUADS).rev() {
            let (x, y, w, h, color) = batch_quad(0, r, q);
            let (px, py) = ((x + w / 2.0).floor() as i32, (y + h / 2.0).floor() as i32);
            let inside = px >= rx + 3 && px < rx + rw - 3 && py >= ry + 3 && py < ry + rh - 3;
            let around = |x: f32, y: f32, w: f32, h: f32| {
                x < (px + 3) as f32 && x + w > (px - 3) as f32 && y < (py + 3) as f32 && y + h > (py - 3) as f32
            };
            let covered = (q + 1..BATCH_QUADS).any(|later| {
                let (lx, ly, lw, lh, _) = batch_quad(0, r, later);
                around(lx, ly, lw, lh)
            });
            if inside && !covered {
                probes.push(Probe::color(px, H - 1 - py, color, 3));
                break;
            }
        }
    }
    probes
}

pub const TEX_SIZE: u32 = 1024;

pub fn tex_a_texel(x: u32, y: u32) -> [u8; 4] {
    let cell = hash3(x / 16, y / 16, 21);
    let grain = hash3(x, y, 22);
    [
        (40.0 + 150.0 * cell + 60.0 * grain) as u8,
        (60.0 + 120.0 * hash3(x / 16, y / 16, 23) + 70.0 * hash3(x, y, 24)) as u8,
        (90.0 + 100.0 * (1.0 - cell) + 60.0 * hash3(x, y, 25)) as u8,
        255,
    ]
}

pub fn tex_b_texel(x: u32, y: u32) -> [u8; 4] {
    let stripe = ((x + y) / 24 % 2) as f32;
    [
        (70.0 + 80.0 * stripe + 100.0 * hash3(x, y, 31)) as u8,
        (50.0 + 60.0 * hash3(x / 32, y / 32, 32) + 140.0 * hash3(x, y, 33)) as u8,
        (120.0 - 60.0 * stripe + 130.0 * hash3(x, y, 34)) as u8,
        255,
    ]
}

pub const TEX_PROBE_OFFS: [(u32, u32); 4] = [(0, 0), (311, 97), (53, 401), (777, 13)];

pub fn tex_bw_probes() -> Vec<Probe> {
    [(11, 17), (333, 251), (604, 9), (95, 466)]
        .into_iter()
        .map(|(x, y)| {
            let at =
                |i: usize| ((x as u32 + TEX_PROBE_OFFS[i].0) % TEX_SIZE, (y as u32 + TEX_PROBE_OFFS[i].1) % TEX_SIZE);
            let texels = [
                tex_a_texel(at(0).0, at(0).1),
                tex_a_texel(at(1).0, at(1).1),
                tex_b_texel(at(2).0, at(2).1),
                tex_b_texel(at(3).0, at(3).1),
            ];
            let rgb = [0, 1, 2].map(|c| (texels.iter().map(|t| t[c] as f32).sum::<f32>() / 4.0).round() as u8);
            Probe::color(x, y, rgb, 6)
        })
        .collect()
}

pub const SCENE_ROCKS: u32 = 64;
pub const SCENE_FOV: f32 = 55.0;
pub const SCENE_PARTICLES: u32 = 320;
pub const SCENE_PALETTE: [[f32; 3]; 5] =
    [[0.62, 0.52, 0.42], [0.48, 0.55, 0.62], [0.72, 0.45, 0.32], [0.45, 0.60, 0.40], [0.66, 0.62, 0.50]];

pub fn scene_instances() -> Vec<RockInstance> {
    (0..SCENE_ROCKS)
        .map(|n| {
            let r = 3.0 + 12.0 * ((n as f32 + 0.5) / SCENE_ROCKS as f32).sqrt();
            let a = n as f32 * 2.399963;
            let scale = 0.8 + 0.6 * hash3(n, 41, 0);
            let c = SCENE_PALETTE[(n % 5) as usize];
            (
                [r * a.cos(), scale * 0.55, r * a.sin(), scale],
                [c[0], c[1], c[2], hash3(n, 42, 0) * std::f32::consts::TAU],
            )
        })
        .collect()
}

pub fn scene_camera(i: u64) -> ([f32; 3], [f32; 3]) {
    let a = (i % 4096) as f32 * 0.012;
    ([a.cos() * 18.0, 7.0, a.sin() * 18.0], [0.0, 1.0, 0.0])
}

pub fn scene_probes(instances: &[RockInstance]) -> Vec<Probe> {
    let mut probes =
        vec![Probe::color(210, 23, HUD_PANEL, 3), Probe::color(W - 6, H - 6, [SKY_BG[0], SKY_BG[1], SKY_BG[2]], 3)];
    let (eye, target) = scene_camera(0);
    let vp = view_proj_gl(eye, target, SCENE_FOV, W as f32 / H as f32);
    let mut near: Vec<_> = instances
        .iter()
        .filter_map(|(o, c)| {
            let d = ((o[0] - eye[0]).powi(2) + (o[1] - eye[1]).powi(2) + (o[2] - eye[2]).powi(2)).sqrt();
            let (x, y, _) = project_point(&vp, [o[0], o[1], o[2]], W as f32, H as f32)?;
            Some((d, x, y, [c[0], c[1], c[2]]))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(&(d, x, y, c)) = near.first() {
        let in_band = (24.0..W as f32 - 24.0).contains(&x) && (80.0..H as f32 - 232.0).contains(&y);
        let clear_of_hud = !(x < 240.0 && y < 80.0) && !(x > 430.0 && y < 64.0);
        if d + ROCK_REACH * 1.4 < 14.0 && in_band && clear_of_hud {
            probes.push(Probe::lit(x as i32, y as i32, c, 14));
        }
    }
    probes
}

// ============================================================================
// Full 21 Tests — CPU Analytical References (G1 – G9)
// ============================================================================

/// 4×4 grid cell centers `(cx, cy)` in 640×480 (16 probes).
pub fn grid_4x4_centers() -> [(i32, i32); 16] {
    let mut out = [(0, 0); 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = (80 + c as i32 * 160, 60 + r as i32 * 120);
        }
    }
    out
}

/// 4×3 grid cell centers `(cx, cy)` in 640×480 (12 probes).
pub fn grid_4x3_centers() -> [(i32, i32); 12] {
    let mut out = [(0, 0); 12];
    for r in 0..3 {
        for c in 0..4 {
            out[r * 4 + c] = (80 + c as i32 * 160, 80 + r as i32 * 160);
        }
    }
    out
}

/// G1.1 `alu_fp32_trans`: sin/cos/atan/exp2/log2/pow/inversesqrt/sqrt + mod/fract/smoothstep/mix.
pub fn g1_fp32_trans_color(u: f32, v: f32, phase: f32) -> [u8; 3] {
    let mut x = 0.25 + 0.70 * u + 0.05 * phase;
    let mut y = 0.25 + 0.70 * v + 0.03 * phase;
    let mut z = 0.40 + 0.50 * fract(u + v + phase * 0.1);
    for k in 0..8 {
        let fk = k as f32 * 0.13 + 0.2;
        let a = (x * 3.1 + fk).sin() * 0.5 + 0.5;
        let b = (y * 2.7 + fk).cos() * 0.5 + 0.5;
        let ang = (y + 0.2).atan2(x + 0.2) / std::f32::consts::PI * 0.5 + 0.5;
        let e = (a * 0.8 + 0.2).exp2();
        let l = (e + 1.0).log2() * 0.5;
        let p = (0.3 + 0.6 * b).powf(1.5);
        let invs = 1.0 / (x * x + y * y + 0.5).sqrt();
        let sq = (z + 0.5).sqrt() * 0.7;
        let md = glsl_mod(a + b + l, 1.0);
        let sm = smoothstep(0.15, 0.85, fract(p + invs * 0.4));
        x = mix(a, md, 0.45);
        y = mix(b, sm, 0.50);
        z = mix(ang, fract(sq + l * 0.35), 0.50);
    }
    to_u8_rgb([x, y, z])
}

pub fn g1_fp32_trans_probes(api: GraphicsApi) -> Vec<Probe> {
    let tol = FullTestId::AluFp32Trans.tolerance_for(api);
    grid_4x4_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g1_fp32_trans_color(u, v, 0.0), tol)
        })
        .collect()
}

/// G1.2 `alu_fp32_special`: FMA chains, step/sign/abs, near-zero safe normalize, mat3*vec3, mat4*vec4.
pub fn g1_fp32_special_color(u: f32, v: f32, phase: f32) -> [u8; 3] {
    let cx = (u * 4.0).floor().clamp(0.0, 3.0);
    let cy = (v * 4.0).floor().clamp(0.0, 3.0);
    let mut a = [0.2 + 0.18 * cx + 0.03 * phase, 0.15 + 0.20 * cy, 0.3 + 0.1 * (cx - cy)];
    // Near-zero vector test for safe normalization (cell 0,0 starts tiny)
    let tiny = [1e-4 * (cx + 1.0), -1e-4 * (cy + 1.0), 1e-4];
    let t_len = (tiny[0] * tiny[0] + tiny[1] * tiny[1] + tiny[2] * tiny[2] + 1e-8).sqrt();
    let tn = [tiny[0] / t_len, tiny[1] / t_len, tiny[2] / t_len];

    // Fixed orthogonal-ish mat3 and affine mat4
    let m3: [[f32; 3]; 3] = [[0.8, 0.2, -0.1], [-0.15, 0.85, 0.25], [0.1, -0.2, 0.9]];
    let m4: [[f32; 4]; 4] =
        [[0.75, 0.10, -0.05, 0.0], [-0.08, 0.80, 0.12, 0.0], [0.05, -0.10, 0.85, 0.0], [0.12, 0.08, 0.10, 1.0]];
    for _ in 0..8 {
        // FMA chain + step/sign/abs
        let s0 = if a[0] >= 0.45 { 1.0 } else { 0.0 };
        let sg = if a[1] - 0.45 > 0.0 {
            1.0
        } else if a[1] - 0.45 < 0.0 {
            -1.0
        } else {
            0.0
        };
        let v3 = [
            a[0] * 0.92 + 0.08 * s0 + 0.04 * tn[0].abs(),
            (a[1] * 0.88 + 0.10 + 0.05 * sg).abs(),
            a[2] * 0.90 + 0.09 + 0.03 * tn[1].abs(),
        ];
        // mat3 * vec3 (column-major: col c contributes m3[c] * v3[c])
        let r3 = [
            m3[0][0] * v3[0] + m3[1][0] * v3[1] + m3[2][0] * v3[2],
            m3[0][1] * v3[0] + m3[1][1] * v3[1] + m3[2][1] * v3[2],
            m3[0][2] * v3[0] + m3[1][2] * v3[1] + m3[2][2] * v3[2],
        ];
        let v4 = [r3[0], r3[1], r3[2], 1.0];
        let r4 = [
            m4[0][0] * v4[0] + m4[1][0] * v4[1] + m4[2][0] * v4[2] + m4[3][0] * v4[3],
            m4[0][1] * v4[0] + m4[1][1] * v4[1] + m4[2][1] * v4[2] + m4[3][1] * v4[3],
            m4[0][2] * v4[0] + m4[1][2] * v4[1] + m4[2][2] * v4[2] + m4[3][2] * v4[3],
        ];
        a = [clamp01(r4[0].abs()), clamp01(r4[1].abs()), clamp01(r4[2].abs())];
    }
    to_u8_rgb(a)
}

pub fn g1_fp32_special_probes() -> Vec<Probe> {
    let tol = FullTestId::AluFp32Special.spec().tolerance;
    grid_4x4_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g1_fp32_special_color(u, v, 0.0), tol)
        })
        .collect()
}

/// G2.1 `cf_branch_div`: 4-level nested if/else forcing 2×2 quad divergence (8 leaf branches).
pub fn g2_branch_div_color(px: i32, py: i32, phase: f32) -> [u8; 3] {
    let bx = px & 1;
    let by = py & 1;
    let bz = if px >= W / 2 { 1 } else { 0 };
    let q = if py >= H / 2 { 1 } else { 0 };
    let mut r;
    let mut g;
    let mut b;
    let p = 0.05 * fract(phase);
    if bx == 0 {
        if by == 0 {
            if bz == 0 {
                r = 0.85 - p;
                g = 0.20 + p;
                b = 0.25;
            } else {
                r = 0.20 + p;
                g = 0.85 - p;
                b = 0.30;
            }
        } else if bz == 0 {
            r = 0.25;
            g = 0.30 + p;
            b = 0.88 - p;
        } else {
            r = 0.88 - p;
            g = 0.78 - p;
            b = 0.20;
        }
    } else if by == 0 {
        if bz == 0 {
            r = 0.78 - p;
            g = 0.22;
            b = 0.82 - p;
        } else {
            r = 0.20;
            g = 0.80 - p;
            b = 0.84 - p;
        }
    } else if bz == 0 {
        r = 0.90 - p;
        g = 0.52 + p;
        b = 0.18;
    } else {
        r = 0.55 + p;
        g = 0.86 - p;
        b = 0.65;
    }
    // 4th nesting level: reconvergence check
    if q == 1 {
        r = clamp01(r * 0.75 + 0.12);
        g = clamp01(g * 0.75 + 0.08);
        b = clamp01(b * 0.75 + 0.16);
    }
    to_u8_rgb([r, g, b])
}

pub fn g2_branch_div_probes() -> Vec<Probe> {
    let tol = FullTestId::CfBranchDiv.spec().tolerance;
    // 16 points explicitly hitting all 8 (bx, by, bz) leaf branches in both q=0 and q=1
    let mut out = Vec::with_capacity(16);
    for q in 0..2 {
        let base_y = if q == 0 { 120 } else { 360 };
        for bz in 0..2 {
            let base_x = if bz == 0 { 160 } else { 480 };
            for by in 0..2 {
                for bx in 0..2 {
                    let (x, y) = (base_x + bx, base_y + by);
                    out.push(Probe::color(x, y, g2_branch_div_color(x, y, 0.0), tol));
                }
            }
        }
    }
    out
}

/// G2.2 `cf_loop_dynamic`: dynamic loop limit + data-dependent break/continue.
pub fn g2_loop_dynamic_color(u: f32, v: f32, limit: i32) -> [u8; 3] {
    let cx = (u * 4.0).floor().clamp(0.0, 3.0) as i32;
    let cy = (v * 4.0).floor().clamp(0.0, 3.0) as i32;
    let cell = cy * 4 + cx; // 0..15
    let mut acc = 0.0f32;
    let mut taken = 0i32;
    let mut skipped = 0i32;
    let lim = limit.clamp(1, 32);
    for i in 0..32 {
        if i >= lim {
            break;
        }
        if cell < 6 && i >= 4 + cell * 2 {
            break; // Early break path
        }
        if (6..11).contains(&cell) && (i % 3 == (cell - 6) % 3) {
            skipped += 1;
            continue; // Continue skip path
        }
        taken += 1;
        acc += (i as f32 + 1.0) * 0.017;
    }
    let r = clamp01(taken as f32 / 24.0);
    let g = clamp01(skipped as f32 / 12.0 + 0.15);
    let b = clamp01(fract(acc * 0.5 + 0.12));
    to_u8_rgb([r, g, b])
}

pub fn g2_loop_dynamic_probes() -> Vec<Probe> {
    let tol = FullTestId::CfLoopDynamic.spec().tolerance;
    grid_4x4_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g2_loop_dynamic_color(u, v, 24), tol)
        })
        .collect()
}

/// G3.1 `cf_func_inout`: 4-level nested functions, in/out/inout, struct return, overloads, local array.
pub fn g3_func_inout_color(u: f32, v: f32, phase: f32) -> [u8; 3] {
    let cx = (u * 4.0).floor().clamp(0.0, 3.0);
    let cy = (v * 3.0).floor().clamp(0.0, 2.0);
    let fold1 = |x: f32| fract(x * 1.37 + 0.19);
    let fold2 = |x: f32, y: f32| fract(x * 0.73 + y * 1.19 + 0.11);
    let mut arr = [0.15 + 0.18 * cx, 0.20 + 0.22 * cy, 0.35 + 0.10 * fract(phase), 0.50 + 0.08 * (cx - cy).abs()];
    let idx = ((cx as usize) + (cy as usize)) & 3;
    arr[idx] = fold1(arr[idx] + 0.25);
    let mut inout_v = [arr[0], arr[1], arr[2]];
    // Level 1..4 mirror
    inout_v[0] = fold1(inout_v[0] + arr[3] * 0.5);
    inout_v[1] = fold2(inout_v[1], inout_v[0]);
    inout_v[2] = fold2(inout_v[2], arr[idx]);
    let out_w = (inout_v[0] + inout_v[1] + inout_v[2]) / 3.0;
    let r = clamp01(0.15 + 0.75 * fold1(inout_v[0] + out_w * 0.4));
    let g = clamp01(0.15 + 0.75 * fold1(inout_v[1] + arr[idx] * 0.3));
    let b = clamp01(0.15 + 0.75 * fold2(inout_v[2], out_w));
    to_u8_rgb([r, g, b])
}

pub fn g3_func_inout_probes() -> Vec<Probe> {
    let tol = FullTestId::CfFuncInout.spec().tolerance;
    grid_4x3_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g3_func_inout_color(u, v, 0.0), tol)
        })
        .collect()
}

/// G3.2 `cf_ternary_select`: nested `?:`, `lessThan`/`any`/`all`, and `&&`/`||` short-circuit side-effects.
pub fn g3_ternary_select_color(u: f32, v: f32, phase: f32) -> [u8; 3] {
    let cx = (u * 4.0).floor().clamp(0.0, 3.0) as i32;
    let cy = (v * 3.0).floor().clamp(0.0, 2.0) as i32;
    let a = (cx & 1) != 0;
    let b = (cx & 2) != 0;
    let c = cy >= 1;
    let d = cy >= 2;
    let mut side = 0.20f32 + 0.02 * fract(phase);
    // Short-circuit &&: when !a, side MUST NOT be incremented!
    let sc_and = a && {
        side += 0.30;
        b
    };
    // Short-circuit ||: when c, side MUST NOT be incremented!
    let sc_or = c || {
        side += 0.25;
        d
    };
    let va = [cx as f32 * 0.25, cy as f32 * 0.35, 0.5];
    let vb = [0.4, 0.4, 0.4];
    let lt = [va[0] < vb[0], va[1] < vb[1], va[2] < vb[2]];
    let any_lt = lt.iter().any(|&x| x);
    let all_lt = lt.iter().all(|&x| x);
    let r = if sc_and {
        if any_lt {
            0.86
        } else {
            0.64
        }
    } else if sc_or {
        0.42
    } else {
        0.18
    };
    let g = clamp01(side);
    let bv = if all_lt {
        0.90
    } else if any_lt {
        if d {
            0.72
        } else {
            0.52
        }
    } else {
        0.24
    };
    to_u8_rgb([r, g, bv])
}

pub fn g3_ternary_select_probes() -> Vec<Probe> {
    let tol = FullTestId::CfTernarySelect.spec().tolerance;
    grid_4x3_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g3_ternary_select_color(u, v, 0.0), tol)
        })
        .collect()
}

/// Expected RGB values for the 16 cells (4×4 grid, row-major `cy * 4 + cx`) of `cf_preprocessor`.
/// Each cell encodes 3 independent GLSL preprocessor sub-checks (tolerance ±2).
pub const G3_PREPROCESSOR_CELLS: [[u8; 3]; 16] = [
    [80, 160, 192],  // 0: empty macros, 0-arg fn macro, null/indented directive, inline/trailing comments
    [160, 110, 204], // 1: multi-token object-like macros & precedence
    [144, 195, 64],  // 2: function-like macros (1/2/3 args & unparenthesized textual substitution)
    [96, 196, 140],  // 3: nested macro expansion & indirect object->fn expansion
    [186, 205, 72],  // 4: parenthesized & comma-nested arguments
    [180, 150, 166], // 5: #define F (x) vs #define F(x) object-vs-function distinction
    [150, 108, 210], // 6: non-recursive (blue-paint) expansion & multi-line invocation
    [200, 120, 84],  // 7: #if defined(...) and defined X (incl. 0-valued and empty macros)
    [68, 176, 224],  // 8: #if integer constant expressions (arithmetic, unary, precedence, logic)
    [228, 92, 136],  // 9: #if integer constant expressions (bitwise, shifts, hex, ~)
    [56, 212, 104],  // 10: #if / #elif / #else / #endif chains (first, middle, else, skipped #error)
    [192, 148, 220], // 11: #ifdef / #ifndef & 3-level nested conditionals with skipped #error
    [124, 184, 76],  // 12: #undef (flag clear, unknown no-op, local var reuse, obj<->fn redefine)
    [206, 164, 198], // 13: backslash line splicing in fn macro, object macro, and #if
    [88, 120, 156],  // 14: backslash line splicing across identifier, nested macro, and statement
    [172, 216, 60],  // 15: tolerant unknown #extension :warn/:disable & __VERSION__/GL_ES/__LINE__
];

/// G3.3 `cf_preprocessor`: expected RGB at normalized `(u, v)` and `phase` (exact at `phase == 0.0`).
#[allow(dead_code)]
pub fn g3_preprocessor_color(u: f32, v: f32, phase: f32) -> [u8; 3] {
    let cx = (u * 4.0).floor().clamp(0.0, 3.0) as usize;
    let cy = (v * 4.0).floor().clamp(0.0, 3.0) as usize;
    let base = G3_PREPROCESSOR_CELLS[cy * 4 + cx];
    let p = (fract(phase) * 16.0).floor();
    [
        (base[0] as f32 + p).clamp(0.0, 255.0).round() as u8,
        (base[1] as f32 - p * 0.5).clamp(0.0, 255.0).round() as u8,
        (base[2] as f32 + p * 0.5).clamp(0.0, 255.0).round() as u8,
    ]
}

pub fn g3_preprocessor_probes() -> Vec<Probe> {
    let tol = FullTestId::CfPreprocessor.spec().tolerance;
    grid_4x4_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g3_preprocessor_color(u, v, 0.0), tol)
        })
        .collect()
}

/// G4.1 `alu_int_arith`: 32-bit int/uint arithmetic, signed negative `/` and `%`, flat VS->FS int varying.
pub fn g4_int_arith_color(cell_x: i32, cell_y: i32, seed: i32) -> [u8; 3] {
    // Matches flat-shaded quad per cell (cell_id = cell_y * 4 + cell_x)
    let flat_id = cell_y * 4 + cell_x;
    let mut s: i32 = -137 - flat_id * 53 - seed * 7;
    let mut u: u32 = (flat_id as u32).wrapping_mul(2654435761).wrapping_add(seed as u32 * 97 + 13);
    for k in 1..=6i32 {
        let d = (k * 3 + (flat_id & 3)) + 2; // always >= 5, never 0
        let q = s / d;
        // Exact truncating remainder (100% defined in GLSL ES 3.00 / 3.30 / 450)
        let rem = s - q * d;
        let prem = s.wrapping_abs() % d;
        s = q.wrapping_mul(17).wrapping_sub(rem.wrapping_mul(11)).wrapping_add(prem).wrapping_add(flat_id * k);
        let ud = (k as u32 * 5 + 3).max(1);
        u = (u / ud).wrapping_mul(31).wrapping_add(u % ud).wrapping_add(k as u32 * 19);
    }
    let r = (s.wrapping_abs() % 256) as u8;
    let g = (u & 0xFF) as u8;
    let b = ((s.wrapping_add(u as i32)).wrapping_abs() % 256) as u8;
    [r, g, b]
}

pub fn g4_int_arith_probes() -> Vec<Probe> {
    let tol = FullTestId::AluIntArith.spec().tolerance;
    let mut out = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            let (x, y) = (80 + c * 160, 60 + r * 120);
            out.push(Probe::color(x, y, g4_int_arith_color(c, r, 0), tol));
        }
    }
    out
}

/// G4.2 `alu_bitwise_pack`: `& | ^ ~ << >>` (signed arithmetic & unsigned logical), `floatBitsToUint`/`uintBitsToFloat`, 4x8 bit-pack.
pub fn g4_bitwise_pack_color(cell_x: i32, cell_y: i32, seed: u32) -> [u8; 3] {
    let id = (cell_y * 4 + cell_x) as u32;
    let fval = 0.375f32 + id as f32 * 0.125 + (seed & 7) as f32 * 0.0625;
    let mut bits: u32 = fval.to_bits();
    // Signed negative arithmetic right shift test
    let neg: i32 = -1024 - (id as i32) * 197;
    let ashr: i32 = neg >> 3;
    // Bitwise &, |, ^, ~, <<, >>
    bits ^= 0x5A3C_96F1;
    bits = (bits >> 5) | ((bits & 0x1F) << 27);
    bits ^= !(ashr as u32);
    // Round-trip uintBitsToFloat -> floatBitsToUint on a normalized safe exponent (0x3F80_0000..0x3FFF_FFFF)
    let safe_bits = 0x3F80_0000u32 | (bits & 0x007F_FFFFu32);
    let rt = f32::from_bits(safe_bits);
    let rt_bits = (rt + 0.5f32).to_bits();
    let mix_u = bits ^ rt_bits ^ (id.wrapping_mul(0x9E37_79B9));
    // Pack/unpack 4x8 UNORM via bitwise shifts
    let c0 = (mix_u & 0xFF) as u8;
    let c1 = ((mix_u >> 8) & 0xFF) as u8;
    let c2 = ((mix_u >> 16) & 0xFF) as u8;
    [c0, c1, c2]
}

pub fn g4_bitwise_pack_probes() -> Vec<Probe> {
    let tol = FullTestId::AluBitwisePack.spec().tolerance;
    let mut out = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            let (x, y) = (80 + c * 160, 60 + r * 120);
            out.push(Probe::color(x, y, g4_bitwise_pack_color(c, r, 0), tol));
        }
    }
    out
}

/// G5.1 `mem_ubo_std140`: 4096-byte std140 UBO buffer builder (exact 1024 f32s).
/// Layout:
/// - `[0..4]`     `vec4 header` (16B)
/// - `[4..68]`    `vec3 palette[16]` (padded to vec4 each, 256B)
/// - `[68..196]`  `float scalars[32]` (padded to vec4 each in std140, 512B)
/// - `[196..964]` `mat4 mats[48]` (16 floats each, 3072B)
/// - `[964..1024]` `vec4 tail[15]` (240B)
///
/// Total = 1024 * 4 = 4096 bytes.
pub fn g5_ubo_buffer(phase: u32) -> [f32; 1024] {
    let mut buf = [0.0f32; 1024];
    let p = (phase % 16) as f32;
    buf[0] = p;
    buf[1] = 0.25;
    buf[2] = 0.5;
    buf[3] = 1.0;
    for i in 0..16 {
        let base = 4 + i * 4;
        buf[base] = 0.15 + 0.75 * hash(i as u32 * 37 + 1);
        buf[base + 1] = 0.15 + 0.75 * hash(i as u32 * 53 + 2);
        buf[base + 2] = 0.15 + 0.75 * hash(i as u32 * 71 + 3);
        buf[base + 3] = 999.0; // std140 padding sentinel; must never leak into RGB!
    }
    for i in 0..32 {
        let base = 68 + i * 4;
        buf[base] = 0.4 + 0.55 * hash(i as u32 * 89 + 5);
        buf[base + 1] = 999.0;
        buf[base + 2] = 999.0;
        buf[base + 3] = 999.0;
    }
    for i in 0..48 {
        let base = 196 + i * 16;
        let s = 0.65 + 0.30 * hash(i as u32 * 101 + 7);
        let t0 = 0.08 * hash(i as u32 * 107 + 11);
        let t1 = 0.08 * hash(i as u32 * 113 + 13);
        let t2 = 0.08 * hash(i as u32 * 127 + 17);
        // Column-major diagonal scale + translation
        buf[base] = s;
        buf[base + 5] = s;
        buf[base + 10] = s;
        buf[base + 12] = t0;
        buf[base + 13] = t1;
        buf[base + 14] = t2;
        buf[base + 15] = 1.0;
    }
    for i in 0..15 {
        let base = 964 + i * 4;
        buf[base] = 0.10 + 0.15 * hash(i as u32 * 139 + 19);
        buf[base + 1] = 0.10 + 0.15 * hash(i as u32 * 149 + 23);
        buf[base + 2] = 0.10 + 0.15 * hash(i as u32 * 151 + 29);
        buf[base + 3] = 1.0;
    }
    buf
}

pub fn g5_ubo_color(cell_x: i32, cell_y: i32, phase: u32, es2_reduced: bool) -> [u8; 3] {
    let cell = (cell_y * 4 + cell_x) as usize;
    if es2_reduced {
        // ES2 reduced uses vec4[64]: palette at 0..16, scale+bias at 16..32, tail at 32..48
        let idx = (cell + (phase as usize % 16)) % 16;
        let p = [
            0.15 + 0.75 * hash(idx as u32 * 37 + 1),
            0.15 + 0.75 * hash(idx as u32 * 53 + 2),
            0.15 + 0.75 * hash(idx as u32 * 71 + 3),
        ];
        let sc = 0.4 + 0.55 * hash(((cell * 2 + 1) % 32) as u32 * 89 + 5);
        let t = [
            0.10 + 0.15 * hash((cell % 15) as u32 * 139 + 19),
            0.10 + 0.15 * hash((cell % 15) as u32 * 149 + 23),
            0.10 + 0.15 * hash((cell % 15) as u32 * 151 + 29),
        ];
        return to_u8_rgb([clamp01(p[0] * sc + t[0]), clamp01(p[1] * sc + t[1]), clamp01(p[2] * sc + t[2])]);
    }
    let buf = g5_ubo_buffer(phase);
    let pidx = (cell + (phase as usize % 16)) % 16;
    let sidx = (cell * 2 + 1) % 32;
    let midx = (cell * 3) % 48;
    let tidx = cell % 15;
    let pal = [buf[4 + pidx * 4], buf[4 + pidx * 4 + 1], buf[4 + pidx * 4 + 2]];
    let sc = buf[68 + sidx * 4];
    let mb = 196 + midx * 16;
    let mut m: Mat4 = [0.0; 16];
    m.copy_from_slice(&buf[mb..mb + 16]);
    let mv = mat4_mul_vec4(&m, [pal[0] * sc, pal[1] * sc, pal[2] * sc, 1.0]);
    let tb = 964 + tidx * 4;
    to_u8_rgb([clamp01(mv[0] + buf[tb]), clamp01(mv[1] + buf[tb + 1]), clamp01(mv[2] + buf[tb + 2])])
}

pub fn g5_ubo_probes(api: GraphicsApi) -> Vec<Probe> {
    let tol = FullTestId::MemUboStd140.tolerance_for(api);
    let es2 = api == GraphicsApi::Gles2;
    let mut out = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            let (x, y) = (80 + c * 160, 60 + r * 120);
            out.push(Probe::color(x, y, g5_ubo_color(c, r, 0, es2), tol));
        }
    }
    out
}

/// G5.2 `mem_skinning_bones`: 64 bones (32 on ES2), 4 weights/vert, ~8,000 skinned triangles + depth.
pub const SKIN_LIMBS: usize = 8;
pub const SKIN_SEGS_U: usize = 50; // 50 * 10 * 2 = 1000 tris per limb -> 8000 tris total!
pub const SKIN_SEGS_V: usize = 10;

pub const SKIN_PALETTE: [[f32; 3]; 8] = [
    [0.88, 0.32, 0.25],
    [0.25, 0.80, 0.42],
    [0.28, 0.52, 0.90],
    [0.86, 0.72, 0.22],
    [0.72, 0.34, 0.84],
    [0.22, 0.78, 0.82],
    [0.90, 0.55, 0.24],
    [0.52, 0.82, 0.30],
];

pub struct SkinMesh {
    pub pos: Vec<f32>,
    pub nrm: Vec<f32>,
    pub bone_idx: Vec<f32>, // 4 floats per vert (cast to int in shader)
    pub bone_w: Vec<f32>,   // 4 floats per vert
    pub color: Vec<f32>,    // 3 floats per vert
    pub indices: Vec<u16>,
}

pub fn skin_bones(num_bones: usize, phase: f32) -> Vec<Mat4> {
    let mut mats = Vec::with_capacity(num_bones);
    for b in 0..num_bones {
        let limb = b / (num_bones / SKIN_LIMBS).max(1);
        let seg = b % (num_bones / SKIN_LIMBS).max(1);
        let ang = (phase + limb as f32 * 0.45 + seg as f32 * 0.15).sin() * 0.12;
        let c = ang.cos();
        let s = ang.sin();
        let dy = (phase * 0.7 + seg as f32 * 0.35 + limb as f32).sin() * 0.04;
        // Rotation in XY + gentle Y wave; identity at phase = 0 except deterministic slight wave
        let m: Mat4 = [c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, dy, 0.0, 1.0];
        mats.push(m);
    }
    mats
}

pub fn build_skin_mesh(num_bones: usize) -> SkinMesh {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut bone_idx = Vec::new();
    let mut bone_w = Vec::new();
    let mut color = Vec::new();
    let mut indices = Vec::new();
    let bones_per_limb = (num_bones / SKIN_LIMBS).max(1);

    for (limb, &albedo) in SKIN_PALETTE.iter().enumerate().take(SKIN_LIMBS) {
        let base_v = (pos.len() / 3) as u16;
        let col = limb % 4;
        let row = limb / 4;
        let x0 = -0.86 + col as f32 * 0.45;
        let y0 = if row == 0 { -0.58 } else { 0.14 };
        let w = 0.36f32;
        let h = 0.40f32;
        for j in 0..=SKIN_SEGS_V {
            let vf = j as f32 / SKIN_SEGS_V as f32;
            for i in 0..=SKIN_SEGS_U {
                let uf = i as f32 / SKIN_SEGS_U as f32;
                let x = x0 + uf * w;
                let y = y0 + vf * h;
                let z = 0.25 + 0.08 * (uf * std::f32::consts::PI).sin();
                pos.extend_from_slice(&[x, y, z]);
                let nx = -0.25 * (uf * std::f32::consts::PI).cos();
                let n = normalize3([nx, 0.15, 0.95]);
                nrm.extend_from_slice(&n);
                let lb = limb * bones_per_limb;
                let b0 = lb + ((uf * (bones_per_limb - 1) as f32).floor() as usize).min(bones_per_limb - 1);
                let b1 = (b0 + 1).min(lb + bones_per_limb - 1);
                let b2 = b0.saturating_sub(1).max(lb);
                let b3 = lb;
                bone_idx.extend_from_slice(&[b0 as f32, b1 as f32, b2 as f32, b3 as f32]);
                bone_w.extend_from_slice(&[0.55, 0.25, 0.12, 0.08]);
                color.extend_from_slice(&albedo);
            }
        }
        let stride = (SKIN_SEGS_U + 1) as u16;
        for j in 0..SKIN_SEGS_V as u16 {
            for i in 0..SKIN_SEGS_U as u16 {
                let a = base_v + j * stride + i;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
    }
    SkinMesh { pos, nrm, bone_idx, bone_w, color, indices }
}

pub fn g5_skinning_probes(num_bones: usize) -> Vec<Probe> {
    let bones = skin_bones(num_bones, 0.0);
    let bones_per_limb = (num_bones / SKIN_LIMBS).max(1);
    let mut probes = Vec::with_capacity(8);
    // 6 skinned limb centers (Lit ±12)
    for (limb, &albedo) in SKIN_PALETTE.iter().enumerate().take(6) {
        let col = limb % 4;
        let row = limb / 4;
        let x0 = -0.86 + col as f32 * 0.45;
        let y0 = if row == 0 { -0.58 } else { 0.14 };
        let p = [x0 + 0.18, y0 + 0.20, 0.33, 1.0];
        let lb = limb * bones_per_limb;
        let b0 = lb + ((0.5 * (bones_per_limb - 1) as f32).floor() as usize).min(bones_per_limb - 1);
        let b1 = (b0 + 1).min(lb + bones_per_limb - 1);
        let b2 = b0.saturating_sub(1).max(lb);
        let b3 = lb;
        let bs = [b0, b1, b2, b3];
        let ws = [0.55f32, 0.25, 0.12, 0.08];
        let mut sp = [0.0f32; 4];
        for k in 0..4 {
            let v = mat4_mul_vec4(&bones[bs[k]], p);
            for c in 0..4 {
                sp[c] += v[c] * ws[k];
            }
        }
        let px = ((sp[0] * 0.5 + 0.5) * W as f32).clamp(8.0, W as f32 - 8.0) as i32;
        let py = ((sp[1] * 0.5 + 0.5) * H as f32).clamp(8.0, H as f32 - 8.0) as i32;
        probes.push(Probe::lit(px, py, albedo, 12));
    }
    // 2 sky/clear probes at top-right and bottom-right corners (Sky ±2)
    probes.push(Probe::color(W - 6, H - 6, [SKY_BG[0], SKY_BG[1], SKY_BG[2]], 2));
    probes.push(Probe::color(W - 6, 12, [SKY_BG[0], SKY_BG[1], SKY_BG[2]], 2));
    probes
}

/// G6.1 `tex_multi_sampler`: 8 textures (units 0..5 = 128×128 POT with REPEAT/MIRRORED/CLAMP,
/// units 6..7 = 192×144 NPOT with CLAMP_TO_EDGE).
pub const MULTI_POT: u32 = 128;
pub const MULTI_NPOT_W: u32 = 192;
pub const MULTI_NPOT_H: u32 = 144;

pub fn multi_sampler_texel(unit: u32, x: u32, y: u32) -> [u8; 4] {
    let r = (35.0 + 190.0 * hash3(x, y, unit * 11 + 1)) as u8;
    let g = (35.0 + 190.0 * hash3(x, y, unit * 11 + 2)) as u8;
    let b = (35.0 + 190.0 * hash3(x, y, unit * 11 + 3)) as u8;
    [r, g, b, 255]
}

fn wrap_repeat(i: i32, n: u32) -> u32 {
    i.rem_euclid(n as i32) as u32
}

fn wrap_mirrored(i: i32, n: u32) -> u32 {
    let p = (2 * n) as i32;
    let m = i.rem_euclid(p) as u32;
    if m < n {
        m
    } else {
        2 * n - 1 - m
    }
}

fn wrap_clamp(i: i32, n: u32) -> u32 {
    i.clamp(0, n as i32 - 1) as u32
}

/// Deterministic unit weights summing to 1.0.
pub const MULTI_WEIGHTS: [f32; 8] = [0.16, 0.14, 0.13, 0.12, 0.11, 0.10, 0.12, 0.12];

pub fn g6_multi_sampler_probes() -> Vec<Probe> {
    let tol = FullTestId::TexMultiSampler.spec().tolerance;
    // During probe, shader uses exact integer texel-center UVs:
    // unit 0,1 (REPEAT 128): (px + ox) / 128
    // unit 2,3 (MIRRORED 128): (px + ox) / 128
    // unit 4,5 (CLAMP 128): clamp((px/5) + ox, 0..127)
    // unit 6,7 (NPOT 192x144 CLAMP): exact pixel mapped to 192x144 texel center
    grid_4x4_centers()
        .into_iter()
        .map(|(px, py)| {
            let mut acc = [0.0f32; 3];
            for u in 0..8u32 {
                let (tx, ty) = match u {
                    0 => (wrap_repeat(px + 17, MULTI_POT), wrap_repeat(py + 29, MULTI_POT)),
                    1 => (wrap_repeat(px + 83, MULTI_POT), wrap_repeat(py + 51, MULTI_POT)),
                    2 => (wrap_mirrored(px + 131, MULTI_POT), wrap_mirrored(py + 67, MULTI_POT)),
                    3 => (wrap_mirrored(px + 211, MULTI_POT), wrap_mirrored(py + 149, MULTI_POT)),
                    4 => (wrap_clamp(px - 200, MULTI_POT), wrap_clamp(py - 120, MULTI_POT)),
                    5 => (wrap_clamp(px - 320, MULTI_POT), wrap_clamp(py - 200, MULTI_POT)),
                    6 => (
                        wrap_clamp((px * MULTI_NPOT_W as i32) / W, MULTI_NPOT_W),
                        wrap_clamp((py * MULTI_NPOT_H as i32) / H, MULTI_NPOT_H),
                    ),
                    _ => (
                        wrap_clamp(((W - 1 - px) * MULTI_NPOT_W as i32) / W, MULTI_NPOT_W),
                        wrap_clamp(((H - 1 - py) * MULTI_NPOT_H as i32) / H, MULTI_NPOT_H),
                    ),
                };
                let t = multi_sampler_texel(u, tx, ty);
                let w = MULTI_WEIGHTS[u as usize];
                for c in 0..3 {
                    acc[c] += t[c] as f32 * w;
                }
            }
            Probe::color(px, py, acc.map(|v| v.round().clamp(0.0, 255.0) as u8), tol)
        })
        .collect()
}

/// G6.2 `tex_formats_swizzle`: 5 vertical bands (width 128px each):
/// 0: R8 with R001 swizzle; 1: RG8 with GR01 swizzle; 2: RGBA8 with BGRA swizzle;
/// 3: SRGB8_ALPHA8; 4: RGBA16F HDR tonemapped `c / (1 + c)`.
pub const FMT_SIZE: u32 = 64;

pub fn fmt_r8_texel(x: u32, y: u32) -> u8 {
    (40.0 + 200.0 * hash3(x, y, 71)) as u8
}

pub fn fmt_rg8_texel(x: u32, y: u32) -> [u8; 2] {
    [(40.0 + 200.0 * hash3(x, y, 72)) as u8, (40.0 + 200.0 * hash3(x, y, 73)) as u8]
}

pub fn fmt_rgba8_texel(x: u32, y: u32) -> [u8; 4] {
    [
        (30.0 + 210.0 * hash3(x, y, 74)) as u8,
        (30.0 + 210.0 * hash3(x, y, 75)) as u8,
        (30.0 + 210.0 * hash3(x, y, 76)) as u8,
        255,
    ]
}

pub fn fmt_srgb_texel(x: u32, y: u32) -> [u8; 4] {
    // Mid-tones where sRGB->linear curve differs strongly (~0.21 vs 0.50!)
    [
        (90.0 + 130.0 * hash3(x, y, 77)) as u8,
        (90.0 + 130.0 * hash3(x, y, 78)) as u8,
        (90.0 + 130.0 * hash3(x, y, 79)) as u8,
        255,
    ]
}

pub fn fmt_rgba16f_texel(x: u32, y: u32) -> [f32; 4] {
    // HDR values in [0.5, 4.5], quantized through f16 so CPU matches GPU exactly
    let q = |v: f32| f16_to_f32(f32_to_f16(v));
    [q(0.5 + 4.0 * hash3(x, y, 80)), q(0.5 + 4.0 * hash3(x, y, 81)), q(0.5 + 4.0 * hash3(x, y, 82)), 1.0]
}

pub fn g6_formats_swizzle_probes() -> Vec<Probe> {
    let mut probes = Vec::with_capacity(15);
    let ys = [80, 240, 400];
    for band in 0..5i32 {
        let px = band * 128 + 64;
        for &py in &ys {
            // Shader samples each band with NEAREST at local uv -> exact texel (tx, ty)
            let local_u = ((px - band * 128) as f32 + 0.5) / 128.0;
            let local_v = (py as f32 + 0.5) / H as f32;
            let tx = ((local_u * FMT_SIZE as f32).floor() as u32).min(FMT_SIZE - 1);
            let ty = ((local_v * FMT_SIZE as f32).floor() as u32).min(FMT_SIZE - 1);
            let (rgb, tol) = match band {
                0 => ([fmt_r8_texel(tx, ty), 0, 0], 4), // R8 with R001 swizzle
                1 => {
                    let rg = fmt_rg8_texel(tx, ty);
                    ([rg[1], rg[0], 0], 4) // RG8 with GR01 swizzle
                }
                2 => {
                    let c = fmt_rgba8_texel(tx, ty);
                    ([c[2], c[1], c[0]], 4) // RGBA8 with BGRA swizzle
                }
                3 => {
                    let c = fmt_srgb_texel(tx, ty);
                    (to_u8_rgb([srgb_u8_to_linear(c[0]), srgb_u8_to_linear(c[1]), srgb_u8_to_linear(c[2])]), 6)
                }
                _ => {
                    let h = fmt_rgba16f_texel(tx, ty);
                    (to_u8_rgb([h[0] / (1.0 + h[0]), h[1] / (1.0 + h[1]), h[2] / (1.0 + h[2])]), 4)
                }
            };
            probes.push(Probe::color(px, py, rgb, tol));
        }
    }
    probes
}

/// G6.3 `tex_mipmap_lod`: distinct solid colors for mip levels 0..4, 4 array layers, 6 cube faces.
pub const MIP_LEVEL_COLORS: [[u8; 4]; 5] = [
    [220, 60, 60, 255],  // Mip 0
    [60, 210, 80, 255],  // Mip 1
    [60, 120, 230, 255], // Mip 2
    [230, 190, 50, 255], // Mip 3
    [190, 70, 220, 255], // Mip 4
];

pub const ARRAY_LAYER_COLORS: [[u8; 4]; 4] =
    [[235, 110, 50, 255], [50, 215, 195, 255], [165, 225, 65, 255], [220, 80, 155, 255]];

pub const CUBE_FACE_COLORS: [[u8; 4]; 6] = [
    [225, 75, 75, 255],  // +X
    [75, 215, 95, 255],  // -X
    [75, 115, 235, 255], // +Y
    [230, 200, 60, 255], // -Y
    [200, 80, 225, 255], // +Z
    [65, 210, 220, 255], // -Z
];

pub fn g6_mipmap_lod_probes(api: GraphicsApi) -> Vec<Probe> {
    let tol = FullTestId::TexMipmapLod.tolerance_for(api);
    let centers = grid_4x4_centers();
    let es2 = api == GraphicsApi::Gles2;
    centers
        .into_iter()
        .enumerate()
        .map(|(idx, (x, y))| {
            let c = if es2 {
                // ES2 reduced: row 0..1 = mip bias 0..3 (or 0..4), row 2..3 = 6 cube faces + repeat
                match idx {
                    0..=3 => MIP_LEVEL_COLORS[idx],
                    4..=7 => MIP_LEVEL_COLORS[(idx - 4) % 4],
                    8..=13 => CUBE_FACE_COLORS[idx - 8],
                    14 => CUBE_FACE_COLORS[0],
                    _ => CUBE_FACE_COLORS[4],
                }
            } else {
                // Core ES3/VK:
                // Row 0 (0..3): textureLod 0, 1, 2, textureGrad->mip 4
                // Row 1 (4..7): sampler2DArray layers 0, 1, 2, 3
                // Row 2 (8..11): samplerCube +X, -X, +Y, -Y
                // Row 3 (12..15): samplerCube +Z, -Z, texelFetch mip 0, texelFetch mip 1
                match idx {
                    0 => MIP_LEVEL_COLORS[0],
                    1 => MIP_LEVEL_COLORS[1],
                    2 => MIP_LEVEL_COLORS[2],
                    3 => MIP_LEVEL_COLORS[4],
                    4..=7 => ARRAY_LAYER_COLORS[idx - 4],
                    8..=13 => CUBE_FACE_COLORS[idx - 8],
                    14 => MIP_LEVEL_COLORS[0],
                    _ => MIP_LEVEL_COLORS[1],
                }
            };
            Probe::color(x, y, [c[0], c[1], c[2]], tol)
        })
        .collect()
}

/// G7.1 `rop_blend_modes`: 4×3 grid (12 cells) testing blend equations, separate RGB/A, and colorMask.
pub const BLEND_BG: [u8; 4] = [120, 160, 200, 180];
pub const BLEND_SRC: [u8; 4] = [200, 100, 80, 128];

pub fn g7_blend_cell_expected(cell: usize, es2_reduced: bool) -> [u8; 3] {
    let d = BLEND_BG.map(|v| v as f32 / 255.0);
    let s = BLEND_SRC.map(|v| v as f32 / 255.0);
    let rgb = match cell {
        0 => {
            // ADD: SRC_ALPHA, ONE_MINUS_SRC_ALPHA
            let a = s[3];
            [0, 1, 2].map(|c| clamp01(s[c] * a + d[c] * (1.0 - a)))
        }
        1 => {
            // ADD: ONE, ONE
            [0, 1, 2].map(|c| clamp01(s[c] + d[c]))
        }
        2 => {
            // SUBTRACT: ONE, ONE (src - dst)
            [0, 1, 2].map(|c| clamp01(s[c] - d[c]))
        }
        3 => {
            // REVERSE_SUBTRACT: ONE, ONE (dst - src)
            [0, 1, 2].map(|c| clamp01(d[c] - s[c]))
        }
        4 => {
            if es2_reduced {
                // ES2 fallback: DST_COLOR, ZERO (multiply)
                [0, 1, 2].map(|c| clamp01(s[c] * d[c]))
            } else {
                // MIN
                [0, 1, 2].map(|c| s[c].min(d[c]))
            }
        }
        5 => {
            if es2_reduced {
                // ES2 fallback: ONE_MINUS_DST_COLOR, ONE (screen)
                [0, 1, 2].map(|c| clamp01(s[c] * (1.0 - d[c]) + d[c]))
            } else {
                // MAX
                [0, 1, 2].map(|c| s[c].max(d[c]))
            }
        }
        6 => {
            // Separate RGB/A: pass 1 writes RGB=ADD(ONE,ZERO)=src, Alpha=SUB(ONE,ONE)=max(0, s.a - d.a)=0
            // Pass 2 draws white with DST_ALPHA, ZERO -> dst.a = clamp01(s.a - d.a) = 0? Use REVERSE_SUBTRACT for alpha: d.a - s.a = (180-128)/255!
            let da = clamp01(d[3] - s[3]);
            [da, da, da]
        }
        7 => {
            // Separate RGB/A: pass 1 writes RGB=src, Alpha=ADD(ONE, ONE) -> min(1, s.a + d.a) = 1.0
            // Pass 2 draws (0.6, 0.8, 0.4) with DST_ALPHA, ZERO -> multiplied by min(1, d.a + s.a)
            let da = clamp01(d[3] + s[3]);
            [0.6 * da, 0.8 * da, 0.4 * da]
        }
        8 => [s[0], d[1], d[2]],  // colorMask (T, F, F, T)
        9 => [d[0], s[1], d[2]],  // colorMask (F, T, F, T)
        10 => [d[0], d[1], s[2]], // colorMask (F, F, T, T)
        _ => [s[0], s[1], d[2]],  // colorMask (T, T, F, T)
    };
    to_u8_rgb(rgb)
}

pub fn g7_blend_modes_probes(api: GraphicsApi) -> Vec<Probe> {
    let tol = FullTestId::RopBlendModes.tolerance_for(api);
    let es2 = api == GraphicsApi::Gles2;
    grid_4x3_centers()
        .into_iter()
        .enumerate()
        .map(|(i, (x, y))| Probe::color(x, y, g7_blend_cell_expected(i, es2), tol))
        .collect()
}

/// G7.2 `rop_stencil_scissor`: 16 scissor regions (4×4 grid), two-sided stencil, REPLACE/INCR/INVERT + depth.
pub const STENCIL_C_REF1: [u8; 3] = [220, 70, 70];
pub const STENCIL_C_REF2: [u8; 3] = [70, 215, 95];
pub const STENCIL_C_INV: [u8; 3] = [80, 145, 235];
pub const STENCIL_C_BACK: [u8; 3] = [235, 195, 60];

pub fn g7_stencil_scissor_probes() -> Vec<Probe> {
    let tol = FullTestId::RopStencilScissor.spec().tolerance;
    // 4x4 grid of tiles (160x120 each); scissor inset by 10px on every side: [x0+10..x0+150, y0+10..y0+110]
    // Each row tests a specific stencil feature across its 4 tiles:
    // Row 0 (y=0..120): REPLACE ref=1 inside tile -> center is STENCIL_C_REF1; border (x0+4, y0+60) is CLEAR_BG!
    // Row 1 (y=120..240): REPLACE ref=1 then INCR -> ref=2 inside tile -> center is STENCIL_C_REF2!
    // Row 2 (y=240..360): REPLACE ref=1 then INVERT -> ref=0xFE inside tile -> center is STENCIL_C_INV!
    // Row 3 (y=360..480): Two-sided stencil (CW back-facing quad with back_op=REPLACE ref=3) -> center is STENCIL_C_BACK!
    let mut probes = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            let x0 = c * 160;
            let y0 = r * 120;
            if c == 3 {
                // Scissor clip verification: 4px inside tile edge (6px outside scissor box!) must stay CLEAR_BG
                probes.push(Probe::color(x0 + 4, y0 + 60, [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]], tol));
            } else {
                let col = match r {
                    0 => STENCIL_C_REF1,
                    1 => STENCIL_C_REF2,
                    2 => STENCIL_C_INV,
                    _ => STENCIL_C_BACK,
                };
                probes.push(Probe::color(x0 + 80, y0 + 60, col, tol));
            }
        }
    }
    probes
}

/// G7.3 `rop_discard_deriv`: left half discard + Early-Z depth safety; right half dFdx/dFdy/fwidth.
pub const DISCARD_FG: [u8; 3] = [220, 55, 65];
pub const DISCARD_BG: [u8; 3] = [50, 215, 95];

pub fn g7_deriv_band_slopes(band: usize) -> (f32, f32) {
    const SLOPES: [(f32, f32); 6] =
        [(0.20, 0.10), (0.40, 0.15), (0.60, 0.20), (0.25, 0.45), (0.50, 0.35), (0.75, 0.25)];
    SLOPES[band % 6]
}

pub fn g7_discard_deriv_probes() -> Vec<Probe> {
    let tol = FullTestId::RopDiscardDeriv.spec().tolerance;
    let mut probes = Vec::with_capacity(12);
    // Left half [0..320): 32x32 checkerboard where ((cx + cy) % 2 == 0) is DISCARDED (must show DISCARD_BG!),
    // odd cells kept (must show DISCARD_FG!).
    // Discarded cells: (0,0)->center(16,16), (2,2)->(80,80), (4,6)->(144,208)
    for (x, y) in [(16, 16), (80, 80), (144, 208)] {
        probes.push(Probe::color(x, y, DISCARD_BG, tol));
    }
    // Kept foreground cells: (1,0)->(48,16), (3,2)->(112,80), (5,6)->(176,208)
    for (x, y) in [(48, 16), (112, 80), (176, 208)] {
        probes.push(Probe::color(x, y, DISCARD_FG, tol));
    }
    // Right half [320..640): 6 horizontal bands of height 80px each
    // Outputs vec3(abs(dFdx(u)), abs(dFdy(v)), fwidth(u + v) * 0.5) where u = kx*fragX, v = ky*fragY
    for band in 0..6 {
        let (kx, ky) = g7_deriv_band_slopes(band);
        let x = 480;
        let y = (band as i32) * 80 + 40;
        let expected = to_u8_rgb([kx, ky, (kx + ky) * 0.5]);
        probes.push(Probe::color(x, y, expected, tol));
    }
    probes
}

/// G8.1 `fbo_mrt_blit`: 4-MRT (3xRGBA8 + 1xRG16F) at 320x240 -> resolve -> 2x Blit to 640x480.
pub fn g8_mrt_quadrant_color(quad: usize, phase: f32) -> [u8; 3] {
    let p = 0.05 * fract(phase);
    match quad {
        0 => to_u8_rgb([0.82 - p, 0.28 + p, 0.32]), // MRT0 (RGBA8 albedo)
        1 => to_u8_rgb([0.26 + p, 0.78 - p, 0.42]), // MRT1 (RGBA8 normal)
        2 => to_u8_rgb([0.30, 0.44 + p, 0.86 - p]), // MRT2 (RGBA8 material)
        _ => {
            // MRT3 (RG16F storing HDR > 1.0: (2.0, 3.0) -> resolved via rg/(1+rg) = (0.667, 0.75, 0.5))
            let r = 2.0f32 + p;
            let g = 3.0f32 - p;
            to_u8_rgb([r / (1.0 + r), g / (1.0 + g), 0.50])
        }
    }
}

pub fn g8_mrt_blit_probes() -> Vec<Probe> {
    let tol = FullTestId::FboMrtBlit.spec().tolerance;
    // 4 quadrants in 640x480:
    // Q0: bottom-left [0..320, 0..240]
    // Q1: bottom-right [320..640, 0..240]
    // Q2: top-left [0..320, 240..480]
    // Q3: top-right [320..640, 240..480]
    // 4 well-interior probes per quadrant (16 total) away from edges so 2x linear blit is exact!
    let mut probes = Vec::with_capacity(16);
    let q_origins = [(0, 0), (320, 0), (0, 240), (320, 240)];
    let offsets = [(60, 50), (240, 50), (60, 180), (240, 180)];
    for (qi, &(ox, oy)) in q_origins.iter().enumerate() {
        let rgb = g8_mrt_quadrant_color(qi, 0.0);
        for &(dx, dy) in &offsets {
            probes.push(Probe::color(ox + dx, oy + dy, rgb, tol));
        }
    }
    probes
}

/// G8.2 `fbo_keep_load`: TBDR cross-pass LOAD_OP_LOAD (color + depth preserved after switching to FBO B).
pub fn g8_keep_load_base(cx: i32, cy: i32) -> [u8; 3] {
    let idx = (cy * 4 + cx) as u32;
    [
        (55.0 + 170.0 * hash(idx * 29 + 1)) as u8,
        (55.0 + 170.0 * hash(idx * 43 + 2)) as u8,
        (55.0 + 170.0 * hash(idx * 61 + 3)) as u8,
    ]
}

pub const KEEP_LOAD_OVERLAY: [u8; 3] = [240, 80, 40];

pub fn g8_keep_load_probes() -> Vec<Probe> {
    let tol = FullTestId::FboKeepLoad.spec().tolerance;
    // Pass 1 paints 4x4 colored cells on FBO A with depth = 0.25 on top half (y >= 240) and depth = 0.75 on bottom half (y < 240).
    // Pass 2 switches to FBO B and draws full screen (forcing TBDR tile store of FBO A).
    // Pass 3 rebinds FBO A WITHOUT clear (LOAD_OP_LOAD color + depth) and draws central band x in [160, 480)
    // at depth = 0.50 with 50% alpha blend (KEEP_LOAD_OVERLAY, a=0.5) and DEPTH_TEST = LESS:
    // - Columns 0 and 3 (x < 160 or x >= 480): untouched wings -> MUST keep Pass 1 color (8 probes)!
    // - Columns 1 and 2, rows 2..3 (top half, existing z=0.25 < 0.50): rejected by preserved depth -> MUST keep Pass 1 color (4 probes)!
    // - Columns 1 and 2, rows 0..1 (bottom half, existing z=0.75 > 0.50): accepted by preserved depth -> 50/50 blend (4 probes)!
    let mut probes = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            let (x, y) = (80 + c * 160, 60 + r * 120);
            let base = g8_keep_load_base(c, r);
            let in_center = c == 1 || c == 2;
            let bottom_half = r < 2;
            let rgb = if in_center && bottom_half {
                [0, 1, 2].map(|i| ((KEEP_LOAD_OVERLAY[i] as f32 * 0.5 + base[i] as f32 * 0.5).round()) as u8)
            } else {
                base
            };
            probes.push(Probe::color(x, y, rgb, tol));
        }
    }
    probes
}

/// G9.1 `geom_instancing_id`: 12×8 instanced grid, `gl_InstanceID`, `divisor=1` UNORM8 + `divisor=2` pair tint + HALF_FLOAT attrs.
pub const INST_COLS: usize = 12;
pub const INST_ROWS: usize = 8;
pub const INST_TOTAL: usize = INST_COLS * INST_ROWS; // 96 instances

pub fn g9_inst_color_unorm8(inst: usize) -> [u8; 4] {
    let i = inst as u32;
    [
        (40.0 + 180.0 * hash(i * 19 + 3)) as u8,
        (40.0 + 180.0 * hash(i * 31 + 5)) as u8,
        (40.0 + 180.0 * hash(i * 47 + 7)) as u8,
        255,
    ]
}

pub fn g9_inst_pair_tint(pair: usize) -> [f32; 4] {
    let p = pair as u32;
    [0.55 + 0.40 * hash(p * 59 + 11), 0.55 + 0.40 * hash(p * 67 + 13), 0.55 + 0.40 * hash(p * 73 + 17), 1.0]
}

pub fn g9_instancing_expected(inst: usize) -> [u8; 3] {
    let c = g9_inst_color_unorm8(inst);
    let t = g9_inst_pair_tint(inst / 2);
    let id_bias = ((inst % 6) as f32) * 0.04;
    to_u8_rgb([
        clamp01(c[0] as f32 / 255.0 * t[0] + id_bias),
        clamp01(c[1] as f32 / 255.0 * t[1] + 0.02),
        clamp01(c[2] as f32 / 255.0 * t[2]),
    ])
}

pub fn g9_instancing_probes() -> Vec<Probe> {
    let tol = FullTestId::GeomInstancingId.spec().tolerance;
    // 12 probes evenly sampling the 12x8 grid centers
    let sample_insts = [0, 3, 7, 11, 25, 30, 41, 55, 62, 74, 88, 95];
    sample_insts
        .into_iter()
        .map(|inst| {
            let col = inst % INST_COLS;
            let row = inst / INST_COLS;
            let x = ((col as f32 + 0.5) / INST_COLS as f32 * W as f32) as i32;
            let y = ((row as f32 + 0.5) / INST_ROWS as f32 * H as f32) as i32;
            Probe::color(x, y, g9_instancing_expected(inst), tol)
        })
        .collect()
}

/// G9.2 `geom_indexed_restart`: 4 horizontal triangle strips separated by primitive restart (`0xFFFF_FFFF`)
/// on the left half + CW/CCW backface-culled quads on the right half.
pub const STRIP_COLOR: [u8; 3] = [65, 210, 195];
pub const CULL_SURVIVE_COLOR: [u8; 3] = [235, 160, 50];

pub fn g9_indexed_restart_probes() -> Vec<Probe> {
    let tol = FullTestId::GeomIndexedRestart.spec().tolerance;
    // Left half [20..300): 4 horizontal strips at y in [30..90], [140..200], [250..310], [360..420].
    // Gaps between strips: y in [90..140], [200..250], [310..360], and top margin [420..480] -> MUST be CLEAR_BG!
    // Right half [340..620):
    // - Bottom-right (FrontFace=CCW, CULL=BACK):
    //     [350..460, 40..200]: CCW quad -> survives (CULL_SURVIVE_COLOR)
    //     [490..600, 40..200]: CW quad  -> culled   (CLEAR_BG)
    // - Top-right (FrontFace=CW, CULL=BACK):
    //     [350..460, 260..420]: CW quad  -> survives (CULL_SURVIVE_COLOR)
    //     [490..600, 260..420]: CCW quad -> culled   (CLEAR_BG)
    let bg = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];
    vec![
        // 4 strip interiors
        Probe::color(160, 60, STRIP_COLOR, tol),
        Probe::color(160, 170, STRIP_COLOR, tol),
        Probe::color(160, 280, STRIP_COLOR, tol),
        Probe::color(160, 390, STRIP_COLOR, tol),
        // 4 restart gaps (if primitive restart failed, degenerate bridge hits center!)
        Probe::color(160, 115, bg, tol),
        Probe::color(160, 225, bg, tol),
        Probe::color(160, 335, bg, tol),
        Probe::color(160, 450, bg, tol),
        // 2 surviving + 2 culled quads
        Probe::color(405, 120, CULL_SURVIVE_COLOR, tol),
        Probe::color(545, 120, bg, tol),
        Probe::color(405, 340, CULL_SURVIVE_COLOR, tol),
        Probe::color(545, 340, bg, tol),
    ]
}

// ============================================================================
// G10: Extension-Accelerated Paths & Real Game Fallbacks
// ============================================================================

/// Quantizes a normalized float in `[0, 1]` to 8-bit UNORM just like an RGBA8 framebuffer.
#[inline]
pub fn quantize_u8(v: f32) -> f32 {
    (v.clamp(0.0, 1.0) * 255.0).round() / 255.0
}

/// Continuous `[0, 1]` algebraic triangle wave (zero trig, matching GLSL `1.0 - abs(fract(t) * 2.0 - 1.0)`).
#[inline]
fn tri_wave(t: f32) -> f32 {
    let f = t - t.floor();
    1.0 - (f * 2.0 - 1.0).abs()
}

/// G10.1 `ext_fbfetch_blend`: base analytic gradient at `(u, v, phase)`.
pub fn g10_fbfetch_base(u: f32, v: f32, phase: f32) -> [f32; 3] {
    [0.16 + 0.68 * u, 0.18 + 0.64 * v, 0.20 + 0.56 * tri_wave(u * 1.25 + v * 0.95 + phase * 0.5)]
}

/// G10.1 `ext_fbfetch_blend`: source color for layer `k in 0..4`.
pub fn g10_fbfetch_src(u: f32, v: f32, phase: f32, layer: u32) -> [f32; 3] {
    let fk = layer as f32;
    let a = u * (0.9 + 0.3 * fk) + v * (0.55 + 0.2 * fk) + phase * 0.5 + fk * 0.185;
    let b = u * (0.45 + 0.25 * fk) - v * (0.85 + 0.15 * fk) + phase * 0.35 + fk * 0.265;
    [0.22 + 0.46 * tri_wave(a), 0.20 + 0.48 * tri_wave(b + 0.25), 0.24 + 0.44 * tri_wave(a + b * 0.6 + 0.35)]
}

/// G10.1 `ext_fbfetch_blend`: 4 sequential 8-bit quantized nonlinear framebuffer-dependent layers.
pub fn g10_fbfetch_color(u: f32, v: f32, phase: f32) -> [u8; 3] {
    let mut dst = g10_fbfetch_base(u, v, phase).map(quantize_u8);
    for k in 0..4u32 {
        let src = g10_fbfetch_src(u, v, phase, k);
        for c in 0..3 {
            dst[c] = quantize_u8(dst[c] * dst[c] * 0.65 + src[c] * (1.0 - dst[c] * 0.5));
        }
    }
    to_u8_rgb(dst)
}

pub fn g10_fbfetch_probes() -> Vec<Probe> {
    let tol = FullTestId::ExtFbfetchBlend.spec().tolerance;
    grid_4x4_centers()
        .into_iter()
        .map(|(x, y)| {
            let u = (x as f32 + 0.5) / W as f32;
            let v = (y as f32 + 0.5) / H as f32;
            Probe::color(x, y, g10_fbfetch_color(u, v, 0.0), tol)
        })
        .collect()
}

/// G10.2 `ext_copy_subrect`: 12 chained sub-rectangle copies between `tex_a` and `tex_b`.
pub const COPY_BG: [u8; 4] = [24, 32, 48, 255];

#[derive(Clone, Copy, Debug)]
pub struct CopyOp {
    pub a_to_b: bool,
    pub sx: i32,
    pub sy: i32,
    pub dx: i32,
    pub dy: i32,
    pub w: i32,
    pub h: i32,
}

pub const COPY_OPS: [CopyOp; 12] = [
    CopyOp { a_to_b: true, sx: 16, sy: 24, dx: 0, dy: 0, w: 320, h: 240 },
    CopyOp { a_to_b: true, sx: 300, sy: 180, dx: 320, dy: 0, w: 256, h: 192 },
    CopyOp { a_to_b: true, sx: 400, sy: 60, dx: 24, dy: 240, w: 192, h: 144 },
    CopyOp { a_to_b: true, sx: 120, sy: 96, dx: 180, dy: 120, w: 384, h: 288 },
    CopyOp { a_to_b: false, sx: 180, sy: 120, dx: 64, dy: 48, w: 256, h: 192 },
    CopyOp { a_to_b: false, sx: 0, sy: 0, dx: 360, dy: 240, w: 192, h: 144 },
    CopyOp { a_to_b: true, sx: 48, sy: 32, dx: 20, dy: 210, w: 320, h: 240 },
    CopyOp { a_to_b: true, sx: 350, sy: 220, dx: 370, dy: 260, w: 173, h: 131 },
    CopyOp { a_to_b: false, sx: 20, sy: 210, dx: 200, dy: 140, w: 224, h: 168 },
    CopyOp { a_to_b: true, sx: 190, sy: 130, dx: 270, dy: 30, w: 288, h: 180 },
    CopyOp { a_to_b: true, sx: 440, sy: 310, dx: 40, dy: 40, w: 160, h: 120 },
    CopyOp { a_to_b: true, sx: 210, sy: 150, dx: 300, dy: 220, w: 240, h: 160 },
];

pub fn g10_copy_total_pixels() -> f64 {
    let sub: i64 = COPY_OPS.iter().map(|op| op.w as i64 * op.h as i64).sum();
    (sub + (W as i64 * H as i64)) as f64
}

/// Deterministic 8×6 color-tile pattern (80×80 px tiles) with intra-tile gradient.
pub fn g10_copy_tile_color(px: i32, py: i32, phase: f32) -> [u8; 3] {
    let tx = (px / 80).clamp(0, 7) as f32;
    let ty = (py / 80).clamp(0, 5) as f32;
    let lx = ((px - tx as i32 * 80) as f32 + 0.5) / 80.0;
    let ly = ((py - ty as i32 * 80) as f32 + 0.5) / 80.0;
    let tid = ty * 8.0 + tx;
    let r = 0.18 + 0.52 * (0.5 + 0.5 * (tid * 1.73 + 0.40 + phase).sin()) + 0.18 * lx;
    let g = 0.18 + 0.52 * (0.5 + 0.5 * (tid * 2.41 + 1.90 + phase * 0.7).sin()) + 0.18 * ly;
    let b = 0.18 + 0.52 * (0.5 + 0.5 * (tid * 3.17 + 3.50).sin()) + 0.16 * (0.5 * lx + 0.5 * ly);
    to_u8_rgb([r, g, b])
}

/// Exact backward trace through all 12 chained sub-rect copies for output pixel `(x, y)` in `tex_b`.
pub fn g10_copy_subrect_pixel(x: i32, y: i32) -> [u8; 3] {
    let mut in_b = true;
    let mut px = x;
    let mut py = y;
    for op in COPY_OPS.iter().rev() {
        if op.a_to_b == in_b && px >= op.dx && px < op.dx + op.w && py >= op.dy && py < op.dy + op.h {
            px = op.sx + (px - op.dx);
            py = op.sy + (py - op.dy);
            in_b = !in_b;
        }
    }
    if in_b {
        [COPY_BG[0], COPY_BG[1], COPY_BG[2]]
    } else {
        g10_copy_tile_color(px, py, 0.0)
    }
}

pub fn g10_copy_subrect_probes() -> Vec<Probe> {
    let tol = FullTestId::ExtCopySubrect.spec().tolerance;
    // 18 well-interior points covering every sub-rect, chained multi-hop regions, odd-sized op 7, and untouched background
    let pts: [(i32, i32); 18] = [
        (16, 16),   // op 0 only
        (120, 100), // op 10 (overlaps op 0)
        (240, 20),  // op 0
        (360, 12),  // op 1
        (566, 120), // op 1
        (320, 90),  // op 9 (chained through op 8 -> op 6 -> op 4 -> op 3!)
        (480, 150), // op 9
        (50, 290),  // op 6 (chained through op 4 -> op 3!)
        (180, 340), // op 6
        (280, 420), // op 6
        (360, 280), // op 11 (chained through op 8 -> op 6 -> op 4!)
        (460, 320), // op 11
        (530, 370), // op 11
        (410, 386), // op 7 (odd 173x131, outside op 11!)
        (548, 300), // op 3 (outside op 7 & op 11)
        (220, 180), // op 3 (outside op 9 & op 10)
        (605, 445), // untouched COPY_BG
        (610, 40),  // untouched COPY_BG
    ];
    pts.into_iter().map(|(x, y)| Probe::color(x, y, g10_copy_subrect_pixel(x, y), tol)).collect()
}

/// G10.3 `rop_blend_extended`: 6 stacked layers across 4 quadrants testing constant-color,
/// constant-alpha, and dual-source per-channel blending (with exact 2-draw fallback).
pub const BLEND_EXT_BG: [u8; 4] = [51, 77, 102, 204];
/// Scalar RGB constant for Q0/Q1 (matches real bloom/main-pass fixed-function scalar constant blend).
pub const BLEND_EXT_CONST_SCALAR: [f32; 4] = [0.55, 0.55, 0.55, 0.45];
/// Per-channel RGB constant for Q2 (exercises distinct per-channel constant blend).
pub const BLEND_EXT_CONST_RGB: [f32; 4] = [0.35, 0.55, 0.75, 0.45];
pub const BLEND_EXT_LAYERS: u32 = 6;

pub fn g10_blend_ext_src(u: f32, v: f32, phase: f32, layer: u32) -> ([f32; 4], [f32; 4]) {
    let fk = layer as f32;
    let s0 = [
        0.14 + 0.18 * tri_wave(u * 0.8 + fk * 0.14 + phase * 0.16),
        0.12 + 0.16 * tri_wave(v * 0.72 + fk * 0.17 + phase * 0.11 + 0.25),
        0.10 + 0.14 * tri_wave((u + v) * 0.6 + fk * 0.11),
        0.35 + 0.30 * tri_wave((u - v) * 0.64 + fk * 0.13 + 0.25),
    ];
    let s1 = [
        0.25 + 0.40 * tri_wave(u * 0.67 - fk * 0.11 + phase * 0.16 + 0.25),
        0.25 + 0.40 * tri_wave(v * 0.76 + fk * 0.10),
        0.25 + 0.40 * tri_wave((u + v) * 0.51 - fk * 0.08 + 0.25),
        1.0,
    ];
    (s0, s1)
}

/// Simulates exact 8-bit quantized 6-layer blending for pixel `(x, y)` at `phase = 0.0`.
/// If `two_draw_q3` is true, simulates the 2-draw fallback quantization on Q3.
pub fn g10_blend_ext_color(x: i32, y: i32, two_draw_q3: bool) -> [u8; 3] {
    let u = (x as f32 + 0.5) / W as f32;
    let v = (y as f32 + 0.5) / H as f32;
    let right = x >= W / 2;
    let top = y >= H / 2;
    let quad = match (right, top) {
        (false, true) => 0,  // Q0 (TL): RGB ONE + CONST_COLOR (scalar), A ZERO + ONE
        (true, true) => 1,   // Q1 (TR): RGB SRC_A + 1-SRC_A, A CONST_A + ZERO
        (false, false) => 2, // Q2 (BL): RGB CONST_COLOR + 1-CONST_COLOR (per-channel), A 1-CONST_A + ONE
        (true, false) => 3,  // Q3 (BR): Dual-source src0 + dst * (1 - src1)
    };
    let mut dst = BLEND_EXT_BG.map(|c| c as f32 / 255.0);
    let ccs = BLEND_EXT_CONST_SCALAR;
    let ccr = BLEND_EXT_CONST_RGB;
    for k in 0..BLEND_EXT_LAYERS {
        let (s0, s1) = g10_blend_ext_src(u, v, 0.0, k);
        match quad {
            0 => {
                for c in 0..3 {
                    dst[c] = quantize_u8(s0[c] + dst[c] * ccs[c]);
                }
            }
            1 => {
                for c in 0..3 {
                    dst[c] = quantize_u8(s0[c] * s0[3] + dst[c] * (1.0 - s0[3]));
                }
                dst[3] = quantize_u8(s0[3] * ccs[3]);
            }
            2 => {
                for c in 0..3 {
                    dst[c] = quantize_u8(s0[c] * ccr[c] + dst[c] * (1.0 - ccr[c]));
                }
                dst[3] = quantize_u8(s0[3] * (1.0 - ccr[3]) + dst[3]);
            }
            _ => {
                if two_draw_q3 {
                    for c in 0..3 {
                        let mid = quantize_u8(dst[c] * (1.0 - s1[c]));
                        dst[c] = quantize_u8(s0[c] + mid);
                    }
                } else {
                    for c in 0..3 {
                        dst[c] = quantize_u8(s0[c] + dst[c] * (1.0 - s1[c]));
                    }
                }
                dst[3] = quantize_u8(s0[3]);
            }
        }
    }
    to_u8_rgb([dst[0], dst[1], dst[2]])
}

pub fn g10_blend_ext_probes() -> Vec<Probe> {
    let tol = FullTestId::RopBlendExtended.spec().tolerance;
    let q_origins = [(0, 240), (320, 240), (0, 0), (320, 0)];
    let offsets = [(60, 50), (240, 50), (60, 180), (240, 180)];
    let mut probes = Vec::with_capacity(16);
    for &(ox, oy) in &q_origins {
        for &(dx, dy) in &offsets {
            let (x, y) = (ox + dx, oy + dy);
            probes.push(Probe::color(x, y, g10_blend_ext_color(x, y, false), tol));
        }
    }
    probes
}

// ============================================================================
// G11: Real Engine Frame-Graph, Streaming Dynamic Draws & Heavy Ubershader
// ============================================================================

/// G11.1 `fbo_multipass_chain`: 12-pass chained offscreen frame-graph (`480×272` -> `240×136` -> `120×68` -> `640×480`).
pub const FG_MAIN_W: i32 = 480;
pub const FG_MAIN_H: i32 = 272;
pub const FG_HALF_W: i32 = 240;
pub const FG_HALF_H: i32 = 136;
pub const FG_Q_W: i32 = 120;
pub const FG_Q_H: i32 = 68;

pub const FG_SKY: [u8; 4] = [32, 48, 76, 255];
pub const FG_BRIGHT: [f32; 3] = [0.96, 0.88, 0.78];
pub const FG_NEAR_SLAB: [f32; 3] = [0.20, 0.48, 0.52];
pub const FG_FAR_SLAB: [f32; 3] = [0.48, 0.30, 0.52];
pub const FG_OVERLAY: [f32; 4] = [0.95, 0.42, 0.18, 0.65];
pub const FG_GRADE: [f32; 4] = [0.18, 0.78, 0.88, 0.35];

/// Builds Pass 1 3D lit geometry for `fbo_multipass_chain`: interleaved `[x, y, z, nx, ny, nz, r, g, b]` (9 f32s).
/// `vk_z` selects Vulkan depth `[0, 1]` vs OpenGL NDC depth `[-1, 1]`.
pub fn g11_framegraph_scene(vk_z: bool) -> (Vec<f32>, Vec<u16>) {
    let mut verts = Vec::new();
    let mut idx = Vec::new();
    let nx = |x: f32| x / FG_MAIN_W as f32 * 2.0 - 1.0;
    let ny = |y: f32| y / FG_MAIN_H as f32 * 2.0 - 1.0;
    let nz = |depth01: f32| if vk_z { depth01 } else { depth01 * 2.0 - 1.0 };

    let mut add_slab = |x0: f32, y0: f32, x1: f32, y1: f32, depth01: f32, col: [f32; 3]| {
        let base = (verts.len() / 9) as u16;
        let z = nz(depth01);
        for (px, py) in [(nx(x0), ny(y0)), (nx(x1), ny(y0)), (nx(x1), ny(y1)), (nx(x0), ny(y1))] {
            verts.extend_from_slice(&[px, py, z, 0.0, 0.0, 1.0, col[0], col[1], col[2]]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    // Bright bloom beacon (upper-left, exact 4x-aligned rect [24..192, 152..248], depth 0.30)
    add_slab(24.0, 152.0, 192.0, 248.0, 0.30, FG_BRIGHT);
    // Near foreground slab (lower-left [24..216, 24..120], depth 0.25 -> occludes Pass 9 depth=0.50)
    add_slab(24.0, 24.0, 216.0, 120.0, 0.25, FG_NEAR_SLAB);
    // Far background slab (lower-right [264..456, 24..120], depth 0.75 -> passes Pass 9 depth=0.50)
    add_slab(264.0, 24.0, 456.0, 120.0, 0.75, FG_FAR_SLAB);

    // 4 faceted 3D lit pyramids in upper-right [284..444, 156..248] (albedo <= 0.48 < bright threshold 0.55)
    let pyrs: [(f32, f32, f32, f32, [f32; 3]); 4] = [
        (320.0, 180.0, 30.0, 20.0, [0.46, 0.38, 0.32]),
        (404.0, 180.0, 30.0, 20.0, [0.34, 0.46, 0.38]),
        (320.0, 226.0, 30.0, 20.0, [0.32, 0.40, 0.48]),
        (404.0, 226.0, 30.0, 20.0, [0.48, 0.44, 0.30]),
    ];
    for &(cx, cy, rx, ry, col) in &pyrs {
        let corners = [
            (nx(cx - rx), ny(cy - ry), nz(0.62)),
            (nx(cx + rx), ny(cy - ry), nz(0.62)),
            (nx(cx + rx), ny(cy + ry), nz(0.62)),
            (nx(cx - rx), ny(cy + ry), nz(0.62)),
        ];
        let apex = (nx(cx), ny(cy), nz(0.32));
        let face_norms: [[f32; 3]; 4] = [
            normalize3([0.0, -0.65, 0.76]),
            normalize3([0.65, 0.0, 0.76]),
            normalize3([0.0, 0.65, 0.76]),
            normalize3([-0.65, 0.0, 0.76]),
        ];
        for f in 0..4 {
            let a = corners[f];
            let b = corners[(f + 1) % 4];
            let n = face_norms[f];
            let base = (verts.len() / 9) as u16;
            for p in [a, b, apex] {
                verts.extend_from_slice(&[p.0, p.1, p.2, n[0], n[1], n[2], col[0], col[1], col[2]]);
            }
            idx.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    (verts, idx)
}

/// Simulates exact 120×68 bright-pass + 4-pass separable 5-tap Gaussian blur (`Q0 -> Q1 -> Q0 -> Q1 -> Q0`).
fn g11_simulate_bloom_q0() -> Vec<[f32; 3]> {
    let w = FG_Q_W as usize;
    let h = FG_Q_H as usize;
    let mut a = vec![[0.0f32; 3]; w * h];
    let mut b = vec![[0.0f32; 3]; w * h];
    // Bright beacon occupies exact 120x68 rect x in [6..48), y in [38..62)
    let br = FG_BRIGHT.map(|c| quantize_u8(((c - 0.55).max(0.0) * 1.8).clamp(0.0, 1.0)));
    for y in 38..62 {
        for x in 6..48 {
            a[y * w + x] = br;
        }
    }
    // 4-pass separable 5-tap Gaussian blur (weights: 0.25, 0.21, 0.165)
    let blur_pass = |src: &[[f32; 3]], dst: &mut [[f32; 3]], dx: i32, dy: i32| {
        let sample = |x: i32, y: i32| src[y.clamp(0, FG_Q_H - 1) as usize * w + x.clamp(0, FG_Q_W - 1) as usize];
        for y in 0..FG_Q_H {
            for x in 0..FG_Q_W {
                let c0 = sample(x, y);
                let p1 = sample(x + dx, y + dy);
                let m1 = sample(x - dx, y - dy);
                let p2 = sample(x + 2 * dx, y + 2 * dy);
                let m2 = sample(x - 2 * dx, y - 2 * dy);
                let out =
                    [0, 1, 2].map(|c| quantize_u8(c0[c] * 0.25 + (p1[c] + m1[c]) * 0.21 + (p2[c] + m2[c]) * 0.165));
                dst[y as usize * w + x as usize] = out;
            }
        }
    };
    blur_pass(&a, &mut b, 1, 0);
    blur_pass(&b, &mut a, 0, 1);
    blur_pass(&a, &mut b, 2, 0);
    blur_pass(&b, &mut a, 0, 2);
    a
}

fn fg_bilinear(buf: &[[f32; 3]], width: i32, u: f32, v: f32) -> [f32; 3] {
    let w = width as usize;
    let h = buf.len() / w;
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let c00 = buf[y0 * w + x0];
    let c10 = buf[y0 * w + x1];
    let c01 = buf[y1 * w + x0];
    let c11 = buf[y1 * w + x1];
    [0, 1, 2].map(|c| mix(mix(c00[c], c10[c], tx), mix(c01[c], c11[c], tx), ty))
}

mod multipass;
pub use multipass::verify_multipass_frame;

// Keep the original flat-region checks as an independent regression oracle.
#[cfg(test)]
pub fn g11_multipass_probes() -> Vec<Probe> {
    let tol = FullTestId::FboMultipassChain.spec().tolerance;
    let q0 = g11_simulate_bloom_q0();
    let sky = [FG_SKY[0] as f32 / 255.0, FG_SKY[1] as f32 / 255.0, FG_SKY[2] as f32 / 255.0];
    // 16 probe coordinates specified in 480×272 space (well inside flat regions), mapped to 640×480
    let main_pts: [(f32, f32); 16] = [
        (60.0, 224.0),  // bright beacon, ungraded
        (100.0, 224.0), // bright beacon, ungraded
        (156.0, 178.0), // bright beacon, graded
        (216.0, 224.0), // bloom halo right of beacon, ungraded
        (216.0, 178.0), // bloom halo right of beacon, graded
        (80.0, 136.0),  // bloom halo below beacon, ungraded
        (70.0, 50.0),   // near slab (occludes overlay), ungraded
        (70.0, 96.0),   // near slab (occludes overlay), ungraded
        (168.0, 96.0),  // near slab (occludes overlay), graded
        (400.0, 50.0),  // far slab (passes overlay), ungraded
        (400.0, 96.0),  // far slab (passes overlay), ungraded
        (312.0, 96.0),  // far slab (passes overlay), graded
        (240.0, 48.0),  // center sky + overlay, ungraded
        (240.0, 96.0),  // center sky + overlay, graded
        (240.0, 152.0), // center sky + faint bloom, graded
        (440.0, 12.0),  // pure ungraded sky
    ];
    main_pts
        .into_iter()
        .map(|(mx, my)| {
            let px = ((mx / FG_MAIN_W as f32) * W as f32).floor() as i32;
            let py = ((my / FG_MAIN_H as f32) * H as f32).floor() as i32;
            let u = (px as f32 + 0.5) / W as f32;
            let v = (py as f32 + 0.5) / H as f32;
            let fx = u * FG_MAIN_W as f32;
            let fy = v * FG_MAIN_H as f32;

            let in_bright = (24.0..192.0).contains(&fx) && (152.0..248.0).contains(&fy);
            let in_near = (24.0..216.0).contains(&fx) && (24.0..120.0).contains(&fy);
            let in_far = (264.0..456.0).contains(&fx) && (24.0..120.0).contains(&fy);
            let main_p1 = if in_bright {
                FG_BRIGHT.map(quantize_u8)
            } else if in_near {
                FG_NEAR_SLAB.map(quantize_u8)
            } else if in_far {
                FG_FAR_SLAB.map(quantize_u8)
            } else {
                sky
            };
            // Pass 2 + Pass 8 (Keep-Load additive bloom upsample)
            let bloom = fg_bilinear(&q0, FG_Q_W, u, v);
            let half_p8 = [0, 1, 2].map(|c| quantize_u8(main_p1[c] + bloom[c] * 0.45));
            // Pass 9 (Keep-Load depth-tested overlay at depth 0.50 on y in [24..120])
            let overlay_hits = (24.0..120.0).contains(&fy) && !in_near;
            let main_p9 = if overlay_hits {
                [0, 1, 2].map(|c| quantize_u8(FG_OVERLAY[c] * FG_OVERLAY[3] + main_p1[c] * (1.0 - FG_OVERLAY[3])))
            } else {
                main_p1
            };
            // Pass 10 (Composite main + half -> post)
            let post_p10 = [0, 1, 2].map(|c| quantize_u8(main_p9[c] * 0.72 + half_p8[c] * 0.38));
            // Pass 11 (Scissored partial sub-rect grade on [120..360, 68..204])
            let in_grade = (120.0..360.0).contains(&fx) && (68.0..204.0).contains(&fy);
            let post_p11 = if in_grade {
                [0, 1, 2].map(|c| quantize_u8(FG_GRADE[c] * FG_GRADE[3] + post_p10[c] * (1.0 - FG_GRADE[3])))
            } else {
                post_p10
            };
            Probe::color(px, py, to_u8_rgb(post_p11), tol)
        })
        .collect()
}

/// G11.2 `stream_dynamic_draw`: 28-byte compact interleaved vertex (SNORM8 normal + UNORM8 color).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompactVert {
    pub pos: [f32; 3],
    pub norm: [i8; 4],
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

pub const STREAM_COLS: usize = 8;
pub const STREAM_ROWS: usize = 4;
pub const STREAM_DRAWS: usize = STREAM_COLS * STREAM_ROWS; // 32 draws
pub const STREAM_GRID_X: usize = 8;
pub const STREAM_GRID_Y: usize = 4;
pub const STREAM_VERTS_PER_DRAW: usize = (STREAM_GRID_X + 1) * (STREAM_GRID_Y + 1); // 45
pub const STREAM_TRIS_PER_DRAW: usize = STREAM_GRID_X * STREAM_GRID_Y * 2; // 64
pub const STREAM_IDX_PER_DRAW: usize = STREAM_TRIS_PER_DRAW * 3; // 192
pub const STREAM_TOTAL_VERTS: usize = STREAM_DRAWS * STREAM_VERTS_PER_DRAW; // 1440
pub const STREAM_TOTAL_TRIS: usize = STREAM_DRAWS * STREAM_TRIS_PER_DRAW; // 2048

pub fn g11_stream_texel(tex_id: u32, x: u32, y: u32) -> [u8; 4] {
    let u = (x as f32 + 0.5) / 64.0;
    let v = (y as f32 + 0.5) / 64.0;
    let ring = 0.78 + 0.22 * ((u * std::f32::consts::TAU + tex_id as f32).cos() * (v * std::f32::consts::TAU).cos());
    let base = match tex_id % 4 {
        0 => [0.92, 0.42, 0.34],
        1 => [0.36, 0.88, 0.46],
        2 => [0.34, 0.58, 0.94],
        _ => [0.90, 0.78, 0.32],
    };
    [
        (base[0] * ring * 255.0).round().clamp(0.0, 255.0) as u8,
        (base[1] * ring * 255.0).round().clamp(0.0, 255.0) as u8,
        (base[2] * ring * 255.0).round().clamp(0.0, 255.0) as u8,
        255,
    ]
}

pub fn g11_stream_indices() -> Vec<u16> {
    let mut idx = Vec::with_capacity(STREAM_DRAWS * STREAM_IDX_PER_DRAW);
    let stride = (STREAM_GRID_X + 1) as u16;
    for d in 0..STREAM_DRAWS {
        let base = (d * STREAM_VERTS_PER_DRAW) as u16;
        for gy in 0..STREAM_GRID_Y as u16 {
            for gx in 0..STREAM_GRID_X as u16 {
                let v0 = base + gy * stride + gx;
                let v1 = v0 + 1;
                let v2 = v0 + stride;
                let v3 = v2 + 1;
                idx.extend_from_slice(&[v0, v1, v3, v0, v3, v2]);
            }
        }
    }
    idx
}

pub fn g11_stream_draw_norm(d: usize) -> [i8; 4] {
    let col = d % STREAM_COLS;
    let row = d / STREAM_COLS;
    let nx = -0.35 + 0.10 * col as f32;
    let ny = -0.24 + 0.16 * row as f32;
    let nz = (1.0 - nx * nx - ny * ny).max(0.25).sqrt();
    let enc = |v: f32| (v * 127.0).round().clamp(-127.0, 127.0) as i8;
    [enc(nx), enc(ny), enc(nz), 0]
}

pub fn g11_stream_draw_vcol(d: usize) -> [u8; 4] {
    let di = d as u32;
    [
        (155.0 + 90.0 * hash(di * 17 + 1)) as u8,
        (155.0 + 90.0 * hash(di * 29 + 2)) as u8,
        (155.0 + 90.0 * hash(di * 43 + 3)) as u8,
        255,
    ]
}

/// Regenerates all 1,440 compact vertices for a pass with deterministic `phase` perturbation.
pub fn g11_stream_fill_verts(phase: f32, out: &mut Vec<CompactVert>) {
    out.clear();
    out.reserve(STREAM_TOTAL_VERTS);
    for d in 0..STREAM_DRAWS {
        let norm = g11_stream_draw_norm(d);
        let color = g11_stream_draw_vcol(d);
        let df = d as f32;
        for gy in 0..=STREAM_GRID_Y {
            let v = gy as f32 / STREAM_GRID_Y as f32;
            let ly = (v * 2.0 - 1.0) * 0.90;
            for gx in 0..=STREAM_GRID_X {
                let u = gx as f32 / STREAM_GRID_X as f32;
                let lx = (u * 2.0 - 1.0) * 0.90;
                let wave = if phase == 0.0 { 0.0 } else { 0.05 * (phase + df * 0.37 + u * 4.0 + v * 2.0).sin() };
                out.push(CompactVert {
                    pos: [lx + wave, ly + wave * 0.7, 0.1 * ((u - 0.5).abs() + (v - 0.5).abs())],
                    norm,
                    uv: [u, v],
                    color,
                });
            }
        }
    }
}

/// Per-draw `(transform, light_skin[4])` uniform payload for draw `d in 0..32`.
pub fn g11_stream_draw_uniforms(d: usize, phase: f32) -> ([f32; 4], [[f32; 4]; 4]) {
    let col = d % STREAM_COLS;
    let row = d / STREAM_COLS;
    let df = d as f32;
    let cx = -1.0 + (col as f32 + 0.5) * (2.0 / STREAM_COLS as f32);
    let cy = -1.0 + (row as f32 + 0.5) * (2.0 / STREAM_ROWS as f32);
    let transform = [1.0 / STREAM_COLS as f32, 1.0 / STREAM_ROWS as f32, cx, cy];
    let l0 = [0.35 * (df * 0.5).sin(), 0.35 * (df * 0.3).cos(), 0.90, 0.32];
    let l1 = [
        0.74 + 0.24 * hash(d as u32 * 53 + 7),
        0.74 + 0.24 * hash(d as u32 * 67 + 11),
        0.74 + 0.24 * hash(d as u32 * 79 + 13),
        phase,
    ];
    let l2 = [0.02 * (phase + df * 0.2).sin(), 0.02 * (phase + df * 0.2).cos(), 0.0, 1.0];
    let l3 = [0.16, 0.20, 0.26, 1.0];
    (transform, [l0, l1, l2, l3])
}

/// At phase zero the grid is affine and each draw covers the middle 90%
/// of its cell. Derive sample coordinates from pixel centers, independently
/// of the uploaded vertex and index arrays. All vertices in a draw carry
/// the same signed normal and normalized color.
fn stream_reference() -> impl Fn(i32, i32) -> [u8; 3] {
    const CELL_W: i32 = W / STREAM_COLS as i32;
    const CELL_H: i32 = H / STREAM_ROWS as i32;
    const LEFT: i32 = CELL_W / 20;
    const BOTTOM: i32 = CELL_H / 20;
    const WIDTH: i32 = CELL_W - 2 * LEFT;
    const HEIGHT: i32 = CELL_H - 2 * BOTTOM;
    const _: () = assert!(CELL_W == 80 && CELL_H == 120 && WIDTH == 72 && HEIGHT == 108);
    let textures: Vec<_> = (0..4 * 64 * 64).map(|i| g11_stream_texel(i / 4096, i % 64, i / 64 % 64)).collect();
    let lighting: [_; STREAM_DRAWS] = std::array::from_fn(|d| {
        let normal = g11_stream_draw_norm(d);
        let n = normalize3([0, 1, 2].map(|c| normal[c] as f32 / 127.0));
        let (_, ls) = g11_stream_draw_uniforms(d, 0.0);
        let l = normalize3([ls[0][0], ls[0][1], ls[0][2]]);
        let diff = dot3(n, l).max(0.0);
        let lit = ls[0][3] + (1.0 - ls[0][3]) * diff;
        let color = g11_stream_draw_vcol(d);
        let spec = diff.powi(8);
        [0, 1, 2].map(|c| (color[c] as f32 / 255.0 * ls[1][c] * lit, ls[3][c] * spec))
    });
    move |x, y| {
        let u = x % CELL_W - LEFT;
        let v = y % CELL_H - BOTTOM;
        if !(0..WIDTH).contains(&u) || !(0..HEIGHT).contains(&v) {
            return [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];
        }
        let draw = (y / CELL_H) as usize * STREAM_COLS + (x / CELL_W) as usize;
        let tx = ((2 * u + 1) * 32 / WIDTH) as usize;
        let ty = ((2 * v + 1) * 32 / HEIGHT) as usize;
        let tex = textures[draw % 4 * 4096 + ty * 64 + tx];
        to_u8_rgb([0, 1, 2].map(|c| {
            let (scale, bias) = lighting[draw][c];
            tex[c] as f32 / 255.0 * scale + bias
        }))
    }
}

pub fn verify_stream_frame(rgba: &[u8], chain_ok: bool) -> CheckSummary {
    verify_rgb_frame(FullTestId::StreamDynamicDraw.spec().tolerance, rgba, chain_ok, stream_reference())
}

// Keep the original 16 independently evaluated centers as a regression oracle.
#[cfg(test)]
pub fn g11_stream_draw_probes() -> Vec<Probe> {
    let tol = FullTestId::StreamDynamicDraw.spec().tolerance;
    let sample_draws = [0, 2, 5, 7, 8, 10, 13, 15, 16, 18, 21, 23, 24, 26, 29, 31];
    sample_draws
        .into_iter()
        .map(|d| {
            let col = d % STREAM_COLS;
            let row = d / STREAM_COLS;
            let px = (col * 80 + 40) as i32;
            let py = (row * 120 + 60) as i32;
            let norm_i8 = g11_stream_draw_norm(d);
            let n = normalize3([norm_i8[0] as f32 / 127.0, norm_i8[1] as f32 / 127.0, norm_i8[2] as f32 / 127.0]);
            let (_, ls) = g11_stream_draw_uniforms(d, 0.0);
            let l = normalize3([ls[0][0], ls[0][1], ls[0][2]]);
            let diff = dot3(n, l).max(0.0);
            let lit = ls[0][3] + (1.0 - ls[0][3]) * diff;
            let tex = g11_stream_texel((d % 4) as u32, 32, 32);
            let vcol = g11_stream_draw_vcol(d);
            let spec = diff.powf(8.0);
            let rgb = [0, 1, 2].map(|c| {
                clamp01((tex[c] as f32 / 255.0) * (vcol[c] as f32 / 255.0) * ls[1][c] * lit + ls[3][c] * spec)
            });
            Probe::color(px, py, to_u8_rgb(rgb), tol)
        })
        .collect()
}

/// G11.3 `shader_ubershader`: 16 tiles × 384 triangles (6,144 tris/pass), 4 runtime feature bitmasks.
pub const UBER_TILES: usize = 16;
pub const UBER_GRID_X: usize = 16;
pub const UBER_GRID_Y: usize = 12;
pub const UBER_TRIS_PER_TILE: usize = UBER_GRID_X * UBER_GRID_Y * 2; // 384
pub const UBER_FLAGS: [i32; 4] = [0x1F, 0x17, 0x0F, 0x1B];

pub const UBER_LIGHT_POS: [[f32; 4]; 3] = [[1.4, 1.2, 2.2, 0.0], [-1.5, 0.8, 1.8, 0.0], [0.2, -1.6, 2.0, 0.0]];
pub const UBER_LIGHT_COL: [[f32; 4]; 3] = [[0.95, 0.82, 0.68, 0.0], [0.45, 0.72, 0.96, 0.0], [0.78, 0.46, 0.84, 0.0]];

pub struct UberMesh {
    pub pos: Vec<f32>,
    pub nrm: Vec<f32>,
    pub uv: Vec<f32>,
    pub bone_idx: Vec<f32>,
    pub bone_w: Vec<f32>,
    pub indices: Vec<u16>,
}

/// Builds one 16×12 subdivided 3D dome mesh (221 verts, 384 tris, 1,152 indices) shared by all 16 tiles.
pub fn g11_uber_mesh() -> UberMesh {
    let vx = UBER_GRID_X + 1;
    let vy = UBER_GRID_Y + 1;
    let nverts = vx * vy;
    let mut pos = Vec::with_capacity(nverts * 3);
    let mut nrm = Vec::with_capacity(nverts * 3);
    let mut uv = Vec::with_capacity(nverts * 2);
    let mut bone_idx = Vec::with_capacity(nverts * 4);
    let mut bone_w = Vec::with_capacity(nverts * 4);

    for iy in 0..vy {
        let v = iy as f32 / UBER_GRID_Y as f32;
        let ly = (v * 2.0 - 1.0) * 0.92;
        for ix in 0..vx {
            let u = ix as f32 / UBER_GRID_X as f32;
            let lx = (u * 2.0 - 1.0) * 0.92;
            let z = 0.14 * (lx * lx + ly * ly);
            pos.extend_from_slice(&[lx, ly, z]);
            // Exact normal at center (lx=0, ly=0) is (0, 0, 1)
            let n = normalize3([-0.28 * lx, -0.28 * ly, 1.0]);
            nrm.extend_from_slice(&n);
            uv.extend_from_slice(&[u, v]);
            // 4 bones chosen smoothly from (ix, iy); center (8, 6) uses bones [8, 9, 7, 4]
            let b0 = ((ix / 2 + iy / 2) % 16) as f32;
            let b1 = ((b0 as usize + 1) % 16) as f32;
            let b2 = ((b0 as usize + 15) % 16) as f32;
            let b3 = ((b0 as usize + 4) % 16) as f32;
            bone_idx.extend_from_slice(&[b0, b1, b2, b3]);
            bone_w.extend_from_slice(&[0.50, 0.25, 0.15, 0.10]);
        }
    }

    let mut indices = Vec::with_capacity(UBER_TRIS_PER_TILE * 3);
    for iy in 0..UBER_GRID_Y as u16 {
        for ix in 0..UBER_GRID_X as u16 {
            let v0 = iy * vx as u16 + ix;
            let v1 = v0 + 1;
            let v2 = v0 + vx as u16;
            let v3 = v2 + 1;
            indices.extend_from_slice(&[v0, v1, v3, v0, v3, v2]);
        }
    }
    UberMesh { pos, nrm, uv, bone_idx, bone_w, indices }
}

/// 16 deterministic bone matrices (3D rotations + Z translation; XY translation is 0 at `phase == 0.0`).
pub fn g11_uber_bones(phase: f32) -> [Mat4; 16] {
    let mut out = [mat4_identity(); 16];
    for (b, slot) in out.iter_mut().enumerate() {
        let bf = b as f32;
        let ry = (bf - 7.5) * 0.045 + phase * 0.25;
        let rx = ((b % 4) as f32 - 1.5) * 0.040 + phase * 0.15;
        let (sy, cy) = (ry.sin(), ry.cos());
        let (sx, cx) = (rx.sin(), rx.cos());
        let tx = if phase == 0.0 { 0.0 } else { 0.025 * (phase + bf * 0.4).sin() };
        let ty = if phase == 0.0 { 0.0 } else { 0.025 * (phase + bf * 0.7).cos() };
        let tz = -0.30 + bf * 0.035;
        // R = Ry * Rx (column-major)
        *slot = [cy, 0.0, -sy, 0.0, sy * sx, cx, cy * sx, 0.0, sy * cx, -sx, cy * cx, 0.0, tx, ty, tz, 1.0];
    }
    out
}

pub fn g11_uber_albedo_texel(x: u32, y: u32) -> [u8; 4] {
    let u = (x as f32 + 0.5) / 64.0;
    let v = (y as f32 + 0.5) / 64.0;
    let r = 0.56 + 0.28 * (u * std::f32::consts::TAU).cos();
    let g = 0.52 + 0.26 * (v * std::f32::consts::TAU).cos();
    let b = 0.58 + 0.24 * ((u + v) * std::f32::consts::TAU).sin();
    let rgb = to_u8_rgb([r, g, b]);
    [rgb[0], rgb[1], rgb[2], 255]
}

pub fn g11_uber_detail_texel(x: u32, y: u32) -> [u8; 4] {
    let u = (x as f32 + 0.5) / 64.0;
    let v = (y as f32 + 0.5) / 64.0;
    let wave = 0.5 + 0.5 * (u * 12.566371).cos() * (v * 12.566371).cos();
    let rgb = to_u8_rgb([0.55 + 0.35 * wave, 0.62 + 0.28 * (1.0 - wave), 0.50 + 0.38 * wave]);
    [rgb[0], rgb[1], rgb[2], 255]
}

/// Evaluates the exact ubershader VS + FS math at tile center (`ix=8, iy=6`, `phase=0.0`).
pub fn g11_ubershader_tile_color(tile: usize) -> [u8; 3] {
    let col = tile % 4;
    let row = tile / 4;
    let flags = UBER_FLAGS[(col + row) % 4];
    let bones = g11_uber_bones(0.0);

    // Center vertex (ix=8, iy=6): pos=(0,0,0), nrm=(0,0,1), uv=(0.5,0.5), b0=(4+3)%16=7 -> [7, 8, 6, 11]
    let b0 = (UBER_GRID_X / 4 + UBER_GRID_Y / 4) % 16; // 7
    let bs = [b0, (b0 + 1) % 16, (b0 + 15) % 16, (b0 + 4) % 16];
    let ws = [0.50f32, 0.25, 0.15, 0.10];

    let mut skin = [0.0f32; 16];
    for k in 0..4 {
        for i in 0..16 {
            skin[i] += bones[bs[k]][i] * ws[k];
        }
    }
    let sp = if (flags & 1) != 0 { mat4_mul_vec4(&skin, [0.0, 0.0, 0.0, 1.0]) } else { [0.0, 0.0, 0.0, 1.0] };
    let sn = if (flags & 1) != 0 {
        // mat3(skin) * (0, 0, 1) = column 2 of skin
        normalize3([skin[8], skin[9], skin[10]])
    } else {
        [0.0, 0.0, 1.0]
    };

    // World pos & eye distance
    let wpos = [sp[0] + (col as f32 - 1.5) * 0.25, sp[1] + (row as f32 - 1.5) * 0.25, sp[2]];
    let eye = [0.0f32, 0.2, 2.5];
    let to_eye = [eye[0] - wpos[0], eye[1] - wpos[1], eye[2] - wpos[2]];
    let view_dist = (to_eye[0] * to_eye[0] + to_eye[1] * to_eye[1] + to_eye[2] * to_eye[2]).sqrt();
    let fog_f = (-view_dist * 0.28).exp().clamp(0.0, 1.0);
    let view_dir = normalize3(to_eye);

    // Per-vertex diffuse hint from lights 0 & 1
    let l0_v =
        normalize3([UBER_LIGHT_POS[0][0] - wpos[0], UBER_LIGHT_POS[0][1] - wpos[1], UBER_LIGHT_POS[0][2] - wpos[2]]);
    let l1_v =
        normalize3([UBER_LIGHT_POS[1][0] - wpos[0], UBER_LIGHT_POS[1][1] - wpos[1], UBER_LIGHT_POS[1][2] - wpos[2]]);
    let l2_v =
        normalize3([UBER_LIGHT_POS[2][0] - wpos[0], UBER_LIGHT_POS[2][1] - wpos[1], UBER_LIGHT_POS[2][2] - wpos[2]]);
    let vtx_d0 = dot3(sn, l0_v).max(0.0);
    let vtx_d1 = dot3(sn, l1_v).max(0.0);
    let tile_tint = 0.85 + 0.02 * (tile as f32);

    // Fragment shader
    let a_px = g11_uber_albedo_texel(32, 32);
    let d_px = g11_uber_detail_texel(32, 32);
    let albedo = [0, 1, 2].map(|c| (a_px[c] as f32 / 255.0) * (0.72 + 0.28 * (d_px[c] as f32 / 255.0)));

    let mut diff_acc = [0.14 * albedo[0], 0.14 * albedo[1], 0.14 * albedo[2]];
    let mut spec_acc = [0.0f32; 3];
    if (flags & 2) != 0 {
        let ldirs = [l0_v, l1_v, l2_v];
        for li in 0..3 {
            let ndl = dot3(sn, ldirs[li]).max(0.0);
            let lc = UBER_LIGHT_COL[li];
            for c in 0..3 {
                diff_acc[c] += albedo[c] * lc[c] * ndl * 0.42;
            }
            if (flags & 4) != 0 {
                let hv =
                    normalize3([ldirs[li][0] + view_dir[0], ldirs[li][1] + view_dir[1], ldirs[li][2] + view_dir[2]]);
                let ndh = dot3(sn, hv).max(0.0);
                let lobe = ndh.powf(16.0) * 0.38 + ndh.powf(64.0) * 0.28;
                for c in 0..3 {
                    spec_acc[c] += lc[c] * lobe;
                }
            }
        }
    }
    let rim_v = if (flags & 4) != 0 {
        let f = (1.0 - dot3(sn, view_dir).max(0.0)).powf(3.0);
        [f * 0.35, f * 0.55, f * 0.85]
    } else {
        [0.0; 3]
    };

    let mut col_rgb =
        [0, 1, 2].map(|c| (diff_acc[c] * (0.85 + 0.10 * vtx_d0 + 0.05 * vtx_d1) + spec_acc[c] + rim_v[c]) * tile_tint);

    if (flags & 8) != 0 {
        let fog_col = [0.22f32, 0.34, 0.48];
        for c in 0..3 {
            col_rgb[c] = mix(fog_col[c], col_rgb[c], fog_f);
        }
    }

    if (flags & 16) != 0 {
        // 3×3 color grading matrix + Filmic tone curve
        let g = [
            1.08 * col_rgb[0] + 0.04 * col_rgb[1] - 0.04 * col_rgb[2],
            -0.03 * col_rgb[0] + 1.05 * col_rgb[1] + 0.02 * col_rgb[2],
            0.02 * col_rgb[0] - 0.03 * col_rgb[1] + 1.06 * col_rgb[2],
        ];
        for c in 0..3 {
            let x = g[c].max(0.0);
            col_rgb[c] = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
        }
    } else {
        for v in &mut col_rgb {
            *v = v.clamp(0.0, 1.0);
        }
    }

    to_u8_rgb(col_rgb)
}

pub fn g11_ubershader_probes() -> Vec<Probe> {
    let tol = FullTestId::ShaderUbershader.spec().tolerance;
    grid_4x4_centers()
        .into_iter()
        .enumerate()
        .map(|(tile, (x, y))| Probe::color(x, y, g11_ubershader_tile_color(tile), tol))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_covers_hdr_and_normals() {
        for v in [0.0f32, 0.5, 1.0, 1.5, 2.25, 4.5, -0.75, 0.125] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() < 1e-3, "v={v} h={h:#x} back={back}");
        }
    }

    #[test]
    fn chain_detects_skipped_pass_and_stalls() {
        let prev = [92, 140, 201];
        let p1 = [45, 120, 88];
        let p2 = [190, 60, 144];
        let p3 = [77, 210, 130];
        let valid = chain_expected_rgb(prev, p1, p2, p3, 17);
        assert!(chain_link_valid(valid, prev, p1, p2, p3, 17));
        // Skipping a pass (wrong seq or stale stamp from seq 16) MUST fail!
        let wrong_seq = chain_expected_rgb(prev, p1, p2, p3, 16);
        assert!(!chain_link_valid(wrong_seq, prev, p1, p2, p3, 17));
        assert!(!chain_link_valid([0, 0, 0], prev, p1, p2, p3, 17));
        assert!(chain_batches_live(&[[80, 90, 100], [110, 130, 150]]));
        assert!(!chain_batches_live(&[[80, 90, 100], [80, 90, 100]]));
        assert!(!chain_batches_live(&[[0, 0, 0]]));
    }

    #[test]
    fn a_chain_sample_at_the_edge_of_a_texel_may_get_either_one() {
        let prev = |x: i32, y: i32| [1, 2, 3].map(|c| (hash3(x as u32, y as u32, c) * 255.0) as u8);
        let texels = chain_sample_uvs(38).map(|[u, v]| (u * W as f32, v * H as f32));
        let [p1, p2, _] = texels.map(|(x, y)| prev(x as i32, y as i32));
        // SwiftShader took column 217 for the third sample of this pass.
        assert!((texels[2].0 - 218.0014).abs() < 0.001 && texels[2].1 as i32 == 217, "{texels:?}");
        let stamp = |column| chain_expected_rgb(prev(4, 4), p1, p2, prev(column, 217), 38);
        for (column, fine) in [(216, false), (217, true), (218, true), (219, false)] {
            assert_eq!(chain_link_matches(stamp(column), 38, prev), fine, "column {column}");
        }
        assert!(!chain_link_matches(stamp(218), 39, prev), "the stamp of another pass");
    }

    #[test]
    fn stream_frame_covers_every_draw_and_the_gutters() {
        let rgb = stream_reference();
        for p in g11_stream_draw_probes() {
            assert_eq!(p.expected_rgb(rgb(p.x, p.y)).1, 0);
        }
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        let bg = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];
        let mut drawn = 0;
        for y in 0..H {
            for x in 0..W {
                let color = rgb(x, y);
                let inside = (4..76).contains(&(x % 80)) && (6..114).contains(&(y % 120));
                assert_eq!(color != bg, inside, "({x},{y})");
                drawn += usize::from(inside);
                rgba.extend_from_slice(&color);
                rgba.push(255);
            }
        }
        assert_eq!(drawn, 32 * 72 * 108);
        let verify =
            crate::backend::full_frame_verifier(crate::score::BenchTest::Full(FullTestId::StreamDynamicDraw)).unwrap();
        let clean = verify(&rgba, true, GraphicsApi::Gles3);
        assert!(clean.chain_ok && clean.first_mismatch.is_none());
        assert_eq!((clean.probes_passed, clean.probes_total, clean.max_delta, clean.tolerance), (307200, 307200, 0, 6));
        assert!(!verify(&rgba, false, GraphicsApi::Vulkan).chain_ok);
        // Damage the first and last covered pixel plus one clear pixel of each draw.
        for d in 0..32 {
            for (dx, dy) in [(4, 6), (75, 113), (76, 113)] {
                let i = (d / 8 * 120 + dy) * W as usize + d % 8 * 80 + dx;
                rgba[i * 4 + d % 3] ^= 128;
            }
        }
        for api in [GraphicsApi::Gles2, GraphicsApi::Gles3, GraphicsApi::Vulkan] {
            let result = verify(&rgba, true, api);
            assert_eq!(result.probes_total - result.probes_passed, 96);
            let first = result.first_mismatch.unwrap();
            assert_eq!((first.x, first.y), (4, 6));
        }
    }

    #[test]
    fn all_33_probe_sets_are_in_bounds_and_match_spec_counts() {
        let check_bounds = |probes: &[Probe], expected_min: usize, name: &str| {
            assert!(probes.len() >= expected_min, "{name}: {} < {expected_min}", probes.len());
            for p in probes {
                assert!((0..W).contains(&p.x) && (0..H).contains(&p.y), "{name}: out of bounds ({},{})", p.x, p.y);
            }
        };
        check_bounds(&fill_probes(), 4, "fill");
        check_bounds(&basic_alu_probes(), 4, "alu");
        check_bounds(&geom_probes(&geom_instances()), 4, "geom");
        check_bounds(&batch_probes(), 4, "batch");
        check_bounds(&tex_bw_probes(), 4, "tex");
        check_bounds(&scene_probes(&scene_instances()), 2, "scene");

        check_bounds(&g1_fp32_trans_probes(GraphicsApi::Gles3), 16, "g1_trans");
        check_bounds(&g1_fp32_special_probes(), 16, "g1_special");
        check_bounds(&g2_branch_div_probes(), 16, "g2_branch");
        check_bounds(&g2_loop_dynamic_probes(), 16, "g2_loop");
        check_bounds(&g3_func_inout_probes(), 12, "g3_func");
        check_bounds(&g3_ternary_select_probes(), 12, "g3_ternary");
        check_bounds(&g3_preprocessor_probes(), 16, "g3_preprocessor");
        check_bounds(&g4_int_arith_probes(), 16, "g4_int");
        check_bounds(&g4_bitwise_pack_probes(), 16, "g4_bitwise");
        check_bounds(&g5_ubo_probes(GraphicsApi::Gles3), 16, "g5_ubo");
        check_bounds(&g5_skinning_probes(64), 8, "g5_skin");
        check_bounds(&g6_multi_sampler_probes(), 16, "g6_multi");
        check_bounds(&g6_formats_swizzle_probes(), 15, "g6_fmt");
        check_bounds(&g6_mipmap_lod_probes(GraphicsApi::Gles3), 16, "g6_mip");
        check_bounds(&g7_blend_modes_probes(GraphicsApi::Gles3), 12, "g7_blend");
        check_bounds(&g7_stencil_scissor_probes(), 16, "g7_stencil");
        check_bounds(&g7_discard_deriv_probes(), 12, "g7_discard");
        check_bounds(&g8_mrt_blit_probes(), 16, "g8_mrt");
        check_bounds(&g8_keep_load_probes(), 16, "g8_keep");
        check_bounds(&g9_instancing_probes(), 12, "g9_inst");
        check_bounds(&g9_indexed_restart_probes(), 12, "g9_restart");
        check_bounds(&g10_fbfetch_probes(), 16, "g10_fbfetch");
        check_bounds(&g10_copy_subrect_probes(), 18, "g10_copy");
        check_bounds(&g10_blend_ext_probes(), 16, "g10_blend_ext");
        check_bounds(&g11_multipass_probes(), 16, "g11_multipass");
        check_bounds(&g11_stream_draw_probes(), 16, "g11_stream");
        check_bounds(&g11_ubershader_probes(), 16, "g11_uber");
    }

    #[test]
    fn g10_and_g11_geometry_and_fallback_invariants() {
        // CompactVert must be exact 28 bytes
        assert_eq!(std::mem::size_of::<CompactVert>(), 28);
        assert_eq!(g11_stream_indices().len() / 3, STREAM_TOTAL_TRIS);
        let mut verts = Vec::new();
        g11_stream_fill_verts(0.0, &mut verts);
        assert_eq!(verts.len(), STREAM_TOTAL_VERTS);

        // Ubershader mesh has 384 tris/tile (6,144 tris across 16 tiles)
        let um = g11_uber_mesh();
        assert_eq!(um.indices.len() / 3, 384);
        assert_eq!(um.indices.len() / 3 * UBER_TILES, 6144);

        // All 12 COPY_OPS stay strictly within 640x480 bounds
        for (i, op) in COPY_OPS.iter().enumerate() {
            assert!(op.sx >= 0 && op.sy >= 0 && op.dx >= 0 && op.dy >= 0, "op {i} negative");
            assert!(op.sx + op.w <= W && op.sy + op.h <= H, "op {i} src out of bounds");
            assert!(op.dx + op.w <= W && op.dy + op.h <= H, "op {i} dst out of bounds");
        }
        // Backward trace must hit untouched COPY_BG at (605, 445)
        assert_eq!(g10_copy_subrect_pixel(605, 445), [COPY_BG[0], COPY_BG[1], COPY_BG[2]]);

        // Dual-source 1-draw fast path and 2-draw fallback must match within <= 2 LSB (tol = 5)
        for p in g10_blend_ext_probes() {
            let fast = g10_blend_ext_color(p.x, p.y, false);
            let slow = g10_blend_ext_color(p.x, p.y, true);
            for c in 0..3 {
                assert!(
                    (fast[c] as i32 - slow[c] as i32).abs() <= 2,
                    "blend_ext ({},{}) fast={fast:?} slow={slow:?}",
                    p.x,
                    p.y
                );
            }
        }
        // Ubershader's 4 feature bitmask modes must produce distinct colors
        let c0 = g11_ubershader_tile_color(0); // 0x1F
        let c1 = g11_ubershader_tile_color(1); // 0x17
        let c2 = g11_ubershader_tile_color(2); // 0x0F
        let c3 = g11_ubershader_tile_color(3); // 0x1B
        assert_ne!(c0, c1);
        assert_ne!(c0, c2);
        assert_ne!(c0, c3);
        assert_ne!(c1, c2);
    }

    #[test]
    fn skin_mesh_has_8000_triangles() {
        let m = build_skin_mesh(64);
        assert_eq!(m.indices.len() / 3, 8000);
        assert_eq!(m.pos.len() / 3, m.nrm.len() / 3);
        assert_eq!(m.bone_idx.len() / 4, m.pos.len() / 3);
    }

    #[test]
    fn g3_preprocessor_cells_are_distinct_and_avoid_clear_bg() {
        let bg = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];
        for (i, &c) in G3_PREPROCESSOR_CELLS.iter().enumerate() {
            assert_ne!(c, bg, "cell {i} matches CLEAR_BG");
            for ch in c {
                assert!((24..=236).contains(&ch), "cell {i} channel {ch} leaves no phase headroom");
            }
            for (j, &other) in G3_PREPROCESSOR_CELLS.iter().enumerate().skip(i + 1) {
                assert_ne!(c, other, "cells {i} and {j} have identical RGB {c:?}");
            }
        }
    }

    #[test]
    fn ubo_buffer_is_4kib() {
        let b = g5_ubo_buffer(0);
        assert_eq!(std::mem::size_of_val(&b), 4096);
    }
}
