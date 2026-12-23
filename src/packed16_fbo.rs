//! G11.6 `packed16_fbo_es2`: GTA San Andreas GLES 2.0 real-game idioms.
//!
//! Exercises all five real-game driver blind spots in one deterministic two-pass workload:
//! 1. Three 16-bit packed textures sampled together (`RGB565`, `RGBA4444`, `RGB5A1`).
//! 2. An offscreen `RGB565` FBO rendered in Pass 1 and sampled/composited into the 4-FBO ring in Pass 2.
//! 3. Six unpacked vertex attributes (`aPos`, `aUv`, `aColor`, `aNormal`, `aTangent`, `aWeights`)
//!    supplied through six separate vertex streams.
//! 4. Version-less GLSL ES 1.00 shaders on GLES 2.0, `gl_FragColor` read-after-write,
//!    `mat3` column assignment (`m[col] = vec3(...)`), and `distance(a, b)`.
//! 5. Full-frame pixel verification of all 307,200 pixels against an independent CPU model.

use crate::api::GraphicsApi;
use crate::cpu_ref::{clamp01, cross3, hash3, mix, normalize3, to_u8_rgb, verify_rgb_frame, H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

pub const TEX_SIZE: u32 = 128;
pub const TILE_W: i32 = 40;
pub const TILE_H: i32 = 40;
pub const COLS: usize = (W / TILE_W) as usize; // 16
pub const ROWS: usize = (H / TILE_H) as usize; // 12
pub const TILES: usize = COLS * ROWS; // 192

#[inline]
fn hu(a: u32, b: u32, c: u32, n: u32) -> u32 {
    ((hash3(a, b, c) * n as f32) as u32).min(n - 1)
}

#[inline]
fn distance3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn distance2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

#[inline]
pub fn quantize_rgb565(c: [f32; 3]) -> [f32; 3] {
    [
        (clamp01(c[0]) * 31.0).round() / 31.0,
        (clamp01(c[1]) * 63.0).round() / 63.0,
        (clamp01(c[2]) * 31.0).round() / 31.0,
    ]
}

// ---- 16-bit packed textures (RGB565, RGBA4444, RGB5A1) ----

pub fn tex565_word(x: u32, y: u32) -> u16 {
    let warm = ((x / 16) + (y / 16)).is_multiple_of(2);
    let r5 = if warm { 18 + hu(x, y, 501, 14) } else { hu(x, y, 501, 12) } as u16;
    let g6 = hu(x, y, 502, 64) as u16;
    let b5 = if warm { hu(x, y, 503, 12) } else { 18 + hu(x, y, 503, 14) } as u16;
    (r5 << 11) | (g6 << 5) | b5
}

pub fn decode_565(w: u16) -> [f32; 3] {
    [((w >> 11) & 31) as f32 / 31.0, ((w >> 5) & 63) as f32 / 63.0, (w & 31) as f32 / 31.0]
}

pub fn tex4444_word(x: u32, y: u32) -> u16 {
    let r4 = hu(x, y, 511, 16) as u16;
    let g4 = hu(x, y, 512, 16) as u16;
    let b4 = hu(x, y, 513, 16) as u16;
    let a4 = hu(x, y, 514, 16) as u16;
    (r4 << 12) | (g4 << 8) | (b4 << 4) | a4
}

pub fn decode_4444(w: u16) -> [f32; 4] {
    [
        ((w >> 12) & 15) as f32 / 15.0,
        ((w >> 8) & 15) as f32 / 15.0,
        ((w >> 4) & 15) as f32 / 15.0,
        (w & 15) as f32 / 15.0,
    ]
}

pub fn tex5551_word(x: u32, y: u32) -> u16 {
    let r5 = hu(x, y, 521, 32) as u16;
    let g5 = hu(x, y, 522, 32) as u16;
    let b5 = hu(x, y, 523, 32) as u16;
    let a1 = hu(x, y, 524, 2) as u16;
    (r5 << 11) | (g5 << 6) | (b5 << 1) | a1
}

pub fn decode_5551(w: u16) -> [f32; 4] {
    [((w >> 11) & 31) as f32 / 31.0, ((w >> 6) & 31) as f32 / 31.0, ((w >> 1) & 31) as f32 / 31.0, (w & 1) as f32]
}

pub fn tex565_words() -> &'static [u16] {
    static D: OnceLock<Vec<u16>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE) as usize);
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                out.push(tex565_word(x, y));
            }
        }
        out
    })
}

pub fn tex4444_words() -> &'static [u16] {
    static D: OnceLock<Vec<u16>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE) as usize);
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                out.push(tex4444_word(x, y));
            }
        }
        out
    })
}

pub fn tex5551_words() -> &'static [u16] {
    static D: OnceLock<Vec<u16>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE) as usize);
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                out.push(tex5551_word(x, y));
            }
        }
        out
    })
}

#[allow(dead_code)]
pub fn words_as_bytes(words: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 2);
    for &w in words {
        out.extend_from_slice(&w.to_ne_bytes());
    }
    out
}

/// Exact RGBA8 fallback upload bytes for Vulkan drivers lacking a packed 16-bit format.
#[allow(dead_code)]
pub fn tex565_rgba8_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
    for &w in tex565_words() {
        let c = decode_565(w);
        out.extend_from_slice(&to_u8_rgb(c));
        out.push(255);
    }
    out
}

#[allow(dead_code)]
pub fn tex4444_rgba8_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
    for &w in tex4444_words() {
        let c = decode_4444(w);
        for v in c {
            out.push((clamp01(v) * 255.0).round() as u8);
        }
    }
    out
}

#[allow(dead_code)]
pub fn tex5551_rgba8_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
    for &w in tex5551_words() {
        let c = decode_5551(w);
        for v in c {
            out.push((clamp01(v) * 255.0).round() as u8);
        }
    }
    out
}

// ---- 6 unpacked vertex attribute streams ----

#[derive(Clone, Copy)]
pub struct TileAttrs {
    pub z: f32,
    pub color: [u8; 4],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub weights: [f32; 4],
}

pub fn tile_attrs(tx: usize, ty: usize) -> TileAttrs {
    let (a, b) = (tx as u32, ty as u32);
    let warm = (tx + ty).is_multiple_of(2);
    TileAttrs {
        z: 0.15 + 0.70 * hash3(a, b, 601),
        color: [
            (if warm { 165 + hu(a, b, 602, 85) } else { 15 + hu(a, b, 602, 65) }) as u8,
            (40 + hu(a, b, 603, 180)) as u8,
            (if warm { 15 + hu(a, b, 604, 65) } else { 165 + hu(a, b, 604, 85) }) as u8,
            (40 + hu(a, b, 605, 180)) as u8,
        ],
        normal: [0.15 + 0.75 * hash3(a, b, 610), 0.15 + 0.75 * hash3(a, b, 611), 0.15 + 0.75 * hash3(a, b, 612)],
        tangent: [0.15 + 0.75 * hash3(a, b, 620), -0.50 + 1.00 * hash3(a, b, 621), 0.15 + 0.75 * hash3(a, b, 622)],
        weights: [
            0.15 + 0.70 * hash3(a, b, 630),
            0.15 + 0.70 * hash3(a, b, 631),
            0.15 + 0.70 * hash3(a, b, 632),
            0.15 + 0.70 * hash3(a, b, 633),
        ],
    }
}

pub struct UnpackedMesh {
    pub pos: Vec<f32>,     // 3 floats / vert
    pub uv: Vec<f32>,      // 2 floats / vert
    pub color: Vec<u8>,    // 4 u8 norm / vert
    pub normal: Vec<f32>,  // 3 floats / vert
    pub tangent: Vec<f32>, // 3 floats / vert
    pub weights: Vec<f32>, // 4 floats / vert
    pub indices: Vec<u16>,
}

pub fn mesh() -> &'static UnpackedMesh {
    static M: OnceLock<UnpackedMesh> = OnceLock::new();
    M.get_or_init(|| {
        let nv = TILES * 4;
        let mut pos = Vec::with_capacity(nv * 3);
        let mut uv = Vec::with_capacity(nv * 2);
        let mut color = Vec::with_capacity(nv * 4);
        let mut normal = Vec::with_capacity(nv * 3);
        let mut tangent = Vec::with_capacity(nv * 3);
        let mut weights = Vec::with_capacity(nv * 4);
        let mut indices = Vec::with_capacity(TILES * 6);

        for ty in 0..ROWS {
            for tx in 0..COLS {
                let a = tile_attrs(tx, ty);
                let x0 = (tx as i32 * TILE_W) as f32;
                let x1 = ((tx + 1) as i32 * TILE_W) as f32;
                let y0 = (ty as i32 * TILE_H) as f32;
                let y1 = ((ty + 1) as i32 * TILE_H) as f32;
                let base = ((ty * COLS + tx) * 4) as u16;
                for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                    pos.extend_from_slice(&[px / (W as f32 * 0.5) - 1.0, py / (H as f32 * 0.5) - 1.0, a.z]);
                    uv.extend_from_slice(&[px / W as f32, py / H as f32]);
                    color.extend_from_slice(&a.color);
                    normal.extend_from_slice(&a.normal);
                    tangent.extend_from_slice(&a.tangent);
                    weights.extend_from_slice(&a.weights);
                }
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
        UnpackedMesh { pos, uv, color, normal, tangent, weights, indices }
    })
}

pub fn mpix_per_pass() -> f64 {
    2.0 * (W * H) as f64 / 1e6
}

// ---- Exact CPU reference model (Pass 1 + RGB565 FBO quantization + Pass 2) ----

fn tile_vs_eval(a: &TileAttrs) -> ([f32; 3], [f32; 3]) {
    let b0 = normalize3([a.normal[0] + 0.2, a.normal[1] + 0.05, a.normal[2]]);
    let b1 = normalize3([a.tangent[0] + 0.05, a.tangent[1] + 0.2, a.tangent[2]]);
    let cr = cross3(b0, b1);
    let b2 = normalize3([cr[0], cr[1], cr[2] + 0.35]);
    // Column-major mat3 * a.weights.xyz
    let warped = [
        (b0[0] * a.weights[0] + b1[0] * a.weights[1] + b2[0] * a.weights[2]).abs(),
        (b0[1] * a.weights[0] + b1[1] * a.weights[1] + b2[1] * a.weights[2]).abs(),
        (b0[2] * a.weights[0] + b1[2] * a.weights[1] + b2[2] * a.weights[2]).abs(),
    ];
    let d = distance3(a.normal, a.tangent);
    let col = a.color.map(|v| v as f32 / 255.0);
    let shade = [
        clamp01(col[0] * 0.45 + clamp01(warped[0]) * 0.35 + col[3] * 0.10),
        clamp01(col[1] * 0.45 + clamp01(warped[1]) * 0.35 + a.weights[3] * 0.10),
        clamp01(col[2] * 0.45 + clamp01(warped[2]) * 0.35 + (d * 0.35).clamp(0.0, 0.20)),
    ];
    let meta = [a.z, clamp01(d * 0.5), a.weights[3]];
    (shade, meta)
}

fn pass1_color_at(px: i32, py: i32, shift: i32, vs_cache: &[([f32; 3], [f32; 3])], quant_565: bool) -> [f32; 3] {
    let tx = (px / TILE_W) as usize;
    let ty = (py / TILE_H) as usize;
    let (v_shade, v_meta) = vs_cache[ty * COLS + tx];
    let uv = [(px as f32 + 0.5) / W as f32, (py as f32 + 0.5) / H as f32];
    let s = TEX_SIZE as i32;
    let sx = (px + shift).rem_euclid(s) as usize;
    let sy = py.rem_euclid(s) as usize;
    let c565 = decode_565(tex565_words()[sy * TEX_SIZE as usize + sx]);
    let c4444 = decode_4444(
        tex4444_words()
            [((py + 19).rem_euclid(s) as usize) * TEX_SIZE as usize + (px + shift + 37).rem_euclid(s) as usize],
    );
    let c5551 = decode_5551(
        tex5551_words()
            [((py + 53).rem_euclid(s) as usize) * TEX_SIZE as usize + (px + shift + 73).rem_euclid(s) as usize],
    );
    let raw = [0, 1, 2].map(|c| c565[c] * 0.40 + c4444[c] * 0.35 + c5551[c] * 0.25);
    // Column-major cm: col0=(0.55,0.15,0.10), col1=(0.10,0.55,0.15), col2=(0.15,0.10,0.55)
    let mixed = [
        0.55 * raw[0] + 0.10 * raw[1] + 0.15 * raw[2],
        0.15 * raw[0] + 0.55 * raw[1] + 0.10 * raw[2],
        0.10 * raw[0] + 0.15 * raw[1] + 0.55 * raw[2],
    ];
    let dist_uv = distance2(uv, [0.5, 0.5]);
    let alpha_gate = c4444[3] * 0.60 + c5551[3] * 0.40;
    let mut fc_rgb = [0, 1, 2].map(|c| mix(mixed[c], v_shade[c], 0.35));
    let fc_a = clamp01(fc_rgb[0] * 0.45 + alpha_gate * 0.35 + dist_uv * 0.20);
    fc_rgb = [0, 1, 2].map(|c| clamp01(fc_rgb[c] * (0.70 + 0.30 * fc_a) + 0.08 * v_meta[c]));
    if quant_565 {
        quantize_rgb565(fc_rgb)
    } else {
        fc_rgb.map(|v| (v * 255.0).round() / 255.0)
    }
}

pub fn render_reference_frame(shift: i32, quant_565: bool) -> Vec<[u8; 3]> {
    let vs_cache: Vec<_> =
        (0..ROWS).flat_map(|ty| (0..COLS).map(move |tx| tile_vs_eval(&tile_attrs(tx, ty)))).collect();
    let mut pass1 = vec![[0.0f32; 3]; (W * H) as usize];
    for py in 0..H {
        for px in 0..W {
            pass1[(py * W + px) as usize] = pass1_color_at(px, py, shift, &vs_cache, quant_565);
        }
    }
    let mut out = vec![[0u8; 3]; (W * H) as usize];
    for py in 0..H {
        for px in 0..W {
            let a = pass1[(py * W + px) as usize];
            let qx = (px + 17) % W;
            let qy = (py + 11) % H;
            let b = pass1[(qy * W + qx) as usize];
            let uv = [(px as f32 + 0.5) / W as f32, (py as f32 + 0.5) / H as f32];
            let d = clamp01(distance2(uv, [0.25, 0.75]));
            let r0 = a[0] * 0.55 + b[0] * 0.25;
            let g0 = a[1] * 0.55 + b[1] * 0.25;
            let b0 = a[2] * 0.55 + b[2] * 0.25;
            let rgb = [clamp01(r0 + 0.06 * d + 0.08), clamp01(g0 + 0.05 * r0 + 0.06), clamp01(b0 + 0.07 * g0 + 0.09)];
            out[(py * W + px) as usize] = to_u8_rgb(rgb);
        }
    }
    out
}

pub fn reference_probe_frame() -> &'static [[u8; 3]] {
    static FRAME: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    FRAME.get_or_init(|| render_reference_frame(0, true))
}

pub fn verify(rgba: &[u8], chain_ok: bool, api: GraphicsApi) -> CheckSummary {
    let expected = reference_probe_frame();
    let tol = FullTestId::Packed16FboEs2.tolerance_for(api);
    verify_rgb_frame(tol, rgba, chain_ok, |x, y| expected[(y * W + x) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed16_textures_cover_full_channel_and_alpha_ranges() {
        let mut saw_a1_zero = false;
        let mut saw_a1_one = false;
        let mut saw_a4 = [false; 16];
        for &w in tex5551_words() {
            let c = decode_5551(w);
            if c[3] == 0.0 {
                saw_a1_zero = true;
            } else if c[3] == 1.0 {
                saw_a1_one = true;
            }
        }
        for &w in tex4444_words() {
            saw_a4[(w & 15) as usize] = true;
        }
        assert!(saw_a1_zero && saw_a1_one, "5551 must exercise both alpha=0 and alpha=1");
        assert!(saw_a4.iter().all(|&v| v), "4444 must cover all 16 alpha steps");
        assert_eq!(tex565_words().len(), (TEX_SIZE * TEX_SIZE) as usize);
        assert_eq!(words_as_bytes(tex565_words()).len(), (TEX_SIZE * TEX_SIZE * 2) as usize);
    }

    #[test]
    fn six_unpacked_streams_match_vertex_counts_and_affect_output() {
        let m = mesh();
        let nv = TILES * 4;
        assert_eq!(m.pos.len(), nv * 3);
        assert_eq!(m.uv.len(), nv * 2);
        assert_eq!(m.color.len(), nv * 4);
        assert_eq!(m.normal.len(), nv * 3);
        assert_eq!(m.tangent.len(), nv * 3);
        assert_eq!(m.weights.len(), nv * 4);
        assert_eq!(m.indices.len(), TILES * 6);

        // Zeroing any single attribute (z, color, normal, tangent, weights) must visibly alter tile VS output.
        let base = tile_attrs(5, 4);
        let (bs, bm) = tile_vs_eval(&base);
        let variants = [
            TileAttrs { z: 0.0, ..base },
            TileAttrs { color: [0; 4], ..base },
            TileAttrs { normal: [0.0; 3], ..base },
            TileAttrs { tangent: [0.0; 3], ..base },
            TileAttrs { weights: [0.0; 4], ..base },
        ];
        for (idx, v) in variants.iter().enumerate() {
            let (s, mm) = tile_vs_eval(v);
            let diff = (0..3).map(|c| (s[c] - bs[c]).abs().max((mm[c] - bm[c]).abs())).fold(0.0f32, f32::max);
            assert!(diff > 0.05, "attribute variant {idx} had negligible effect ({diff})");
        }
    }

    #[test]
    fn rgb565_and_rgba8_fallback_pass_while_corruption_fails() {
        let to_rgba = |pixels: &[[u8; 3]]| -> Vec<u8> {
            let mut out = Vec::with_capacity(pixels.len() * 4);
            for p in pixels {
                out.extend_from_slice(p);
                out.push(255);
            }
            out
        };
        let q565_rgba = to_rgba(reference_probe_frame());
        let rgba8_rgba = to_rgba(&render_reference_frame(0, false));
        let shifted_rgba = to_rgba(&render_reference_frame(3, true));

        for api in GraphicsApi::ALL {
            let ok565 = verify(&q565_rgba, true, api);
            assert_eq!((ok565.probes_passed, ok565.probes_total, ok565.max_delta), (307200, 307200, 0));

            let ok8 = verify(&rgba8_rgba, true, api);
            assert_eq!(
                ok8.probes_passed, 307200,
                "RGBA8 fallback delta={} exceeded tol {}",
                ok8.max_delta, ok8.tolerance
            );
            assert!(ok8.max_delta <= 4, "unexpectedly large 565-vs-8888 delta: {}", ok8.max_delta);

            let bad_shift = verify(&shifted_rgba, true, api);
            assert!(bad_shift.probes_passed < 200_000, "shift change must visibly move pixels");
        }

        // Swapping R and B channels (classic RGB565 BGR bug) must fail massively
        let mut swapped = q565_rgba.clone();
        for px in swapped.as_chunks_mut::<4>().0 {
            px.swap(0, 2);
        }
        let res = verify(&swapped, true, GraphicsApi::Gles2);
        assert!(res.probes_passed < 100_000 && res.max_delta > 30);
    }
}
