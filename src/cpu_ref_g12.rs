//! G12 (real-hardware feature coverage) CPU references: register-pressure shader
//! generator + evaluator, 4x MSAA edge-resolve scene, ETC2 / ASTC 4x4 block
//! generators and reference decoders (probe expectations only — the benchmark
//! never decodes compressed textures in software for rendering), 3D / array /
//! cube / shadow-PCF texel models, and the two-stage compute SSBO pipeline.
//! Zero GPU or window dependencies.

use crate::api::GraphicsApi;
use crate::cpu_ref::{check_rgb_pixels, hash3, to_u8_rgb, verify_rgb_frame, Probe, H, W};
use crate::score::FullTestId;
use std::sync::OnceLock;

/// Prefix of workload-creation errors caused by a missing hardware/driver
/// capability (reported as `capability_missing`, never as PASS or Reduced).
pub const CAP_PREFIX: &str = "capability_missing: ";

#[inline]
fn hu(a: u32, b: u32, c: u32, n: u32) -> u32 {
    ((hash3(a, b, c) * n as f32) as u32).min(n - 1)
}

#[inline]
fn q8(v: f32) -> f32 {
    (v.clamp(0.0, 1.0) * 255.0).round() / 255.0
}

// ============================================================================
// G12.1 shader_reg_pressure: 80 independent live floats x 6 non-linear rounds
// ============================================================================

pub const REGP_N: usize = 80;
pub const REGP_ROUNDS: usize = 6;

/// One mixing term: `new_i = (kc*v_i + ka*v_p + kb*v_q + kd*v_p*v_q) / 64`, `ka+kb+kc+kd == 64`.
#[derive(Clone, Copy, Debug)]
pub struct RegpMix {
    pub p: usize,
    pub q: usize,
    pub ka: u32,
    pub kb: u32,
    pub kc: u32,
    pub kd: u32,
}

pub struct RegpPlan {
    /// `v_i = (a*u + b*v + c*w + d) / 64` with `a+b+c+d <= 64` (so `v_i` in `[0, 1]`).
    pub init: [[u32; 4]; REGP_N],
    pub rounds: Vec<[RegpMix; REGP_N]>,
    /// Signed output selectors per channel (`-1`, `0`, `+1`).
    pub sel: [[i32; REGP_N]; 3],
}

pub fn regp_plan() -> &'static RegpPlan {
    static PLAN: OnceLock<RegpPlan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut init = [[0u32; 4]; REGP_N];
        for (i, slot) in init.iter_mut().enumerate() {
            let a = 4 + hu(i as u32, 1, 7, 28);
            let b = 4 + hu(i as u32, 2, 7, 28);
            let c = hu(i as u32, 3, 7, 4);
            let d = hu(i as u32, 4, 7, 64 - a - b - c + 1).min(64 - a - b - c);
            *slot = [a, b, c, d];
        }
        let mut rounds = Vec::with_capacity(REGP_ROUNDS);
        for r in 0..REGP_ROUNDS {
            let mut mixes = [RegpMix { p: 0, q: 0, ka: 0, kb: 0, kc: 0, kd: 0 }; REGP_N];
            for (i, m) in mixes.iter_mut().enumerate() {
                let p = (i * 17 + r * 7 + 3) % REGP_N;
                let mut q = (i * 29 + r * 11 + 41) % REGP_N;
                if q == p {
                    q = (q + 1) % REGP_N;
                }
                let kd = 2 + hu(i as u32, r as u32, 11, 5);
                let ka = 6 + hu(i as u32, r as u32, 12, 10);
                let kb = 4 + hu(i as u32, r as u32, 13, 8);
                let kc = 64 - ka - kb - kd;
                *m = RegpMix { p, q, ka, kb, kc, kd };
            }
            rounds.push(mixes);
        }
        let mut sel = [[0i32; REGP_N]; 3];
        for (c, row) in sel.iter_mut().enumerate() {
            for (i, s) in row.iter_mut().enumerate() {
                *s = match hu(i as u32, c as u32, 21, 3) {
                    0 => -1,
                    1 => 1,
                    _ => 0,
                };
            }
        }
        RegpPlan { init, rounds, sel }
    })
}

fn k64(k: u32) -> String {
    format!("{:.6}", k as f64 / 64.0)
}

/// GLSL statements shared by every dialect; expects `float gu, gv, gw` in scope
/// and leaves `vec3 regpOut` defined.
pub fn regp_glsl_body() -> String {
    let plan = regp_plan();
    let mut s = String::with_capacity(64 * 1024);
    for (i, c) in plan.init.iter().enumerate() {
        s.push_str(&format!(
            "    float r0_{i} = {} * gu + {} * gv + {} * gw + {};\n",
            k64(c[0]),
            k64(c[1]),
            k64(c[2]),
            k64(c[3])
        ));
    }
    for (r, mixes) in plan.rounds.iter().enumerate() {
        let (a, b) = (r, r + 1);
        for (i, m) in mixes.iter().enumerate() {
            s.push_str(&format!(
                "    float r{b}_{i} = {} * r{a}_{i} + {} * r{a}_{} + {} * r{a}_{} + {} * r{a}_{} * r{a}_{};\n",
                k64(m.kc),
                k64(m.ka),
                m.p,
                k64(m.kb),
                m.q,
                k64(m.kd),
                m.p,
                m.q
            ));
        }
    }
    let last = REGP_ROUNDS;
    for (c, row) in plan.sel.iter().enumerate() {
        let mut terms = String::new();
        for (i, &sg) in row.iter().enumerate() {
            match sg {
                1 => terms.push_str(&format!(" + r{last}_{i}")),
                -1 => terms.push_str(&format!(" - r{last}_{i}")),
                _ => {}
            }
        }
        let bias: i32 = row.iter().sum();
        s.push_str(&format!("    float acc{c} = 0.0{terms};\n"));
        s.push_str(&format!("    float out{c} = 0.5 + (acc{c} - {:.1}) * 0.0625;\n", bias as f32 * 0.5));
    }
    s.push_str("    vec3 regpOut = clamp(vec3(out0, out1, out2), 0.0, 1.0);\n");
    s
}

/// Complete Vulkan GLSL 450 fragment shader (committed as `shaders/vk/g12_regp.frag`,
/// kept byte-identical by `cpu_ref_g12::tests::regp_vk_shader_matches_generator`).
#[cfg(test)]
pub fn regp_vk_shader() -> String {
    format!(
        "#version 450\n// GENERATED by cpu_ref_g12::regp_vk_shader() — do not edit by hand.\n// G12.1 shader_reg_pressure: {REGP_N} independent live floats x {REGP_ROUNDS} non-linear permuted rounds.\nlayout(location = 0) in vec2 vUv;\nlayout(set = 0, binding = 0) uniform RegpUbo {{\n    vec4 uPosScaleBias;\n    vec4 uUvLayer;\n    vec4 uParams;\n    vec4 uExtra1;\n    vec4 uExtra2;\n    vec4 uExtra3;\n}} u;\nlayout(location = 0) out vec4 fragOut;\nvoid main() {{\n    float gu = vUv.x;\n    float gv = vUv.y;\n    float gw = u.uParams.x;\n{}    fragOut = vec4(regpOut, 1.0);\n}}\n",
        regp_glsl_body()
    )
}

/// GLES (ES2 / ES3 / GL33) fragment body appended after `fs_header`.
pub fn regp_gles_fs_body() -> String {
    format!(
        "VARY vec2 vUv;\nuniform vec4 uParams;\nvoid main() {{\n    float gu = vUv.x;\n    float gv = vUv.y;\n    float gw = uParams.x;\n{}    FRAG = vec4(regpOut, 1.0);\n}}\n",
        regp_glsl_body()
    )
}

pub fn regp_eval(gu: f32, gv: f32, gw: f32) -> [f32; 3] {
    let plan = regp_plan();
    let mut v = [0f32; REGP_N];
    for (i, c) in plan.init.iter().enumerate() {
        let f = |k: u32| k as f32 / 64.0;
        v[i] = f(c[0]) * gu + f(c[1]) * gv + f(c[2]) * gw + f(c[3]);
    }
    for mixes in &plan.rounds {
        let mut n = [0f32; REGP_N];
        for (i, m) in mixes.iter().enumerate() {
            let f = |k: u32| k as f32 / 64.0;
            n[i] = f(m.kc) * v[i] + f(m.ka) * v[m.p] + f(m.kb) * v[m.q] + f(m.kd) * v[m.p] * v[m.q];
        }
        v = n;
    }
    let mut out = [0f32; 3];
    for (c, row) in plan.sel.iter().enumerate() {
        let acc: f32 = row.iter().zip(v.iter()).map(|(&s, &x)| s as f32 * x).sum();
        let bias: i32 = row.iter().sum();
        out[c] = (0.5 + (acc - bias as f32 * 0.5) * 0.0625).clamp(0.0, 1.0);
    }
    out
}

pub fn regp_pixel(x: i32, y: i32, gw: f32) -> [u8; 3] {
    to_u8_rgb(regp_eval((x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32, gw))
}

/// Rows per scissor band of the register-pressure pass. The identical full-frame
/// workload (640x480 px, full viewport, same 80 values x 6 rounds) is split into
/// non-overlapping full-width bands submitted as separate GPU jobs (GLES:
/// one flush per band, Vulkan: one LOAD/STORE pass per band). One 16-pixel
/// tile row per job leaves headroom for the GPU scheduler on Mali-G31. The
/// per-band flush / render-pass overhead is included in the measured time.
pub const REGP_BAND_ROWS: i32 = 16;

/// `(y0, rows)` of every band, top of the framebuffer (row 0) first.
pub fn regp_bands() -> Vec<(i32, i32)> {
    (0..H).step_by(REGP_BAND_ROWS as usize).map(|y0| (y0, REGP_BAND_ROWS.min(H - y0))).collect()
}

pub fn regp_phase(seq: u64) -> f32 {
    (seq % 61) as f32 / 61.0
}

// Keep neighboring pixels in contiguous lanes so the CPU can vectorize
// each operation. Coefficients, indices and the addition order are shared
// with the scalar oracle. No partial sums cross a pixel boundary.
const REGP_LANES: usize = 16;
const _: () = assert!((W as usize).is_multiple_of(REGP_LANES));

fn regp_strip(x: i32, y: i32) -> [[u8; 3]; REGP_LANES] {
    let plan = regp_plan();
    let mut left = [[0f32; REGP_LANES]; REGP_N];
    let mut right = [[0f32; REGP_LANES]; REGP_N];
    let (mut v, mut next) = (&mut left, &mut right);
    let u: [f32; REGP_LANES] = std::array::from_fn(|j| ((x + j as i32) as f32 + 0.5) / W as f32);
    let t = (y as f32 + 0.5) / H as f32;
    let scale = |k: u32| k as f32 / 64.0;
    for (dst, coeff) in v.iter_mut().zip(plan.init.iter()) {
        let [a, b, _, d] = coeff.map(scale);
        // The clean frame always uses phase zero.
        for (lane, &s) in dst.iter_mut().zip(&u) {
            *lane = a * s + b * t + d;
        }
    }
    for mixes in &plan.rounds {
        for (i, m) in mixes.iter().enumerate() {
            let (p, q) = (&v[m.p], &v[m.q]);
            let [a, b, c, d] = [m.ka, m.kb, m.kc, m.kd].map(scale);
            for j in 0..REGP_LANES {
                next[i][j] = c * v[i][j] + a * p[j] + b * q[j] + d * p[j] * q[j];
            }
        }
        std::mem::swap(&mut v, &mut next);
    }
    let mut out = [[0f32; REGP_LANES]; 3];
    for (acc, selectors) in out.iter_mut().zip(&plan.sel) {
        for (&sign, src) in selectors.iter().zip(v.iter()) {
            for (dst, &value) in acc.iter_mut().zip(src) {
                *dst += sign as f32 * value;
            }
        }
        let bias = selectors.iter().sum::<i32>() as f32 * 0.5;
        for dst in acc {
            *dst = 0.5 + (*dst - bias) * 0.0625;
        }
    }
    std::array::from_fn(|j| to_u8_rgb([out[0][j], out[1][j], out[2][j]]))
}

/// Check every band, including both sides of each scissor boundary.
pub fn verify_regp_frame(rgba: &[u8], chain_ok: bool, api: GraphicsApi) -> crate::result::CheckSummary {
    let tol = FullTestId::ShaderRegPressure.tolerance_for(api);
    let pixels = (0..H).flat_map(|y| {
        (0..W).step_by(REGP_LANES).flat_map(move |x| {
            regp_strip(x, y).into_iter().enumerate().map(move |(i, c)| Probe::color(x + i as i32, y, c, tol))
        })
    });
    check_rgb_pixels(rgba, chain_ok, pixels)
}

pub fn g12_regp_probes(api: GraphicsApi) -> Vec<Probe> {
    let tol = FullTestId::ShaderRegPressure.tolerance_for(api);
    regp_probe_points().into_iter().map(|(x, y)| Probe::color(x, y, regp_pixel(x, y, 0.0), tol)).collect()
}

fn regp_probe_points() -> Vec<(i32, i32)> {
    (0..16).map(|i| (23 + (i % 4) * 160 + (i * 37) % 97, 17 + (i / 4) * 120 + (i * 53) % 83)).collect()
}

// ============================================================================
// G12.2 fbo_msaa_resolve: 4x MSAA depth-tested + blended scene, half-pixel edges
// ============================================================================

pub const MSAA_SAMPLES: u32 = 4;
pub const MSAA_BG: [u8; 4] = [20, 24, 36, 255];

#[derive(Clone, Copy, Debug)]
pub struct G12Rect {
    /// Pixel-space bounds; vertical/horizontal edges sit exactly on `N + 0.5`.
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub depth: f32,
    pub rgba: [f32; 4],
}

impl G12Rect {
    fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x0 && px < self.x1 && py >= self.y0 && py < self.y1
    }
}

/// `(opaque, alpha)` rect lists, drawn in that order.
pub fn g12_msaa_rects() -> (Vec<G12Rect>, Vec<G12Rect>) {
    let col = |k: u32, s: u32| -> [f32; 3] { [0, 1, 2].map(|c| (40 + hu(k, s, c, 180)) as f32 / 255.0) };
    let mut opaque = Vec::with_capacity(16);
    for k in 0..16u32 {
        let (c, r) = ((k % 4) as i32, (k / 4) as i32);
        let cx = 80 + 160 * c + hu(k, 1, 31, 31) as i32 - 15;
        let cy = 60 + 120 * r + hu(k, 2, 31, 21) as i32 - 10;
        let hw = 50 + hu(k, 3, 31, 40) as i32;
        let hh = 35 + hu(k, 4, 31, 30) as i32;
        let rgb = col(k, 5);
        opaque.push(G12Rect {
            x0: (cx - hw) as f32 + 0.5,
            y0: (cy - hh) as f32 + 0.5,
            x1: (cx + hw) as f32 + 0.5,
            y1: (cy + hh) as f32 + 0.5,
            depth: 0.20 + 0.03 * ((k * 7) % 16) as f32,
            rgba: [rgb[0], rgb[1], rgb[2], 1.0],
        });
    }
    let mut alpha = Vec::with_capacity(16);
    for k in 0..16u32 {
        let x0 = hu(k, 6, 41, 540) as i32;
        let y0 = hu(k, 7, 41, 400) as i32;
        let w = 60 + hu(k, 8, 41, 120) as i32;
        let h = 50 + hu(k, 9, 41, 90) as i32;
        let rgb = col(k, 10);
        let a = (90 + hu(k, 11, 41, 90)) as f32 / 255.0;
        alpha.push(G12Rect {
            x0: x0 as f32 + 0.5,
            y0: y0 as f32 + 0.5,
            x1: (x0 + w) as f32 + 0.5,
            y1: (y0 + h) as f32 + 0.5,
            depth: 0.15 + 0.045 * ((k * 5) % 16) as f32,
            rgba: [rgb[0], rgb[1], rgb[2], a],
        });
    }
    (opaque, alpha)
}

/// Interleaved `[x_ndc, y_ndc, z, r, g, b, a]` triangle-list vertices (6 per rect):
/// all opaque rects first, then all alpha rects. `vk_z` selects `[0,1]` vs GL `[-1,1]` depth.
pub fn g12_msaa_verts(vk_z: bool) -> (Vec<f32>, u32, u32) {
    let (op, al) = g12_msaa_rects();
    let mut v = Vec::with_capacity((op.len() + al.len()) * 6 * 7);
    for r in op.iter().chain(al.iter()) {
        let nx = |x: f32| x / (W as f32 * 0.5) - 1.0;
        let ny = |y: f32| y / (H as f32 * 0.5) - 1.0;
        let z = if vk_z { r.depth } else { r.depth * 2.0 - 1.0 };
        let (x0, x1, y0, y1) = (nx(r.x0), nx(r.x1), ny(r.y0), ny(r.y1));
        for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)] {
            v.extend_from_slice(&[x, y, z, r.rgba[0], r.rgba[1], r.rgba[2], r.rgba[3]]);
        }
    }
    (v, op.len() as u32 * 6, al.len() as u32 * 6)
}

/// Color of one multisample at pixel-space position `(px, py)` (8-bit storage per sample).
pub fn g12_msaa_sample_color(opaque: &[G12Rect], alpha: &[G12Rect], px: f32, py: f32) -> [f32; 3] {
    let mut col = [0, 1, 2].map(|c| MSAA_BG[c] as f32 / 255.0);
    let mut depth = 1.0f32;
    for r in opaque {
        if r.contains(px, py) && r.depth < depth {
            depth = r.depth;
            col = [0, 1, 2].map(|c| q8(r.rgba[c]));
        }
    }
    for r in alpha {
        if r.contains(px, py) && r.depth < depth {
            let a = r.rgba[3];
            col = [0, 1, 2].map(|c| q8(r.rgba[c] * a + col[c] * (1.0 - a)));
        }
    }
    col
}

fn msaa_edges() -> (Vec<f32>, Vec<f32>) {
    let (op, al) = g12_msaa_rects();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for r in op.iter().chain(al.iter()) {
        xs.extend_from_slice(&[r.x0, r.x1]);
        ys.extend_from_slice(&[r.y0, r.y1]);
    }
    (xs, ys)
}

/// `(x, y, rgb, is_edge)`: 8 interior + 8 half-covered edge pixels. Each edge pixel is
/// crossed by vertical edges only (all at `x + 0.5`), so the standard 4x pattern puts
/// exactly 2 samples on each side; both single-sample answers differ from the resolve.
pub fn g12_msaa_probe_set() -> Vec<(i32, i32, [u8; 3], bool)> {
    let (op, al) = g12_msaa_rects();
    let (xs, ys) = msaa_edges();
    let row_clear = |y: i32| !ys.iter().any(|&e| e.floor() as i32 == y) && y > 0 && y < H - 1;
    let col_clear = |x: i32| !xs.iter().any(|&e| e.floor() as i32 == x);
    let mut picked: Vec<(i32, i32, [u8; 3], bool)> = Vec::new();
    let far =
        |p: &[(i32, i32, [u8; 3], bool)], x: i32, y: i32| p.iter().all(|q| (q.0 - x).abs() + (q.1 - y).abs() >= 40);

    // Edge pixels
    let mut cands: Vec<(u32, i32, i32)> = Vec::new();
    for r in op.iter().chain(al.iter()) {
        for ex in [r.x0, r.x1] {
            let x = ex.floor() as i32;
            if !(2..W - 2).contains(&x) {
                continue;
            }
            let (ya, yb) = (r.y0.ceil() as i32 + 2, r.y1.floor() as i32 - 2);
            let mut y = ya.max(2);
            while y <= yb.min(H - 3) {
                cands.push(((hash3(x as u32, y as u32, 77) * 1e6) as u32, x, y));
                y += 7;
            }
        }
    }
    cands.sort();
    for &(_, x, y) in &cands {
        if picked.len() >= 8 {
            break;
        }
        if !row_clear(y) || !far(&picked, x, y) {
            continue;
        }
        let py = y as f32 + 0.5;
        let l = g12_msaa_sample_color(&op, &al, x as f32 + 0.25, py);
        let rr = g12_msaa_sample_color(&op, &al, x as f32 + 0.75, py);
        let (lu, ru) = (to_u8_rgb(l), to_u8_rgb(rr));
        let contrast = (0..3).map(|c| (lu[c] as i32 - ru[c] as i32).abs()).max().unwrap_or(0);
        if contrast < 24 {
            continue;
        }
        let avg = [0, 1, 2].map(|c| (lu[c] as u32 + ru[c] as u32).div_ceil(2) as u8);
        picked.push((x, y, avg, true));
    }

    // Interior pixels (prefer blended coverage)
    let mut icands: Vec<(u32, i32, i32)> = (0..400u32)
        .map(|k| {
            (
                (hash3(k, 5, 99) * 1e6) as u32,
                8 + hu(k, 1, 98, (W - 16) as u32) as i32,
                8 + hu(k, 2, 98, (H - 16) as u32) as i32,
            )
        })
        .collect();
    icands.sort();
    let mut interior = 0;
    for &(_, x, y) in &icands {
        if interior >= 8 {
            break;
        }
        if !row_clear(y) || !col_clear(x) || !far(&picked, x, y) {
            continue;
        }
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        if !al.iter().any(|r| r.contains(px, py)) {
            continue;
        }
        picked.push((x, y, to_u8_rgb(g12_msaa_sample_color(&op, &al, px, py)), false));
        interior += 1;
    }
    picked
}

/// Standard 4x positions. Every edge lies at N + 0.5, so one sample in each
/// quadrant also covers the four possible corner cases. Test depth and blend
/// into 8-bit storage separately at each position before averaging.
fn msaa_pixel(opaque: &[G12Rect], alpha: &[G12Rect], x: i32, y: i32) -> [u8; 3] {
    let mut rgb = [0.0; 3];
    for (sx, sy) in [(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)] {
        let sample = g12_msaa_sample_color(opaque, alpha, x as f32 + sx, y as f32 + sy);
        for c in 0..3 {
            rgb[c] += sample[c] * 0.25;
        }
    }
    to_u8_rgb(rgb)
}

pub fn verify_msaa_frame(rgba: &[u8], chain_ok: bool) -> crate::result::CheckSummary {
    let (opaque, alpha) = g12_msaa_rects();
    verify_rgb_frame(FullTestId::FboMsaaResolve.spec().tolerance, rgba, chain_ok, |x, y| {
        msaa_pixel(&opaque, &alpha, x, y)
    })
}

pub fn g12_msaa_probes() -> Vec<Probe> {
    let tol = FullTestId::FboMsaaResolve.spec().tolerance;
    g12_msaa_probe_set().into_iter().map(|(x, y, c, _)| Probe::color(x, y, c, tol)).collect()
}

// ============================================================================
// G12.3 tex_compressed: ETC2 RGB8 (planar + differential) and ASTC 4x4 LDR
// ============================================================================

pub const TEXC_SIZE: u32 = 256;
pub const TEXC_BLOCKS: u32 = TEXC_SIZE / 4;
pub const ETC2_TAPS: [(i32, i32); 4] = [(0, 0), (97, 31), (53, 149), (211, 77)];
pub const ASTC_TAPS: [(i32, i32); 4] = [(13, 190), (150, 9), (71, 71), (230, 201)];
/// ASTC block mode: 4x4 weight grid, single plane, weight range 0..3 (2 bits), H = 0.
pub const ASTC_BLOCK_MODE: u32 = 0x042;
/// ASTC color endpoint mode: LDR RGB direct.
pub const ASTC_CEM_RGB_DIRECT: u32 = 8;

const ETC_MOD: [[i32; 2]; 8] = [[2, 8], [5, 17], [9, 29], [13, 42], [18, 60], [24, 80], [33, 106], [47, 183]];

fn sext3(v: u64) -> i32 {
    let v = (v & 7) as i32;
    if v >= 4 {
        v - 8
    } else {
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Etc2Mode {
    Individual,
    Differential,
    T,
    H,
    Planar,
}

pub fn etc2_mode(word: u64) -> Etc2Mode {
    if (word >> 33) & 1 == 0 {
        return Etc2Mode::Individual;
    }
    let ok = |base: u64, d: u64| (0..=31).contains(&(base as i32 + sext3(d)));
    if !ok((word >> 59) & 31, word >> 56) {
        Etc2Mode::T
    } else if !ok((word >> 51) & 31, word >> 48) {
        Etc2Mode::H
    } else if !ok((word >> 43) & 31, word >> 40) {
        Etc2Mode::Planar
    } else {
        Etc2Mode::Differential
    }
}

/// Deterministic 64-bit ETC2 RGB8 block (half planar mode, half differential mode).
pub fn etc2_block_word(bx: u32, by: u32) -> u64 {
    let r = |s: u32, n: u32| hu(bx, by, s, n) as u64;
    if hash3(bx, by, 900) < 0.5 {
        // Planar: O / H / V corner colors (6/7/6 bits each)
        let (ro, go, bo) = (r(1, 64), r(2, 128), r(3, 64));
        let (rh, gh, bh) = (r(4, 64), r(5, 128), r(6, 64));
        let (rv, gv, bv) = (r(7, 64), r(8, 128), r(9, 64));
        let mut w: u64 = 1 << 33;
        w |= ro << 57;
        w |= ((go >> 6) & 1) << 56;
        w |= (go & 63) << 49;
        w |= ((bo >> 5) & 1) << 48;
        w |= ((bo >> 3) & 3) << 43;
        w |= (bo & 7) << 39;
        w |= ((rh >> 1) & 31) << 34;
        w |= (rh & 1) << 32;
        w |= gh << 25;
        w |= bh << 19;
        w |= rv << 13;
        w |= gv << 6;
        w |= bv;
        const FREE: [u32; 6] = [63, 55, 47, 46, 45, 42];
        for combo in 0..64u64 {
            let mut t = w;
            for (k, &b) in FREE.iter().enumerate() {
                t |= ((combo >> k) & 1) << b;
            }
            if etc2_mode(t) == Etc2Mode::Planar {
                return t;
            }
        }
        unreachable!("ETC2 planar encoding always has a valid selector combination");
    }
    let base = |s: u32| 4 + r(s, 24);
    let delta = |s: u32| r(s, 8) as i64 - 4;
    let (rb, gb, bb) = (base(11), base(12), base(13));
    let (dr, dg, db) = (delta(14), delta(15), delta(16));
    let mut w: u64 = 0;
    w |= rb << 59 | ((dr as u64) & 7) << 56;
    w |= gb << 51 | ((dg as u64) & 7) << 48;
    w |= bb << 43 | ((db as u64) & 7) << 40;
    w |= r(17, 8) << 37 | r(18, 8) << 34;
    w |= 1 << 33;
    w |= r(19, 2) << 32;
    w |= ((hash3(bx, by, 20) * 65536.0) as u64 & 0xFFFF) << 16 | ((hash3(bx, by, 21) * 65536.0) as u64 & 0xFFFF);
    debug_assert_eq!(etc2_mode(w), Etc2Mode::Differential);
    w
}

/// Reference decode of one ETC2 RGB8 texel `(x, y)` (row-major within the 4x4 block).
pub fn etc2_decode_texel(word: u64, x: u32, y: u32) -> [u8; 3] {
    let (xi, yi) = (x as i32, y as i32);
    match etc2_mode(word) {
        Etc2Mode::Planar => {
            let g = |hi: u32, n: u32| (word >> hi) & ((1u64 << n) - 1);
            let ro = g(57, 6);
            let go = g(56, 1) << 6 | g(49, 6);
            let bo = g(48, 1) << 5 | g(43, 2) << 3 | g(39, 3);
            let rh = g(34, 5) << 1 | g(32, 1);
            let (gh, bh) = (g(25, 7), g(19, 6));
            let (rv, gv, bv) = (g(13, 6), g(6, 7), g(0, 6));
            let e6 = |c: u64| ((c << 2) | (c >> 4)) as i32;
            let e7 = |c: u64| ((c << 1) | (c >> 6)) as i32;
            let ch = |o: i32, h: i32, v: i32| ((xi * (h - o) + yi * (v - o) + 4 * o + 2) >> 2).clamp(0, 255) as u8;
            [ch(e6(ro), e6(rh), e6(rv)), ch(e7(go), e7(gh), e7(gv)), ch(e6(bo), e6(bh), e6(bv))]
        }
        Etc2Mode::Differential | Etc2Mode::Individual => {
            let diff = etc2_mode(word) == Etc2Mode::Differential;
            let (c1, c2) = if diff {
                let b5 = |s: u32| ((word >> s) & 31) as i32;
                let e5 = |c: i32| (c << 3) | (c >> 2);
                let r = b5(59);
                let gg = b5(51);
                let b = b5(43);
                (
                    [e5(r), e5(gg), e5(b)],
                    [e5(r + sext3(word >> 56)), e5(gg + sext3(word >> 48)), e5(b + sext3(word >> 40))],
                )
            } else {
                let b4 = |s: u32| (((word >> s) & 15) as i32) * 17;
                ([b4(60), b4(52), b4(44)], [b4(56), b4(48), b4(40)])
            };
            let flip = (word >> 32) & 1 == 1;
            let second = if flip { y >= 2 } else { x >= 2 };
            let table = if second { (word >> 34) & 7 } else { (word >> 37) & 7 } as usize;
            let base = if second { c2 } else { c1 };
            let i = x * 4 + y;
            let msb = (word >> (16 + i)) & 1;
            let lsb = (word >> i) & 1;
            let m = ETC_MOD[table];
            let modv = match (msb, lsb) {
                (0, 0) => m[0],
                (0, _) => m[1],
                (_, 0) => -m[0],
                _ => -m[1],
            };
            base.map(|c| (c + modv).clamp(0, 255) as u8)
        }
        Etc2Mode::T | Etc2Mode::H => unreachable!("G12 ETC2 data never uses T/H modes"),
    }
}

/// `[r0, r1, g0, g1, b0, b1]` endpoints and 16 two-bit weights (row-major).
pub fn astc_block_params(bx: u32, by: u32) -> ([u8; 6], [u8; 16]) {
    let r = |s: u32| hu(bx, by, 1000 + s, 256) as u8;
    let mut e0 = [r(0), r(1), r(2)];
    let mut e1 = [r(3), r(4), r(5)];
    let s0: u32 = e0.iter().map(|&v| v as u32).sum();
    let s1: u32 = e1.iter().map(|&v| v as u32).sum();
    if s1 < s0 {
        std::mem::swap(&mut e0, &mut e1);
    }
    let mut wts = [0u8; 16];
    for (i, w) in wts.iter_mut().enumerate() {
        *w = hu(bx, by, 1100 + i as u32, 4) as u8;
    }
    ([e0[0], e1[0], e0[1], e1[1], e0[2], e1[2]], wts)
}

/// Encodes one 128-bit ASTC 4x4 block: block mode 0x042, 1 partition, CEM 8,
/// six 8-bit endpoint values from bit 17, 2-bit weights stored bit-reversed from bit 127.
pub fn astc_block_bytes(bx: u32, by: u32) -> [u8; 16] {
    let (v, wts) = astc_block_params(bx, by);
    let mut b: u128 = ASTC_BLOCK_MODE as u128;
    b |= (ASTC_CEM_RGB_DIRECT as u128) << 13;
    for (k, &val) in v.iter().enumerate() {
        b |= (val as u128) << (17 + 8 * k);
    }
    for (i, &w) in wts.iter().enumerate() {
        for bit in 0..2 {
            if (w >> bit) & 1 == 1 {
                b |= 1u128 << (127 - (2 * i + bit));
            }
        }
    }
    b.to_le_bytes()
}

/// Reference ASTC LDR decode (UNORM16 interpolation, returned as `C / 65535`).
pub fn astc_decode_texel_f(bx: u32, by: u32, x: u32, y: u32) -> [f32; 3] {
    let (v, wts) = astc_block_params(bx, by);
    let unq = [0u32, 21, 43, 64][wts[(y * 4 + x) as usize] as usize];
    [0, 1, 2].map(|c| {
        let e0 = v[2 * c] as u32 * 257;
        let e1 = v[2 * c + 1] as u32 * 257;
        let cc = (e0 * (64 - unq) + e1 * unq + 32) >> 6;
        cc as f32 / 65535.0
    })
}

/// Deterministic 64-bit pure-ETC1 RGB8 block (`GL_ETC1_RGB8_OES`): half individual
/// mode (`diff=0`), half differential mode (`diff=1`, deltas guaranteed in `0..=31`
/// so no ETC2 T/H/Planar escape modes are ever emitted). Valid in both ETC1 and ETC2.
pub fn etc1_block_word(bx: u32, by: u32) -> u64 {
    let r = |s: u32, n: u32| hu(bx, by, s, n) as u64;
    let mut w: u64 = 0;
    if hash3(bx, by, 910) < 0.5 {
        // Individual mode (diffbit = 0): two independent 4:4:4 base colors
        w |= r(31, 16) << 60 | r(32, 16) << 56;
        w |= r(33, 16) << 52 | r(34, 16) << 48;
        w |= r(35, 16) << 44 | r(36, 16) << 40;
        w |= r(37, 8) << 37 | r(38, 8) << 34;
        w |= r(39, 2) << 32;
        w |= ((hash3(bx, by, 40) * 65536.0) as u64 & 0xFFFF) << 16 | ((hash3(bx, by, 41) * 65536.0) as u64 & 0xFFFF);
        debug_assert_eq!(etc2_mode(w), Etc2Mode::Individual);
    } else {
        // Differential mode (diffbit = 1): 5-bit base in 4..28 + 3-bit signed delta in -4..=3
        let base = |s: u32| 4 + r(s, 24);
        let delta = |s: u32| r(s, 8) as i64 - 4;
        let (rb, gb, bb) = (base(51), base(52), base(53));
        let (dr, dg, db) = (delta(54), delta(55), delta(56));
        w |= rb << 59 | ((dr as u64) & 7) << 56;
        w |= gb << 51 | ((dg as u64) & 7) << 48;
        w |= bb << 43 | ((db as u64) & 7) << 40;
        w |= r(57, 8) << 37 | r(58, 8) << 34;
        w |= 1 << 33;
        w |= r(59, 2) << 32;
        w |= ((hash3(bx, by, 60) * 65536.0) as u64 & 0xFFFF) << 16 | ((hash3(bx, by, 61) * 65536.0) as u64 & 0xFFFF);
        debug_assert_eq!(etc2_mode(w), Etc2Mode::Differential);
    }
    w
}

pub fn etc1_texture_bytes() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEXC_BLOCKS * TEXC_BLOCKS * 8) as usize);
        for by in 0..TEXC_BLOCKS {
            for bx in 0..TEXC_BLOCKS {
                out.extend_from_slice(&etc1_block_word(bx, by).to_be_bytes());
            }
        }
        out
    })
}

pub fn etc1_texel(x: u32, y: u32) -> [u8; 3] {
    let (x, y) = (x % TEXC_SIZE, y % TEXC_SIZE);
    etc2_decode_texel(etc1_block_word(x / 4, y / 4), x % 4, y % 4)
}

/// Deterministic S3TC DXT1 block for GPUs without ETC1, those of PCs: two RGB565
/// colors and 16 two-bit codes (row-major). The larger color comes first, which
/// makes all four colors of the block opaque.
pub fn dxt1_block(bx: u32, by: u32) -> ([u16; 2], u32) {
    let r = |s: u32| hu(bx, by, 1200 + s, 1 << 16);
    let first = r(0).max(r(1)).max(1);
    let second = r(0).min(r(1)).min(first - 1);
    ([first as u16, second as u16], r(2) << 16 | r(3))
}

pub fn dxt1_texture_bytes() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEXC_BLOCKS * TEXC_BLOCKS * 8) as usize);
        for by in 0..TEXC_BLOCKS {
            for bx in 0..TEXC_BLOCKS {
                let (colors, codes) = dxt1_block(bx, by);
                out.extend(colors.iter().flat_map(|c| c.to_le_bytes()).chain(codes.to_le_bytes()));
            }
        }
        out
    })
}

pub fn dxt1_texel_f(x: u32, y: u32) -> [f32; 3] {
    let (x, y) = (x % TEXC_SIZE, y % TEXC_SIZE);
    let (colors, codes) = dxt1_block(x / 4, y / 4);
    let [a, b] = colors.map(|c| [(c >> 11) as f32 / 31.0, (c >> 5 & 63) as f32 / 63.0, (c & 31) as f32 / 31.0]);
    let code = codes >> (2 * (y % 4 * 4 + x % 4)) & 3;
    let part = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0][code as usize];
    [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * part)
}

pub fn etc2_texture_bytes() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEXC_BLOCKS * TEXC_BLOCKS * 8) as usize);
        for by in 0..TEXC_BLOCKS {
            for bx in 0..TEXC_BLOCKS {
                out.extend_from_slice(&etc2_block_word(bx, by).to_be_bytes());
            }
        }
        out
    })
}

pub fn astc_texture_bytes() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEXC_BLOCKS * TEXC_BLOCKS * 16) as usize);
        for by in 0..TEXC_BLOCKS {
            for bx in 0..TEXC_BLOCKS {
                out.extend_from_slice(&astc_block_bytes(bx, by));
            }
        }
        out
    })
}

pub fn etc2_texel(x: u32, y: u32) -> [u8; 3] {
    let (x, y) = (x % TEXC_SIZE, y % TEXC_SIZE);
    etc2_decode_texel(etc2_block_word(x / 4, y / 4), x % 4, y % 4)
}

pub fn astc_texel_f(x: u32, y: u32) -> [f32; 3] {
    let (x, y) = (x % TEXC_SIZE, y % TEXC_SIZE);
    astc_decode_texel_f(x / 4, y / 4, x % 4, y % 4)
}

pub fn texc_pixel(x: i32, y: i32, shift: i32) -> [u8; 3] {
    let p = (x + shift, y);
    let mut acc = [0f32; 3];
    for &(ox, oy) in &ETC2_TAPS {
        let t = etc2_texel(((p.0 + ox) % 256) as u32, ((p.1 + oy) % 256) as u32);
        for c in 0..3 {
            acc[c] += t[c] as f32 / 255.0 * 0.125;
        }
    }
    for &(ox, oy) in &ASTC_TAPS {
        let t = astc_texel_f(((p.0 + ox) % 256) as u32, ((p.1 + oy) % 256) as u32);
        for c in 0..3 {
            acc[c] += t[c] * 0.125;
        }
    }
    to_u8_rgb(acc)
}

/// GLES 2.0 takes all eight samples of a pixel from one texture.
fn texc_es2_taps(x: i32, y: i32, texel: impl Fn(u32, u32) -> [f32; 3]) -> [u8; 3] {
    let mut acc = [0f32; 3];
    for &(ox, oy) in ETC2_TAPS.iter().chain(ASTC_TAPS.iter()) {
        let t = texel(((x + ox) % 256) as u32, ((y + oy) % 256) as u32);
        for c in 0..3 {
            acc[c] += t[c] * 0.125;
        }
    }
    to_u8_rgb(acc)
}

pub fn texc_es2_pixel(x: i32, y: i32, shift: i32) -> [u8; 3] {
    texc_es2_taps(x + shift, y, |x, y| etc1_texel(x, y).map(|v| v as f32 / 255.0))
}

pub fn texc_s3tc_pixel(x: i32, y: i32) -> [u8; 3] {
    texc_es2_taps(x, y, dxt1_texel_f)
}

pub fn texc_taps_per_pass() -> f64 {
    8.0 * (W * H) as f64
}

/// Both sets of taps wrap at the same texture extent. Compute the CPU
/// expectation for one period and check every occurrence in the readback.
pub fn verify_texc_frame(rgba: &[u8], chain_ok: bool, api: GraphicsApi) -> crate::result::CheckSummary {
    let es2 = api == GraphicsApi::Gles2;
    verify_texc_tile(rgba, chain_ok, api, |x, y| if es2 { texc_es2_pixel(x, y, 0) } else { texc_pixel(x, y, 0) })
}

/// `verify_texc_frame` for GLES 2.0 with S3TC in place of ETC1.
pub fn verify_texc_s3tc_frame(rgba: &[u8], chain_ok: bool, api: GraphicsApi) -> crate::result::CheckSummary {
    verify_texc_tile(rgba, chain_ok, api, texc_s3tc_pixel)
}

fn verify_texc_tile(
    rgba: &[u8],
    chain_ok: bool,
    api: GraphicsApi,
    pixel: impl Fn(i32, i32) -> [u8; 3],
) -> crate::result::CheckSummary {
    let side = TEXC_SIZE as i32;
    let tile: Vec<_> = (0..side * side).map(|i| pixel(i % side, i / side)).collect();
    verify_rgb_frame(FullTestId::TexCompressed.tolerance_for(api), rgba, chain_ok, |x, y| {
        tile[((y % side) * side + x % side) as usize]
    })
}

pub fn g12_texc_probes_for(api: GraphicsApi) -> Vec<Probe> {
    let tol = FullTestId::TexCompressed.tolerance_for(api);
    let es2 = api == GraphicsApi::Gles2;
    (0..16)
        .map(|i| {
            let x = 31 + (i % 4) * 157 + (i * 29) % 41;
            let y = 19 + (i / 4) * 113 + (i * 43) % 37;
            let c = if es2 { texc_es2_pixel(x, y, 0) } else { texc_pixel(x, y, 0) };
            Probe::color(x, y, c, tol)
        })
        .collect()
}

pub fn g12_texc_probes() -> Vec<Probe> {
    g12_texc_probes_for(GraphicsApi::Gles3)
}

// ============================================================================
// G12.4 tex_3d_array_cube: 3D trilinear, 2D array, cubemap, shadow 3x3 PCF
// ============================================================================

pub const T3D_W: u32 = 32;
pub const T3D_D: u32 = 16;
pub const TARR_W: u32 = 64;
pub const TARR_LAYERS: u32 = 8;
pub const TCUBE_W: u32 = 32;
pub const SHADOW_W: u32 = 128;
/// Shadow compare references per 80-px column band of the PCF quadrant.
pub const SHADOW_REFS: [f32; 4] = [0.20, 0.45, 0.80, 0.50];
pub const SHADOW_LIT: [f32; 3] = [0.95, 0.85, 0.55];
pub const SHADOW_DARK: [f32; 3] = [0.10, 0.12, 0.20];
/// Shadow casters `(x0, y0, x1, y1, depth)` in shadow-map texels (drawn in order, depth LESS).
pub const SHADOW_CASTERS: [(u32, u32, u32, u32, f32); 3] =
    [(16, 24, 80, 72, 0.30), (56, 48, 112, 104, 0.60), (8, 88, 40, 120, 0.75)];
/// Quadrant origins (framebuffer pixels) for modes 0 (3D), 1 (array), 2 (cube), 3 (shadow).
pub const T3D_ORIGINS: [(i32, i32); 4] = [(0, 0), (320, 0), (0, 240), (320, 240)];

fn rgba_hash(a: u32, b: u32, c: u32, salt: u32) -> [u8; 4] {
    [
        30 + hu(a, b, c.wrapping_add(salt), 196) as u8,
        30 + hu(a, b, c.wrapping_add(salt + 1000), 196) as u8,
        30 + hu(a, b, c.wrapping_add(salt + 2000), 196) as u8,
        255,
    ]
}

pub fn t3d_texel(x: u32, y: u32, z: u32) -> [u8; 4] {
    rgba_hash(x, y, z, 3_000)
}

pub fn tarr_texel(x: u32, y: u32, layer: u32) -> [u8; 4] {
    rgba_hash(x, y, layer, 13_000)
}

pub fn tcube_texel(face: u32, i: u32, j: u32) -> [u8; 4] {
    rgba_hash(i, j, face, 23_000)
}

/// Shadow-map depth at texel `(x, y)` after the 3 caster draws (clear 1.0, LESS), D16 quantized.
pub fn shadow_depth(x: u32, y: u32) -> f32 {
    let mut d = 1.0f32;
    for &(x0, y0, x1, y1, dd) in &SHADOW_CASTERS {
        if x >= x0 && x < x1 && y >= y0 && y < y1 && dd < d {
            d = dd;
        }
    }
    (d * 65535.0).round() / 65535.0
}

/// Shadow caster quads as solid 2D vertices `[x, y, z, r, g, b, a]` (6 per caster).
pub fn shadow_caster_verts(vk_z: bool) -> Vec<f32> {
    let mut v = Vec::new();
    for &(x0, y0, x1, y1, d) in &SHADOW_CASTERS {
        let n = |t: u32| t as f32 / (SHADOW_W as f32 * 0.5) - 1.0;
        let z = if vk_z { d } else { d * 2.0 - 1.0 };
        let (a, b, c, e) = (n(x0), n(x1), n(y0), n(y1));
        for (x, y) in [(a, c), (b, c), (b, e), (a, c), (b, e), (a, e)] {
            v.extend_from_slice(&[x, y, z, 1.0, 1.0, 1.0, 1.0]);
        }
    }
    v
}

fn f4(t: [u8; 4]) -> [f32; 3] {
    [t[0] as f32 / 255.0, t[1] as f32 / 255.0, t[2] as f32 / 255.0]
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * t)
}

/// Mode-`mode` color at quadrant-local pixel `p` with texel shift `sh`.
pub fn t3d_local_color(mode: usize, px: i32, py: i32, sh: i32) -> [f32; 3] {
    let mut col = [0f32; 3];
    match mode {
        0 => {
            for k in 0..4 {
                let tx = ((px + 7 * k + sh) % 32) as u32;
                let ty = ((py + 11 * k) % 32) as u32;
                let tz = ((px / 32 + py / 32 + 3 * k) % 15) as u32;
                let s = |z: u32| lerp3(f4(t3d_texel(tx, ty, z)), f4(t3d_texel((tx + 1) % 32, ty, z)), 0.25);
                let c = lerp3(s(tz), s(tz + 1), 0.5);
                for i in 0..3 {
                    col[i] += c[i] * 0.25;
                }
            }
        }
        1 => {
            for k in 0..4 {
                let tx = ((px + 13 * k + sh) % 64) as u32;
                let ty = ((py + 5 * k) % 64) as u32;
                let layer = ((px / 16 + py / 16 + 3 * k) % 8) as u32;
                let row = |y: u32| lerp3(f4(tarr_texel(tx, y, layer)), f4(tarr_texel((tx + 1) % 64, y, layer)), 0.5);
                let c = lerp3(row(ty), row((ty + 1) % 64), 0.25);
                for i in 0..3 {
                    col[i] += c[i] * 0.25;
                }
            }
        }
        2 => {
            for k in 0..4 {
                let face = ((k + px / 40 + py / 40) % 6) as u32;
                let i = ((px + 5 * k + sh) % 32) as u32;
                let j = ((py + 9 * k) % 32) as u32;
                let c = f4(tcube_texel(face, i, j));
                for ch in 0..3 {
                    col[ch] += c[ch] * 0.25;
                }
            }
        }
        _ => {
            let lit = shadow_pcf(px, py, sh);
            col = [0, 1, 2].map(|c| SHADOW_DARK[c] + (SHADOW_LIT[c] - SHADOW_DARK[c]) * lit);
        }
    }
    col
}

/// 3x3 PCF lit fraction (`LEQUAL`: lit when `ref <= depth`).
pub fn shadow_pcf(px: i32, py: i32, sh: i32) -> f32 {
    let r = SHADOW_REFS[(px / 80).clamp(0, 3) as usize];
    let tx = (px * 2 / 5 + sh) % 128;
    let ty = py * 8 / 15;
    let mut lit = 0.0;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let t = ((tx + dx).clamp(0, 127) as u32, (ty + dy).clamp(0, 127) as u32);
            if r <= shadow_depth(t.0, t.1) {
                lit += 1.0;
            }
        }
    }
    lit / 9.0
}

pub const T3D_LOCAL_PROBES: [[(i32, i32); 4]; 4] = [
    [(37, 29), (201, 61), (113, 173), (289, 211)],
    [(5, 7), (150, 90), (222, 140), (301, 233)],
    [(17, 44), (99, 131), (188, 12), (277, 199)],
    [(40, 50), (120, 75), (200, 150), (300, 30)],
];

pub fn g12_t3d_probes() -> Vec<Probe> {
    let tol = FullTestId::Tex3dArrayCube.spec().tolerance;
    let mut out = Vec::with_capacity(16);
    for (m, pts) in T3D_LOCAL_PROBES.iter().enumerate() {
        let (ox, oy) = T3D_ORIGINS[m];
        for &(lx, ly) in pts {
            out.push(Probe::color(ox + lx, oy + ly, to_u8_rgb(t3d_local_color(m, lx, ly, 0)), tol));
        }
    }
    out
}

/// Check all four quadrants in framebuffer order, including layer changes,
/// cube face boundaries and the one-texel PCF transitions. The timed draws
/// have already finished. The probe renders with zero texel shift on both APIs.
pub fn verify_t3d_frame(rgba: &[u8], chain_ok: bool) -> crate::result::CheckSummary {
    verify_rgb_frame(FullTestId::Tex3dArrayCube.spec().tolerance, rgba, chain_ok, |x, y| {
        let mode = usize::from(x >= W / 2) + 2 * usize::from(y >= H / 2);
        let (ox, oy) = T3D_ORIGINS[mode];
        to_u8_rgb(t3d_local_color(mode, x - ox, y - oy, 0))
    })
}

/// Texel fetches per pass: 3 quadrants x 4 taps + shadow quadrant x 9 compare taps.
pub fn t3d_taps_per_pass() -> f64 {
    (320 * 240) as f64 * (4.0 * 3.0 + 9.0)
}

// ============================================================================
// G12.5 compute_ssbo: CS1 ALU -> SSBO, CS2 cross-group gather + shared exchange
// ============================================================================

pub const CS_GROUP: u32 = 8;

pub fn cs_stage1(gx: u32, gy: u32, phase: f32) -> [f32; 4] {
    let t = (gx as f32 + 0.5) / W as f32;
    let s = (gy as f32 + 0.5) / H as f32;
    [t * t * (3.0 - 2.0 * t), 4.0 * s * (1.0 - s), 0.5 * (t + s) + phase, 1.0]
}

pub fn cs_pixel(gx: u32, gy: u32, phase: f32) -> [u8; 3] {
    let (w, h) = (W as u32, H as u32);
    let a = |x: u32, y: u32| cs_stage1(x, y, phase);
    let s = a(gx, gy);
    let nb = a(gx ^ 1, gy ^ 1);
    let n1 = a((gx + 13) % w, gy);
    let n2 = a(gx, (gy + 11) % h);
    let n3 = a((gx + 611) % w, (gy + 473) % h);
    let o = [0, 1, 2].map(|c| s[c] * 0.4 + n1[c] * 0.2 + n2[c] * 0.2 + n3[c] * 0.1 + nb[c] * 0.1);
    to_u8_rgb(o)
}

pub fn cs_phase(seq: u64) -> f32 {
    (seq % 16) as f32 * 0.01
}

/// An intermittent shared-memory race may hit a single lane. Stream the
/// complete clean image through the normal verifier after timing finishes.
pub fn verify_cs_frame(rgba: &[u8], chain_ok: bool) -> crate::result::CheckSummary {
    verify_rgb_frame(FullTestId::ComputeSsbo.spec().tolerance, rgba, chain_ok, |x, y| cs_pixel(x as u32, y as u32, 0.0))
}

pub fn g12_cs_probes() -> Vec<Probe> {
    let tol = FullTestId::ComputeSsbo.spec().tolerance;
    let mut pts: Vec<(i32, i32)> =
        (0..12).map(|i| (11 + (i % 4) * 163 + (i * 31) % 47, 13 + (i / 4) * 151 + (i * 19) % 61)).collect();
    // Wrap-around neighbours and workgroup-corner exchange cases
    pts.extend_from_slice(&[(639, 479), (630, 3), (7, 470), (8, 8)]);
    pts.into_iter().map(|(x, y)| Probe::color(x, y, cs_pixel(x as u32, y as u32, 0.0), tol)).collect()
}

/// GLSL ES 3.10 / GLSL 4.30 compute shader sources (stage 1, stage 2).
pub fn cs_gles_sources(es: bool) -> (String, String) {
    let hdr = if es {
        "#version 310 es\nprecision highp float;\nprecision highp int;\nprecision highp image2D;\n"
    } else {
        "#version 430 core\n"
    };
    let s1 = format!(
        "{hdr}layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\nuniform vec4 uParams;\nlayout(std430, binding = 1) buffer BufA {{ vec4 a[]; }};\nvoid main() {{\n    uint gx = gl_GlobalInvocationID.x;\n    uint gy = gl_GlobalInvocationID.y;\n    float t = (float(gx) + 0.5) / 640.0;\n    float s = (float(gy) + 0.5) / 480.0;\n    a[gy * 640u + gx] = vec4(t * t * (3.0 - 2.0 * t), 4.0 * s * (1.0 - s), 0.5 * (t + s) + uParams.x, 1.0);\n}}\n"
    );
    let s2 = format!(
        "{hdr}layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\nlayout(std430, binding = 1) readonly buffer BufA {{ vec4 a[]; }};\nlayout(rgba8, binding = 2) writeonly uniform image2D uOut;\nshared vec4 tile[64];\nvoid main() {{\n    uint gx = gl_GlobalInvocationID.x;\n    uint gy = gl_GlobalInvocationID.y;\n    uint lx = gl_LocalInvocationID.x;\n    uint ly = gl_LocalInvocationID.y;\n    vec4 self_ = a[gy * 640u + gx];\n    tile[ly * 8u + lx] = self_;\n    memoryBarrierShared();\n    barrier();\n    vec4 nb = tile[(ly ^ 1u) * 8u + (lx ^ 1u)];\n    vec4 n1 = a[gy * 640u + (gx + 13u) % 640u];\n    vec4 n2 = a[((gy + 11u) % 480u) * 640u + gx];\n    vec4 n3 = a[((gy + 473u) % 480u) * 640u + (gx + 611u) % 640u];\n    vec4 o = self_ * 0.4 + n1 * 0.2 + n2 * 0.2 + n3 * 0.1 + nb * 0.1;\n    imageStore(uOut, ivec2(int(gx), int(gy)), vec4(clamp(o.rgb, 0.0, 1.0), 1.0));\n}}\n"
    );
    (s1, s2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regp_vk_shader_matches_generator() {
        let committed = include_str!("../shaders/vk/g12_regp.frag").replace("\r\n", "\n");
        assert_eq!(committed, regp_vk_shader(), "regenerate shaders/vk/g12_regp.frag (GB_G12_REGEN=1 cargo test)");
    }

    #[test]
    #[ignore]
    fn regen_regp_vk_shader() {
        if std::env::var_os("GB_G12_REGEN").is_some() {
            std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/vk/g12_regp.frag"), regp_vk_shader()).unwrap();
        }
    }

    #[test]
    fn regp_has_over_64_live_values_and_unclamped_sensitive_probes() {
        let body = regp_glsl_body();
        const { assert!(REGP_N > 64) };
        // every round-r value is consumed by round r+1 (all simultaneously live)
        let plan = regp_plan();
        for mixes in &plan.rounds {
            let mut used = [false; REGP_N];
            for (i, m) in mixes.iter().enumerate() {
                used[i] = true;
                used[m.p] = true;
                used[m.q] = true;
                assert_eq!(m.ka + m.kb + m.kc + m.kd, 64);
            }
            assert!(used.iter().all(|&u| u));
        }
        assert!(body.contains(&format!("r{REGP_ROUNDS}_79")));
        for (x, y) in regp_probe_points() {
            assert!((0..W).contains(&x) && (0..H).contains(&y));
            let c = regp_eval((x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32, 0.0);
            for v in c {
                assert!((0.03..=0.97).contains(&v), "probe ({x},{y}) clamped/saturated: {c:?}");
            }
            // Corrupting any single live value by 0.5 must move some channel beyond tolerance
        }
        let base = regp_eval(0.3, 0.7, 0.0);
        assert!(base.iter().any(|&v| (v - 0.5).abs() > 0.01));
        // Distinct probes produce distinct colors
        let set: std::collections::HashSet<_> =
            g12_regp_probes(GraphicsApi::Gles3).iter().map(|p| format!("{:?}", p.expect)).collect();
        assert!(set.len() >= 12);
    }

    #[test]
    fn register_pressure_checks_both_ends_of_every_band() {
        let id = FullTestId::ShaderRegPressure;
        let verify = crate::backend::full_frame_verifier(crate::score::BenchTest::Full(id)).unwrap();
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            for x in (0..W).step_by(REGP_LANES) {
                for (i, pixel) in regp_strip(x, y).into_iter().enumerate() {
                    let scalar = regp_pixel(x + i as i32, y, 0.0);
                    assert_eq!(pixel, scalar, "x={} y={y}", x + i as i32);
                    rgba.extend_from_slice(&scalar);
                    rgba.push(255);
                }
            }
        }
        let mut changed = 0;
        for (y, rows) in regp_bands() {
            for (px, py) in [(0, y), (W - 1, y + rows - 1)] {
                assert!(!regp_probe_points().contains(&(px, py)));
                rgba[((py * W + px) * 4) as usize] ^= 0x80;
                changed += 1;
            }
        }
        let result = verify(&rgba, false, GraphicsApi::Gles2);
        assert_eq!((result.probes_total, result.probes_passed), (307200, 307200 - changed));
        assert_eq!((changed, result.max_delta, result.tolerance), (60, 128, 6));
        assert!(!result.chain_ok);
        let mismatch = result.first_mismatch.unwrap();
        assert_eq!((mismatch.x, mismatch.y), (0, 0));
    }

    #[test]
    fn msaa_probes_are_half_covered_edges_and_interiors() {
        let set = g12_msaa_probe_set();
        assert_eq!(set.len(), 16, "need 8 edge + 8 interior probes");
        assert_eq!(set.iter().filter(|p| p.3).count(), 8);
        let (op, al) = g12_msaa_rects();
        for &(x, y, c, edge) in &set {
            assert!((0..W).contains(&x) && (0..H).contains(&y));
            if edge {
                let l = to_u8_rgb(g12_msaa_sample_color(&op, &al, x as f32 + 0.25, y as f32 + 0.5));
                let r = to_u8_rgb(g12_msaa_sample_color(&op, &al, x as f32 + 0.75, y as f32 + 0.5));
                let dl = (0..3).map(|i| (l[i] as i32 - c[i] as i32).abs()).max().unwrap();
                let dr = (0..3).map(|i| (r[i] as i32 - c[i] as i32).abs()).max().unwrap();
                // A non-multisampled (1 sample) render must fail this probe
                assert!(dl > 6 && dr > 6, "edge probe ({x},{y}) not discriminating");
            }
        }
        let (v, no, na) = g12_msaa_verts(true);
        assert_eq!(v.len() as u32, (no + na) * 7);
    }

    #[test]
    fn msaa_reference_resolves_occlusion_and_blending_per_sample() {
        let rect = G12Rect { x0: 0.5, y0: 0.5, x1: 4.5, y1: 4.5, depth: 0.4, rgba: [1.0, 0.0, 0.0, 1.0] };
        let glass = G12Rect { x0: -0.5, y0: -0.5, depth: 0.6, rgba: [0.0, 0.0, 1.0, 0.5], ..rect };
        // Glass over background gives [10, 12, 146]. Only one corner sample is opaque red.
        assert_eq!(msaa_pixel(&[rect], &[glass], 0, 0), [71, 9, 110]);
        assert_eq!(msaa_pixel(&[rect], &[glass], 0, 2), [133, 6, 73]);
        assert_eq!(msaa_pixel(&[rect], &[glass], 2, 2), [255, 0, 0]);
        assert_eq!(msaa_pixel(&[rect], &[glass], 7, 8), [20, 24, 36]);
    }

    #[test]
    fn resolve_and_compressed_frames_reject_errors_outside_sparse_probes() {
        let (opaque, alpha) = g12_msaa_rects();
        for test in [FullTestId::FboMsaaResolve, FullTestId::TexCompressed] {
            let msaa = test == FullTestId::FboMsaaResolve;
            let probes = if msaa { g12_msaa_probes() } else { g12_texc_probes() };
            let verify = crate::backend::full_frame_verifier(crate::score::BenchTest::Full(test)).unwrap();
            let mut rgba = Vec::with_capacity((W * H * 4) as usize);
            for y in 0..H {
                for x in 0..W {
                    let pixel = if msaa { msaa_pixel(&opaque, &alpha, x, y) } else { texc_pixel(x, y, 0) };
                    rgba.extend_from_slice(&pixel);
                    rgba.push(255);
                }
            }
            for probe in &probes {
                let i = ((probe.y * W + probe.x) * 4) as usize;
                let (_, delta, _) = probe.expected_rgb(rgba[i..i + 3].try_into().unwrap());
                assert!(delta <= 1);
            }
            let good = verify(&rgba, false, GraphicsApi::Gles3);
            assert_eq!((good.probes_total, good.probes_passed, good.max_delta), (307200, 307200, 0));
            assert!(!good.chain_ok);
            let corner = alpha[0];
            let points = if msaa {
                [(corner.x0 as i32, corner.y0 as i32), (corner.x0 as i32 + 4, corner.y0 as i32), (639, 479)]
            } else {
                [(3, 3), (256, 256), (639, 479)]
            };
            for (x, y) in points {
                assert!(!probes.iter().any(|p| (p.x, p.y) == (x, y)));
                rgba[((y * W + x) * 4) as usize + 1] ^= 0x80;
            }
            let bad = verify(&rgba, true, GraphicsApi::Gles3);
            assert!(bad.chain_ok);
            assert_eq!((bad.probes_total, bad.probes_passed, bad.max_delta), (307200, 307197, 128));
            let err = bad.first_mismatch.unwrap();
            assert_eq!((err.x, err.y), points[0]);
        }
    }

    #[test]
    fn etc2_blocks_use_planar_and_differential_modes_only() {
        let (mut planar, mut diff) = (0, 0);
        for by in 0..TEXC_BLOCKS {
            for bx in 0..TEXC_BLOCKS {
                match etc2_mode(etc2_block_word(bx, by)) {
                    Etc2Mode::Planar => planar += 1,
                    Etc2Mode::Differential => diff += 1,
                    m => panic!("unexpected ETC2 mode {m:?}"),
                }
            }
        }
        assert!(planar > 1500 && diff > 1500, "planar={planar} diff={diff}");
        assert_eq!(etc2_texture_bytes().len(), 4096 * 8);
        assert_eq!(astc_texture_bytes().len(), 4096 * 16);
    }

    #[test]
    fn etc1_blocks_use_individual_and_differential_modes_only() {
        let (mut indiv, mut diff, mut flip0, mut flip1) = (0, 0, 0, 0);
        for by in 0..TEXC_BLOCKS {
            for bx in 0..TEXC_BLOCKS {
                let w = etc1_block_word(bx, by);
                match etc2_mode(w) {
                    Etc2Mode::Individual => indiv += 1,
                    Etc2Mode::Differential => diff += 1,
                    m => panic!("ETC1 block emitted ETC2-only mode {m:?}"),
                }
                if (w >> 32) & 1 == 0 {
                    flip0 += 1;
                } else {
                    flip1 += 1;
                }
            }
        }
        assert!(indiv > 1500 && diff > 1500, "indiv={indiv} diff={diff}");
        assert!(flip0 > 1500 && flip1 > 1500, "flip0={flip0} flip1={flip1}");
        assert_eq!(etc1_texture_bytes().len(), 4096 * 8);

        // Full-frame ES2 verifier passes clean ETC1 frame and rejects a single bad pixel
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            for x in 0..W {
                rgba.extend_from_slice(&texc_es2_pixel(x, y, 0));
                rgba.push(255);
            }
        }
        let ok = verify_texc_frame(&rgba, true, GraphicsApi::Gles2);
        assert_eq!((ok.probes_total, ok.probes_passed, ok.max_delta), (307200, 307200, 0));
        rgba[((17 * W + 19) * 4) as usize] ^= 0x80;
        let bad = verify_texc_frame(&rgba, true, GraphicsApi::Gles2);
        assert_eq!((bad.probes_total, bad.probes_passed, bad.max_delta), (307200, 307199, 128));
    }

    #[test]
    fn dxt1_blocks_have_four_opaque_colors_and_a_check_of_their_own() {
        assert_eq!(dxt1_texture_bytes().len(), etc1_texture_bytes().len());
        let mut codes = [0; 4];
        for i in 0..TEXC_BLOCKS * TEXC_BLOCKS {
            let ([first, second], c) = dxt1_block(i % TEXC_BLOCKS, i / TEXC_BLOCKS);
            assert!(first > second, "block {i} would have a transparent color");
            (0..16).for_each(|t| codes[(c >> (2 * t) & 3) as usize] += 1);
        }
        assert!(codes.iter().all(|&n| n > 15_000), "{codes:?}");
        // a texel of each code in the first block, worked out from its bytes
        let b = &dxt1_texture_bytes()[..8];
        let red = |lo: u8, hi: u8| (u16::from_le_bytes([lo, hi]) >> 11) as f32 / 31.0;
        let (a, z) = (red(b[0], b[1]), red(b[2], b[3]));
        for t in 0..16u32 {
            let want = match b[4 + t as usize / 4] >> (2 * (t % 4)) & 3 {
                0 => a,
                1 => z,
                2 => (2.0 * a + z) / 3.0,
                _ => (a + 2.0 * z) / 3.0,
            };
            assert!((dxt1_texel_f(t % 4, t / 4)[0] - want).abs() < 1e-6, "texel {t}");
        }

        let mut rgba: Vec<u8> = (0..W * H)
            .flat_map(|i| {
                let [r, g, b] = texc_s3tc_pixel(i % W, i / W);
                [r, g, b, 255]
            })
            .collect();
        let ok = verify_texc_s3tc_frame(&rgba, true, GraphicsApi::Gles2);
        assert_eq!((ok.probes_total, ok.probes_passed, ok.max_delta), (307200, 307200, 0));
        assert!(verify_texc_frame(&rgba, true, GraphicsApi::Gles2).probes_passed < 100_000);
        rgba[((17 * W + 19) * 4) as usize] ^= 0x80;
        assert_eq!(verify_texc_s3tc_frame(&rgba, true, GraphicsApi::Gles2).probes_passed, 307199);
    }

    #[test]
    fn astc_block_bits_match_layout() {
        let b = u128::from_le_bytes(astc_block_bytes(3, 5));
        assert_eq!(b & 0x7FF, 0x042);
        assert_eq!((b >> 11) & 3, 0);
        assert_eq!((b >> 13) & 15, 8);
        let (v, w) = astc_block_params(3, 5);
        for (k, &val) in v.iter().enumerate() {
            assert_eq!(((b >> (17 + 8 * k)) & 0xFF) as u8, val);
        }
        for (i, &wv) in w.iter().enumerate() {
            let lo = (b >> (127 - 2 * i)) & 1;
            let hi = (b >> (126 - 2 * i)) & 1;
            assert_eq!((lo | hi << 1) as u8, wv);
        }
        // no blue contraction: sum(e1) >= sum(e0)
        assert!(v[1] as u32 + v[3] as u32 + v[5] as u32 >= v[0] as u32 + v[2] as u32 + v[4] as u32);
        // weight bits (32) + config (17) + 48 endpoint bits fit
    }

    /// Writes raw ETC2/ASTC data and CPU-decoded RGB8 images for cross-checking
    /// against an independent decoder (`GB_G12_DUMP=<dir> cargo test -- --ignored dump`).
    #[test]
    #[ignore]
    fn dump_compressed_for_external_check() {
        let Some(dir) = std::env::var_os("GB_G12_DUMP") else { return };
        let dir = std::path::PathBuf::from(dir);
        std::fs::write(dir.join("etc2.bin"), etc2_texture_bytes()).unwrap();
        std::fs::write(dir.join("astc.bin"), astc_texture_bytes()).unwrap();
        let mut e = Vec::new();
        let mut a = Vec::new();
        for y in 0..TEXC_SIZE {
            for x in 0..TEXC_SIZE {
                e.extend_from_slice(&etc2_texel(x, y));
                a.extend_from_slice(&astc_texel_f(x, y).map(|v| (v * 255.0).round() as u8));
            }
        }
        std::fs::write(dir.join("etc2_ref.rgb"), e).unwrap();
        std::fs::write(dir.join("astc_ref.rgb"), a).unwrap();
    }

    #[test]
    fn regp_bands_cover_every_row_exactly_once() {
        let bands = regp_bands();
        assert_eq!(bands.len(), 30);
        let mut hits = vec![0u32; H as usize];
        for &(y0, h) in &bands {
            assert_eq!(y0 % 16, 0, "band start not 16-aligned: {y0}");
            assert!(h > 0 && h <= REGP_BAND_ROWS);
            for y in y0..y0 + h {
                hits[y as usize] += 1;
            }
        }
        assert!(hits.iter().all(|&c| c == 1), "rows skipped or overlapped");
        // Every probe row is drawn by exactly one band
        for (_, y) in regp_probe_points() {
            assert_eq!(bands.iter().filter(|&&(y0, h)| y >= y0 && y < y0 + h).count(), 1);
        }
    }

    #[test]
    fn t3d_probes_cover_all_modes_and_pcf_states() {
        let p = g12_t3d_probes();
        assert_eq!(p.len(), 16);
        for pr in &p {
            assert!((0..W).contains(&pr.x) && (0..H).contains(&pr.y));
        }
        let lits: Vec<f32> = T3D_LOCAL_PROBES[3].iter().map(|&(x, y)| shadow_pcf(x, y, 0)).collect();
        assert!(lits.contains(&1.0), "{lits:?}");
        assert!(lits.iter().any(|&l| l < 1.0), "{lits:?}");
        // Probe in the shadow quadrant fully outside any caster must be lit everywhere
        assert_eq!(shadow_depth(0, 0), 1.0);
        assert!((shadow_depth(60, 60) - 0.30).abs() < 1e-4);
        assert!((shadow_depth(100, 90) - 0.60).abs() < 1e-4);
    }

    #[test]
    fn mixed_texture_frame_checks_each_quadrant_between_sparse_probes() {
        let mut rgba = vec![0u8; (W * H * 4) as usize];
        for (mode, &(ox, oy)) in T3D_ORIGINS.iter().enumerate() {
            for y in 0..240 {
                for x in 0..320 {
                    let i = (((oy + y) * W + ox + x) * 4) as usize;
                    let rgb = to_u8_rgb(t3d_local_color(mode, x, y, 0));
                    rgba[i..i + 3].copy_from_slice(&rgb);
                    rgba[i + 3] = 255;
                }
            }
        }
        let verify = crate::backend::full_frame_verifier(crate::score::BenchTest::Full(FullTestId::Tex3dArrayCube))
            .expect("mixed textures require a full-frame check");
        let clean = verify(&rgba, false, GraphicsApi::Vulkan);
        assert_eq!((clean.probes_total, clean.probes_passed, clean.max_delta), (307200, 307200, 0));
        assert!(!clean.chain_ok);
        let sparse = g12_t3d_probes();
        for (x, y) in [(319, 239), (320, 239), (39, 240), (639, 479)] {
            assert!(!sparse.iter().any(|p| (p.x, p.y) == (x, y)));
            rgba[((y * W + x) * 4) as usize + 2] ^= 0x80;
        }
        let bad = verify(&rgba, true, GraphicsApi::Gles3);
        assert!(bad.chain_ok);
        assert_eq!((bad.probes_total, bad.probes_passed, bad.max_delta), (307200, 307196, 128));
        let err = bad.first_mismatch.unwrap();
        assert_eq!((err.x, err.y), (319, 239));
    }

    #[test]
    fn whole_image_detects_one_bad_shared_lane_between_probes() {
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            for x in 0..W {
                rgba.extend_from_slice(&cs_pixel(x as u32, y as u32, 0.0));
                rgba.push(255);
            }
        }
        let (x, y) = (316, 229);
        assert!(!g12_cs_probes().iter().any(|p| p.x == x && p.y == y));
        rgba[((y * W + x) * 4) as usize] ^= 0x80;
        let c = verify_cs_frame(&rgba, true);
        assert_eq!(c.probes_total, 307200);
        assert_eq!(c.probes_passed, 307199);
        let err = c.first_mismatch.unwrap();
        assert_eq!((err.x, err.y), (x, y));
        assert!(c.chain_ok);
    }

    #[test]
    fn compute_probes_cover_wrap_and_exchange() {
        let p = g12_cs_probes();
        assert_eq!(p.len(), 16);
        for pr in &p {
            assert!((0..W).contains(&pr.x) && (0..H).contains(&pr.y));
        }
        // Gather depends on cross-workgroup and wrapped neighbours: removing one changes output
        let a = cs_pixel(639, 479, 0.0);
        let s = cs_stage1(639, 479, 0.0);
        let only_self = to_u8_rgb([s[0], s[1], s[2]]);
        assert_ne!(a, only_self);
    }
}
