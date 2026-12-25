//! G11.7 `multisampler_dynamic_rop`: PPSSPP Vulkan real-game patterns + matching GLES 2.0/3.0.
//!
//! Exercises:
//! 1. Three `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` bindings in descriptor set 0 (bindings 1, 2, 3)
//!    alongside a dynamic uniform buffer at binding 0 (Vulkan SPIR-V `OpTypeSampledImage` globals).
//! 2. Subpass dependencies using `VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT` with
//!    `VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT`.
//! 3. Dynamic `VK_DYNAMIC_STATE_BLEND_CONSTANTS` + `VK_DYNAMIC_STATE_STENCIL_REFERENCE`
//!    (`vkCmdSetBlendConstants` / `vkCmdSetStencilReference`, `glBlendColor` / `glStencilFuncSeparate`)
//!    with `CONSTANT_COLOR` / `ONE_MINUS_CONSTANT_COLOR` blending and stencil testing.
//! 4. `VK_FORMAT_A8B8G8R8_UNORM_PACK32` sampled texture and a 1-layer `VK_IMAGE_VIEW_TYPE_2D_ARRAY`
//!    view of the offscreen FBO sampled in the composite pass.
//! 5. `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN` / `GL_TRIANGLE_FAN` draws (6-vertex hub fans).
//! 6. Identical mathematical workload across ES 2.0, ES 3.0, and Vulkan 1.0 with full-frame
//!    307,200-pixel CPU verification.

use crate::cpu_ref::{clamp01, hash3, to_u8_rgb, verify_rgb_frame, H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

pub const TEX_SIZE: u32 = 128;
pub const GRID_COLS: usize = 4;
pub const GRID_ROWS: usize = 4;
pub const CELL_W: i32 = W / GRID_COLS as i32; // 160
pub const CELL_H: i32 = H / GRID_ROWS as i32; // 120
pub const MROP_BG: [u8; 4] = [24, 30, 42, 255];

/// Three distinct dynamic blend constant colors applied to stencil regions 1, 2, 3.
pub const BLEND_CONSTS: [[f32; 4]; 3] = [[0.60, 0.25, 0.35, 1.0], [0.25, 0.65, 0.30, 1.0], [0.30, 0.35, 0.70, 1.0]];

#[inline]
fn hu(a: u32, b: u32, c: u32, n: u32) -> u32 {
    ((hash3(a, b, c) * n as f32) as u32).min(n - 1)
}

#[inline]
fn q8(v: f32) -> f32 {
    (clamp01(v) * 255.0).round() / 255.0
}

/// Stencil region ID (`0..=3`) for tile `(col, row)` in the 4x4 grid.
/// Tiles `(0, 0)` and `(3, 3)` stay at cleared stencil `0` (untouched background).
pub fn tile_stencil_ref(col: usize, row: usize) -> u32 {
    if (col == 0 && row == 0) || (col == GRID_COLS - 1 && row == GRID_ROWS - 1) {
        0
    } else {
        1 + ((col + row * 2) % 3) as u32
    }
}

fn tex_pixel(x: u32, y: u32, salt: u32) -> [u8; 4] {
    [(30 + hu(x, y, salt, 196)) as u8, (30 + hu(x, y, salt + 1, 196)) as u8, (30 + hu(x, y, salt + 2, 196)) as u8, 255]
}

pub fn tex_a_rgba8() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                out.extend_from_slice(&tex_pixel(x, y, 701));
            }
        }
        out
    })
}

/// Native-endian packed `VK_FORMAT_A8B8G8R8_UNORM_PACK32` bytes for `texA`:
/// `(A << 24) | (B << 16) | (G << 8) | R` per texel.
#[allow(dead_code)]
pub fn tex_a_pack32_bytes() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let rgba = tex_a_rgba8();
        let mut out = Vec::with_capacity(rgba.len());
        for px in rgba.as_chunks::<4>().0 {
            let packed: u32 = ((px[3] as u32) << 24) | ((px[2] as u32) << 16) | ((px[1] as u32) << 8) | (px[0] as u32);
            out.extend_from_slice(&packed.to_ne_bytes());
        }
        out
    })
}

pub fn tex_b_rgba8() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                out.extend_from_slice(&tex_pixel(x, y, 711));
            }
        }
        out
    })
}

pub fn tex_c_rgba8() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((TEX_SIZE * TEX_SIZE * 4) as usize);
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                out.extend_from_slice(&tex_pixel(x, y, 721));
            }
        }
        out
    })
}

/// Interleaved `[x_ndc, y_ndc, u, v]` 6-vertex `TRIANGLE_FAN` geometry:
/// - First `ref1_count` fans (6 verts each) belong to stencil ref 1
/// - Next `ref2_count` fans belong to stencil ref 2
/// - Next `ref3_count` fans belong to stencil ref 3
/// - Final 1 fan (`fullscreen_first`) covers `[0..W] x [0..H]`
pub struct FanGeometry {
    pub verts: Vec<f32>,
    /// `(stencil_ref, first_fan_index, fan_count)` for refs 1, 2, 3.
    pub groups: [(u32, u32, u32); 3],
    /// First vertex index of the 6-vertex full-screen fan.
    pub fullscreen_first: u32,
}

fn push_fan_rect(out: &mut Vec<f32>, x0: f32, y0: f32, x1: f32, y1: f32) {
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let emit = |buf: &mut Vec<f32>, x: f32, y: f32| {
        buf.extend_from_slice(&[x / (W as f32 * 0.5) - 1.0, y / (H as f32 * 0.5) - 1.0, x / W as f32, y / H as f32]);
    };
    // 6-vertex hub fan: 4 triangles radiating from (cx, cy), closing back at (x0, y0)
    emit(out, cx, cy);
    emit(out, x0, y0);
    emit(out, x1, y0);
    emit(out, x1, y1);
    emit(out, x0, y1);
    emit(out, x0, y0);
}

pub fn geometry() -> &'static FanGeometry {
    static G: OnceLock<FanGeometry> = OnceLock::new();
    G.get_or_init(|| {
        let mut verts = Vec::with_capacity(15 * 6 * 4);
        let mut groups = [(1u32, 0u32, 0u32), (2, 0, 0), (3, 0, 0)];
        let mut fan_idx = 0u32;
        for (gi, r) in [1u32, 2, 3].into_iter().enumerate() {
            let start = fan_idx;
            let mut count = 0u32;
            for row in 0..GRID_ROWS {
                for col in 0..GRID_COLS {
                    if tile_stencil_ref(col, row) == r {
                        let x0 = (col as i32 * CELL_W) as f32;
                        let y0 = (row as i32 * CELL_H) as f32;
                        push_fan_rect(&mut verts, x0, y0, x0 + CELL_W as f32, y0 + CELL_H as f32);
                        fan_idx += 1;
                        count += 1;
                    }
                }
            }
            groups[gi] = (r, start, count);
        }
        let fullscreen_first = fan_idx * 6;
        push_fan_rect(&mut verts, 0.0, 0.0, W as f32, H as f32);
        FanGeometry { verts, groups, fullscreen_first }
    })
}

/// Written pixels per pass: 14/16 tiles base + 14/16 tiles stencil-blended overlay + full composite.
pub fn mpix_per_pass() -> f64 {
    2.75 * (W * H) as f64 / 1e6
}

#[inline]
fn sample_rgb(data: &[u8], x: i32, y: i32) -> [f32; 3] {
    let s = TEX_SIZE as i32;
    let ux = x.rem_euclid(s) as usize;
    let uy = y.rem_euclid(s) as usize;
    let i = (uy * TEX_SIZE as usize + ux) * 4;
    [data[i] as f32 / 255.0, data[i + 1] as f32 / 255.0, data[i + 2] as f32 / 255.0]
}

fn render_reference_with_opts(shift: i32, zero_blend_const: bool, zero_stencil: bool) -> Vec<[u8; 3]> {
    let ta = tex_a_rgba8();
    let tb = tex_b_rgba8();
    let tc = tex_c_rgba8();
    let bg = [MROP_BG[0] as f32 / 255.0, MROP_BG[1] as f32 / 255.0, MROP_BG[2] as f32 / 255.0];

    let mut off = vec![[0.0f32; 3]; (W * H) as usize];
    for py in 0..H {
        let row = (py / CELL_H) as usize;
        for px in 0..W {
            let col = (px / CELL_W) as usize;
            let sref = tile_stencil_ref(col, row);
            let final_off = if sref == 0 {
                bg
            } else {
                let ca0 = sample_rgb(ta, px + shift, py);
                let cb0 = sample_rgb(tb, px + shift + 19, py + 31);
                let cc0 = sample_rgb(tc, px + shift + 41, py + 13);
                let base = [0, 1, 2].map(|c| q8(ca0[c] * 0.45 + cb0[c] * 0.35 + cc0[c] * 0.20));
                if zero_stencil {
                    base
                } else {
                    let ca1 = sample_rgb(ta, px + shift + 59, py + 17);
                    let cb1 = sample_rgb(tb, px + shift + 7, py + 67);
                    let cc1 = sample_rgb(tc, px + shift + 83, py + 29);
                    let src = [0, 1, 2].map(|c| q8(ca1[c] * 0.35 + cb1[c] * 0.45 + cc1[c] * 0.20));
                    let bc = if zero_blend_const { [0.0; 4] } else { BLEND_CONSTS[(sref - 1) as usize] };
                    [0, 1, 2].map(|c| q8(src[c] * bc[c] + base[c] * (1.0 - bc[c])))
                }
            };
            off[(py * W + px) as usize] = final_off;
        }
    }

    let mut out = vec![[0u8; 3]; (W * H) as usize];
    for py in 0..H {
        for px in 0..W {
            let c_off = off[(py * W + px) as usize];
            let c_off2 = off[(((py + 24) % H) * W + (px + 32) % W) as usize];
            let ca = sample_rgb(ta, px + shift + 11, py + 7);
            let cb = sample_rgb(tb, px + shift + 29, py + 43);
            let rgb = [0, 1, 2].map(|c| clamp01(c_off[c] * 0.60 + c_off2[c] * 0.15 + ca[c] * 0.15 + cb[c] * 0.10));
            out[(py * W + px) as usize] = to_u8_rgb(rgb);
        }
    }
    out
}

pub fn reference_probe_frame() -> &'static [[u8; 3]] {
    static FRAME: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    FRAME.get_or_init(|| render_reference_with_opts(0, false, false))
}

pub fn verify(rgba: &[u8], chain_ok: bool) -> CheckSummary {
    let expected = reference_probe_frame();
    let tol = FullTestId::MultisamplerDynamicRop.spec().tolerance;
    verify_rgb_frame(tol, rgba, chain_ok, |x, y| expected[(y * W + x) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fan_geometry_covers_fourteen_tiles_and_fullscreen() {
        let g = geometry();
        assert_eq!(g.groups, [(1, 0, 4), (2, 4, 5), (3, 9, 5)]);
        assert_eq!(g.fullscreen_first, 14 * 6);
        assert_eq!(g.verts.len(), 15 * 6 * 4);
        assert_eq!(tex_a_pack32_bytes().len(), (TEX_SIZE * TEX_SIZE * 4) as usize);
        if cfg!(target_endian = "little") {
            assert_eq!(tex_a_pack32_bytes(), tex_a_rgba8());
        }
    }

    #[test]
    fn broken_dynamic_blend_constants_or_stencil_reference_fail_verification() {
        let to_rgba = |pixels: &[[u8; 3]]| -> Vec<u8> {
            let mut out = Vec::with_capacity(pixels.len() * 4);
            for p in pixels {
                out.extend_from_slice(p);
                out.push(255);
            }
            out
        };
        let clean = to_rgba(reference_probe_frame());
        let ok = verify(&clean, true);
        assert_eq!((ok.probes_passed, ok.probes_total, ok.max_delta), (307200, 307200, 0));

        let no_blend = to_rgba(&render_reference_with_opts(0, true, false));
        let bad_b = verify(&no_blend, true);
        assert!(bad_b.probes_passed < 150_000 && bad_b.max_delta > 25);

        let no_stencil = to_rgba(&render_reference_with_opts(0, false, true));
        let bad_s = verify(&no_stencil, true);
        assert!(bad_s.probes_passed < 150_000 && bad_s.max_delta > 25);

        // Single-pixel corruption outside any fixed probe set must be caught
        let mut one = clean;
        one[((241 * W + 321) * 4) as usize] ^= 0x80;
        let bad_one = verify(&one, true);
        assert_eq!((bad_one.probes_passed, bad_one.probes_total), (307199, 307200));
        let mm = bad_one.first_mismatch.unwrap();
        assert_eq!((mm.x, mm.y), (321, 241));
    }
}
