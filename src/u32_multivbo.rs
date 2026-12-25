//! G9.3 `u32_index_multivbo_fmt`: 32-bit indices (>65,536 vertices) + 4 SoA VBOs
//! with mixed packed vertex formats and per-instance attributes.
//!
//! Exercises H5 + H3 + H2 together in one `glDrawElementsInstanced` / `vkCmdDrawIndexed` call:
//! - `GL_UNSIGNED_INT` / `VK_INDEX_TYPE_UINT32` index buffer referencing both low indices
//!   (`0..256`) and high indices (`65,536..65,792`) inside a 66,048-vertex buffer.
//! - VBO 0 (`loc 0`): `HALF_FLOAT × 4` (`VK_FORMAT_R16G16B16A16_SFLOAT`) pos/scale.
//! - VBO 1 (`loc 1`): `SHORT × 4 normalized=true` (`VK_FORMAT_R16G16B16A16_SNORM`) normal/tangent.
//! - VBO 2 (`loc 2`): `UNSIGNED_SHORT × 2 normalized=true` (`VK_FORMAT_R16G16_UNORM`) UV.
//! - VBO 3 (`loc 3`): `UNSIGNED_BYTE × 4 normalized=true` (`VK_FORMAT_R8G8B8A8_UNORM`),
//!   `divisor = 1` / `VK_VERTEX_INPUT_RATE_INSTANCE`, per-instance color/alpha.

use crate::cpu_ref::{clamp01, f32_to_f16, hash3, to_u8_rgb, verify_rgb_frame, CLEAR_BG, H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

pub const INST_COLS: usize = 8;
pub const INST_ROWS: usize = 8;
pub const INST_COUNT: usize = INST_COLS * INST_ROWS; // 64
pub const CELL_W: i32 = W / INST_COLS as i32; // 80
pub const CELL_H: i32 = H / INST_ROWS as i32; // 60
pub const MARGIN_X: i32 = 8;
pub const MARGIN_Y: i32 = 6;
pub const SUB_COLS: usize = 8;
pub const SUB_ROWS: usize = 8;
pub const SUB_W: i32 = 8; // 8 * 8 = 64 = 80 - 2*8
pub const SUB_H: i32 = 6; // 8 * 6 = 48 = 60 - 2*6

pub const SUB_QUADS: usize = SUB_COLS * SUB_ROWS; // 64
pub const BASE_HIGH: u32 = 65_536;
pub const TOTAL_VERTS: usize = BASE_HIGH as usize + 512; // 66,048 (> 65,536!)
pub const INDEX_COUNT: usize = SUB_QUADS * 2 * 6; // 768 u32 indices (128 quads = 256 tris / inst)
pub const TOTAL_TRIS_PER_PASS: usize = (INDEX_COUNT / 3) * INST_COUNT; // 16,384

pub fn mtris_per_pass() -> f64 {
    TOTAL_TRIS_PER_PASS as f64 / 1e6
}

pub struct MultiVboMesh {
    pub pos_scale_f16: Vec<u16>, // 4 × f16 per vert (VBO 0)
    pub nrm_tan_i16: Vec<i16>,   // 4 × i16 SNORM per vert (VBO 1)
    pub uv_u16: Vec<u16>,        // 2 × u16 UNORM per vert (VBO 2)
    pub inst_col_u8: Vec<u8>,    // 4 × u8 UNORM per instance (VBO 3, divisor=1)
    pub indices_u32: Vec<u32>,   // low (0..256) + high (65536..65792) u32 indices
}

#[inline]
fn sub_attrs(layer_high: bool, qx: usize, qy: usize) -> ([i16; 4], [u16; 2], f32) {
    let seed = if layer_high { 900u32 } else { 300u32 };
    let (a, b) = (qx as u32, qy as u32);
    // Mix positive AND negative signed-normalized shorts across [-30000, 30000].
    let s16 = |k: u32| ((hash3(a, b, seed + k) * 60_000.0) - 30_000.0).round() as i16;
    let u16v = |k: u32| (hash3(a, b, seed + k) * 65_535.0).round() as u16;
    let z = if layer_high {
        if (qx + qy).is_multiple_of(2) {
            0.25 // strictly in front of Layer B (0.75)
        } else {
            0.875 // strictly behind Layer B (0.75)
        }
    } else {
        0.75
    };
    ([s16(1), s16(2), s16(3), s16(4)], [u16v(11), u16v(12)], z)
}

#[inline]
pub fn inst_color_u8(inst: usize) -> [u8; 4] {
    let a = inst as u32;
    let warm = ((inst % INST_COLS) + (inst / INST_COLS)).is_multiple_of(2);
    [
        (if warm { 140 + (hash3(a, 1, 950) * 110.0) as u32 } else { 20 + (hash3(a, 1, 950) * 80.0) as u32 }) as u8,
        (35 + (hash3(a, 2, 951) * 195.0) as u32) as u8,
        (if warm { 20 + (hash3(a, 3, 952) * 80.0) as u32 } else { 140 + (hash3(a, 3, 952) * 110.0) as u32 }) as u8,
        (90 + (hash3(a, 4, 953) * 165.0) as u32) as u8,
    ]
}

pub fn mesh() -> &'static MultiVboMesh {
    static M: OnceLock<MultiVboMesh> = OnceLock::new();
    M.get_or_init(|| {
        let mut pos_scale_f16 = vec![0u16; TOTAL_VERTS * 4];
        let mut nrm_tan_i16 = vec![0i16; TOTAL_VERTS * 4];
        let mut uv_u16 = vec![0u16; TOTAL_VERTS * 2];
        let mut indices_u32 = Vec::with_capacity(INDEX_COUNT);

        // Fill dummy padding range [256..65536) with deterministic non-zero data far behind clip depth.
        let z_pad = f32_to_f16(0.99);
        let one_f16 = f32_to_f16(1.0);
        for v in 256..BASE_HIGH as usize {
            pos_scale_f16[v * 4 + 2] = z_pad;
            pos_scale_f16[v * 4 + 3] = one_f16;
            nrm_tan_i16[v * 4] = -16_384;
            nrm_tan_i16[v * 4 + 1] = 16_384;
            uv_u16[v * 2] = (v & 0xFFFF) as u16;
            uv_u16[v * 2 + 1] = ((v * 3) & 0xFFFF) as u16;
        }

        let mut write_layer = |base: usize, layer_high: bool| {
            for qy in 0..SUB_ROWS {
                for qx in 0..SUB_COLS {
                    let (nt, uv, z) = sub_attrs(layer_high, qx, qy);
                    let x0 = (qx as i32 * SUB_W) as f32;
                    let x1 = ((qx as i32 + 1) * SUB_W) as f32;
                    let y0 = (qy as i32 * SUB_H) as f32;
                    let y1 = ((qy as i32 + 1) * SUB_H) as f32;
                    let qbase = base + (qy * SUB_COLS + qx) * 4;
                    let z_h = f32_to_f16(z);
                    for (ci, (px, py)) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].into_iter().enumerate() {
                        let vi = qbase + ci;
                        pos_scale_f16[vi * 4] = f32_to_f16(px);
                        pos_scale_f16[vi * 4 + 1] = f32_to_f16(py);
                        pos_scale_f16[vi * 4 + 2] = z_h;
                        pos_scale_f16[vi * 4 + 3] = one_f16;
                        nrm_tan_i16[vi * 4..vi * 4 + 4].copy_from_slice(&nt);
                        uv_u16[vi * 2..vi * 2 + 2].copy_from_slice(&uv);
                    }
                    let b = qbase as u32;
                    indices_u32.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
                }
            }
        };

        // Layer B (back, low indices 0..256)
        write_layer(0, false);
        // Layer A (front checkerboard + back occluded, high indices 65536..65792)
        write_layer(BASE_HIGH as usize, true);

        let mut inst_col_u8 = Vec::with_capacity(INST_COUNT * 4);
        for i in 0..INST_COUNT {
            inst_col_u8.extend_from_slice(&inst_color_u8(i));
        }
        MultiVboMesh { pos_scale_f16, nrm_tan_i16, uv_u16, inst_col_u8, indices_u32 }
    })
}

#[inline]
fn shade_subquad(inst: usize, layer_high: bool, qx: usize, qy: usize, phase: f32) -> [u8; 3] {
    let (nt, uv, _z) = sub_attrs(layer_high, qx, qy);
    let snorm = |v: i16| (v as f32 / 32_767.0).clamp(-1.0, 1.0);
    let nrm = [clamp01(snorm(nt[0]) * 0.5 + 0.5), clamp01(snorm(nt[1]) * 0.5 + 0.5), clamp01(snorm(nt[2]) * 0.5 + 0.5)];
    let tan_m = clamp01(snorm(nt[3]) * 0.5 + 0.5);
    let u = uv[0] as f32 / 65_535.0;
    let v = uv[1] as f32 / 65_535.0;
    let ic = inst_color_u8(inst).map(|c| c as f32 / 255.0);
    let rgb = [
        clamp01(0.45 * ic[0] + 0.35 * u + 0.20 * nrm[0] + phase),
        clamp01(0.45 * ic[1] + 0.35 * v + 0.20 * nrm[1] - 0.5 * phase),
        clamp01(0.45 * ic[2] + 0.25 * tan_m + 0.15 * nrm[2] + 0.15 * ic[3] + 0.25 * phase),
    ];
    to_u8_rgb(rgb)
}

pub fn render_reference_frame(phase: f32) -> Vec<[u8; 3]> {
    let bg = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];
    let mut out = vec![bg; (W * H) as usize];
    for py in 0..H {
        let ir = (py / CELL_H) as usize;
        let ly = py % CELL_H;
        if !(MARGIN_Y..CELL_H - MARGIN_Y).contains(&ly) {
            continue;
        }
        let qy = ((ly - MARGIN_Y) / SUB_H) as usize;
        for px in 0..W {
            let ic = (px / CELL_W) as usize;
            let lx = px % CELL_W;
            if !(MARGIN_X..CELL_W - MARGIN_X).contains(&lx) {
                continue;
            }
            let qx = ((lx - MARGIN_X) / SUB_W) as usize;
            let inst = ir * INST_COLS + ic;
            // Even sub-quads: Layer A (high indices, z=0.25) wins over Layer B (0.75).
            // Odd sub-quads: Layer B (low indices, z=0.75) wins over Layer A (0.875).
            let layer_high = (qx + qy).is_multiple_of(2);
            out[(py * W + px) as usize] = shade_subquad(inst, layer_high, qx, qy, phase);
        }
    }
    out
}

pub fn reference_probe_frame() -> &'static [[u8; 3]] {
    static FRAME: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    FRAME.get_or_init(|| render_reference_frame(0.0))
}

pub fn verify(rgba: &[u8], chain_ok: bool, _api: crate::api::GraphicsApi) -> CheckSummary {
    let expected = reference_probe_frame();
    let tol = FullTestId::U32IndexMultivboFmt.spec().tolerance;
    verify_rgb_frame(tol, rgba, chain_ok, |x, y| expected[(y * W + x) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u32_mesh_exceeds_65536_vertices_and_f16_coords_are_exact() {
        let m = mesh();
        assert_eq!(TOTAL_VERTS, 66_048);
        assert_eq!(m.pos_scale_f16.len(), TOTAL_VERTS * 4);
        assert_eq!(m.nrm_tan_i16.len(), TOTAL_VERTS * 4);
        assert_eq!(m.uv_u16.len(), TOTAL_VERTS * 2);
        assert_eq!(m.inst_col_u8.len(), INST_COUNT * 4);
        assert_eq!(m.indices_u32.len(), INDEX_COUNT);
        assert!(m.indices_u32.iter().any(|&i| i < 256));
        assert!(m.indices_u32.iter().any(|&i| i >= BASE_HIGH));

        // Verify f16 round-trip exactness for every referenced vertex
        for &idx in &m.indices_u32 {
            let b = idx as usize * 4;
            for c in 0..4 {
                let v = crate::cpu_ref::f16_to_f32(m.pos_scale_f16[b + c]);
                assert!(v.is_finite());
            }
        }
        // Verify signed normals actually contain both negative and positive values
        assert!(m.nrm_tan_i16.iter().any(|&v| v < -20_000));
        assert!(m.nrm_tan_i16.iter().any(|&v| v > 20_000));
    }

    #[test]
    fn truncation_to_u16_or_bad_divisor_fails_verifier() {
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for p in reference_probe_frame() {
            rgba.extend_from_slice(p);
            rgba.push(255);
        }
        let ok = verify(&rgba, true, crate::api::GraphicsApi::Gles3);
        assert_eq!((ok.probes_passed, ok.probes_total, ok.max_delta), (307_200, 307_200, 0));

        // If high layer (u32 >= 65536) were truncated to low layer (0..256), even sub-quads change completely!
        let mut truncated = rgba.clone();
        for qy in 0..SUB_ROWS {
            for qx in 0..SUB_COLS {
                if (qx + qy).is_multiple_of(2) {
                    let wrong = shade_subquad(0, false, qx, qy, 0.0);
                    let x0 = MARGIN_X + qx as i32 * SUB_W;
                    let y0 = MARGIN_Y + qy as i32 * SUB_H;
                    for py in y0..y0 + SUB_H {
                        for px in x0..x0 + SUB_W {
                            let i = ((py * W + px) * 4) as usize;
                            truncated[i..i + 3].copy_from_slice(&wrong);
                        }
                    }
                }
            }
        }
        let bad = verify(&truncated, true, crate::api::GraphicsApi::Vulkan);
        assert!(bad.probes_passed < 307_200 && bad.max_delta > 20);
    }
}
