//! G11.8 `voxel_compact_instanced`: Rustcraft + Overeaten real-game hot path.
//!
//! Exercises in one offscreen RGBA8+Depth pass composited to the 4-FBO ring:
//! 1. Non-indexed terrain clusters (`glDrawArrays` / `vkCmdDraw`): 16 static chunk
//!    VBOs/VAOs + 2 freshly created and deleted dynamic chunk VBOs/VAOs every frame.
//!    GLES 3.0 uses the exact 12-byte unnormalized integer vertex layout
//!    (`SHORT×3, UBYTE×2, UBYTE×4`, `normalized = false`, `stride = 12`).
//!    Vulkan 1.0 uses mandatory integer vertex formats (`R16G16B16A16_SINT`,
//!    `R8G8_UINT`, `R8G8B8A8_UINT`, `stride = 16`).
//! 2. `flat` tile varying, `8×8` atlas texture lookup, and cutout alpha `discard`.
//! 3. 24 instanced boxes (`glDrawArraysInstanced` / `vkCmdDraw`) in the SAME
//!    offscreen render pass reading `gl_InstanceID` / `gl_InstanceIndex` to index
//!    `u_models[24]` and `u_colors[24]`.
//! 4. Full-frame pixel verification of all 307,200 pixels against an independent
//!    CPU model, including the alpha-blended top/bottom HUD overlay bars.

use crate::api::GraphicsApi;
use crate::cpu_ref::{clamp01, hash3, to_u8_rgb, verify_rgb_frame, CLEAR_BG, H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

pub const ATLAS_TILES: u32 = 8;
pub const TILE_PX: u32 = 8;
pub const ATLAS_SIZE: u32 = ATLAS_TILES * TILE_PX; // 64

pub const CHUNK_COLS: usize = 6;
pub const CHUNK_ROWS: usize = 3;
pub const TOTAL_CHUNKS: usize = CHUNK_COLS * CHUNK_ROWS; // 18
pub const STATIC_CHUNKS: usize = 16;
pub const CELLS_X: usize = 12;
pub const CELLS_Y: usize = 16;
pub const CELL_PX: i32 = 8;
pub const CHUNK_W: i32 = CELLS_X as i32 * CELL_PX; // 96
pub const CHUNK_H: i32 = CELLS_Y as i32 * CELL_PX; // 128
pub const ORIGIN_X: i32 = 32; // covers [32, 608)
pub const ORIGIN_Y: i32 = 48; // covers [48, 432)

pub const INST_COLS: usize = 6;
pub const INST_ROWS: usize = 4;
pub const INST_COUNT: usize = INST_COLS * INST_ROWS; // 24
pub const BOX_SZ: i32 = 24;
pub const CUBE_VERTS: usize = 36;
pub const CUBE_TRIS: usize = 12;

pub const HUD_TOP_RECT: [i32; 4] = [32, 448, 608, 472];
pub const HUD_BOT_RECT: [i32; 4] = [32, 8, 608, 32];
pub const HUD_TOP_COLOR: [u8; 4] = [32, 168, 224, 153];
pub const HUD_BOT_COLOR: [u8; 4] = [224, 148, 48, 153];

/// Exact 12-byte compact unnormalized integer vertex for GLES 3.0.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TerrainVert12 {
    pub pos: [i16; 3],
    pub tile: [u8; 2],
    pub attr: [u8; 4], // u_local(0..=8), v_local(0..=8), light(0..=255), flags(0=opaque, 1=cutout)
}

/// 16-byte mandatory Vulkan 1.0 integer vertex (`R16G16B16A16_SINT`, `R8G8_UINT`, `R8G8B8A8_UINT`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TerrainVert16 {
    pub pos: [i16; 4],
    pub tile: [u8; 2],
    pub pad: [u8; 2],
    pub attr: [u8; 4],
}

const _: () = assert!(std::mem::size_of::<TerrainVert12>() == 12);
const _: () = assert!(std::mem::size_of::<TerrainVert16>() == 16);

pub const VERTS_PER_CHUNK: usize = CELLS_X * CELLS_Y * 3 * 6; // 3,456
pub const TRIS_PER_CHUNK: usize = VERTS_PER_CHUNK / 3; // 1,152
pub const TERRAIN_TRIS: usize = TOTAL_CHUNKS * TRIS_PER_CHUNK; // 20,736
pub const TOTAL_TRIS_PER_PASS: usize = TERRAIN_TRIS + INST_COUNT * CUBE_TRIS + 2 + 4; // 21,030

pub fn mtris_per_pass() -> f64 {
    TOTAL_TRIS_PER_PASS as f64 / 1e6
}

#[inline]
pub fn atlas_texel(x: u32, y: u32) -> [u8; 4] {
    let tx = x / TILE_PX;
    let ty = y / TILE_PX;
    let lx = x % TILE_PX;
    let ly = y % TILE_PX;
    let base_r = 45 + (hash3(tx, ty, 701) * 190.0) as u32;
    let base_g = 45 + (hash3(tx, ty, 702) * 190.0) as u32;
    let base_b = 45 + (hash3(tx, ty, 703) * 190.0) as u32;
    let jit = ((lx.wrapping_mul(17) ^ ly.wrapping_mul(31)) & 31) as i32 - 16;
    let ch = |b: u32, o: i32| (b as i32 + jit + o).clamp(20, 245) as u8;
    if ty < 6 {
        let rim = if lx == 0 || ly == 0 || lx == 7 || ly == 7 { -24 } else { 10 };
        [ch(base_r, rim), ch(base_g, rim), ch(base_b, rim), 255]
    } else if ty == 6 {
        // Cutout layer 1: crisp center cross-hatch holes
        let hole = (2..6).contains(&lx) && (2..6).contains(&ly) && (lx + ly).is_multiple_of(2);
        if hole {
            [0, 0, 0, 0]
        } else {
            [ch(base_r, 12), ch(base_g, 20), ch(base_b, 8), 255]
        }
    } else {
        // Cutout layer 2: wide inner window hole so layers 0 and 1 remain clearly visible
        let hole = (1..7).contains(&lx) && (1..7).contains(&ly);
        if hole {
            [0, 0, 0, 0]
        } else {
            [ch(base_r, 25), ch(base_g, 5), ch(base_b, 20), 255]
        }
    }
}

pub fn atlas_rgba() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((ATLAS_SIZE * ATLAS_SIZE * 4) as usize);
        for y in 0..ATLAS_SIZE {
            for x in 0..ATLAS_SIZE {
                out.extend_from_slice(&atlas_texel(x, y));
            }
        }
        out
    })
}

#[derive(Clone, Copy)]
struct CellLayer {
    z: i16,
    tile: [u8; 2],
    light: u8,
    flags: u8,
}

#[inline]
fn cell_layers(cc: usize, cr: usize, cx: usize, cy: usize, dynamic_shift: u8) -> [CellLayer; 3] {
    let sh = dynamic_shift as usize;
    let l0 = CellLayer {
        z: 850,
        tile: [((cc + cx + sh) % 8) as u8, ((cr * 2 + cy) % 6) as u8],
        light: (150 + ((cx * 7 + cy * 11 + cc * 13 + sh * 9) % 105)) as u8,
        flags: 0,
    };
    let l1 = CellLayer {
        z: 650,
        tile: [((cc * 3 + cx + sh) % 8) as u8, 6],
        light: (175 + ((cx * 5 + cy * 13 + cr * 17 + sh * 5) % 80)) as u8,
        flags: 1,
    };
    let l2 = CellLayer {
        z: 450,
        tile: [((cr * 5 + cx * 2 + cy + sh) % 8) as u8, 7],
        light: (190 + ((cx * 9 + cy * 3 + cc * 7 + sh * 3) % 65)) as u8,
        flags: 1,
    };
    [l0, l1, l2]
}

fn build_chunk_raw(chunk_idx: usize, dynamic_shift: u8) -> Vec<TerrainVert12> {
    let cc = chunk_idx % CHUNK_COLS;
    let cr = chunk_idx / CHUNK_COLS;
    let ox = ORIGIN_X + cc as i32 * CHUNK_W;
    let oy = ORIGIN_Y + cr as i32 * CHUNK_H;
    let mut out = Vec::with_capacity(VERTS_PER_CHUNK);
    for cy in 0..CELLS_Y {
        for cx in 0..CELLS_X {
            let x0 = (ox + cx as i32 * CELL_PX) as i16;
            let x1 = (ox + (cx as i32 + 1) * CELL_PX) as i16;
            let y0 = (oy + cy as i32 * CELL_PX) as i16;
            let y1 = (oy + (cy as i32 + 1) * CELL_PX) as i16;
            let layers = cell_layers(cc, cr, cx, cy, dynamic_shift);
            for l in layers {
                let corners = [(x0, y0, 0u8, 0u8), (x1, y0, 8, 0), (x1, y1, 8, 8), (x0, y1, 0, 8)];
                for &idx in &[0usize, 1, 2, 0, 2, 3] {
                    let (px, py, u, v) = corners[idx];
                    out.push(TerrainVert12 { pos: [px, py, l.z], tile: l.tile, attr: [u, v, l.light, l.flags] });
                }
            }
        }
    }
    out
}

pub fn chunk_verts_12(chunk_idx: usize, dynamic_shift: u8) -> Vec<TerrainVert12> {
    build_chunk_raw(chunk_idx, dynamic_shift)
}

pub fn chunk_verts_16(chunk_idx: usize, dynamic_shift: u8) -> Vec<TerrainVert16> {
    build_chunk_raw(chunk_idx, dynamic_shift)
        .into_iter()
        .map(|v| TerrainVert16 { pos: [v.pos[0], v.pos[1], v.pos[2], 0], tile: v.tile, pad: [0, 0], attr: v.attr })
        .collect()
}

/// Unit cube `[0, 1]^3` with 36 vertices (front face at `z = 0.0`, back at `z = 1.0`).
pub fn cube_verts() -> &'static [[f32; 3]] {
    static V: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    V.get_or_init(|| {
        vec![
            // Front (z = 0)
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            // Back (z = 1)
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            // Left (x = 0)
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            // Right (x = 1)
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            // Bottom (y = 0)
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            // Top (y = 1)
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    })
}

#[inline]
pub fn box_rect(inst: usize) -> [i32; 4] {
    let c = (inst % INST_COLS) as i32;
    let r = (inst / INST_COLS) as i32;
    let x0 = 68 + c * 96;
    let y0 = 80 + r * 88;
    [x0, y0, x0 + BOX_SZ, y0 + BOX_SZ]
}

/// Column-major mat4 mapping unit cube `[0, 1]^3` -> NDC box with front at `z = 0.20`, back at `z = 0.32`.
pub fn inst_models() -> [[f32; 16]; INST_COUNT] {
    let mut out = [[0.0f32; 16]; INST_COUNT];
    for (i, m) in out.iter_mut().enumerate() {
        let [x0, y0, x1, y1] = box_rect(i);
        let nx0 = x0 as f32 / (W as f32 * 0.5) - 1.0;
        let nx1 = x1 as f32 / (W as f32 * 0.5) - 1.0;
        let ny0 = y0 as f32 / (H as f32 * 0.5) - 1.0;
        let ny1 = y1 as f32 / (H as f32 * 0.5) - 1.0;
        let sx = nx1 - nx0;
        let sy = ny1 - ny0;
        let sz = 0.12f32;
        *m = [sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, sz, 0.0, nx0, ny0, 0.20, 1.0];
    }
    out
}

pub fn inst_colors(phase: f32) -> [[f32; 4]; INST_COUNT] {
    let mut out = [[0.0f32; 4]; INST_COUNT];
    for (i, col) in out.iter_mut().enumerate() {
        let r = clamp01(0.20 + 0.72 * hash3(i as u32, 801, 1) + phase);
        let g = clamp01(0.20 + 0.72 * hash3(i as u32, 802, 1) - 0.5 * phase);
        let b = clamp01(0.20 + 0.72 * hash3(i as u32, 803, 1) + 0.25 * phase);
        *col = [r, g, b, 1.0];
    }
    out
}

fn terrain_pixel_at(px: i32, py: i32, dynamic_shift: u8) -> [f32; 3] {
    if px < ORIGIN_X || px >= ORIGIN_X + CHUNK_COLS as i32 * CHUNK_W {
        return [CLEAR_BG[0] as f32 / 255.0, CLEAR_BG[1] as f32 / 255.0, CLEAR_BG[2] as f32 / 255.0];
    }
    if py < ORIGIN_Y || py >= ORIGIN_Y + CHUNK_ROWS as i32 * CHUNK_H {
        return [CLEAR_BG[0] as f32 / 255.0, CLEAR_BG[1] as f32 / 255.0, CLEAR_BG[2] as f32 / 255.0];
    }
    let rx = px - ORIGIN_X;
    let ry = py - ORIGIN_Y;
    let cc = (rx / CHUNK_W) as usize;
    let cr = (ry / CHUNK_H) as usize;
    let chunk_idx = cr * CHUNK_COLS + cc;
    let shift = if chunk_idx >= STATIC_CHUNKS { dynamic_shift } else { 0 };
    let cx = ((rx % CHUNK_W) / CELL_PX) as usize;
    let cy = ((ry % CHUNK_H) / CELL_PX) as usize;
    let lx = (rx % CELL_PX) as u32;
    let ly = (ry % CELL_PX) as u32;

    let layers = cell_layers(cc, cr, cx, cy, shift);
    // Front to back: layer 2 (z=450), layer 1 (z=650), layer 0 (z=850)
    for l in [layers[2], layers[1], layers[0]] {
        let ax = l.tile[0] as u32 * TILE_PX + lx;
        let ay = l.tile[1] as u32 * TILE_PX + ly;
        let tc = atlas_texel(ax, ay);
        if l.flags != 0 && tc[3] < 128 {
            continue;
        }
        let lit = 0.35 + 0.65 * (l.light as f32 / 255.0);
        return [tc[0] as f32 / 255.0 * lit, tc[1] as f32 / 255.0 * lit, tc[2] as f32 / 255.0 * lit];
    }
    [CLEAR_BG[0] as f32 / 255.0, CLEAR_BG[1] as f32 / 255.0, CLEAR_BG[2] as f32 / 255.0]
}

fn hud_blend(dst: [u8; 3], rect: [i32; 4], col: [u8; 4], px: i32, py: i32) -> [u8; 3] {
    if px >= rect[0] && px < rect[2] && py >= rect[1] && py < rect[3] {
        let a = col[3] as f32 / 255.0;
        [0, 1, 2].map(|c| {
            let v = col[c] as f32 * a + dst[c] as f32 * (1.0 - a);
            v.round().clamp(0.0, 255.0) as u8
        })
    } else {
        dst
    }
}

pub fn render_reference_frame(dynamic_shift: u8, phase: f32) -> Vec<[u8; 3]> {
    let colors = inst_colors(phase);
    let mut out = vec![[0u8; 3]; (W * H) as usize];
    for py in 0..H {
        for px in 0..W {
            let mut rgb_f = terrain_pixel_at(px, py, dynamic_shift);
            for (i, c) in colors.iter().enumerate() {
                let [x0, y0, x1, y1] = box_rect(i);
                if px >= x0 && px < x1 && py >= y0 && py < y1 {
                    rgb_f = [c[0], c[1], c[2]];
                    break;
                }
            }
            let mut u = to_u8_rgb(rgb_f);
            u = hud_blend(u, HUD_TOP_RECT, HUD_TOP_COLOR, px, py);
            u = hud_blend(u, HUD_BOT_RECT, HUD_BOT_COLOR, px, py);
            out[(py * W + px) as usize] = u;
        }
    }
    out
}

pub fn reference_probe_frame() -> &'static [[u8; 3]] {
    static FRAME: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    FRAME.get_or_init(|| render_reference_frame(0, 0.0))
}

pub fn verify(rgba: &[u8], chain_ok: bool, api: GraphicsApi) -> CheckSummary {
    let expected = reference_probe_frame();
    let tol = FullTestId::VoxelCompactInstanced.tolerance_for(api);
    verify_rgb_frame(tol, rgba, chain_ok, |x, y| expected[(y * W + x) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_vertex_sizes_and_counts_match_spec() {
        assert_eq!(std::mem::size_of::<TerrainVert12>(), 12);
        assert_eq!(std::mem::size_of::<TerrainVert16>(), 16);
        let c12 = chunk_verts_12(0, 0);
        let c16 = chunk_verts_16(17, 3);
        assert_eq!(c12.len(), VERTS_PER_CHUNK);
        assert_eq!(c16.len(), VERTS_PER_CHUNK);
        assert_eq!(TERRAIN_TRIS, 20_736);
        assert_eq!(cube_verts().len(), CUBE_VERTS);
    }

    #[test]
    fn cutout_layers_dynamic_chunks_and_instances_are_all_visible() {
        let f0 = render_reference_frame(0, 0.0);
        let f1 = render_reference_frame(5, 0.0);
        let f2 = render_reference_frame(0, 0.15);

        let dyn_diff: usize = f0.iter().zip(&f1).filter(|(a, b)| a != b).count();
        assert!(dyn_diff > 10_000, "dynamic chunks must change visibly ({dyn_diff} px)");

        let inst_diff: usize = f0.iter().zip(&f2).filter(|(a, b)| a != b).count();
        assert!(inst_diff == INST_COUNT * (BOX_SZ * BOX_SZ) as usize, "inst_diff={inst_diff}");

        // Cutout layer 2 window must reveal layer 1 / layer 0 pixels inside a cell
        let px_corner = f0[((ORIGIN_Y) * W + ORIGIN_X) as usize];
        let px_center = f0[((ORIGIN_Y + 3) * W + ORIGIN_X + 3) as usize];
        assert_ne!(px_corner, px_center, "cutout discard must expose underlying layer");
    }

    #[test]
    fn verifier_accepts_reference_and_rejects_missing_instances() {
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for p in reference_probe_frame() {
            rgba.extend_from_slice(p);
            rgba.push(255);
        }
        let ok = verify(&rgba, true, GraphicsApi::Gles3);
        assert_eq!((ok.probes_passed, ok.probes_total, ok.max_delta), (307_200, 307_200, 0));

        // Corrupt one instanced box
        let [x0, y0, x1, y1] = box_rect(7);
        let mut bad = rgba.clone();
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * W + x) * 4) as usize;
                bad[i] = 0;
                bad[i + 1] = 0;
                bad[i + 2] = 0;
            }
        }
        let res = verify(&bad, true, GraphicsApi::Vulkan);
        assert!(res.probes_passed < 307_200);
    }
}
