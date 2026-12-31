//! G13 "API commands": what the frames of its seven workloads have to look
//! like. All shapes lie on whole pixels and all colors are bytes, so a driver
//! has no room for rounding.
//!
//! The y axis starts at the first row that a readback returns. That is the
//! bottom row in OpenGL and the top row in Vulkan, and clip space -1 in both.

use crate::cpu_ref::{hash3, verify_rgb_frame, CLEAR_BG, H, W};
use crate::cpu_ref_g12::{etc2_texel, etc2_texture_bytes};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

const BG: [u8; 3] = [CLEAR_BG[0], CLEAR_BG[1], CLEAR_BG[2]];

pub fn verify(id: FullTestId, rgba: &[u8], chain_ok: bool) -> CheckSummary {
    let pixel = match id {
        FullTestId::ApiCommands => turned_pixel,
        FullTestId::ProgramPipeline => pipeline_pixel,
        FullTestId::TexLayerUpdate => layers_pixel,
        FullTestId::FboMsTexture => samples_pixel,
        FullTestId::DrawIndirect => indirect_pixel,
        FullTestId::QueryFence => query_pixel,
        FullTestId::TexelBuffer => texel_pixel,
        _ => unreachable!("{} is not a G13 test", id.key()),
    };
    verify_rgb_frame(id.spec().tolerance, rgba, chain_ok, pixel)
}

// ---- A grid of small shapes, for the workloads with many draws ----

pub const COLS: i32 = 32;
pub const ROWS: i32 = 24;
pub const CELLS: usize = (COLS * ROWS) as usize;
/// Side length of a cell.
pub const CELL: i32 = 20;
/// Passes shift the colors by up to this many cells, so that they differ.
pub const SHIFTS: usize = 16;

/// The colors of the cells, and some more for shifted passes.
pub fn cell_colors() -> &'static [[u8; 3]] {
    static COLORS: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    COLORS.get_or_init(|| {
        let byte = |i: usize, k| (56.0 + hash3(i as u32, k, 1300) * 199.0) as u8;
        (0..CELLS + SHIFTS).map(|i| [byte(i, 1), byte(i, 2), byte(i, 3)]).collect()
    })
}

pub fn unit(c: [u8; 3]) -> [f32; 4] {
    [f32::from(c[0]) / 255.0, f32::from(c[1]) / 255.0, f32::from(c[2]) / 255.0, 1.0]
}

/// The cell of a pixel, and where in it the pixel is.
fn cell_at(x: i32, y: i32) -> (usize, i32, i32) {
    ((y / CELL * COLS + x / CELL) as usize, x % CELL, y % CELL)
}

/// Shapes made of the quarters of a square of 16 by 16 pixels: three quarters,
/// all four, two that touch at a corner, and two side by side.
pub const SHAPES: [[bool; 4]; 4] =
    [[true, true, true, false], [true; 4], [true, false, false, true], [true, true, false, false]];

/// Whether a shape covers a pixel, given from the middle of the square.
fn covers(shape: usize, x: i32, y: i32) -> bool {
    (-8..8).contains(&x) && (-8..8).contains(&y) && SHAPES[shape][(y >= 0) as usize * 2 + (x >= 0) as usize]
}

/// Two triangles for each quarter of a shape, in pixels from the middle.
pub fn shape_vertices(shape: usize) -> Vec<[i16; 2]> {
    let mut out = Vec::new();
    for (q, _) in SHAPES[shape].iter().enumerate().filter(|(_, on)| **on) {
        let (x, y) = (if q % 2 == 1 { 0 } else { -8 }, if q / 2 == 1 { 0 } else { -8 });
        out.extend([[x, y], [x + 8, y], [x, y + 8], [x, y + 8], [x + 8, y], [x + 8, y + 8]]);
    }
    out
}

// ---- api_commands: a draw for each cell, with its own uniforms ----

/// The matrix for some quarter turns, column by column.
pub fn turn(quarters: usize) -> [f32; 4] {
    [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, -1.0, 0.0], [-1.0, 0.0, 0.0, -1.0], [0.0, -1.0, 1.0, 0.0]][quarters % 4]
}

fn turned_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = cell_at(x, y);
    // Back to where the pixel was before the turn. Its center is half a pixel further.
    let (mut x, mut y) = (x - CELL / 2, y - CELL / 2);
    for _ in 0..cell % 4 {
        (x, y) = (y, -x - 1);
    }
    if covers(0, x, y) {
        cell_colors()[cell]
    } else {
        BG
    }
}

// ---- program_pipeline: 4 vertex and 6 fragment programs in all combinations ----

/// What each vertex program covers in a cell: x and y of two corners.
pub const PIPELINE_RECTS: [[i32; 4]; 4] = [[2, 2, 18, 18], [2, 2, 10, 18], [2, 10, 18, 18], [6, 6, 14, 14]];
/// What each fragment program checks at the pixel `p`. The others show the
/// color with its channels moved on by one.
pub const PIPELINE_PATTERNS: [&str; 6] = [
    "true",
    "((p.x / 4) + (p.y / 4)) % 2 == 0",
    "(p.y / 2) % 2 == 0",
    "(p.x / 2) % 2 == 0",
    "((p.x + p.y) / 4) % 2 == 0",
    "false",
];

/// The vertex and the fragment program of a cell.
pub fn pipeline_programs(cell: usize) -> (usize, usize) {
    (cell / 7 % 4, cell % 6)
}

fn pipeline_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, cx, cy) = cell_at(x, y);
    let (vs, fs) = pipeline_programs(cell);
    let [x0, y0, x1, y1] = PIPELINE_RECTS[vs];
    if !(x0..x1).contains(&cx) || !(y0..y1).contains(&cy) {
        return BG;
    }
    let on = match fs {
        0 => true,
        1 => (x / 4 + y / 4) % 2 == 0,
        2 => (y / 2) % 2 == 0,
        3 => (x / 2) % 2 == 0,
        4 => ((x + y) / 4) % 2 == 0,
        _ => false,
    };
    let [r, g, b] = cell_colors()[cell];
    if on {
        [r, g, b]
    } else {
        [g, b, r]
    }
}

// ---- draw_indirect: arguments, vertices and instances from buffers ----

/// Each draw shows two cells.
pub const INDIRECT_DRAWS: usize = CELLS / 2;

pub fn indirect_shape(draw: usize) -> usize {
    draw / 3 % 4
}

/// The first vertex and the number of vertices of each shape in a buffer with all of them.
pub fn indirect_ranges() -> [(u32, u32); 4] {
    let mut first = 0;
    std::array::from_fn(|shape| {
        let count = shape_vertices(shape).len() as u32;
        first += count;
        (first - count, count)
    })
}

/// Arguments for a draw without and with indices, for each shape. The first
/// four numbers belong to nobody.
pub fn indirect_arguments() -> Vec<u32> {
    let mut out = vec![99; 4];
    for (first, count) in indirect_ranges() {
        out.extend([count, 2, first, 0]);
    }
    for (first, count) in indirect_ranges() {
        out.extend([count, 2, first, first, 0]);
    }
    out
}

/// Where the arguments of a shape start, in bytes.
pub fn indirect_offset(shape: usize, indexed: bool) -> usize {
    4 * if indexed { 20 + shape * 5 } else { 4 + shape * 4 }
}

/// Every shape from its last vertex to its first one.
pub fn indirect_indices() -> Vec<u16> {
    indirect_ranges().iter().flat_map(|&(_, count)| (0..count as u16).rev()).collect()
}

/// For each cell its place as two 16-bit numbers, and its color.
pub fn indirect_instances() -> Vec<u8> {
    let mut out = Vec::with_capacity(CELLS * 8);
    for (cell, [r, g, b]) in cell_colors()[..CELLS].iter().enumerate() {
        let (x, y) = (cell as i16 % COLS as i16, cell as i16 / COLS as i16);
        out.extend(x.to_ne_bytes());
        out.extend(y.to_ne_bytes());
        out.extend([*r, *g, *b, 255]);
    }
    out
}

fn indirect_pixel(x: i32, y: i32) -> [u8; 3] {
    let (cell, x, y) = cell_at(x, y);
    if covers(indirect_shape(cell / 2), x - CELL / 2, y - CELL / 2) {
        cell_colors()[cell]
    } else {
        BG
    }
}

// ---- tex_layer_update: layers that are uploaded, cleared and copied ----

/// Side length of a layer, and of the part of it that one update replaces.
pub const LAYER: usize = 128;
pub const TILE: usize = 32;
pub const UPLOADED_LAYERS: usize = 8;
/// Two layers of one texture are cleared, and two of another one copied from them.
pub const DRAWN_LAYERS: usize = 4;

/// Texels that a pass writes into layers and reads from them, in millions.
pub fn layers_mtexels() -> f64 {
    let uploaded = UPLOADED_LAYERS * TILE * TILE;
    (uploaded + DRAWN_LAYERS * LAYER * LAYER + (W * H) as usize) as f64 / 1e6
}

/// The place in the ETC2 picture of 256 by 256 texels that a texel of a layer shows.
fn layer_source(layer: usize, version: usize, x: usize, y: usize) -> (usize, usize) {
    ((x + layer * 20 + version * 12) % 256, (y + layer * 44 + version * 28) % 256)
}

/// A square of a layer as ETC2 blocks, or as RGBA texels.
pub fn layer_data(etc2: bool, layer: usize, version: usize, [x, y]: [usize; 2], size: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(if etc2 { size * size / 2 } else { size * size * 4 });
    if etc2 {
        for row in (y..y + size).step_by(4) {
            for col in (x..x + size).step_by(4) {
                let (sx, sy) = layer_source(layer, version, col, row);
                let at = (sy / 4 * 64 + sx / 4) * 8;
                out.extend_from_slice(&etc2_texture_bytes()[at..at + 8]);
            }
        }
    } else {
        for (row, col) in (y..y + size).flat_map(|row| (x..x + size).map(move |col| (row, col))) {
            let (sx, sy) = layer_source(layer, version, col, row);
            let [r, g, b] = etc2_picture()[sy * 256 + sx];
            out.extend([r, g, b, 255]);
        }
    }
    out
}

fn etc2_picture() -> &'static [[u8; 3]] {
    static PICTURE: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    PICTURE.get_or_init(|| (0..256 * 256).map(|i| etc2_texel(i % 256, i / 256)).collect())
}

/// The tile of a layer that a pass replaces, as x and y.
pub fn layer_tile(layer: usize, pass: usize) -> [usize; 2] {
    let tile = (layer * 3 + pass * 5) % 16;
    [tile % 4 * TILE, tile / 4 * TILE]
}

/// The colors of the two layers that a pass clears.
pub fn layer_clears(pass: usize) -> [[u8; 3]; 2] {
    let colors = cell_colors();
    [colors[pass % SHIFTS], colors[100 + pass % SHIFTS]]
}

/// The screen shows 5 by 4 tiles: every uploaded layer twice, then the others.
fn layers_pixel(x: i32, y: i32) -> [u8; 3] {
    let tile = (y / 120 * 5 + x / 128) as usize;
    let (x, y) = ((x % 128) as usize, (y % 120) as usize);
    if tile < 16 {
        let (layer, y) = (tile % 8, y + tile / 8 * 8);
        // The verified frame uploads all of version 0 and then a tile of version 1.
        let [tx, ty] = layer_tile(layer, 0);
        let version = ((tx..tx + TILE).contains(&x) && (ty..ty + TILE).contains(&y)) as usize;
        let (sx, sy) = layer_source(layer, version, x, y);
        return etc2_picture()[sy * 256 + sx];
    }
    let half = LAYER / 2;
    let which = match tile - 16 {
        0 => false,
        1 => true,
        2 => x >= half, // the left half of the first layer, the right half of the second one
        _ => y < half,  // the lower half of the second layer, the upper half of the first one
    };
    layer_clears(0)[which as usize]
}

// ---- fbo_ms_texture: every sample gets its own picture ----

/// How much each of the four samples counts, in eighths.
pub const SAMPLE_WEIGHTS: [i32; 4] = [1, 2, 3, 2];

/// The color of a sample. Multiples of 8 leave nothing to round when they are mixed.
fn sample_color(sample: i32, x: i32, y: i32) -> [i32; 3] {
    [(x >> (2 + sample)) * 8, (y >> 2) * 8 * (sample + 1), ((x + y) >> (1 + sample)) * 8].map(|c| c & 0xF8)
}

fn samples_pixel(x: i32, y: i32) -> [u8; 3] {
    let mut sum = [0; 3];
    for (sample, weight) in SAMPLE_WEIGHTS.iter().enumerate() {
        let color = sample_color(sample as i32, x, y);
        (0..3).for_each(|c| sum[c] += color[c] * weight);
    }
    sum.map(|c| (c / 8) as u8)
}

// ---- query_fence: 256 queries, and squares that show what they counted ----

pub const QUERY_COLS: i32 = 16;
pub const QUERIES: usize = 256;
/// Size of a cell, and parts of it: what may hide the query, the query and its result.
pub const QUERY_CELL: [i32; 2] = [40, 30];
pub const QUERY_COVER: [i32; 4] = [2, 2, 30, 24];
pub const QUERY_RECT: [i32; 4] = [8, 6, 24, 18];
pub const QUERY_RESULT: [i32; 4] = [32, 2, 38, 28];
pub const QUERY_COVER_COLOR: [u8; 3] = [48, 40, 72];
pub const QUERY_SEEN: [u8; 3] = [32, 224, 64];
pub const QUERY_HIDDEN: [u8; 3] = [224, 32, 96];

/// Whether something lies before the query of a cell.
pub fn query_covered(cell: usize) -> bool {
    hash3(cell as u32, 7, 1350) < 0.5
}

fn query_pixel(x: i32, y: i32) -> [u8; 3] {
    let cell = (y / QUERY_CELL[1] * QUERY_COLS + x / QUERY_CELL[0]) as usize;
    let (x, y) = (x % QUERY_CELL[0], y % QUERY_CELL[1]);
    let inside = |[x0, y0, x1, y1]: [i32; 4]| (x0..x1).contains(&x) && (y0..y1).contains(&y);
    let covered = query_covered(cell);
    if inside(QUERY_RESULT) {
        return if covered { QUERY_HIDDEN } else { QUERY_SEEN };
    }
    if covered && inside(QUERY_COVER) {
        return QUERY_COVER_COLOR;
    }
    if !covered && inside(QUERY_RECT) {
        return cell_colors()[cell];
    }
    BG
}

// ---- texel_buffer: a picture in a buffer, changed in three ways ----

pub const TEXELS_W: usize = 160;
pub const TEXELS_H: usize = 120;
/// Rows that every pass copies, the one that comes with the commands, and the one that is filled.
pub const COPIED_ROWS: usize = 32;
pub const UPDATED_ROW: usize = 40;
pub const FILLED_ROW: usize = 80;
pub const FILL: [u8; 4] = [240, 180, 20, 255];

/// Texels that a pass writes and reads, in millions.
pub fn texel_mtexels() -> f64 {
    ((COPIED_ROWS + 2) * TEXELS_W + (W * H) as usize) as f64 / 1e6
}

/// The texels of a version of the picture, row by row.
pub fn texel_rows(version: usize) -> &'static [[u8; 4]] {
    static ROWS: OnceLock<[Vec<[u8; 4]>; 2]> = OnceLock::new();
    let rows = ROWS.get_or_init(|| {
        [0, 1].map(|version| {
            let byte = |i: usize, k| (hash3(i as u32, k, 1370 + version) * 256.0) as u8;
            (0..TEXELS_W * TEXELS_H).map(|i| [byte(i, 1), byte(i, 2), byte(i, 3), 255]).collect()
        })
    });
    &rows[version % 2]
}

/// The left half shows the texels, the right one shows them with the channels moved on by one.
fn texel_pixel(x: i32, y: i32) -> [u8; 3] {
    let (col, row) = (x as usize / 4, y as usize / 4);
    let at = row * TEXELS_W + col;
    // The verified frame copies version 0 of everything before the row and the filling.
    let [r, g, b, _] = match row {
        UPDATED_ROW => texel_rows(1)[at],
        FILLED_ROW => FILL,
        _ => texel_rows(0)[at],
    };
    if x < W / 2 {
        [r, g, b]
    } else {
        [g, b, r]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TESTS: [FullTestId; 7] = [
        FullTestId::ApiCommands,
        FullTestId::ProgramPipeline,
        FullTestId::TexLayerUpdate,
        FullTestId::FboMsTexture,
        FullTestId::DrawIndirect,
        FullTestId::QueryFence,
        FullTestId::TexelBuffer,
    ];

    fn frame(id: FullTestId) -> Vec<u8> {
        let pixel = match id {
            FullTestId::ApiCommands => turned_pixel,
            FullTestId::ProgramPipeline => pipeline_pixel,
            FullTestId::TexLayerUpdate => layers_pixel,
            FullTestId::FboMsTexture => samples_pixel,
            FullTestId::DrawIndirect => indirect_pixel,
            FullTestId::QueryFence => query_pixel,
            _ => texel_pixel,
        };
        let rgba = |i: i32| {
            let [r, g, b] = pixel(i % W, i / W);
            [r, g, b, 255]
        };
        (0..W * H).flat_map(rgba).collect()
    }

    #[test]
    fn a_wrong_cell_or_an_old_frame_does_not_pass() {
        for id in TESTS {
            let good = frame(id);
            let check = verify(id, &good, true);
            assert_eq!((check.probes_passed, check.max_delta), (check.probes_total, 0), "{}", id.key());
            // One cell is missing.
            let mut bad = good.clone();
            for y in 200..220 {
                let row = ((y * W + 200) * 4) as usize;
                bad[row..row + 80].fill(12);
            }
            let check = verify(id, &bad, true);
            assert!(check.probes_passed < check.probes_total, "{}", id.key());
        }
    }

    #[test]
    fn shapes_and_their_vertices_agree() {
        for (shape, on) in SHAPES.iter().enumerate() {
            let quarters = on.iter().filter(|on| **on).count();
            assert_eq!(shape_vertices(shape).len(), quarters * 6);
            let covered = (-10..10).flat_map(|y| (-10..10).map(move |x| (x, y))).filter(|&(x, y)| covers(shape, x, y));
            assert_eq!(covered.count(), quarters * 64);
        }
        // Four quarter turns end where they started.
        for (x, y) in [(3, 5), (-9, 0)] {
            let (mut a, mut b) = (x, y);
            (0..4).for_each(|_| (a, b) = (b, -a - 1));
            assert_eq!((a, b), (x, y));
        }
    }

    #[test]
    fn arguments_and_indices_fit_the_vertices() {
        let arguments = indirect_arguments();
        let total: u32 = indirect_ranges().iter().map(|r| r.1).sum();
        assert_eq!(indirect_indices().len(), total as usize);
        for (shape, (first, count)) in indirect_ranges().into_iter().enumerate() {
            let at = indirect_offset(shape, false) / 4;
            assert_eq!(arguments[at..at + 4], [count, 2, first, 0]);
            let at = indirect_offset(shape, true) / 4;
            assert_eq!(arguments[at..at + 5], [count, 2, first, first, 0]);
        }
    }

    #[test]
    fn compressed_and_plain_layers_show_the_same() {
        let (blocks, texels) = (layer_data(true, 3, 1, [32, 64], TILE), layer_data(false, 3, 1, [32, 64], TILE));
        assert_eq!((blocks.len(), texels.len()), (512, 4096));
        let word = u64::from_be_bytes(blocks[8..16].try_into().unwrap());
        for (x, y) in [(0, 0), (3, 2)] {
            let at = (y * TILE + 4 + x) * 4;
            let want = crate::cpu_ref_g12::etc2_decode_texel(word, x as u32, y as u32);
            assert_eq!(texels[at..at + 3], want);
        }
    }
}
