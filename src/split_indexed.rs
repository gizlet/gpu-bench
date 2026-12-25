//! G11.5. Stream a complete frame's vertex and element data, then select
//! different ranges for each draw. Four prebuilt phases keep mesh generation
//! out of the timed path.
use crate::cpu_ref::{verify_rgb_frame, H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;

pub const DRAWS: usize = 32;
const TILE_W: usize = 80;
const TILE_H: usize = 120;
const COLS: usize = 8;
const GRIDS: [(usize, usize); 8] = [(4, 4), (8, 6), (10, 12), (5, 6), (20, 15), (8, 10), (10, 6), (4, 6)];
fn grid(draw: usize) -> (usize, usize) {
    if draw == 15 {
        (40, 40)
    } else {
        GRIDS[draw % COLS]
    }
}

pub struct Draw {
    pub wide: bool,
    pub main: usize,
    pub aux: usize,
    pub first_index: usize,
    pub count: usize,
}

#[derive(Default)]
pub struct Pass {
    pub vertices: Vec<u8>,
    pub indices: Vec<u16>,
    pub draws: Vec<Draw>,
}

impl Pass {
    pub fn index_bytes(&self) -> usize {
        std::mem::size_of_val(self.indices.as_slice())
    }
}

pub struct Meshes {
    phases: [Pass; 4],
    pub triangles: usize,
}
impl Meshes {
    pub fn new(stale_index: bool) -> Self {
        let phases = std::array::from_fn(|phase| {
            let mut pass = Pass::default();
            for d in 0..DRAWS {
                append(&mut pass, d, phase, stale_index && d == 0);
            }
            pass
        });
        let triangles = phases[0].indices.len() / 3;
        Self { phases, triangles }
    }
    pub fn pass(&self, seq: u64) -> &Pass {
        &self.phases[seq as usize % self.phases.len()]
    }
}

// The first patch has two sets of vertices at the same coordinates, at
// opposite ends of each stream. A stale index range selects the wrong tint.
fn values(d: usize, q: usize, phase: usize, alternate: bool) -> [[u8; 3]; 5] {
    if q == 0 {
        return [[if alternate { 223 } else { 31 }; 3]; 5];
    }
    std::array::from_fn(|k| {
        std::array::from_fn(|c| {
            let seed = d * 83 + q * 47 + k * 37 + phase * 67 + c * 181;
            (seed ^ (seed >> 3) ^ (q * (c + 1) * 13)) as u8
        })
    })
}
fn append(pass: &mut Pass, d: usize, phase: usize, stale: bool) {
    let (nx, ny) = grid(d);
    let (sx, sy) = (TILE_W / nx, TILE_H / ny);
    let count = nx * ny;
    let wide = d % 2 == 1;
    let stride = if wide { 36 } else { 28 };
    let step = if d % 4 == 2 { 5 } else { 4 };
    let len = (count + 1) * step;
    let base = pass.vertices.len();
    let first_index = pass.indices.len();
    let main = &mut pass.vertices;
    main.reserve(len * stride);
    let mut aux = Vec::with_capacity(len * 8);
    let indices = &mut pass.indices;
    indices.reserve(count * 6);
    let high = (((d + phase / 2) & 1) != 0) ^ stale;
    for slot in 0..=count {
        let q = slot % count;
        let x = d % COLS * TILE_W + q % nx * sx;
        let y = d / COLS * TILE_H + q / nx * sy;
        let [uvz, color, first, second, normal] = values(d, q, phase, slot == count);
        let [u, v, z] = uvz.map(|a| a as f32 / 255.0);
        for (px, py) in [(x, y), (x + sx, y), (x, y + sy), (x + sx, y + sy)] {
            for value in [u, v] {
                main.extend_from_slice(&value.to_ne_bytes());
            }
            main.extend_from_slice(&color);
            main.push(255);
            if wide {
                for component in normal {
                    main.extend_from_slice(&(component as f32 / 255.0).to_ne_bytes());
                }
            } else {
                main.extend_from_slice(&[0xa5; 4]);
            }
            for value in [px as f32 * 2.0 / W as f32 - 1.0, py as f32 * 2.0 / H as f32 - 1.0, z] {
                main.extend_from_slice(&value.to_ne_bytes());
            }
            for attr in [first, second] {
                aux.extend_from_slice(&attr);
                aux.push(255);
            }
        }
        if step == 5 {
            main.resize(main.len() + stride, 0);
            aux.extend_from_slice(&[0; 8]);
        }
        if slot < count {
            let b = (if slot == 0 && high { count } else { slot }) * step;
            let b = u16::try_from(b).unwrap();
            indices.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 1, b + 3]);
        }
    }
    let aux_start = main.len();
    main.extend_from_slice(&aux);
    pass.draws.push(Draw { wide, main: base, aux: aux_start, first_index, count: indices.len() - first_index });
}

// Evaluate the probe frame directly from pixel coordinates. This does not
// consult the uploaded vertex bytes, element lists or GPU attribute layouts.
fn expected(x: i32, y: i32) -> [u8; 3] {
    let (x, y) = (x as usize, y as usize);
    let d = x / TILE_W + COLS * (y / TILE_H);
    let (nx, ny) = grid(d);
    let q = (y % TILE_H * ny / TILE_H) * nx + x % TILE_W * nx / TILE_W;
    let wide = !d.is_multiple_of(2);
    let p = values(d, q, 0, wide);
    std::array::from_fn(|c| {
        let sum = p[..4].iter().map(|v| u16::from(v[c])).sum::<u16>();
        if wide {
            ((3 * sum + 4 * u16::from(p[4][c]) + 8) / 16) as u8
        } else {
            ((sum + 2) / 4) as u8
        }
    })
}

pub fn verify(rgba: &[u8], chain_ok: bool) -> CheckSummary {
    verify_rgb_frame(FullTestId::StreamSplitIndexed.spec().tolerance, rgba, chain_ok, expected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::GraphicsApi;
    use crate::score::BenchTest;

    #[test]
    fn four_phases_keep_byte_sizes_and_replace_index_ranges() {
        let data = Meshes::new(false);
        assert_eq!(data.triangles, 8576);
        for phase in 0..4 {
            let mut sparse = 0;
            let mut lengths = Vec::new();
            let pass = data.pass(phase);
            let base = data.pass(0);
            let mut last_byte = 0;
            let mut last_index = 0;
            for (d, draw) in pass.draws.iter().enumerate() {
                let stride = if draw.wide { 36 } else { 28 };
                assert_eq!(draw.main, last_byte);
                assert_eq!(draw.first_index, last_index);
                assert_eq!((draw.main % 4, draw.aux % 4, draw.first_index % 2), (0, 0, 0));
                let vertices = (draw.aux - draw.main) / stride;
                assert_eq!(draw.aux - draw.main, vertices * stride);
                last_byte = draw.aux + vertices * 8;
                last_index += draw.count;
                let indices = &pass.indices[draw.first_index..last_index];
                assert!(indices.iter().all(|&i| usize::from(i) < vertices));
                let original = &base.draws[d];
                assert_eq!(
                    (draw.main, draw.aux, draw.first_index, draw.count),
                    (original.main, original.aux, original.first_index, original.count)
                );
                assert_eq!(indices == &base.indices[draw.first_index..last_index], phase < 2);
                for range in [draw.main..draw.aux, draw.aux..last_byte] {
                    assert_eq!(pass.vertices[range.clone()] == base.vertices[range], phase == 0);
                }
                let low = *indices.iter().min().unwrap();
                let high = *indices.iter().max().unwrap();
                sparse += usize::from(usize::from(high - low) + 1 > indices.len() / 6 * 4);
                lengths.push(indices.len());
            }
            assert_eq!(last_byte, pass.vertices.len());
            assert_eq!(last_index, pass.indices.len());
            assert_eq!(sparse, 8);
            assert_eq!(lengths.iter().sum::<usize>(), 25728);
            assert_eq!((lengths[14], lengths[15], lengths[16]), (360, 9600, 96));
        }
    }

    // Decode the generated byte streams at the referenced vertex IDs, as a
    // separate oracle for the coordinate-based model used by the checker.
    fn render_input(stale: bool) -> Vec<u8> {
        let data = Meshes::new(stale);
        let mut pixels = vec![0; (W * H * 4) as usize];
        let pass = data.pass(0);
        for d in &pass.draws {
            let stride = if d.wide { 36 } else { 28 };
            let read = |i: u16, offset: usize| {
                let start = d.main + usize::from(i) * stride + offset;
                f32::from_ne_bytes(pass.vertices[start..start + 4].try_into().unwrap())
            };
            for quad in pass.indices[d.first_index..d.first_index + d.count].as_chunks::<6>().0 {
                let i = quad[0];
                assert_eq!(*quad, [i, i + 1, i + 2, i + 2, i + 1, i + 3]);
                let xy = |id| {
                    ((read(id, stride - 12) + 1.0) * W as f32 / 2.0, (read(id, stride - 8) + 1.0) * H as f32 / 2.0)
                };
                let (x, y) = xy(i);
                let (right, top) = xy(i + 3);
                let mut color = [255; 4];
                for (c, channel) in color[..3].iter_mut().enumerate() {
                    let mut sum = read(i, if c == 2 { stride - 4 } else { 4 * c }) * 255.0;
                    sum += f32::from(pass.vertices[d.main + usize::from(i) * stride + 8 + c]);
                    sum += f32::from(pass.vertices[d.aux + usize::from(i) * 8 + c]);
                    sum += f32::from(pass.vertices[d.aux + usize::from(i) * 8 + 4 + c]);
                    let value = if d.wide { sum * 0.1875 + read(i, 12 + 4 * c) * 255.0 * 0.25 } else { sum * 0.25 };
                    *channel = value.round() as u8;
                }
                for row in y.round() as usize..top.round() as usize {
                    for column in x.round() as usize..right.round() as usize {
                        let offset = 4 * (row * W as usize + column);
                        assert_eq!(pixels[offset + 3], 0);
                        pixels[offset..offset + 4].copy_from_slice(&color);
                    }
                }
            }
        }
        assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        pixels
    }

    #[test]
    fn both_layouts_check_all_pixels_stale_indices_and_missing_feedback() {
        let clean = render_input(false);
        let broken = render_input(true);
        let test = BenchTest::Full(FullTestId::StreamSplitIndexed);
        let check = crate::backend::full_frame_verifier(test).unwrap();
        for api in GraphicsApi::ALL {
            let ok = check(&clean, true, api);
            assert_eq!((ok.probes_passed, ok.probes_total), (307200, 307200));
            assert!(ok.chain_ok && ok.max_delta <= 1);
            let stale = check(&broken, true, api);
            assert_eq!((stale.probes_passed, stale.probes_total, stale.max_delta), (306600, 307200, 192));
            assert!(stale.chain_ok);
            let lost = check(&clean, false, api);
            assert!(!lost.chain_ok && lost.first_mismatch.is_none());
        }
    }
}
