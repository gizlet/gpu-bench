//! Phase-zero RGB reference for the twelve offscreen passes. Reconstruct the
//! image analytically, without reading the renderer's vertex or index buffers.
use super::*;

type Rgb = [f32; 3];

fn scene_pixel(x: i32, y: i32) -> Rgb {
    match (x, y) {
        (24..192, 152..248) => return FG_BRIGHT.map(quantize_u8),
        (24..216, 24..120) => return FG_NEAR_SLAB.map(quantize_u8),
        (264..456, 24..120) => return FG_FAR_SLAB.map(quantize_u8),
        _ => {}
    }
    let sky = || [0, 1, 2].map(|c| f32::from(FG_SKY[c]) / 255.0);
    let (cx, right) = match x {
        290..350 => (320., false),
        374..434 => (404., true),
        _ => return sky(),
    };
    let (cy, top) = match y {
        160..200 => (180., false),
        206..246 => (226., true),
        _ => return sky(),
    };
    let base = match (right, top) {
        (false, false) => [0.46, 0.38, 0.32],
        (true, false) => [0.34, 0.46, 0.38],
        (false, true) => [0.32, 0.40, 0.48],
        (true, true) => [0.48, 0.44, 0.30],
    };
    // All four faces have the same normal Z. Each vertex's lighting offset
    // depends only on its X coordinate. The apex weight decreases linearly
    // to zero at the nearest edge of the normalized square.
    let dx = (x as f32 + 0.5 - cx) / 30.0;
    let dy = (y as f32 + 0.5 - cy) / 20.0;
    let edge = dx.abs().max(dy.abs());
    let offset = |px: f32| 0.04 * ((2.0 * px / FG_MAIN_W as f32 - 1.0) * 6.0).sin();
    let jitter =
        (1.0 - edge) * offset(cx) + 0.5 * (edge - dx) * offset(cx - 30.0) + 0.5 * (edge + dx) * offset(cx + 30.0);
    let lit = 0.30 + 0.70 * normalize3([0., 0.65, 0.76])[2];
    base.map(|v| quantize_u8(v * lit + jitter))
}

fn composite() -> Vec<Rgb> {
    let w = FG_MAIN_W as usize;
    let mut main: Vec<_> = (0..FG_MAIN_H).flat_map(|y| (0..FG_MAIN_W).map(move |x| scene_pixel(x, y))).collect();
    // Only the 4-pixel-aligned beacon exceeds the bright-pass threshold.
    // The quarter-resolution reference includes all four quantized blurs.
    let glow = g11_simulate_bloom_q0();
    let mut half = Vec::with_capacity((FG_HALF_W * FG_HALF_H) as usize);
    for y in 0..FG_HALF_H {
        for x in 0..FG_HALF_W {
            let i = (2 * y * FG_MAIN_W + 2 * x) as usize;
            let u = (x as f32 + 0.5) / FG_HALF_W as f32;
            let v = (y as f32 + 0.5) / FG_HALF_H as f32;
            let halo = fg_bilinear(&glow, FG_Q_W, u, v);
            half.push([0, 1, 2].map(|c| {
                let sum = main[i][c] + main[i + 1][c] + main[i + w][c] + main[i + w + 1][c];
                quantize_u8(quantize_u8(sum * 0.25) + halo[c] * 0.45)
            }));
        }
    }
    let over = |dst: Rgb, src: [f32; 4]| [0, 1, 2].map(|c| quantize_u8(mix(dst[c], src[c], src[3])));
    // Only the near slab (0.25) occludes the overlay (0.50) in this band.
    // The far slab (0.75) and the clear depth both pass.
    for y in 0..FG_MAIN_H {
        for x in 0..FG_MAIN_W {
            let p = &mut main[(y * FG_MAIN_W + x) as usize];
            if (24..120).contains(&y) && !(24..216).contains(&x) {
                *p = over(*p, FG_OVERLAY);
            }
            let u = (x as f32 + 0.5) / FG_MAIN_W as f32;
            let v = (y as f32 + 0.5) / FG_MAIN_H as f32;
            let blurred = fg_bilinear(&half, FG_HALF_W, u, v);
            *p = [0, 1, 2].map(|c| quantize_u8(p[c] * 0.72 + blurred[c] * 0.38));
            if (120..360).contains(&x) && (68..204).contains(&y) {
                *p = over(*p, FG_GRADE);
            }
        }
    }
    main
}

fn reference() -> impl Fn(i32, i32) -> [u8; 3] {
    let post = composite();
    move |x, y| {
        let u = (x as f32 + 0.5) / W as f32;
        let v = (y as f32 + 0.5) / H as f32;
        to_u8_rgb(fg_bilinear(&post, FG_MAIN_W, u, v))
    }
}

pub fn verify_multipass_frame(rgba: &[u8], chain_ok: bool) -> CheckSummary {
    verify_rgb_frame(FullTestId::FboMultipassChain.spec().tolerance, rgba, chain_ok, reference())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multipass_depth_grade_and_interpolated_faces() {
        let post = composite();
        let at = |x: usize, y: usize| to_u8_rgb(post[y * FG_MAIN_W as usize + x]);
        assert_eq!(at(60, 64), [56, 134, 146]);
        assert!(at(380, 64)[0] > 180);
        assert_ne!(at(119, 96), at(120, 96));
        assert_ne!(at(200, 67), at(200, 68));
        assert_ne!(at(359, 145), at(360, 145));
        assert_ne!(at(240, 203), at(240, 204));
        for (cx, cy) in [(320, 180), (404, 180), (320, 226), (404, 226)] {
            assert_ne!(scene_pixel(cx + 29, cy), scene_pixel(cx - 30, cy));
            assert_ne!(scene_pixel(cx - 30, cy), scene_pixel(cx - 31, cy));
            assert_ne!(scene_pixel(cx + 29, cy), scene_pixel(cx + 30, cy));
            assert_ne!(scene_pixel(cx, cy - 20), scene_pixel(cx, cy - 21));
            assert_ne!(scene_pixel(cx, cy + 19), scene_pixel(cx, cy + 20));
        }
        let corners = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        assert_eq!(fg_bilinear(&corners, 2, 0.5, 0.5), [0.25; 3]);
        assert_eq!(fg_bilinear(&corners, 2, 1., 0.), corners[1]);
    }

    #[test]
    fn multipass_frame_checks_edges_and_retains_the_feedback_chain() {
        let rgb = reference();
        for p in g11_multipass_probes() {
            let (_, delta, tol) = p.expected_rgb(rgb(p.x, p.y));
            assert!(delta <= tol, "legacy point ({}, {}) delta {delta}", p.x, p.y);
        }
        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            for x in 0..W {
                rgba.extend_from_slice(&rgb(x, y));
                rgba.push(255);
            }
        }
        let verify =
            crate::backend::full_frame_verifier(crate::score::BenchTest::Full(FullTestId::FboMultipassChain)).unwrap();
        let clean = verify(&rgba, true, GraphicsApi::Gles3);
        assert_eq!((clean.probes_passed, clean.probes_total, clean.max_delta, clean.tolerance), (307200, 307200, 0, 6));
        assert!(clean.chain_ok && clean.first_mismatch.is_none());
        assert!(!verify(&rgba, false, GraphicsApi::Vulkan).chain_ok);
        // Touch image corners, both sides of the grade and occlusion edges,
        // the bright halo and all four pyramid interiors.
        let marked = [
            (0, 0),
            (639, 479),
            (159, 148),
            (160, 148),
            (479, 160),
            (480, 160),
            (287, 122),
            (288, 122),
            (260, 381),
            (426, 317),
            (539, 317),
            (426, 399),
            (539, 399),
        ];
        for (c, (x, y)) in marked.into_iter().enumerate() {
            rgba[(y * W as usize + x) * 4 + c % 3] ^= 128;
        }
        for api in [GraphicsApi::Gles2, GraphicsApi::Gles3, GraphicsApi::Vulkan] {
            let result = verify(&rgba, true, api);
            assert_eq!(result.probes_total - result.probes_passed, marked.len() as u32);
            let first = result.first_mismatch.unwrap();
            assert_eq!((first.x, first.y), (0, 0));
        }
    }
}
