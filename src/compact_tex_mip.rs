//! G6.4 `compact_tex_fbo_mip`: compact/sRGB FBO attachments, mid-frame unattached
//! dynamic compact-format uploads, HDR `RGBA16F` sampling, and FBO mipmap generation
//! (`glGenerateMipmap` / Vulkan `vkCmdBlitImage` mip chain).
//!
//! Exercises M1 + M2 together:
//! - Four `128×128` 4-level mipmapped FBO attachments (`R8`, `RG8`, `RGB565`, `SRGB8_ALPHA8`)
//!   rendered every pass, plus a static sampled `RGBA16F` HDR texture.
//! - Two ping-pong banks of dynamic `128×128` textures in `R8`, `RG8`, `RGB565`, `RGBA4444`
//!   uploaded mid-frame (`glTexSubImage2D` / `vkCmdCopyBufferToImage`) to the unattached
//!   bank while another FBO pass is pending — exposing `before_change` flush stalls.
//! - `glGenerateMipmap` (GLES 3.0) / 3-step `VK_FILTER_LINEAR` `vkCmdBlitImage` chain (Vulkan)
//!   on all four freshly rendered FBO textures, composited across 4 quadrants sampling
//!   mip levels `0, 1, 2, 3` and verified pixel-by-pixel against an independent CPU model.

use crate::api::GraphicsApi;
use crate::cpu_ref::{clamp01, f32_to_f16, to_u8_rgb, verify_rgb_frame, H, W};
use crate::result::CheckSummary;
use crate::score::FullTestId;
use std::sync::OnceLock;

pub const FBO_SZ: u32 = 128;
pub const DYN_SZ: u32 = 128;
pub const HDR_SZ: u32 = 64;
pub const MIPS: u32 = 4; // levels 0..=3 -> 128, 64, 32, 16

pub fn mtexels_per_pass() -> f64 {
    // 4 FBO producer passes (128x128: R8=1, RG8=1, RGB565=2, SRGB=1 taps) + 640x480 composite (4 FBO taps)
    let prod = (FBO_SZ * FBO_SZ) as f64 * (1.0 + 1.0 + 2.0 + 1.0);
    let comp = (W * H) as f64 * 4.0;
    (prod + comp) / 1e6
}

/// 3-band binary checker at `128×128`:
/// - Band 0 (`y ∈ [0, 48)`): `1×1` checker (collapses to `0.5` at mip 1).
/// - Band 1 (`y ∈ [48, 96)`): `2×2` checker (collapses to `0.5` at mip 2).
/// - Band 2 (`y ∈ [96, 128)`): `4×4` checker (collapses to `0.5` at mip 3).
///
/// Every band boundary is an exact multiple of 8 (`2^3`), preventing cross-band bleed.
#[inline]
pub fn checker_3band(x: u32, y: u32, shift: u32) -> f32 {
    let sx = (x + shift) % FBO_SZ;
    let on = if y < 48 {
        (sx + y).is_multiple_of(2)
    } else if y < 96 {
        ((sx / 2) + (y / 2)).is_multiple_of(2)
    } else {
        ((sx / 4) + (y / 4)).is_multiple_of(2)
    };
    if on {
        1.0
    } else {
        0.0
    }
}

#[inline]
pub fn checker_at_mip(tx: u32, ty: u32, mip: u32, inv: bool) -> f32 {
    let base_y = ty << mip;
    let v = if base_y < 48 {
        if mip >= 1 {
            0.5
        } else {
            checker_3band(tx, ty, 0)
        }
    } else if base_y < 96 {
        if mip >= 2 {
            0.5
        } else {
            let b = ((tx >> (1 - mip)) + (ty >> (1 - mip))).is_multiple_of(2);
            if b {
                1.0
            } else {
                0.0
            }
        }
    } else if mip >= 3 {
        0.5
    } else {
        let b = ((tx >> (2 - mip)) + (ty >> (2 - mip))).is_multiple_of(2);
        if b {
            1.0
        } else {
            0.0
        }
    };
    if inv {
        1.0 - v
    } else {
        v
    }
}

/// Dynamic `R8` bytes (`128×128`).
pub fn dyn_r8_bytes(shift: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((DYN_SZ * DYN_SZ) as usize);
    for y in 0..DYN_SZ {
        for x in 0..DYN_SZ {
            out.push((checker_3band(x, y, shift) * 255.0) as u8);
        }
    }
    out
}

/// Dynamic `RG8` bytes (`128×128`).
pub fn dyn_rg8_bytes(shift: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((DYN_SZ * DYN_SZ * 2) as usize);
    for y in 0..DYN_SZ {
        for x in 0..DYN_SZ {
            let c = checker_3band(x, y, shift);
            out.push((c * 255.0) as u8);
            out.push(((1.0 - c) * 255.0) as u8);
        }
    }
    out
}

/// Dynamic `RGB565` packed words (`128×128`).
pub fn dyn_565_words(shift: u32) -> Vec<u16> {
    let mut out = Vec::with_capacity((DYN_SZ * DYN_SZ) as usize);
    for y in 0..DYN_SZ {
        for x in 0..DYN_SZ {
            let c = checker_3band(x, y, shift);
            let r5 = if c > 0.5 { 31u16 } else { 0u16 };
            let b5 = if c > 0.5 { 0u16 } else { 31u16 };
            out.push((r5 << 11) | b5);
        }
    }
    out
}

/// Exact `RGBA8` fallback upload bytes for `dyn_565` on Vulkan if `R5G6B5` unsupported.
#[allow(dead_code)]
pub fn dyn_565_rgba8_bytes(shift: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((DYN_SZ * DYN_SZ * 4) as usize);
    for y in 0..DYN_SZ {
        for x in 0..DYN_SZ {
            let c = checker_3band(x, y, shift);
            out.extend_from_slice(&[if c > 0.5 { 255 } else { 0 }, 0, if c > 0.5 { 0 } else { 255 }, 255]);
        }
    }
    out
}

/// Dynamic `RGBA4444` packed words (`128×128`): `g = inv_checker`, `a = 1.0`.
pub fn dyn_4444_words(shift: u32) -> Vec<u16> {
    let mut out = Vec::with_capacity((DYN_SZ * DYN_SZ) as usize);
    for y in 0..DYN_SZ {
        for x in 0..DYN_SZ {
            let c = checker_3band(x, y, shift);
            let g4 = if c > 0.5 { 0u16 } else { 15u16 };
            out.push((g4 << 8) | 0x000F);
        }
    }
    out
}

/// Exact `RGBA8` fallback upload bytes for `dyn_4444` on Vulkan if `R4G4B4A4` unsupported.
#[allow(dead_code)]
pub fn dyn_4444_rgba8_bytes(shift: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((DYN_SZ * DYN_SZ * 4) as usize);
    for y in 0..DYN_SZ {
        for x in 0..DYN_SZ {
            let c = checker_3band(x, y, shift);
            out.extend_from_slice(&[0, if c > 0.5 { 0 } else { 255 }, 0, 255]);
        }
    }
    out
}

#[allow(dead_code)]
pub fn words_as_bytes(words: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 2);
    for &w in words {
        out.extend_from_slice(&w.to_ne_bytes());
    }
    out
}

/// Static `64×64` `RGBA16F` HDR texture with solid `4×4` blocks (`8×8` when mapped onto `128×128`).
/// Values reach `1.5` (true HDR > 1.0), scaled by `0.5` when written to `SRGB8_ALPHA8`.
#[inline]
pub fn hdr16f_block_linear(bx: u32, by: u32) -> [f32; 3] {
    let m = (bx + by * 3) % 4;
    match m {
        0 => [1.5, 0.5, 0.0],
        1 => [0.0, 1.5, 0.5],
        2 => [0.5, 0.0, 1.5],
        _ => [1.0, 1.0, 0.5],
    }
}

pub fn hdr16f_bytes() -> &'static [u8] {
    static D: OnceLock<Vec<u8>> = OnceLock::new();
    D.get_or_init(|| {
        let mut out = Vec::with_capacity((HDR_SZ * HDR_SZ * 8) as usize);
        for y in 0..HDR_SZ {
            for x in 0..HDR_SZ {
                let c = hdr16f_block_linear(x / 4, y / 4);
                for v in [c[0], c[1], c[2], 1.0] {
                    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
        }
        out
    })
}

pub fn render_reference_frame() -> Vec<[u8; 3]> {
    let mut out = vec![[0u8; 3]; (W * H) as usize];
    for py in 0..H {
        let qy = if py >= H / 2 { 1u32 } else { 0u32 };
        let ly = (py % (H / 2)) as u32;
        for px in 0..W {
            let qx = if px >= W / 2 { 1u32 } else { 0u32 };
            let lx = (px % (W / 2)) as u32;
            let mip = qy * 2 + qx; // 0, 1, 2, 3
            let mip_sz = FBO_SZ >> mip;
            let tx = (lx >> mip) % mip_sz;
            let ty = (ly >> mip) % mip_sz;

            let r_f = checker_at_mip(tx, ty, mip, false);
            let rg_r = checker_at_mip(tx, ty, mip, false);
            let rg_g = checker_at_mip(tx, ty, mip, true);
            let c565_r = checker_at_mip(tx, ty, mip, false);
            let c565_g = checker_at_mip(tx, ty, mip, true);
            let c565_b = checker_at_mip(tx, ty, mip, true);
            // Each SRGB block spans 8x8 px at mip 0, so mip 0..3 stay solid (invariant to linear/sRGB mip filter).
            let bx = (tx << mip) / 8;
            let by = (ty << mip) / 8;
            let srgb = hdr16f_block_linear(bx, by).map(|v| v * 0.5);

            let rgb = [
                clamp01(0.45 * r_f + 0.30 * c565_r + 0.25 * srgb[0]),
                clamp01(0.45 * rg_g + 0.30 * c565_g + 0.25 * srgb[1]),
                clamp01(0.45 * c565_b + 0.30 * rg_r + 0.25 * srgb[2]),
            ];
            out[(py * W + px) as usize] = to_u8_rgb(rgb);
        }
    }
    out
}

pub fn reference_probe_frame() -> &'static [[u8; 3]] {
    static FRAME: OnceLock<Vec<[u8; 3]>> = OnceLock::new();
    FRAME.get_or_init(render_reference_frame)
}

pub fn verify(rgba: &[u8], chain_ok: bool, _api: GraphicsApi) -> CheckSummary {
    let expected = reference_probe_frame();
    let tol = FullTestId::CompactTexFboMip.spec().tolerance;
    verify_rgb_frame(tol, rgba, chain_ok, |x, y| expected[(y * W + x) as usize])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_levels_0_to_3_produce_distinct_fingerprints() {
        // Band 0 (y=0): mip 0 alternates 0/1, mip 1 = 0.5
        assert_eq!(checker_at_mip(0, 0, 0, false), 1.0);
        assert_eq!(checker_at_mip(1, 0, 0, false), 0.0);
        assert_eq!(checker_at_mip(0, 0, 1, false), 0.5);
        // Band 1 (base y=48): mip 1 alternates 0/1, mip 2 = 0.5
        assert_eq!(checker_at_mip(0, 24, 1, false), 1.0);
        assert_eq!(checker_at_mip(1, 24, 1, false), 0.0);
        assert_eq!(checker_at_mip(0, 12, 2, false), 0.5);
        // Band 2 (base y=96): mip 2 alternates 0/1, mip 3 = 0.5
        assert_eq!(checker_at_mip(0, 24, 2, false), 1.0);
        assert_eq!(checker_at_mip(1, 24, 2, false), 0.0);
        assert_eq!(checker_at_mip(0, 12, 3, false), 0.5);
    }

    #[test]
    fn dynamic_uploads_change_bytes_and_rgb565_quantization_passes() {
        assert_ne!(dyn_r8_bytes(0), dyn_r8_bytes(1));
        assert_ne!(dyn_rg8_bytes(0), dyn_rg8_bytes(1));
        assert_ne!(dyn_565_words(0), dyn_565_words(1));
        assert_ne!(dyn_4444_words(0), dyn_4444_words(1));
        assert_eq!(hdr16f_bytes().len(), (HDR_SZ * HDR_SZ * 8) as usize);

        let mut rgba = Vec::with_capacity((W * H * 4) as usize);
        for p in reference_probe_frame() {
            rgba.extend_from_slice(p);
            rgba.push(255);
        }
        let ok = verify(&rgba, true, GraphicsApi::Gles3);
        assert_eq!((ok.probes_passed, ok.probes_total, ok.max_delta), (307_200, 307_200, 0));

        // Simulate missing mipmap (repeating mip 0 into mip 1 quadrant)
        let mut bad = rgba.clone();
        for py in 0..(H / 2) {
            for px in (W / 2)..W {
                let src = ((py * W + (px - W / 2)) * 4) as usize;
                let dst = ((py * W + px) * 4) as usize;
                bad[dst..dst + 3].copy_from_slice(&rgba[src..src + 3]);
            }
        }
        let res = verify(&bad, true, GraphicsApi::Vulkan);
        assert!(res.probes_passed < 300_000 && res.max_delta > 40);
    }
}
