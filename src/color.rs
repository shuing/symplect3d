//! Linear color pipeline, AgX-inspired filmic tone mapping, neutral Clay transform,
//! and deterministic triangular dithering for 8-bit sRGB PNG output.

use glam::Vec3;

use crate::math::{hash_u32, portable::powf};

/// AgX-inspired filmic tone mapper operating on linear Rec.709 scene-referred RGB.
/// Desaturates extreme highlights smoothly to prevent harsh channel clipping.
#[inline]
pub fn tonemap_agx(color: Vec3) -> Vec3 {
    // Saturate extreme radiance before the quadratic curve can overflow.
    let c = color.max(Vec3::ZERO).min(Vec3::splat(1e12));
    // Subtle inset matrix for AgX-like highlight roll-off
    let inset = Vec3::new(
        0.842479 * c.x + 0.078434 * c.y + 0.079224 * c.z,
        0.042328 * c.x + 0.878469 * c.y + 0.079166 * c.z,
        0.042376 * c.x + 0.078434 * c.y + 0.879143 * c.z,
    );
    // The rational filmic curve approaches 2.51 / 2.43, slightly above one.
    let mapped = (inset * (inset * 2.51 + Vec3::splat(0.03)))
        / (inset * (inset * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14));
    // Gentle outset back toward Rec.709
    let out = Vec3::new(
        1.196879 * mapped.x - 0.098021 * mapped.y - 0.099030 * mapped.z,
        -0.052897 * mapped.x + 1.151903 * mapped.y - 0.098961 * mapped.z,
        -0.052972 * mapped.x - 0.098043 * mapped.y + 1.151074 * mapped.z,
    );
    // Roll off the last 6% smoothly so specular reflections retain detail
    // instead of hitting the hard sRGB ceiling.
    let excess = (out - Vec3::splat(0.94)).max(Vec3::ZERO);
    out.max(Vec3::ZERO).min(Vec3::splat(0.94)) + excess * 0.06 / (excess + Vec3::splat(0.06))
}

/// Converts linear [0, 1] channel to sRGB transfer curve.
#[inline]
pub fn linear_to_srgb_channel(x: f32) -> f32 {
    let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * powf(x, 1.0 / 2.4) - 0.055
    }
}

/// Converts linear RGB to sRGB [0, 1].
#[inline]
pub fn linear_to_srgb(c: Vec3) -> Vec3 {
    Vec3::new(
        linear_to_srgb_channel(c.x),
        linear_to_srgb_channel(c.y),
        linear_to_srgb_channel(c.z),
    )
}

/// Deterministic triangular dither value in (-1.0, 1.0) for pixel (px, py, frame).
#[inline]
pub fn triangular_dither(px: u32, py: u32, frame: u32) -> f32 {
    let seed =
        px.wrapping_mul(374761393) ^ py.wrapping_mul(668265263) ^ frame.wrapping_mul(2147483647);
    let u1 = (hash_u32(seed) & 0x00FF_FFFF) as f32 / 16_777_216.0;
    let u2 = (hash_u32(seed.wrapping_add(1)) & 0x00FF_FFFF) as f32 / 16_777_216.0;
    u1 - u2
}

/// Quantizes linear Beauty RGB into 8-bit sRGB with AgX tone mapping and triangular dithering.
#[inline]
pub fn beauty_to_u8(linear_rgb: Vec3, px: u32, py: u32, frame: u32) -> [u8; 3] {
    let srgb = linear_to_srgb(tonemap_agx(linear_rgb));
    let d = triangular_dither(px, py, frame) / 255.0;
    let r = ((srgb.x + d).clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = ((srgb.y + d).clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = ((srgb.z + d).clamp(0.0, 1.0) * 255.0).round() as u8;
    [r, g, b]
}

/// Quantizes scalar Clay luminance into strictly neutral 8-bit sRGB where R == G == B (0 chroma offset).
#[inline]
pub fn clay_to_u8(linear_luma: f32, px: u32, py: u32, frame: u32) -> [u8; 3] {
    let luma = linear_luma.clamp(0.0, f32::MAX);
    let mapped = luma / (1.0 + luma);
    let srgb = linear_to_srgb_channel(mapped);
    let d = triangular_dither(px, py, frame) / 255.0;
    let v = ((srgb + d).clamp(0.0, 1.0) * 255.0).round() as u8;
    [v, v, v]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clay_output_has_exact_zero_chroma_offset() {
        for py in 0..32 {
            for px in 0..32 {
                let luma = (px + py) as f32 * 0.05;
                let rgb = clay_to_u8(luma, px, py, 0);
                assert_eq!(rgb[0], rgb[1]);
                assert_eq!(rgb[1], rgb[2]);
            }
        }
    }

    #[test]
    fn extreme_radiance_does_not_wrap_highlights_to_black() {
        let mapped = tonemap_agx(Vec3::new(f32::MAX, f32::INFINITY, f32::NAN));
        assert!(mapped.is_finite() && mapped.x > 0.95);
        assert_eq!(linear_to_srgb_channel(f32::NAN), 0.0);
        assert!(clay_to_u8(f32::INFINITY, 1, 2, 3)[0] >= 254);
    }

    #[test]
    fn agx_stays_in_unit_range() {
        let bright = tonemap_agx(Vec3::new(25.0, 12.0, 3.0));
        assert!(bright.max_element() < 1.0);
        assert!(tonemap_agx(Vec3::splat(100.0)).x > tonemap_agx(Vec3::splat(10.0)).x);
        assert!(bright.x >= 0.0 && bright.y >= 0.0 && bright.z >= 0.0);
    }
}
