//! QA for the shared geometry buffer, neutral Clay and encoded RGB8 exposure.
//! Geometry parity comes from the renderer. A pair of PNGs alone cannot prove it.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

use crate::output::replace_file;
use crate::render::{hash_geometry, DualRenderOutput};

/// Quantitative QA summary for a rendered Beauty + Clay pair.
#[derive(Debug, Clone)]
pub struct QaReport {
    pub scene: String,
    pub width: u32,
    pub height: u32,
    pub frame: u32,
    pub geometry_hash_hex: String,
    /// Pixels missing a matching RGB or shared geometry entry.
    pub geometry_parity_mismatch_px: u64,
    /// CRCs of decoded, tightly packed RGB8, for detecting stale PNG/report pairs.
    pub beauty_crc32: u32,
    pub clay_crc32: u32,
    pub clay_max_chroma_diff: u8,
    pub clay_non_neutral_px: u64,
    pub beauty_mean_luma: f64,
    pub clay_mean_luma: f64,
    pub beauty_clipped_white_pct: f64,
    pub pass: bool,
}

fn luma(pixel: &[u8]) -> f64 {
    0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2])
}

impl QaReport {
    /// Both shaders receive the same hit. Check that every pixel still has a
    /// complete pair and valid shared metadata, even for user-edited buffers.
    pub fn evaluate(scene: &str, frame: u32, out: &DualRenderOutput) -> Self {
        let (b, c) = (&out.beauty, &out.clay);
        let total_px = u64::from(b.width) * u64::from(b.height);
        let same_size = (b.width, b.height) == (c.width, c.height);
        let paired = if same_size {
            total_px
                .min((b.rgb.len().min(c.rgb.len()) / 3) as u64)
                .min(out.geometry.len() as u64)
        } else {
            0
        };
        let geometry_ok = out.geometry.len() as u64 == total_px
            && out
                .geometry
                .iter()
                .all(|g| g.depth.is_finite() && g.depth >= 0.0)
            && hash_geometry(&out.geometry) == out.geometry_hash;

        let mut max_chroma = 0;
        let mut non_neutral = 0;
        let mut b_luma_sum = 0.0;
        let mut c_luma_sum = 0.0;
        let mut clipped_white = 0_u64;
        for (beauty, clay) in b.rgb.chunks_exact(3).zip(c.rgb.chunks_exact(3)) {
            if beauty == [255; 3] {
                clipped_white += 1;
            }
            b_luma_sum += luma(beauty);
            c_luma_sum += luma(clay);
            let d = clay[0].max(clay[1]).max(clay[2]) - clay[0].min(clay[1]).min(clay[2]);
            max_chroma = max_chroma.max(d);
            if d > 0 {
                non_neutral += 1;
            }
        }
        let denom = total_px.max(1) as f64;
        let pass = same_size
            && b.validate().is_ok()
            && c.validate().is_ok()
            && geometry_ok
            && paired == total_px
            && non_neutral == 0;

        Self {
            scene: scene.to_string(),
            width: b.width,
            height: b.height,
            frame,
            geometry_hash_hex: format!("{:016x}", out.geometry_hash),
            geometry_parity_mismatch_px: total_px - paired,
            beauty_crc32: crc32fast::hash(&b.rgb),
            clay_crc32: crc32fast::hash(&c.rgb),
            clay_max_chroma_diff: max_chroma,
            clay_non_neutral_px: non_neutral,
            beauty_mean_luma: b_luma_sum / denom,
            clay_mean_luma: c_luma_sum / denom,
            beauty_clipped_white_pct: clipped_white as f64 / denom * 100.0,
            pass,
        }
    }

    /// Pretty-print JSON. User-edited non-finite metrics fail QA and serialize as null.
    pub fn to_json(&self) -> String {
        let finite = self.beauty_mean_luma.is_finite()
            && self.clay_mean_luma.is_finite()
            && self.beauty_clipped_white_pct.is_finite();
        format!(
            concat!(
                "{{\n",
                "  \"scene\": \"{}\",\n",
                "  \"width\": {},\n",
                "  \"height\": {},\n",
                "  \"frame\": {},\n",
                "  \"geometry_hash\": \"{}\",\n",
                "  \"geometry_parity_mismatch_px\": {},\n",
                "  \"beauty_crc32\": {},\n",
                "  \"clay_crc32\": {},\n",
                "  \"clay_max_chroma_diff\": {},\n",
                "  \"clay_non_neutral_px\": {},\n",
                "  \"beauty_mean_luma\": {},\n",
                "  \"clay_mean_luma\": {},\n",
                "  \"beauty_clipped_white_pct\": {},\n",
                "  \"pass\": {}\n",
                "}}\n"
            ),
            escape(&self.scene),
            self.width,
            self.height,
            self.frame,
            escape(&self.geometry_hash_hex),
            self.geometry_parity_mismatch_px,
            self.beauty_crc32,
            self.clay_crc32,
            self.clay_max_chroma_diff,
            self.clay_non_neutral_px,
            number(self.beauty_mean_luma, 3),
            number(self.clay_mean_luma, 3),
            number(self.beauty_clipped_white_pct, 4),
            self.pass && finite
        )
    }

    /// Writes [Self::to_json] to a file, with the guarantees and exceptions of
    /// [ImageBuffer::save_png](crate::render::ImageBuffer::save_png).
    pub fn save_json<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        replace_file(path.as_ref(), |w| w.write_all(self.to_json().as_bytes()))
    }
}

fn number(value: f64, precision: usize) -> String {
    if value.is_finite() {
        format!("{value:.precision$}")
    } else {
        "null".to_owned()
    }
}

fn escape(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            '\0'..='\x1f' => write!(result, "\\u{:04x}", c as u32).unwrap(),
            _ => result.push(c),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{ImageBuffer, PixelGeometry};

    fn pair() -> DualRenderOutput {
        let geometry = vec![PixelGeometry::default(); 2];
        DualRenderOutput {
            beauty: ImageBuffer {
                width: 2,
                height: 1,
                rgb: vec![255, 255, 255, 255, 0, 0],
            },
            clay: ImageBuffer::new(2, 1),
            geometry_hash: hash_geometry(&geometry),
            geometry,
        }
    }

    #[test]
    fn measures_rec709_and_detects_a_single_tinted_pixel() {
        let mut out = pair();
        out.clay.rgb[2] = 255;
        let report = QaReport::evaluate("test", 3, &out);
        assert!(!report.pass);
        assert_eq!(report.clay_non_neutral_px, 1);
        assert_eq!(report.clay_max_chroma_diff, 255);
        assert!((report.beauty_mean_luma - 154.6065).abs() < 1e-6);
        assert!((report.clay_mean_luma - 9.2055).abs() < 1e-6);
        assert_eq!(report.beauty_clipped_white_pct, 50.0);
    }

    #[test]
    fn malformed_buffers_and_stale_geometry_fail_closed() {
        let check = |out: &DualRenderOutput| QaReport::evaluate("test", 0, out);
        let mut out = pair();
        assert!(check(&out).pass);
        out.geometry[0].depth = 1.0;
        assert!(!check(&out).pass);
        out.geometry[0].depth = f32::NAN;
        assert!(!check(&out).pass);
        let mut out = pair();
        out.geometry.pop();
        assert_eq!(check(&out).geometry_parity_mismatch_px, 1);
        assert!(!check(&out).pass);
        let mut out = pair();
        out.clay.rgb.pop();
        assert!(!check(&out).pass);
        let mut out = pair();
        out.beauty.width = u32::MAX;
        out.beauty.height = u32::MAX;
        assert!(!check(&out).pass);
    }

    #[test]
    fn json_escapes_strings_and_never_writes_non_finite_numbers() {
        let mut report = QaReport::evaluate("雲\"\\\t\r\n\0\u{001f}", 0, &pair());
        report.geometry_hash_hex = "a\"b".into();
        report.beauty_mean_luma = f64::NAN;
        report.clay_mean_luma = f64::INFINITY;
        let json = report.to_json();
        assert!(json.contains(r#"雲\"\\\t\r\n\u0000\u001f"#));
        assert!(json.contains(r#"a\"b"#));
        assert_eq!(json.matches("null").count(), 2);
        assert!(json.contains("\"pass\": false"));
    }
}
