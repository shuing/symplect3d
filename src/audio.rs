//! 48 kHz 24-bit stereo procedural natural ASMR audio synthesizer.
//!
//! Generates 100% procedural wind gusts and shoreline surf ambience with zero external
//! audio samples, exporting 24-bit PCM RIFF/WAVE files.

use std::io::{self, Write};
use std::path::Path;

use crate::math::hash_u32;
use crate::output::replace_file;

/// Audio ambience preset matching built-in scenes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbiencePreset {
    SunsetWind,
    SnowShoreSurf,
}

/// Summary metrics of a synthesized stereo audio buffer.
#[derive(Debug, Clone, Copy)]
pub struct AudioMetrics {
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: u16,
    pub total_frames: usize,
    pub rms_dbfs: f64,
    pub peak_dbfs: f64,
}

const SAMPLE_RATE: u32 = 48_000;
const FRAME_BYTES: u32 = 6;
const PCM_MAX: f64 = 8_388_607.0;

/// Round to the nearest sample and check the 32-bit RIFF chunk size before writing.
pub fn audio_frame_count(duration_sec: f32) -> io::Result<usize> {
    let frames = (f64::from(duration_sec) * f64::from(SAMPLE_RATE)).round();
    let max = (u32::MAX - 36) / FRAME_BYTES;
    if !(1.0..=f64::from(max)).contains(&frames) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("duration must be finite, positive and round to 1..={max} stereo frames"),
        ));
    }
    Ok(frames as usize)
}

/// White noise in [-1, 1). Interleaved seeds keep both channels independent at any
/// length. Separate offsets would turn one channel into a delayed copy of the other.
fn white_noise(frame: usize, channel: u32) -> f32 {
    (hash_u32(noise_seed(frame, channel)) & 0x00FF_FFFF) as f32 / 8_388_608.0 - 1.0
}

fn noise_seed(frame: usize, channel: u32) -> u32 {
    frame as u32 * 2 + channel
}

/// Generate the same sequence twice so normalization needs constant memory.
fn stereo_samples(preset: AmbiencePreset, total_frames: usize) -> impl Iterator<Item = [f32; 2]> {
    let sample_rate = SAMPLE_RATE;
    // Simple 2-pole low-pass filter states per channel for pink/brown natural noise shaping
    let mut lp_l1 = 0.0f32;
    let mut lp_l2 = 0.0f32;
    let mut lp_r1 = 0.0f32;
    let mut lp_r2 = 0.0f32;
    let mut wire_phase = 0.0f32;

    let fade_samples = (sample_rate as usize / 20).min(total_frames / 2);
    (0..total_frames).map(move |i| {
        let t = i as f32 / sample_rate as f32;
        let wl = white_noise(i, 0);
        let wr = white_noise(i, 1);

        let (sl, sr) = match preset {
            AmbiencePreset::SunsetWind => {
                // Rolling wind gust envelope + subtle high-tension wire aeolian hum
                let gust = 0.55
                    + 0.30 * (t * 0.42 * std::f32::consts::TAU).sin()
                    + 0.15 * (t * 0.91 * std::f32::consts::TAU + 1.3).sin();
                let cutoff = (0.012 + 0.028 * gust).clamp(0.005, 0.12);
                lp_l1 += cutoff * (wl - lp_l1);
                lp_l2 += cutoff * 0.65 * (lp_l1 - lp_l2);
                lp_r1 += cutoff * (wr - lp_r1);
                lp_r2 += cutoff * 0.65 * (lp_r1 - lp_r2);

                wire_phase += std::f32::consts::TAU * (138.0 + 18.0 * gust) / sample_rate as f32;
                if wire_phase >= std::f32::consts::TAU {
                    wire_phase -= std::f32::consts::TAU;
                }
                let hum = wire_phase.sin() * 0.006 * gust;
                (lp_l2 * 1.65 * gust + hum, lp_r2 * 1.65 * gust - hum * 0.8)
            }
            AmbiencePreset::SnowShoreSurf => {
                // Periodic shoreline wave surge + lacy foam hiss
                let surge = (0.5 + 0.5 * (t * 0.22 * std::f32::consts::TAU).sin()).powf(1.8);
                let c_body = 0.009 + 0.018 * surge;
                lp_l1 += c_body * (wl - lp_l1);
                lp_l2 += c_body * 0.55 * (lp_l1 - lp_l2);
                lp_r1 += c_body * (wr - lp_r1);
                lp_r2 += c_body * 0.55 * (lp_r1 - lp_r2);

                let hiss_l = (wl - lp_l1) * 0.045 * surge;
                let hiss_r = (wr - lp_r1) * 0.045 * surge;
                (
                    lp_l2 * 1.9 * (0.4 + 0.9 * surge) + hiss_l,
                    lp_r2 * 1.9 * (0.4 + 0.9 * surge) + hiss_r,
                )
            }
        };

        // Symmetric 50 ms fades, shortened for clips under 100 ms.
        let distance = i.min(total_frames - 1 - i);
        let fade = if total_frames < 3 || distance >= fade_samples {
            1.0
        } else {
            distance as f32 / fade_samples as f32
        };
        [
            (sl * fade).clamp(-0.98, 0.98),
            (sr * fade).clamp(-0.98, 0.98),
        ]
    })
}

/// Synthesizes a stereo PCM WAV, reporting levels of the quantized samples. The file appears
/// at `out_path` only when it is complete. Links and devices are written in place.
pub fn synthesize_wav<P: AsRef<Path>>(
    preset: AmbiencePreset,
    duration_sec: f32,
    out_path: P,
) -> io::Result<AudioMetrics> {
    let total_frames = audio_frame_count(duration_sec)?;
    replace_file(out_path.as_ref(), |writer| {
        write_wav(writer, preset, total_frames)
    })
}

fn write_wav(
    w: &mut impl Write,
    preset: AmbiencePreset,
    total_frames: usize,
) -> io::Result<AudioMetrics> {
    let channels: u16 = 2;
    let bits_per_sample: u16 = 24;
    let sample_rate = SAMPLE_RATE;
    let data_bytes = total_frames as u32 * FRAME_BYTES;
    let riff_size = 36 + data_bytes;
    let byte_rate = sample_rate * FRAME_BYTES;
    let block_align = FRAME_BYTES as u16;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    let count = 2.0 * total_frames as f64;
    let mut sum_sq = 0.0;
    let mut peak: f64 = 0.0;
    for s in stereo_samples(preset, total_frames)
        .flatten()
        .map(f64::from)
    {
        sum_sq += s * s;
        peak = peak.max(s.abs());
    }
    let rms = (sum_sq / count).sqrt().max(1e-12);
    let target_rms = 10.0f64.powf(-17.0 / 20.0);
    let peak_limit = (10.0f64.powf(-3.0 / 20.0) * PCM_MAX).floor();
    let gain = (target_rms * PCM_MAX / rms).min(peak_limit / peak.max(1e-12));

    sum_sq = 0.0;
    peak = 0.0;
    for s in stereo_samples(preset, total_frames).flatten() {
        let pcm = (f64::from(s) * gain).round() as i32;
        w.write_all(&pcm.to_le_bytes()[..3])?;
        let sample = f64::from(pcm) / PCM_MAX;
        sum_sq += sample * sample;
        peak = peak.max(sample.abs());
    }
    w.flush()?;
    Ok(AudioMetrics {
        sample_rate,
        channels,
        bit_depth: bits_per_sample,
        total_frames,
        rms_dbfs: 20.0 * (sum_sq / count).sqrt().max(1e-12).log10(),
        peak_dbfs: 20.0 * peak.max(1e-12).log10(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_valid_24bit_48khz_wav() {
        for preset in [AmbiencePreset::SunsetWind, AmbiencePreset::SnowShoreSurf] {
            let mut wav = Vec::new();
            let m = write_wav(&mut wav, preset, audio_frame_count(0.25).unwrap()).unwrap();
            assert_eq!((m.sample_rate, m.channels, m.bit_depth), (48_000, 2, 24));
            assert_eq!(m.total_frames, 12_000);
            assert!(m.peak_dbfs <= -3.0);
            assert!((m.rms_dbfs + 17.0).abs() < 0.01 || (m.peak_dbfs + 3.0).abs() < 0.01);
            assert_eq!(wav.len(), 44 + 12_000 * 6);
            assert_eq!(&wav[..4], b"RIFF");
            assert_eq!(&wav[4..8], &((wav.len() - 8) as u32).to_le_bytes());
            assert_eq!(&wav[8..16], b"WAVEfmt ");
            assert_eq!(&wav[40..44], &(12_000_u32 * 6).to_le_bytes());
            assert_eq!(&wav[44..50], &[0; 6]);
            assert_eq!(&wav[wav.len() - 6..], &[0; 6]);
        }
    }

    #[test]
    fn channels_never_reuse_a_noise_seed_in_the_30_second_preset() {
        let frames = audio_frame_count(30.0).unwrap();
        let mut used = vec![false; frames * 2];
        for (frame, channel) in (0..frames).flat_map(|i| [(i, 0), (i, 1)]) {
            let seed = noise_seed(frame, channel) as usize;
            assert!(!std::mem::replace(&mut used[seed], true));
        }
    }

    #[test]
    fn duration_must_fit_the_riff_header_and_round_to_at_least_one_frame() {
        for seconds in [-1.0, 0.0, 0.000001, f32::NAN, f32::INFINITY, 15_000.0] {
            assert!(audio_frame_count(seconds).is_err());
        }
        assert_eq!(audio_frame_count(0.01).unwrap(), 480);
    }
}
