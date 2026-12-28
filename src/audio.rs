//! 48 kHz 24-bit stereo procedural natural ASMR audio synthesizer.
//!
//! Generates 100% procedural wind gusts and shoreline surf ambience with zero external
//! audio samples, exporting 24-bit PCM RIFF/WAVE files. [ring] turns the blows of a
//! simulation into the sound of the bodies they strike, and [save_wav] exports any samples.

use std::array::from_fn;
use std::f64::consts::{FRAC_PI_2, PI};
use std::io::{self, Write};
use std::path::Path;

use crate::math::{hash_u32, sin_cos};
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
        write_wav(writer, total_frames, || {
            stereo_samples(preset, total_frames)
        })
    })
}

/// Writes finite stereo samples as a WAV at the levels of [synthesize_wav]: -17 dBFS RMS, or
/// less if the peak would exceed -3 dBFS. Sparse knocks therefore end at -3 dBFS peak.
pub fn save_wav<P: AsRef<Path>>(samples: &[[f32; 2]], out_path: P) -> io::Result<AudioMetrics> {
    let max = ((u32::MAX - 36) / FRAME_BYTES) as usize;
    if samples.is_empty() || samples.len() > max {
        return Err(invalid("a WAV file needs 1 to 715827876 stereo frames"));
    }
    if !samples.iter().flatten().all(|s| s.is_finite()) {
        return Err(invalid("audio samples must be finite"));
    }
    replace_file(out_path.as_ref(), |writer| {
        write_wav(writer, samples.len(), || samples.iter().copied())
    })
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Reads the same samples twice, first to find the gain.
fn write_wav<I: Iterator<Item = [f32; 2]>>(
    w: &mut impl Write,
    total_frames: usize,
    samples: impl Fn() -> I,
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
    for s in samples().flatten().map(f64::from) {
        sum_sq += s * s;
        peak = peak.max(s.abs());
    }
    let rms = (sum_sq / count).sqrt().max(1e-12);
    let target_rms = 10.0f64.powf(-17.0 / 20.0);
    let peak_limit = (10.0f64.powf(-3.0 / 20.0) * PCM_MAX).floor();
    let gain = (target_rms * PCM_MAX / rms).min(peak_limit / peak.max(1e-12));

    sum_sq = 0.0;
    peak = 0.0;
    for s in samples().flatten() {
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

/// One resonance of a struck body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    /// Frequency in Hz, below half the sample rate of 48 kHz.
    pub frequency: f32,
    /// Time in s in which the sound falls by 60 dB.
    pub decay: f32,
    /// Amplitude after a very short blow of 1 N·s.
    pub gain: f32,
}

/// One push on a body: a contact that rises and falls as Hertz found for elastic bodies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blow {
    /// Start in s.
    pub time: f64,
    /// Force summed over the contact, in N·s.
    pub impulse: f32,
    /// Length of the contact in s, at most 1. A long contact hardly excites modes that
    /// swing several times within it, so soft or slow blows sound dull.
    pub duration: f32,
}

/// Sound of a body with the given modes under a series of blows, as `frames` mono samples at
/// 48 kHz. Blows may overlap and come in any order. Those after the end are ignored.
///
/// Uses only exactly rounded operations, so the samples have the same bits on any platform.
///
/// ```
/// use symplect3d::audio::{ring, save_wav, Blow, Mode};
///
/// // Strike a small bell twice, the second time more softly.
/// let bell = [(1200.0, 1.5, 1.0), (3300.0, 0.6, 0.5)]
///     .map(|(frequency, decay, gain)| Mode { frequency, decay, gain });
/// let blows = [(0.1, 0.02), (0.6, 0.005)]
///     .map(|(time, impulse)| Blow { time, impulse, duration: 3e-4 });
/// let samples = ring(&bell, &blows, 48_000)?;
/// let loudest = |part: &[f32]| part.iter().fold(0.0_f32, |max, s| max.max(s.abs()));
/// assert_eq!(loudest(&samples[..4_800]), 0.0);
/// assert!(loudest(&samples[4_800..9_600]) > 0.015);
/// # let path = std::env::temp_dir().join(format!("symplect3d-bell-{}.wav", std::process::id()));
/// save_wav(&samples.iter().map(|&s| [s, s]).collect::<Vec<_>>(), &path)?;
/// # std::fs::remove_file(path)?;
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn ring(modes: &[Mode], blows: &[Blow], frames: usize) -> io::Result<Vec<f32>> {
    let rate = f64::from(SAMPLE_RATE);
    if !modes.iter().all(|m| {
        m.frequency > 0.0
            && f64::from(m.frequency) < rate / 2.0
            && m.decay.is_finite()
            && m.decay >= 1e-3
            && m.gain.is_finite()
    }) {
        return Err(invalid(
            "modes need 0 < frequency < 24000, a decay of 1 ms or more and a finite gain",
        ));
    }
    if !blows.iter().all(|b| {
        b.time.is_finite()
            && b.time >= 0.0
            && b.impulse.is_finite()
            && (0.0..=1.0).contains(&b.duration)
    }) {
        return Err(invalid(
            "blows need a time of 0 or later, a finite impulse and at most 1 s of contact",
        ));
    }

    // Impulse that arrives in each sample.
    let mut push = vec![0.0; frames];
    for blow in blows {
        let start = blow.time * rate;
        if start >= frames as f64 {
            continue;
        }
        let length = f64::from(blow.duration) * rate;
        let first = start.ceil() as usize;
        let shape: Vec<f64> = (first..)
            .map(|i| (i as f64 - start) / length)
            .take_while(|&phase| phase < 1.0)
            .map(|phase| {
                let force = sin_cos((phase - 0.5) * PI).1.max(0.0);
                force * force.sqrt()
            })
            .collect();
        let total: f64 = shape.iter().sum();
        if total > 0.0 {
            for (sample, force) in push.iter_mut().skip(first).zip(&shape) {
                *sample += f64::from(blow.impulse) * force / total;
            }
        } else if let Some(sample) = push.get_mut(first) {
            // Shorter than a sample.
            *sample += f64::from(blow.impulse);
        }
    }

    let mut sound = vec![0.0; frames];
    for group in modes.chunks(LANES) {
        // Each mode is a damped oscillator that repeats its impulse response exactly.
        let mode = |l: usize| group.get(l);
        let turn: [(f64, f64); LANES] = from_fn(|l| {
            let angle = mode(l).map_or(0.0, |m| 2.0 * PI * f64::from(m.frequency) / rate);
            let (sin, cos) = sin_cos(angle - FRAC_PI_2);
            (cos, -sin)
        });
        let fall: [f64; LANES] = from_fn(|l| {
            mode(l).map_or(0.0, |m| {
                exp_minus(DECAY_60_DB / (f64::from(m.decay) * rate))
            })
        });
        let back: [f64; LANES] = from_fn(|l| 2.0 * fall[l] * turn[l].1);
        let square = fall.map(|f| f * f);
        let gain: [f64; LANES] =
            from_fn(|l| mode(l).map_or(0.0, |m| f64::from(m.gain) * fall[l] * turn[l].0));
        let (mut last, mut older) = ([0.0; LANES], [0.0; LANES]);
        let mut before = 0.0;
        for (out, &now) in sound.iter_mut().zip(&push) {
            let mut sum = 0.0;
            for l in 0..LANES {
                let next = back[l] * last[l] - square[l] * older[l] + gain[l] * before;
                older[l] = last[l];
                // Silence stays zero instead of fading through slow subnormal numbers.
                last[l] = if next.abs() < 1e-60 { 0.0 } else { next };
                sum += last[l];
            }
            *out += sum;
            before = now;
        }
    }
    Ok(sound.into_iter().map(|s| s as f32).collect())
}

/// Natural logarithm of 1000, the factor behind 60 dB. Written out, because `ln` comes from
/// the math library of the platform.
const DECAY_60_DB: f64 = 6.907_755_278_982_137;

/// Modes that [ring] computes in lockstep. Fixed, so that no host property can change the sum.
const LANES: usize = 4;

/// `exp(-x)` for `x` from 0 to 1 from its Taylor series.
fn exp_minus(x: f64) -> f64 {
    (1..=20)
        .rev()
        .fold(1.0, |sum, k| 1.0 - sum * x / f64::from(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_valid_24bit_48khz_wav() {
        for preset in [AmbiencePreset::SunsetWind, AmbiencePreset::SnowShoreSurf] {
            let mut wav = Vec::new();
            let frames = audio_frame_count(0.25).unwrap();
            let m = write_wav(&mut wav, frames, || stereo_samples(preset, frames)).unwrap();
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

    /// Amplitude of one frequency in a signal.
    fn spectrum(samples: &[f32], frequency: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, s) in samples.iter().enumerate() {
            let phase = 2.0 * PI * frequency * i as f64 / f64::from(SAMPLE_RATE);
            re += f64::from(*s) * phase.cos();
            im += f64::from(*s) * phase.sin();
        }
        re.hypot(im)
    }

    #[test]
    fn a_short_blow_rings_like_a_damped_sine_and_loses_60_db_in_the_decay_time() {
        let mode = Mode {
            frequency: 440.0,
            decay: 0.25,
            gain: 2.0,
        };
        let blow = Blow {
            time: 0.01,
            impulse: 0.5,
            duration: 0.0,
        };
        let samples = ring(&[mode], &[blow], 24_000).unwrap();
        assert!(samples[..=480].iter().all(|&s| s == 0.0));
        for (i, &s) in samples[480..].iter().enumerate() {
            let t = i as f64 / f64::from(SAMPLE_RATE);
            let expected = 10.0_f64.powf(-3.0 * t / 0.25) * (2.0 * PI * 440.0 * t).sin();
            assert!(
                (f64::from(s) - expected).abs() < 1e-5,
                "{t}: {s} {expected}"
            );
        }
    }

    #[test]
    fn long_contacts_mute_high_modes_and_blows_add_up() {
        let modes = [300.0, 600.0, 1200.0, 2400.0, 4800.0].map(|frequency| Mode {
            frequency,
            decay: 0.2,
            gain: 1.0,
        });
        let blow = |time, duration| Blow {
            time,
            impulse: 1.0,
            duration,
        };
        let sharp = ring(&modes, &[blow(0.0, 1e-4)], 24_000).unwrap();
        let dull = ring(&modes, &[blow(0.0, 1.5e-3)], 24_000).unwrap();
        let share = modes.map(|m| {
            let f = f64::from(m.frequency);
            spectrum(&dull, f) / spectrum(&sharp, f)
        });
        // The spectrum of the push, integrated independently.
        for (mode, share) in modes.iter().zip(share).take(3) {
            let (mut wave, mut total) = (0.0, 0.0);
            for i in 0..2000 {
                let phase = (f64::from(i) + 0.5) / 2000.0;
                let force = (PI * phase).sin().powf(1.5);
                let turn = 2.0 * PI * f64::from(mode.frequency) * 1.5e-3 * (phase - 0.5);
                wave += force * turn.cos();
                total += force;
            }
            let expected = (wave / total).abs();
            assert!(
                (share - expected).abs() < 0.03,
                "{mode:?}: {share} {expected}"
            );
        }
        assert!(
            share[0] > 0.7 && share[3] < 0.1 && share[4] < 0.1,
            "{share:?}"
        );

        let both = ring(&modes, &[blow(0.2, 1e-3), blow(0.0, 1e-4)], 24_000).unwrap();
        let late = ring(&modes, &[blow(0.2, 1e-3)], 24_000).unwrap();
        for ((both, a), b) in both.iter().zip(&sharp).zip(&late) {
            assert!((both - a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn invalid_modes_blows_and_samples_are_rejected() {
        let mode = Mode {
            frequency: 440.0,
            decay: 0.2,
            gain: 1.0,
        };
        let blow = Blow {
            time: 0.0,
            impulse: 1.0,
            duration: 1e-3,
        };
        for bad in [
            Mode {
                frequency: 0.0,
                ..mode
            },
            Mode {
                frequency: 24_000.0,
                ..mode
            },
            Mode { decay: 0.0, ..mode },
            Mode {
                gain: f32::NAN,
                ..mode
            },
        ] {
            assert!(ring(&[bad], &[blow], 10).is_err(), "{bad:?}");
        }
        for bad in [
            Blow { time: -1.0, ..blow },
            Blow {
                impulse: f32::INFINITY,
                ..blow
            },
            Blow {
                duration: 1.1,
                ..blow
            },
        ] {
            assert!(ring(&[mode], &[bad], 10).is_err(), "{bad:?}");
        }
        // A blow after the end and an empty clip are fine.
        let late = Blow {
            time: 1e300,
            ..blow
        };
        assert_eq!(ring(&[mode], &[late], 10).unwrap(), [0.0; 10]);
        assert!(ring(&[], &[blow], 0).unwrap().is_empty());
        let path = std::env::temp_dir().join("symplect3d-never-written.wav");
        assert!(save_wav(&[], &path).is_err());
        assert!(save_wav(&[[0.0, f32::NAN]], &path).is_err());
        assert!(!path.exists());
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
