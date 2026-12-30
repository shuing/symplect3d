#![allow(clippy::disallowed_methods)]
use std::f64::consts::PI;

use symplect3d::audio::{
    synthesize_asmr, synthesize_wav, synthesize_wav_with, AmbiencePreset, AsmrAmbience,
    AudioMetrics, AudioProfile,
};

const PRESETS: [AmbiencePreset; 2] = [AmbiencePreset::SunsetWind, AmbiencePreset::SnowShoreSurf];

/// The bytes of a synthesized file.
fn wav(preset: AmbiencePreset, profile: AudioProfile, seconds: f32) -> Vec<u8> {
    let name = format!(
        "symplect3d-profile-{}-{preset:?}-{profile:?}-{seconds}-{:?}.wav",
        std::process::id(),
        std::thread::current().id()
    );
    let path = std::env::temp_dir().join(name);
    let metrics = synthesize_wav_with(preset, profile, seconds, &path).unwrap();
    assert!(metrics.peak_dbfs <= -3.0 && metrics.rms_dbfs <= -16.99);
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    bytes
}

/// Discrete Fourier transform of a power of two of values, as `(re, im)`.
fn fourier(values: &mut [(f64, f64)]) {
    let n = values.len();
    assert!(n.is_power_of_two());
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            values.swap(i, j);
        }
    }
    let mut size = 2;
    while size <= n {
        for k in 0..size / 2 {
            let (im, re) = (-2.0 * PI * k as f64 / size as f64).sin_cos();
            for start in (0..n).step_by(size) {
                let (a, b) = (values[start + k], values[start + k + size / 2]);
                let turned = (b.0 * re - b.1 * im, b.0 * im + b.1 * re);
                values[start + k] = (a.0 + turned.0, a.1 + turned.1);
                values[start + k + size / 2] = (a.0 - turned.0, a.1 - turned.1);
            }
        }
        size *= 2;
    }
}

/// Shares of the energy of both channels below 200 Hz, from there to 2 kHz and above.
fn band_shares(wav: &[u8]) -> [f64; 3] {
    let frames = (wav.len() - 44) / 6;
    let size = frames.next_power_of_two();
    let mut bands = [0.0; 3];
    for channel in 0..2 {
        // Zeros after the end only sample the same spectrum more finely.
        let mut values = vec![(0.0, 0.0); size];
        for (i, value) in values.iter_mut().take(frames).enumerate() {
            let at = 44 + i * 6 + channel * 3;
            let pcm = i32::from_le_bytes([0, wav[at], wav[at + 1], wav[at + 2]]) >> 8;
            value.0 = f64::from(pcm);
        }
        fourier(&mut values);
        for (bin, &(re, im)) in values.iter().take(size / 2 + 1).enumerate() {
            let frequency = bin as f64 * 48_000.0 / size as f64;
            let band = usize::from(frequency >= 200.0) + usize::from(frequency > 2_000.0);
            let mirrored = if bin == 0 || bin == size / 2 {
                1.0
            } else {
                2.0
            };
            bands[band] += mirrored * (re * re + im * im);
        }
    }
    let total: f64 = bands.iter().sum();
    bands.map(|energy| energy / total)
}

#[test]
fn the_transform_places_a_tone_in_its_band() {
    for (frequency, expected) in [(100.0, 0), (1_000.0, 1), (5_000.0, 2)] {
        let mut file = vec![0; 44];
        for i in 0..4096 {
            let s = (2.0 * PI * frequency * f64::from(i) / 48_000.0).sin();
            let pcm = ((s * 1e6) as i32).to_le_bytes();
            file.extend_from_slice(&pcm[..3]);
            file.extend_from_slice(&pcm[..3]);
        }
        let shares = band_shares(&file);
        assert!(shares[expected] > 0.95, "{frequency}: {shares:?}");
    }
}

/// CRC-32 of the files that the v0.3.0 program wrote.
#[test]
fn the_default_sound_has_the_bytes_of_v0_3_0() {
    for (preset, seconds, expected) in [
        (AmbiencePreset::SunsetWind, 5.0, 0x2454_ebff),
        (AmbiencePreset::SunsetWind, 30.0, 0xcc58_49be),
        (AmbiencePreset::SnowShoreSurf, 5.0, 0x8577_1d2b),
        (AmbiencePreset::SnowShoreSurf, 30.0, 0x7311_3937),
    ] {
        let legacy = wav(preset, AudioProfile::default(), seconds);
        assert_eq!(crc32fast::hash(&legacy), expected, "{preset:?} {seconds}");
    }
    let path = std::env::temp_dir().join(format!("symplect3d-legacy-{}.wav", std::process::id()));
    synthesize_wav(AmbiencePreset::SunsetWind, 5.0, &path).unwrap();
    assert_eq!(crc32fast::hash(&std::fs::read(&path).unwrap()), 0x2454_ebff);
    std::fs::remove_file(path).unwrap();
}

/// Fixed checksums, so that every platform in the checks gives the same bytes.
#[test]
fn the_balanced_sound_has_the_same_bytes_everywhere() {
    for (preset, expected) in [
        (AmbiencePreset::SunsetWind, 0xa489_3125),
        (AmbiencePreset::SnowShoreSurf, 0xf384_6934),
    ] {
        let balanced = wav(preset, AudioProfile::Balanced, 5.0);
        assert_eq!(crc32fast::hash(&balanced), expected, "{preset:?}");
    }
}

#[test]
fn the_balanced_sound_moves_energy_above_200_hz() {
    for preset in PRESETS {
        for seconds in [5.0, 30.0] {
            let legacy = band_shares(&wav(preset, AudioProfile::Legacy, seconds));
            let balanced = band_shares(&wav(preset, AudioProfile::Balanced, seconds));
            let context = format!("{preset:?} {seconds} s: {legacy:?} {balanced:?}");
            println!("{context}");
            assert!(legacy[0] > 0.8, "{context}");
            // Neither gone nor dominant.
            assert!((0.1..0.35).contains(&balanced[0]), "{context}");
            assert!(balanced[1] > 0.4, "{context}");
            assert!((0.05..0.45).contains(&balanced[2]), "{context}");
        }
    }
}

const PLACES: [AsmrAmbience; 2] = [AsmrAmbience::WinterSnow, AsmrAmbience::RockyShore];

/// The bytes and the levels of a close ambience.
fn asmr(place: AsmrAmbience, seconds: f32) -> (Vec<u8>, AudioMetrics) {
    let name = format!(
        "symplect3d-asmr-{}-{place:?}-{seconds}-{:?}.wav",
        std::process::id(),
        std::thread::current().id()
    );
    let path = std::env::temp_dir().join(name);
    let metrics = synthesize_asmr(place, seconds, &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    (bytes, metrics)
}

/// The samples of one channel, from -1 to 1.
fn channel(wav: &[u8], channel: usize) -> Vec<f64> {
    wav[44..]
        .chunks_exact(6)
        .map(|frame| {
            let s = &frame[channel * 3..][..3];
            f64::from(i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) / 8_388_608.0
        })
        .collect()
}

/// Fixed checksums, so that every platform in the checks gives the same bytes.
#[test]
fn the_close_places_have_the_same_bytes_everywhere() {
    for (place, expected) in PLACES.into_iter().zip([0x2214_b275, 0xd6ef_9de1]) {
        let (first, _) = asmr(place, 5.0);
        assert!(first == asmr(place, 5.0).0, "{place:?}");
        let found = crc32fast::hash(&first);
        assert_eq!(found, expected, "{place:?}: {found:#010x}");
        assert_eq!(first.len(), 44 + 5 * 48_000 * 6);
    }
}

#[test]
fn the_close_places_have_no_rumble_and_a_balanced_spectrum() {
    // The surf is brighter than the snowfall, and neither is dull or sharp.
    for (place, middle) in PLACES.into_iter().zip([0.55..0.70, 0.40..0.58]) {
        for seconds in [5.0, 20.0] {
            let shares = band_shares(&asmr(place, seconds).0);
            let context = format!("{place:?} {seconds} s: {shares:?}");
            println!("{context}");
            assert!(shares[0] < 0.003, "{context}");
            assert!(middle.contains(&shares[1]), "{context}");
        }
    }
}

#[test]
fn the_close_places_stay_within_their_levels() {
    // The snowfall is even, and the surf comes and goes without a long pause.
    for (place, levels) in PLACES.into_iter().zip([-4.0..4.0, -7.5..5.0]) {
        let (wav, metrics) = asmr(place, 30.0);
        let sides = [0, 1].map(|c| channel(&wav, c));
        let peak = sides.iter().flatten().fold(0.0, |a: f64, s| a.max(s.abs()));
        assert!(peak <= 0.7080 && metrics.peak_dbfs <= -3.0, "{peak}");
        let power = |s: &[f64]| s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64;
        let all = 5.0 * (power(&sides[0]) * power(&sides[1])).log10();
        assert!((-30.0..-17.0).contains(&all), "{place:?}: {all}");
        assert!((all - metrics.rms_dbfs).abs() < 0.1, "{all}");
        for side in &sides {
            // No drift, and every second is about as loud as the others.
            assert!((side.iter().sum::<f64>() / side.len() as f64).abs() < 1e-4);
            for second in side[48_000..29 * 48_000].chunks_exact(48_000) {
                let level = 10.0 * power(second).log10() - all;
                assert!(levels.contains(&level), "{place:?}: {level}");
            }
        }
        // The two ears hear different events at the same loudness.
        let across = sides[0]
            .iter()
            .zip(&sides[1])
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let correlation = across / side_len(&sides) / (power(&sides[0]) * power(&sides[1])).sqrt();
        assert!(
            (-0.2..0.7).contains(&correlation),
            "{place:?}: {correlation}"
        );
        assert!((10.0 * (power(&sides[0]) / power(&sides[1])).log10()).abs() < 1.5);
        // It does not repeat: no second equals another one.
        let seconds: Vec<_> = sides[0][48_000..].chunks_exact(48_000).collect();
        for (i, a) in seconds.iter().enumerate() {
            assert!(seconds[..i].iter().all(|b| a != b));
        }
    }
}

fn side_len(sides: &[Vec<f64>; 2]) -> f64 {
    sides[0].len() as f64
}

#[test]
fn the_close_places_reject_a_bad_duration_and_leave_the_file() {
    let path = std::env::temp_dir().join(format!("symplect3d-asmr-bad-{}", std::process::id()));
    std::fs::write(&path, b"kept").unwrap();
    for place in PLACES {
        for seconds in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e9] {
            assert!(synthesize_asmr(place, seconds, &path).is_err(), "{seconds}");
        }
    }
    assert_eq!(std::fs::read(&path).unwrap(), b"kept");
    std::fs::remove_file(path).unwrap();
}
