// Expected values come from the maths library of the host, not from the one under test.
#![allow(clippy::disallowed_methods)]

use std::f64::consts::TAU;

use symplect3d::glam::Vec2;
use symplect3d::sea::{Sea, SeaFrame, SeaTile, WaveBand};

const TILES: [(usize, f32); 3] = [(256, 97.0), (128, 23.0), (64, 5.3)];

fn tiles(list: &[(usize, f32)]) -> Vec<SeaTile> {
    list.iter()
        .map(|&(texels, edge)| SeaTile { texels, edge })
        .collect()
}

fn band(wavelength: f32, rms: f32) -> WaveBand {
    WaveBand {
        wavelength,
        rms,
        width: 0.4,
        direction: Vec2::new(0.6, 0.8),
        spread: 4.0,
    }
}

fn choppy() -> SeaFrame {
    Sea::new(&tiles(&TILES), &[band(20.0, 0.3), band(2.0, 0.05)], 30.0, 7)
        .unwrap()
        .at_time(3.0)
        .unwrap()
}

/// Root of the mean square over points that fit no period of the tiles.
fn measured_rms(frame: &SeaFrame) -> f64 {
    let n = 400;
    let sum: f64 = (0..n * n)
        .map(|i| {
            let p = Vec2::new((i % n) as f32, (i / n) as f32) * 2.618;
            f64::from(frame.height(p)).powi(2)
        })
        .sum();
    (sum / f64::from(n * n)).sqrt()
}

#[test]
fn the_rms_over_a_tile_of_512_texels_is_the_one_asked_for() {
    let sea = Sea::new(
        &tiles(&[(512, 97.0)]),
        &[band(10.0, 0.25)],
        f32::INFINITY,
        1,
    )
    .unwrap();
    let frame = sea.at_time(1.5).unwrap();
    let sum: f64 = (0..512 * 512)
        .map(|i| {
            let p = Vec2::new((i % 512) as f32, (i / 512) as f32) * (97.0 / 512.0);
            f64::from(frame.height(p)).powi(2)
        })
        .sum();
    let rms = (sum / (512.0 * 512.0)).sqrt();
    assert!((rms / 0.25 - 1.0).abs() < 0.05, "{rms}");
}

#[test]
fn bands_over_several_tiles_add_their_variances() {
    let bands = [band(20.0, 0.3), band(3.0, 0.2), band(0.6, 0.1)];
    let sea = Sea::new(&tiles(&TILES), &bands, f32::INFINITY, 3).unwrap();
    let expected = (0.3f64 * 0.3 + 0.2 * 0.2 + 0.1 * 0.1).sqrt();
    let rms = measured_rms(&sea.at_time(0.7).unwrap());
    assert!((rms / expected - 1.0).abs() < 0.05, "{rms} for {expected}");
}

/// Speed in m/s of a single wave along x, from its phase `dt` seconds apart.
fn measured_speed(wavelength: f32, depth: f32, dt: f32) -> f64 {
    let edge = 8.0 * wavelength;
    let narrow = WaveBand {
        wavelength,
        rms: wavelength / 100.0,
        width: 0.001,
        direction: Vec2::X,
        spread: 200.0,
    };
    let sea = Sea::new(&tiles(&[(64, edge)]), &[narrow], depth, 11).unwrap();
    let k = TAU / f64::from(wavelength);
    let phase = |t: f32| {
        let frame = sea.at_time(t).unwrap();
        let (mut re, mut im) = (0.0, 0.0);
        for i in 0..64 {
            let x = i as f32 * edge / 64.0;
            let h = f64::from(frame.height(Vec2::new(x, 0.0)));
            re += h * (k * f64::from(x)).cos();
            im -= h * (k * f64::from(x)).sin();
        }
        im.atan2(re)
    };
    // A wave along +x loses phase as time goes on.
    let lost = (phase(0.0) - phase(dt)).rem_euclid(TAU);
    lost / (k * f64::from(dt))
}

#[test]
fn waves_travel_at_the_speed_of_the_dispersion_relation() {
    // The 2 cm wave runs through 1.16 periods in 0.1 s, so it is measured over 0.02 s.
    for (wavelength, depth, dt) in [
        (10.0, f32::INFINITY, 0.1),
        (1.0, f32::INFINITY, 0.1),
        (0.02, f32::INFINITY, 0.02),
        (10.0, 1.0, 0.1),
    ] {
        let k = TAU / f64::from(wavelength);
        let tanh = (k * f64::from(depth)).tanh();
        let expected = ((9.81 / k + 7.2e-5 * k) * tanh).sqrt();
        let speed = measured_speed(wavelength, depth, dt);
        assert!(
            (speed / expected - 1.0).abs() < 0.01,
            "{wavelength} m over {depth} m: {speed} for {expected}"
        );
    }
}

#[test]
fn height_and_slope_are_continuous_across_the_edges_of_tiles() {
    let frame = choppy();
    for (texels, edge) in TILES {
        let step = edge / texels as f32;
        let near = 2e-3 * step;
        for seam in [-1.0, 0.0, 1.0, 2.0] {
            for i in 0..50 {
                let other = i as f32 * 0.37 * edge / 7.0;
                for (at, across) in [
                    (Vec2::new(seam * edge, other), Vec2::X),
                    (Vec2::new(other, seam * edge), Vec2::Y),
                ] {
                    let (a, b) = (at - across * near, at + across * near);
                    let run = (b - a).dot(across);
                    let slope = 0.5 * (frame.slope(a) + frame.slope(b));
                    let jump = frame.height(b) - frame.height(a) - slope.dot(across) * run;
                    assert!(jump.abs() < 2e-5, "height jumps by {jump} at {at}");
                    let bend = (frame.slope(b) - frame.slope(a)).length();
                    assert!(bend < 0.01, "slope jumps by {bend} at {at}");
                }
            }
        }
    }
}

/// Between the samples the patches follow the wave, along both axes at once too.
#[test]
fn a_wave_keeps_its_shape_between_the_samples() {
    let edge = 16.0;
    // One wave that runs 4 times over the tile along x and along z.
    let diagonal = WaveBand {
        wavelength: edge / (4.0 * std::f32::consts::SQRT_2),
        rms: 0.1,
        width: 0.001,
        direction: Vec2::ONE,
        spread: 200.0,
    };
    let sea = Sea::new(&tiles(&[(32, edge)]), &[diagonal], f32::INFINITY, 2).unwrap();
    let frame = sea.at_time(0.0).unwrap();
    let k = TAU / f64::from(edge) * 4.0;
    // Amplitude and phase from the origin and a point a quarter of a period further.
    let at_origin = f64::from(frame.height(Vec2::ZERO));
    let quarter = f64::from(frame.height(Vec2::new(edge / 16.0, 0.0)));
    let amplitude = at_origin.hypot(quarter);
    let phase = (-quarter).atan2(at_origin);
    for i in 0..400 {
        let p = Vec2::new(i as f32 * 0.0731, i as f32 * 0.0517);
        let angle = k * (f64::from(p.x) + f64::from(p.y)) + phase;
        let off = f64::from(frame.height(p)) - amplitude * angle.cos();
        assert!(off.abs() < 0.004 * amplitude, "{off} at {p}");
    }
}

#[test]
fn every_tile_repeats_after_its_edge() {
    for (texels, edge) in TILES {
        let sea = Sea::new(&tiles(&[(texels, edge)]), &[band(edge / 8.0, 0.1)], 30.0, 7).unwrap();
        let frame = sea.at_time(2.0).unwrap();
        for i in 0..100 {
            let p = Vec2::new(i as f32 * 0.71, i as f32 * 0.43) * (edge / 40.0);
            for shift in [Vec2::X, Vec2::Y] {
                let q = p + shift * edge;
                assert!((frame.height(p) - frame.height(q)).abs() < 1e-4, "{p}");
                assert!((frame.slope(p) - frame.slope(q)).length() < 1e-3, "{p}");
            }
        }
    }
}

#[test]
fn the_slope_is_the_derivative_of_the_height() {
    let frame = choppy();
    let near = 2e-3;
    for i in 0..500 {
        let p = Vec2::new(i as f32 * 0.113, i as f32 * 0.071);
        let difference = Vec2::new(
            frame.height(p + Vec2::X * near) - frame.height(p - Vec2::X * near),
            frame.height(p + Vec2::Y * near) - frame.height(p - Vec2::Y * near),
        ) / (2.0 * near);
        let off = (difference - frame.slope(p)).length();
        assert!(off < 5e-3, "{off} at {p}");
    }
}

#[test]
fn no_point_rises_above_the_bound() {
    let frame = choppy();
    let bound = frame.max_height();
    let mut highest = 0.0f32;
    for i in 0..200_000 {
        let p = Vec2::new((i % 500) as f32, (i / 500) as f32) * 0.173;
        highest = highest.max(frame.height(p).abs());
    }
    assert!(highest <= bound, "{highest} above {bound}");
    // Loose by no more than the crests of tiles that do not meet.
    assert!(bound < 4.0 * highest, "{bound} for {highest}");
}

/// Bits of heights and slopes at points over all tiles.
fn bits(frame: &SeaFrame) -> Vec<u32> {
    (0..300)
        .flat_map(|i| {
            let p = Vec2::new(i as f32 * 1.37, i as f32 * -0.91);
            let slope = frame.slope(p);
            [frame.height(p), slope.x, slope.y].map(f32::to_bits)
        })
        .collect()
}

#[test]
fn a_frame_depends_on_its_time_alone() {
    let make = || Sea::new(&tiles(&TILES), &[band(20.0, 0.3)], 30.0, 7).unwrap();
    let sea = make();
    let first = bits(&sea.at_time(12.5).unwrap());
    let other = bits(&sea.at_time(1000.0).unwrap());
    assert_ne!(first, other);
    assert_eq!(first, bits(&sea.at_time(12.5).unwrap()));
    assert_eq!(first, bits(&make().at_time(12.5).unwrap()));
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(first, pool.install(|| bits(&make().at_time(12.5).unwrap())));
    }
    let seeded = Sea::new(&tiles(&TILES), &[band(20.0, 0.3)], 30.0, 8).unwrap();
    assert_ne!(first, bits(&seeded.at_time(12.5).unwrap()));
}

/// The same numbers on every platform that runs the tests.
#[test]
fn the_sea_of_a_seed_is_the_same_everywhere() {
    let hash = bits(&choppy())
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, &b| {
            (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    assert_eq!(hash, 0x9bb6_b5d3_df66_6597, "{hash:#018x}");
}

#[test]
fn invalid_input_is_an_error_and_no_panic() {
    let tile = tiles(&[(64, 50.0)]);
    let good = band(5.0, 0.1);
    let fails = |t: &[SeaTile], b: &[WaveBand], depth: f32| Sea::new(t, b, depth, 0).is_err();
    assert!(!fails(&tile, &[good], 10.0));
    assert!(fails(&[], &[good], 10.0));
    assert!(fails(&tile, &[], 10.0));
    for texels in [0, 1, 2, 3, 63, 100, 4096, 1 << 31, 1 << (usize::BITS - 1)] {
        assert!(fails(&tiles(&[(texels, 50.0)]), &[good], 10.0), "{texels}");
    }
    for edge in [0.0, -1.0, 1e-9, 1e9, f32::NAN, f32::INFINITY] {
        assert!(fails(&tiles(&[(64, edge)]), &[good], 10.0), "{edge}");
    }
    assert!(fails(&tiles(&[(64, 5.0), (64, 50.0)]), &[good], 10.0));
    for depth in [0.0, -1.0, f32::NAN, f32::NEG_INFINITY] {
        assert!(fails(&tile, &[good], depth), "{depth}");
    }
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(fails(
            &tile,
            &[WaveBand {
                wavelength: bad,
                ..good
            }],
            10.0
        ));
        assert!(fails(&tile, &[WaveBand { width: bad, ..good }], 10.0));
        if bad != 0.0 {
            assert!(fails(&tile, &[WaveBand { rms: bad, ..good }], 10.0));
            assert!(fails(
                &tile,
                &[WaveBand {
                    spread: bad,
                    ..good
                }],
                10.0
            ));
        }
    }
    for direction in [Vec2::ZERO, Vec2::new(f32::NAN, 1.0)] {
        assert!(fails(&tile, &[WaveBand { direction, ..good }], 10.0));
    }
    // Longer than the tile, and shorter than two of its samples.
    assert!(fails(&tile, &[band(51.0, 0.1)], 10.0));
    assert!(fails(&tile, &[band(1.5, 0.1)], 10.0));
    // No wave of the tile is close enough to so narrow a band.
    assert!(fails(
        &tile,
        &[WaveBand {
            width: 1e-6,
            ..band(7.3, 0.1)
        }],
        10.0
    ));

    let sea = Sea::new(&tile, &[good], 10.0, 0).unwrap();
    for t in [f32::NAN, f32::INFINITY] {
        assert!(sea.at_time(t).is_err());
    }
    let frame = sea.at_time(f32::MAX).unwrap();
    assert!(frame.height(Vec2::splat(f32::MAX)).is_finite());
    assert!(frame.slope(Vec2::splat(-1e30)).is_finite());
    assert!(frame.height(Vec2::new(f32::NAN, 0.0)).is_nan());
    assert_eq!(frame.slope(Vec2::new(0.0, f32::INFINITY)), Vec2::ZERO);

    let still = Sea::new(&tile, &[band(5.0, 0.0)], 10.0, 0).unwrap();
    assert_eq!(still.at_time(1.0).unwrap().max_height(), 0.0);
}
