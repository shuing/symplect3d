// The reference integral is compared with a tolerance, so it may use the math of the platform.
#![allow(clippy::disallowed_methods)]

use std::f64::consts::PI;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::foam::{FilmReflectance, Froth, Lather, LatherStep};
use symplect3d::glam::Vec3;
use symplect3d::math::hash_u32;

fn unit(seed: u32) -> f32 {
    (hash_u32(seed) >> 8) as f32 / 16_777_216.0
}

/// The reflectance of the module documentation, computed again in double precision: Fresnel
/// from the angles, Airy as a ratio of intensities and Simpson's rule in steps of 1 nm.
fn reference(n: f64, thickness_nm: f64, cos: f64) -> [f64; 3] {
    let lobe = |l: f64, mean: f64, below: f64, above: f64| {
        let s = (l - mean) / if l < mean { below } else { above };
        (-0.5 * s * s).exp()
    };
    let outer = cos.acos();
    let inner = (outer.sin() / n).asin();
    // At normal incidence both ratios are 0 / 0 and tend to the same limit.
    let faces = if outer < 1e-6 {
        let r = (n - 1.0) / (n + 1.0);
        [r * r; 2]
    } else {
        let s = (outer - inner).sin() / (outer + inner).sin();
        let p = (outer - inner).tan() / (outer + inner).tan();
        [s * s, p * p]
    };
    let (mut sum, mut white) = ([0.0; 3], [0.0; 3]);
    for i in 0..=400 {
        let l = 380.0 + f64::from(i);
        let weight = match i {
            0 | 400 => 1.0,
            _ if i % 2 == 1 => 4.0,
            _ => 2.0,
        };
        let x = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7)
            - 0.065 * lobe(l, 501.1, 20.4, 26.2);
        let y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
        let z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
        let phase = 4.0 * PI * n * thickness_nm * inner.cos() / l;
        let film: f64 = faces
            .iter()
            .map(|&r| {
                let top = 2.0 * r * (1.0 - phase.cos());
                let bottom = 1.0 + r * r - 2.0 * r * phase.cos();
                if top == 0.0 {
                    0.0
                } else {
                    0.5 * top / bottom
                }
            })
            .sum();
        let rgb = [
            3.2406 * x - 1.5372 * y - 0.4986 * z,
            -0.9689 * x + 1.8758 * y + 0.0415 * z,
            0.0557 * x - 0.2040 * y + 1.0570 * z,
        ];
        for c in 0..3 {
            sum[c] += weight * rgb[c] * film;
            white[c] += weight * rgb[c];
        }
    }
    std::array::from_fn(|c| (sum[c] / white[c]).clamp(0.0, 1.0))
}

#[test]
fn film_reflects_nothing_at_zero_thickness() {
    let film = FilmReflectance::new(1.33).unwrap();
    for cos in [0.0, 0.01, 0.3, 1.0, -0.7] {
        assert_eq!(film.at(0.0, cos), Vec3::ZERO);
    }
    // A black film of a few nm follows from the formula.
    assert!(film.at(5e-9, 1.0).max_element() < 2e-3);
    for (h, cos) in [(-1e-9, 1.0), (f32::NAN, 1.0), (1e-7, f32::NAN)] {
        assert_eq!(film.at(h, cos), Vec3::ZERO);
    }
    for n in [0.9, 5.0, f32::NAN] {
        assert!(FilmReflectance::new(n).is_err());
    }
}

#[test]
fn film_table_matches_a_double_precision_integral() {
    for n in [1.33f32, 1.5] {
        let film = FilmReflectance::new(n).unwrap();
        for cos in [1.0f32, 0.93, 0.71, 0.52, 0.33, 0.2, 0.12, 0.05] {
            let tolerance = if cos >= 0.2 { 0.001 } else { 0.01 };
            let inside = (1.0 - (1.0 - f64::from(cos).powi(2)) / f64::from(n).powi(2)).sqrt();
            // Thicknesses off the nodes, up to where the table starts to fade.
            let limit = 2990.0 / (f64::from(n) * inside);
            let mut nm = 0.7f64;
            while nm < limit {
                let got = film.at(nm as f32 * 1e-9, cos);
                let want = reference(f64::from(n), f64::from(nm as f32), f64::from(cos));
                for c in 0..3 {
                    let error = (f64::from(got[c]) - want[c]).abs();
                    assert!(error < tolerance, "n {n} cos {cos} {nm} nm: {got} {want:?}");
                }
                nm += if nm < 100.0 { 3.3 } else { 17.9 };
            }
        }
    }
}

#[test]
fn film_reflects_at_most_all_light_and_thick_films_are_grey() {
    let film = FilmReflectance::new(1.33).unwrap();
    for i in 0..=100 {
        let cos = i as f32 / 100.0;
        for k in 0..900 {
            let color = film.at(k as f32 * 4.1e-9, cos);
            assert!(color.cmpge(Vec3::ZERO).all() && color.cmple(Vec3::ONE).all());
        }
    }
    // The mean over all fringes of both polarizations at normal incidence.
    let face = (0.33f32 / 2.33).powi(2);
    let grey = 2.0 * face / (1.0 + face);
    for h in [3.2e-6, 1e-3, f32::INFINITY] {
        assert!((film.at(h, 1.0) - Vec3::splat(grey)).abs().max_element() < 1e-6);
    }
    // And the colors approach it without a jump.
    let mut last = film.at(1.9e-6, 1.0);
    for k in 1..3000 {
        let next = film.at(1.9e-6 + k as f32 * 0.5e-9, 1.0);
        assert!((next - last).abs().max_element() < 2e-3);
        last = next;
    }
    assert!(
        (film.at(2.9e-6, 1.0) - Vec3::splat(grey))
            .abs()
            .max_element()
            < 2e-3
    );
}

/// A heap of `n` bubbles on a jittered lattice, close enough to press into each other.
fn heap(n: u32, froth: Froth) -> Lather {
    let mut lather = Lather::new(froth).unwrap();
    let side = (f64::from(n) / 6.0).sqrt().ceil() as u32;
    for i in 0..n {
        let cell = Vec3::new(
            (i % side) as f32,
            (i / side % side) as f32,
            (i / side / side) as f32,
        );
        let jitter = Vec3::new(unit(4 * i), unit(4 * i + 1), unit(4 * i + 2)) - 0.5;
        let p = (cell + jitter * 0.6 + Vec3::Z * 0.7) * 1.4e-3;
        let r = 0.5e-3 + 0.7e-3 * unit(4 * i + 3) * unit(4 * i + 3);
        lather
            .add(p, r, 100e-9 + 700e-9 * unit(i ^ 0x5555))
            .unwrap();
    }
    lather
}

fn run(lather: &mut Lather, steps: u32) {
    for _ in 0..steps {
        lather
            .step_with(&CpuRayonBackend::new(), LatherStep::default())
            .unwrap();
    }
}

/// Properties under which films drain, burst and coarsen within a test.
fn lively() -> Froth {
    Froth {
        coarsening: 1e-7,
        drain_time: 0.02,
        rupture: 120e-9,
        ..Froth::default()
    }
}

#[test]
fn lather_has_the_same_bits_at_any_thread_count() {
    let results: Vec<(u64, usize)> = [1, 2, 4, 10]
        .into_iter()
        .map(|threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut lather = heap(1500, lively());
                run(&mut lather, 8);
                (lather.state_hash(), lather.len())
            })
        })
        .collect();
    assert!(results[0].1 < 1500, "no bubble vanished: {results:?}");
    assert!(results.iter().all(|r| *r == results[0]), "{results:?}");
}

#[test]
fn the_order_of_the_bubbles_does_not_change_their_bits() {
    let mut lather = heap(700, lively());
    let mut turned = lather.clone();
    turned.position.reverse();
    turned.velocity.reverse();
    turned.radius.reverse();
    turned.age.reverse();
    turned.film.reverse();
    turned.id.reverse();
    run(&mut lather, 6);
    run(&mut turned, 6);
    let sorted = |l: &Lather| {
        let mut all: Vec<_> = (0..l.len())
            .map(|i| {
                let p = l.position[i].to_array().map(f32::to_bits);
                (l.id[i], p, l.radius[i].to_bits(), l.film[i].to_bits())
            })
            .collect();
        all.sort_unstable();
        all
    };
    assert!(lather.len() < 700);
    assert_eq!(sorted(&lather), sorted(&turned));
    assert_eq!(lather.released.to_bits(), turned.released.to_bits());
}

#[test]
fn a_saved_lather_resumes_with_the_same_bits() {
    let mut lather = heap(500, lively());
    run(&mut lather, 4);
    let mut resumed = Lather::new(*lather.froth()).unwrap();
    resumed.position = lather.position.clone();
    resumed.velocity = lather.velocity.clone();
    resumed.radius = lather.radius.clone();
    resumed.age = lather.age.clone();
    resumed.film = lather.film.clone();
    resumed.id = lather.id.clone();
    resumed.next_id = lather.next_id;
    resumed.released = lather.released;
    assert_eq!(resumed.state_hash(), lather.state_hash());
    run(&mut lather, 4);
    run(&mut resumed, 4);
    assert_eq!(resumed.state_hash(), lather.state_hash());
}

#[test]
fn coarsening_moves_gas_from_small_to_large_bubbles_and_keeps_all_of_it() {
    // One step of two bubbles against the formula.
    let froth = Froth {
        coarsening: 1e-7,
        rupture: 0.0,
        ..Froth::default()
    };
    let mut pair = Lather::new(froth).unwrap();
    let (a, b) = (1.0e-3f32, 0.6e-3f32);
    pair.add(Vec3::new(0.0, 0.0, 0.8e-3), a, 500e-9).unwrap();
    pair.add(Vec3::new(1.4e-3, 0.0, 0.8 * b), b, 500e-9)
        .unwrap();
    let dt = 0.1;
    pair.step_with(
        &CpuRayonBackend::new(),
        LatherStep {
            dt,
            gravity: Vec3::ZERO,
            substeps: 1,
        },
    )
    .unwrap();
    let d = f64::from(pair.position[0].distance(pair.position[1]));
    let (ra, rb) = (f64::from(a), f64::from(b));
    let h = (d * d + ra * ra - rb * rb) / (2.0 * d);
    let area = PI * (ra * ra - h * h);
    let moved = 1e-7 * f64::from(dt) * area * (1.0 / rb - 1.0 / ra);
    let grown = 4.0 / 3.0 * PI * (f64::from(pair.radius[0]).powi(3) - ra.powi(3));
    assert!(moved > 0.0);
    assert!((grown - moved).abs() < 0.02 * moved, "{grown} {moved}");

    let mut lather = heap(800, froth);
    let before = lather.gas_volume();
    let radii = lather.radius.clone();
    run(&mut lather, 30);
    // No bubble was small enough to vanish, so the whole balance is diffusion.
    assert_eq!(lather.len(), 800);
    assert_eq!(lather.released, 0.0);
    let changed = radii.iter().zip(&lather.radius).filter(|(a, b)| a != b);
    assert!(changed.count() > 700);
    let error = (lather.gas_volume() - before).abs() / before;
    assert!(error < 2e-6, "{error}");
}

#[test]
fn vanishing_bubbles_hand_on_or_release_their_gas() {
    // Fast diffusion empties small bubbles into their neighbors.
    let froth = Froth {
        coarsening: 3e-6,
        rupture: 0.0,
        ..Froth::default()
    };
    let mut lather = heap(600, froth);
    let before = lather.gas_volume();
    run(&mut lather, 60);
    assert!(lather.len() < 590, "{}", lather.len());
    let total = lather.gas_volume() + lather.released;
    assert!((total - before).abs() < 2e-6 * before);

    let mut lather = heap(600, lively());
    let before = lather.gas_volume();
    run(&mut lather, 20);
    assert!(lather.released > 0.01 * before);
    let total = lather.gas_volume() + lather.released;
    assert!((total - before).abs() < 2e-6 * before);
}

#[test]
fn an_exposed_film_drains_as_the_equation_says() {
    let froth = Froth {
        rupture: 0.0,
        drain_time: 0.5,
        ..Froth::default()
    };
    let mut lather = Lather::new(froth).unwrap();
    lather
        .add(Vec3::new(0.0, 0.0, 1.6e-3), 2e-3, 800e-9)
        .unwrap();
    run(&mut lather, 45);
    // dh/dt = -h³ (r / 1 mm)² / (drain_time (1 µm)²) from 0.8 µm on a 2 mm bubble.
    let want = 0.8 / (1.0 + 2.0 * 1.5 * 0.8f64.powi(2) * 4.0 / 0.5).sqrt() * 1e-6;
    let got = f64::from(lather.film[0]);
    assert!((got / want - 1.0).abs() < 1e-4, "{got} {want}");
    assert!((lather.age[0] - 1.5).abs() < 1e-5);
}

#[test]
fn a_bubble_on_the_wall_slides_at_the_speed_of_the_force_balance() {
    let froth = Froth {
        rupture: 0.0,
        ..Froth::default()
    };
    let r = 1e-3f32;
    let mut lather = Lather::new(froth).unwrap();
    lather.add(Vec3::new(0.0, 0.0, 0.8 * r), r, 500e-9).unwrap();
    run(&mut lather, 30);
    let mass = 120.0 * 4.0 / 3.0 * PI as f32 * r * r * r;
    let drag = 2400.0 * PI as f32 * r * r * 1.1;
    let speed = mass * 9.81 / drag;
    assert!((lather.velocity[0].y + speed).abs() < 1e-3 * speed);
    assert!((lather.position[0].y + speed).abs() < 1e-3 * speed);
    assert!((lather.position[0].z - 0.8 * r).abs() < 1e-3 * r);
}

fn deepest(lather: &Lather) -> f32 {
    let mut most = 0.0f32;
    for i in 0..lather.len() {
        for j in 0..i {
            let (a, b) = (lather.radius[i], lather.radius[j]);
            let overlap = a + b - lather.position[i].distance(lather.position[j]);
            most = most.max(overlap / a.min(b));
        }
    }
    most
}

#[test]
fn crowded_bubbles_part_without_bursting_apart() {
    let froth = Froth {
        coarsening: 0.0,
        rupture: 0.0,
        ..Froth::default()
    };
    // Twice as dense as the heap of the other tests.
    let mut lather = heap(700, froth);
    for p in &mut lather.position {
        *p *= 0.7;
    }
    assert!(deepest(&lather) > 0.9);
    let start = lather.position.clone();
    run(&mut lather, 1);
    let moved = |l: &Lather| {
        let pairs = l.position.iter().zip(&start);
        pairs.map(|(a, b)| a.distance(*b)).fold(0.0, f32::max)
    };
    // No farther than the diameter of the largest bubble.
    assert!(moved(&lather) < 2.4e-3, "{}", moved(&lather));
    run(&mut lather, 90);
    assert!(deepest(&lather) < 0.5, "{}", deepest(&lather));
    let fastest = lather
        .velocity
        .iter()
        .fold(0.0f32, |a, v| a.max(v.length()));
    assert!(fastest < 0.05, "{fastest}");
}

#[test]
fn invalid_steps_and_states_change_nothing() {
    let backend = CpuRayonBackend::new();
    let good = heap(100, Froth::default());
    let step = LatherStep::default();
    let fails = |mut lather: Lather, step: LatherStep| {
        let before = lather.state_hash();
        assert!(lather.step_with(&backend, step).is_err(), "{step:?}");
        assert_eq!(lather.state_hash(), before);
    };
    for dt in [f32::NAN, f32::INFINITY, -0.1] {
        fails(good.clone(), LatherStep { dt, ..step });
    }
    for gravity in [Vec3::NAN, Vec3::INFINITY, Vec3::Y * 1e38] {
        fails(good.clone(), LatherStep { gravity, ..step });
    }
    for substeps in [0, 1001] {
        fails(good.clone(), LatherStep { substeps, ..step });
    }
    let broken: [fn(&mut Lather); 6] = [
        |l| l.position[3].x = f32::NAN,
        |l| l.velocity[3].y = f32::INFINITY,
        |l| l.radius[3] = 0.0,
        |l| l.film[3] = -1.0,
        |l| l.released = f64::NAN,
        |l| {
            l.age.pop();
        },
    ];
    for harm in broken {
        let mut lather = good.clone();
        harm(&mut lather);
        fails(lather, step);
    }
    let mut lather = good.clone();
    assert!(lather.add(Vec3::NAN, 1e-3, 0.0).is_err());
    assert!(lather.add(Vec3::ZERO, -1.0, 0.0).is_err());
    assert!(lather.add(Vec3::ZERO, 1e-3, f32::NAN).is_err());
    assert_eq!(lather.state_hash(), good.state_hash());
    let bad = [
        Froth {
            stiffness: 0.0,
            ..Froth::default()
        },
        Froth {
            squeeze: 0.5,
            ..Froth::default()
        },
        Froth {
            coarsening: f32::NAN,
            ..Froth::default()
        },
    ];
    for froth in bad {
        assert!(Lather::new(froth).is_err());
    }
    let mut empty = Lather::new(Froth::default()).unwrap();
    empty.step_with(&backend, step).unwrap();
}
