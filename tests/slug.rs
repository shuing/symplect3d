use symplect3d::film::{Drains, Film, Liquid};
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::portable::{cos, sin};
use symplect3d::slug::{Slug, SlugParams, TrailPatch};

fn flat(_: Vec2) -> f32 {
    0.0
}

fn straight(_: f32) -> f32 {
    0.0
}

/// A winding heading, in radians over the distance in m.
fn winding(distance: f32) -> f32 {
    0.6 * sin(150.0 * distance)
}

/// Bumps of 1 mm, and a bound of their slope.
fn bumps(p: Vec2) -> f32 {
    0.001 * sin(300.0 * p.x) * cos(250.0 * p.y)
}
const BUMP_SLOPE: f32 = 0.4;

fn slug(params: SlugParams) -> Slug {
    Slug::new(params, Vec2::ZERO, flat, straight).unwrap()
}

/// Mean speed in m/s over `periods` wave periods of `steps` steps each, after one period.
fn mean_speed(params: SlugParams, periods: usize, steps: usize) -> f64 {
    let period = f64::from(params.wavelength) / f64::from(params.wave_speed);
    let dt = (period / steps as f64) as f32;
    let mut slug = slug(params);
    let run = |slug: &mut Slug, n: usize| {
        for _ in 0..n {
            slug.step(dt, flat, straight).unwrap();
        }
    };
    run(&mut slug, steps);
    let (distance, time) = (slug.distance(), slug.time());
    run(&mut slug, periods * steps);
    (slug.distance() - distance) / (slug.time() - time)
}

#[test]
fn a_linear_mucus_film_leaves_the_slug_in_place() {
    let base = SlugParams {
        yield_stress: 0.0,
        ..SlugParams::GARDEN
    };
    let waves = [
        base,
        SlugParams {
            contraction: 0.85,
            duty: 0.49,
            ..base
        },
        SlugParams {
            wavelength: 0.047,
            duty: 0.05,
            viscosity: 30.0,
            segments: 37,
            ..base
        },
    ];
    for params in waves {
        let speed = mean_speed(params, 2, 64);
        let limit = 1e-4 * f64::from(params.wave_speed);
        assert!(speed.abs() <= limit, "{speed} m/s for {params:?}");
        // It does move back and forth within a period.
        let mut moving = slug(params);
        let fastest = (0..64).fold(0.0_f64, |most, _| {
            moving.step(0.01, flat, straight).unwrap();
            most.max(moving.speed().abs())
        });
        assert!(fastest > limit, "{fastest}");
    }
}

/// Speed of the limit in which the parts between the waves stand still.
///
/// Inside a wave of width `d` (as a share of the wavelength) the strain is
/// `e0 - (a + e0) * 16 x² (1 - x)²`, `x` from 0 to 1, and `e0` outside. The wave form
/// repeats, so its mean strain is zero: `e0 = (a + e0) d * 8/15`, hence
/// `e0 = a m / (1 - m)` with `m = 8 d / 15`. A material point moves against the body at
/// `-c * strain`, since its displacement `u(s - c t)` has `du/dt = -c du/ds`. Between the
/// waves it moves at `-c e0`, so it stands still when the body moves at `c e0`.
fn stuck_speed(p: &SlugParams) -> f64 {
    let m = 8.0 * f64::from(p.duty) / 15.0;
    f64::from(p.wave_speed) * f64::from(p.contraction) * m / (1.0 - m)
}

#[test]
fn a_yield_stress_moves_the_slug_with_the_waves_at_the_stuck_speed() {
    let base = SlugParams {
        yield_stress: 5000.0,
        ..SlugParams::GARDEN
    };
    for params in [
        base,
        SlugParams {
            contraction: 0.2,
            duty: 0.45,
            wavelength: 0.02,
            ..base
        },
    ] {
        let speed = mean_speed(params, 2, 64);
        let expected = stuck_speed(&params);
        assert!(speed > 0.0);
        assert!((speed / expected - 1.0).abs() < 0.02, "{speed} {expected}");
    }
}

#[test]
fn a_higher_yield_stress_approaches_the_stuck_speed_from_below() {
    let limit = stuck_speed(&SlugParams::GARDEN);
    let mut last = -1e-9;
    for yield_stress in [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 5000.0] {
        let speed = mean_speed(
            SlugParams {
                yield_stress,
                ..SlugParams::GARDEN
            },
            2,
            64,
        );
        assert!(speed >= last - 1e-7, "{yield_stress} Pa: {speed} < {last}");
        assert!(speed <= limit * 1.001, "{yield_stress} Pa: {speed}");
        last = speed;
    }
    assert!((last / limit - 1.0).abs() < 0.02, "{last} {limit}");
}

#[test]
fn a_resting_slug_holds_on_gentle_slopes_and_slides_down_steep_ones() {
    let params = SlugParams {
        contraction: 0.0,
        yield_stress: 40.0,
        ..SlugParams::GARDEN
    };
    let area = params.foot_area();
    let full = f64::from(params.length * params.width);
    assert!((0.6 * full..full).contains(&area), "{area}");
    let holds = f64::from(params.yield_stress) * area;
    let weight = f64::from(params.mass * params.gravity);
    for share in [0.9, 1.1] {
        let sine = (share * holds / weight) as f32;
        let tangent = sine / (1.0 - sine * sine).sqrt();
        let slope = move |p: Vec2| tangent * p.x;
        // The head points uphill.
        let mut slug = Slug::new(params, Vec2::ZERO, slope, straight).unwrap();
        for _ in 0..30 {
            slug.step(0.05, slope, straight).unwrap();
        }
        if share < 1.0 {
            assert_eq!(slug.distance(), 0.0);
        } else {
            let drag = f64::from(params.viscosity / params.mucus_thickness);
            let expected = -(weight * f64::from(sine) - holds) / (drag * area);
            assert!(
                (slug.speed() / expected - 1.0).abs() < 0.01,
                "{} {expected}",
                slug.speed()
            );
            assert!(slug.distance() < 0.0);
        }
    }
}

#[test]
fn the_trail_holds_the_mucus_that_the_slug_left() {
    let params = SlugParams::GARDEN;
    let mut slug = Slug::new(params, Vec2::ZERO, bumps, winding).unwrap();
    let (cell, columns, rows) = (0.5e-3, 200, 120);
    let origin = Vec2::new(-0.075, -0.03);
    let mut patch = TrailPatch::new(origin, columns, rows, cell).unwrap();
    let mut film = Film::new(Liquid::MUCUS, columns, rows, cell, Drains::default()).unwrap();
    let mut forward = 0.0;
    for step in 0..600 {
        let before = slug.distance();
        let deposit = slug.step(1.0 / 30.0, bumps, winding).unwrap();
        forward += (slug.distance() - before).max(0.0);
        patch.add(&deposit).unwrap();
        if step % 50 == 49 {
            film.pour(|p| patch.thickness(p)).unwrap();
            patch.clear();
        }
    }
    let out = f64::from(params.mucus_thickness) * f64::from(params.width) * forward;
    assert!(forward > 0.01, "{forward}");
    assert!((slug.secreted() / out - 1.0).abs() < 1e-6);
    let got = film.volume();
    assert!((got / slug.secreted() - 1.0).abs() < 1e-5, "{got} {out}");
}

#[test]
fn the_body_field_is_no_steeper_than_one() {
    let mut slug = Slug::new(SlugParams::GARDEN, Vec2::ZERO, bumps, winding).unwrap();
    for _ in 0..100 {
        slug.step(1.0 / 30.0, bumps, winding).unwrap();
    }
    let body = slug.body(bumps, BUMP_SLOPE).unwrap();
    let bounds = body.bounds(-0.001, 0.001);
    let h = 0.6e-3;
    let low = bounds.min - Vec3::splat(2.0 * h);
    let size = ((bounds.max - bounds.min) / h).ceil().as_uvec3() + 5;
    let count = (size.x * size.y * size.z) as usize;
    assert!(count >= 100_000, "{count}");
    let at = |x: u32, y: u32, z: u32| low + Vec3::new(x as f32, y as f32, z as f32) * h;
    let mut field = Vec::with_capacity(count);
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                field.push(body.distance(at(x, y, z)));
            }
        }
    }
    let (row, layer) = (size.x as usize, (size.x * size.y) as usize);
    let neighbours = [1, row, layer, 1 + row + layer];
    let mut steepest = 0.0_f32;
    for (step, spacing) in neighbours.into_iter().zip([h, h, h, h * 3.0_f32.sqrt()]) {
        for i in 0..count - step {
            // Pairs that wrap around an edge lie far apart and only lower the ratio.
            let wraps = (i % row) + 1 >= row && step % row == 1;
            let folds = (i / row) % size.y as usize + 1 >= size.y as usize && step >= row;
            if !(wraps || folds) {
                steepest = steepest.max((field[i + step] - field[i]).abs() / spacing);
            }
        }
    }
    println!("{count} points, steepest {steepest}");
    assert!(steepest <= 1.001, "{steepest}");
    assert!(field.iter().any(|&d| d < 0.0));
}

#[test]
fn the_foot_lies_on_the_bumps_of_the_ground() {
    let mut slug = Slug::new(SlugParams::GARDEN, Vec2::ZERO, bumps, winding).unwrap();
    for _ in 0..200 {
        slug.step(1.0 / 30.0, bumps, winding).unwrap();
    }
    let body = slug.body(bumps, BUMP_SLOPE).unwrap();
    let bounds = body.bounds(0.0, 0.0);
    let (mut sunk, mut floating, mut columns) = (0.0_f32, 0.0_f32, 0);
    for i in 0..200 {
        for j in 0..80 {
            let t = Vec2::new(i as f32 / 199.0, j as f32 / 79.0);
            let x = bounds.min.x + (bounds.max.x - bounds.min.x) * t.x;
            let z = bounds.min.z + (bounds.max.z - bounds.min.z) * t.y;
            let ground = bumps(Vec2::new(x, z));
            let inside = |up: f32| body.distance(Vec3::new(x, ground + up, z)) < 0.0;
            // Only the sole, away from the round rim of the foot and the pointed ends.
            let params = SlugParams::GARDEN;
            let skin = body.coordinates(Vec3::new(x, ground, z));
            let along = skin.x / params.length;
            if !((0.4..0.9).contains(&along) && skin.y.abs() < 0.2 * params.width) {
                continue;
            }
            assert!(inside(2e-4), "a gap under the sole at {x} {z}");
            columns += 1;
            let (mut out, mut into) = (-1e-3, 2e-4);
            for _ in 0..24 {
                let middle = 0.5 * (out + into);
                if inside(middle) {
                    into = middle;
                } else {
                    out = middle;
                }
            }
            sunk = sunk.max(-into);
            floating = floating.max(into);
        }
    }
    println!("{columns} columns, sunk {sunk} m, floating {floating} m");
    assert!(columns > 1000);
    assert!(sunk < 1e-6 && floating < 1e-6, "{sunk} {floating}");
}

#[test]
fn the_speed_holds_with_twice_the_segments_or_the_time_step() {
    for yield_stress in [40.0, SlugParams::GARDEN.yield_stress] {
        let params = SlugParams {
            yield_stress,
            ..SlugParams::GARDEN
        };
        let fine = SlugParams {
            segments: 2 * params.segments,
            ..params
        };
        let base = mean_speed(params, 3, 40);
        for other in [mean_speed(fine, 3, 40), mean_speed(params, 3, 20)] {
            assert!(base > 1e-5);
            assert!(
                (other / base - 1.0).abs() < 0.02,
                "{yield_stress}: {base} {other}"
            );
        }
    }
}

#[test]
fn one_thread_and_many_give_the_same_bits() {
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut slug = Slug::new(SlugParams::GARDEN, Vec2::ZERO, bumps, winding).unwrap();
            let mut bits = Vec::new();
            for _ in 0..100 {
                let d = slug.step(1.0 / 30.0, bumps, winding).unwrap();
                bits.extend([slug.distance().to_bits(), d.volume.to_bits()]);
            }
            let body = slug.body(bumps, BUMP_SLOPE).unwrap();
            let head = slug.head();
            bits.extend((0..50).map(|i| {
                let p = head + Vec3::new(-0.001, 0.0001, 0.00002) * i as f32;
                u64::from(body.distance(p).to_bits())
            }));
            bits
        })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn the_back_keeps_its_shape_while_the_waves_pass() {
    let params = SlugParams::GARDEN;
    let mut slug = slug(params);
    // Height of the back over the middle line, at fixed places of the body.
    let back = |slug: &Slug| -> Vec<f32> {
        let body = slug.body(flat, 0.0).unwrap();
        let tail = slug.head().x - params.length;
        (0..200)
            .map(|i| {
                let x = tail + params.length * (0.08 + 0.8 * i as f32 / 199.0);
                let (mut under, mut over) = (2e-4, 0.03);
                assert!(body.distance(Vec3::new(x, under, 0.0)) < 0.0);
                for _ in 0..24 {
                    let middle = 0.5 * (under + over);
                    if body.distance(Vec3::new(x, middle, 0.0)) < 0.0 {
                        under = middle;
                    } else {
                        over = middle;
                    }
                }
                under
            })
            .collect()
    };
    let first = back(&slug);
    for _ in 0..4 {
        // About a quarter of the wave period.
        for _ in 0..7 {
            slug.step(1.0 / 30.0, flat, straight).unwrap();
        }
        let worst = back(&slug)
            .iter()
            .zip(&first)
            .fold(0.0_f32, |worst, (a, b)| worst.max((a - b).abs()));
        println!("back moved {worst} m");
        assert!(worst < 2e-5, "{worst}");
    }
}

#[test]
fn skin_coordinates_move_with_the_body() {
    let params = SlugParams::GARDEN;
    let mut slug = slug(params);
    for _ in 0..3 {
        for _ in 0..47 {
            slug.step(1.0 / 30.0, flat, straight).unwrap();
        }
        let body = slug.body(flat, 0.0).unwrap();
        let tail = slug.head().x - params.length;
        for i in 1..12 {
            let material = params.length * i as f32 / 12.0;
            let got = body.coordinates(Vec3::new(tail + material, 0.004, 0.0)).x;
            assert!((got - material).abs() < 2e-5, "{got} {material}");
        }
    }
}

#[test]
fn bad_input_is_an_error_and_leaves_the_state() {
    let params = |change: fn(&mut SlugParams)| {
        let mut p = SlugParams::GARDEN;
        change(&mut p);
        Slug::new(p, Vec2::ZERO, flat, straight)
    };
    assert!(params(|p| p.length = f32::NAN).is_err());
    assert!(params(|p| p.viscosity = 0.0).is_err());
    assert!(params(|p| p.segments = usize::MAX).is_err());
    assert!(params(|p| p.duty = 0.5).is_err());
    assert!(params(|p| p.contraction = -0.1).is_err());
    assert!(Slug::new(SlugParams::GARDEN, Vec2::NAN, flat, straight).is_err());
    let mut slug = slug(SlugParams::GARDEN);
    let before = (slug.distance(), slug.time());
    assert!(slug.step(f32::INFINITY, flat, straight).is_err());
    assert!(slug.step(10.0, flat, straight).is_err());
    assert_eq!((slug.distance(), slug.time()), before);
    assert!(Slug::new(SlugParams::GARDEN, Vec2::ZERO, |_| f32::NAN, straight).is_err());
    assert!(Slug::new(SlugParams::GARDEN, Vec2::ZERO, flat, |_| f32::NAN).is_err());
    assert!(slug.body(flat, f32::NAN).is_err());
    assert!(TrailPatch::new(Vec2::ZERO, usize::MAX, 2, 1e-3).is_err());
    let mut patch = TrailPatch::new(Vec2::ZERO, 8, 8, 1e-3).unwrap();
    let mut deposit = slug.step(0.1, flat, straight).unwrap();
    deposit.volume = f64::NAN;
    assert!(patch.add(&deposit).is_err());
}
