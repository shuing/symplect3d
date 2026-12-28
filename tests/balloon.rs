// Theory values use f64 powers. Only the solver has to be portable.
#![allow(clippy::disallowed_methods)]

use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::balloon::{Balloon, BalloonStep, Membrane};
use symplect3d::glam::{DVec3, Vec3};
use symplect3d::sdf::SdfSample;

fn open_space(_: Vec3) -> SdfSample {
    SdfSample::new(f32::INFINITY, 0)
}

fn floor(p: Vec3) -> SdfSample {
    SdfSample::new(p.y, 1)
}

/// No gravity, one frame.
fn weightless() -> BalloonStep {
    BalloonStep {
        gravity: Vec3::ZERO,
        ..Default::default()
    }
}

fn run(balloon: &mut Balloon, step: BalloonStep, frames: usize, collider: fn(Vec3) -> SdfSample) {
    for _ in 0..frames {
        balloon
            .step_with(&CpuRayonBackend::new(), step, collider)
            .unwrap();
    }
}

fn positions(b: &Balloon) -> impl Iterator<Item = Vec3> + '_ {
    (0..b.positions.len()).map(|i| b.positions.get(i))
}

fn mass(b: &Balloon) -> f64 {
    (0..b.positions.len())
        .map(|i| f64::from(b.vertex_mass(i)))
        .sum()
}

/// Linear momentum, angular momentum about the origin.
fn momenta(b: &Balloon) -> (DVec3, DVec3) {
    let mut sum = (DVec3::ZERO, DVec3::ZERO);
    for i in 0..b.positions.len() {
        let p = b.velocities.get(i).as_dvec3() * f64::from(b.vertex_mass(i));
        sum.0 += p;
        sum.1 += b.positions.get(i).as_dvec3().cross(p);
    }
    sum
}

/// `P = 2 μ (h₀/r₀) (λ⁻¹ − λ⁻⁷)`.
fn theory(skin: &Membrane, stretch: f64) -> f64 {
    2.0 * f64::from(skin.shear_modulus) * f64::from(skin.thickness) / f64::from(skin.radius)
        * (stretch.powi(-1) - stretch.powi(-7))
}

/// Pressure that holds a sphere of this mesh, relative to the theory.
fn pressure_ratio(subdivisions: u32, stretch: f32) -> f64 {
    let skin = Membrane {
        damping: 0.0,
        ..Membrane::NATURAL_RUBBER
    };
    let mut b = Balloon::new(skin, subdivisions, Vec3::ZERO, stretch).unwrap();
    let step = BalloonStep {
        dt: 5e-4,
        ..weightless()
    };
    run(&mut b, step, 1, open_space);
    f64::from(b.pressure()) / theory(&skin, f64::from(stretch))
}

#[test]
fn an_inflated_sphere_follows_the_neo_hookean_pressure() {
    // 2562 vertices.
    let mut measured = Vec::new();
    for stretch in [1.1_f32, 1.25, 1.383, 1.6, 2.0, 3.0] {
        let ratio = pressure_ratio(4, stretch);
        assert!((ratio - 1.0).abs() < 0.03, "stretch {stretch}: {ratio}");
        measured.push(ratio * theory(&Membrane::NATURAL_RUBBER, f64::from(stretch)));
    }
    // The peak of the theory is at 7^(1/6) = 1.383.
    assert!(measured[2] > measured[1] && measured[2] > measured[3]);
    // The error of the flat triangles shrinks with the mesh.
    let errors = [2, 3, 4].map(|level| (pressure_ratio(level, 2.0) - 1.0).abs());
    assert!(
        errors[0] > 2.0 * errors[1] && errors[1] > 2.0 * errors[2],
        "{errors:?}"
    );
}

#[test]
fn volume_is_kept_through_a_drop_a_squash_and_a_rebound() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 1, Vec3::Y * 0.3, 2.0).unwrap();
    let (mut least_height, mut highest_after) = (f32::INFINITY, 0.0_f32);
    let mut touched = false;
    for _ in 0..60 {
        run(&mut b, BalloonStep::default(), 1, floor);
        let error = b.volume() / b.water_volume() - 1.0;
        assert!(error.abs() < 0.005, "volume error {error}");
        let low = positions(&b).map(|p| p.y).fold(f32::INFINITY, f32::min);
        let high = positions(&b).map(|p| p.y).fold(0.0, f32::max);
        touched |= b.contact_force().y > 0.0;
        if touched {
            least_height = least_height.min(high - low);
            highest_after = highest_after.max(low);
        }
        assert!(low > 0.0);
    }
    // The diameter is 0.1 m.
    assert!(least_height < 0.08, "no squash: {least_height}");
    assert!(highest_after > 0.01, "no rebound: {highest_after}");
}

#[test]
fn a_resting_balloon_presses_on_the_floor_with_its_weight() {
    // Strong damping, so that it comes to rest soon.
    let skin = Membrane {
        damping: 3e-2,
        ..Membrane::NATURAL_RUBBER
    };
    let mut b = Balloon::new(skin, 1, Vec3::Y * 0.0505, 2.0).unwrap();
    run(&mut b, BalloonStep::default(), 30, floor);
    let weight = mass(&b) * 9.81;
    let mut force = 0.0;
    for _ in 0..5 {
        run(&mut b, BalloonStep::default(), 1, floor);
        force += f64::from(b.contact_force().y) / 5.0;
    }
    assert!(
        (force / weight - 1.0).abs() < 0.03,
        "{force} N of {weight} N"
    );
    let speed = (0..b.velocities.len())
        .map(|i| b.velocities.get(i).length())
        .fold(0.0, f32::max);
    assert!(speed < 0.02, "not at rest: {speed} m/s");
}

#[test]
fn friction_stops_a_sliding_balloon() {
    let speed_after = |friction: f32| {
        let skin = Membrane {
            friction,
            ..Membrane::NATURAL_RUBBER
        };
        let mut b = Balloon::new(skin, 1, Vec3::Y * 0.0505, 2.0).unwrap();
        for i in 0..b.velocities.len() {
            b.velocities.set(i, Vec3::X * 0.3);
        }
        run(&mut b, BalloonStep::default(), 6, floor);
        momenta(&b).0.x / mass(&b)
    };
    assert!((speed_after(0.0) - 0.3).abs() < 0.01);
    assert!(speed_after(0.6) < 0.2);
}

/// Rotation, a squeeze along the axes and a drift.
fn set_in_motion(b: &mut Balloon) {
    for i in 0..b.positions.len() {
        let r = b.positions.get(i);
        let v = Vec3::new(0.3, 1.0, 0.2).cross(r) * 6.0
            + Vec3::new(r.x, -r.y, 0.0) * 8.0
            + Vec3::new(0.4, 0.1, -0.2);
        b.velocities.set(i, v);
    }
}

#[test]
fn momenta_are_kept_while_a_balloon_deforms_and_spins_in_vacuum() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 2, Vec3::ZERO, 2.0).unwrap();
    set_in_motion(&mut b);
    let (linear, angular) = momenta(&b);
    let mut widest = 0.0_f32;
    for _ in 0..30 {
        run(&mut b, weightless(), 1, open_space);
        let centre = positions(&b).sum::<Vec3>() / b.positions.len() as f32;
        for p in positions(&b) {
            widest = widest.max((p - centre).length());
        }
    }
    assert!(widest > 0.052, "did not deform: {widest}");
    let (linear_after, angular_after) = momenta(&b);
    let error = (linear_after - linear).length() / linear.length();
    assert!(error < 1e-5, "linear {error}");
    let error = (angular_after - angular).length() / angular.length();
    assert!(error < 0.01, "angular {error}");
}

#[test]
fn the_skin_tears_above_its_break_stretch_and_not_below() {
    let skin = Membrane {
        break_stretch: 3.0,
        ..Membrane::NATURAL_RUBBER
    };
    for level in [1, 2, 3] {
        let mut b = Balloon::new(skin, level, Vec3::ZERO, 3.0 * 0.99).unwrap();
        run(&mut b, weightless(), 2, open_space);
        assert!(!b.is_ruptured(), "level {level} tore at 99 %");
        let mut b = Balloon::new(skin, level, Vec3::ZERO, 3.0 * 1.01).unwrap();
        let step = BalloonStep {
            dt: 1e-5,
            ..weightless()
        };
        run(&mut b, step, 1, open_space);
        assert!(b.is_ruptured(), "level {level} held at 101 %");
        assert_eq!(b.pressure(), 0.0);
    }
}

#[test]
fn cracks_start_at_the_most_stretched_place_and_spread() {
    let skin = Membrane {
        break_stretch: 3.0,
        ..Membrane::NATURAL_RUBBER
    };
    let mut b = Balloon::new(skin, 3, Vec3::ZERO, 2.5).unwrap();
    let pulled = 100;
    let start = b.positions.get(pulled);
    b.pin(pulled);
    b.positions.set(pulled, start * 1.3);
    let before = b.positions.len();
    let step = BalloonStep {
        dt: 2e-4,
        crack_speed: 20.0,
        ..weightless()
    };
    run(&mut b, step, 1, open_space);
    assert!(b.is_ruptured());
    // The long edges around the pulled vertex take about a millisecond each.
    run(&mut b, step, 9, open_space);
    let early = b.positions.len();
    assert!(early > before);
    // Every vertex added so far lies within the reach of a crack from the pulled one.
    let reach = 20.0 * 2e-3 + 0.02;
    for p in positions(&b).skip(before) {
        assert!(p.distance(start) < reach, "{}", p.distance(start));
    }
    run(&mut b, step, 25, open_space);
    assert!(b.positions.len() > early, "cracks did not spread");
}

#[test]
fn the_released_water_keeps_the_volume_and_the_momentum() {
    let skin = Membrane {
        break_stretch: 2.6,
        ..Membrane::NATURAL_RUBBER
    };
    let mut b = Balloon::new(skin, 2, Vec3::ZERO, 2.5).unwrap();
    for i in 0..b.positions.len() {
        let r = b.positions.get(i);
        let v =
            Vec3::new(0.5, 1.0, 0.0) + Vec3::Y.cross(r) * 4.0 + Vec3::new(r.x, -r.y, 0.0) * 12.0;
        b.velocities.set(i, v);
    }
    let before = momenta(&b).0;
    let filled = mass(&b);
    let step = BalloonStep {
        dt: 1e-3,
        ..weightless()
    };
    for _ in 0..20 {
        run(&mut b, step, 1, open_space);
        if b.is_ruptured() {
            break;
        }
    }
    assert!(b.is_ruptured());
    let points = b.water_points(0.008).unwrap();
    let volume: f64 = points.iter().map(|p| f64::from(p.volume)).sum();
    assert!((volume / f64::from(b.water_volume()) - 1.0).abs() < 1e-4);
    // Water of 1000 kg/m³ and the skin that is left add up to what was there.
    let water: DVec3 = points
        .iter()
        .map(|p| p.velocity.as_dvec3() * f64::from(p.volume) * 1000.0)
        .sum();
    assert!(((mass(&b) + volume * 1000.0) / filled - 1.0).abs() < 1e-4);
    let after = momenta(&b).0 + water;
    let error = (after - before).length() / before.length();
    assert!(error < 1e-4, "{error}");
    // The parcels are those of the rupture, however far the skin has gone since.
    run(&mut b, weightless(), 1, open_space);
    assert_eq!(b.water_points(0.008).unwrap(), points);
}

#[test]
fn water_points_lie_inside_and_move_with_the_skin() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 3, Vec3::Y * 0.2, 2.0).unwrap();
    let centre = Vec3::Y * 0.2;
    let (turn, drift) = (Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.3, -0.2, 0.1));
    for i in 0..b.positions.len() {
        let r = b.positions.get(i) - centre;
        b.velocities.set(i, drift + turn.cross(r));
    }
    let points = b.water_points(0.006).unwrap();
    // A ball of radius 0.05 m holds 2425 cells of 6 mm. The mesh is a little smaller.
    assert!((2250..2500).contains(&points.len()), "{}", points.len());
    for p in &points {
        let r = p.position - centre;
        assert!(r.length() <= 0.05001);
        assert!(p.velocity.distance(drift + turn.cross(r)) < 2e-3);
    }
}

struct Serial;

impl ComputeBackend for Serial {
    fn capabilities(&self) -> BackendCapabilities {
        CpuRayonBackend.capabilities()
    }

    fn par_rows<T, F>(&self, height: u32, row_fn: F) -> Vec<T>
    where
        T: Send,
        F: Fn(u32) -> T + Sync + Send,
    {
        (0..height).map(row_fn).collect()
    }
}

/// A ball thrown at the floor hard enough to burst.
fn burst_on_the_floor(backend: &impl ComputeBackend) -> u64 {
    // 5120 triangles are above the size from which the workers are used.
    let skin = Membrane {
        break_stretch: 2.01,
        damping: 0.0,
        ..Membrane::NATURAL_RUBBER
    };
    let mut b = Balloon::new(skin, 4, Vec3::Y * 0.0502, 2.0).unwrap();
    for i in 0..b.velocities.len() {
        b.velocities.set(i, Vec3::NEG_Y * 2.0);
    }
    let step = BalloonStep {
        dt: 1e-3,
        ..Default::default()
    };
    for _ in 0..3 {
        b.step_with(backend, step, floor).unwrap();
    }
    assert!(b.is_ruptured(), "the run should include a rupture");
    b.state_hash()
}

#[test]
fn the_bits_do_not_depend_on_the_thread_count() {
    let expected = burst_on_the_floor(&Serial);
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let bits = pool.install(|| burst_on_the_floor(&CpuRayonBackend));
        assert_eq!(bits, expected, "{threads} threads");
    }
}

#[test]
fn a_pinned_vertex_holds_the_balloon() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 1, Vec3::ZERO, 1.5).unwrap();
    let top = (0..b.positions.len())
        .max_by(|&a, &c| b.positions.get(a).y.total_cmp(&b.positions.get(c).y))
        .unwrap();
    let held = b.positions.get(top);
    b.pin(top);
    run(&mut b, BalloonStep::default(), 3, open_space);
    assert_eq!(b.positions.get(top), held);
    b.unpin(top);
    run(&mut b, BalloonStep::default(), 1, open_space);
    assert!(b.positions.get(top).y < held.y);
}

#[test]
fn invalid_input_is_an_error_and_changes_nothing() {
    let skin = Membrane::NATURAL_RUBBER;
    for bad in [
        Membrane {
            radius: 0.0,
            ..skin
        },
        Membrane {
            thickness: f32::NAN,
            ..skin
        },
        Membrane {
            shear_modulus: f32::INFINITY,
            ..skin
        },
        Membrane {
            damping: -1.0,
            ..skin
        },
        Membrane {
            radius: 1e30,
            ..skin
        },
    ] {
        assert!(Balloon::new(bad, 1, Vec3::ZERO, 2.0).is_err(), "{bad:?}");
    }
    assert!(Balloon::new(skin, 7, Vec3::ZERO, 2.0).is_err());
    assert!(Balloon::new(skin, 1, Vec3::NAN, 2.0).is_err());
    assert!(Balloon::new(skin, 1, Vec3::ZERO, 0.0).is_err());
    assert!(Balloon::new(skin, 1, Vec3::ZERO, f32::MAX).is_err());

    let mut b = Balloon::new(skin, 1, Vec3::ZERO, 2.0).unwrap();
    let hash = b.state_hash();
    let good = BalloonStep::default();
    for bad in [
        BalloonStep {
            dt: f32::NAN,
            ..good
        },
        BalloonStep { dt: -1.0, ..good },
        BalloonStep { dt: 1e30, ..good },
        BalloonStep {
            substeps: 0,
            ..good
        },
        BalloonStep {
            substeps: u32::MAX,
            ..good
        },
        BalloonStep {
            gravity: Vec3::INFINITY,
            ..good
        },
        BalloonStep {
            crack_speed: 0.0,
            ..good
        },
    ] {
        assert!(
            b.step_with(&CpuRayonBackend::new(), bad, floor).is_err(),
            "{bad:?}"
        );
    }
    let nan = |_: Vec3| SdfSample::new(f32::NAN, 0);
    assert!(b.step_with(&CpuRayonBackend::new(), good, nan).is_err());
    assert_eq!(b.state_hash(), hash);
    for spacing in [0.0, -1.0, f32::NAN, 1e-9, 10.0] {
        assert!(b.water_points(spacing).is_err(), "{spacing}");
    }
    b.velocities.push(Vec3::ZERO);
    assert!(b.step_with(&CpuRayonBackend::new(), good, floor).is_err());
    assert!(b.water_points(0.01).is_err());
}

#[test]
fn a_contact_force_that_overflows_is_an_error() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 1, Vec3::Y * 0.03, 2.0).unwrap();
    let hash = b.state_hash();
    // The floor pushes the skin out in a time so short that the force leaves `f32`.
    let step = BalloonStep {
        dt: 1e-23,
        ..Default::default()
    };
    assert!(b.step_with(&CpuRayonBackend::new(), step, floor).is_err());
    assert_eq!(b.state_hash(), hash);
    assert_eq!(b.contact_force(), Vec3::ZERO);
}

#[test]
fn a_contact_normal_from_a_nan_sample_is_an_error() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 1, Vec3::ZERO, 2.0).unwrap();
    let hash = b.state_hash();
    let low = positions(&b).map(|p| p.y).fold(f32::INFINITY, f32::min);
    // Finite at the vertex, undefined just below it, where the normal is sampled.
    let edge = move |p: Vec3| {
        let dist = if p.y < low - 3e-5 {
            f32::NAN
        } else {
            p.y - low
        };
        SdfSample::new(dist, 1)
    };
    let step = BalloonStep {
        dt: 1e-6,
        ..weightless()
    };
    assert!(b.step_with(&CpuRayonBackend::new(), step, edge).is_err());
    assert_eq!(b.state_hash(), hash);
}

#[test]
fn water_points_stay_finite_and_have_a_volume() {
    let mut b = Balloon::new(Membrane::NATURAL_RUBBER, 2, Vec3::ZERO, 2.0).unwrap();
    for i in 0..b.positions.len() {
        let side = if b.positions.get(i).y > 0.0 {
            1.0
        } else {
            -1.0
        };
        b.velocities.set(i, Vec3::X * (side * 0.75 * f32::MAX));
    }
    let points = b.water_points(0.01).unwrap();
    assert!(points.iter().all(|p| p.velocity.is_finite()));

    // Parcels of this balloon are smaller than the least `f32`.
    let speck = Balloon::new(Membrane::NATURAL_RUBBER, 0, Vec3::ZERO, 1.6e-12).unwrap();
    assert!(speck.water_points(5e-16).is_err());
}
