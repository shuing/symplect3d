// Expected values are worked out in f64 here, apart from the library. No result of the
// solver depends on these calls.
#![allow(clippy::disallowed_methods)]

use std::f64::consts::PI;

use glam::Vec3;
use symplect3d::drip::{Drip, Elasticity};
use symplect3d::film::Liquid;

const DENSITY: f64 = 998.0;
const TENSION: f64 = 0.0728;
const GRAVITY: f32 = 9.81;

fn water() -> Liquid {
    Liquid::simple(DENSITY as f32, 1.0e-3, TENSION as f32)
}

/// Harkins-Brown correction factor `m g / (2 pi r gamma)` against `r / V^(1/3)`: the
/// polynomial of Lee, Chan, Ravindra and Khan (2012, Polym. Bull. 69, 471) fitted to the
/// table of Harkins and Brown (1919, JACS 41, 499), for arguments from 0 to 1.2.
fn harkins_brown(x: f64) -> f64 {
    [1.0, -0.9121, -2.109, 13.38, -27.29, 27.53, -13.58, 2.593]
        .iter()
        .rev()
        .fold(0.0, |sum, c| sum * x + c)
}

/// Grows a drop of water on an outlet of radius `a` until it falls, and checks its volume,
/// the volume across the break and the acceleration of the fall.
fn first_drop(a: f32) {
    // Fills the drop of Tate's law, less the usual third, in two seconds.
    let ideal = 2.0 * PI * f64::from(a) * TENSION / (DENSITY * f64::from(GRAVITY));
    let inflow = (0.65 * ideal / 2.0) as f32;
    let dt = 0.002;
    let mut drip = Drip::new(water(), a)
        .unwrap()
        .with_pinch_radius(0.04 * a)
        .unwrap();
    let mut before = 0.0;
    for _ in 0..5000 {
        before = drip.volume() + f64::from(inflow) * f64::from(dt);
        drip.step(inflow, GRAVITY, dt).unwrap();
        if drip.profiles().any(|p| !p.attached_above()) {
            break;
        }
    }
    let after = drip.volume();
    assert!(((after - before) / before).abs() < 1e-3, "{before} {after}");

    // The largest free piece is the drop, smaller ones are satellites.
    let largest = |drip: &Drip| {
        drip.profiles()
            .filter(|p| !p.attached_above())
            .map(|p| (p.volume(), p.speed()))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("no drop fell")
    };
    for _ in 0..10 {
        drip.step(inflow, GRAVITY, dt).unwrap();
    }
    let (volume, start) = largest(&drip);
    // The rest of the neck that the drop left behind belongs to the measured drop too.
    let fallen: f64 = drip
        .profiles()
        .filter(|p| !p.attached_above())
        .map(|p| p.volume())
        .sum();
    let x = f64::from(a) / volume.cbrt();
    let factor = fallen * DENSITY * f64::from(GRAVITY) / (2.0 * PI * f64::from(a) * TENSION);
    let want = harkins_brown(x);
    assert!(
        (factor / want - 1.0).abs() < 0.1,
        "a {a}: factor {factor}, table {want}"
    );

    for _ in 0..10 {
        drip.step(inflow, GRAVITY, dt).unwrap();
    }
    let acceleration = (largest(&drip).1 - start) / (10.0 * f64::from(dt));
    assert!(
        (acceleration / f64::from(GRAVITY) - 1.0).abs() < 0.01,
        "{acceleration}"
    );
}

#[test]
fn drop_from_1_mm_outlet() {
    first_drop(1e-3);
}

#[test]
fn drop_from_2_mm_outlet() {
    first_drop(2e-3);
}

#[test]
fn drop_from_3_mm_outlet() {
    first_drop(3e-3);
}

/// A bridge without gravity between equal disks of 1 mm, just under a cylinder.
fn bridge(liquid: Liquid, gap: f32) -> Drip {
    let volume = 0.95 * PI * 1e-6 * f64::from(gap);
    Drip::bridge(liquid, 1e-3, 1e-3, gap, volume).unwrap()
}

/// Thinnest radius in the middle of a bridge, or `None` once it broke.
fn neck(drip: &Drip) -> Option<f64> {
    let gap = drip.gap()?;
    let mut bodies = drip.profiles();
    let column = bodies.next()?;
    if bodies.next().is_some() {
        return None;
    }
    column
        .samples()
        .filter(|s| s.0 > 0.2 * gap && s.0 < 0.8 * gap)
        .map(|s| f64::from(s.1))
        .reduce(f64::min)
}

/// Least squares slope.
fn slope(points: &[(f64, f64)]) -> f64 {
    assert!(points.len() > 5, "{} points", points.len());
    let n = points.len() as f64;
    let (x, y) = points
        .iter()
        .fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let (xy, xx) = points.iter().fold((0.0, 0.0), |s, p| {
        (s.0 + (p.0 - x) * (p.1 - y), s.1 + (p.0 - x) * (p.0 - x))
    });
    xy / xx
}

#[test]
fn elastic_thread_thins_exponentially() {
    let relaxation = 0.05;
    let mut drip = bridge(Liquid::simple(1000.0, 0.025, 0.06), 8e-3)
        .with_elasticity(Elasticity {
            relaxation_time: relaxation,
            polymer_viscosity: 0.02,
        })
        .unwrap()
        .with_pinch_radius(3e-5)
        .unwrap();
    let dt = relaxation / 20.0;
    let mut points = Vec::new();
    for step in 1..800 {
        drip.stretch(8e-3, 0.0, dt).unwrap();
        let r = neck(&drip).expect("broke early") / 1e-3;
        if r < 0.04 {
            break;
        }
        if r < 0.15 {
            points.push((f64::from(dt) * f64::from(step), r.ln()));
        }
    }
    let ratio = slope(&points) * -3.0 * f64::from(relaxation);
    assert!((ratio - 1.0).abs() < 0.1, "{ratio}");
}

#[test]
fn viscous_thread_thins_at_the_speed_of_papageorgiou() {
    let (viscosity, tension) = (10.0, 0.07);
    let mut drip = bridge(Liquid::simple(1000.0, viscosity, tension), 12e-3);
    let dt = 0.002 * viscosity * 1e-3 / tension;
    let mut points = Vec::new();
    for step in 1..100_000 {
        drip.stretch(12e-3, 0.0, dt).unwrap();
        let Some(r) = neck(&drip) else { break };
        if r < 0.06e-3 && r > 0.025e-3 {
            points.push((f64::from(dt) * f64::from(step), r));
        }
    }
    let speed = -slope(&points) * f64::from(viscosity) / f64::from(tension);
    // Papageorgiou (1995, Phys. Fluids 7, 1529): h_min' = -0.0709 sigma / mu.
    assert!((speed / 0.0709 - 1.0).abs() < 0.05, "{speed}");
}

/// The pendant drop of Young and Laplace, shot from its apex with Runge-Kutta steps: depth
/// and radius from the apex up to where the volume is reached.
fn young_laplace(apex: f64, volume: f64) -> Vec<(f64, f64)> {
    let h = 5e-7;
    let rate = |r: f64, z: f64, angle: f64| {
        // The pressure is largest at the apex and falls with the height z above it.
        let around = if r > 0.0 { angle.sin() / r } else { 1.0 / apex };
        let turn = 2.0 / apex - 1000.0 * 9.81 * z / TENSION - around;
        (angle.cos(), angle.sin(), turn)
    };
    let (mut r, mut z, mut angle, mut filled) = (0.0, 0.0, 0.0, 0.0);
    let mut points = vec![(0.0, 0.0)];
    while filled < volume && points.len() < 100_000 {
        let k = rate(r, z, angle);
        let m = rate(r + 0.5 * h * k.0, z + 0.5 * h * k.1, angle + 0.5 * h * k.2);
        filled += PI * (r + 0.5 * h * k.0).powi(2) * h * m.1;
        r += h * m.0;
        z += h * m.1;
        angle += h * m.2;
        points.push((z, r));
    }
    points
}

#[test]
fn small_hanging_drop_has_the_shape_of_young_and_laplace() {
    let (a, volume) = (1e-3, 1e-8);
    // Radius at the apex, found by bisection on the radius left at the outlet.
    let (mut low, mut high) = (1.24e-3, 1.30e-3);
    let miss = |apex| young_laplace(apex, volume).last().unwrap().1 - a;
    let sign = miss(low) > 0.0;
    assert_ne!(sign, miss(high) > 0.0);
    for _ in 0..30 {
        let middle = 0.5 * (low + high);
        if (miss(middle) > 0.0) == sign {
            low = middle;
        } else {
            high = middle;
        }
    }
    let theory = young_laplace(low, volume);
    let height = theory.last().unwrap().0;
    let widest = theory.iter().fold(0.0, |m: f64, p| m.max(p.1));

    // Thick enough to come to rest soon.
    let liquid = Liquid::simple(1000.0, 0.05, TENSION as f32);
    let mut drip = Drip::new(liquid, a as f32).unwrap();
    for _ in 0..50 {
        drip.step((volume / 0.5) as f32, GRAVITY, 0.01).unwrap();
    }
    for _ in 0..30 {
        drip.step(0.0, GRAVITY, 0.01).unwrap();
    }
    let samples: Vec<(f64, f64)> = drip
        .profiles()
        .next()
        .unwrap()
        .samples()
        .map(|s| (f64::from(s.0), f64::from(s.1)))
        .collect();
    let tip = samples.last().unwrap().0;
    let got = samples.iter().fold(0.0, |m: f64, p| m.max(p.1));
    // The free end is one slice with a paraboloid tip, so the error is of first order in its
    // length. The height is the most affected and the widest radius the least.
    assert!((tip / height - 1.0).abs() < 0.05, "height {tip} {height}");
    assert!((got / widest - 1.0).abs() < 0.01, "radius {got} {widest}");
    for share in [0.15, 0.3, 0.5, 0.7, 0.9] {
        let z = share * height;
        let want = theory.iter().find(|p| p.0 >= z).unwrap().1;
        let depth = tip - z;
        let j = samples.iter().position(|p| p.0 >= depth).unwrap().max(1);
        let (u, v) = (samples[j - 1], samples[j]);
        let r = u.1 + (v.1 - u.1) * (depth - u.0) / (v.0 - u.0);
        assert!((r - want).abs() < 0.08 * a, "at {share}: {r} {want}");
    }
}

#[test]
fn a_stretched_bridge_breaks_and_keeps_its_volume() {
    let mut drip = bridge(Liquid::simple(1000.0, 0.02, 0.06), 3e-3);
    let volume = drip.volume();
    for i in 1..=400 {
        let gap = 3e-3 + 9e-3 * (i as f32 / 200.0).min(1.0);
        drip.stretch(gap, 9.81, 0.0005).unwrap();
        assert!((drip.volume() / volume - 1.0).abs() < 1e-9);
    }
    assert_eq!(drip.gap(), Some(12e-3));
    assert!(drip.profiles().any(|p| p.attached_above()));
    assert!(drip
        .profiles()
        .all(|p| !(p.attached_above() && p.attached_below())));
}

#[test]
fn a_moving_surface_takes_its_share_of_the_liquid() {
    // Without gravity, a slow stretch gives each disk about half.
    let mut drip = bridge(Liquid::simple(1000.0, 0.1, 0.06), 3e-3)
        .with_elasticity(Elasticity {
            relaxation_time: 0.02,
            polymer_viscosity: 0.08,
        })
        .unwrap();
    let volume = drip.volume();
    for i in 1..=600 {
        let gap = 3e-3 + 7e-3 * (i as f32 / 500.0).min(1.0);
        drip.stretch(gap, 0.0, 0.001).unwrap();
    }
    let side = |below| -> f64 {
        drip.profiles()
            .filter(|p| p.attached_below() == below && p.attached_above() != below)
            .map(|p| p.volume())
            .sum()
    };
    let (upper, lower) = (side(false), side(true));
    assert!(
        upper > 0.4 * volume && lower > 0.4 * volume,
        "{upper} {lower} {volume}"
    );
}

#[test]
fn elasticity_without_relaxation_time_is_newtonian() {
    let liquid = Liquid::simple(1000.0, 0.1, 0.06);
    let mut plain = bridge(liquid, 8e-3);
    let mut polymer = bridge(liquid, 8e-3)
        .with_elasticity(Elasticity {
            relaxation_time: 0.0,
            polymer_viscosity: 0.05,
        })
        .unwrap();
    for drip in [&mut plain, &mut polymer] {
        for _ in 0..20 {
            drip.stretch(8e-3, 9.81, 0.001).unwrap();
        }
    }
    assert_eq!(plain.state_hash(), polymer.state_hash());
}

fn dripping() -> Drip {
    let mut drip = Drip::new(Liquid::SALIVA, 2e-3)
        .unwrap()
        .with_elasticity(Elasticity {
            relaxation_time: 0.01,
            polymer_viscosity: 0.04,
        })
        .unwrap();
    for _ in 0..20 {
        drip.step(3e-7, GRAVITY, 0.01).unwrap();
    }
    drip
}

#[test]
fn saved_state_resumes_with_the_same_bits() {
    let mut drip = dripping();
    let saved = drip.state();
    let mut resumed = dripping();
    resumed.step(3e-7, GRAVITY, 0.05).unwrap();
    resumed.set_state(&saved).unwrap();
    for drip in [&mut drip, &mut resumed] {
        for _ in 0..10 {
            drip.step(3e-7, GRAVITY, 0.01).unwrap();
        }
    }
    assert_eq!(drip.state_hash(), resumed.state_hash());
}

#[test]
fn the_number_of_threads_does_not_change_the_bits() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| dripping().state())
    };
    let bits = |state: Vec<f64>| state.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(run(1)), bits(run(4)));
}

#[test]
fn wrong_input_is_refused_and_changes_nothing() {
    for radius in [0.0, -1e-3, f32::NAN, f32::INFINITY, 1.0] {
        assert!(Drip::new(Liquid::WATER, radius).is_err(), "{radius}");
    }
    let broken = Liquid {
        surface_tension: f32::NAN,
        ..Liquid::WATER
    };
    assert!(Drip::new(broken, 1e-3).is_err());
    for (gap, volume) in [
        (f32::NAN, 1e-8),
        (0.0, 1e-8),
        (2e-3, f64::NAN),
        (2e-3, 1.0),
        (2e-3, 0.0),
    ] {
        assert!(Drip::bridge(Liquid::WATER, 1e-3, 1e-3, gap, volume).is_err());
    }
    let wrong = Elasticity {
        relaxation_time: 0.1,
        polymer_viscosity: 1.0,
    };
    assert!(dripping().with_elasticity(wrong).is_err());
    assert!(dripping().with_pinch_radius(f32::NAN).is_err());

    let mut drip = dripping();
    let hash = drip.state_hash();
    for (inflow, gravity, dt) in [
        (f32::NAN, GRAVITY, 0.01),
        (-1e-7, GRAVITY, 0.01),
        // A jet: the Weber number of this flow from a 2 mm outlet is far above 4.
        (1e-4, GRAVITY, 0.01),
        (0.0, f32::NAN, 0.01),
        (0.0, -GRAVITY, 0.01),
        (0.0, GRAVITY, -0.01),
        (0.0, GRAVITY, 2.0),
        (0.0, GRAVITY, f32::NAN),
    ] {
        assert!(
            drip.step(inflow, gravity, dt).is_err(),
            "{inflow} {gravity} {dt}"
        );
    }
    assert!(drip.stretch(3e-3, GRAVITY, 0.01).is_err());
    let mut saved = drip.state();
    saved.pop();
    assert!(drip.set_state(&saved).is_err());
    assert!(drip.set_state(&[]).is_err());
    assert!(drip.set_state(&[f64::NAN; 6]).is_err());
    assert_eq!(drip.state_hash(), hash);

    let mut bridge = bridge(Liquid::WATER, 3e-3);
    let hash = bridge.state_hash();
    assert!(bridge.stretch(f32::NAN, 0.0, 0.01).is_err());
    assert!(bridge.stretch(4e-3, 0.0, 0.0).is_err());
    assert_eq!(bridge.state_hash(), hash);
}

#[test]
fn a_dry_outlet_stays_dry_and_a_trickle_is_kept() {
    let mut drip = Drip::new(Liquid::WATER, 2e-3).unwrap();
    drip.step(0.0, GRAVITY, 1.0).unwrap();
    assert_eq!(drip.volume(), 0.0);
    assert!(drip.shape().bounds().is_none());
    assert_eq!(drip.shape().distance(Vec3::ZERO), f32::INFINITY);
    drip.step(1e-12, GRAVITY, 1.0).unwrap();
    assert!((drip.volume() / 1e-12 - 1.0).abs() < 1e-6);
}

#[test]
fn distance_does_not_overstate() {
    let mut drip = Drip::new(water(), 2e-3).unwrap();
    for _ in 0..1000 {
        drip.step(3e-8, GRAVITY, 0.005).unwrap();
        if drip.profiles().count() > 1 {
            break;
        }
    }
    assert!(drip.profiles().count() > 1);
    let shape = drip.shape();
    let bounds = shape.bounds().unwrap();
    // A distance that never overstates changes by at most the step between two points.
    let step = 1.1e-4;
    let mut inside = 0;
    for i in 0..60 {
        for j in 0..160 {
            let p = Vec3::new(i as f32 * step - 3e-3, 1e-3 - j as f32 * step, 0.0);
            let d = shape.distance(p);
            inside += usize::from(d < 0.0);
            assert!(d >= 0.0 || (p.y >= bounds.min.y && p.y <= bounds.max.y));
            for q in [Vec3::X, Vec3::Y, Vec3::new(0.6, 0.8, 0.0)] {
                let other = shape.distance(p + q * step);
                assert!((other - d).abs() <= step * 1.001 + 1e-8, "{p} {d} {other}");
            }
        }
    }
    assert!(inside > 100);
}

#[test]
fn a_discarded_drop_takes_its_volume_and_nothing_else() {
    let mut drip = Drip::new(water(), 2e-3).unwrap();
    for _ in 0..1000 {
        drip.step(3e-8, GRAVITY, 0.005).unwrap();
        if drip.profiles().any(|p| !p.attached_above()) {
            break;
        }
    }
    let free: f64 = drip
        .profiles()
        .filter(|p| !p.attached_above())
        .map(|p| p.volume())
        .sum();
    assert!(free > 0.0);
    let volume = drip.volume();
    assert_eq!(drip.discard_below(1.0), 0.0);
    let gone = drip.discard_below(0.0);
    assert!((gone / free - 1.0).abs() < 1e-12, "{gone} {free}");
    assert!((volume - gone - drip.volume()).abs() < 1e-12 * volume);
    assert!(drip.profiles().all(|p| p.attached_above()));
}

/// Degrees by which the tangent of an outline turns beyond the half turn of a convex drop.
/// Every ledge adds its way out and back.
fn excess_turning(outline: &[(f64, f64)]) -> f64 {
    let angles: Vec<f64> = outline
        .windows(2)
        .map(|w| (w[1].1 - w[0].1).atan2(w[1].0 - w[0].0).to_degrees())
        .collect();
    let ends = (90.0 - angles[0]).abs() + (angles[angles.len() - 1] + 90.0).abs();
    let bends: f64 = angles.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    ends + bends - 180.0
}

#[test]
fn no_ledges_after_a_drop_breaks_off() {
    let mut drip = Drip::new(water(), 2e-3).unwrap();
    for _ in 0..3000 {
        drip.step(2.5e-8, GRAVITY, 0.002).unwrap();
        if drip.profiles().any(|p| !p.attached_above()) {
            break;
        }
    }
    // The fallen drop and what stays on the outlet, every 2 ms for 60 ms.
    for moment in 0..30 {
        drip.step(2.5e-8, GRAVITY, 0.002).unwrap();
        let largest = drip
            .profiles()
            .filter(|p| !p.attached_above())
            .max_by(|a, b| a.volume().total_cmp(&b.volume()))
            .expect("no drop fell");
        let held = drip.profiles().find(|p| p.attached_above()).unwrap();
        // The corner at the contact line is not a ledge.
        for (body, corner) in [(largest, 0), (held, 1)] {
            let outline: Vec<(f64, f64)> = body
                .samples()
                .skip(corner)
                .map(|s| (f64::from(s.0), f64::from(s.1)))
                .collect();
            let turning = excess_turning(&outline);
            assert!(turning < 60.0, "moment {moment}: {turning}");
        }
    }
}
