//! Contact between strands, twist and laid ropes, against geometry and rod theory.
//! Run with `--nocapture` to print the measured values.
// Expected values come from theory and are compared with a tolerance, never bit by bit.
#![allow(clippy::disallowed_methods)]

use symplect3d::backend::CpuRayonBackend;
use symplect3d::glam::{DVec3, Vec3};
use symplect3d::rope::{Lay, Twist};
use symplect3d::sdf::SdfSample;
use symplect3d::strand::{Fiber, StrandStep, Strands};

const VACUUM: StrandStep = StrandStep {
    dt: 1.0 / 30.0,
    substeps: 16,
    gravity: Vec3::new(0.0, -9.81, 0.0),
    air_density: 0.0,
    air_viscosity: 0.0,
};

fn open_space(_: Vec3) -> SdfSample {
    SdfSample::new(f32::INFINITY, 0)
}

fn still_air(_: Vec3) -> Vec3 {
    Vec3::ZERO
}

/// Distance between two segments, by minimising the convex distance in `f64`.
fn gap((a, b): (Vec3, Vec3), (c, d): (Vec3, Vec3)) -> f64 {
    let [a, b, c, d] = [a, b, c, d].map(|v| v.as_dvec3());
    let to_segment = |p: DVec3| {
        let v = d - c;
        let t = ((p - c).dot(v) / v.length_squared()).clamp(0.0, 1.0);
        p.distance(c + v * t)
    };
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let third = (high - low) / 3.0;
        let (left, right) = (low + third, high - third);
        if to_segment(a.lerp(b, left)) < to_segment(a.lerp(b, right)) {
            high = right;
        } else {
            low = left;
        }
    }
    to_segment(a.lerp(b, low))
}

/// Smallest distance between the axes of two different strands.
fn closest_strands(strands: &Strands) -> f64 {
    let per = strands.nodes() - 1;
    let segments: Vec<_> = strands.segments().collect();
    let mut least = f64::INFINITY;
    for (i, &a) in segments.iter().enumerate() {
        for &b in &segments[(i / per + 1) * per..] {
            least = least.min(gap(a, b));
        }
    }
    least
}

#[test]
fn crossed_threads_that_fall_on_each_other_stay_one_diameter_apart() {
    let fiber = Fiber::WOOL;
    let place = |strand, s: f32| match strand {
        0 => Vec3::new(s - 0.025, 0.01, 0.0013),
        _ => Vec3::new(0.0011, 0.03, s - 0.025),
    };
    let mut strands = Strands::new(2, 12, fiber, |_| 0.055, place).unwrap();
    let floor = |p: Vec3| SdfSample::new(p.y, 0);
    let mut least = f64::INFINITY;
    for _ in 0..1000 {
        strands
            .step_with_contacts(&CpuRayonBackend, VACUUM, still_air, floor)
            .unwrap();
        least = least.min(closest_strands(&strands));
    }
    let settled = closest_strands(&strands);
    let d = f64::from(fiber.diameter);
    println!(
        "crossing: least {:.4} d, settled {:.4} d",
        least / d,
        settled / d
    );
    assert!(settled >= 0.95 * d && least >= 0.95 * d);
    // The second thread still rests on the first one, not beside it.
    assert!(settled < 1.02 * d);
}

fn momentum(strands: &Strands) -> DVec3 {
    let nodes = strands.nodes();
    (0..strands.count() * nodes)
        .map(|i| {
            let half = i % nodes == 0 || i % nodes == nodes - 1;
            let weight = if half { 0.5 } else { 1.0 };
            strands.velocities.get(i).as_dvec3() * weight
        })
        .sum()
}

#[test]
fn contacts_conserve_momentum() {
    let place = |strand, s: f32| match strand {
        0 => Vec3::new(s - 0.04, 0.0, 0.0),
        _ => Vec3::new(0.3 * (s - 0.04), 0.006, s - 0.04),
    };
    let mut strands = Strands::new(2, 17, Fiber::WOOL, |_| 0.08, place).unwrap();
    // Oblique, so that friction acts too.
    for node in 0..17 {
        strands.velocities.set(node, Vec3::new(0.1, 0.3, 0.05));
        strands.velocities.set(17 + node, Vec3::new(0.3, -0.2, 0.1));
    }
    let before = momentum(&strands);
    let step = StrandStep {
        gravity: Vec3::ZERO,
        ..VACUUM
    };
    for _ in 0..3 {
        strands
            .step_with_contacts(&CpuRayonBackend, step, still_air, open_space)
            .unwrap();
    }
    let after = momentum(&strands);
    let error = (after - before).length() / before.length();
    let lower = strands.velocities.get(8);
    println!("momentum: relative error {error:.2e}, lower thread at {lower}");
    assert!(error <= 1e-5, "{error}");
    // Without the collision the first strand would keep its velocity.
    assert!(lower.y < 0.2);
}

/// Slides a thread across two fixed rails tilted by `angle` radians. Returns how far its
/// middle got in half a second.
fn slide(angle: f32) -> f32 {
    let fiber = Fiber::NYLON;
    let place = |strand, s: f32| match strand {
        0 => Vec3::new(s - 0.02, 0.0, -0.01),
        1 => Vec3::new(s - 0.02, 0.0, 0.01),
        _ => Vec3::new(0.001, fiber.diameter, s - 0.015),
    };
    let length = |strand| if strand < 2 { 0.2 } else { 0.03 };
    let mut strands = Strands::new(3, 31, fiber, length, place).unwrap();
    for strand in 0..2 {
        for node in 0..31 {
            strands.pin(strand, node);
        }
    }
    // The rails run along X, and gravity leans that way.
    let tilt = Vec3::new(
        symplect3d::math::portable::sin(angle),
        -symplect3d::math::portable::cos(angle),
        0.0,
    );
    let step = StrandStep {
        gravity: tilt * 9.81,
        // Fewer substeps let the stiff thread creep and catch.
        substeps: 64,
        ..VACUUM
    };
    let start = strands.positions.get(strands.index(2, 15)).x;
    for _ in 0..15 {
        strands
            .step_with_contacts(&CpuRayonBackend, step, still_air, open_space)
            .unwrap();
    }
    strands.positions.get(strands.index(2, 15)).x - start
}

#[test]
fn a_thread_across_two_others_slides_beyond_the_friction_angle() {
    let critical = f64::from(Fiber::NYLON.friction).atan();
    let three = 3.0_f64.to_radians();
    let (held, slid) = (
        slide((critical - three) as f32),
        slide((critical + three) as f32),
    );
    // A block on a slope moves by g (sin - mu cos) t² / 2.
    let angle = critical + three;
    let expected = 0.5 * 9.81 * (angle.sin() - 0.3 * angle.cos()) * 0.25;
    println!("friction: held {held:.2e} m, slid {slid:.4} m, rigid block {expected:.4} m");
    assert!(held.abs() < 1e-3, "{held}");
    assert!((f64::from(slid) / expected - 1.0).abs() < 0.15, "{slid}");
}

#[test]
fn a_twisted_taut_rod_has_the_torque_of_a_uniform_torsion_bar() {
    let fiber = Fiber {
        damping: 0.02,
        ..Fiber::NYLON
    };
    let (length, poisson, turn) = (0.2_f32, 0.35_f32, 20.0_f32);
    // Start stretched and crooked in a plane, which adds no twist once it is straight.
    let place = |_, s: f32| {
        let t = s / length;
        Vec3::new(1.001 * s, 0.002 * t * t * (1.0 - t) * (1.0 - t) * 16.0, 0.0)
    };
    let mut rod = Strands::new(1, 41, fiber, |_| length, place).unwrap();
    for node in [0, 1, 39, 40] {
        rod.pin(0, node);
    }
    let straight = |s: f32| Vec3::new(1.001 * s, 0.0, 0.0);
    for node in [1, 39] {
        rod.positions
            .set(node, straight(node as f32 * length / 40.0));
    }
    let mut twist = Twist::new(&rod, poisson).unwrap();
    twist.turn(0, turn).unwrap();
    let step = StrandStep {
        gravity: Vec3::ZERO,
        // The explicit torque would keep a whirl alive with long substeps.
        substeps: 64,
        ..VACUUM
    };
    for _ in 0..30 {
        rod.step_twisted(&CpuRayonBackend, &mut twist, step, still_air, open_space)
            .unwrap();
    }
    let off = (0..41)
        .map(|i| rod.positions.get(i).y.abs())
        .fold(0.0, f32::max);
    let torsion = f64::from(fiber.bending_rigidity) / (1.0 + f64::from(poisson));
    let expected = torsion * f64::from(turn) / f64::from(length);
    let torque = f64::from(twist.torque(0));
    let steps: Vec<f32> = (1..40)
        .map(|j| twist.segment_angle(0, j) - twist.segment_angle(0, j - 1))
        .collect();
    let mean = steps.iter().sum::<f32>() / 39.0;
    let spread = steps
        .iter()
        .map(|s| (s / mean - 1.0).abs())
        .fold(0.0, f32::max);
    println!(
        "torsion: torque {torque:.6e} for {expected:.6e} N m, spread {spread:.2e}, off {off:.1e}"
    );
    assert!(off < 1e-5, "{off}");
    assert!((torque / expected - 1.0).abs() < 0.02);
    assert!(spread < 0.01);
    assert!((mean - turn / 40.0).abs() < 0.01 * mean);
    twist.release(0);
    assert_eq!(twist.torque(0), 0.0);
}

/// Critical torque of a clamped rod of finite `length` under tension, relative to
/// `2 sqrt(EI T)`, from the linear theory `EI u'''' - i M u''' - T u'' = 0` with
/// `u = u' = 0` at both ends. Here `k = length / 2 * sqrt(T / EI)`.
fn clamped_greenhill(k: f64) -> f64 {
    let sinc = |x: f64| if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
    // With EI = T = 1 and the ends at -k and k the critical torque is 2m, and
    // u' = c + exp(i m x) (P cos bx + Q sin bx) with b = sqrt(m² - 1).
    let determinant = |m: f64| {
        let (a, b, l) = (m, (m * m - 1.0).sqrt(), k);
        let (p, q) = ((b * l).sin() * (a * l).cos(), (a * l).sin() * (b * l).cos());
        let c = -(b * l).sin() * (b * l).cos();
        let near = l * sinc((a - b) * l);
        let far = l * sinc((a + b) * l);
        2.0 * l * c + p * (near + far) + q * (near - far)
    };
    let mut low = 1.0 + 1e-6;
    let sign = determinant(low) > 0.0;
    while (determinant(low + 1e-4) > 0.0) == sign {
        low += 1e-4;
    }
    low
}

/// Largest distance of a twisted rod under tension from its axis, a quarter second after a
/// small push, at `factor` times the torque of Greenhill's formula.
fn deflection(factor: f32, segments: usize, substeps: u32) -> f32 {
    let fiber = Fiber {
        stretch_stiffness: 10.0,
        // Damping that outlasts a substep raises the measured buckling load.
        damping: 0.0,
        ..Fiber::NYLON
    };
    let length = 0.2_f32;
    // L sqrt(T / EI) = 24.
    let tension = fiber.bending_rigidity * (24.0 / length) * (24.0 / length);
    let stretched = 1.0 + tension / fiber.stretch_stiffness;
    let place = |_, s: f32| {
        let t = s / length;
        let bump = 16.0 * t * t * (1.0 - t) * (1.0 - t);
        Vec3::new(stretched * s, 2e-5 * bump, 0.0)
    };
    let mut rod = Strands::new(1, segments + 1, fiber, |_| length, place).unwrap();
    for node in [0, 1, segments - 1, segments] {
        rod.pin(0, node);
    }
    for node in [1, segments - 1] {
        let x = stretched * node as f32 * length / segments as f32;
        rod.positions.set(node, Vec3::X * x);
    }
    let mut twist = Twist::new(&rod, 0.0).unwrap();
    let torque = factor * 2.0 * (fiber.bending_rigidity * tension).sqrt();
    twist
        .turn(0, torque * length / fiber.bending_rigidity)
        .unwrap();
    let step = StrandStep {
        dt: 0.25,
        substeps,
        gravity: Vec3::ZERO,
        ..VACUUM
    };
    rod.step_twisted(&CpuRayonBackend, &mut twist, step, still_air, open_space)
        .unwrap();
    (0..=segments)
        .map(|i| rod.positions.get(i))
        .map(|p| (p.y * p.y + p.z * p.z).sqrt())
        .fold(0.0, f32::max)
}

#[test]
fn a_twisted_rod_under_tension_buckles_at_the_greenhill_torque() {
    let finite = clamped_greenhill(12.0) as f32;
    let (below, above) = (
        deflection(0.93 * finite, 64, 4000),
        deflection(1.07 * finite, 64, 4000),
    );
    println!("greenhill: clamped factor {finite:.4}, below {below:.2e} m, above {above:.2e} m");
    assert!(below < 2e-5, "{below}");
    // Five times the push.
    assert!(above > 1e-4, "{above}");
}

#[test]
fn a_slackened_twisted_thread_loops_instead_of_passing_through_itself() {
    // A thick skin makes it easy to see whether the thread stays outside itself. Damping
    // that outlasts a substep would make the compressed thread kink.
    let fiber = Fiber {
        diameter: 1e-3,
        damping: 0.0,
        ..Fiber::NYLON
    };
    let length = 0.1_f32;
    let place = |_, s: f32| {
        let t = s / length;
        Vec3::new(s, 4e-4 * t * (1.0 - t), 1e-4 * t * t * (1.0 - t))
    };
    let mut rod = Strands::new(1, 65, fiber, |_| length, place).unwrap();
    for node in [0, 1, 63, 64] {
        rod.pin(0, node);
    }
    let mut twist = Twist::new(&rod, 0.35).unwrap();
    let turn = 16.0;
    twist.turn(0, turn).unwrap();
    // Bring the ends together by 30% in 1.5 s, then wait 0.5 s.
    for node in [63, 64] {
        rod.velocities.set(node, Vec3::X * (-0.2 * length));
    }
    let step = StrandStep {
        dt: 0.025,
        substeps: 64,
        gravity: Vec3::ZERO,
        ..VACUUM
    };
    for i in 0..80 {
        if i == 60 {
            for node in [63, 64] {
                rod.velocities.set(node, Vec3::ZERO);
            }
        }
        rod.step_twisted(&CpuRayonBackend, &mut twist, step, still_air, open_space)
            .unwrap();
    }
    let segments: Vec<_> = rod.segments().collect();
    let mut touch = f64::INFINITY;
    for (i, &a) in segments.iter().enumerate() {
        // Skip the arc that a loop of one diameter needs.
        for &b in segments.iter().skip(i + 3) {
            touch = touch.min(gap(a, b));
        }
    }
    let bend = segments
        .windows(2)
        .map(|w| (w[0].1 - w[0].0).angle_between(w[1].1 - w[1].0))
        .fold(0.0, f32::max);
    let off = (0..65)
        .map(|i| rod.positions.get(i))
        .map(|p| (p.y * p.y + p.z * p.z).sqrt())
        .fold(0.0, f32::max);
    let d = f64::from(fiber.diameter);
    println!(
        "loop: twist {turn} -> {:.2} rad, off {off:.4} m, bend {bend:.2} rad, self gap {:.3} d",
        twist.angle(0),
        touch / d
    );
    // The loop turns twist into writhe, about one turn or more.
    assert!(twist.angle(0) < turn - 6.0);
    assert!(off > 0.01);
    assert!(bend < 0.5);
    assert!(touch > 0.8 * d);
}

#[test]
fn a_thread_that_falls_on_itself_does_not_pass_through() {
    // A straight run, then a way up and around to a second run that crosses it from above.
    let path = [
        Vec3::new(-0.03, 0.0, 0.0),
        Vec3::new(0.03, 0.0, 0.0),
        Vec3::new(0.03, 0.01, 0.03),
        Vec3::new(0.0, 0.01, 0.03),
        Vec3::new(0.0, 0.01, -0.07),
    ];
    let length: f32 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
    let place = |_, mut s: f32| {
        for w in path.windows(2) {
            let run = w[0].distance(w[1]);
            if s <= run {
                return w[0].lerp(w[1], s / run);
            }
            s -= run;
        }
        path[4]
    };
    let mut thread = Strands::new(1, 111, Fiber::WOOL, |_| length, place).unwrap();
    let held = (0.06 / length * 110.0) as usize;
    for node in 0..=held {
        thread.pin(0, node);
    }
    let mut least = f64::INFINITY;
    // Long enough to land, and short of sliding off.
    for _ in 0..30 {
        thread
            .step_with_contacts(&CpuRayonBackend, VACUUM, still_air, open_space)
            .unwrap();
        let segments: Vec<_> = thread.segments().collect();
        for &a in &segments[..held] {
            // Skip the segments that continue the held run.
            for &b in &segments[held + 4..] {
                least = least.min(gap(a, b));
            }
        }
    }
    let d = f64::from(Fiber::WOOL.diameter);
    println!("itself: least {:.3} d", least / d);
    // Landing may squeeze the skins, but axes that pass each other come close to zero.
    assert!(least > 0.5 * d && least < 1.1 * d, "{}", least / d);
}

fn rope(count: usize) -> (Lay, Strands) {
    let fiber = Fiber {
        damping: 0.02,
        ..Fiber::COTTON
    };
    let (pitch, length) = (0.01_f32, 0.01_f32);
    let lay = Lay::new(count, fiber.diameter, pitch, length / 30.0).unwrap();
    let strands = Strands::new(
        count,
        31,
        fiber,
        |_| length,
        |strand, s| lay.position(strand, s),
    );
    (lay, strands.unwrap())
}

#[test]
fn laid_strands_start_without_overlap() {
    let d = f64::from(Fiber::COTTON.diameter);
    for count in [2, 3, 6, 7, 12, 19] {
        let (_, strands) = rope(count);
        let least = closest_strands(&strands);
        println!("lay of {count}: least {:.4} d", least / d);
        assert!(least >= d && least < 1.1 * d, "{count}: {}", least / d);
    }
    assert!(Lay::new(3, 1e-3, 1e-3, 1e-4).is_none());
    assert!(Lay::new(3, f32::NAN, 0.01, 1e-4).is_none());
    assert!(Lay::new(3, 1e-3, 0.02, 0.01).is_none());
    assert!(Lay::new(5000, 1e-3, 0.02, 1e-4).is_none());
}

#[test]
fn a_rope_under_light_tension_keeps_the_geometry_of_its_lay() {
    for count in [3, 7] {
        // Contacts carry the tension here, which needs short substeps and no internal
        // damping that outlasts one.
        let fiber = Fiber {
            damping: 0.0,
            ..Fiber::COTTON
        };
        let length = 0.02;
        let lay = Lay::new(count, fiber.diameter, 0.01, length / 60.0).unwrap();
        let place = |strand, s| lay.position(strand, s);
        let mut strands = Strands::new(count, 61, fiber, |_| length, place).unwrap();
        let nodes = strands.nodes();
        for strand in 0..count {
            // Hold both ends and pull the far one by 0.2 %.
            for node in [0, 1, nodes - 2, nodes - 1] {
                strands.pin(strand, node);
            }
            for node in [nodes - 2, nodes - 1] {
                let i = strands.index(strand, node);
                let mut p = strands.positions.get(i);
                p.x *= 1.002;
                strands.positions.set(i, p);
            }
        }
        let step = StrandStep {
            dt: 1.0 / 120.0,
            substeps: 128,
            gravity: Vec3::ZERO,
            ..VACUUM
        };
        strands
            .step_with_contacts(&CpuRayonBackend, step, still_air, open_space)
            .unwrap();
        // The outer strands are helices: length² = axial² + (radius * angle)².
        let mut worst = 0.0_f64;
        let mut turns = 0.0;
        for strand in usize::from(count == 7)..count {
            let p: Vec<DVec3> = (0..nodes)
                .map(|n| strands.positions.get(strands.index(strand, n)).as_dvec3())
                .collect();
            let angle: f64 = p
                .windows(2)
                .map(|w| {
                    let (a, b) = (w[0], w[1]);
                    (a.y * b.z - a.z * b.y).atan2(a.y * b.y + a.z * b.z)
                })
                .sum();
            let radius = p.iter().map(|p| p.y.hypot(p.z)).sum::<f64>() / nodes as f64;
            let length: f64 = p.windows(2).map(|w| w[0].distance(w[1])).sum();
            let helix = (p[nodes - 1].x - p[0].x).hypot(radius * angle);
            worst = worst.max((length / helix - 1.0).abs());
            turns = angle / std::f64::consts::TAU;
            let laid = f64::from(lay.radius(strand));
            assert!(
                radius > 0.9 * laid && radius < 1.05 * laid,
                "{radius} {laid}"
            );
        }
        // Two turns per 20 mm less the part that runs along the axis.
        let start = lay.position(count - 1, length).x / 0.01;
        println!(
            "rope of {count}: helix error {worst:.2e}, turns {turns:.3} of {start:.3}, gap {:.3} d",
            closest_strands(&strands) / f64::from(Fiber::COTTON.diameter)
        );
        assert!(closest_strands(&strands) > 0.95 * f64::from(fiber.diameter));
        assert!(worst < 0.005);
        assert!((turns.abs() / f64::from(start) - 1.0).abs() < 0.02);
    }
}

/// Several strands that fall into a heap, twisted, on any backend.
fn heap(count: usize, backend: &CpuRayonBackend) -> u64 {
    let place = |strand: usize, s: f32| {
        let (k, side) = (strand as f32, strand % 2);
        if side == 0 {
            Vec3::new(s - 0.02, 0.004 + 0.002 * k, 0.001 * k)
        } else {
            Vec3::new(0.001 * k, 0.004 + 0.002 * k, s - 0.02)
        }
    };
    let mut strands = Strands::new(count, 21, Fiber::COTTON, |_| 0.04, place).unwrap();
    let mut twist = Twist::new(&strands, 0.4).unwrap();
    for strand in 0..count {
        twist.turn(strand, 4.0).unwrap();
    }
    let floor = |p: Vec3| SdfSample::new(p.y, 0);
    let wind = |p: Vec3| Vec3::new(0.3, 0.0, p.x);
    for _ in 0..6 {
        strands
            .step_twisted(backend, &mut twist, StrandStep::default(), wind, floor)
            .unwrap();
    }
    strands.state_hash() ^ u64::from(twist.angle(count - 1).to_bits())
}

#[test]
fn contacts_and_twist_give_the_same_bits_at_any_thread_count() {
    // 40 strands give more than one task of the contact search.
    for count in [1, 7, 8, 9, 40] {
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| heap(count, &CpuRayonBackend))
        };
        let expected = run(1);
        for threads in [2, 3, 8] {
            assert_eq!(run(threads), expected, "{count} strands, {threads} threads");
        }
    }
}

#[test]
fn a_released_tip_is_held_again_without_twist_from_the_shape_it_has_then() {
    let straight = |_, s: f32| Vec3::X * s;
    let mut strands = Strands::new(1, 9, Fiber::NYLON, |_| 0.16, straight).unwrap();
    let mut twist = Twist::new(&strands, 0.3).unwrap();
    let step = StrandStep {
        dt: 1e-9,
        substeps: 1,
        gravity: Vec3::ZERO,
        ..StrandStep::default()
    };
    // The twist that a step finds after the strand has been bent out of its plane.
    let bent = |strands: &mut Strands, twist: &mut Twist| {
        for node in 0..9 {
            let x = 0.02 * node as f32;
            let p = Vec3::new(x, 0.02 * (30.0 * x).sin(), 0.015 * (50.0 * x).cos());
            strands.positions.set(node, p);
            strands.velocities.set(node, Vec3::ZERO);
        }
        strands
            .step_twisted(&CpuRayonBackend, twist, step, still_air, open_space)
            .unwrap();
        twist.angle(0)
    };
    twist.turn(0, 2.0).unwrap();
    twist.release(0);
    let mut late = twist.clone();
    twist.turn(0, 0.0).unwrap();
    let angle = bent(&mut strands.clone(), &mut twist);
    assert!(angle.abs() < 1e-5, "{angle} rad out of nowhere");
    // Held again before any step, with more than half a turn.
    late.turn(0, 4.0).unwrap();
    assert_eq!(late.angle(0), 4.0);
    let angle = bent(&mut strands.clone(), &mut late);
    assert!((angle - 4.0).abs() < 1e-5, "{angle} rad instead of 4");
    // A released tip does not mind a segment of no length.
    late.release(0);
    strands.positions.set(1, strands.positions.get(0));
    strands
        .step_twisted(&CpuRayonBackend, &mut late, step, still_air, open_space)
        .unwrap();
    assert_eq!(late.angle(0), 0.0);
}

#[test]
fn invalid_input_leaves_strands_and_twist_unchanged() {
    let place = |strand: usize, s: f32| Vec3::new(s, 0.0, 0.002 * strand as f32);
    let new = |count| Strands::new(count, 5, Fiber::COTTON, |_| 0.02, place).unwrap();
    let mut strands = new(3);
    for bad in [-1.0, 0.6, f32::NAN] {
        assert!(Twist::new(&strands, bad).is_err());
    }
    let mut other = Twist::new(&new(2), 0.3).unwrap();
    let mut twist = Twist::new(&strands, 0.3).unwrap();
    twist.turn(0, 1.0).unwrap();
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(twist.turn(0, bad).is_err());
    }
    let before = strands.state_hash();
    let step = StrandStep::default();
    assert!(strands
        .step_twisted(&CpuRayonBackend, &mut other, step, still_air, open_space)
        .is_err());
    let hole = |_: Vec3| SdfSample::new(f32::NAN, 0);
    assert!(strands
        .step_twisted(&CpuRayonBackend, &mut twist, step, still_air, hole)
        .is_err());
    assert!(strands
        .step_with_contacts(
            &CpuRayonBackend,
            StrandStep { dt: -1.0, ..step },
            still_air,
            open_space
        )
        .is_err());
    assert_eq!((strands.state_hash(), twist.angle(0)), (before, 1.0));
    strands.positions.set(7, Vec3::splat(f32::NAN));
    assert!(strands
        .step_with_contacts(&CpuRayonBackend, step, still_air, open_space)
        .is_err());
    // Strands that all lie on one another would need a pair for every two segments.
    let mut pile = Strands::new(2000, 5, Fiber::COTTON, |_| 0.02, |_, s| Vec3::X * s).unwrap();
    assert!(pile
        .step_with_contacts(&CpuRayonBackend, step, still_air, open_space)
        .is_err());
    assert_eq!(strands.contact_substeps(1.0 / 30.0, 0.075), Some(10));
    assert_eq!(strands.contact_substeps(0.0, 0.0), Some(1));
    for (dt, speed) in [(-1.0, 1.0), (1.0, f32::NAN), (1.0, 1e30)] {
        assert_eq!(strands.contact_substeps(dt, speed), None);
    }
}
