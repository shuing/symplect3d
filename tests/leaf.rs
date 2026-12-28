//! The leaf solver must return the same bits for any backend, thread count and run.
use std::sync::atomic::{AtomicU32, Ordering};

use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::field::WindField;
use symplect3d::glam::{Quat, Vec3};
use symplect3d::leaf::{Leaf, LeafStep, Leaves};
use symplect3d::math::hash3;
use symplect3d::sdf::{sd_cylinder_y, SdfSample};

/// Implements only the required methods and inherits the serial kernel dispatch.
struct Serial;

impl ComputeBackend for Serial {
    fn capabilities(&self) -> BackendCapabilities {
        CpuRayonBackend.capabilities()
    }
    fn par_rows<T: Send, F: Fn(u32) -> T + Sync + Send>(&self, height: u32, row: F) -> Vec<T> {
        (0..height).map(row).collect()
    }
}

/// Blows a swarm that fills neither its last block nor its last group of eight over the
/// ground and against a post.
fn blow(backend: &impl ComputeBackend, air: impl Fn(Vec3, f32) -> Vec3 + Sync) -> Leaves {
    let mut leaves = Leaves::new(Leaf::CAMPHOR).unwrap();
    for i in 0..333 {
        let r = |k| hash3(i, k, 5) * 2.0 - 1.0;
        let position = Vec3::new(r(0) - 1.0, 0.6 + 0.6 * r(1), 0.5 * r(2));
        let turn = Quat::from_xyzw(r(3), r(4), r(5), r(6));
        let size = 1.0 + 0.4 * r(7);
        leaves.push(position, Vec3::ZERO, turn, size).unwrap();
    }
    let scene = |p: Vec3| {
        let post = SdfSample::new(sd_cylinder_y(p, 0.15, 3.0), 1);
        SdfSample::new(p.y, 0).union(post)
    };
    for frame in 0..12 {
        let t = frame as f32 / 30.0;
        leaves
            .step_with(backend, LeafStep::default(), |p| air(p, t), scene)
            .unwrap();
    }
    leaves
}

fn bits(leaves: &Leaves) -> Vec<u32> {
    let turns = (0..leaves.len()).flat_map(|i| leaves.orientation(i).to_array());
    [&leaves.positions, &leaves.velocities, &leaves.spins]
        .into_iter()
        .flat_map(|v| [&v.x, &v.y, &v.z])
        .flatten()
        .copied()
        .chain(turns)
        .map(f32::to_bits)
        .collect()
}

#[test]
fn leaves_match_bit_for_bit_across_backends_and_thread_counts() {
    let wind = WindField {
        base_velocity: Vec3::new(20.0, 0.0, 4.0),
        gust_amplitude: 9.0,
        gust_frequency_hz: 0.4,
        turbulence_scale: 0.7,
    };
    let expected = bits(&blow(&Serial, |p, t| wind.sample(p, t)));
    assert_eq!(expected.len(), 333 * 13);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| bits(&blow(&CpuRayonBackend, |p, t| wind.sample(p, t))));
        assert!(actual == expected, "{threads} threads");
    }
}

#[test]
fn leaf_bits_never_change() {
    // An intended change of the solver may update this value. Say so in the changelog.
    // Avoid platform-specific trigonometry in the golden hash.
    let gust = |p: Vec3, t: f32| Vec3::new(18.0 + 9.0 * p.z, 4.0 * t - p.y, 6.0 * p.x);
    let leaves = blow(&CpuRayonBackend, gust);
    assert_eq!(leaves.state_hash(), 0x2cc6_949c_c31e_fbe1);
}

/// Sweeps leaves of all sizes over the ground and against a post.
fn sweep(leaf: Leaf, contacts: bool) -> Leaves {
    let mut leaves = Leaves::new(leaf).unwrap();
    for i in 0..29 {
        let r = |k| hash3(i, k, 11) * 2.0 - 1.0;
        let place = Vec3::new(0.2 * r(0), 0.05 + 0.04 * r(1), 0.1 * r(2));
        let turn = Quat::from_xyzw(0.4 * r(3), r(4), 0.4 * r(5), 1.0);
        leaves
            .push(place, Vec3::ZERO, turn, 1.0 + 0.5 * r(6))
            .unwrap();
    }
    let scene = |p: Vec3| {
        let post = sd_cylinder_y(p - Vec3::new(0.25, 0.0, 0.0), 0.04, 1.0);
        SdfSample::new(p.y, 0).union(SdfSample::new(post, 1))
    };
    let air = |p: Vec3| Vec3::new(5.0 + 40.0 * p.y, 0.0, -6.0 * p.z);
    for _ in 0..12 {
        let step = LeafStep::default();
        if contacts {
            leaves.step_with_contacts(&CpuRayonBackend, step, air, scene)
        } else {
            leaves.step_with(&CpuRayonBackend, step, air, scene)
        }
        .unwrap();
    }
    leaves
}

#[test]
fn bits_of_leaves_on_the_ground_never_change() {
    let smooth = Leaf {
        friction: 0.0,
        ..Leaf::MAPLE
    };
    let hashes = [
        sweep(Leaf::MAPLE, false),
        sweep(Leaf::MAPLE, true),
        sweep(Leaf::BAMBOO, false),
        sweep(smooth, false),
    ]
    .map(|leaves| leaves.state_hash());
    let expected = [
        0x043a_a967_ca3e_6f37,
        0x0349_7578_2095_b74e,
        0x43ee_2d3c_7e93_c49e,
        0x2a44_57e2_8745_6dda,
    ];
    assert_eq!(hashes, expected, "{hashes:#x?}");
}

#[test]
fn the_first_leaf_that_fails_names_the_error() {
    // The distance is NaN beyond z = -0.04 and x = 3. At x = 1 and beyond z = 0.04 there is a
    // solid with a gradient that overflows, and at x = 2 one with such a small gradient that a
    // leaf stays inside.
    let scene = |p: Vec3| {
        let distance = if p.z < -0.04 || p.x > 3.0 {
            f32::NAN
        } else if p.x < 0.5 && p.z < 0.04 {
            0.01
        } else if p.x < 1.5 {
            -1e38 * (1.0 + 1e4 * p.y)
        } else {
            0.1 * p.y - 0.01
        };
        SdfSample::new(distance, 0)
    };
    let fail = |blades: &[[f32; 3]]| {
        let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
        for &[x, z, speed] in blades {
            leaves
                .push(Vec3::new(x, 0.0, z), Vec3::Z * speed, Quat::IDENTITY, 1.0)
                .unwrap();
        }
        let still = LeafStep {
            gravity: Vec3::ZERO,
            ..LeafStep::default()
        };
        [
            leaves.step_with(&CpuRayonBackend, still, |_| Vec3::ZERO, scene),
            leaves.step_with_contacts(&CpuRayonBackend, still, |_| Vec3::ZERO, scene),
        ]
    };
    let (distance, normal) = (
        Err("invalid leaf collider distance"),
        Err("non-finite leaf contact normal"),
    );
    // The first blade fails at its last point, the second at its center and at its last
    // point, and the third only after some substeps.
    let (rim, center, late) = ([0.0, -0.02, 0.0], [1.0, -0.02, 0.0], [0.0, 0.0, -1.0]);
    assert_eq!(fail(&[rim, center]), [distance; 2]);
    assert_eq!(fail(&[center, rim]), [normal; 2]);
    assert_eq!(fail(&[late, center]), [normal; 2]);
    // These fail at the center, at the first end and at the third.
    let (lost, tip, side) = ([0.0, -0.05, 0.0], [2.98, 0.0, 0.0], [0.0, 0.02, 0.0]);
    assert_eq!(fail(&[lost, center]), [distance; 2]);
    assert_eq!(fail(&[center, lost]), [normal; 2]);
    assert_eq!(fail(&[tip, side]), [distance; 2]);
    assert_eq!(fail(&[side, tip]), [normal; 2]);
    let sunk = [2.0, 0.0, 0.0];
    assert_eq!(fail(&[sunk]), [Ok(()); 2]);
    assert_eq!(fail(&[sunk, center]), [normal; 2]);
    // Without contacts, each group of eight leaves finishes the step on its own.
    let mut nine = vec![late];
    nine.extend((1..8).map(|i| [-(i as f32), 0.0, 0.0]));
    nine.push(center);
    assert_eq!(fail(&nine), [distance, normal]);
}

#[test]
fn a_leaf_that_overflows_fails_at_the_collider() {
    let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
    for i in 0..8 {
        leaves
            .push(Vec3::X * i as f32, Vec3::ZERO, Quat::IDENTITY, 1.0)
            .unwrap();
    }
    // The square of this spin is infinite, so the leaves move to NaN.
    leaves.spins.x.fill(1e30);
    let (step, ground) = (LeafStep::default(), |p: Vec3| SdfSample::new(p.y + 9.0, 0));
    let expected = Err("invalid leaf collider distance");
    let alone = leaves.step_with(&CpuRayonBackend, step, |_| Vec3::ZERO, ground);
    assert_eq!(alone, expected);
    let together = leaves.step_with_contacts(&CpuRayonBackend, step, |_| Vec3::ZERO, ground);
    assert_eq!(together, expected);
}

#[test]
fn a_leaf_that_fails_is_not_pushed_or_measured_again() {
    let fail = |leaf: Leaf, count: usize, scene: fn(Vec3) -> SdfSample| {
        let mut leaves = Leaves::new(leaf).unwrap();
        for i in 0..count {
            leaves
                .push(Vec3::Y * i as f32, Vec3::ZERO, Quat::IDENTITY, 1.0)
                .unwrap();
        }
        let before = bits(&leaves);
        let still = LeafStep {
            gravity: Vec3::ZERO,
            ..LeafStep::default()
        };
        let results = [
            leaves.step_with(&CpuRayonBackend, still, |_| Vec3::ZERO, scene),
            leaves.step_with_contacts(&CpuRayonBackend, still, |_| Vec3::ZERO, scene),
        ];
        assert_eq!(bits(&leaves), before);
        results
    };
    // The depth overflows and there is no normal, so a push would move the leaf to NaN.
    let thick = Leaf {
        thickness: f32::MAX,
        ..Leaf::MAPLE
    };
    let deep = |p: Vec3| {
        assert!(p.is_finite());
        SdfSample::new(p.length() - f32::MAX, 0)
    };
    let normal = Err("non-finite leaf contact normal");
    assert_eq!(fail(thick, 1, deep), [normal; 2]);
    // Neither leaf has a normal at the center, so no end matters.
    let center = |p: Vec3| {
        assert!(p.x.abs() < 0.01 && p.z.abs() < 0.01, "{p}");
        SdfSample::new(-1e38 * (1.0 + 1e4 * p.x), 0)
    };
    assert_eq!(fail(Leaf::MAPLE, 2, center), [normal; 2]);
    // The first end of both fails, so the other three do not matter.
    let tip = |p: Vec3| {
        assert!(p.x > -0.01 && p.z.abs() < 0.01, "{p}");
        SdfSample::new(if p.x > 0.01 { f32::NAN } else { 0.01 }, 0)
    };
    let distance = Err("invalid leaf collider distance");
    assert_eq!(fail(Leaf::MAPLE, 2, tip), [distance; 2]);
}

#[test]
fn a_step_that_fails_samples_the_air_at_most_once_per_leaf() {
    let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
    for i in 0..20 {
        leaves
            .push(Vec3::X * i as f32, Vec3::ZERO, Quat::IDENTITY, 1.0)
            .unwrap();
    }
    // Leaf 3 always fails at the collider, and some other leaf in the wind. The wind comes
    // first for leaves of the same group of eight only.
    let scene = |p: Vec3| SdfSample::new(if p.x.round() == 3.0 { f32::NAN } else { 1.0 }, 0);
    let (distance, wind) = ("invalid leaf collider distance", "non-finite air velocity");
    for (gust, expected) in [(99.0, distance), (12.0, distance), (5.0, wind)] {
        let samples: [AtomicU32; 20] = Default::default();
        let air = |p: Vec3| {
            samples[p.x as usize].fetch_add(1, Ordering::Relaxed);
            Vec3::splat(if p.x == gust { f32::NAN } else { 0.0 })
        };
        let result = leaves.step_with(&CpuRayonBackend, LeafStep::default(), air, scene);
        assert_eq!(result, Err(expected));
        let most = samples.iter().map(|n| n.load(Ordering::Relaxed)).max();
        assert_eq!(most, Some(1), "{samples:?}");
    }
}

#[test]
fn only_the_center_of_a_leaf_may_be_infinitely_far_from_the_collider() {
    let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
    leaves
        .push(Vec3::ZERO, Vec3::ZERO, Quat::IDENTITY, 1.0)
        .unwrap();
    let still = LeafStep {
        gravity: Vec3::ZERO,
        ..LeafStep::default()
    };
    // The distance changes between the center and the tip of the blade, or before the center.
    let step = |edge: f32, distance: f32| {
        let scene = |p: Vec3| SdfSample::new(if p.x < edge { 0.01 } else { distance }, 0);
        leaves
            .clone()
            .step_with(&CpuRayonBackend, still, |_| Vec3::ZERO, scene)
    };
    let expected = Err("invalid leaf collider distance");
    assert_eq!(step(-1.0, f32::INFINITY), Ok(()));
    assert_eq!(step(0.01, f32::INFINITY), expected);
    for edge in [-1.0, 0.01] {
        assert_eq!(step(edge, f32::NEG_INFINITY), expected);
        assert_eq!(step(edge, f32::NAN), expected);
    }
}

#[test]
fn a_leaf_near_a_surface_needs_few_evaluations() {
    for (height, per_substep) in [(0.02, 5), (0.03, 0)] {
        let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
        leaves
            .push(Vec3::Y * height, Vec3::ZERO, Quat::IDENTITY, 1.0)
            .unwrap();
        let still = LeafStep {
            gravity: Vec3::ZERO,
            ..LeafStep::default()
        };
        let calls = AtomicU32::new(0);
        let ground = |p: Vec3| {
            calls.fetch_add(1, Ordering::Relaxed);
            SdfSample::new(p.y, 0)
        };
        leaves
            .step_with(&CpuRayonBackend, still, |_| Vec3::ZERO, ground)
            .unwrap();
        let expected = (still.substeps * per_substep).max(1);
        assert_eq!(calls.into_inner(), expected, "{height} m above the ground");
    }
}

/// Drops maple leaves in a breeze for some frames, as in the report that asked for resuming.
fn breeze(leaves: &mut Leaves, frames: u32) {
    let ground = |p: Vec3| SdfSample::new(p.y, 0);
    let wind = |_: Vec3| Vec3::new(2.0, 0.0, 0.5);
    for _ in 0..frames {
        leaves
            .step_with(&CpuRayonBackend, LeafStep::default(), wind, ground)
            .unwrap();
    }
}

fn swarm() -> Leaves {
    let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
    for i in 0..64 {
        let place = Vec3::new(0.2 * (i % 8) as f32, 3.0, 0.2 * (i / 8) as f32);
        // Quaternions from sines would round differently on other platforms.
        let s = i as f32 * 0.13;
        let turn = Quat::from_xyzw(0.1 * s - 0.4, 0.7 - 0.05 * s, 0.03 * s, 0.6);
        leaves.push(place, Vec3::ZERO, turn, 1.0).unwrap();
    }
    leaves
}

#[test]
fn a_saved_swarm_resumes_with_the_same_bits() {
    let mut running = swarm();
    breeze(&mut running, 30);
    let mut loaded = Leaves::new(*running.leaf()).unwrap();
    for i in 0..running.len() {
        loaded
            .push(
                running.positions.get(i),
                running.velocities.get(i),
                running.orientation(i),
                running.size(i),
            )
            .unwrap();
    }
    loaded.spins = running.spins.clone();
    // push divides by the length, which changes some of these quaternions.
    assert_ne!(loaded.state_hash(), running.state_hash());
    for i in 0..running.len() {
        loaded.set_orientation(i, running.orientation(i)).unwrap();
    }
    assert_eq!(loaded.state_hash(), running.state_hash());
    breeze(&mut running, 300);
    // The running one uses the global pool; the loaded one a single thread.
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| breeze(&mut loaded, 300));
    assert_eq!(loaded.state_hash(), running.state_hash());
}

#[test]
fn set_orientation_keeps_every_bit_and_rejects_other_lengths() {
    let mut leaves = swarm();
    // Within the tolerance but not normalized, so a division would show.
    let turn = [0.0, 0.0, 0.0, 1.000_05_f32];
    leaves.set_orientation(3, Quat::from_array(turn)).unwrap();
    assert_eq!(leaves.orientation(3).to_array(), turn);
    let before = leaves.state_hash();
    for bad in [
        [0.0; 4],
        [f32::NAN, 0.0, 0.0, 1.0],
        [0.0, f32::INFINITY, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0002],
        [0.0, 0.0, 0.0, 0.9998],
        [0.0, 0.0, 2.0, 0.0],
    ] {
        let turn = Quat::from_array(bad);
        assert!(leaves.set_orientation(3, turn).is_err(), "{bad:?}");
    }
    assert_eq!(leaves.state_hash(), before);
}

#[test]
#[should_panic]
fn set_orientation_of_a_missing_leaf_panics_like_the_getters() {
    let _ = swarm().set_orientation(64, Quat::IDENTITY);
}

/// Mass in proportion to the area of the blades.
fn mass(leaves: &Leaves, i: usize) -> f64 {
    f64::from(leaves.size(i)) * f64::from(leaves.size(i))
}

/// Sum of mass times `value` over all leaves.
fn weighted(leaves: &Leaves, value: impl Fn(usize) -> Vec3) -> [f64; 3] {
    (0..leaves.len()).fold([0.0; 3], |sum, i| {
        let v = value(i).to_array();
        std::array::from_fn(|c| sum[c] + mass(leaves, i) * f64::from(v[c]))
    })
}

fn length(v: [f64; 3]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

const VACUUM: LeafStep = LeafStep {
    dt: 1.0 / 30.0,
    substeps: 16,
    gravity: Vec3::ZERO,
    air_density: 0.0,
};

fn contacts(leaves: &mut Leaves, step: LeafStep) {
    leaves
        .step_with_contacts(
            &CpuRayonBackend,
            step,
            |_| Vec3::ZERO,
            |_| SdfSample::new(f32::INFINITY, 0),
        )
        .unwrap();
}

/// Momentum and the path of the center of mass, which shows that the pushes are shared by
/// mass, for two leaves and for a crowd.
#[test]
fn contacts_in_a_vacuum_keep_the_momentum() {
    let pair = [
        (Vec3::new(-0.04, 0.0, 0.0), Vec3::new(1.0, 0.1, 0.0), 1.0),
        (
            Vec3::new(0.04, 0.004, 0.01),
            Vec3::new(-0.3, 0.0, 0.05),
            1.4,
        ),
    ];
    let crowd: Vec<_> = (0..65)
        .map(|i| {
            let r = |k| hash3(i, k, 9) - 0.5;
            let place = Vec3::new(r(0), r(1), r(2)) * 0.2;
            let velocity = Vec3::new(0.3, 0.1, 0.0) - place * 4.0;
            (place, velocity, 1.0 + 0.6 * r(3))
        })
        .collect();
    for (name, start) in [("pair", pair.to_vec()), ("crowd", crowd)] {
        let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
        for (i, &(place, velocity, size)) in start.iter().enumerate() {
            let r = |k| hash3(i as i32, k, 3) - 0.5;
            let turn = Quat::from_xyzw(0.3 * r(0), r(1), 0.3 * r(2), 1.0);
            leaves.push(place, velocity, turn, size).unwrap();
        }
        let momentum = weighted(&leaves, |i| leaves.velocities.get(i));
        let center = weighted(&leaves, |i| leaves.positions.get(i));
        let total: f64 = (0..leaves.len()).map(|i| mass(&leaves, i)).sum();
        let mut free = leaves.clone();
        for _ in 0..8 {
            contacts(&mut leaves, VACUUM);
            free.step_with(
                &CpuRayonBackend,
                VACUUM,
                |_| Vec3::ZERO,
                |_| SdfSample::new(f32::INFINITY, 0),
            )
            .unwrap();
        }
        // They did meet.
        let changed = (leaves.velocities.get(0) - free.velocities.get(0)).length();
        assert!(changed > 0.1, "{name}: {changed}");
        let after = weighted(&leaves, |i| leaves.velocities.get(i));
        let error = length(std::array::from_fn(|c| after[c] - momentum[c])) / length(momentum);
        println!("{name}: relative error of the momentum {error:e}");
        assert!(error < 1e-5, "{name}: {error}");
        let moved = weighted(&leaves, |i| leaves.positions.get(i));
        let time = 8.0 / 30.0;
        let drift = length(std::array::from_fn(|c| {
            (moved[c] - center[c] - time * momentum[c]) / total
        }));
        println!("{name}: the center of mass strays {drift:e} m");
        assert!(drift < 1e-6, "{name}: {drift}");
    }
}

/// Coulomb: a fast slide passes on `friction` times the push that keeps the blades apart.
#[test]
fn contacts_between_leaves_use_the_friction_of_the_leaf() {
    for friction in [0.0, 0.2, 0.5] {
        let leaf = Leaf {
            friction,
            ..Leaf::MAPLE
        };
        let mut leaves = Leaves::new(leaf).unwrap();
        let above = Vec3::Y * 0.012;
        leaves
            .push(Vec3::ZERO, Vec3::ZERO, Quat::IDENTITY, 1.0)
            .unwrap();
        leaves
            .push(above, Vec3::new(3.0, -0.5, 0.0), Quat::IDENTITY, 1.0)
            .unwrap();
        let step = LeafStep {
            dt: 1e-6,
            substeps: 1,
            ..VACUUM
        };
        contacts(&mut leaves, step);
        let pushed = leaves.velocities.get(0);
        assert!(pushed.y < -0.1, "{pushed}");
        let share = pushed.x / -pushed.y;
        assert!((share - friction).abs() < 1e-3, "{share} for {friction}");
    }
}

/// A box that is open at the top, with its floor at y = 0.
fn tray(p: Vec3, half: f32) -> SdfSample {
    SdfSample::new(p.y.min(half - p.x.abs()).min(half - p.z.abs()), 0)
}

/// Leaves held above the tray in layers.
fn heap(count: usize, half: f32) -> Leaves {
    let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
    let columns = 4;
    for i in 0..count {
        let r = |k| hash3(i as i32, k, 17) - 0.5;
        let cell = 2.0 * half / columns as f32;
        let place = Vec3::new(
            cell * ((i % columns) as f32 + 0.5 + 0.2 * r(0)) - half,
            0.03 + 0.012 * (i / columns / columns) as f32,
            cell * ((i / columns % columns) as f32 + 0.5 + 0.2 * r(1)) - half,
        );
        let turn = Quat::from_xyzw(0.3 * r(2), r(3), 0.3 * r(4), 0.8);
        leaves.push(place, Vec3::ZERO, turn, 1.0).unwrap();
    }
    leaves
}

fn drop_into_tray(backend: &impl ComputeBackend, leaves: &mut Leaves, half: f32, frames: u32) {
    for _ in 0..frames {
        leaves
            .step_with_contacts(
                backend,
                LeafStep::default(),
                |_| Vec3::ZERO,
                |p| tray(p, half),
            )
            .unwrap();
    }
}

/// Deepest overlap between the spheres of two leaves, and between their middle spheres, as
/// shares of the radius. Also the mean number of overlapping pairs per leaf.
fn overlaps(leaves: &Leaves) -> (f32, f32, f64) {
    let spheres: Vec<_> = (0..leaves.len())
        .map(|i| leaves.contact_spheres(i))
        .collect();
    let (mut any, mut middle, mut pairs) = (0.0_f32, 0.0_f32, 0_u32);
    for (i, (a, ra)) in spheres.iter().enumerate() {
        for (b, rb) in &spheres[i + 1..] {
            for (s, p) in a.iter().enumerate() {
                for (t, q) in b.iter().enumerate() {
                    let depth = (ra + rb - p.distance(*q)) / ra.min(*rb);
                    pairs += u32::from(depth > 0.0);
                    any = any.max(depth);
                    if s == 0 && t == 0 {
                        middle = middle.max(depth);
                    }
                }
            }
        }
    }
    (any, middle, 2.0 * f64::from(pairs) / leaves.len() as f64)
}

#[test]
fn a_hundred_leaves_settle_in_a_box_without_sinking_into_each_other() {
    let half = 0.1;
    let mut leaves = heap(100, half);
    drop_into_tray(&CpuRayonBackend, &mut leaves, half, 30);
    let mut speeds: Vec<f32> = (0..leaves.len())
        .map(|i| leaves.velocities.get(i).length())
        .collect();
    speeds.sort_by(f32::total_cmp);
    let (median, fastest) = (speeds[speeds.len() / 2], speeds[speeds.len() - 1]);
    let (any, middle, pairs) = overlaps(&leaves);
    println!(
        "deepest overlap {any} and {middle} between middles, {pairs} per leaf, \
         speed {median} m/s median and {fastest} m/s at most"
    );
    // At rest a few leaves still twitch by the few cm/s that gravity adds in a substep.
    assert!(median < 0.03 && fastest < 0.2, "{median} {fastest}");
    assert!(middle < 0.2, "{middle}");
    // Outer spheres, which the single contact of two blades holds less well.
    assert!(any < 0.4, "{any}");
    // They rest on each other, not all on the floor.
    let top = leaves.positions.y.iter().copied().fold(0.0, f32::max);
    assert!(top > 0.02 && pairs > 1.0, "{top} {pairs}");
    for i in 0..leaves.len() {
        let p = leaves.positions.get(i);
        assert!(tray(p, half).dist > -2e-3, "{p}");
    }
}

#[test]
fn contacts_keep_the_same_bits_at_any_thread_count() {
    for count in [7, 8, 9, 65] {
        let run = |backend: &CpuRayonBackend, threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut leaves = heap(count, 0.05);
                drop_into_tray(backend, &mut leaves, 0.05, 4);
                bits(&leaves)
            })
        };
        let mut serial = heap(count, 0.05);
        drop_into_tray(&Serial, &mut serial, 0.05, 4);
        let expected = bits(&serial);
        for threads in [1, 3, 8] {
            assert!(
                run(&CpuRayonBackend, threads) == expected,
                "{count} leaves, {threads} threads"
            );
        }
        // Contacts did act.
        let mut apart = heap(count, 0.05);
        for _ in 0..20 {
            apart
                .step_with(
                    &CpuRayonBackend,
                    LeafStep::default(),
                    |_| Vec3::ZERO,
                    |p| tray(p, 0.05),
                )
                .unwrap();
        }
        assert!(bits(&apart) != expected, "{count} leaves");
    }
}

#[test]
fn contacts_reject_bad_input_and_keep_the_state() {
    let mut leaves = heap(20, 0.1);
    let before = leaves.state_hash();
    let open = |_: Vec3| SdfSample::new(f32::INFINITY, 0);
    let still = |_: Vec3| Vec3::ZERO;
    let step = LeafStep::default();
    let bad = LeafStep {
        substeps: 0,
        ..step
    };
    assert!(leaves
        .step_with_contacts(&CpuRayonBackend, bad, still, open)
        .is_err());
    assert!(leaves
        .step_with_contacts(&CpuRayonBackend, step, |_| Vec3::NAN, open)
        .is_err());
    assert!(leaves
        .step_with_contacts(&CpuRayonBackend, step, still, |_| SdfSample::new(
            f32::NAN,
            0
        ))
        .is_err());
    assert_eq!(leaves.state_hash(), before);
    // Leaves at one point have no direction to part in, but must not fail.
    let mut stacked = Leaves::new(Leaf::BAMBOO).unwrap();
    for _ in 0..9 {
        stacked
            .push(Vec3::ZERO, Vec3::ZERO, Quat::IDENTITY, 1.0)
            .unwrap();
    }
    contacts(&mut stacked, step);
    let mut empty = Leaves::new(Leaf::MAPLE).unwrap();
    contacts(&mut empty, step);
}

/// Time per step with and without contacts at the density of a loose heap. Run with
/// `cargo test --release --test leaf -- --ignored --nocapture`.
#[test]
#[ignore]
fn report_the_cost_of_contacts() {
    for count in [1000_usize, 10_000] {
        // Spread over a floor that grows with the count.
        let mut leaves = Leaves::new(Leaf::MAPLE).unwrap();
        let side = (count as f32 / 4.0).sqrt().ceil() as usize;
        for i in 0..count {
            let r = |k| hash3(i as i32, k, 23) - 0.5;
            let place = Vec3::new(
                0.045 * ((i % side) as f32 + 0.3 * r(0)),
                0.015 + 0.012 * (i / side / side) as f32,
                0.045 * ((i / side % side) as f32 + 0.3 * r(1)),
            );
            let turn = Quat::from_xyzw(0.2 * r(2), r(3), 0.2 * r(4), 0.8);
            leaves.push(place, Vec3::ZERO, turn, 1.0).unwrap();
        }
        let ground = |p: Vec3| SdfSample::new(p.y, 0);
        for _ in 0..30 {
            leaves
                .step_with_contacts(
                    &CpuRayonBackend,
                    LeafStep::default(),
                    |_| Vec3::ZERO,
                    ground,
                )
                .unwrap();
        }
        let mut times = [Vec::new(), Vec::new()];
        for _ in 0..5 {
            for (with, times) in times.iter_mut().enumerate() {
                let mut run = leaves.clone();
                let start = std::time::Instant::now();
                if with == 1 {
                    run.step_with_contacts(
                        &CpuRayonBackend,
                        LeafStep::default(),
                        |_| Vec3::ZERO,
                        ground,
                    )
                } else {
                    run.step_with(
                        &CpuRayonBackend,
                        LeafStep::default(),
                        |_| Vec3::ZERO,
                        ground,
                    )
                }
                .unwrap();
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        let [without, with] = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        // The pairs of spheres per leaf show that the pile does not get denser with more.
        let (.., pairs) = overlaps(&leaves);
        println!(
            "{count} leaves: without {without:.2} ms, with {with:.2} ms, \
             {pairs:.2} sphere pairs per leaf"
        );
    }
}
