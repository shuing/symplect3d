//! The leaf solver must return the same bits for any backend, thread count and run.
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
