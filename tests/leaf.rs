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
