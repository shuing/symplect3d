//! The strand solver must return the same bits for any backend, thread count and run.
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::field::WindField;
use symplect3d::glam::Vec3;
use symplect3d::math::hash2;
use symplect3d::sdf::{sd_sphere, SdfSample};
use symplect3d::strand::{Fiber, StrandStep, Strands};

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

/// Blows a curtain of threads, which does not fill its last group of eight, against a ball
/// and over the ground.
fn curtain(backend: &impl ComputeBackend, air: impl Fn(Vec3, f32) -> Vec3 + Sync) -> Strands {
    let length = |strand| 0.7 + 0.3 * hash2(strand as i32, 0);
    let place = |strand, s| {
        let r = |k| hash2(strand as i32, k) - 0.5;
        Vec3::new(r(1), 0.9 - s, -0.17 + 0.02 * r(2) + 0.1 * s * r(3))
    };
    let mut strands = Strands::new(77, 21, Fiber::COTTON, length, place).unwrap();
    for strand in 0..strands.count() {
        strands.pin(strand, 0);
    }
    let scene = |p: Vec3| {
        let ball = SdfSample::new(sd_sphere(p - Vec3::Y * 0.4, 0.15), 1);
        SdfSample::new(p.y, 0).union(ball)
    };
    for frame in 0..10 {
        let t = frame as f32 / 30.0;
        strands
            .step_with(backend, StrandStep::default(), |p| air(p, t), scene)
            .unwrap();
    }
    strands
}

fn bits(strands: &Strands) -> Vec<u32> {
    [&strands.positions, &strands.velocities]
        .into_iter()
        .flat_map(|v| [&v.x, &v.y, &v.z])
        .flatten()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn strands_match_bit_for_bit_across_backends_and_thread_counts() {
    let wind = WindField {
        base_velocity: Vec3::new(0.5, 0.0, 4.0),
        gust_amplitude: 2.0,
        gust_frequency_hz: 0.5,
        turbulence_scale: 1.5,
    };
    let expected = bits(&curtain(&Serial, |p, t| wind.sample(p, t)));
    assert_eq!(expected.len(), 77 * 21 * 6);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| bits(&curtain(&CpuRayonBackend, |p, t| wind.sample(p, t))));
        assert!(actual == expected, "{threads} threads");
    }
}

#[test]
fn strand_bits_never_change() {
    // An intended change of the solver may update this value. Say so in the changelog.
    // Avoid platform-specific trigonometry in the golden hash.
    let gust = |p: Vec3, t: f32| Vec3::new(3.0 * p.y, -t, 4.0 + 6.0 * p.x);
    let strands = curtain(&CpuRayonBackend, gust);
    assert_eq!(strands.state_hash(), 0xdfa7_6ac9_3bdb_c528);
}

#[test]
fn saved_strands_resume_from_their_public_fields() {
    let new = || {
        let length = |strand| 0.3 + 0.1 * hash2(strand as i32, 0);
        let place = |strand, s| Vec3::new(0.01 * strand as f32 - 0.05, 0.6 - s, -0.1);
        let mut strands = Strands::new(11, 14, Fiber::COTTON, length, place).unwrap();
        for strand in 0..strands.count() {
            strands.pin(strand, 0);
        }
        strands
    };
    let run = |strands: &mut Strands, frames: u32| {
        let step = StrandStep {
            substeps: 4,
            ..StrandStep::default()
        };
        let ball = |p: Vec3| SdfSample::new(sd_sphere(p - Vec3::Y * 0.3, 0.1), 1);
        for _ in 0..frames {
            let wind = |_: Vec3| Vec3::new(0.0, 0.0, 3.0);
            strands
                .step_with(&CpuRayonBackend, step, wind, ball)
                .unwrap();
        }
    };
    let mut running = new();
    // A moving pin, so that its velocity is part of what must come back.
    let pinned = running.index(3, 0);
    running.velocities.set(pinned, Vec3::new(0.0, 0.0, 0.01));
    run(&mut running, 30);
    // Pin first, because pinning stops a vertex.
    let mut loaded = new();
    loaded.positions = running.positions.clone();
    loaded.velocities = running.velocities.clone();
    assert_eq!(loaded.state_hash(), running.state_hash());
    run(&mut running, 300);
    // The running one uses the global pool; the loaded one a single thread.
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| run(&mut loaded, 300));
    assert_eq!(loaded.state_hash(), running.state_hash());
}
