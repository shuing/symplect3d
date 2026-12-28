//! The cloth solver must return the same bits for any backend, thread count and run.
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::cloth::{Cloth, ClothStep, Fabric};
use symplect3d::field::WindField;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::sdf::{sd_sphere, SdfSample};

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

/// Drapes a pinned, warped sheet over a ball in the wind. The sheet starts slightly inside
/// the ball, so contact and friction act from the first substep.
fn drape(
    backend: &impl ComputeBackend,
    [columns, rows]: [usize; 2],
    step: ClothStep,
    air: impl Fn(Vec3) -> Vec3 + Send + Sync,
) -> Cloth {
    let place = |uv: Vec2| Vec3::new(uv.x - 0.5, 0.285 + 0.05 * uv.x * uv.y, uv.y - 0.5);
    let mut cloth = Cloth::new(columns, rows, Vec2::ONE, Fabric::COTTON.wet(0.5), place).unwrap();
    cloth.pin(0, 0);
    cloth.pin(columns / 2, rows - 1);
    let ball = |p: Vec3| SdfSample::new(sd_sphere(p, 0.3), 1);
    cloth.step_with(backend, step, air, ball).unwrap();
    cloth
}

fn bits(cloth: &Cloth) -> Vec<u32> {
    [&cloth.positions, &cloth.velocities]
        .into_iter()
        .flat_map(|v| [&v.x, &v.y, &v.z])
        .flatten()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn large_cloth_matches_bit_for_bit_across_backends_and_thread_counts() {
    // Large enough for the workers, with partial blocks along both axes.
    let grid = [259, 254];
    let step = ClothStep {
        dt: 1.0 / 240.0,
        substeps: 2,
        ..ClothStep::default()
    };
    // The serial reference recomputes the lattice corners for each vertex.
    let wind = WindField {
        base_velocity: Vec3::new(4.0, -1.0, 0.0),
        gust_amplitude: 0.8,
        gust_frequency_hz: 0.5,
        turbulence_scale: 1.5,
    };
    let expected = bits(&drape(&Serial, grid, step, |p| wind.sample(p, 0.25)));
    assert_eq!(expected.len(), 259 * 254 * 6);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual =
            pool.install(|| bits(&drape(&CpuRayonBackend, grid, step, wind.at_time(0.25))));
        assert!(actual == expected, "{threads} threads");
    }
}

#[test]
fn cloth_bits_never_change() {
    // An intended change of the solver may update this value. Say so in the changelog.
    // Avoid platform-specific trigonometry in the golden hash.
    let gust = |p: Vec3| Vec3::new(4.0 + 9.0 * p.z, -1.0, 6.0 * p.x);
    let cloth = drape(&CpuRayonBackend, [21, 18], ClothStep::default(), gust);
    assert_eq!(cloth.state_hash(), 0x3286_3ad9_7d14_5f7f);
}

#[test]
fn a_saved_cloth_resumes_from_its_public_fields() {
    let new = || {
        let place = |uv: Vec2| Vec3::new(uv.x - 0.25, 0.33 + 0.05 * uv.x * uv.y, uv.y - 0.25);
        let mut cloth = Cloth::new(9, 11, Vec2::splat(0.5), Fabric::COTTON, place).unwrap();
        cloth.pin(0, 0);
        cloth.pin(8, 0);
        cloth
    };
    let run = |cloth: &mut Cloth, frames: u32| {
        let step = ClothStep {
            substeps: 4,
            ..ClothStep::default()
        };
        let ball = |p: Vec3| SdfSample::new(sd_sphere(p, 0.3), 1);
        for _ in 0..frames {
            let wind = |_: Vec3| Vec3::new(2.0, 0.0, 1.0);
            cloth.step_with(&CpuRayonBackend, step, wind, ball).unwrap();
        }
    };
    let mut running = new();
    // A moving pin, so that its velocity is part of what must come back.
    let pinned = running.index(8, 0);
    running.velocities.set(pinned, Vec3::new(-0.01, 0.0, 0.0));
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
