//! Observe both shader inputs directly. RGB edge similarity cannot test this contract.
use std::sync::Mutex;

use glam::Vec3;
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::camera::Camera;
use symplect3d::field::{ParticleField, WindField};
use symplect3d::math::Ray;
use symplect3d::render::{try_render_dual, RenderConfig, Scene};
use symplect3d::scenes::BuiltinScene;
use symplect3d::sdf::Hit;

type Samples = Mutex<Vec<(Vec3, Option<u16>)>>;

#[derive(Default)]
struct Probe {
    traces: Samples,
    beauty: Samples,
    clay: Samples,
    depth: f32,
    luma: f32,
}

impl Scene for Probe {
    fn name(&self) -> &'static str {
        "probe"
    }
    fn description(&self) -> &'static str {
        "single-row test scene"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 45.0)
    }

    fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
        assert_eq!(time, 0.5);
        let mut traces = self.traces.lock().unwrap();
        let id = (ray.dir.x > 0.0).then_some(traces.len() as u16 + 1);
        traces.push((ray.dir, id));
        id.map(|surface_id| Hit {
            t: self.depth,
            position: ray.at(self.depth),
            normal: Vec3::Y,
            surface_id,
        })
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> Vec3 {
        self.beauty
            .lock()
            .unwrap()
            .push((ray.dir, hit.map(|h| h.surface_id)));
        Vec3::X
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        self.clay
            .lock()
            .unwrap()
            .push((ray.dir, hit.map(|h| h.surface_id)));
        self.luma
    }
}

const CFG: RenderConfig = RenderConfig {
    width: 2,
    height: 1,
    frame: 12,
    fps: 24,
    samples: 11,
};

#[test]
fn every_sample_including_misses_is_traced_once_and_shared_by_both_shaders() {
    let scene = Probe {
        depth: 1.0,
        luma: 0.75,
        ..Probe::default()
    };
    let out = try_render_dual(&scene, &CpuRayonBackend, CFG).unwrap();
    let traces = scene.traces.into_inner().unwrap();
    assert_eq!(traces.len(), 22);
    assert!(traces.iter().any(|(_, id)| id.is_none()));
    assert!(traces.iter().any(|(_, id)| id.is_some()));
    assert_eq!(traces, scene.beauty.into_inner().unwrap());
    assert_eq!(traces, scene.clay.into_inner().unwrap());
    for (i, (dir, _)) in traces.iter().enumerate() {
        assert!(!traces[..i].iter().any(|(prev, _)| prev == dir));
    }
    for (geo, samples) in out.geometry.iter().zip(traces.chunks_exact(11)) {
        assert_eq!(geo.surface_id, samples[0].1.unwrap_or_default());
    }
    assert!(out.clay.rgb.chunks_exact(3).all(|p| p == [p[0]; 3]));
}

#[test]
fn checked_render_rejects_non_finite_hits_and_shader_results() {
    for (depth, luma) in [(f32::NAN, 0.0), (-1.0, 0.0), (1.0, f32::INFINITY)] {
        let scene = Probe {
            depth,
            luma,
            ..Probe::default()
        };
        assert!(try_render_dual(&scene, &CpuRayonBackend, CFG).is_err());
    }
}

#[test]
fn invalid_configuration_never_reaches_the_scene() {
    let scene = Probe::default();
    for cfg in [
        RenderConfig { width: 0, ..CFG },
        RenderConfig { height: 0, ..CFG },
        RenderConfig { fps: 0, ..CFG },
        RenderConfig { samples: 0, ..CFG },
        RenderConfig {
            width: u32::MAX,
            height: u32::MAX,
            ..CFG
        },
    ] {
        assert!(try_render_dual(&scene, &CpuRayonBackend, cfg).is_err());
    }
    assert!(scene.traces.into_inner().unwrap().is_empty());
}

/// Implements only the required methods and inherits the serial kernel dispatch.
struct Serial;

impl ComputeBackend for Serial {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "serial",
            worker_threads: 1,
            ..CpuRayonBackend.capabilities()
        }
    }
    fn par_rows<T: Send, F: Fn(u32) -> T + Sync + Send>(&self, height: u32, row: F) -> Vec<T> {
        (0..height).map(row).collect()
    }
}

#[test]
fn serial_and_rayon_renders_match_bit_for_bit_across_thread_counts() {
    let cfg = RenderConfig {
        width: 32,
        height: 18,
        samples: 3,
        ..CFG
    };
    for scene in BuiltinScene::all().iter().map(BuiltinScene::build) {
        let expected = try_render_dual(scene.as_ref(), &Serial, cfg).unwrap();
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool
                .install(|| try_render_dual(scene.as_ref(), &CpuRayonBackend, cfg))
                .unwrap();
            let case = format!("{} with {threads} threads", scene.name());
            assert_eq!(actual.geometry_hash, expected.geometry_hash, "{case}");
            // The public hash quantizes depth to 0.1 mm. Compare the raw bits too.
            assert_eq!(actual.geometry.len(), expected.geometry.len(), "{case}");
            for (i, (a, b)) in actual.geometry.iter().zip(&expected.geometry).enumerate() {
                assert_eq!(a.surface_id, b.surface_id, "{case}, pixel {i}");
                assert_eq!(a.depth.to_bits(), b.depth.to_bits(), "{case}, pixel {i}");
            }
            assert!(actual.beauty.rgb == expected.beauty.rgb, "Beauty: {case}");
            assert!(actual.clay.rgb == expected.clay.rgb, "Clay: {case}");
        }
    }
}

/// Advances 40 turbulent steps and returns the raw bits of every component.
fn particle_bits(backend: &impl ComputeBackend) -> Vec<u32> {
    let wind = WindField {
        base_velocity: Vec3::new(9.5, 0.0, 2.5),
        gust_amplitude: 3.5,
        gust_frequency_hz: 0.28,
        turbulence_scale: 0.08,
    };
    // Two full blocks and a partial one.
    let mut field = ParticleField::with_capacity(700);
    for i in 0..700 {
        let i = i as f32;
        field.push(
            Vec3::new(i * 0.37, 9.0, i * -0.11),
            Vec3::Y * 0.01 * i,
            0.01,
        );
    }
    for step in 0..40 {
        let t = step as f32 / 30.0;
        let snow = |p: Vec3, v: Vec3| Vec3::NEG_Y * 9.81 + (wind.sample(p, t) - v) * 0.8;
        field.step_with(backend, 1.0 / 30.0, snow).unwrap();
    }
    [field.positions, field.velocities]
        .into_iter()
        .flat_map(|v| [v.x, v.y, v.z].concat())
        .map(f32::to_bits)
        .collect()
}

#[test]
fn serial_and_rayon_particles_match_bit_for_bit_across_thread_counts() {
    let expected = particle_bits(&Serial);
    assert_eq!(expected.len(), 4200);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| particle_bits(&CpuRayonBackend));
        assert!(actual == expected, "{threads} threads");
    }
}

#[test]
fn averaging_many_finite_highlights_does_not_overflow() {
    let scene = Probe {
        depth: 1.0,
        luma: f32::MAX,
        ..Probe::default()
    };
    let image = try_render_dual(&scene, &CpuRayonBackend, CFG).unwrap();
    assert!(image.clay.rgb.iter().all(|&byte| byte >= 254));
}
