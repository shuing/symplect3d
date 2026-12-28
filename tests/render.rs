//! Observe both shader inputs directly. RGB edge similarity cannot test this contract.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use glam::Vec3;
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::camera::Camera;
use symplect3d::field::{ParticleField, WindField};
use symplect3d::math::Ray;
use symplect3d::render::{try_render_dual, RenderConfig, Scene, SceneFrame};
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

#[derive(Default)]
struct FrameProbe {
    preparations: AtomicUsize,
    traces: AtomicUsize,
    shades: AtomicUsize,
}

struct Snapshot<'a> {
    probe: &'a FrameProbe,
    time_sec: f32,
}

impl Scene for FrameProbe {
    fn name(&self) -> &'static str {
        "frame_probe"
    }
    fn description(&self) -> &'static str {
        "One snapshot per render"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 45.0)
    }
    fn prepare_frame(&self, cfg: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        self.preparations.fetch_add(1, Ordering::Relaxed);
        if cfg.frame == 0 {
            return Err(std::io::Error::other("missing simulation frame"));
        }
        Ok(Box::new(Snapshot {
            probe: self,
            time_sec: cfg.time_sec(),
        }))
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        panic!("bypassed the prepared frame")
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        panic!("bypassed the prepared frame")
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        panic!("bypassed the prepared frame")
    }
}

impl SceneFrame for Snapshot<'_> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        self.probe.traces.fetch_add(1, Ordering::Relaxed);
        Some(Hit {
            t: self.time_sec,
            position: ray.at(self.time_sec),
            normal: Vec3::Y,
            surface_id: 1,
        })
    }
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        self.probe.shades.fetch_add(1, Ordering::Relaxed);
        assert_eq!(hit.unwrap().position, ray.at(self.time_sec));
        (Vec3::X, self.time_sec)
    }
}

#[test]
fn preparation_errors_stop_before_dispatch_and_invalid_configs_skip_preparation() {
    let scene = FrameProbe::default();
    let render = |cfg| try_render_dual(&scene, &CpuRayonBackend, cfg);
    assert!(render(RenderConfig { fps: 0, ..CFG }).is_err());
    assert_eq!(scene.preparations.load(Ordering::Relaxed), 0);
    let error = render(RenderConfig { frame: 0, ..CFG }).unwrap_err();
    assert_eq!(error.to_string(), "missing simulation frame");
    assert_eq!(scene.preparations.load(Ordering::Relaxed), 1);
    assert_eq!(scene.traces.load(Ordering::Relaxed), 0);
    assert_eq!(scene.shades.load(Ordering::Relaxed), 0);
}

#[test]
fn concurrent_renders_prepare_once_each_and_share_state_across_rows_and_samples() {
    let scene = FrameProbe::default();
    let render = |frame| {
        let cfg = RenderConfig {
            height: 21,
            frame,
            ..CFG
        };
        let out = try_render_dual(&scene as &dyn Scene, &CpuRayonBackend, cfg).unwrap();
        assert!(out
            .geometry
            .iter()
            .all(|g| g.depth.to_bits() == cfg.time_sec().to_bits()));
    };
    rayon::join(|| render(12), || render(18));
    let samples = 2 * 21 * CFG.width as usize * CFG.samples as usize;
    assert_eq!(scene.preparations.load(Ordering::Relaxed), 2);
    assert_eq!(scene.traces.load(Ordering::Relaxed), samples);
    assert_eq!(scene.shades.load(Ordering::Relaxed), samples);
}

#[test]
fn interleaved_builtin_frames_match_direct_queries_before_quantization() {
    let hit_bits = |h: Hit| {
        (
            h.surface_id,
            h.t.to_bits(),
            h.position.to_array().map(f32::to_bits),
            h.normal.to_array().map(f32::to_bits),
        )
    };
    for scene in BuiltinScene::all().iter().map(BuiltinScene::build) {
        let frames = [19, 463].map(|frame| {
            let cfg = RenderConfig {
                frame,
                width: 32,
                height: 18,
                samples: 1,
                ..CFG
            };
            let t = cfg.time_sec();
            (t, scene.camera(t), scene.prepare_frame(cfg).unwrap())
        });
        for y in 0..18 {
            let rays = |camera: &Camera| {
                std::array::from_fn::<_, 32, _>(|x| camera.ray(x as u32, y, 32, 18, (0.5, 0.5)))
            };
            let batches = frames.each_ref().map(|(_, camera, frame)| {
                let mut hits = [None; 32];
                for (rays, hits) in rays(camera).chunks(13).zip(hits.chunks_mut(13)) {
                    frame.trace_batch(rays, hits);
                }
                hits
            });
            for x in 0..32 {
                for ((t, camera, frame), batch) in frames.iter().zip(&batches) {
                    let ray = camera.ray(x, y, 32, 18, (0.5, 0.5));
                    let hit = frame.trace_primary(&ray);
                    let direct = scene.trace_primary(&ray, *t);
                    assert_eq!(hit.map(hit_bits), direct.map(hit_bits));
                    assert_eq!(batch[x as usize].map(hit_bits), direct.map(hit_bits));
                    let (rgb, luma) = frame.shade_pair(&ray, hit.as_ref());
                    let beauty = scene.shade_beauty(&ray, direct.as_ref(), *t);
                    let clay = scene.shade_clay(&ray, direct.as_ref(), *t);
                    assert_eq!(
                        rgb.to_array().map(f32::to_bits),
                        beauty.to_array().map(f32::to_bits)
                    );
                    assert_eq!(luma.to_bits(), clay.to_bits());
                    let (rgb, luma) = scene.shade_pair(&ray, direct.as_ref(), *t);
                    assert_eq!((rgb, luma.to_bits()), (beauty, clay.to_bits()));
                }
            }
        }
    }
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
    let mut shared_gust = field.clone();
    for step in 0..40 {
        let t = step as f32 / 30.0;
        let gravity = Vec3::NEG_Y * 9.81;
        let snow = |p: Vec3, v: Vec3| gravity + (wind.sample(p, t) - v) * 0.8;
        field.step_with(backend, 1.0 / 30.0, snow).unwrap();
        shared_gust.step(&wind, gravity, 0.8, 1.0 / 30.0, t);
    }
    let bits = |field: ParticleField| {
        [field.positions, field.velocities]
            .into_iter()
            .flat_map(|v| [v.x, v.y, v.z])
            .flatten()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let expected = bits(field);
    assert!(
        bits(shared_gust) == expected,
        "gust shared across particles"
    );
    expected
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
