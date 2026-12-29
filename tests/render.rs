//! Observe both shader inputs directly. RGB edge similarity cannot test this contract.
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use glam::Vec3;
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::camera::Camera;
use symplect3d::color::{beauty_to_u8, clay_to_u8};
use symplect3d::field::{ParticleField, WindField};
use symplect3d::math::{hash3, Ray};
use symplect3d::render::{
    hash_geometry, sample_offset, try_render_dual, try_render_layers, try_render_with,
    DualRenderOutput, ImageBuffer, Region, RenderConfig, RenderOptions, SampleId, Scene,
    SceneFrame,
};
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

/// The ray through the middle of the picture has no direction.
struct Blind;

impl Scene for Blind {
    fn name(&self) -> &'static str {
        "blind"
    }
    fn description(&self) -> &'static str {
        "Camera without a view direction"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera {
            position: Vec3::ZERO,
            forward: Vec3::ZERO,
            right: Vec3::X,
            up: Vec3::Y,
            tan_half_fov: 1.0,
        }
    }
    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        assert!(ray.dir.is_finite());
        None
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        Vec3::ZERO
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        0.0
    }
}

#[test]
fn one_ray_that_is_not_finite_stops_the_render_before_it_is_traced() {
    let cfg = RenderConfig {
        width: 3,
        samples: 1,
        ..CFG
    };
    let error = try_render_dual(&Blind, &CpuRayonBackend, cfg).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    // Without a pixel at the middle, all rays are finite.
    assert!(try_render_dual(&Blind, &CpuRayonBackend, RenderConfig { width: 4, ..cfg }).is_ok());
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
        assert_eq!(expected.geometry_hash, hash_geometry(&expected.geometry));
        for threads in [1, 2, 4, 8] {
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

/// Everything a frame receives for one sample.
type Received = (SampleId, [u32; 6]);

fn ray_bits(ray: &Ray) -> [u32; 6] {
    let [a, b, c] = ray.origin.to_array().map(f32::to_bits);
    let [d, e, f] = ray.dir.to_array().map(f32::to_bits);
    [a, b, c, d, e, f]
}

/// Records the samples it receives. Its hits and colors depend on their numbers.
#[derive(Default)]
struct IdProbe {
    traced: Mutex<Vec<Received>>,
    shaded: Mutex<Vec<Received>>,
}

impl IdProbe {
    fn camera_at(time: f32) -> Camera {
        Camera::look_at(Vec3::new(time, 0.0, 0.0), Vec3::Z, Vec3::Y, 45.0)
    }
}

impl Scene for IdProbe {
    fn name(&self) -> &'static str {
        "id_probe"
    }
    fn description(&self) -> &'static str {
        "records sample ids"
    }
    fn camera(&self, time: f32) -> Camera {
        Self::camera_at(time)
    }
    fn prepare_frame(&self, _: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(self))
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

impl SceneFrame for &IdProbe {
    fn trace_primary(&self, _: &Ray) -> Option<Hit> {
        panic!("dropped the sample id")
    }
    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
        assert_eq!((rays.len(), ids.len()), (hits.len(), hits.len()));
        assert!(hits.iter().all(Option::is_none));
        for ((ray, &id), hit) in rays.iter().zip(ids).zip(hits) {
            self.traced.lock().unwrap().push((id, ray_bits(ray)));
            *hit = Some(Hit {
                t: (1 + id.x + 100 * id.y + 10_000 * id.sample) as f32,
                position: ray.origin,
                normal: Vec3::Y,
                surface_id: 1,
            });
        }
    }
    fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
        panic!("dropped the sample id")
    }
    fn shade_sample(&self, ray: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        // The hit of this very sample.
        let t = 1 + id.x + 100 * id.y + 10_000 * id.sample;
        assert_eq!(hit.unwrap().t, t as f32);
        self.shaded.lock().unwrap().push((id, ray_bits(ray)));
        let v = (id.x + 3 * id.y + 7 * id.sample) as f32 / 40.0;
        (Vec3::new(v, 0.5 * v, 0.1), v)
    }
}

fn assert_same_output(a: &DualRenderOutput, b: &DualRenderOutput) {
    assert_eq!(a.geometry_hash, b.geometry_hash);
    let bits = |out: &DualRenderOutput| {
        out.geometry
            .iter()
            .map(|g| (g.surface_id, g.depth.to_bits()))
            .collect::<Vec<_>>()
    };
    assert!(bits(a) == bits(b), "geometry");
    assert!(a.beauty.rgb == b.beauty.rgb, "Beauty");
    assert!(a.clay.rgb == b.clay.rgb, "Clay");
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn each_sample_has_one_id_and_the_ray_of_its_public_offset() {
    // 90 samples in a row with 5 spp, so a pixel spans two batches.
    for samples in [1, 4, 5] {
        let cfg = RenderConfig {
            width: 18,
            height: 3,
            samples,
            ..CFG
        };
        let camera = IdProbe::camera_at(cfg.time_sec());
        let mut expected = Vec::new();
        for y in 0..cfg.height {
            for x in 0..cfg.width {
                for sample in 0..samples {
                    let offset = sample_offset(sample, samples).unwrap();
                    let ray = camera.ray(x, y, cfg.width, cfg.height, offset);
                    expected.push((SampleId { x, y, sample }, ray_bits(&ray)));
                }
            }
        }
        let mut outputs = Vec::new();
        for threads in [1, 3] {
            let probe = IdProbe::default();
            let out = pool(threads)
                .install(|| try_render_dual(&probe, &CpuRayonBackend, cfg))
                .unwrap();
            for received in [probe.traced, probe.shaded] {
                let mut received = received.into_inner().unwrap();
                received.sort_by_key(|(id, _)| (id.y, id.x, id.sample));
                assert!(received == expected, "{samples} spp, {threads} threads");
            }
            outputs.push(out);
        }
        assert_same_output(&outputs[0], &outputs[1]);
    }
}

#[test]
fn a_frame_that_only_knows_batches_still_gets_every_sample_in_them() {
    #[derive(Default)]
    struct Batched(AtomicUsize);
    impl Scene for Batched {
        fn name(&self) -> &'static str {
            "batched"
        }
        fn description(&self) -> &'static str {
            "overrides trace_batch only"
        }
        fn camera(&self, time: f32) -> Camera {
            IdProbe::camera_at(time)
        }
        fn prepare_frame(&self, _: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
            Ok(Box::new(self))
        }
        fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
            None
        }
        fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
            Vec3::ZERO
        }
        fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
            0.0
        }
    }
    impl SceneFrame for &Batched {
        fn trace_primary(&self, _: &Ray) -> Option<Hit> {
            panic!("bypassed trace_batch")
        }
        fn trace_batch(&self, rays: &[Ray], _: &mut [Option<Hit>]) {
            self.0.fetch_add(rays.len(), Ordering::Relaxed);
        }
        fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
            (Vec3::ZERO, 0.0)
        }
    }
    let scene = Batched::default();
    try_render_dual(&scene, &CpuRayonBackend, CFG).unwrap();
    assert_eq!(scene.0.load(Ordering::Relaxed), 22);
}

#[test]
fn samples_of_a_pixel_are_shaded_in_order_on_one_thread() {
    #[derive(Default)]
    struct Order(Mutex<Vec<(std::thread::ThreadId, SampleId)>>);
    impl Scene for Order {
        fn name(&self) -> &'static str {
            "order"
        }
        fn description(&self) -> &'static str {
            "records the order of shading"
        }
        fn camera(&self, time: f32) -> Camera {
            IdProbe::camera_at(time)
        }
        fn prepare_frame(&self, _: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
            Ok(Box::new(self))
        }
        fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
            None
        }
        fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
            Vec3::ZERO
        }
        fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
            0.0
        }
    }
    impl SceneFrame for &Order {
        fn trace_primary(&self, _: &Ray) -> Option<Hit> {
            None
        }
        fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
            panic!("dropped the sample id")
        }
        fn shade_sample(&self, _: &Ray, _: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
            let mut order = self.0.lock().unwrap();
            order.push((std::thread::current().id(), id));
            (Vec3::ZERO, 0.0)
        }
    }
    let scene = Order::default();
    let cfg = RenderConfig {
        width: 40,
        height: 4,
        samples: 5,
        ..CFG
    };
    pool(3)
        .install(|| try_render_dual(&scene, &CpuRayonBackend, cfg))
        .unwrap();
    let order = scene.0.into_inner().unwrap();
    for thread in order.iter().map(|&(thread, _)| thread) {
        let own: Vec<_> = order
            .iter()
            .filter(|e| e.0 == thread)
            .map(|e| e.1)
            .collect();
        for pixel in own.chunks(5) {
            let (x, y) = (pixel[0].x, pixel[0].y);
            let expected = (0..5).map(|sample| SampleId { x, y, sample });
            assert!(expected.eq(pixel.iter().copied()));
        }
    }
}

/// The pixels of `region` cut out of a full frame.
fn crop(full: &DualRenderOutput, region: Region) -> DualRenderOutput {
    let width = full.beauty.width as usize;
    let rows = region.y..region.y + region.height;
    let geometry: Vec<_> = rows
        .clone()
        .flat_map(|y| {
            let start = y as usize * width + region.x as usize;
            full.geometry[start..start + region.width as usize].to_vec()
        })
        .collect();
    let rgb = |image: &ImageBuffer| ImageBuffer {
        width: region.width,
        height: region.height,
        rgb: rows
            .clone()
            .flat_map(|y| {
                let start = (y as usize * width + region.x as usize) * 3;
                image.rgb[start..start + region.width as usize * 3].to_vec()
            })
            .collect(),
    };
    DualRenderOutput {
        beauty: rgb(&full.beauty),
        clay: rgb(&full.clay),
        geometry_hash: hash_geometry(&geometry),
        geometry,
    }
}

#[test]
fn regions_of_both_scenes_match_the_full_frame_bit_for_bit() {
    for scene in BuiltinScene::all().iter().map(BuiltinScene::build) {
        for samples in [1, 4, 5] {
            let cfg = RenderConfig {
                width: 32,
                height: 18,
                samples,
                ..CFG
            };
            let full = try_render_dual(scene.as_ref(), &CpuRayonBackend, cfg).unwrap();
            // The four corners and the middle.
            for (x, y) in [(0, 0), (23, 0), (0, 11), (23, 11), (11, 5)] {
                let region = Region {
                    x,
                    y,
                    width: 9,
                    height: 7,
                };
                let options = RenderOptions::default().region(region);
                let part = try_render_with(scene.as_ref(), &CpuRayonBackend, cfg, options).unwrap();
                assert_eq!((part.beauty.width, part.beauty.height), (9, 7));
                assert_same_output(&part, &crop(&full, region));
            }
        }
    }
}

#[test]
fn a_region_passes_the_ids_of_the_full_frame() {
    let cfg = RenderConfig {
        width: 18,
        height: 9,
        samples: 2,
        ..CFG
    };
    let region = Region {
        x: 11,
        y: 4,
        width: 7,
        height: 5,
    };
    let probe = IdProbe::default();
    let options = RenderOptions::default().region(region);
    try_render_with(&probe, &CpuRayonBackend, cfg, options).unwrap();
    let mut ids: Vec<_> = probe.shaded.into_inner().unwrap();
    ids.sort_by_key(|(id, _)| (id.y, id.x, id.sample));
    let expected = (4..9).flat_map(|y| {
        (11..18).flat_map(move |x| (0..2).map(move |sample| SampleId { x, y, sample }))
    });
    assert!(expected.eq(ids.into_iter().map(|(id, _)| id)));
}

#[test]
fn empty_and_outside_regions_are_rejected_before_preparation() {
    let scene = FrameProbe::default();
    let cfg = RenderConfig {
        width: 8,
        height: 6,
        ..CFG
    };
    let region = |x, y, width, height| Region {
        x,
        y,
        width,
        height,
    };
    for bad in [
        region(0, 0, 0, 1),
        region(0, 0, 1, 0),
        region(8, 0, 1, 1),
        region(0, 6, 1, 1),
        region(1, 0, 8, 1),
        region(0, 1, 1, 6),
        region(u32::MAX, 0, 2, 1),
        region(0, 1, 1, u32::MAX),
    ] {
        let options = RenderOptions::default().region(bad);
        let error = try_render_with(&scene, &CpuRayonBackend, cfg, options).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{bad:?}");
    }
    assert_eq!(scene.preparations.load(Ordering::Relaxed), 0);
    let options = RenderOptions::default().region(region(7, 5, 1, 1));
    try_render_with(&scene, &CpuRayonBackend, cfg, options).unwrap();
}

fn shutter(part: u32) -> RenderOptions {
    RenderOptions::default().shutter(NonZeroU32::new(part).unwrap())
}

/// Records the moments that it prepares and which of them traces and shades each sample.
#[derive(Default)]
struct Moments {
    prepared: Mutex<Vec<(u32, u32)>>,
    camera: Mutex<Vec<f32>>,
    used: Mutex<Vec<(SampleId, u32)>>,
    fail_at: Option<u32>,
}

struct Moment<'a> {
    log: &'a Moments,
    frame: u32,
}

impl Scene for Moments {
    fn name(&self) -> &'static str {
        "moments"
    }
    fn description(&self) -> &'static str {
        "records the moments of an exposure"
    }
    fn camera(&self, time: f32) -> Camera {
        self.camera.lock().unwrap().push(time);
        IdProbe::camera_at(time)
    }
    fn prepare_frame(&self, cfg: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        if self.fail_at == Some(cfg.frame) {
            return Err(std::io::Error::other("no state for this moment"));
        }
        self.prepared.lock().unwrap().push((cfg.frame, cfg.fps));
        Ok(Box::new(Moment {
            log: self,
            frame: cfg.frame,
        }))
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        None
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        Vec3::ZERO
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        0.0
    }
}

impl SceneFrame for Moment<'_> {
    fn trace_primary(&self, _: &Ray) -> Option<Hit> {
        panic!("dropped the sample id")
    }
    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
        for ((ray, id), hit) in rays.iter().zip(ids).zip(hits) {
            *hit = Some(Hit {
                t: (1 + id.x + 100 * id.y + 10_000 * id.sample) as f32,
                position: ray.origin,
                normal: Vec3::Y,
                surface_id: 1,
            });
        }
    }
    fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
        panic!("dropped the sample id")
    }
    fn shade_sample(&self, _: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        // The hit comes back to the sample that was traced.
        let t = 1 + id.x + 100 * id.y + 10_000 * id.sample;
        assert_eq!(hit.unwrap().t, t as f32);
        self.log.used.lock().unwrap().push((id, self.frame));
        (Vec3::ZERO, 0.0)
    }
}

#[test]
fn each_sample_is_traced_and_shaded_at_its_own_moment() {
    // More samples than one batch holds, too.
    for (samples, part) in [(4, 2), (5, 1), (70, 3)] {
        let cfg = RenderConfig {
            width: 7,
            height: 3,
            ..CFG
        };
        let cfg = RenderConfig { samples, ..cfg };
        let scene = Moments::default();
        try_render_with(&scene, &CpuRayonBackend, cfg, shutter(part)).unwrap();
        let prepared = scene.prepared.into_inner().unwrap();
        assert_eq!(prepared.len(), samples as usize);
        for (s, &(frame, fps)) in prepared.iter().enumerate() {
            // Sample s is s / samples into an exposure of 1 / part of a frame interval.
            let exposure = 1.0 / f64::from(cfg.fps) / f64::from(part);
            let expected = f64::from(cfg.frame) / f64::from(cfg.fps)
                + exposure * s as f64 / f64::from(samples);
            let actual = f64::from(frame) / f64::from(fps);
            assert!((actual - expected).abs() < 1e-12, "sample {s}");
        }
        assert_eq!(scene.camera.into_inner().unwrap(), [cfg.time_sec()]);
        let used = scene.used.into_inner().unwrap();
        assert_eq!(used.len(), 21 * samples as usize);
        for (id, frame) in used {
            let moment = if id.sample == 0 {
                cfg.frame
            } else {
                cfg.frame * samples * part + id.sample
            };
            assert_eq!(frame, moment, "{id:?}");
        }
    }
}

#[test]
fn shutter_numbers_beyond_u32_and_failed_moments_stop_the_render() {
    let scene = Moments::default();
    for (frame, fps, samples, part) in [
        (u32::MAX, 30, 1, 2),
        (1 << 28, 30, 16, 1),
        (0, u32::MAX, 2, 1),
        (0, 30, 1 << 24, 256),
    ] {
        let cfg = RenderConfig {
            frame,
            fps,
            samples,
            ..CFG
        };
        let error = try_render_with(&scene, &CpuRayonBackend, cfg, shutter(part)).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{cfg:?}");
    }
    assert!(scene.prepared.into_inner().unwrap().is_empty());
    // The largest numbers that fit: the last sample is frame u32::MAX.
    let cfg = RenderConfig {
        frame: (1 << 30) - 1,
        fps: 1,
        samples: 4,
        ..CFG
    };
    try_render_with(&Moments::default(), &CpuRayonBackend, cfg, shutter(1)).unwrap();

    let scene = Moments {
        fail_at: Some(CFG.frame * 4 + 3),
        ..Moments::default()
    };
    let cfg = RenderConfig { samples: 4, ..CFG };
    let error = try_render_with(&scene, &CpuRayonBackend, cfg, shutter(1)).unwrap_err();
    assert_eq!(error.to_string(), "no state for this moment");
    assert!(scene.used.into_inner().unwrap().is_empty());
}

/// 40 discs of 5 cm that fly past a still camera at 5 to 10 m/s.
#[derive(Clone, Copy)]
struct Discs;

impl Discs {
    fn hit(ray: &Ray, time: f32) -> Option<Hit> {
        (0..40)
            .filter_map(|i| {
                let r = |k| hash3(i, k, 1);
                let angle = Vec3::new(r(0) - 0.5, r(1) - 0.5, 0.0).normalize();
                let velocity = angle * (5.0 + 5.0 * r(2));
                let start = Vec3::new(1.4 * r(3) - 0.7, 0.8 * r(4) - 0.4, 1.0 + 0.002 * i as f32);
                // The discs pass their start at 0.4 s, the time of the frame.
                let center = start + velocity * (time - 0.4);
                let t = (center.z - ray.origin.z) / ray.dir.z;
                (ray.at(t).distance(center) < 0.025).then(|| Hit {
                    t,
                    position: ray.at(t),
                    normal: Vec3::NEG_Z,
                    surface_id: 1 + i as u16,
                })
            })
            .min_by(|a, b| a.t.total_cmp(&b.t))
    }
}

impl Scene for Discs {
    fn name(&self) -> &'static str {
        "discs"
    }
    fn description(&self) -> &'static str {
        "flying discs"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 45.0)
    }
    fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
        Self::hit(ray, time)
    }
    fn shade_beauty(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> Vec3 {
        hit.map_or(Vec3::splat(0.02), |h| {
            Vec3::new(1.0, hash3(i32::from(h.surface_id), 0, 2), 0.2)
        })
    }
    fn shade_clay(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        hit.map_or(0.02, |_| 1.0)
    }
}

/// [Discs] with a time of its own for every ray, without the engine's shutter.
struct TimePerRay(fn(SampleId) -> f32);

impl Scene for TimePerRay {
    fn name(&self) -> &'static str {
        "time_per_ray"
    }
    fn description(&self) -> &'static str {
        "flying discs at a chosen time per ray"
    }
    fn camera(&self, time: f32) -> Camera {
        Discs.camera(time)
    }
    fn prepare_frame(&self, _: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(self))
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        None
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        Vec3::ZERO
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        0.0
    }
}

impl SceneFrame for &TimePerRay {
    fn trace_primary(&self, _: &Ray) -> Option<Hit> {
        panic!("dropped the sample id")
    }
    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
        for ((ray, &id), hit) in rays.iter().zip(ids).zip(hits) {
            // Frame 12 at 30 fps, open for half of 1/30 s.
            *hit = Discs::hit(ray, 0.4 + (self.0)(id) / 60.0);
        }
    }
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        Discs.shade_pair(ray, hit, 0.0)
    }
}

const DISCS: RenderConfig = RenderConfig {
    width: 96,
    height: 54,
    frame: 12,
    fps: 30,
    samples: 4,
};

#[test]
fn a_moment_per_sample_is_closer_to_the_exposure_than_no_blur_or_random_times() {
    let render = |scene: &dyn Scene, cfg, options| {
        try_render_with(scene, &CpuRayonBackend, cfg, options).unwrap()
    };
    // 64 evenly spaced moments, in an order that differs from pixel to pixel.
    let reference = TimePerRay(|id| {
        let step = (37 * id.sample + 17 * id.x + 5 * id.y) % 64;
        (step as f32 + 0.5) / 64.0
    });
    let reference = render(
        &reference,
        RenderConfig {
            samples: 64,
            ..DISCS
        },
        RenderOptions::default(),
    );
    let error = |out: DualRenderOutput| {
        let squares = out.beauty.rgb.iter().zip(&reference.beauty.rgb);
        let sum: f64 = squares
            .map(|(&a, &b)| f64::from(a) - f64::from(b))
            .map(|d| d * d)
            .sum();
        (sum / reference.beauty.rgb.len() as f64).sqrt()
    };
    let sharp = error(render(&Discs, DISCS, RenderOptions::default()));
    let random = TimePerRay(|id| hash3(id.x as i32, id.y as i32, id.sample as i32));
    let random = error(render(&random, DISCS, RenderOptions::default()));
    let moments = error(render(&Discs, DISCS, shutter(2)));
    println!("RMS error: no blur {sharp:.2}, random times {random:.2}, moments {moments:.2}");
    assert!(moments < random && moments < sharp);
}

#[test]
fn shutter_keeps_the_geometry_hash_and_one_sample_keeps_every_bit() {
    let scenes = BuiltinScene::all().iter().map(BuiltinScene::build);
    for scene in scenes.chain([Box::new(Discs) as Box<dyn Scene>]) {
        for samples in [1, 4, 5] {
            let cfg = RenderConfig {
                width: 32,
                height: 18,
                samples,
                ..DISCS
            };
            let sharp = try_render_dual(scene.as_ref(), &CpuRayonBackend, cfg).unwrap();
            let blurred =
                try_render_with(scene.as_ref(), &CpuRayonBackend, cfg, shutter(1)).unwrap();
            assert_eq!(blurred.geometry_hash, sharp.geometry_hash);
            if samples == 1 {
                assert_same_output(&blurred, &sharp);
            }
        }
    }
    // Sample 0 keeps the exact time even where frame * k is no longer exact in f32.
    let cfg = RenderConfig {
        frame: 10_000_001,
        samples: 3,
        ..DISCS
    };
    let sharp = try_render_dual(&Discs, &CpuRayonBackend, cfg).unwrap();
    let blurred = try_render_with(&Discs, &CpuRayonBackend, cfg, shutter(1)).unwrap();
    assert_eq!(blurred.geometry_hash, sharp.geometry_hash);
}

#[test]
fn blur_does_not_depend_on_threads_and_crops_like_a_sharp_frame() {
    let region = Region {
        x: 31,
        y: 17,
        width: 40,
        height: 30,
    };
    let render = |threads, options| {
        pool(threads)
            .install(|| try_render_with(&Discs, &CpuRayonBackend, DISCS, options))
            .unwrap()
    };
    let one = render(1, shutter(2));
    assert_same_output(&render(3, shutter(2)), &one);
    let sharp = render(1, RenderOptions::default());
    assert!(one.beauty.rgb != sharp.beauty.rgb);
    assert_same_output(&render(3, shutter(2).region(region)), &crop(&one, region));
}

/// Hits and colors depend on the moment of each sample.
#[derive(Default)]
struct Timed {
    /// The render and shutter part whose moments one frame reproduces, without the engine's
    /// shutter.
    emulate: Option<(RenderConfig, u32)>,
    batches: Mutex<Vec<Vec<SampleId>>>,
    /// The calls to shade a sample and what lies behind it.
    shaded: Mutex<Vec<(std::thread::ThreadId, SampleId, bool)>>,
}

struct TimedFrame<'a> {
    scene: &'a Timed,
    time: f32,
}

impl TimedFrame<'_> {
    fn time_of(&self, id: SampleId) -> f32 {
        match self.scene.emulate {
            Some((cfg, part)) if id.sample > 0 => {
                let k = cfg.samples * part;
                (cfg.frame * k + id.sample) as f32 / (cfg.fps * k) as f32
            }
            _ => self.time,
        }
    }

    fn log(&self, id: SampleId, behind: bool) {
        let thread = std::thread::current().id();
        self.scene.shaded.lock().unwrap().push((thread, id, behind));
    }
}

impl Scene for Timed {
    fn name(&self) -> &'static str {
        "timed"
    }
    fn description(&self) -> &'static str {
        "flying discs whose colors change with time"
    }
    fn camera(&self, time: f32) -> Camera {
        Discs.camera(time)
    }
    fn prepare_frame(&self, cfg: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(TimedFrame {
            scene: self,
            time: cfg.time_sec(),
        }))
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        None
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        Vec3::ZERO
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        0.0
    }
}

impl SceneFrame for TimedFrame<'_> {
    fn trace_primary(&self, _: &Ray) -> Option<Hit> {
        panic!("dropped the sample id")
    }
    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
        assert!(hits.iter().all(Option::is_none));
        self.scene.batches.lock().unwrap().push(ids.to_vec());
        for ((ray, &id), hit) in rays.iter().zip(ids).zip(hits) {
            *hit = Discs::hit(ray, self.time_of(id));
        }
    }
    fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
        panic!("dropped the sample id")
    }
    fn shade_sample(&self, ray: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        self.log(id, false);
        let depth = hit.map_or(0.0, |h| h.t);
        let v = self.time_of(id) + 0.1 * depth + ray.dir.x.abs();
        (Vec3::new(v, v * v, 0.1), v)
    }
    fn shade_clay_behind(&self, ray: &Ray, _: &Hit, id: SampleId) -> Option<f32> {
        self.log(id, true);
        (id.sample % 3 != 1).then(|| self.time_of(id) + ray.dir.y.abs())
    }
}

/// Wider than a batch, from a column that is not a multiple of one.
const WIDE: Region = Region {
    x: 9,
    y: 20,
    width: 150,
    height: 3,
};

#[test]
fn a_shutter_keeps_every_bit_of_moments_traced_one_sample_after_another() {
    // Below, at and above the length of a batch.
    for samples in [2, 5, 64, 70] {
        let cfg = RenderConfig {
            width: 170,
            height: 90,
            samples,
            ..DISCS
        };
        let options = RenderOptions::default().region(WIDE).clay_behind();
        let render = |scene: &Timed, threads, options| {
            pool(threads)
                .install(|| try_render_layers(scene, &CpuRayonBackend, cfg, options))
                .unwrap()
        };
        let one_frame = Timed {
            emulate: Some((cfg, 2)),
            ..Timed::default()
        };
        let expected = render(&one_frame, 1, options);
        let behind = |layers: &symplect3d::render::RenderLayers| {
            layers.clay_behind.as_ref().unwrap().rgb.clone()
        };
        assert!(expected.pair.geometry.iter().any(|g| g.surface_id > 0));
        for threads in [1, 3] {
            let part = NonZeroU32::new(2).unwrap();
            let blurred = render(&Timed::default(), threads, options.shutter(part));
            assert_same_output(&blurred.pair, &expected.pair);
            assert!(behind(&blurred) == behind(&expected), "{samples} spp");
        }
    }
}

#[test]
fn a_shutter_batches_one_sample_of_neighboring_pixels() {
    let mut behind_calls = 0;
    for (samples, width) in [(5, 150), (70, 150), (16, 7), (3, 64)] {
        let cfg = RenderConfig {
            width: 170,
            height: 90,
            samples,
            ..DISCS
        };
        let region = Region { width, ..WIDE };
        let scene = Timed::default();
        pool(3)
            .install(|| {
                let options = shutter(2).region(region).clay_behind();
                try_render_layers(&scene, &CpuRayonBackend, cfg, options)
            })
            .unwrap();
        let mut traced = 0;
        for batch in scene.batches.into_inner().unwrap() {
            let first = batch[0];
            assert_eq!((first.x - region.x) % 64, 0, "{first:?}");
            assert_eq!(
                batch.len() as u32,
                (region.x + width - first.x).min(64),
                "{first:?}"
            );
            for (x, id) in (first.x..).zip(&batch) {
                assert_eq!(*id, SampleId { x, ..first });
            }
            traced += batch.len();
        }
        assert_eq!(traced as u32, width * region.height * samples);

        // Each pixel gets its samples in order on one thread, and what lies behind a sample
        // right after it.
        let shaded = scene.shaded.into_inner().unwrap();
        let mut next = std::collections::HashMap::new();
        let mut last = std::collections::HashMap::new();
        for (thread, id, behind) in shaded {
            if behind {
                assert_eq!(last.get(&thread), Some(&(id, false)));
                behind_calls += 1;
            } else {
                let (owner, sample) = next.entry((id.x, id.y)).or_insert((thread, 0));
                assert_eq!((*owner, *sample), (thread, id.sample), "{id:?}");
                *sample += 1;
            }
            last.insert(thread, (id, behind));
        }
        assert_eq!(next.len() as u32, width * region.height);
        assert!(next.values().all(|&(_, count)| count == samples));
    }
    // The narrow region misses the discs.
    assert!(behind_calls > 0);
}

/// A clear pane on one side of the view, an opaque wall on the other and open sky above.
#[derive(Default)]
struct Pane {
    traces: AtomicUsize,
    behind_calls: AtomicUsize,
    /// Returned behind the pane instead of the value of the moment.
    fixed: Option<f32>,
}

struct PaneFrame<'a> {
    pane: &'a Pane,
    time: f32,
}

const CLEAR: u16 = 1;
const OPAQUE: u16 = 2;
const PANE_CLAY: f32 = 0.25;
const SKY_CLAY: f32 = 0.5;

fn pane_surface(dir: Vec3) -> Option<u16> {
    (dir.y < 0.1).then_some(if dir.x > 0.0 { CLEAR } else { OPAQUE })
}

/// The Clay of one sample in the third image, stated apart from the renderer.
fn pane_behind(surface: Option<u16>, sample: u32, time: f32) -> f32 {
    match surface {
        // Every other sample sees something behind the pane.
        Some(CLEAR) if sample % 2 == 0 => 8.0 * time,
        Some(_) => PANE_CLAY,
        None => SKY_CLAY,
    }
}

impl Scene for Pane {
    fn name(&self) -> &'static str {
        "pane"
    }
    fn description(&self) -> &'static str {
        "clear and opaque surfaces side by side"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 45.0)
    }
    fn prepare_frame(&self, cfg: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(PaneFrame {
            pane: self,
            time: cfg.time_sec(),
        }))
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        unreachable!()
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        unreachable!()
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        unreachable!()
    }
}

impl SceneFrame for PaneFrame<'_> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        self.pane.traces.fetch_add(1, Ordering::Relaxed);
        pane_surface(ray.dir).map(|surface_id| Hit {
            t: 2.0,
            position: ray.at(2.0),
            normal: Vec3::NEG_Z,
            surface_id,
        })
    }

    fn shade_pair(&self, _: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        (Vec3::splat(0.3), hit.map_or(SKY_CLAY, |_| PANE_CLAY))
    }

    fn shade_clay_behind(&self, _: &Ray, hit: &Hit, id: SampleId) -> Option<f32> {
        self.pane.behind_calls.fetch_add(1, Ordering::Relaxed);
        let value = self.pane.fixed.unwrap_or(8.0 * self.time);
        (hit.surface_id == CLEAR && id.sample % 2 == 0).then_some(value)
    }
}

const PANE_CFG: RenderConfig = RenderConfig {
    width: 24,
    height: 16,
    frame: 3,
    fps: 24,
    samples: 5,
};

fn behind() -> RenderOptions {
    RenderOptions::default().clay_behind()
}

/// The third image of [Pane], from its rule and the public sample positions, with the
/// number of samples that hit.
fn expected_behind(cfg: RenderConfig, time: impl Fn(u32) -> f32) -> (Vec<u8>, usize) {
    let cam = Pane::default().camera(0.0);
    let (mut rgb, mut hits) = (Vec::new(), 0);
    for py in 0..cfg.height {
        for px in 0..cfg.width {
            let mut sum = 0.0f64;
            for s in 0..cfg.samples {
                let offset = sample_offset(s, cfg.samples).unwrap();
                let surface = pane_surface(cam.ray(px, py, cfg.width, cfg.height, offset).dir);
                hits += usize::from(surface.is_some());
                sum += f64::from(pane_behind(surface, s, time(s)));
            }
            let mean = (sum / f64::from(cfg.samples)) as f32;
            rgb.extend(clay_to_u8(mean, px, py, cfg.frame));
        }
    }
    (rgb, hits)
}

#[test]
fn clay_behind_replaces_only_the_samples_that_return_a_value() {
    let plain = try_render_dual(&Pane::default(), &CpuRayonBackend, PANE_CFG).unwrap();
    let pane = Pane::default();
    let layers = try_render_layers(&pane, &CpuRayonBackend, PANE_CFG, behind()).unwrap();
    let (expected, hits) = expected_behind(PANE_CFG, |_| PANE_CFG.time_sec());
    let image = layers.clay_behind.expect("the pane is in view");
    assert_eq!((image.width, image.height), (24, 16));
    assert_eq!(image.rgb, expected);
    assert!(image.rgb.chunks_exact(3).all(|p| p == [p[0]; 3]));
    assert_ne!(image.rgb, plain.clay.rgb);
    assert_same_output(&layers.pair, &plain);
    // One trace per sample, misses included, and one call for each sample with a hit.
    let samples = 24 * 16 * 5;
    assert!(hits > 0 && hits < samples);
    assert_eq!(pane.traces.into_inner(), samples);
    assert_eq!(pane.behind_calls.into_inner(), hits);
}

#[test]
fn clay_behind_is_computed_only_on_request() {
    let pane = Pane::default();
    let layers =
        try_render_layers(&pane, &CpuRayonBackend, PANE_CFG, RenderOptions::default()).unwrap();
    assert!(layers.clay_behind.is_none());
    try_render_dual(&pane, &CpuRayonBackend, PANE_CFG).unwrap();
    assert_eq!(pane.behind_calls.load(Ordering::Relaxed), 0);

    let traces = pane.traces.load(Ordering::Relaxed);
    let error = try_render_with(&pane, &CpuRayonBackend, PANE_CFG, behind()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    assert_eq!(pane.traces.load(Ordering::Relaxed), traces);
}

#[test]
fn a_scene_without_clay_behind_keeps_every_bit_and_gets_no_third_image() {
    let cfg = RenderConfig {
        width: 64,
        height: 36,
        frame: 0,
        fps: 30,
        samples: 4,
    };
    for id in BuiltinScene::all() {
        let scene = id.build();
        let plain = try_render_dual(scene.as_ref(), &CpuRayonBackend, cfg).unwrap();
        let layers = try_render_layers(scene.as_ref(), &CpuRayonBackend, cfg, behind()).unwrap();
        assert!(layers.clay_behind.is_none());
        assert_same_output(&layers.pair, &plain);
    }
}

#[test]
fn regions_of_clay_behind_match_the_full_frame() {
    let render =
        |options| try_render_layers(&Pane::default(), &CpuRayonBackend, PANE_CFG, options).unwrap();
    let full = render(behind());
    let full_behind = full.clay_behind.clone().unwrap();
    let crop_of = |image: &ImageBuffer, r: Region| -> Vec<u8> {
        (r.y..r.y + r.height)
            .flat_map(|y| {
                let start = ((y * image.width + r.x) * 3) as usize;
                image.rgb[start..start + r.width as usize * 3].to_vec()
            })
            .collect()
    };
    let region = |x, y, width, height| Region {
        x,
        y,
        width,
        height,
    };
    let mut without = 0;
    // Across the edge of the pane, then each half alone.
    for r in [
        region(5, 3, 13, 9),
        region(0, 0, 12, 16),
        region(12, 0, 12, 16),
    ] {
        let part = render(behind().region(r));
        assert_same_output(&part.pair, &crop(&full.pair, r));
        // Without a transparent sample, the Clay of the region stands for the image.
        without += usize::from(part.clay_behind.is_none());
        let image = part.clay_behind.as_ref().unwrap_or(&part.pair.clay);
        assert_eq!(image.rgb, crop_of(&full_behind, r), "{r:?}");
    }
    assert_eq!(without, 1);
}

#[test]
fn long_rows_match_the_functions_for_single_pixels() {
    // Longer than the 64 pixels that are converted together, with a rest at the end.
    let cfg = RenderConfig {
        width: 203,
        height: 5,
        ..PANE_CFG
    };
    let render =
        |options| try_render_layers(&Pane::default(), &CpuRayonBackend, cfg, options).unwrap();
    let full = render(behind());
    let (expected, _) = expected_behind(cfg, |_| cfg.time_sec());
    assert_eq!(full.clay_behind.as_ref().unwrap().rgb, expected);
    let pixels = (0..cfg.height).flat_map(|y| (0..cfg.width).map(move |x| (x, y)));
    let expected: Vec<u8> = pixels
        .flat_map(|(x, y)| beauty_to_u8(Vec3::splat(0.3), x, y, cfg.frame))
        .collect();
    assert_eq!(full.pair.beauty.rgb, expected);

    let region = Region {
        x: 37,
        y: 1,
        width: 150,
        height: 3,
    };
    let part = render(behind().region(region));
    assert_same_output(&part.pair, &crop(&full.pair, region));
    let behind = DualRenderOutput {
        clay: full.clay_behind.unwrap(),
        ..full.pair
    };
    assert_eq!(
        part.clay_behind.unwrap().rgb,
        crop(&behind, region).clay.rgb
    );
}

#[test]
fn clay_behind_does_not_depend_on_threads() {
    let render = |threads| {
        pool(threads).install(|| {
            try_render_layers(&Pane::default(), &CpuRayonBackend, PANE_CFG, behind()).unwrap()
        })
    };
    let one = render(1);
    let serial = try_render_layers(&Pane::default(), &Serial, PANE_CFG, behind()).unwrap();
    for other in [render(4), serial] {
        assert_same_output(&one.pair, &other.pair);
        assert_eq!(
            one.clay_behind.as_ref().unwrap().rgb,
            other.clay_behind.unwrap().rgb
        );
    }
}

#[test]
fn each_sample_sees_behind_the_surface_at_its_own_moment() {
    let cfg = PANE_CFG;
    let options = behind().shutter(NonZeroU32::MIN);
    let layers = try_render_layers(&Pane::default(), &CpuRayonBackend, cfg, options).unwrap();
    let k = cfg.samples;
    let (expected, _) = expected_behind(cfg, |s| (cfg.frame * k + s) as f32 / (cfg.fps * k) as f32);
    assert_eq!(layers.clay_behind.unwrap().rgb, expected);
}

#[test]
fn a_non_finite_value_behind_stops_the_render() {
    for bad in [f32::NAN, f32::INFINITY] {
        let pane = Pane {
            fixed: Some(bad),
            ..Pane::default()
        };
        let error = try_render_layers(&pane, &CpuRayonBackend, PANE_CFG, behind()).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }
}
