//! Adaptive sampling, the Sobol pattern, ray cones and the denoiser in rendered pictures.
//!
//! The tests with `#[ignore]` measure speed and quality and write pictures below `out/`:
//!
//! ```bash
//! cargo test --release --test adaptive_denoise -- --ignored --nocapture --test-threads 1
//! ```
// The scenes and the measurements below only need results that repeat on one machine.
#![allow(clippy::disallowed_methods)]

use std::collections::HashMap;
use std::io::{self, ErrorKind};
use std::num::NonZeroU32;
use std::sync::Mutex;
use std::time::Instant;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::{Camera, Lens};
use symplect3d::denoise::{denoise, DenoiseConfig};
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::hdr::HdrImage;
use symplect3d::math::{fbm2, Ray};
use symplect3d::post::BloomConfig;
use symplect3d::render::{
    hash_geometry, try_render_dual, try_render_layers, try_render_with, ImageBuffer, Region,
    RenderConfig, RenderLayers, RenderOptions, SampleId, Scene, SceneFrame,
};
use symplect3d::sampling::{fbm2_filtered, AdaptiveSampling, SamplePattern, Sampler};
use symplect3d::scenes::{SnowShoreMacroScene, SunsetPoleCloudsScene};
use symplect3d::sdf::Hit;

const CFG: RenderConfig = RenderConfig {
    width: 150,
    height: 60,
    frame: 5,
    fps: 24,
    samples: 16,
};

const ADAPTIVE: AdaptiveSampling = AdaptiveSampling {
    min_samples: 4,
    threshold: 0.05,
    step: 3,
};

/// A ball that moves over a tiled floor before a wall, in fog, under a wide sun. The place on
/// the sun, the point in the fog and the direction to the sky are random, one of each per
/// sample. With `quiet`, the light has no noise. With `lamp`, a small lamp lights the fog, which
/// one point per sample finds rarely.
#[derive(Clone, Copy, Default)]
struct Foggy {
    quiet: bool,
    lamp: bool,
}

const SUN: Vec3 = Vec3::new(0.48, 0.64, 0.6);

fn ball(time: f32) -> (Vec3, f32) {
    (Vec3::new(-0.6 + 2.0 * time, 0.7, -0.4), 0.7)
}

fn meets_ball(ray: &Ray, (center, radius): (Vec3, f32)) -> Option<f32> {
    let to = center - ray.origin;
    let along = to.dot(ray.dir);
    let half = radius * radius - (to - ray.dir * along).length_squared();
    let t = along - half.max(0.0).sqrt();
    (half > 0.0 && t > 1e-3).then_some(t)
}

fn tiles(hit: &Hit) -> Vec3 {
    let p = hit.position;
    match hit.surface_id {
        1 => {
            let dark = ((p.x * 2.5).floor() + (p.z * 2.5).floor()).rem_euclid(2.0) == 0.0;
            let grain = 0.7 + 0.6 * fbm2(Vec2::new(p.x, p.z) * 9.0, 3);
            grain
                * if dark {
                    Vec3::new(0.12, 0.2, 0.3)
                } else {
                    Vec3::new(0.7, 0.6, 0.5)
                }
        }
        2 => Vec3::new(0.75, 0.18, 0.1),
        _ => {
            let stripe = (p.x * 4.0).rem_euclid(1.0) < 0.15;
            if stripe {
                Vec3::new(0.1, 0.35, 0.2)
            } else {
                Vec3::splat(0.55)
            }
        }
    }
}

struct FoggyFrame {
    quiet: bool,
    lamp: bool,
    time: f32,
    sampler: Sampler,
}

impl SceneFrame for FoggyFrame {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        let mut best: Option<(f32, Vec3, u16)> = None;
        let mut add = |t: f32, normal: Vec3, id: u16| {
            if t > 0.0 && best.is_none_or(|b| t < b.0) {
                best = Some((t, normal, id));
            }
        };
        add(-ray.origin.y / ray.dir.y, Vec3::Y, 1);
        let t = (-3.0 - ray.origin.z) / ray.dir.z;
        if (ray.origin + ray.dir * t).y < 2.2 {
            add(t, Vec3::Z, 3);
        }
        let ball = ball(self.time);
        if let Some(t) = meets_ball(ray, ball) {
            add(t, (ray.origin + ray.dir * t - ball.0) / ball.1, 2);
        }
        best.map(|(t, normal, surface_id)| Hit {
            t,
            position: ray.origin + ray.dir * t,
            normal,
            surface_id,
        })
    }

    fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
        unreachable!("the light needs the sample")
    }

    fn shade_sample(&self, ray: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        let random = |dim| match self.quiet {
            true => 0.5,
            false => self.sampler.sample_nd(id, 0, dim),
        };
        let free = |from: Vec3, dir: Vec3| {
            meets_ball(&Ray::new(from, dir.normalize()), ball(self.time)).is_none()
        };
        let on_sun = Vec3::new(random(Sampler::LIGHT), random(Sampler::LIGHT + 1), 0.5) - 0.5;
        let sun = (SUN + on_sun * 0.35).normalize();
        let (mut rgb, mut clay) = (Vec3::new(0.35, 0.5, 0.8), 0.6);
        let depth = hit.map_or(12.0, |h| h.t);
        if let Some(h) = hit {
            let start = h.position + h.normal * 1e-3;
            let direct = h.normal.dot(sun).max(0.0) * f32::from(free(start, sun));
            let around = Vec3::new(
                random(Sampler::BOUNCE) - 0.5,
                random(Sampler::BOUNCE + 1) - 0.5,
                random(Sampler::BOUNCE + 2) - 0.5,
            );
            let sky = f32::from(free(start, h.normal + around * 1.6));
            let light = Vec3::new(1.5, 1.35, 1.1) * direct + Vec3::new(0.2, 0.27, 0.4) * sky;
            rgb = tiles(h) * light;
            clay = 0.1 + 0.55 * direct + 0.25 * sky;
        }
        // One point in the fog, with the density of the light that gets lost on the way.
        let thin = (-0.12 * depth).exp();
        let at = -(1.0 - random(Sampler::VOLUME) * (1.0 - thin)).ln() / 0.12;
        let point = ray.origin + ray.dir * at;
        let lit = f32::from(free(point, sun));
        let mut glow = Vec3::new(0.75, 0.68, 0.55) * lit + Vec3::new(0.08, 0.1, 0.14);
        if self.lamp {
            let near = (point - Vec3::new(1.3, 1.5, 0.6)).length_squared();
            glow = glow * 0.3 + Vec3::new(1.0, 0.7, 0.35) * 0.5 / (near + 0.05);
        }
        (rgb * thin + glow * (1.0 - thin), clay)
    }

    fn albedo(&self, _: &Ray, hit: &Hit, _: SampleId) -> Option<Vec3> {
        Some(tiles(hit))
    }
}

impl Scene for Foggy {
    fn name(&self) -> &'static str {
        "foggy"
    }
    fn description(&self) -> &'static str {
        "a ball in fog"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(
            Vec3::new(0.4, 1.5, 4.0),
            Vec3::new(0.0, 0.8, 0.0),
            Vec3::Y,
            42.0,
        )
    }
    fn prepare_frame(&self, cfg: RenderConfig) -> io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(FoggyFrame {
            quiet: self.quiet,
            lamp: self.lamp,
            time: cfg.time_sec(),
            sampler: Sampler::new(cfg.samples),
        }))
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        unreachable!("prepare_frame replaces it")
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        unreachable!("prepare_frame replaces it")
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        unreachable!("prepare_frame replaces it")
    }
}

const FOGGY: Foggy = Foggy {
    quiet: false,
    lamp: false,
};

fn layers(scene: &dyn Scene, cfg: RenderConfig, options: RenderOptions) -> RenderLayers {
    try_render_layers(scene, &CpuRayonBackend, cfg, options).unwrap()
}

/// Adaptive sampling, the Sobol pattern and the denoiser, with all buffers.
fn everything() -> RenderOptions {
    RenderOptions::default()
        .adaptive(ADAPTIVE)
        .pattern(SamplePattern::Sobol)
        .denoise(DenoiseConfig::default())
        .hdr()
        .aovs()
}

/// All buffers of a render as bits, by name.
fn buffers(out: &RenderLayers) -> Vec<(&'static str, Vec<u32>, usize)> {
    let bytes = |image: &ImageBuffer| image.rgb.iter().map(|&b| b.into()).collect();
    let colors = |v: &[Vec3]| {
        let all = v.iter().flat_map(|c| c.to_array());
        all.map(f32::to_bits).collect()
    };
    let floats = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect();
    let geometry = &out.pair.geometry;
    let mut all = vec![
        ("beauty", bytes(&out.pair.beauty), 3),
        ("clay", bytes(&out.pair.clay), 3),
        (
            "surface",
            geometry.iter().map(|g| g.surface_id.into()).collect(),
            1,
        ),
        (
            "distance",
            geometry.iter().map(|g| g.depth.to_bits()).collect(),
            1,
        ),
    ];
    if let (Some(beauty), Some(clay)) = (&out.beauty_hdr, &out.clay_hdr) {
        all.push(("beauty_hdr", colors(&beauty.rgb), 3));
        all.push(("clay_hdr", colors(&clay.rgb), 3));
    }
    if let Some(aovs) = &out.aovs {
        all.push(("albedo", colors(&aovs.albedo), 3));
        all.push(("normal", colors(&aovs.normal), 3));
        all.push(("depth", floats(&aovs.depth), 1));
        all.push(("variance", floats(&aovs.variance), 1));
        all.push(("clay_variance", floats(&aovs.clay_variance), 1));
    }
    if let Some(behind) = &out.clay_behind {
        all.push(("clay_behind", bytes(behind), 3));
    }
    if let Some(counts) = &out.sample_counts {
        all.push(("counts", counts.clone(), 1));
    }
    all
}

fn assert_same(a: &RenderLayers, b: &RenderLayers, case: &str) {
    assert_eq!(a.pair.geometry_hash, b.pair.geometry_hash, "{case}");
    let (a, b) = (buffers(a), buffers(b));
    assert_eq!(a.len(), b.len(), "{case}");
    for (a, b) in a.iter().zip(&b) {
        assert!(a == b, "{case}: {} differs", a.0);
    }
}

fn cut(values: &[u32], width: u32, r: Region, channels: usize) -> Vec<u32> {
    let rows = values.chunks_exact(width as usize * channels);
    let rows = rows.skip(r.y as usize).take(r.height as usize);
    let columns = r.x as usize * channels..(r.x + r.width) as usize * channels;
    rows.flat_map(|row| &row[columns.clone()])
        .copied()
        .collect()
}

fn in_pool<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
    pool.build().unwrap().install(f)
}

/// Option sets that take different paths through the renderer.
fn cases() -> Vec<(&'static str, RenderOptions)> {
    let plain = RenderOptions::default().hdr().aovs();
    let lens = Lens::from_f_stop(60.0, 1.2).focused_at(4.0);
    vec![
        ("sobol", plain.pattern(SamplePattern::Sobol)),
        ("adaptive", plain.adaptive(ADAPTIVE)),
        ("denoise", plain.denoise(DenoiseConfig::default())),
        ("everything", everything()),
        (
            "everything with a lens, a shutter and bloom",
            everything()
                .lens(lens)
                .lens_every_sample()
                .shutter(NonZeroU32::MIN)
                .moving_camera()
                .bloom(BloomConfig {
                    levels: 3,
                    ..BloomConfig::default()
                })
                .clay_behind(),
        ),
    ]
}

#[test]
fn the_bits_do_not_depend_on_the_number_of_threads() {
    for (name, options) in cases() {
        let one = in_pool(1, || layers(&FOGGY, CFG, options));
        for threads in [4, 11] {
            let many = in_pool(threads, || layers(&FOGGY, CFG, options));
            assert_same(&one, &many, &format!("{name}, {threads} threads"));
        }
    }
}

#[test]
fn a_region_has_the_bits_of_the_whole_frame() {
    let regions = [
        (0, 0, 1, 1),
        (149, 59, 1, 1),
        (37, 11, 70, 20),
        (3, 0, 147, 5),
        (70, 30, 9, 30),
    ];
    for (name, options) in cases() {
        let whole = buffers(&layers(&FOGGY, CFG, options));
        for (x, y, width, height) in regions {
            let region = Region {
                x,
                y,
                width,
                height,
            };
            let part = layers(&FOGGY, CFG, options.region(region));
            assert_eq!(part.pair.geometry_hash, hash_geometry(&part.pair.geometry));
            for (whole, part) in whole.iter().zip(buffers(&part)) {
                let mut want = cut(&whole.1, CFG.width, region, whole.2);
                // Empty without any surface in the picture.
                if whole.0 == "albedo" && part.1.is_empty() {
                    assert!(want.iter().all(|&bits| bits == 0));
                    want.clear();
                }
                assert!(want == part.1, "{name}: {} of {region:?}", whole.0);
            }
        }
    }
}

#[test]
fn the_first_sample_keeps_its_geometry_and_clay_stays_grey() {
    let one = RenderConfig { samples: 1, ..CFG };
    for scene in [&FOGGY as &dyn Scene, &SunsetPoleCloudsScene::new()] {
        for samples in [2, 4, 16] {
            let cfg = RenderConfig { samples, ..CFG };
            let plain = try_render_dual(scene, &CpuRayonBackend, cfg).unwrap();
            let adaptive = AdaptiveSampling {
                min_samples: 2,
                ..ADAPTIVE
            };
            let out = layers(scene, cfg, everything().adaptive(adaptive));
            assert_eq!(out.pair.geometry_hash, plain.geometry_hash);
            assert!(out.pair.clay.rgb.chunks(3).all(|c| c == [c[0]; 3]));
            assert!(out
                .clay_hdr
                .unwrap()
                .rgb
                .iter()
                .all(|c| Vec3::splat(c.x) == *c));
        }
    }
    // One sample goes through the middle of the pixel with both patterns.
    let sobol = RenderOptions::default().pattern(SamplePattern::Sobol);
    let plain = layers(&FOGGY, one, RenderOptions::default());
    assert_same(&plain, &layers(&FOGGY, one, sobol), "1 sample");
}

#[test]
fn a_pixel_with_all_samples_has_the_bits_of_the_uniform_render() {
    let scenes = [
        &FOGGY as &dyn Scene,
        &SunsetPoleCloudsScene::new(),
        &SnowShoreMacroScene::new(),
    ];
    let lens = Lens::from_f_stop(60.0, 1.2).focused_at(4.0);
    for (i, scene) in scenes.into_iter().enumerate() {
        for pattern in [SamplePattern::Halton, SamplePattern::Sobol] {
            // More samples than a batch holds, and steps that do not divide them.
            let samples = if i == 0 { 70 } else { 9 };
            let cfg = RenderConfig { samples, ..CFG };
            let options = RenderOptions::default().hdr().aovs().pattern(pattern);
            let options = options.lens(lens).clay_behind();
            let uniform = buffers(&layers(scene, cfg, options));
            // Below any standard error that is not zero.
            for (min_samples, step, threshold) in [(2, 4, 0.0), (5, 1, 0.01), (samples, 1, 9.0)] {
                let adaptive = AdaptiveSampling {
                    min_samples,
                    threshold,
                    step,
                };
                let out = layers(scene, cfg, options.adaptive(adaptive));
                let counts = out.sample_counts.clone().unwrap();
                let full = counts.iter().filter(|&&n| n == samples).count();
                assert!(full > 50, "only {full} pixels");
                assert!(threshold != 0.01 || full < counts.len() / 2);
                for (want, got) in uniform.iter().zip(buffers(&out)) {
                    let pixels = want.1.chunks(want.2).zip(got.1.chunks(want.2));
                    let differ = pixels.zip(&counts).position(|((a, b), &n)| {
                        a != b
                            && (n == samples || ["surface", "distance", "depth"].contains(&want.0))
                    });
                    assert_eq!(differ, None, "{} with {pattern:?}, {adaptive:?}", want.0);
                }
            }
        }
    }
}

#[test]
fn a_pixel_that_stops_has_the_mean_of_its_first_samples() {
    // The first 8 of 16 samples lie elsewhere than those of a render with 8, so this scene
    // remembers every sample, and the test adds them up itself.
    type Samples = Vec<(u32, Vec3, f32)>;
    #[derive(Default)]
    struct Seen(Mutex<HashMap<(u32, u32), Samples>>);
    struct Frame<'a>(&'a Seen, FoggyFrame);
    impl SceneFrame for Frame<'_> {
        fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
            self.1.trace_primary(ray)
        }
        fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
            // The contract of the batches.
            assert!((1..=64).contains(&ids.len()) && hits.iter().all(Option::is_none));
            assert!(rays.len() == ids.len() && hits.len() == ids.len());
            let mut slots = [false; 64];
            for id in ids {
                assert_eq!((id.y, id.sample), (ids[0].y, ids[0].sample));
                assert!(!std::mem::replace(&mut slots[id.x as usize % 64], true));
            }
            self.trace_batch(rays, hits);
        }
        fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
            unreachable!()
        }
        fn shade_sample(&self, ray: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
            let (rgb, clay) = self.1.shade_sample(ray, hit, id);
            let mut seen = self.0 .0.lock().unwrap();
            let samples = seen.entry((id.x, id.y)).or_default();
            // Each sample comes once and in order.
            assert_eq!(id.sample as usize, samples.len());
            samples.push((id.sample, rgb, clay));
            (rgb, clay)
        }
        fn shade_clay_behind(&self, _: &Ray, _: &Hit, id: SampleId) -> Option<f32> {
            // Right after the shading of the same sample.
            let seen = self.0 .0.lock().unwrap();
            let samples = &seen[&(id.x, id.y)];
            assert_eq!(samples.last().unwrap().0, id.sample);
            None
        }
    }
    impl Scene for Seen {
        fn name(&self) -> &'static str {
            "seen"
        }
        fn description(&self) -> &'static str {
            "remembers its samples"
        }
        fn camera(&self, time: f32) -> Camera {
            FOGGY.camera(time)
        }
        fn prepare_frame(&self, cfg: RenderConfig) -> io::Result<Box<dyn SceneFrame + '_>> {
            let frame = FoggyFrame {
                quiet: false,
                lamp: false,
                time: cfg.time_sec(),
                sampler: Sampler::new(cfg.samples),
            };
            Ok(Box::new(Frame(self, frame)))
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
    let scene = Seen::default();
    let region = Region {
        x: 11,
        y: 3,
        width: 130,
        height: 50,
    };
    // One thread per row, so the lock does not hide a wrong order.
    let options = RenderOptions::default().region(region).adaptive(ADAPTIVE);
    let out = layers(&scene, CFG, options.hdr().clay_behind());
    let seen = scene.0.into_inner().unwrap();
    let counts = out.sample_counts.unwrap();
    let (beauty, clay) = (out.beauty_hdr.unwrap().rgb, out.clay_hdr.unwrap().rgb);
    let mut kinds = HashMap::new();
    for (i, &n) in counts.iter().enumerate() {
        let at = (region.x + i as u32 % 130, region.y + i as u32 / 130);
        let samples = &seen[&at];
        assert_eq!(samples.len() as u32, n);
        assert!(
            (4..=16).contains(&n) && (n == 16 || (n - 4) % 3 == 0),
            "{n}"
        );
        *kinds.entry(n).or_insert(0) += 1;
        let share = 1.0 / f64::from(n);
        let sum = samples
            .iter()
            .fold(Default::default(), |s: symplect3d::glam::DVec3, v| {
                s + v.1.as_dvec3()
            });
        assert_eq!(beauty[i], (sum * share).as_vec3());
        let sum: f64 = samples.iter().map(|v| f64::from(v.2)).sum();
        assert_eq!(clay[i].x, (sum * share) as f32);
    }
    assert_eq!(kinds.len(), 5, "{kinds:?}");
}

/// A sky that remembers its rays.
#[derive(Default)]
struct Rays(Mutex<Vec<(SampleId, Ray)>>);

impl SceneFrame for &Rays {
    fn trace_primary(&self, _: &Ray) -> Option<Hit> {
        unreachable!()
    }
    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], _: &mut [Option<Hit>]) {
        let new = ids.iter().copied().zip(rays.iter().copied());
        self.0.lock().unwrap().extend(new);
    }
    fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
        (Vec3::ONE, 1.0)
    }
}

impl Scene for Rays {
    fn name(&self) -> &'static str {
        "rays"
    }
    fn description(&self) -> &'static str {
        "remembers its rays"
    }
    fn camera(&self, time: f32) -> Camera {
        FOGGY.camera(time)
    }
    fn prepare_frame(&self, _: RenderConfig) -> io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(self))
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

#[test]
fn the_sobol_pattern_moves_the_rays_in_the_pixel_and_on_the_lens() {
    let cfg = RenderConfig {
        width: 8,
        height: 8,
        ..CFG
    };
    assert_eq!(cfg.samples, 16);
    let camera = FOGGY.camera(cfg.time_sec());
    let rays = |options: RenderOptions| {
        let scene = Rays::default();
        layers(&scene, cfg, options);
        let mut rays = scene.0.into_inner().unwrap();
        rays.sort_by_key(|(id, _)| (id.y, id.x, id.sample));
        assert_eq!(rays.len(), 8 * 8 * 16);
        rays
    };
    // The cells of 4x4 in the pixel that the samples of each pixel hit, in order.
    let cells = |options: RenderOptions| -> Vec<Vec<usize>> {
        let cell = |(id, ray): &(SampleId, Ray)| {
            let at = camera.project(ray.origin + ray.dir, 8, 8).unwrap();
            // Sample 0 lies between two cells, so rounding must not choose.
            let part = |v: f32, pixel: u32| ((v + 2e-5 - pixel as f32) * 4.0) as usize;
            part(at.x, id.x) + 4 * part(at.y, id.y)
        };
        let rays = rays(options);
        rays.chunks(16)
            .map(|c| c.iter().map(cell).collect())
            .collect()
    };
    let sobol = RenderOptions::default().pattern(SamplePattern::Sobol);
    let of_sobol = cells(sobol);
    for cells in &of_sobol {
        let mut sorted = cells.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }
    assert!(of_sobol.iter().any(|cells| *cells != of_sobol[0]));
    let of_halton = cells(RenderOptions::default());
    assert!(of_halton.iter().all(|cells| *cells == of_halton[0]));
    assert_eq!(of_sobol[0][0], of_halton[0][0]);

    let lens = Lens::from_f_stop(60.0, 1.2).focused_at(4.0);
    let sampler = Sampler::new(cfg.samples);
    for (id, ray) in rays(sobol.lens(lens).lens_every_sample()) {
        let point = sampler.sample_2d(id, cfg.frame, Sampler::LENS);
        let want = camera.ray_with_lens(id.x, id.y, 8, 8, (0.5, 0.5), &lens, point);
        assert_eq!(ray.origin, want.origin);
    }
}

#[test]
fn every_frame_has_its_own_sobol_samples_in_every_thread_count() {
    let cfg = RenderConfig {
        width: 8,
        height: 8,
        samples: 4,
        ..CFG
    };
    let sobol = RenderOptions::default().pattern(SamplePattern::Sobol);
    let lens = Lens::from_f_stop(60.0, 1.2).focused_at(4.0);
    // The camera stands still, so only the numbers of the samples move the rays: the
    // directions in the pixel, and the origins on the lens.
    for (options, on_lens) in [(sobol, false), (sobol.lens(lens), true)] {
        let rays = |frame, threads| {
            let scene = Rays::default();
            in_pool(threads, || {
                layers(&scene, RenderConfig { frame, ..cfg }, options)
            });
            let mut rays = scene.0.into_inner().unwrap();
            rays.sort_by_key(|(id, _)| (id.y, id.x, id.sample));
            assert_eq!(rays.len(), 8 * 8 * 4);
            let bits = |v: Vec3| v.to_array().map(f32::to_bits);
            let all = rays.iter();
            all.map(|(id, ray)| (id.sample, bits(ray.origin), bits(ray.dir)))
                .collect::<Vec<_>>()
        };
        let frames: Vec<_> = (0..4).map(|frame| rays(frame, 1)).collect();
        for (frame, one) in frames.iter().enumerate() {
            for threads in [1, 4, 11] {
                assert_eq!(*one, rays(frame as u32, threads), "{threads} threads");
            }
            for (other, before) in frames[..frame].iter().enumerate() {
                for (a, b) in one.iter().zip(before) {
                    let case = format!("frames {other} and {frame}, sample {}", a.0);
                    if a.0 == 0 {
                        assert_eq!(a, b, "{case}");
                    } else if on_lens {
                        assert_ne!(a.1, b.1, "{case}");
                    } else {
                        assert_ne!(a.2, b.2, "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn pixels_stop_early_only_where_nothing_changes() {
    let quiet = Foggy {
        quiet: true,
        lamp: false,
    };
    let adaptive = AdaptiveSampling {
        min_samples: 4,
        threshold: 0.002,
        step: 4,
    };
    let options = RenderOptions::default().adaptive(adaptive);
    let counts = |scene: &Foggy| layers(scene, CFG, options).sample_counts.unwrap();
    let (still, noisy) = (counts(&quiet), counts(&FOGGY));
    let sum = |counts: &[u32]| counts.iter().sum::<u32>();
    // Most of the rest is the grain of the floor.
    assert!(sum(&still) * 6 < sum(&noisy) * 5);
    // Every outline that the first four samples see gets all samples.
    let out = layers(&quiet, CFG, options.aovs());
    let normal = out.aovs.unwrap().normal;
    for (i, n) in normal.iter().enumerate() {
        let id = out.pair.geometry[i].surface_id;
        if id == 0 && n.length() > 0.0 {
            assert_eq!(still[i], 16, "pixel {i}");
        }
    }
}

#[test]
fn an_adaptive_shutter_sees_the_whole_exposure_from_the_start() {
    // The moments of the first samples, by the frames that the scene prepares.
    #[derive(Default)]
    struct Moments(Mutex<Vec<u32>>);
    impl Scene for Moments {
        fn name(&self) -> &'static str {
            "moments"
        }
        fn description(&self) -> &'static str {
            "remembers its frames"
        }
        fn camera(&self, time: f32) -> Camera {
            FOGGY.camera(time)
        }
        fn prepare_frame(&self, cfg: RenderConfig) -> io::Result<Box<dyn SceneFrame + '_>> {
            self.0.lock().unwrap().push(cfg.frame);
            FOGGY.prepare_frame(cfg).map(|_| {
                Box::new(FoggyFrame {
                    quiet: true,
                    lamp: false,
                    time: cfg.time_sec(),
                    sampler: Sampler::new(1),
                }) as Box<dyn SceneFrame>
            })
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
    let options = RenderOptions::default().shutter(NonZeroU32::MIN);
    for (samples, want) in [(8, vec![0, 4, 2, 6, 1, 5, 3, 7]), (5, vec![0, 4, 2, 1, 3])] {
        let cfg = RenderConfig { samples, ..CFG };
        let prepared = |options| {
            let scene = Moments::default();
            layers(&scene, cfg, options);
            let mut frames = scene.0.into_inner().unwrap();
            // Sample 0 has the frame of the render itself.
            assert_eq!(frames.remove(0), cfg.frame);
            frames
                .iter()
                .map(|f| f - cfg.frame * samples)
                .collect::<Vec<_>>()
        };
        assert_eq!(prepared(options.adaptive(ADAPTIVE)), want[1..]);
        let plain: Vec<_> = (1..samples).collect();
        assert_eq!(prepared(options), plain);
    }
}

#[test]
fn the_largest_sample_count_takes_no_large_table() {
    // 2^24 samples per pixel are possible because still pixels stop after two.
    let cfg = RenderConfig {
        samples: 1 << 24,
        width: 40,
        height: 20,
        ..CFG
    };
    struct Flat;
    impl Scene for Flat {
        fn name(&self) -> &'static str {
            "flat"
        }
        fn description(&self) -> &'static str {
            "one color"
        }
        fn camera(&self, _: f32) -> Camera {
            FOGGY.camera(0.0)
        }
        fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
            None
        }
        fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
            Vec3::new(0.1, 0.7, 0.3)
        }
        fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
            0.4
        }
    }
    for pattern in [SamplePattern::Halton, SamplePattern::Sobol] {
        let adaptive = AdaptiveSampling {
            min_samples: 5000,
            threshold: 0.0,
            step: u32::MAX,
        };
        let options = RenderOptions::default().adaptive(adaptive).pattern(pattern);
        let out = layers(&Flat, cfg, options.hdr());
        assert!(out.sample_counts.unwrap().iter().all(|&n| n == 5000));
        let color = Vec3::new(0.1, 0.7, 0.3);
        assert!(out.beauty_hdr.unwrap().rgb.iter().all(|&c| c == color));
    }
}

#[test]
fn invalid_settings_are_errors_before_the_scene_is_called() {
    struct Never;
    impl Scene for Never {
        fn name(&self) -> &'static str {
            "never"
        }
        fn description(&self) -> &'static str {
            "must not be called"
        }
        fn camera(&self, _: f32) -> Camera {
            unreachable!()
        }
        fn prepare_frame(&self, _: RenderConfig) -> io::Result<Box<dyn SceneFrame + '_>> {
            unreachable!()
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
    let plain = RenderOptions::default();
    let adaptive = |min_samples, threshold, step| {
        plain.adaptive(AdaptiveSampling {
            min_samples,
            threshold,
            step,
        })
    };
    let filter = |passes, light_sigma, normal_sigma, depth_sigma| {
        plain.denoise(DenoiseConfig {
            passes,
            light_sigma,
            normal_sigma,
            depth_sigma,
        })
    };
    for options in [
        adaptive(1, 0.1, 4),
        adaptive(17, 0.1, 4),
        adaptive(2, 0.1, 0),
        adaptive(2, -0.1, 4),
        adaptive(2, f32::NAN, 4),
        adaptive(2, f32::INFINITY, 4),
        filter(0, 1.0, 1.0, 1.0),
        filter(6, 1.0, 1.0, 1.0),
        filter(3, 0.0, 1.0, 1.0),
        filter(3, 1.0, f32::NAN, 1.0),
        filter(3, 1.0, 1.0, f32::INFINITY),
    ] {
        let error = try_render_with(&Never, &CpuRayonBackend, CFG, options).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{options:?}");
    }
}

#[test]
fn a_bad_sample_stops_the_adaptive_render() {
    struct Bad(f32);
    impl Scene for Bad {
        fn name(&self) -> &'static str {
            "bad"
        }
        fn description(&self) -> &'static str {
            "one bad pixel"
        }
        fn camera(&self, _: f32) -> Camera {
            FOGGY.camera(0.0)
        }
        fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
            None
        }
        fn shade_beauty(&self, ray: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
            Vec3::splat(if ray.dir.x > 0.0 { self.0 } else { 0.5 })
        }
        fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
            0.5
        }
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = try_render_with(&Bad(value), &CpuRayonBackend, CFG, {
            RenderOptions::default().adaptive(ADAPTIVE)
        });
        assert_eq!(error.unwrap_err().kind(), ErrorKind::InvalidData);
    }
}

#[test]
fn the_function_and_the_option_denoise_alike() {
    for adaptive in [None, Some(ADAPTIVE)] {
        for samples in [1, 16] {
            let mut options = RenderOptions::default().hdr().aovs();
            options.adaptive = adaptive.filter(|_| samples > 1);
            let cfg = RenderConfig { samples, ..CFG };
            let noisy = layers(&FOGGY, cfg, options);
            let config = DenoiseConfig::default();
            let (beauty, clay) = denoise(&noisy, samples, &CpuRayonBackend, &config).unwrap();
            let out = layers(&FOGGY, cfg, options.denoise(config));
            assert_eq!(out.beauty_hdr.as_ref(), Some(&beauty));
            assert_eq!(out.clay_hdr.as_ref(), Some(&clay));
            assert_ne!(noisy.beauty_hdr, out.beauty_hdr);
            // The buffers that guide the filter and the geometry stay the same.
            assert_eq!(noisy.aovs, out.aovs);
            assert_eq!(noisy.pair.geometry_hash, out.pair.geometry_hash);
            let tone = options.tone_mapper;
            let bytes = beauty.tone_map(tone, cfg.frame, (0, 0)).unwrap();
            assert_eq!(bytes.rgb, out.pair.beauty.rgb);
        }
    }
    let without = layers(&FOGGY, CFG, RenderOptions::default().hdr());
    let error = denoise(&without, 16, &CpuRayonBackend, &DenoiseConfig::default());
    assert_eq!(error.unwrap_err().kind(), ErrorKind::InvalidInput);
}

/// A grey image with noise for the standalone filter, as from 4 samples: the left half of
/// surface 1 at a depth of 2, the right half of surface 2.
fn two_halves() -> RenderLayers {
    let cfg = RenderConfig { samples: 4, ..CFG };
    let mut out = layers(&FOGGY, cfg, RenderOptions::default().hdr().aovs());
    let (w, n) = (cfg.width as usize, out.pair.geometry.len());
    let aovs = out.aovs.as_mut().unwrap();
    aovs.albedo.clear();
    aovs.normal.fill(Vec3::Z);
    aovs.depth.fill(2.0);
    aovs.variance.fill(0.04);
    aovs.clay_variance.fill(0.04);
    let noise = Sampler::new(1);
    for i in 0..n {
        let right = i % w >= w / 2;
        out.pair.geometry[i].surface_id = 1 + u16::from(right);
        let id = SampleId {
            x: (i % w) as u32,
            y: (i / w) as u32,
            sample: 0,
        };
        // Barely different sides, so that only the surface tells them apart.
        let v = 0.5 + 0.01 * f32::from(right) + 0.3 * (noise.sample_nd(id, 0, 9) - 0.5);
        out.beauty_hdr.as_mut().unwrap().rgb[i] = Vec3::splat(v);
        out.clay_hdr.as_mut().unwrap().rgb[i] = Vec3::splat(v);
    }
    out
}

fn filtered(layers: &RenderLayers) -> (HdrImage, HdrImage) {
    denoise(layers, 4, &CpuRayonBackend, &DenoiseConfig::default()).unwrap()
}

#[test]
fn the_filter_removes_most_of_the_grain_in_fog() {
    let scene = Foggy {
        quiet: false,
        lamp: true,
    };
    let options = RenderOptions::default().hdr().aovs();
    let options = options.pattern(SamplePattern::Sobol);
    let many = layers(
        &scene,
        RenderConfig {
            samples: 256,
            ..CFG
        },
        options,
    );
    let few = RenderConfig { samples: 4, ..CFG };
    let noisy = layers(&scene, few, options);
    let clean = layers(&scene, few, options.denoise(DenoiseConfig::default()));
    // Without the pixels whose outlines and textures four samples miss: that is no grain.
    let (a, b) = (noisy.aovs.as_ref().unwrap(), many.aovs.as_ref().unwrap());
    let even: Vec<_> = (0..a.normal.len())
        .filter(|&i| a.normal[i].distance(b.normal[i]) < 0.01)
        .filter(|&i| a.albedo[i].distance(b.albedo[i]) < 0.01)
        .collect();
    assert!(even.len() > 4000, "{}", even.len());
    let left = |of: fn(&RenderLayers) -> &HdrImage| {
        let error = |out: &RenderLayers| -> f64 {
            let (out, truth) = (&of(out).rgb, &of(&many).rgb);
            let squares = even.iter().map(|&i| out[i].distance_squared(truth[i]));
            squares.map(f64::from).sum()
        };
        (error(&clean) / error(&noisy)).sqrt()
    };
    let beauty = left(|out| out.beauty_hdr.as_ref().unwrap());
    let clay = left(|out| out.clay_hdr.as_ref().unwrap());
    println!("grain left: {beauty:.3} of Beauty, {clay:.3} of Clay");
    assert!(beauty < 0.35 && clay < 0.5, "{beauty} {clay}");
}

#[test]
fn light_never_turns_around_a_bend_and_each_pass_has_its_own_noise() {
    // One surface with a bend in the middle, and light that differs by less than the noise.
    let mut scene = two_halves();
    let w = CFG.width as usize;
    let aovs = scene.aovs.as_mut().unwrap();
    for (i, normal) in aovs.normal.iter_mut().enumerate() {
        scene.pair.geometry[i].surface_id = 1;
        if i % w >= w / 2 {
            *normal = Vec3::X;
        }
    }
    let left = |image: &HdrImage| -> Vec<Vec3> {
        let rows = image.rgb.chunks(w);
        rows.flat_map(|row| &row[..w / 2]).copied().collect()
    };
    let before = filtered(&scene);
    for image in [&mut scene.beauty_hdr, &mut scene.clay_hdr] {
        for row in image.as_mut().unwrap().rgb.chunks_mut(w) {
            row[w / 2..].iter_mut().for_each(|c| *c += 0.05);
        }
    }
    let after = filtered(&scene);
    assert_eq!(left(&before.0), left(&after.0));
    assert_eq!(left(&before.1), left(&after.1));

    // Beauty is exact here and keeps its light, while Clay still loses its grain.
    scene.aovs.as_mut().unwrap().variance.fill(0.0);
    let (beauty, clay) = filtered(&scene);
    let off = |image: &HdrImage, from: &HdrImage| rmse(image, from);
    let was = scene.beauty_hdr.as_ref().unwrap();
    assert!(off(&beauty, was) < 1e-4);
    assert!(off(&clay, scene.clay_hdr.as_ref().unwrap()) > 0.05);
}

#[test]
fn light_never_crosses_from_one_surface_to_another() {
    let mut scene = two_halves();
    let w = CFG.width as usize;
    let left = |image: &HdrImage| -> Vec<Vec3> {
        let rows = image.rgb.chunks(w);
        rows.flat_map(|row| &row[..w / 2]).copied().collect()
    };
    let before = filtered(&scene);
    // The noise of the left side goes away, so there is a filter to leak.
    let spread = |v: &[Vec3]| v.iter().map(|c| (c.x - 0.5).powi(2)).sum::<f32>();
    let noisy = left(scene.beauty_hdr.as_ref().unwrap());
    assert!(spread(&left(&before.0)) < 0.05 * spread(&noisy));
    for (i, c) in scene
        .beauty_hdr
        .as_mut()
        .unwrap()
        .rgb
        .iter_mut()
        .enumerate()
    {
        if i % w >= w / 2 {
            *c += Vec3::new(0.02, 0.01, 0.03);
        }
    }
    for (i, c) in scene.clay_hdr.as_mut().unwrap().rgb.iter_mut().enumerate() {
        if i % w >= w / 2 {
            *c += 0.02;
        }
    }
    let after = filtered(&scene);
    assert_eq!(left(&before.0), left(&after.0));
    assert_eq!(left(&before.1), left(&after.1));
    assert_ne!(before.0, after.0);
    // On one surface the same change does reach the left side.
    scene
        .pair
        .geometry
        .iter_mut()
        .for_each(|g| g.surface_id = 1);
    assert_ne!(left(&filtered(&scene).0), left(&after.0));
}

#[test]
fn numbers_that_are_not_finite_do_not_spread() {
    let clean = filtered(&two_halves());
    let at = 30 * CFG.width as usize + 40;
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e38, -1e38] {
        for buffer in 0..7 {
            // Such a variance is an error, see the test of these.
            if matches!(buffer, 4 | 5) && !(bad.is_finite() && bad >= 0.0) {
                continue;
            }
            let mut scene = two_halves();
            match buffer {
                0 => scene.beauty_hdr.as_mut().unwrap().rgb[at].y = bad,
                1 => scene.clay_hdr.as_mut().unwrap().rgb[at] = Vec3::splat(bad),
                2 => scene.aovs.as_mut().unwrap().normal[at].x = bad,
                3 => scene.aovs.as_mut().unwrap().depth[at] = bad,
                4 => scene.aovs.as_mut().unwrap().variance[at] = bad,
                5 => scene.aovs.as_mut().unwrap().clay_variance[at] = bad,
                _ => {
                    let aovs = scene.aovs.as_mut().unwrap();
                    aovs.albedo = vec![Vec3::ONE; aovs.depth.len()];
                    aovs.albedo[at].z = bad;
                }
            }
            let case = format!("{bad} in buffer {buffer}");
            let (beauty, clay) = filtered(&scene);
            for (i, (b, c)) in beauty.rgb.iter().zip(&clay.rgb).enumerate() {
                if i != at {
                    assert!(b.is_finite() && c.is_finite(), "{case}, pixel {i}");
                    // One pixel less changes the mean of the others a little.
                    let near = |a: Vec3, b: Vec3| (a - b).abs().max_element() < 0.1;
                    assert!(
                        near(*b, clean.0.rgb[i]) && near(*c, clean.1.rgb[i]),
                        "{case}"
                    );
                }
            }
            if buffer == 0 {
                let own = scene.beauty_hdr.as_ref().unwrap().rgb[at];
                assert_eq!(
                    beauty.rgb[at].to_array().map(f32::to_bits),
                    own.to_array().map(f32::to_bits)
                );
            }
        }
    }
}

#[test]
fn a_variance_that_is_negative_or_not_finite_is_an_error() {
    let cfg = RenderConfig {
        width: 2,
        height: 1,
        samples: 2,
        ..CFG
    };
    let mut scene = layers(&FOGGY, cfg, RenderOptions::default().hdr().aovs());
    for geometry in &mut scene.pair.geometry {
        geometry.surface_id = 1;
    }
    let aovs = scene.aovs.as_mut().unwrap();
    aovs.albedo.clear();
    aovs.normal.fill(Vec3::Z);
    aovs.depth.fill(2.0);
    aovs.variance.fill(0.0);
    aovs.clay_variance.fill(0.0);
    let one_pass = DenoiseConfig {
        passes: 1,
        ..DenoiseConfig::default()
    };
    let run = |scene: &RenderLayers| denoise(scene, 2, &CpuRayonBackend, &one_pass);
    let bad = [
        -1.0,
        -f32::MIN_POSITIVE,
        -1e38,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for bad in bad {
        for clay in [false, true] {
            for at in 0..2 {
                let mut scene = scene.clone();
                let aovs = scene.aovs.as_mut().unwrap();
                match clay {
                    false => aovs.variance[at] = bad,
                    true => aovs.clay_variance[at] = bad,
                }
                let case = format!("{bad} at {at}, clay: {clay}");
                let error = run(&scene).expect_err(&case);
                assert_eq!(error.kind(), ErrorKind::InvalidInput, "{case}");
            }
        }
    }
    // Zero of either sign is a variance.
    scene.aovs.as_mut().unwrap().clay_variance = vec![-0.0, 0.0];
    let (beauty, clay) = run(&scene).unwrap();
    assert!(beauty.rgb.iter().chain(&clay.rgb).all(|c| c.is_finite()));
}

#[test]
fn an_even_picture_and_a_sharp_texture_keep_their_bits() {
    let mut scene = two_halves();
    let texture = |i: usize| Vec3::new(0.2, 0.5, 0.9) * (0.3 + 0.7 * ((i * 7) % 5) as f32 / 4.0);
    let n = scene.pair.geometry.len();
    let aovs = scene.aovs.as_mut().unwrap();
    aovs.albedo = (0..n).map(texture).collect();
    aovs.variance.fill(0.0);
    aovs.clay_variance.fill(0.0);
    let want: Vec<_> = (0..n).map(|i| texture(i) * 2.0).collect();
    scene.beauty_hdr.as_mut().unwrap().rgb = want.clone();
    scene.clay_hdr.as_mut().unwrap().rgb.fill(Vec3::splat(0.3));
    let (beauty, clay) = filtered(&scene);
    assert_eq!(beauty.rgb, want);
    assert!(clay.rgb.iter().all(|&c| c == Vec3::splat(0.3)));
    // Without the albedo, the texture is taken for noise once there is noise.
    let aovs = scene.aovs.as_mut().unwrap();
    aovs.variance.fill(0.5);
    let sharp = filtered(&scene).0;
    let worst = |image: &HdrImage| {
        let pairs = image.rgb.iter().zip(&want);
        pairs.fold(0.0, |m: f32, (a, b)| m.max((*a - *b).abs().max_element()))
    };
    assert!(worst(&sharp) < 3e-4, "{}", worst(&sharp));
    scene.aovs.as_mut().unwrap().albedo.clear();
    assert!(worst(&filtered(&scene).0) > 0.1);
}

/// The floor of [fbm2] in the distance, with and without the filter of the ray cone.
struct Grazing {
    filtered: bool,
}

/// Cosine between the ray in the middle of the picture and the normal.
const SLOPE: f32 = 0.05;

impl Scene for Grazing {
    fn name(&self) -> &'static str {
        "grazing"
    }
    fn description(&self) -> &'static str {
        "a floor seen almost edge-on"
    }
    fn camera(&self, time: f32) -> Camera {
        let from = Vec3::new(0.3, 1.0, time * 0.9);
        let ahead = Vec3::new(0.0, -SLOPE, -(1.0 - SLOPE * SLOPE).sqrt());
        Camera::look_at(from, from + ahead, Vec3::Y, 1.0)
    }
    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        let t = -ray.origin.y / ray.dir.y;
        (t > 0.0).then_some(Hit {
            t,
            position: ray.origin + ray.dir * t,
            normal: Vec3::Y,
            surface_id: 1,
        })
    }
    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> Vec3 {
        Vec3::splat(self.shade_clay(ray, hit, time))
    }
    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> f32 {
        let Some(hit) = hit else { return 0.0 };
        // Cells of 5 cm and finer.
        let scale = 20.0;
        let p = Vec2::new(hit.position.x, hit.position.z) * scale;
        let cone = self.camera(time).ray_cone(GRAZING.height);
        match self.filtered {
            true => fbm2_filtered(p, 5, scale * cone.footprint(hit.t, ray.dir.dot(hit.normal))),
            false => fbm2(p, 5),
        }
    }
}

const GRAZING: RenderConfig = RenderConfig {
    width: 64,
    height: 36,
    frame: 0,
    fps: 30,
    samples: 1,
};

/// Root mean square of the change from frame to frame, while the camera moves by 3 cm.
fn shimmer(filtered: bool) -> f64 {
    let scene = Grazing { filtered };
    let frames: Vec<_> = (0..12)
        .map(|frame| {
            let cfg = RenderConfig { frame, ..GRAZING };
            let out = layers(&scene, cfg, RenderOptions::default().hdr());
            out.beauty_hdr.unwrap()
        })
        .collect();
    let changes = frames
        .windows(2)
        .map(|pair| rmse(&pair[0], &pair[1]).powi(2));
    (changes.sum::<f64>() / 11.0).sqrt()
}

#[test]
fn a_ray_cone_stops_the_shimmer_of_a_distant_floor() {
    let (plain, filtered) = (shimmer(false), shimmer(true));
    println!("change per frame: {plain:.5} plain, {filtered:.7} filtered");
    assert!(plain > 0.05, "nothing shimmers: {plain}");
    assert!(filtered < 0.02 * plain, "{filtered} of {plain}");
}

// Measurements

fn rmse(a: &HdrImage, b: &HdrImage) -> f64 {
    let pairs = a.rgb.iter().zip(&b.rgb);
    let sum: f64 = pairs
        .map(|(a, b)| f64::from((*a - *b).length_squared()))
        .sum();
    (sum / (3 * a.rgb.len()) as f64).sqrt()
}

/// Peak signal-to-noise ratio of the 8-bit images in dB.
fn psnr(a: &ImageBuffer, b: &ImageBuffer) -> f64 {
    let pairs = a.rgb.iter().zip(&b.rgb);
    let sum: f64 = pairs
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    20.0 * 255.0_f64.log10() - 10.0 * (sum / a.rgb.len() as f64).log10()
}

/// Mean structural similarity of the luma in windows of 8 by 8 pixels, 4 apart.
fn ssim(a: &ImageBuffer, b: &ImageBuffer) -> f64 {
    let luma = |image: &ImageBuffer| -> Vec<f64> {
        let pixels = image.rgb.chunks(3);
        let y =
            |c: &[u8]| 0.299 * f64::from(c[0]) + 0.587 * f64::from(c[1]) + 0.114 * f64::from(c[2]);
        pixels.map(y).collect()
    };
    let (w, h) = (a.width as usize, a.height as usize);
    let (a, b) = (luma(a), luma(b));
    let (mut sum, mut windows) = (0.0, 0.0);
    for y in (0..=h - 8).step_by(4) {
        for x in (0..=w - 8).step_by(4) {
            let at = (0..64).map(|i| (y + i / 8) * w + x + i % 8);
            let mean = |f: &dyn Fn(usize) -> f64| at.clone().map(f).sum::<f64>() / 64.0;
            let (ma, mb) = (mean(&|i| a[i]), mean(&|i| b[i]));
            let va = mean(&|i| (a[i] - ma).powi(2));
            let vb = mean(&|i| (b[i] - mb).powi(2));
            let both = mean(&|i| (a[i] - ma) * (b[i] - mb));
            let (c1, c2) = (6.5025, 58.5225);
            sum += (2.0 * ma * mb + c1) * (2.0 * both + c2)
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            windows += 1.0;
        }
    }
    sum / windows
}

fn save(name: &str, image: &ImageBuffer) {
    let dir = std::path::Path::new("out/adaptive_denoise");
    std::fs::create_dir_all(dir).unwrap();
    image.save_png(dir.join(name)).unwrap();
}

/// Median time of `n` renders in s, and the last one.
fn timed(n: usize, f: impl Fn() -> RenderLayers) -> (f64, RenderLayers) {
    let mut last = None;
    let mut times: Vec<_> = (0..n)
        .map(|_| {
            let start = Instant::now();
            last = Some(f());
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    (times[n / 2], last.unwrap())
}

#[test]
#[ignore = "measures speed and quality for about a minute"]
fn measure_adaptive_sampling_of_clouds() {
    measure_adaptive_sampling(&SunsetPoleCloudsScene::new());
}

#[test]
#[ignore = "measures speed and quality for about a minute"]
fn measure_adaptive_sampling_of_the_shore() {
    measure_adaptive_sampling(&SnowShoreMacroScene::new());
}

fn measure_adaptive_sampling(scene: &dyn Scene) {
    let cfg = RenderConfig {
        width: 1920,
        height: 1080,
        frame: 0,
        fps: 30,
        samples: 16,
    };
    let many = RenderConfig {
        samples: 128,
        ..cfg
    };
    let plain = RenderOptions::default();
    let (seconds, truth) = timed(1, || layers(scene, many, plain));
    println!("{}: reference with 128 spp in {seconds:.1} s", scene.name());
    let truth = &truth.pair;
    let report = |name: &str,
                  spp: u32,
                  seconds: f64,
                  out: &RenderLayers,
                  uniform: Option<&RenderLayers>| {
        let mean = out.sample_counts.as_ref().map_or(spp.into(), |c| {
            c.iter().map(|&n| f64::from(n)).sum::<f64>() / c.len() as f64
        });
        print!(
                "  {name:34} {seconds:6.3} s, {mean:5.2} spp, PSNR to the reference {:5.2} / Clay {:5.2}",
                psnr(&out.pair.beauty, &truth.beauty),
                psnr(&out.pair.clay, &truth.clay)
            );
        if let Some(uniform) = uniform {
            assert_eq!(out.pair.geometry_hash, uniform.pair.geometry_hash);
            print!(
                ", to uniform {:5.2} / {:5.2}",
                psnr(&out.pair.beauty, &uniform.pair.beauty),
                psnr(&out.pair.clay, &uniform.pair.clay)
            );
        }
        println!();
    };
    for pattern in [SamplePattern::Halton, SamplePattern::Sobol] {
        let options = plain.pattern(pattern);
        let (seconds, uniform) = timed(1, || layers(scene, cfg, options));
        report(
            &format!("{pattern:?} uniform 16"),
            16,
            seconds,
            &uniform,
            None,
        );
        for samples in [2, 4, 5] {
            let few = RenderConfig { samples, ..cfg };
            let (seconds, out) = timed(1, || layers(scene, few, options));
            report(
                &format!("{pattern:?} uniform {samples}"),
                samples,
                seconds,
                &out,
                None,
            );
        }
        for (min_samples, threshold) in [
            (2, 0.015),
            (4, 0.015),
            (4, 0.03),
            (8, 0.015),
            (4, 0.005),
            (8, 0.005),
        ] {
            let adaptive = AdaptiveSampling {
                min_samples,
                threshold,
                step: 4,
            };
            let options = options.adaptive(adaptive);
            let (seconds, out) = timed(1, || layers(scene, cfg, options));
            let name = format!("{pattern:?} {min_samples}, {threshold}, 4");
            report(&name, 16, seconds, &out, Some(&uniform));
            if (min_samples, threshold) == (2, 0.015) {
                save(
                    &format!("{}_{pattern:?}_adaptive.png", scene.name()),
                    &out.pair.beauty,
                );
                let counts = out.sample_counts.as_ref().unwrap();
                let mut map = ImageBuffer::new(cfg.width, cfg.height);
                for (out, &n) in map.rgb.chunks_mut(3).zip(counts) {
                    out.fill((n * 255 / 16) as u8);
                }
                save(&format!("{}_{pattern:?}_counts.png", scene.name()), &map);
            }
        }
        save(
            &format!("{}_{pattern:?}_uniform.png", scene.name()),
            &uniform.pair.beauty,
        );
    }
}

#[test]
#[ignore = "measures speed and quality for about a minute"]
fn measure_the_speed() {
    let cfg = RenderConfig {
        width: 1920,
        height: 1080,
        frame: 0,
        fps: 30,
        samples: 16,
    };
    let adaptive = RenderOptions::default().adaptive(AdaptiveSampling {
        min_samples: 2,
        threshold: 0.015,
        step: 4,
    });
    for scene in [
        &SunsetPoleCloudsScene::new() as &dyn Scene,
        &SnowShoreMacroScene::new(),
    ] {
        for (threads, times) in [(11, 4), (4, 1), (1, 1)] {
            in_pool(threads, || {
                // In turns, so that a change of the load meets both.
                let (mut uniform, mut early, mut bytes) = (f64::MAX, f64::MAX, Vec::new());
                for _ in 0..times {
                    let (seconds, a) = timed(1, || layers(scene, cfg, RenderOptions::default()));
                    uniform = uniform.min(seconds);
                    let (seconds, b) = timed(1, || layers(scene, cfg, adaptive));
                    early = early.min(seconds);
                    assert_eq!(a.pair.geometry_hash, b.pair.geometry_hash);
                    bytes = b.pair.beauty.rgb;
                }
                let sum = bytes.iter().fold(0u64, |h: u64, &b| {
                    h.wrapping_mul(0x100_0000_01b3) ^ u64::from(b)
                });
                println!(
                    "{} with {threads} threads: {uniform:.3} s uniform, {early:.3} s adaptive, {:.2}x, bytes {sum:016x}",
                    scene.name(),
                    uniform / early
                );
            });
        }
    }
}

#[test]
#[ignore = "measures speed and quality for about a minute"]
fn measure_the_denoiser() {
    let cfg = RenderConfig {
        width: 960,
        height: 540,
        frame: 5,
        fps: 24,
        samples: 4,
    };
    let many = RenderConfig {
        samples: 256,
        ..cfg
    };
    let shutter = NonZeroU32::new(2).unwrap();
    for (name, blur, lamp) in [
        ("still", false, false),
        ("motion", true, false),
        ("lamp_motion", true, true),
    ] {
        let scene = Foggy { quiet: false, lamp };
        let base = |pattern| {
            let options = RenderOptions::default().hdr().aovs().pattern(pattern);
            if blur {
                options.shutter(shutter)
            } else {
                options
            }
        };
        let (seconds, truth) = timed(1, || layers(&scene, many, base(SamplePattern::Sobol)));
        println!("{name}: reference with 256 spp in {seconds:.1} s");
        save(&format!("foggy_{name}_reference.png"), &truth.pair.beauty);
        save(
            &format!("foggy_{name}_reference_clay.png"),
            &truth.pair.clay,
        );
        let (truth_b, truth_c) = (
            truth.beauty_hdr.as_ref().unwrap(),
            truth.clay_hdr.as_ref().unwrap(),
        );
        for pattern in [SamplePattern::Halton, SamplePattern::Sobol] {
            let (seconds, noisy) = timed(3, || layers(&scene, cfg, base(pattern)));
            // Pixels without an edge or a texture that four samples miss: all of the rest is grain.
            let even: Vec<bool> = {
                let (a, b) = (noisy.aovs.as_ref().unwrap(), truth.aovs.as_ref().unwrap());
                let near = |a: &[Vec3], b: &[Vec3], i: usize| a[i].distance(b[i]) < 0.01;
                (0..a.normal.len())
                    .map(|i| near(&a.normal, &b.normal, i) && near(&a.albedo, &b.albedo, i))
                    .collect()
            };
            let grain = |out: &RenderLayers| {
                let (out, truth) = (&out.beauty_hdr.as_ref().unwrap().rgb, &truth_b.rgb);
                let errors = out.iter().zip(truth).zip(&even).filter(|(_, &even)| even);
                let (mut n, mut sum) = (0.0, 0.0);
                for ((a, b), _) in errors {
                    n += 3.0;
                    sum += f64::from(a.distance_squared(*b));
                }
                ((sum / n).sqrt(), n / 3.0 / even.len() as f64)
            };
            let mut first = None;
            let mut report = |label: &str, seconds: f64, out: &RenderLayers| {
                let (b, c) = (
                    rmse(out.beauty_hdr.as_ref().unwrap(), truth_b),
                    rmse(out.clay_hdr.as_ref().unwrap(), truth_c),
                );
                let (g, share) = grain(out);
                let (b0, c0, g0) = *first.get_or_insert((b, c, g));
                println!(
                    "  {pattern:?} {label:22} {seconds:.3} s, RMSE {b:.5} ({:+.1}%) / grain {g:.5} ({:+.1}%, {:.0}% of the pixels) / Clay {c:.5} ({:+.1}%), SSIM {:.4} / {:.4}, PSNR {:.2} / {:.2}",
                    100.0 * (b / b0 - 1.0),
                    100.0 * (g / g0 - 1.0),
                    100.0 * share,
                    100.0 * (c / c0 - 1.0),
                    ssim(&out.pair.beauty, &truth.pair.beauty),
                    ssim(&out.pair.clay, &truth.pair.clay),
                    psnr(&out.pair.beauty, &truth.pair.beauty),
                    psnr(&out.pair.clay, &truth.pair.clay),
                );
            };
            report("4 spp", seconds, &noisy);
            for (passes, light_sigma) in [(3, 4.0), (4, 2.0), (4, 4.0), (4, 8.0)] {
                let config = DenoiseConfig {
                    passes,
                    light_sigma,
                    ..DenoiseConfig::default()
                };
                let (seconds, out) =
                    timed(3, || layers(&scene, cfg, base(pattern).denoise(config)));
                report(
                    &format!("{passes} passes, sigma {light_sigma}"),
                    seconds,
                    &out,
                );
                if config == DenoiseConfig::default() {
                    save(
                        &format!("foggy_{name}_{pattern:?}_denoised.png"),
                        &out.pair.beauty,
                    );
                    save(
                        &format!("foggy_{name}_{pattern:?}_denoised_clay.png"),
                        &out.pair.clay,
                    );
                }
            }
            save(
                &format!("foggy_{name}_{pattern:?}_noisy.png"),
                &noisy.pair.beauty,
            );
            save(
                &format!("foggy_{name}_{pattern:?}_noisy_clay.png"),
                &noisy.pair.clay,
            );
        }
    }
}
