//! Linear images, AOVs, exposure, tone mapping and bloom of a render, and their files.
use std::fs;
use std::num::NonZeroU32;
use std::path::PathBuf;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::{Camera, Lens};
use symplect3d::color::ToneMapper;
use symplect3d::glam::{DVec3, Vec3};
use symplect3d::hdr::{HdrImage, Png16};
use symplect3d::math::Ray;
use symplect3d::post::{bloom, BloomConfig, ExposureSettings};
use symplect3d::qa::{HdrQaReport, QaReport};
use symplect3d::render::{
    hash_geometry, sample_offset, try_render_dual, try_render_layers, try_render_with, ImageBuffer,
    Region, RenderConfig, RenderLayers, RenderOptions, SampleId, Scene, SceneFrame,
};
use symplect3d::scenes::BuiltinScene;
use symplect3d::sdf::Hit;

const CFG: RenderConfig = RenderConfig {
    width: 70,
    height: 40,
    frame: 12,
    fps: 24,
    samples: 5,
};

/// A wall at a depth of 2 with colored fields and a lamp, and nothing in the lower part.
struct Wall;

impl Wall {
    fn color(p: Vec3) -> Vec3 {
        let field = |x: f32| (x * 3.0).floor().rem_euclid(4.0) / 4.0;
        Vec3::new(0.2 + field(p.x), 0.1 + field(p.y), 0.3 + field(p.x + p.y))
    }
}

impl Scene for Wall {
    fn name(&self) -> &'static str {
        "wall"
    }
    fn description(&self) -> &'static str {
        "colored fields and a lamp"
    }
    fn camera(&self, time: f32) -> Camera {
        let x = Vec3::X * (time * 0.8);
        Camera::look_at(x, x + Vec3::NEG_Z, Vec3::Y, 50.0)
    }
    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        let t = (-2.0 - ray.origin.z) / ray.dir.z;
        let position = ray.origin + ray.dir * t;
        (position.y > -0.5).then_some(Hit {
            t,
            position,
            normal: if position.x > 0.4 { Vec3::X } else { Vec3::Z },
            surface_id: 1,
        })
    }
    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> Vec3 {
        let Some(hit) = hit else {
            return Vec3::splat(0.02 + ray.dir.y.abs());
        };
        let lamp = (hit.position - Vec3::new(0.3, 0.4, -2.0)).length() < 0.06;
        Self::color(hit.position) * if lamp { 150.0 } else { 1.0 }
    }
    fn shade_clay(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        hit.map_or(0.1, |h| 0.3 + 0.1 * h.position.x)
    }
    fn albedo(&self, hit: &Hit, _: f32) -> Option<Vec3> {
        (hit.position.x < 1.0).then(|| Self::color(hit.position))
    }
}

fn layers(scene: &dyn Scene, cfg: RenderConfig, options: RenderOptions) -> RenderLayers {
    try_render_layers(scene, &CpuRayonBackend, cfg, options).unwrap()
}

/// Everything that a render returns, as bits.
fn bits(out: &RenderLayers) -> Vec<u32> {
    let bytes = |image: &ImageBuffer| image.rgb.iter().map(|&b| b.into()).collect::<Vec<u32>>();
    let floats = |v: &[Vec3]| {
        let all = v.iter().flat_map(|c| c.to_array());
        all.map(f32::to_bits).collect::<Vec<u32>>()
    };
    let mut bits = [bytes(&out.pair.beauty), bytes(&out.pair.clay)].concat();
    for g in &out.pair.geometry {
        bits.extend([g.surface_id.into(), g.depth.to_bits()]);
    }
    bits.extend([
        out.pair.geometry_hash as u32,
        (out.pair.geometry_hash >> 32) as u32,
    ]);
    for image in [&out.beauty_hdr, &out.clay_hdr].into_iter().flatten() {
        bits.extend(floats(&image.rgb));
    }
    if let Some(aovs) = &out.aovs {
        bits.extend([floats(&aovs.albedo), floats(&aovs.normal)].concat());
        bits.extend(aovs.depth.iter().chain(&aovs.variance).map(|x| x.to_bits()));
    }
    if let Some(behind) = &out.clay_behind {
        bits.extend(bytes(behind));
    }
    bits
}

/// All options at once.
fn everything() -> RenderOptions {
    RenderOptions::default()
        .shutter(NonZeroU32::MIN)
        .moving_camera()
        .lens(
            Lens::from_f_stop(80.0, 1.4)
                .focused_at(3.0)
                .with_blades(6, 0.2),
        )
        .exposure(ExposureSettings::NEUTRAL.brighter(0.7))
        .tone_mapper(ToneMapper::Agx)
        .bloom(BloomConfig {
            intensity: 0.2,
            levels: 4,
            ..BloomConfig::default()
        })
        .hdr()
        .aovs()
        .clay_behind()
}

fn cut<T: Copy>(values: &[T], width: u32, r: Region, channels: usize) -> Vec<T> {
    let rows = values.chunks_exact(width as usize * channels);
    let rows = rows.skip(r.y as usize).take(r.height as usize);
    let columns = r.x as usize * channels..(r.x + r.width) as usize * channels;
    rows.flat_map(|row| &row[columns.clone()])
        .copied()
        .collect()
}

#[test]
fn extra_layers_leave_the_pair_alone() {
    let mut scenes: Vec<Box<dyn Scene>> = vec![Box::new(Wall)];
    scenes.extend(BuiltinScene::all().iter().map(|s| s.build()));
    for scene in &scenes {
        let plain = try_render_dual(scene.as_ref(), &CpuRayonBackend, CFG).unwrap();
        let options = RenderOptions::default().hdr().aovs();
        let more = layers(scene.as_ref(), CFG, options);
        assert_eq!(more.pair.beauty.rgb, plain.beauty.rgb);
        assert_eq!(more.pair.clay.rgb, plain.clay.rgb);
        assert_eq!(more.pair.geometry_hash, plain.geometry_hash);
        let same = |a: &symplect3d::render::PixelGeometry, b: &_| {
            let b: &symplect3d::render::PixelGeometry = b;
            (a.surface_id, a.depth.to_bits()) == (b.surface_id, b.depth.to_bits())
        };
        let pairs = more.pair.geometry.iter().zip(&plain.geometry);
        assert!(pairs.into_iter().all(|(a, b)| same(a, b)));
        // Settings that change nothing change no bit.
        let neutral = RenderOptions::default().exposure(ExposureSettings::NEUTRAL);
        let neutral = layers(scene.as_ref(), CFG, neutral.tone_mapper(ToneMapper::Legacy));
        assert_eq!(neutral.pair.beauty.rgb, plain.beauty.rgb);
        assert!(neutral.beauty_hdr.is_none() && neutral.clay_hdr.is_none());
        assert!(neutral.aovs.is_none() && neutral.clay_behind.is_none());
    }
}

#[test]
fn grading_the_linear_image_gives_the_bytes_of_the_render() {
    let exposure = ExposureSettings::NEUTRAL.brighter(-1.3);
    let glow = BloomConfig::default();
    let whole = Region {
        x: 0,
        y: 0,
        width: CFG.width,
        height: CFG.height,
    };
    let part = Region {
        x: 13,
        y: 7,
        width: 41,
        height: 22,
    };
    for tone in [ToneMapper::Legacy, ToneMapper::Agx, ToneMapper::AgxPunchy] {
        for (with_bloom, region) in [(false, whole), (false, part), (true, whole)] {
            let options = RenderOptions::default().region(region);
            let mut options = options.exposure(exposure).tone_mapper(tone).hdr();
            options.bloom = with_bloom.then_some(glow);
            let out = layers(&Wall, CFG, options);
            let mut image = out.beauty_hdr.unwrap().expose(exposure).unwrap();
            if with_bloom {
                image = bloom(&image, &CpuRayonBackend, &glow).unwrap();
            }
            let graded = image.tone_map(tone, CFG.frame, (region.x, region.y));
            assert_eq!(
                graded.unwrap().rgb,
                out.pair.beauty.rgb,
                "{tone:?} {region:?}"
            );
        }
    }
}

#[test]
fn a_region_with_every_option_has_the_bits_of_the_whole_frame() {
    let mut scenes: Vec<Box<dyn Scene>> = vec![Box::new(Wall)];
    scenes.extend(BuiltinScene::all().iter().map(|s| s.build()));
    for scene in &scenes {
        let whole = layers(scene.as_ref(), CFG, everything());
        for region in [
            Region {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            Region {
                x: 30,
                y: 11,
                width: 17,
                height: 9,
            },
            Region {
                x: 66,
                y: 3,
                width: 4,
                height: 37,
            },
        ] {
            let part = layers(scene.as_ref(), CFG, everything().region(region));
            let size = (part.pair.beauty.width, part.pair.beauty.height);
            assert_eq!(size, (region.width, region.height));
            let w = CFG.width;
            assert_eq!(
                part.pair.beauty.rgb,
                cut(&whole.pair.beauty.rgb, w, region, 3)
            );
            assert_eq!(part.pair.clay.rgb, cut(&whole.pair.clay.rgb, w, region, 3));
            assert_eq!(part.pair.geometry_hash, hash_geometry(&part.pair.geometry));
            let geometry = cut(&whole.pair.geometry, w, region, 1);
            assert_eq!(part.pair.geometry_hash, hash_geometry(&geometry));
            let hdr = |out: &RenderLayers| {
                [&out.beauty_hdr, &out.clay_hdr].map(|i| i.as_ref().unwrap().rgb.clone())
            };
            assert_eq!(hdr(&part), hdr(&whole).map(|i| cut(&i, w, region, 1)));
            let (a, b) = (part.aovs.unwrap(), whole.aovs.as_ref().unwrap());
            assert!(a.validate().is_ok());
            assert_eq!(a.normal, cut(&b.normal, w, region, 1));
            assert_eq!(a.depth, cut(&b.depth, w, region, 1));
            assert_eq!(a.variance, cut(&b.variance, w, region, 1));
            if !a.albedo.is_empty() {
                assert_eq!(a.albedo, cut(&b.albedo, w, region, 1));
            }
        }
    }
}

#[test]
fn thread_counts_do_not_change_a_bit() {
    let mut scenes: Vec<Box<dyn Scene>> = vec![Box::new(Wall)];
    scenes.extend(BuiltinScene::all().iter().map(|s| s.build()));
    for scene in &scenes {
        for tone in [ToneMapper::Agx, ToneMapper::AgxPunchy] {
            let render = |threads| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
                let options = everything().tone_mapper(tone);
                let render = || bits(&layers(scene.as_ref(), CFG, options));
                pool.build().unwrap().install(render)
            };
            let one = render(1);
            assert!(
                one == render(4) && one == render(11),
                "{} {tone:?}",
                scene.name()
            );
        }
    }
}

#[test]
fn both_quality_reports_pass_with_every_option() {
    for scene in BuiltinScene::all() {
        let scene = scene.build();
        let out = layers(scene.as_ref(), CFG, everything());
        let qa = QaReport::evaluate(scene.name(), CFG.frame, &out.pair);
        assert!(qa.pass && qa.geometry_parity_mismatch_px == 0, "{qa:?}");
        assert_eq!((qa.clay_max_chroma_diff, qa.clay_non_neutral_px), (0, 0));
        let (beauty, clay) = (out.beauty_hdr.unwrap(), out.clay_hdr.unwrap());
        let qa = HdrQaReport::evaluate(&beauty, &clay, everything().exposure, ToneMapper::Agx);
        assert!(qa.pass && qa.negative_px == 0, "{qa:?}");
    }
}

#[test]
fn bloom_and_tone_mapping_do_not_touch_clay_geometry_or_the_linear_image() {
    let plain = layers(&Wall, CFG, RenderOptions::default().hdr());
    let options = RenderOptions::default().hdr().bloom(BloomConfig {
        intensity: 0.5,
        ..BloomConfig::default()
    });
    let options = options.exposure(ExposureSettings::NEUTRAL.brighter(2.0));
    let graded = layers(&Wall, CFG, options.tone_mapper(ToneMapper::Agx));
    assert_ne!(graded.pair.beauty.rgb, plain.pair.beauty.rgb);
    assert_eq!(graded.pair.clay.rgb, plain.pair.clay.rgb);
    assert_eq!(graded.pair.geometry_hash, plain.pair.geometry_hash);
    assert_eq!(
        (graded.beauty_hdr, graded.clay_hdr),
        (plain.beauty_hdr, plain.clay_hdr)
    );
}

/// Hits everything, with values that depend on the sample.
struct Known;

fn known(id: SampleId) -> Vec3 {
    let v = (1 + id.x + 7 * id.y) as f32;
    Vec3::new(1e4 + v * (id.sample * id.sample) as f32, 0.5 * v, 1.0 / v)
}

impl Scene for Known {
    fn name(&self) -> &'static str {
        "known"
    }
    fn description(&self) -> &'static str {
        "values by sample"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::new(1.0, -0.2, 0.4), Vec3::Y, 60.0)
    }
    fn prepare_frame(&self, _: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(Known))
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

impl SceneFrame for Known {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        Some(Hit {
            t: 5.0,
            position: ray.at(5.0),
            normal: -ray.dir,
            surface_id: 1,
        })
    }
    fn shade_pair(&self, _: &Ray, _: Option<&Hit>) -> (Vec3, f32) {
        unreachable!()
    }
    fn shade_sample(&self, _: &Ray, _: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        (known(id), known(id).y)
    }
    fn albedo(&self, _: &Ray, _: &Hit, id: SampleId) -> Option<Vec3> {
        (id.sample != 1).then_some(Vec3::new(0.1, 0.2, id.sample as f32))
    }
}

#[test]
fn layers_hold_the_means_of_the_samples_and_the_depth_along_the_view() {
    for samples in [1, 4, 5, 70] {
        let cfg = RenderConfig {
            width: 9,
            height: 5,
            samples,
            ..CFG
        };
        let out = layers(&Known, cfg, RenderOptions::default().hdr().aovs());
        let (beauty, clay) = (out.beauty_hdr.unwrap(), out.clay_hdr.unwrap());
        let (aovs, camera) = (out.aovs.unwrap(), Known.camera(0.0));
        let n = f64::from(samples);
        for i in 0..45_u32 {
            let (x, y, i) = (i % 9, i / 9, i as usize);
            let values: Vec<DVec3> = (0..samples)
                .map(|sample| known(SampleId { x, y, sample }).as_dvec3())
                .collect();
            let mean = values.iter().sum::<DVec3>() / n;
            let close = |a: Vec3, b: DVec3| ((a.as_dvec3() - b).abs()).max_element() < 1e-3;
            assert!(close(beauty.rgb[i], mean), "{} {mean}", beauty.rgb[i]);
            assert!(close(clay.rgb[i], DVec3::splat(mean.y)));
            // One sample of each pixel has no albedo.
            let count = n - f64::from(u8::from(samples > 1));
            let last = (n * (n - 1.0) / 2.0 - f64::from(u8::from(samples > 1))) / n;
            assert!(close(
                aovs.albedo[i],
                DVec3::new(0.1 * count / n, 0.2 * count / n, last)
            ));

            let light = |c: &DVec3| 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
            let squares = values
                .iter()
                .map(|c| (light(c) - light(&mean)) * (light(c) - light(&mean)));
            let variance = squares.sum::<f64>() / (n - 1.0).max(1.0);
            let found = f64::from(aovs.variance[i]);
            assert!(
                (found - variance).abs() <= 1e-6 * variance,
                "{found} {variance}"
            );

            let ray = |s| camera.ray(x, y, 9, 5, sample_offset(s, samples).unwrap());
            let depth = 5.0 * ray(0).dir.dot(camera.forward);
            assert!((aovs.depth[i] - depth).abs() < 1e-5 && out.pair.geometry[i].depth == 5.0);
            let normal = (0..samples).map(|s| -ray(s).dir.as_dvec3()).sum::<DVec3>() / n;
            assert!(close(aovs.normal[i], normal));
        }
        // Far from the middle, the depth is much less than the distance.
        assert!(aovs.depth[0] < 4.2);
    }
}

#[test]
fn misses_are_empty_and_unknown_albedos_give_no_buffer() {
    let options = RenderOptions::default().aovs();
    let aovs = layers(&Wall, CFG, options).aovs.unwrap();
    let last = aovs.depth.len() - 1;
    assert_eq!((aovs.depth[last], aovs.normal[last]), (0.0, Vec3::ZERO));
    assert!(aovs.albedo[last] == Vec3::ZERO && aovs.albedo[0] != Vec3::ZERO);
    assert!((aovs.depth[0] - 2.0).abs() < 1e-5);
    // The lower part shows misses only.
    let region = Region {
        x: 0,
        y: 38,
        width: 70,
        height: 2,
    };
    for options in [options, options.bloom(BloomConfig::default())] {
        let aovs = layers(&Wall, CFG, options.region(region)).aovs.unwrap();
        assert!(aovs.albedo.is_empty() && aovs.validate().is_ok());
    }
}

/// Must not be called at all.
struct Untouched;

impl Scene for Untouched {
    fn name(&self) -> &'static str {
        "untouched"
    }
    fn description(&self) -> &'static str {
        "panics"
    }
    fn camera(&self, _: f32) -> Camera {
        panic!("camera")
    }
    fn prepare_frame(&self, _: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        panic!("prepare_frame")
    }
    fn trace_primary(&self, _: &Ray, _: f32) -> Option<Hit> {
        panic!("trace_primary")
    }
    fn shade_beauty(&self, _: &Ray, _: Option<&Hit>, _: f32) -> Vec3 {
        panic!("shade_beauty")
    }
    fn shade_clay(&self, _: &Ray, _: Option<&Hit>, _: f32) -> f32 {
        panic!("shade_clay")
    }
}

#[test]
fn invalid_options_stop_before_the_scene() {
    let new = RenderOptions::default;
    let glow = |change: fn(&mut BloomConfig)| {
        let mut bloom = BloomConfig::default();
        change(&mut bloom);
        new().bloom(bloom)
    };
    let ev = |ev100| new().exposure(ExposureSettings { ev100 });
    for options in [
        new().moving_camera(),
        new().lens_every_sample(),
        new().lens(Lens::from_f_stop(50.0, 2.0).focused_at(-1.0)),
        ev(f32::NAN),
        ev(65.0),
        new().exposure(ExposureSettings::from_camera(2.0, 0.0, 100.0)),
        glow(|b| b.intensity = 1.1),
        glow(|b| b.intensity = f32::NAN),
        glow(|b| b.scatter = -0.1),
        glow(|b| b.levels = 0),
        glow(|b| b.levels = 13),
    ] {
        let error = try_render_layers(&Untouched, &CpuRayonBackend, CFG, options).unwrap_err();
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::InvalidInput,
            "{options:?}"
        );
    }
    // These have no place in the output of the plain call.
    for options in [new().hdr(), new().aovs()] {
        assert!(try_render_with(&Untouched, &CpuRayonBackend, CFG, options).is_err());
    }
}

/// A file in the directory for tests, removed at the end.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let name = format!("hdr-{}-{name}", std::process::id());
        Self(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name))
    }
    fn read(&self) -> Vec<u8> {
        fs::read(&self.0).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn read_png16(file: &Scratch) -> (png::Info<'static>, Vec<u16>) {
    let decoder = png::Decoder::new(fs::File::open(&file.0).unwrap());
    let mut reader = decoder.read_info().unwrap();
    let mut bytes = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut bytes).unwrap();
    let codes = bytes
        .chunks_exact(2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]));
    (reader.info().clone(), codes.collect())
}

/// `n` values from 0 to 1 in all channels.
fn gradient(n: u32) -> HdrImage {
    HdrImage {
        width: n / 4,
        height: 4,
        rgb: (0..n)
            .map(|i| Vec3::splat(i as f32 / (n - 1) as f32))
            .collect(),
    }
}

#[test]
fn a_16_bit_png_keeps_every_step_of_a_gradient() {
    let file = Scratch::new("gradient.png");
    // Many more steps than 8 bits have.
    let image = gradient(8192);
    image.save_png16(&file.0, Png16::Srgb).unwrap();
    let (info, codes) = read_png16(&file);
    assert_eq!((info.width, info.height), (2048, 4));
    assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
    assert!(info.srgb.is_some());
    for (i, (code, c)) in codes.chunks_exact(3).zip(&image.rgb).enumerate() {
        assert_eq!(code, [code[0]; 3]);
        assert!(
            i == 0 || code[0] > codes[3 * i - 3],
            "a step is gone at {i}"
        );
        // Back to linear, to within half a step of 16 bits.
        let back = |code: f64| {
            let v = code / 65535.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                f64::from(symplect3d::math::portable::powf(
                    ((v + 0.055) / 1.055) as f32,
                    2.4,
                ))
            }
        };
        let step = back(f64::from(code[0]) + 1.0) - back(f64::from(code[0]));
        let error = (back(f64::from(code[0])) - f64::from(c.x)).abs();
        assert!(error < 0.6 * step.abs() + 3e-7, "{i}: {error}");
    }
    assert_eq!((codes[0], codes[codes.len() - 1]), (0, u16::MAX));

    // Values beyond the range are clipped.
    let wide = HdrImage {
        width: 1,
        height: 1,
        rgb: vec![Vec3::new(-0.5, 7.0, 0.5)],
    };
    wide.save_png16(&file.0, Png16::Srgb).unwrap();
    assert_eq!(read_png16(&file).1[..2], [0, u16::MAX]);
}

#[test]
fn a_pq_png_has_the_published_codes_and_names_its_color_space() {
    let file = Scratch::new("pq.png");
    let image = HdrImage {
        width: 5,
        height: 1,
        rgb: [0.0, 1.0, 100.0 / 203.0, 1000.0 / 203.0, 1e6]
            .map(Vec3::splat)
            .to_vec(),
    };
    let encoding = Png16::Rec2020Pq { white: 203.0 };
    image.save_png16(&file.0, encoding).unwrap();
    let (info, codes) = read_png16(&file);
    assert!(info.srgb.is_none());
    // ITU-R BT.2408 gives 58% for 203 cd/m², 51% for 100 and 75% for 1000.
    for (code, signal) in codes
        .chunks_exact(3)
        .zip([0.0, 0.5807, 0.5081, 0.7518, 1.0])
    {
        for &c in code {
            assert!(
                (f64::from(c) / 65535.0 - signal).abs() < 1e-4,
                "{code:?} {signal}"
            );
        }
    }
    let bytes = file.read();
    let at = bytes.windows(4).position(|b| b == b"cICP").unwrap();
    assert_eq!(bytes[at + 4..at + 8], [9, 16, 0, 1]);
    assert!(at < bytes.windows(4).position(|b| b == b"IDAT").unwrap());
    // Red of Rec.709 lies inside the wider primaries.
    let red = HdrImage {
        width: 1,
        height: 1,
        rgb: vec![Vec3::X],
    };
    red.save_png16(&file.0, encoding).unwrap();
    let codes = read_png16(&file).1;
    assert!(codes[0] > codes[1] && codes[1] > codes[2] && codes[2] > 0);
    for white in [0.0, -1.0, f32::NAN, 10_001.0] {
        assert!(red.save_png16(&file.0, Png16::Rec2020Pq { white }).is_err());
    }
}

/// Values of many sizes with signs.
fn mixed() -> HdrImage {
    let value = |i: u32| (i % 13) as f32 * f32::from_bits((40 + i % 170) << 23) - 1e-3;
    let color = |i| Vec3::new(value(i), value(3 * i + 1), value(7 * i + 2));
    HdrImage {
        width: 31,
        height: 17,
        rgb: (0..31 * 17).map(color).collect(),
    }
}

#[test]
fn a_radiance_file_keeps_about_a_percent() {
    let file = Scratch::new("mixed.hdr");
    let mut image = mixed();
    image.rgb[5] = Vec3::splat(f32::MAX);
    image.rgb[6] = Vec3::splat(1.0);
    image.save_hdr(&file.0).unwrap();
    let bytes = file.read();
    let header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 17 +X 31\n";
    assert_eq!(bytes[..header.len()], header[..]);
    let pixels = &bytes[header.len()..];
    assert_eq!(pixels.len(), image.rgb.len() * 4);
    // 1 is half of 2^1.
    assert_eq!(pixels[24..28], [128, 128, 128, 129]);
    for (p, c) in pixels.chunks_exact(4).zip(&image.rgb) {
        let c = c.as_dvec3().max(DVec3::ZERO);
        let unit = f64::from_bits((1023 + u64::from(p[3]) - 128 - 8) << 52);
        let largest = c.max_element();
        if largest > 1e38 {
            assert_eq!(p, [255; 4]);
            continue;
        }
        for (k, &mantissa) in p[..3].iter().enumerate() {
            let error = (f64::from(mantissa) * unit - c[k]).abs();
            assert!(error <= largest / 127.0 + 1e-32, "{p:?} {c}");
        }
    }
}

/// Channel names and the values of each, from a file of floats without compression.
fn read_exr(bytes: &[u8]) -> ([u32; 2], Vec<(String, Vec<f32>)>) {
    let int = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let text = |at: usize| {
        let end = at + bytes[at..].iter().position(|&b| b == 0).unwrap();
        (String::from_utf8(bytes[at..end].to_vec()).unwrap(), end + 1)
    };
    assert_eq!((int(0), int(4)), (20_000_630, 2));
    let (mut at, mut names, mut size) = (8, Vec::new(), [0; 2]);
    while bytes[at] != 0 {
        let (name, next) = text(at);
        let (kind, next) = text(next);
        let (len, value) = (int(next) as usize, next + 4);
        match (&name[..], &kind[..]) {
            ("channels", "chlist") => {
                let mut c = value;
                while bytes[c] != 0 {
                    let (channel, next) = text(c);
                    assert_eq!([int(next), int(next + 8), int(next + 12)], [2, 1, 1]);
                    names.push(channel);
                    c = next + 16;
                }
                assert_eq!(c + 1, value + len);
            }
            ("compression", _) => assert_eq!(bytes[value], 0),
            ("dataWindow", "box2i") => size = [int(value + 8) + 1, int(value + 12) + 1],
            _ => (),
        }
        at = value + len;
    }
    assert!(names.is_sorted());
    let ([w, h], table) = (size.map(|n| n as usize), at + 1);
    let mut channels: Vec<_> = names.into_iter().map(|name| (name, Vec::new())).collect();
    let mut end = table + 8 * h;
    for y in 0..h {
        // Each offset names the place of its row.
        assert_eq!(
            (int(table + 8 * y) as usize, int(table + 8 * y + 4)),
            (end, 0)
        );
        assert_eq!(
            (int(end), int(end + 4) as usize),
            (y as u32, 4 * w * channels.len())
        );
        end += 8;
        for (_, values) in &mut channels {
            values.extend((0..w).map(|x| f32::from_bits(int(end + 4 * x))));
            end += 4 * w;
        }
    }
    assert_eq!(end, bytes.len());
    (size, channels)
}

#[test]
fn exr_files_keep_every_bit() {
    let file = Scratch::new("mixed.exr");
    let image = mixed();
    image.save_exr(&file.0).unwrap();
    let (size, channels) = read_exr(&file.read());
    assert_eq!(size, [31, 17]);
    for ((name, values), (expected, k)) in channels.iter().zip([("B", 2), ("G", 1), ("R", 0)]) {
        assert_eq!(name, expected);
        assert!(values
            .iter()
            .zip(&image.rgb)
            .all(|(a, c)| a.to_bits() == c[k].to_bits()));
    }

    let mut aovs = layers(&Wall, CFG, RenderOptions::default().aovs())
        .aovs
        .unwrap();
    aovs.save_exr(&file.0).unwrap();
    let (size, channels) = read_exr(&file.read());
    assert_eq!(size, [CFG.width, CFG.height]);
    let names: Vec<_> = channels.iter().map(|(name, _)| &name[..]).collect();
    let mut expected = vec!["Z", "albedo.B", "albedo.G", "albedo.R"];
    expected.extend(["normal.X", "normal.Y", "normal.Z", "variance.V"]);
    assert_eq!(names, expected);
    assert!(channels[0].1 == aovs.depth && channels[7].1 == aovs.variance);
    let part = |v: &[Vec3], k: usize| v.iter().map(|c| c[k]).collect::<Vec<_>>();
    for k in 0..3 {
        assert_eq!(channels[3 - k].1, part(&aovs.albedo, k));
        assert_eq!(channels[4 + k].1, part(&aovs.normal, k));
    }
    aovs.albedo.clear();
    aovs.save_exr(&file.0).unwrap();
    assert_eq!(read_exr(&file.read()).1.len(), 5);
}

#[test]
fn broken_images_do_not_replace_a_file() {
    let file = Scratch::new("kept");
    fs::write(&file.0, "old").unwrap();
    let mut wrong_size = mixed();
    wrong_size.rgb.pop();
    let mut not_a_number = mixed();
    not_a_number.rgb[40].y = f32::NAN;
    for image in [&wrong_size, &not_a_number] {
        assert!(image.save_png16(&file.0, Png16::Srgb).is_err());
        assert!(image.save_hdr(&file.0).is_err());
        assert!(image.save_exr(&file.0).is_err());
    }
    let new = || {
        layers(&Wall, CFG, RenderOptions::default().aovs())
            .aovs
            .unwrap()
    };
    let (mut short, mut infinite) = (new(), new());
    short.depth.pop();
    infinite.variance[3] = f32::INFINITY;
    assert!(short.save_exr(&file.0).is_err() && infinite.save_exr(&file.0).is_err());
    assert_eq!(file.read(), b"old");
}

#[test]
fn exposure_keeps_a_finite_image_finite() {
    let image = HdrImage {
        width: 1,
        height: 1,
        rgb: vec![Vec3::new(f32::MAX, -f32::MAX, 0.25)],
    };
    let exposure = ExposureSettings { ev100: -1.0 };
    let gain = exposure.multiplier();
    assert!(gain > 1.0);
    let exposed = image.expose(exposure).unwrap();
    assert_eq!(exposed.rgb[0], Vec3::new(f32::MAX, -f32::MAX, 0.25 * gain));
    // What was not finite before is left as it was.
    let lamp = HdrImage {
        rgb: vec![Vec3::new(f32::INFINITY, f32::NEG_INFINITY, 0.0)],
        ..image
    };
    assert_eq!(lamp.expose(exposure).unwrap().rgb, lamp.rgb);
}
