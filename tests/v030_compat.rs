//! Downstream code and CLI files frozen at v0.3.0 (02f20da7fcde552f25ce2145ee712f163c59c13a).
//! Keep the consumer independent of new fields, variants and optional trait methods.
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::Camera;
use symplect3d::color::ToneMapper;
use symplect3d::glam::Vec3;
use symplect3d::hdr::AovBuffers;
use symplect3d::math::Ray;
use symplect3d::qa::QaReport;
use symplect3d::render::{
    render_dual, try_render_layers, DualRenderOutput, ImageBuffer, PixelGeometry, Region,
    RenderConfig, RenderOptions, SampleId, Scene, SceneFrame, TimelineSchedule,
};
use symplect3d::sampling::SamplePattern;
use symplect3d::scenes::BuiltinScene;
use symplect3d::sdf::Hit;

#[test]
fn builtin_names_aliases_and_cuts() {
    use BuiltinScene::{SnowShoreMacro, SunsetPoleClouds};
    assert_eq!(BuiltinScene::all(), &[SunsetPoleClouds, SnowShoreMacro]);
    for &scene in BuiltinScene::all() {
        // Adding a variant breaks exhaustive matches in user code.
        let (name, alias) = match scene {
            SunsetPoleClouds => ("sunset_pole_clouds", "pole"),
            SnowShoreMacro => ("snow_shore_macro", "shore"),
        };
        assert_eq!(BuiltinScene::from_name(name), Some(scene));
        assert_eq!(BuiltinScene::from_name(alias), Some(scene));
        assert_eq!(scene.name(), name);
        let built: Box<dyn Scene> = scene.build();
        assert_eq!(built.name(), name);
    }

    let schedule = TimelineSchedule::default_30s();
    assert_eq!((schedule.fps, schedule.total_frames), (30, 900));
    for (cut, clay) in [(240, true), (390, false), (630, true), (750, false)] {
        assert_eq!(schedule.is_clay_frame(cut - 1), !clay);
        assert_eq!(schedule.is_clay_frame(cut), clay);
    }
}

struct Card(AtomicUsize);

impl Scene for Card {
    fn name(&self) -> &'static str {
        "card"
    }
    fn description(&self) -> &'static str {
        "A red card two meters from the camera"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 45.0)
    }
    fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
        assert_eq!(time, 0.5);
        self.0.fetch_add(1, Ordering::Relaxed);
        Some(Hit {
            t: 2.0,
            position: ray.at(2.0),
            normal: Vec3::NEG_Z,
            surface_id: 7,
        })
    }
    fn shade_beauty(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> Vec3 {
        assert_eq!(hit.unwrap().surface_id, 7);
        Vec3::X
    }
    fn shade_clay(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        assert_eq!(hit.unwrap().surface_id, 7);
        0.25
    }
}

// Only the two methods required of a prepared frame at the tag.
struct Frame<'a>(&'a Card);

impl SceneFrame for Frame<'_> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        self.0.trace_primary(ray, 0.5)
    }
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        self.0.shade_pair(ray, hit, 0.5)
    }
}

#[test]
fn custom_scene_and_frame_use_the_original_defaults() {
    let card = Card(AtomicUsize::new(0));
    let cfg = RenderConfig {
        width: 1,
        height: 1,
        frame: 15,
        fps: 30,
        samples: 1,
    };
    let backend = CpuRayonBackend::new();
    let pair = render_dual(&card, &backend, cfg);
    assert_eq!(card.0.load(Ordering::Relaxed), 1);
    let qa = QaReport::evaluate(card.name(), cfg.frame, &pair);
    assert!(qa.pass, "{}", qa.to_json());
    assert_eq!(qa.geometry_parity_mismatch_px, 0);
    assert_eq!(qa.clay_max_chroma_diff, 0);
    assert_eq!(qa.clay_non_neutral_px, 0);

    let frame: &dyn SceneFrame = &Frame(&card);
    let ray = Ray::new(Vec3::ZERO, Vec3::Z);
    let id = SampleId {
        x: 0,
        y: 0,
        sample: 0,
    };
    let mut hits = [None];
    frame.trace_samples(&[ray], &[id], &mut hits);
    assert_eq!(
        frame.shade_sample(&ray, hits[0].as_ref(), id),
        (Vec3::X, 0.25)
    );

    // RenderOptions and AovBuffers were already non-exhaustive at the tag.
    let defaults = RenderOptions::default();
    assert!(defaults.region.is_none() && defaults.shutter.is_none());
    assert!(defaults.lens.is_none() && !defaults.lens_every_sample && !defaults.moving_camera);
    assert!(defaults.exposure.is_none() && defaults.bloom.is_none());
    assert!(defaults.adaptive.is_none() && defaults.denoise.is_none());
    assert!(!defaults.clay_behind && !defaults.hdr && !defaults.aovs);
    assert_eq!(defaults.pattern, SamplePattern::Halton);
    assert_eq!(defaults.tone_mapper, ToneMapper::Legacy);
    let region = Region {
        x: 0,
        y: 0,
        width: 1,
        height: 1,
    };
    let options = defaults.region(region).hdr().aovs();
    assert_eq!(options.region, Some(region));
    assert!(options.hdr && options.aovs);
    let layers = try_render_layers(&card, &backend, cfg, options).unwrap();
    assert_eq!(layers.beauty_hdr.unwrap().rgb, [Vec3::X]);
    assert_eq!(layers.clay_hdr.unwrap().rgb, [Vec3::splat(0.25)]);
    let aovs: AovBuffers = layers.aovs.unwrap();
    aovs.validate().unwrap();
    assert_eq!((aovs.width, aovs.height), (1, 1));
    assert!(aovs.albedo.is_empty());
    assert_eq!(aovs.normal, [Vec3::NEG_Z]);
    assert_eq!(aovs.depth, [2.0]);
    assert_eq!(aovs.variance, [0.0]);
    assert_eq!(aovs.clay_variance, [0.0]);

    let DualRenderOutput {
        beauty,
        clay,
        geometry,
        geometry_hash,
    } = layers.pair;
    let ImageBuffer { width, height, rgb } = beauty;
    assert_eq!((width, height), (1, 1));
    assert_eq!(rgb, pair.beauty.rgb);
    assert_eq!(clay.rgb, pair.clay.rgb);
    let PixelGeometry { surface_id, depth } = geometry[0];
    assert_eq!(surface_id, 7);
    assert_eq!(depth.to_bits(), 2.0_f32.to_bits());
    assert_eq!(geometry_hash, pair.geometry_hash);
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(scene: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let name = format!(
            "symplect3d-v030-{scene}-{}-{stamp}-{id}",
            std::process::id()
        );
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn run(&self, args: &[&str]) {
        let output = Command::new(env!("CARGO_BIN_EXE_symplect3d"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn check(&self, file: &str, expected: u64) {
        let path = self.0.join(file);
        let bytes = fs::read(&path).unwrap();
        // FNV-1a over the complete file, including headers and JSON formatting.
        let actual = bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &byte| {
            (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        });
        assert_eq!(actual, expected, "{}: {actual:#018x}", path.display());
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Recorded with cargo build --locked --release at the tag, default CPU features,
// Rust 1.101.0 on aarch64-apple-darwin. See also tests/scenes.rs for raw geometry.
#[test]
fn builtin_png_and_qa_bytes_match_v030() {
    for (scene, beauty, clay, qa) in [
        (
            "sunset_pole_clouds",
            0x49c3_2120_7c89_b015,
            0xb2f9_1724_969d_652a,
            0xf261_b4f1_92d1_1edf,
        ),
        (
            "snow_shore_macro",
            0xa22c_5a83_7cd6_c54b,
            0xdc9c_849d_f99d_9bd1,
            0x232b_ed77_27d1_49d4,
        ),
    ] {
        let dir = Scratch::new(scene);
        dir.run(&[
            "render",
            "--scene",
            scene,
            "--pass",
            "both",
            "--width",
            "640",
            "--height",
            "360",
            "--frame",
            "0",
            "--samples",
            "1",
            "--out",
            ".",
            "--qa-json",
            "qa.json",
        ]);
        dir.check("beauty_0000.png", beauty);
        dir.check("clay_0000.png", clay);
        dir.check("qa.json", qa);
    }
}

#[test]
fn ambience_wav_bytes_match_v030() {
    for (scene, seconds, expected) in [
        ("sunset_pole_clouds", "3", 0x512c_9a75_066b_f4a7),
        ("sunset_pole_clouds", "30", 0x2fb0_8575_d244_dcfa),
        ("snow_shore_macro", "3", 0x9e7f_5a75_d5c6_f6d1),
        ("snow_shore_macro", "30", 0xaa7b_8ce8_f55f_9517),
    ] {
        let dir = Scratch::new(scene);
        let file = format!("{seconds}.wav");
        dir.run(&[
            "audio",
            "--scene",
            scene,
            "--duration",
            seconds,
            "--out",
            &file,
        ]);
        dir.check(&file, expected);
    }
}
