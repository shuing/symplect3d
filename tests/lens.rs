//! The thin lens and the moving camera, first ray by ray and then in rendered pictures.
use std::num::NonZeroU32;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::{Camera, Lens};
use symplect3d::glam::{DVec3, Vec2, Vec3};
use symplect3d::hdr::HdrImage;
use symplect3d::math::Ray;
use symplect3d::render::{
    try_render_dual, try_render_layers, try_render_with, Region, RenderConfig, RenderLayers,
    RenderOptions, Scene,
};
use symplect3d::scenes::BuiltinScene;
use symplect3d::sdf::Hit;

const LENS: Lens = Lens {
    aperture_radius: 0.05,
    focus_distance: 3.0,
    blades: 0,
    blade_rotation: 0.0,
};

/// Points of the unit square, with its corners and edges.
fn square(n: u32) -> impl Iterator<Item = (f32, f32)> {
    let at = move |i: u32| i as f32 / (n - 1) as f32;
    (0..n * n).map(move |i| (at(i % n), at(i / n)))
}

fn slanted() -> Camera {
    Camera::look_at(
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::new(0.2, 0.4, -0.3),
        Vec3::Y,
        40.0,
    )
}

/// Where `ray` crosses the plane at `depth`, as a pixel of the pinhole picture, in f64.
fn pixel_at(camera: &Camera, ray: &Ray, depth: f64, [w, h]: [f64; 2]) -> [f64; 2] {
    let [forward, right, up] = [camera.forward, camera.right, camera.up].map(|v| v.as_dvec3());
    let from: DVec3 = ray.origin.as_dvec3() - camera.position.as_dvec3();
    let dir = ray.dir.as_dvec3();
    let p = from + dir * ((depth - from.dot(forward)) / dir.dot(forward));
    let half = f64::from(camera.tan_half_fov) * p.dot(forward);
    [
        0.5 * w + 0.5 * h * p.dot(right) / half,
        0.5 * h - 0.5 * h * p.dot(up) / half,
    ]
}

#[test]
fn all_rays_of_an_image_point_meet_at_the_focus_depth() {
    let camera = slanted();
    let mut worst = 0.0_f64;
    for lens in [LENS, LENS.with_blades(5, 0.3), LENS.focused_at(1.7)] {
        // The corners show that the depth counts, not the distance along the ray.
        for (px, py) in [(0, 0), (639, 0), (320, 180), (77, 359), (639, 359)] {
            for on_lens in square(9) {
                let jitter = (0.25, 0.75);
                let ray = camera.ray_with_lens(px, py, 640, 360, jitter, &lens, on_lens);
                let depth = f64::from(lens.focus_distance);
                let [x, y] = pixel_at(&camera, &ray, depth, [640.0, 360.0]);
                let (dx, dy) = (x - f64::from(px) - 0.25, y - f64::from(py) - 0.75);
                worst = worst.max(dx.abs()).max(dy.abs());
            }
        }
    }
    assert!(worst < 1e-4, "{worst} px");
}

#[test]
fn rays_at_twice_the_focus_depth_miss_by_the_thin_lens_circle() {
    let camera = slanted();
    let [w, h] = [640.0, 360.0];
    for focus in [0.8, 3.0] {
        let lens = LENS.focused_at(focus);
        // In the plane in focus, the cone from the opening to a point at twice the depth has
        // half the width of the opening.
        let pixel = 2.0 * f64::from(focus) * f64::from(camera.tan_half_fov) / h;
        let diameter = f64::from(lens.aperture_radius) / pixel;
        let mut widest = 0.0_f64;
        for on_lens in square(33) {
            let ray = camera.ray_with_lens(500, 60, 640, 360, (0.5, 0.5), &lens, on_lens);
            let [x, y] = pixel_at(&camera, &ray, 2.0 * f64::from(focus), [w, h]);
            let (dx, dy) = (x - 500.5, y - 60.5);
            widest = widest.max(2.0 * (dx * dx + dy * dy).sqrt());
        }
        assert!(
            (widest / diameter - 1.0).abs() < 0.001,
            "{widest} {diameter}"
        );
    }
}

#[test]
fn a_closed_lens_and_its_center_give_the_bits_of_the_pinhole() {
    let bits = |ray: Ray| [ray.origin, ray.dir].map(|v| v.to_array().map(f32::to_bits));
    let camera = slanted();
    for (px, py) in [(0, 0), (13, 7), (63, 35)] {
        let jitter = (0.31, 0.87);
        let pinhole = bits(camera.ray(px, py, 64, 36, jitter));
        let center = camera.ray_with_lens(px, py, 64, 36, jitter, &LENS, (0.5, 0.5));
        assert_eq!(bits(center), pinhole);
        let closed = Lens {
            aperture_radius: 0.0,
            ..LENS
        };
        let ray = camera.ray_with_lens(px, py, 64, 36, jitter, &closed, (0.1, 0.9));
        assert_eq!(bits(ray), pinhole);
        // Focused at infinity, the rays are parallel.
        let far = LENS.focused_at(f32::INFINITY);
        let ray = camera.ray_with_lens(px, py, 64, 36, jitter, &far, (0.1, 0.9));
        assert_eq!(bits(ray)[1], pinhole[1]);
        assert_ne!(bits(ray)[0], pinhole[0]);
    }
}

#[test]
fn points_fill_the_opening_evenly_and_stay_inside() {
    for blades in [0, 3, 5, 6, 9, 16] {
        let lens = LENS.with_blades(blades, 0.4);
        let r = lens.aperture_radius;
        // Shares of the area in rings and in sectors, by the middles of a fine grid.
        let n = 400;
        let (mut rings, mut sectors) = ([0; 4], [0; 5]);
        // Distance from the center, as a part of the distance to the edge in that direction.
        let reach = |p: Vec2| {
            if blades == 0 {
                return p.length() / r;
            }
            let half = std::f32::consts::PI / f32::from(blades);
            let edge = |i: u8| {
                let angle = f64::from(0.4 + half * (2.0 * f32::from(i) + 1.0));
                p.x * portable_cos(angle) + p.y * portable_cos(angle - 0.5 * std::f64::consts::PI)
            };
            let apothem = r * portable_cos(f64::from(half));
            (0..blades).map(edge).fold(0.0, f32::max) / apothem
        };
        for i in 0..n * n {
            let at = |i: u32| (i as f32 + 0.5) / n as f32;
            let p = lens.point((at(i % n), at(i / n)));
            let part = reach(p);
            assert!(part <= 1.0 + 1e-5, "{blades}: {part}");
            rings[((part * part * 4.0) as usize).min(3)] += 1;
            // Sectors of a polygon with 5 corners have equal areas, those of others do not.
            if blades == 0 || blades == 5 {
                let ahead = |k: f64| {
                    let angle = 0.4 + k * std::f64::consts::TAU / 5.0;
                    // The side of the ray at this angle on which the point lies.
                    p.y * portable_cos(angle)
                        - p.x * portable_cos(angle - 0.5 * std::f64::consts::PI)
                        >= 0.0
                };
                let sector = (0..5).find(|&k| ahead(k.into()) && !ahead(f64::from(k + 1)));
                sectors[sector.unwrap() as usize] += 1;
            }
        }
        let even = |counts: &[i32]| {
            let mean = f64::from(n * n) / counts.len() as f64;
            counts
                .iter()
                .all(|&c| (f64::from(c) / mean - 1.0).abs() < 0.02)
        };
        assert!(even(&rings), "{blades}: {rings:?}");
        assert!(sectors == [0; 5] || even(&sectors), "{blades}: {sectors:?}");
    }
}

fn portable_cos(x: f64) -> f32 {
    symplect3d::math::portable::cos(x as f32)
}

#[test]
fn lenses_outside_the_ranges_are_rejected() {
    let with = |change: fn(&mut Lens)| {
        let mut lens = LENS;
        change(&mut lens);
        lens.validate()
    };
    assert!(with(|_| ()).is_ok() && with(|l| l.focus_distance = f32::INFINITY).is_ok());
    assert!(with(|l| l.aperture_radius = -0.1).is_err());
    assert!(with(|l| l.aperture_radius = f32::NAN).is_err());
    assert!(with(|l| l.aperture_radius = f32::INFINITY).is_err());
    assert!(with(|l| l.focus_distance = 0.0).is_err());
    assert!(with(|l| l.focus_distance = -1.0).is_err());
    assert!(with(|l| l.focus_distance = f32::NAN).is_err());
    assert!(with(|l| l.focus_distance = 1e-30).is_err());
    assert!(with(|l| l.blades = 1).is_err() && with(|l| l.blades = 17).is_err());
    assert!(with(|l| l.blade_rotation = f32::NAN).is_err());
    assert!(Lens::from_f_stop(50.0, 0.0).validate().is_err());
    let normal = Lens::from_f_stop(50.0, 2.0);
    assert!(normal.validate().is_ok() && (normal.aperture_radius - 0.0125).abs() < 1e-9);
}

#[test]
fn a_camera_can_look_at_any_finite_point() {
    let look = |from, to| Camera::look_at(from, to, Vec3::Y, 45.0);
    // The squares of these distances overflow.
    for far in [1e19, 1e20, 1e38, f32::MAX] {
        for (axis, sign) in [(0, 1.0), (0, -1.0), (2, 1.0), (2, -1.0)] {
            let mut to = Vec3::ZERO;
            to[axis] = sign * far;
            let camera = look(Vec3::new(0.0, 1.0, 0.0), to);
            assert!((camera.forward[axis] - sign).abs() < 1e-6, "{to}");
            assert!(camera.forward.is_normalized() && camera.right.is_normalized());
            assert!(camera.ray(3, 4, 16, 9, (0.5, 0.5)).dir.is_normalized());
        }
    }
    // The difference itself overflows.
    let apart = look(Vec3::splat(-f32::MAX), Vec3::splat(f32::MAX));
    assert!((apart.forward - Vec3::splat(1.0 / 3.0_f32.sqrt())).length() < 1e-6);
    // An up vector may be long, too.
    let up = Camera::look_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y * 1e25, 45.0);
    assert!((up.up - Vec3::Y).length() < 1e-6);
    // These keep the documented fallback.
    for to in [Vec3::ONE, Vec3::ONE + 1e-30, Vec3::NAN, Vec3::INFINITY] {
        assert_eq!(look(Vec3::ONE, to).forward, Vec3::NEG_Z, "{to}");
    }
}

/// Bright discs that face the camera, on black.
struct Lights {
    /// Center and radius.
    discs: Vec<(Vec3, f32)>,
    /// Speed of the camera to the right in m/s.
    speed: f32,
}

impl Scene for Lights {
    fn name(&self) -> &'static str {
        "lights"
    }
    fn description(&self) -> &'static str {
        "discs that face the camera"
    }
    fn camera(&self, time: f32) -> Camera {
        let x = Vec3::X * (self.speed * time);
        Camera::look_at(x, x + Vec3::NEG_Z, Vec3::Y, 40.0)
    }
    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        let hit = |(i, &(center, radius)): (usize, &(Vec3, f32))| {
            let t = (center.z - ray.origin.z) / ray.dir.z;
            let position = ray.origin + ray.dir * t;
            ((position - center).length() < radius).then_some(Hit {
                t,
                position,
                normal: Vec3::Z,
                surface_id: i as u16 + 1,
            })
        };
        let hits = self.discs.iter().enumerate().filter_map(hit);
        hits.min_by(|a, b| a.t.total_cmp(&b.t))
    }
    fn shade_beauty(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> Vec3 {
        hit.map_or(Vec3::ZERO, |_| Vec3::splat(20.0))
    }
    fn shade_clay(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        hit.map_or(0.0, |_| 0.6)
    }
}

const CFG: RenderConfig = RenderConfig {
    width: 200,
    height: 120,
    frame: 30,
    fps: 30,
    samples: 128,
};

fn layers(scene: &dyn Scene, cfg: RenderConfig, options: RenderOptions) -> RenderLayers {
    try_render_layers(scene, &CpuRayonBackend, cfg, options).unwrap()
}

/// Center and standard deviations of the light in x and y, in pixels.
fn spread(image: &HdrImage) -> ([f64; 2], [f64; 2]) {
    let (mut sum, mut first, mut second) = (0.0, [0.0; 2], [0.0; 2]);
    for (i, c) in image.rgb.iter().enumerate() {
        let i = i as u32;
        let at = [i % image.width, i / image.width].map(|x| f64::from(x) + 0.5);
        let light = f64::from(c.x);
        sum += light;
        for k in 0..2 {
            first[k] += light * at[k];
            second[k] += light * at[k] * at[k];
        }
    }
    let mean = first.map(|x| x / sum);
    let deviation = [0, 1].map(|k| (second[k] / sum - mean[k] * mean[k]).sqrt());
    (mean, deviation)
}

/// Height of a pixel in m at `depth`.
fn pixel_size(depth: f64) -> f64 {
    let tan = f64::from(
        Lights::camera(
            &Lights {
                discs: vec![],
                speed: 0.0,
            },
            0.0,
        )
        .tan_half_fov,
    );
    2.0 * depth * tan / f64::from(CFG.height)
}

#[test]
fn a_rendered_light_gets_the_thin_lens_circle_before_and_behind_the_focus() {
    let lens = Lens {
        aperture_radius: 0.25,
        ..LENS
    };
    // At twice the depth in focus, at two thirds of it and in focus, away from the axis.
    for (depth, tolerance) in [(6.0, 0.02), (2.0, 0.02), (3.0, 0.02)] {
        let radius = 1.5 * pixel_size(depth);
        let at = Vec3::new(0.05 * depth as f32, 0.02 * depth as f32, -depth as f32);
        let scene = Lights {
            discs: vec![(at, radius as f32)],
            speed: 0.0,
        };
        let options = RenderOptions::default().lens(lens).lens_every_sample();
        let image = layers(&scene, CFG, options.hdr()).beauty_hdr.unwrap();
        let (mean, deviation) = spread(&image);
        // The opening, seen in the plane in focus from the light.
        let focus = f64::from(lens.focus_distance);
        let circle = 0.5 * (1.0 - focus / depth).abs() / pixel_size(focus);
        // An even circle of diameter d has a deviation of d / 4 along each axis. The light
        // itself and the pixel, an even box, add their variances.
        let light = 2.0 * radius / pixel_size(depth);
        for deviation in deviation {
            let own = deviation * deviation - 1.0 / 12.0 - light * light / 16.0;
            let diameter = 4.0 * own.max(0.0).sqrt();
            let close = if circle > 0.0 {
                (diameter / circle - 1.0).abs() < tolerance
            } else {
                diameter < 0.5
            };
            assert!(close, "depth {depth}: {diameter} px instead of {circle}");
        }
        // The blur does not move the light.
        let (x, y) = (
            100.0 + 0.05 * depth / pixel_size(depth),
            60.0 - 0.02 * depth / pixel_size(depth),
        );
        assert!(
            (mean[0] - x).abs() < 0.15 && (mean[1] - y).abs() < 0.15,
            "{mean:?}"
        );
    }
}

#[test]
fn a_lens_keeps_the_geometry_of_the_pinhole_unless_asked_otherwise() {
    let cfg = RenderConfig {
        width: 64,
        height: 36,
        samples: 5,
        ..CFG
    };
    for scene in BuiltinScene::all() {
        let scene = scene.build();
        let lens = LENS.focused_at(4.0);
        let options = RenderOptions::default().lens(lens);
        let pinhole = try_render_dual(scene.as_ref(), &CpuRayonBackend, cfg).unwrap();
        let render =
            |options| try_render_with(scene.as_ref(), &CpuRayonBackend, cfg, options).unwrap();
        let blurred = render(options);
        assert_eq!(blurred.geometry_hash, pinhole.geometry_hash);
        assert_ne!(blurred.beauty.rgb, pinhole.beauty.rgb);
        assert_ne!(blurred.clay.rgb, pinhole.clay.rgb);
        assert!(blurred.clay.rgb.chunks_exact(3).all(|p| p == [p[0]; 3]));
        let every = render(options.lens_every_sample());
        assert_ne!(every.geometry_hash, pinhole.geometry_hash);
        // A closed lens is no lens.
        let closed = RenderOptions::default().lens(Lens {
            aperture_radius: 0.0,
            ..lens
        });
        let closed = render(closed.lens_every_sample());
        assert_eq!(closed.geometry_hash, pinhole.geometry_hash);
        assert_eq!(closed.beauty.rgb, pinhole.beauty.rgb);
        assert_eq!(closed.clay.rgb, pinhole.clay.rgb);
        // The rays of a region are those of the whole frame.
        let region = Region {
            x: 21,
            y: 9,
            width: 30,
            height: 20,
        };
        let part = render(options.region(region));
        for y in 0..20 {
            let whole = ((9 + y) * 64 + 21) * 3;
            let own = y * 30 * 3;
            assert_eq!(
                part.beauty.rgb[own..own + 90],
                blurred.beauty.rgb[whole..whole + 90]
            );
        }
    }
}

#[test]
fn a_moving_camera_blurs_by_the_way_of_the_picture() {
    let depth = 4.0;
    let radius = 1.5 * pixel_size(depth);
    let scene = Lights {
        discs: vec![(Vec3::new(9.0, 0.0, -depth as f32), radius as f32)],
        speed: 9.0,
    };
    for (samples, part) in [(64, 1), (16, 2)] {
        let cfg = RenderConfig { samples, ..CFG };
        let options = RenderOptions::default().shutter(NonZeroU32::new(part).unwrap());
        let still = layers(&scene, cfg, options.hdr());
        let moving = layers(&scene, cfg, options.moving_camera().hdr());
        // The first sample keeps the camera of the frame.
        assert_eq!(moving.pair.geometry_hash, still.pair.geometry_hash);
        let (still, moving) = (
            spread(&still.beauty_hdr.unwrap()),
            spread(&moving.beauty_hdr.unwrap()),
        );
        // The camera goes this far during the exposure, and the picture goes the other way.
        let way = 9.0 / 30.0 / f64::from(part) / pixel_size(depth);
        // The moments of the samples are s / n of the exposure.
        let n = f64::from(samples);
        let shift = still.0[0] - moving.0[0];
        assert!(
            (shift - way * (n - 1.0) / (2.0 * n)).abs() < 0.05,
            "{shift} of {way}"
        );
        let variance = moving.1[0] * moving.1[0] - still.1[0] * still.1[0];
        let blur = (12.0 * variance / (1.0 - 1.0 / (n * n))).sqrt();
        assert!((blur / way - 1.0).abs() < 0.03, "{blur} instead of {way}");
        assert!((moving.1[1] - still.1[1]).abs() < 0.05);
    }
}
