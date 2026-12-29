//! The path tracer against closed forms: white furnace, direct and indirect light, multiple
//! importance sampling, delta surfaces, colour bleeding and bit-exactness.
//!
//! `cargo test --test path -- --nocapture` prints the measured numbers.
use std::io::ErrorKind;

use glam::Vec3;
use rayon::prelude::*;
use symplect3d::backend::CpuRayonBackend;
use symplect3d::bvh::TriangleBvh;
use symplect3d::camera::Camera;
use symplect3d::envmap::EnvMap;
use symplect3d::material::Bsdf;
use symplect3d::math::portable::{cos, sin};
use symplect3d::math::Ray;
use symplect3d::path::{
    Light, Lighting, PathConfig, PathMaterial, PathScene, PathTracer, Strategy, MAX_DEPTH,
    SUN_ANGULAR_RADIUS,
};
use symplect3d::render::{RenderConfig, SampleId};
use symplect3d::sdf::Hit;

const PI: f32 = std::f32::consts::PI;
const STRATEGIES: [Strategy; 3] = [Strategy::Mis, Strategy::NextEvent, Strategy::Bsdf];

/// Triangles with one material each. The normal of a triangle `a, b, c` is that of
/// `(b - a) × (c - a)`.
struct Mesh {
    bvh: TriangleBvh,
    normals: Vec<Vec3>,
    materials: Vec<PathMaterial>,
}

/// The parallelogram with the corner `corner` and the edges `u` and `v`, facing `u × v`.
type Face = (Vec3, Vec3, Vec3, PathMaterial);

impl Mesh {
    fn new(faces: &[Face]) -> Self {
        let (mut positions, mut triangles) = (Vec::new(), Vec::new());
        let (mut normals, mut materials) = (Vec::new(), Vec::new());
        for &(corner, u, v, material) in faces {
            let first = positions.len() as u32;
            positions.extend([corner, corner + u, corner + u + v, corner + v]);
            triangles.push([first, first + 1, first + 2]);
            triangles.push([first, first + 2, first + 3]);
            normals.extend([u.cross(v).normalize(); 2]);
            materials.extend([material; 2]);
        }
        Self {
            bvh: TriangleBvh::new(&positions, &triangles).unwrap(),
            normals,
            materials,
        }
    }
}

impl PathScene for Mesh {
    fn intersect(&self, ray: &Ray, t_max: f32) -> Option<Hit> {
        let (t, triangle, _) = self.bvh.closest(ray, t_max)?;
        Some(Hit {
            t,
            position: ray.at(t),
            normal: self.normals[triangle as usize],
            surface_id: triangle as u16,
        })
    }

    fn occluded(&self, ray: &Ray, t_max: f32) -> bool {
        self.bvh.any(ray, t_max)
    }

    fn material(&self, hit: &Hit) -> PathMaterial {
        self.materials[usize::from(hit.surface_id)]
    }
}

/// One ball. `inward` turns its normal to the inside, for a closed room.
struct Ball {
    radius: f32,
    inward: bool,
    material: PathMaterial,
}

impl PathScene for Ball {
    fn intersect(&self, ray: &Ray, t_max: f32) -> Option<Hit> {
        let along = ray.origin.dot(ray.dir);
        let inside = self.radius * self.radius - (ray.origin - ray.dir * along).length_squared();
        if inside < 0.0 {
            return None;
        }
        let half = inside.sqrt();
        let t = [-along - half, -along + half]
            .into_iter()
            .find(|&t| t > 0.0 && t < t_max)?;
        let outward = ray.at(t).normalize();
        Some(Hit {
            t,
            position: outward * self.radius,
            normal: if self.inward { -outward } else { outward },
            surface_id: 0,
        })
    }

    fn material(&self, _: &Hit) -> PathMaterial {
        self.material
    }
}

fn layered(bsdf: Bsdf) -> PathMaterial {
    PathMaterial::Layered(bsdf)
}

/// Lambert: an index of 1 leaves no highlight.
fn matte(color: Vec3) -> PathMaterial {
    layered(Bsdf {
        base_color: color,
        ior: 1.0,
        ..Bsdf::default()
    })
}

fn uniform_sky(radiance: f32) -> EnvMap {
    EnvMap::from_pixels(32, 16, vec![Vec3::splat(radiance); 32 * 16]).unwrap()
}

/// A square of side `side` at height `y` about `(0, y, 0)`, facing down.
fn ceiling_lamp(y: f32, side: f32, radiance: Vec3) -> Light {
    Light::Quad {
        corner: Vec3::new(-0.5 * side, y, -0.5 * side),
        edge_u: Vec3::X * side,
        edge_v: Vec3::Z * side,
        radiance,
    }
}

fn config(strategy: Strategy, max_depth: u32) -> PathConfig {
    PathConfig {
        max_depth,
        strategy,
        ..PathConfig::default()
    }
}

/// The samples `0..samples` of the ray that `ray` makes for each of them. `key` picks other
/// random numbers.
fn paths<S: PathScene>(
    tracer: &PathTracer<S>,
    key: u32,
    samples: u32,
    ray: impl Fn(u32) -> Ray + Sync,
) -> Vec<Vec3> {
    (0..samples)
        .into_par_iter()
        .map(|sample| {
            let id = SampleId {
                x: key,
                y: 0,
                sample,
            };
            tracer.radiance(&ray(sample), id, 0)
        })
        .collect()
}

fn mean(values: &[Vec3]) -> Vec3 {
    let mut sum = [0.0_f64; 3];
    for value in values {
        for (total, channel) in sum.iter_mut().zip(value.to_array()) {
            *total += f64::from(channel);
        }
    }
    let [r, g, b] = sum.map(|total| (total / values.len() as f64) as f32);
    Vec3::new(r, g, b)
}

/// The variance of one sample, over the sum of the channels divided by 3.
fn variance(values: &[Vec3]) -> f64 {
    let grey: Vec<f64> = values
        .iter()
        .map(|v| f64::from(v.x + v.y + v.z) / 3.0)
        .collect();
    let mean = grey.iter().sum::<f64>() / grey.len() as f64;
    grey.iter().map(|g| (g - mean) * (g - mean)).sum::<f64>() / (grey.len() - 1) as f64
}

fn radiance_of<S: PathScene>(
    scene: &S,
    lighting: &Lighting,
    config: PathConfig,
    samples: u32,
    ray: &Ray,
) -> Vec3 {
    let tracer = PathTracer::new(scene, lighting, config).unwrap();
    mean(&paths(&tracer, 1, samples, |_| *ray))
}

#[track_caller]
fn assert_near(value: Vec3, expected: Vec3, relative: f32, what: &str) {
    let error = (value - expected).abs();
    let limit = expected.abs() * relative + Vec3::splat(1e-6);
    assert!(
        error.cmple(limit).all(),
        "{what}: {value} instead of {expected}"
    );
}

/// A ray straight down onto the floor point `(x, 0, z)` from `height`.
fn down(x: f32, z: f32, height: f32) -> Ray {
    Ray::new(Vec3::new(x, height, z), -Vec3::Y)
}

fn floor(material: PathMaterial) -> Face {
    let (u, v) = (Vec3::Z * 40.0, Vec3::X * 40.0);
    (Vec3::new(-20.0, 0.0, -20.0), u, v, material)
}

// ---------------------------------------------------------------------------------------
// White furnace

/// The mean radiance of a ball of `bsdf` under a uniform sky of 1, over its disk in the
/// picture. A surface that loses no energy gives 1.
fn furnace_ball(bsdf: Bsdf) -> f32 {
    let ball = Ball {
        radius: 1.0,
        inward: false,
        material: layered(bsdf),
    };
    let sky = Lighting::default().with_environment(uniform_sky(1.0));
    let tracer = PathTracer::new(&ball, &sky, PathConfig::default()).unwrap();
    let samples = 60_000;
    // Points of the disk on a spiral with equal areas.
    let values = paths(&tracer, 2, samples, |i| {
        let r = ((i as f32 + 0.5) / samples as f32).sqrt();
        let turn = 2.399_963 * (i % 10_007) as f32;
        Ray::new(Vec3::new(r * cos(turn), r * sin(turn), 3.0), -Vec3::Z)
    });
    let value = mean(&values);
    assert_near(value, Vec3::splat(value.x), 1e-5, "a white ball is grey");
    value.x
}

#[test]
fn white_furnace_ball() {
    for roughness in [0.05, 0.3, 0.7, 1.0] {
        let base = Bsdf {
            roughness,
            ..Bsdf::default()
        };
        let metal = Bsdf {
            metallic: 1.0,
            ..base
        };
        for (name, bsdf) in [("dielectric", base), ("metal", metal)] {
            let value = furnace_ball(bsdf);
            println!("furnace ball {name} roughness {roughness}: {value:.5}");
            assert!((value - 1.0).abs() < 0.01, "{name} {roughness}: {value}");
        }
    }
    let lambert = furnace_ball(Bsdf {
        ior: 1.0,
        ..Bsdf::default()
    });
    println!("furnace ball lambert: {lambert:.5}");
    assert!((lambert - 1.0).abs() < 1e-3, "{lambert}");
}

/// A box without its front, seen through that opening: light has to bounce about five times,
/// so a small loss of one bounce adds up.
#[test]
fn white_furnace_cavity() {
    let white_metal = layered(Bsdf {
        metallic: 1.0,
        roughness: 0.7,
        ..Bsdf::default()
    });
    let sky = Lighting::default().with_environment(uniform_sky(1.0));
    let ray = Ray::new(Vec3::new(0.0, 1.0, 3.0), Vec3::new(0.2, -0.1, -1.0));
    // The rough metal of Bsdf reflects 0.996 and not 1, which adds up to about 0.97 here.
    for (name, material, lowest) in [
        ("lambert", matte(Vec3::ONE), 0.985),
        ("rough metal", white_metal, 0.965),
    ] {
        let room = Mesh::new(&open_box([material; 5]));
        // Each mean with its standard error. Next-event estimation is the noisy one here.
        let values = STRATEGIES.map(|strategy| {
            let tracer = PathTracer::new(&room, &sky, config(strategy, 64)).unwrap();
            let values = paths(&tracer, 1, 200_000, |_| ray);
            let error = (variance(&values) / values.len() as f64).sqrt();
            (mean(&values).x, error as f32)
        });
        println!("furnace cavity {name} mis, nee, bsdf (mean, error): {values:?}");
        let [mis, ..] = values;
        assert!(mis.0 > lowest && mis.0 < 1.012, "{name}: {mis:?}");
        for value in values {
            let limit = 4.0 * (value.1 * value.1 + mis.1 * mis.1).sqrt();
            assert!((value.0 - mis.0).abs() <= limit, "{name}: {values:?}");
        }
        // Cutting the paths loses light and nothing else does.
        let short = radiance_of(&room, &sky, config(Strategy::Mis, 1), 20_000, &ray);
        assert!(short.x < 0.7, "{name} with one bounce: {short}");
    }
}

/// The floor, ceiling, back, left and right of the box `[-1, 1] × [0, 2] × [-1, 1]`, facing
/// inwards.
fn open_box(materials: [PathMaterial; 5]) -> [Face; 5] {
    let [floor, ceiling, back, left, right] = materials;
    let at = Vec3::new;
    let (x, y, z) = (Vec3::X * 2.0, Vec3::Y * 2.0, Vec3::Z * 2.0);
    [
        (at(-1.0, 0.0, -1.0), z, x, floor),
        (at(-1.0, 2.0, -1.0), x, z, ceiling),
        (at(-1.0, 0.0, -1.0), x, y, back),
        (at(-1.0, 0.0, -1.0), y, z, left),
        (at(1.0, 0.0, -1.0), z, y, right),
    ]
}

/// A ball of light in the middle of a matte ball room. By symmetry the wall has one
/// radiance `B = ρ (F L + (1 - F) B)` with the form factor `F = (r / R)²`, because the
/// light itself reflects nothing.
#[test]
fn a_closed_room_has_the_radiance_of_its_geometric_series() {
    let room = Ball {
        radius: 1.0,
        inward: true,
        material: matte(Vec3::splat(0.8)),
    };
    let lighting = Lighting::default()
        .with_light(Light::Sphere {
            center: Vec3::ZERO,
            radius: 0.5,
            radiance: Vec3::splat(2.0),
        })
        .unwrap();
    let expected = 0.8 * 0.25 * 2.0 / (1.0 - 0.8 * 0.75);
    let ray = Ray::new(Vec3::new(0.0, 0.0, 0.75), Vec3::new(0.3, 0.2, 1.0));
    for strategy in STRATEGIES {
        let value = radiance_of(&room, &lighting, config(strategy, 64), 60_000, &ray);
        println!("closed room {strategy:?}: {:.5} of {expected:.5}", value.x);
        assert_near(value, Vec3::splat(expected), 0.012, "closed room");
    }
}

// ---------------------------------------------------------------------------------------
// Direct light in closed form: nothing is counted twice and nothing is lost

/// The floor value of one bounce under `lighting`, for every strategy.
#[track_caller]
fn assert_floor(lighting: &Lighting, expected: f32, what: &str) {
    let scene = Mesh::new(&[floor(matte(Vec3::splat(0.6)))]);
    for strategy in STRATEGIES {
        let value = radiance_of(
            &scene,
            lighting,
            config(strategy, 1),
            100_000,
            &down(0.0, 0.0, 0.25),
        );
        println!("{what} {strategy:?}: {:.5} of {expected:.5}", value.x);
        assert_near(value, Vec3::splat(expected), 0.015, what);
    }
}

#[test]
fn environment_light_counts_once() {
    let sky = Lighting::default().with_environment(uniform_sky(1.0));
    assert_floor(&sky, 0.6, "sky");
}

/// A large disk, so that BSDF sampling alone finds it often enough.
#[test]
fn sun_light_counts_once() {
    let to_sun = Vec3::new(0.5, 1.0, 0.0).normalize();
    let sun = Lighting::default()
        .with_light(Light::SunDisk {
            direction: to_sun,
            irradiance: Vec3::splat(3.0),
            angular_radius: 0.3,
        })
        .unwrap();
    assert_floor(&sun, 0.6 * 3.0 * to_sun.y / PI, "sun");
}

#[test]
fn quad_light_counts_once() {
    // A square at height 1 over the point, as four rectangles with a corner above it. Each
    // has the form factor √2 / (2π) · atan(1 / √2).
    let factor = 4.0 * std::f32::consts::SQRT_2 / (2.0 * PI) * 0.615_479_7;
    let lamp = Lighting::default()
        .with_light(ceiling_lamp(1.0, 2.0, Vec3::splat(2.0)))
        .unwrap();
    assert_floor(&lamp, 0.6 * 2.0 * factor, "quad");
}

#[test]
fn sphere_light_counts_once() {
    let ball = Lighting::default()
        .with_light(Light::Sphere {
            center: Vec3::new(0.0, 2.0, 0.0),
            radius: 1.0,
            radiance: Vec3::splat(2.0),
        })
        .unwrap();
    assert_floor(&ball, 0.6 * 2.0 * 0.25, "sphere");
}

/// All kinds of light at once, with a black ball that shades a part of them: the pick of a
/// light is in the weights of both ways, and light bodies stop shadow rays and paths alike.
#[test]
fn every_strategy_agrees_on_mixed_lights() {
    let scene = Mesh::new(&[floor(layered(Bsdf {
        base_color: Vec3::new(0.8, 0.5, 0.3),
        roughness: 0.4,
        ..Bsdf::default()
    }))]);
    let sky = EnvMap::from_pixels(
        32,
        16,
        (0..32 * 16)
            .map(|i| Vec3::splat(if i % 32 < 8 && i / 32 < 6 { 2.0 } else { 0.2 }))
            .collect(),
    )
    .unwrap();
    let lights = [
        ceiling_lamp(2.0, 1.0, Vec3::splat(3.0)),
        Light::Sphere {
            center: Vec3::new(1.0, 1.0, 0.0),
            radius: 0.4,
            radiance: Vec3::splat(2.0),
        },
        Light::SunDisk {
            direction: Vec3::new(-0.6, 1.0, 0.2),
            irradiance: Vec3::splat(1.0),
            angular_radius: 0.25,
        },
        Light::Sphere {
            center: Vec3::new(0.1, 1.0, 0.0),
            radius: 0.2,
            radiance: Vec3::ZERO,
        },
    ];
    let lighting = lights
        .into_iter()
        .fold(Lighting::default().with_environment(sky), |all, light| {
            all.with_light(light).unwrap()
        });
    let ray = Ray::new(Vec3::new(0.0, 0.5, 1.5), Vec3::new(0.0, -0.5, -1.5));
    let value = |strategy| radiance_of(&scene, &lighting, config(strategy, 1), 300_000, &ray);
    let [mis, next, bsdf] = STRATEGIES.map(value);
    println!("mixed lights: mis {mis} next {next} bsdf {bsdf}");
    assert_near(mis, next, 0.012, "next-event estimation");
    assert_near(mis, bsdf, 0.012, "BSDF sampling");
}

#[test]
fn a_quad_light_glows_to_one_side() {
    let lamp = Lighting::default()
        .with_light(ceiling_lamp(1.0, 2.0, Vec3::splat(2.0)))
        .unwrap();
    let nothing = Mesh::new(&[floor(matte(Vec3::ONE))]);
    let seen = |ray| radiance_of(&nothing, &lamp, PathConfig::default(), 1, &ray);
    let from_below = Ray::new(Vec3::new(0.2, 0.5, 0.1), Vec3::Y);
    let from_above = Ray::new(Vec3::new(0.2, 1.5, 0.1), -Vec3::Y);
    assert_eq!(seen(from_below), Vec3::splat(2.0));
    assert_eq!(seen(from_above), Vec3::ZERO);
}

// ---------------------------------------------------------------------------------------
// Mirrors and glass

#[test]
fn a_mirror_shows_a_light_in_full() {
    let mirror = PathMaterial::Mirror {
        reflectance: Vec3::new(0.9, 0.5, 0.25),
    };
    let scene = Mesh::new(&[floor(mirror)]);
    let lamp = Lighting::default()
        .with_light(ceiling_lamp(1.0, 2.0, Vec3::splat(2.0)))
        .unwrap();
    for strategy in STRATEGIES {
        let value = radiance_of(&scene, &lamp, config(strategy, 1), 16, &down(0.1, 0.2, 0.5));
        assert_eq!(value, Vec3::new(1.8, 1.0, 0.5), "{strategy:?}");
    }
    // Without a scattering left only the mirror itself is seen, and it emits nothing.
    let value = radiance_of(
        &scene,
        &lamp,
        config(Strategy::Mis, 0),
        1,
        &down(0.1, 0.2, 0.5),
    );
    assert_eq!(value, Vec3::ZERO);
}

/// At right angles the boundary of glass with index 1.5 reflects 4% and lets 96% through,
/// whose radiance drops by the squared index on the way out of the glass.
#[test]
fn glass_splits_light_by_fresnel_and_index() {
    let pane = |ior| {
        Mesh::new(&[floor(PathMaterial::Glass {
            ior,
            tint: Vec3::new(1.0, 0.5, 0.25),
        })])
    };
    let above = Light::Quad {
        corner: Vec3::new(-1.0, 2.0, -1.0),
        edge_u: Vec3::X * 2.0,
        edge_v: Vec3::Z * 2.0,
        radiance: Vec3::splat(10.0),
    };
    let below = Light::Quad {
        corner: Vec3::new(-1.0, -1.0, -1.0),
        edge_u: Vec3::Z * 2.0,
        edge_v: Vec3::X * 2.0,
        radiance: Vec3::splat(4.5),
    };
    let lighting = Lighting::default()
        .with_light(above)
        .unwrap()
        .with_light(below)
        .unwrap();
    let ray = down(0.0, 0.0, 1.0);
    let value = radiance_of(
        &pane(1.5),
        &lighting,
        config(Strategy::Mis, 1),
        400_000,
        &ray,
    );
    let through = 0.96 * 4.5 / 2.25;
    let expected = Vec3::splat(0.4) + Vec3::new(1.0, 0.5, 0.25) * through;
    println!("glass pane: {value} of {expected}");
    assert_near(value, expected, 0.01, "Fresnel");
    // With an index of 1 the pane is only its tint.
    let value = radiance_of(&pane(1.0), &lighting, config(Strategy::Mis, 1), 16, &ray);
    assert_eq!(value, Vec3::new(4.5, 2.25, 1.125));
}

#[test]
fn a_clear_ball_vanishes_in_a_uniform_sky() {
    let ball = Ball {
        radius: 1.0,
        inward: false,
        material: PathMaterial::Glass {
            ior: 1.5,
            tint: Vec3::ONE,
        },
    };
    let sky = Lighting::default().with_environment(uniform_sky(1.0));
    for height in [0.0, 0.5, 0.9] {
        let ray = Ray::new(Vec3::new(height, 0.0, 3.0), -Vec3::Z);
        let value = radiance_of(&ball, &sky, config(Strategy::Mis, 64), 200_000, &ray);
        println!("clear ball at {height}: {:.5}", value.x);
        assert_near(value, Vec3::ONE, 0.01, "clear ball");
    }
}

#[test]
fn every_strategy_agrees_behind_a_mirror() {
    let mirror = PathMaterial::Mirror {
        reflectance: Vec3::splat(0.9),
    };
    let wall: Face = (
        Vec3::new(-2.0, 0.0, -1.0),
        Vec3::X * 4.0,
        Vec3::Y * 3.0,
        mirror,
    );
    let scene = Mesh::new(&[floor(matte(Vec3::splat(0.7))), wall]);
    let lamp = Lighting::default()
        .with_light(ceiling_lamp(2.0, 1.0, Vec3::splat(5.0)))
        .unwrap()
        .with_environment(uniform_sky(0.3));
    // The floor, and the floor in the mirror.
    for ray in [
        down(0.0, -0.5, 1.0),
        Ray::new(Vec3::new(0.0, 1.0, 0.5), Vec3::new(0.0, -0.4, -1.0)),
    ] {
        let [mis, next, bsdf] = STRATEGIES
            .map(|strategy| radiance_of(&scene, &lamp, config(strategy, 6), 300_000, &ray));
        println!("behind a mirror: mis {mis} next {next} bsdf {bsdf}");
        assert_near(mis, next, 0.012, "next-event estimation");
        assert_near(mis, bsdf, 0.012, "BSDF sampling");
    }
}

/// Shadow rays do not pass through glass, so only the ray that a surface sent through the
/// pane finds the lamp. It counts in full, also with next-event estimation alone.
#[test]
fn light_through_a_pane_counts_in_full() {
    let clear = PathMaterial::Glass {
        ior: 1.0,
        tint: Vec3::ONE,
    };
    let pane: Face = (
        Vec3::new(-20.0, 0.5, -20.0),
        Vec3::Z * 40.0,
        Vec3::X * 40.0,
        clear,
    );
    let scene = Mesh::new(&[floor(matte(Vec3::splat(0.6))), pane]);
    let lamp = Lighting::default()
        .with_light(ceiling_lamp(1.0, 2.0, Vec3::splat(2.0)))
        .unwrap();
    // The value of quad_light_counts_once, which has no pane.
    let factor = 4.0 * std::f32::consts::SQRT_2 / (2.0 * PI) * 0.615_479_7;
    let expected = 0.6 * 2.0 * factor;
    for strategy in STRATEGIES {
        let ray = down(0.0, 0.0, 0.25);
        let value = radiance_of(&scene, &lamp, config(strategy, 2), 100_000, &ray);
        println!(
            "through a pane {strategy:?}: {:.5} of {expected:.5}",
            value.x
        );
        assert_near(value, Vec3::splat(expected), 0.015, "through a pane");
    }
}

// ---------------------------------------------------------------------------------------
// Huge lights

/// A scene without surfaces.
struct Nothing;

impl PathScene for Nothing {
    fn intersect(&self, _: &Ray, _: f32) -> Option<Hit> {
        None
    }

    fn material(&self, _: &Hit) -> PathMaterial {
        matte(Vec3::ZERO)
    }
}

/// The sky and the sun are each finite, but not their sum.
#[test]
fn a_sum_of_finite_lights_stays_finite() {
    let lighting = Lighting::default()
        .with_environment(uniform_sky(2e38))
        .with_light(Light::SunDisk {
            direction: Vec3::Y,
            irradiance: Vec3::splat(1.5e38),
            angular_radius: 0.5,
        })
        .unwrap();
    let tracer = PathTracer::new(&Nothing, &lighting, PathConfig::default()).unwrap();
    let id = SampleId {
        x: 0,
        y: 0,
        sample: 0,
    };
    let value = tracer.radiance(&Ray::new(Vec3::ZERO, Vec3::Y), id, 0);
    assert_eq!(value, Vec3::splat(f32::MAX));
    // Nor does the mean of a pixel overflow.
    let camera = Camera::look_at(Vec3::ZERO, Vec3::Y, Vec3::Z, 10.0);
    let render = RenderConfig {
        width: 2,
        height: 2,
        frame: 0,
        fps: 30,
        samples: 4,
    };
    let image = tracer.render(&CpuRayonBackend::new(), &camera, render);
    for pixel in image.unwrap().rgb {
        assert_eq!(pixel, Vec3::splat(f32::MAX));
    }
}

// ---------------------------------------------------------------------------------------
// Far from the origin

/// The step by which rays leave a surface does not grow to the size of the scene around it,
/// and it is still long enough against rounding far away.
#[test]
fn geometry_far_from_the_origin_shades_and_is_lit() {
    let sun = Lighting::default()
        .with_light(Light::SunDisk {
            direction: Vec3::Y,
            irradiance: Vec3::splat(PI),
            angular_radius: SUN_ANGULAR_RADIUS,
        })
        .unwrap();
    let white = matte(Vec3::ONE);
    for x in [0.0, 1000.0, -3000.0] {
        let level = |y: f32| -> Face {
            let corner = Vec3::new(x - 20.0, y, -20.0);
            (corner, Vec3::Z * 40.0, Vec3::X * 40.0, white)
        };
        // A sheet 0.05 above the floor.
        let shaded = Mesh::new(&[level(0.0), level(0.05)]);
        let ray = down(x, 0.0, 0.025);
        let value = radiance_of(&shaded, &sun, config(Strategy::NextEvent, 1), 64, &ray);
        assert_eq!(value, Vec3::ZERO, "under the sheet at {x}");
        // A slope, whose hit points are rounded to either side of it.
        let slope: Face = (
            Vec3::new(x - 20.0, x - 7.0, -20.0),
            Vec3::Z * 40.0,
            Vec3::new(40.0, 13.0, 0.0),
            matte(Vec3::splat(0.5)),
        );
        let sky = Lighting::default().with_environment(uniform_sky(1.0));
        let scene = Mesh::new(&[slope]);
        let tracer = PathTracer::new(&scene, &sky, config(Strategy::NextEvent, 1)).unwrap();
        // Many points, because one may happen to round to the lit side.
        let value = mean(&paths(&tracer, 1, 20_000, |i| {
            let (a, b) = ((i % 137) as f32 * 0.013, (i % 149) as f32 * 0.011);
            let start = Vec3::new(x + a, x + 9.0, b);
            Ray::new(start, Vec3::new(-0.01, -1.0, 0.02))
        }));
        println!("slope at {x}: {:.5} of 0.5", value.x);
        assert_near(value, Vec3::splat(0.5), 0.02, "slope");
    }
}

// ---------------------------------------------------------------------------------------
// The Cornell box

const RED: Vec3 = Vec3::new(0.63, 0.065, 0.05);
const GREEN: Vec3 = Vec3::new(0.14, 0.45, 0.091);
const WHITE: Vec3 = Vec3::new(0.73, 0.73, 0.73);

fn cornell() -> (Mesh, Lighting) {
    let white = matte(WHITE);
    let mut faces = open_box([white, white, white, matte(RED), matte(GREEN)]).to_vec();
    // A white block, turned a little.
    let at = Vec3::new(-0.15, 0.0, -0.35);
    let u = Vec3::new(0.55, 0.0, 0.17);
    let w = Vec3::new(-0.17, 0.0, 0.55);
    let h = Vec3::Y * 0.6;
    let block = [
        (at + h, w, u, white),
        (at, h, u, white),
        (at + w, u, h, white),
        (at, w, h, white),
        (at + u, h, w, white),
    ];
    // An opaque face that looks inwards would be black.
    let centre = at + (u + w + h) * 0.5;
    for (corner, a, b, _) in block {
        assert!(a.cross(b).dot(corner + (a + b) * 0.5 - centre) > 0.0);
    }
    faces.extend(block);
    let lamp = Lighting::default()
        .with_light(ceiling_lamp(1.98, 1.0, Vec3::splat(6.0)))
        .unwrap();
    (Mesh::new(&faces), lamp)
}

#[test]
fn walls_bleed_their_colour_onto_white() {
    let (room, lamp) = cornell();
    // Points of the white back wall close to the red and to the green wall.
    let near = |x: f32| {
        let ray = Ray::new(
            Vec3::new(0.0, 1.0, 2.0),
            Vec3::new(x, 0.6, -1.0) - Vec3::new(0.0, 1.0, 2.0),
        );
        let direct = radiance_of(&room, &lamp, config(Strategy::Mis, 1), 100_000, &ray);
        let all = radiance_of(&room, &lamp, config(Strategy::Mis, 8), 100_000, &ray);
        (direct, all - direct)
    };
    let (direct, indirect) = near(-0.9);
    println!("near red: direct {direct} indirect {indirect}");
    assert_near(direct, Vec3::splat(direct.x), 1e-5, "white light on white");
    assert!(indirect.x / indirect.z > 1.35, "no red bleed: {indirect}");
    let (direct, indirect) = near(0.9);
    println!("near green: direct {direct} indirect {indirect}");
    assert_near(direct, Vec3::splat(direct.x), 1e-5, "white light on white");
    assert!(indirect.y / indirect.z > 1.35, "no green bleed: {indirect}");
}

/// The variance of one sample, averaged over a grid of camera rays, and the mean picture.
fn noise<S: PathScene>(
    scene: &S,
    lighting: &Lighting,
    strategy: Strategy,
    camera: &Camera,
    max_depth: u32,
) -> (f64, f32) {
    let tracer = PathTracer::new(scene, lighting, config(strategy, max_depth)).unwrap();
    let side = 24;
    let (mut total, mut brightness) = (0.0, 0.0);
    for y in 0..side {
        for x in 0..side {
            let ray = camera.ray(x, y, side, side, (0.5, 0.5));
            let values = paths(&tracer, y * side + x, 1500, |_| ray);
            total += variance(&values);
            brightness += mean(&values).element_sum() / 3.0;
        }
    }
    let pixels = f64::from(side * side);
    (total / pixels, brightness / (side * side) as f32)
}

#[test]
fn mis_is_quieter_than_either_way_alone_in_the_cornell_box() {
    let (room, lamp) = cornell();
    let camera = Camera::look_at(Vec3::new(0.0, 1.0, 3.9), Vec3::Y, Vec3::Y, 38.0);
    let [mis, next, bsdf] = STRATEGIES.map(|strategy| noise(&room, &lamp, strategy, &camera, 5));
    println!("Cornell variance, mean: mis {mis:?} next {next:?} bsdf {bsdf:?}");
    assert!(mis.0 < next.0, "MIS {} against NEE {}", mis.0, next.0);
    assert!(mis.0 < bsdf.0, "MIS {} against BSDF {}", mis.0, bsdf.0);
}

/// Veach's test: a glossy plate reflects a small and a large light. Each way is good for one
/// of them and MIS for both.
#[test]
fn mis_is_quieter_than_either_way_alone_on_a_glossy_plate() {
    let plate = layered(Bsdf {
        base_color: Vec3::splat(0.9),
        metallic: 1.0,
        roughness: 0.3,
        ..Bsdf::default()
    });
    let scene = Mesh::new(&[floor(plate)]);
    let lights = Lighting::default()
        .with_light(Light::Sphere {
            center: Vec3::new(-1.5, 1.5, -2.0),
            radius: 0.03,
            radiance: Vec3::splat(400.0),
        })
        .unwrap()
        .with_light(Light::Sphere {
            center: Vec3::new(1.5, 1.5, -2.0),
            radius: 1.0,
            radiance: Vec3::splat(0.4),
        })
        .unwrap();
    let camera = Camera::look_at(
        Vec3::new(0.0, 1.5, 2.5),
        Vec3::new(0.0, 0.0, -0.2),
        Vec3::Y,
        45.0,
    );
    let [mis, next, bsdf] = STRATEGIES.map(|strategy| noise(&scene, &lights, strategy, &camera, 1));
    println!("Veach variance, mean: mis {mis:?} next {next:?} bsdf {bsdf:?}");
    assert!(mis.0 < next.0, "MIS {} against NEE {}", mis.0, next.0);
    assert!(mis.0 < bsdf.0, "MIS {} against BSDF {}", mis.0, bsdf.0);
}

// ---------------------------------------------------------------------------------------
// Sun shadows

/// The half plane `x < 0` at height `height` over a matte floor.
fn awning(height: f32) -> Mesh {
    let white = matte(Vec3::ONE);
    let roof: Face = (
        Vec3::new(-20.0, height, -20.0),
        Vec3::Z * 40.0,
        Vec3::X * 20.0,
        white,
    );
    Mesh::new(&[floor(white), roof])
}

/// The penumbra of a sun as wide as ours is `2 d tan θ` wide, under an occluder at height
/// `d`. Across it the floor sees the part of the disk beyond a straight line.
#[test]
fn sun_shadows_soften_with_the_distance_of_the_occluder() {
    let sun = Lighting::default()
        .with_light(Light::SunDisk {
            direction: Vec3::Y,
            irradiance: Vec3::splat(PI),
            angular_radius: SUN_ANGULAR_RADIUS,
        })
        .unwrap();
    for height in [1.0, 4.0] {
        let scene = awning(height);
        let half = height * SUN_ANGULAR_RADIUS;
        // Places in halves of the width, the share of the disk that they see and the
        // tolerance of 40000 samples.
        for (place, share, tolerance) in [
            (-1.02_f32, 0.0, 0.0),
            (-0.9, 0.018_693, 0.003),
            (0.0, 0.5, 0.01),
            (0.9, 0.981_307, 0.003),
            (1.02, 1.0, 1e-5),
        ] {
            let ray = down(place * half, 0.0, 0.5 * height);
            let value = radiance_of(&scene, &sun, config(Strategy::Mis, 1), 40_000, &ray).x;
            println!("penumbra under {height} at {place}: {value:.5} of {share:.5}");
            assert!(
                (value - share).abs() <= tolerance,
                "under {height} at {place}: {value}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------
// Determinism

/// Every kind of light and material in one picture.
fn everything() -> (Mesh, Lighting) {
    let glass = PathMaterial::Glass {
        ior: 1.45,
        tint: Vec3::new(0.9, 0.95, 1.0),
    };
    let mirror = PathMaterial::Mirror {
        reflectance: Vec3::splat(0.85),
    };
    let glossy = layered(Bsdf {
        base_color: WHITE,
        roughness: 0.25,
        clearcoat: 0.5,
        ..Bsdf::default()
    });
    let mut faces = open_box([glossy, matte(WHITE), mirror, matte(RED), matte(GREEN)]).to_vec();
    faces.push((
        Vec3::new(-0.7, 0.1, 0.4),
        Vec3::X * 0.9,
        Vec3::Y * 0.9,
        glass,
    ));
    let sky = EnvMap::from_pixels(
        8,
        4,
        (0..32).map(|i| Vec3::splat(0.05 * i as f32)).collect(),
    )
    .unwrap();
    let lighting = Lighting::default()
        .with_environment(sky)
        .with_light(ceiling_lamp(1.98, 0.6, Vec3::splat(5.0)))
        .unwrap()
        .with_light(Light::Sphere {
            center: Vec3::new(0.5, 0.3, 0.2),
            radius: 0.2,
            radiance: Vec3::new(4.0, 2.0, 1.0),
        })
        .unwrap()
        .with_light(Light::SunDisk {
            direction: Vec3::new(0.2, 0.4, 1.0),
            irradiance: Vec3::splat(2.0),
            angular_radius: SUN_ANGULAR_RADIUS,
        })
        .unwrap();
    (Mesh::new(&faces), lighting)
}

fn picture(threads: usize, frame: u32) -> Vec<u32> {
    let (scene, lighting) = everything();
    let tracer = PathTracer::new(&scene, &lighting, PathConfig::default()).unwrap();
    let camera = Camera::look_at(Vec3::new(0.0, 1.0, 3.9), Vec3::Y, Vec3::Y, 38.0);
    let render = RenderConfig {
        width: 48,
        height: 37,
        frame,
        fps: 30,
        samples: 5,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let image = pool.install(|| tracer.render(&CpuRayonBackend::new(), &camera, render));
    let image = image.unwrap();
    image
        .rgb
        .iter()
        .flat_map(|c| c.to_array().map(f32::to_bits))
        .collect()
}

#[test]
fn pictures_have_the_same_bits_with_1_4_and_11_threads() {
    let one = picture(1, 0);
    assert_eq!(one, picture(4, 0));
    assert_eq!(one, picture(11, 0));
    assert_ne!(one, picture(4, 1), "another frame has other noise");
    let bytes: Vec<u8> = one.iter().flat_map(|bits| bits.to_le_bytes()).collect();
    let crc = crc32fast::hash(&bytes);
    println!("picture crc32: {crc:#010x}");
    // The same on every platform. A change here is a change of the output.
    assert_eq!(crc, 0x7198_a2f0);
}

/// Draws depend on the pixel, the sample and the frame, each by itself.
#[test]
fn every_part_of_a_sample_id_changes_the_noise() {
    let room = Ball {
        radius: 1.0,
        inward: true,
        material: matte(Vec3::splat(0.8)),
    };
    let lamp = Lighting::default()
        .with_light(Light::Sphere {
            center: Vec3::ZERO,
            radius: 0.5,
            radiance: Vec3::ONE,
        })
        .unwrap();
    let tracer = PathTracer::new(&room, &lamp, PathConfig::default()).unwrap();
    let ray = Ray::new(Vec3::new(0.0, 0.0, 0.75), Vec3::Z);
    let value = |x, y, sample, frame| tracer.radiance(&ray, SampleId { x, y, sample }, frame);
    let base = value(1, 2, 3, 4);
    assert_eq!(base, value(1, 2, 3, 4));
    for other in [
        value(2, 2, 3, 4),
        value(1, 3, 3, 4),
        value(1, 2, 4, 4),
        value(1, 2, 3, 5),
        value(2, 1, 3, 4),
        value(1, 2, 4, 3),
    ] {
        assert_ne!(base, other);
    }
}

#[test]
fn bad_settings_are_refused() {
    let lamp = |light| Lighting::default().with_light(light).map(|_| ());
    let white = Vec3::ONE;
    let bad = [
        ceiling_lamp(1.0, 0.0, white),
        ceiling_lamp(f32::NAN, 1.0, white),
        ceiling_lamp(1.0, 1.0, -white),
        ceiling_lamp(1.0, 1.0, white * f32::INFINITY),
        Light::Sphere {
            center: Vec3::ZERO,
            radius: -1.0,
            radiance: white,
        },
        Light::SunDisk {
            direction: Vec3::ZERO,
            irradiance: white,
            angular_radius: 0.1,
        },
        Light::SunDisk {
            direction: Vec3::Y,
            irradiance: white,
            angular_radius: 0.0,
        },
        Light::SunDisk {
            direction: Vec3::Y,
            irradiance: white,
            angular_radius: 1.6,
        },
    ];
    for light in bad {
        assert_eq!(
            lamp(light).unwrap_err().kind(),
            ErrorKind::InvalidInput,
            "{light:?}"
        );
    }
    let ok = PathConfig::default();
    for config in [
        PathConfig {
            max_depth: MAX_DEPTH + 1,
            ..ok
        },
        PathConfig { epsilon: 0.0, ..ok },
        PathConfig {
            epsilon: f32::NAN,
            ..ok
        },
    ] {
        assert_eq!(
            config.validate().unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}
