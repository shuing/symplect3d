//! Draws a cloud that lies on the ground around a ring, a pillar and a ball, as Beauty and Clay.
//! The objects shade the cloud and the cloud shades the ground. Prints the times of the grids
//! and of the render.
//!
//! ```bash
//! cargo run --release --example ground_cloud -- [WIDTH] [HEIGHT] [SAMPLES] [PNG_DIR] [STEP] [plain]
//! ```
//!
//! STEP is the step of the march in m. `plain` starts every march without jitter.
use std::path::PathBuf;
use std::time::Instant;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::Camera;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::material::{LightingRig, Material};
use symplect3d::math::portable::exp;
use symplect3d::math::{fbm2, fbm3, smoothstep, Aabb, Ray};
use symplect3d::medium::{optical_depth, pixel_jitter, DensityGrid, Medium};
use symplect3d::qa::QaReport;
use symplect3d::render::{try_render_dual, RenderConfig, Scene};
use symplect3d::sdf::{
    estimate_normal, sd_box, sd_sphere, sd_torus_y, soft_shadow, sphere_trace, Hit, SdfSample,
};

/// Edge of a cell of the cloud in m, and the cells along x, y and z.
const CELL: f32 = 0.075;
const DIMS: [usize; 3] = [160, 22, 160];
/// Optical depth that an object adds in its shadow. Six leave a quarter of a percent of the sun.
const UMBRA: f32 = 6.0;

/// The ring, the pillar with its cap, and the ball, all standing on the ground at y = 0.
fn objects(p: Vec3) -> SdfSample {
    let ring = p - Vec3::new(-0.35, 0.78, 0.2);
    // The torus lies flat; swapping y and z stands it up, turned a little towards the camera.
    let ring = Vec3::new(
        0.94 * ring.x - 0.34 * ring.z,
        0.34 * ring.x + 0.94 * ring.z,
        ring.y,
    );
    let ring = SdfSample::new(sd_torus_y(ring, 0.82, 0.17), 1);
    let at = p - Vec3::new(1.65, 0.0, 0.7);
    let shaft = sd_box(at - Vec3::Y * 0.9, Vec3::new(0.2, 0.9, 0.2)) - 0.03;
    let cap = sd_box(at - Vec3::Y * 1.93, Vec3::new(0.3, 0.08, 0.3)) - 0.03;
    let pillar = SdfSample::new(shaft.min(cap), 2);
    let ball = SdfSample::new(sd_sphere(p - Vec3::new(-2.0, 0.55, -0.9), 0.55), 3);
    ring.union(pillar).union(ball)
}

/// Extinction of the cloud in 1/m: a billowing top over the ground that thins out sideways.
fn extinction(p: Vec3) -> f32 {
    let flat = Vec2::new(p.x, p.z);
    let edge = 1.0 - smoothstep(2.0, 4.6, flat.length() + 2.2 * (fbm2(flat * 0.7, 4) - 0.5));
    if edge <= 0.0 {
        return 0.0;
    }
    let top = 0.05 + 1.25 * fbm2(flat * 0.85 + Vec2::new(7.3, 2.1), 4) * edge;
    let billow = fbm3(p * 2.3, 4) - 0.5;
    let body = smoothstep(0.0, 0.4, top - p.y + 0.9 * billow);
    // The last cell below the top of the box stays empty, so no flat lid shows.
    let lid = smoothstep(CELL, 0.4, DIMS[1] as f32 * CELL - p.y);
    3.2 * body * edge * lid
}

struct Grids {
    density: DensityGrid,
    /// Sunlight in the cloud, with the shadows of the objects.
    to_sun: DensityGrid,
    /// Sunlight on surfaces, which trace the shadows of the objects themselves.
    cloud_to_sun: DensityGrid,
    to_sky: DensityGrid,
}

fn shadow(p: Vec3, sun: Vec3) -> f32 {
    soft_shadow(p, sun, 0.01, 8.0, 14.0, 96, objects)
}

impl Grids {
    fn new(sun: Vec3, backend: &CpuRayonBackend) -> Result<Self, &'static str> {
        let origin = Vec3::new(
            -0.5 * DIMS[0] as f32 * CELL,
            0.0,
            -0.5 * DIMS[2] as f32 * CELL,
        );
        let data = (0..DIMS[0] * DIMS[1] * DIMS[2])
            .map(|c| {
                let index = Vec3::new(
                    (c % DIMS[0]) as f32,
                    (c / DIMS[0] % DIMS[1]) as f32,
                    (c / (DIMS[0] * DIMS[1])) as f32,
                );
                extinction(origin + (index + 0.5) * CELL)
            })
            .collect();
        let density = DensityGrid::new(origin, CELL, DIMS, data)?;
        let solid = |p: Vec3| {
            // Cells at and inside a surface take the shadow of the air next to it. Otherwise the
            // inside of a body would darken the lit side of the cloud around it.
            let near = objects(p).dist;
            let p = if near < CELL {
                p + estimate_normal(p, 0.01, &objects) * (CELL - near)
            } else {
                p
            };
            UMBRA * (1.0 - shadow(p, sun))
        };
        Ok(Self {
            to_sun: optical_depth(&density, sun, solid, backend)?,
            cloud_to_sun: optical_depth(&density, sun, |_| 0.0, backend)?,
            to_sky: optical_depth(&density, Vec3::Y, |_| 0.0, backend)?,
            density,
        })
    }
}

struct GroundCloud {
    grids: Grids,
    lighting: LightingRig,
    bounds: Aabb,
    camera: Camera,
    size: (u32, u32),
    step: f32,
    jittered: bool,
}

impl GroundCloud {
    /// The renderer hands the shader a ray, not a pixel, so project it back. Every sample of a
    /// pixel starts at its own quarter of a step.
    fn jitter(&self, ray: &Ray) -> f32 {
        if !self.jittered {
            return 0.0;
        }
        let cam = &self.camera;
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let z = ray.dir.dot(cam.forward);
        let x = ray.dir.dot(cam.right) / z / (w / h * cam.tan_half_fov);
        let y = ray.dir.dot(cam.up) / z / cam.tan_half_fov;
        // In half pixels, where the four samples of the renderer fall in separate squares.
        let (x, y) = (((x + 1.0) * w) as u32, ((1.0 - y) * h) as u32);
        let quarter = [0.0, 0.5, 0.75, 0.25][(x % 2 + 2 * (y % 2)) as usize];
        (pixel_jitter(x / 2, y / 2) + quarter).fract()
    }

    /// Light and transmittance of the cloud in front of the hit.
    fn cloud(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        let medium = Medium {
            density: &self.grids.density,
            to_sun: &self.grids.to_sun,
            to_sky: Some(&self.grids.to_sky),
            albedo: Vec3::new(0.97, 0.95, 0.91),
            phase: 0.3,
        };
        // Wisps below the size of a cell.
        let detail = |p: Vec3, e: f32| e * (0.35 + 1.3 * fbm3(p * 7.0, 2));
        medium
            .march(
                ray,
                hit.map_or(f32::INFINITY, |h| h.t),
                self.step,
                self.jitter(ray),
                &self.lighting,
                detail,
            )
            .expect("the arguments of the march are valid")
    }

    /// Shares of the sun and of the sky that reach a surface.
    fn reach(&self, hit: &Hit) -> (f32, f32) {
        // The ground lies on the lower face of the grid, where rounding may put a hit outside.
        let mut p = hit.position;
        p.y = p.y.max(1e-3);
        let sun = self.lighting.sun_dir;
        let start = hit.position + hit.normal * 2e-3;
        let lit = shadow(start, sun) * exp(-self.grids.cloud_to_sun.sample(p));
        // Contact with the ground and the bodies hides part of the sky.
        let near = |d: f32| {
            (objects(p + hit.normal * d).dist.min(p.y + hit.normal.y * d) / d).clamp(0.0, 1.0)
        };
        let contact = 0.25 + 0.75 * 0.5 * (near(0.1) + near(0.35));
        let open = contact * (0.3 + 0.7 * exp(-self.grids.to_sky.sample(p)));
        (lit, open)
    }

    fn material(hit: &Hit) -> Material {
        let p = hit.position;
        let (albedo, roughness) = match hit.surface_id {
            1 => (Vec3::new(0.55, 0.16, 0.08), 0.5),
            2 => (Vec3::new(0.30, 0.31, 0.33), 0.8),
            3 => (Vec3::new(0.08, 0.20, 0.34), 0.35),
            _ => {
                let mottle = 0.75 + 0.5 * fbm3(p * 1.7, 4);
                (Vec3::new(0.15, 0.115, 0.085) * mottle, 0.95)
            }
        };
        Material {
            albedo,
            roughness,
            metallic: 0.0,
            specular: 0.04,
        }
    }
}

impl Scene for GroundCloud {
    fn name(&self) -> &'static str {
        "ground_cloud"
    }

    fn description(&self) -> &'static str {
        "a cloud on the ground around three bodies"
    }

    fn camera(&self, _: f32) -> Camera {
        self.camera
    }

    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        let body = self
            .bounds
            .intersect(ray, 0.0, 100.0)
            .and_then(|(near, far)| sphere_trace(ray, near, far, 256, 2e-4, objects));
        let down = -ray.origin.y / ray.dir.y;
        match body {
            Some(mut hit) if !(down > 0.0 && down < hit.t) => {
                hit.normal = estimate_normal(hit.position, 1e-3, &objects);
                Some(hit)
            }
            _ => (down > 0.0 && down < 200.0).then(|| Hit {
                t: down,
                position: ray.at(down),
                normal: Vec3::Y,
                surface_id: 4,
            }),
        }
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> Vec3 {
        self.shade_pair(ray, hit, time).0
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> f32 {
        self.shade_pair(ray, hit, time).1
    }

    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> (Vec3, f32) {
        let light = &self.lighting;
        let (surface, clay) = match hit {
            None => (light.sample_sky(ray.dir), 0.32),
            Some(hit) => {
                let (sun, open) = self.reach(hit);
                let material = Self::material(hit);
                let color = light.shade_beauty(&material, hit.normal, -ray.dir, sun, open);
                (
                    light.apply_aerial_perspective(color, ray.dir, hit.t),
                    light.shade_clay(hit.normal, -ray.dir, sun, open),
                )
            }
        };
        // Both passes see the same march, the Clay pass as a grey of the same brightness.
        let (scattered, through) = self.cloud(ray, hit);
        let grey = scattered.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        (surface * through + scattered, clay * through + grey)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut number = |default: u32| args.next().map_or(Ok(default), |v| v.parse());
    let (width, height, samples) = (number(640)?, number(360)?, number(4)?);
    let out = args.next().map(PathBuf::from);
    let step = args.next().map_or(Ok(0.07), |v| v.parse::<f32>())?;
    let jittered = match args.next().as_deref() {
        None => true,
        Some("plain") => false,
        Some(_) => return Err("the sixth argument can only be `plain`".into()),
    };
    if args.next().is_some() || !(step.is_finite() && step > 0.0) {
        return Err(
            "usage: ground_cloud [WIDTH] [HEIGHT] [SAMPLES] [PNG_DIR] [STEP] [plain]".into(),
        );
    }

    let lighting = LightingRig {
        sun_dir: Vec3::new(-0.80, 0.40, -0.16).normalize(),
        sun_color: Vec3::new(5.8, 5.0, 4.0),
        sky_zenith: Vec3::new(0.20, 0.32, 0.56),
        sky_horizon: Vec3::new(0.66, 0.70, 0.76),
        ground_bounce: Vec3::new(0.34, 0.28, 0.22),
        fog_density: 0.006,
    };
    let backend = CpuRayonBackend::new();
    let start = Instant::now();
    let grids = Grids::new(lighting.sun_dir, &backend)?;
    let build = start.elapsed().as_secs_f64() * 1e3;
    let scene = GroundCloud {
        grids,
        lighting,
        bounds: Aabb::new(Vec3::new(-2.7, 0.0, -1.6), Vec3::new(2.1, 2.1, 1.3)),
        camera: Camera::look_at(
            Vec3::new(0.5, 4.3, -8.0),
            Vec3::new(-0.15, 0.4, 0.0),
            Vec3::Y,
            34.0,
        ),
        size: (width, height),
        step,
        jittered,
    };
    let cfg = RenderConfig {
        width,
        height,
        frame: 0,
        fps: 30,
        samples,
    };
    let start = Instant::now();
    let pair = try_render_dual(&scene, &backend, cfg)?;
    let render = start.elapsed().as_secs_f64() * 1e3;
    let qa = QaReport::evaluate(scene.name(), cfg.frame, &pair);
    println!("grids {build:.0} ms  render {width}x{height} at {samples} spp {render:.0} ms");
    println!("{}", qa.to_json());
    if let Some(dir) = out {
        std::fs::create_dir_all(&dir)?;
        pair.beauty.save_png(dir.join("beauty.png"))?;
        pair.clay.save_png(dir.join("clay.png"))?;
        qa.save_json(dir.join("qa.json"))?;
    }
    // Two empty images also agree at 0 px, so check that the three bodies are there.
    let visible = (1..=3).all(|id| pair.geometry.iter().any(|g| g.surface_id == id));
    if qa.pass && visible {
        Ok(())
    } else {
        Err("QA failed or a body is missing".into())
    }
}
