//! Skin shading must return the same bits for any backend, thread count and run.
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::camera::Camera;
use symplect3d::glam::Vec3;
use symplect3d::material::LightingRig;
use symplect3d::math::Ray;
use symplect3d::qa::QaReport;
use symplect3d::render::{render_dual, RenderConfig, Scene};
use symplect3d::sdf::{normal_and_curvature, path_inside, sd_sphere, sphere_trace, Hit, SdfSample};
use symplect3d::subsurface::{Skin, Subsurface, TranslucentPoint};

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

/// A ball of skin the size of a fingertip, lit from the left.
struct Ball(Subsurface, LightingRig);

fn ball(p: Vec3) -> SdfSample {
    SdfSample::new(sd_sphere(p, 0.008), 1)
}

impl Ball {
    fn new() -> Self {
        let lighting = LightingRig {
            sun_dir: Vec3::NEG_X,
            sun_color: Vec3::splat(3.0),
            sky_zenith: Vec3::ZERO,
            sky_horizon: Vec3::ZERO,
            ground_bounce: Vec3::ZERO,
            fog_density: 0.0,
        };
        Self(Skin::LIGHT.subsurface().unwrap(), lighting)
    }
}

impl Scene for Ball {
    fn name(&self) -> &'static str {
        "ball"
    }
    fn description(&self) -> &'static str {
        "a ball of skin"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::Z * 0.1, Vec3::ZERO, Vec3::Y, 12.0)
    }
    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        sphere_trace(ray, 0.0, 0.2, 64, 1e-5, ball)
    }
    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> Vec3 {
        let Some(hit) = hit else { return Vec3::ZERO };
        let (normal, curvature) = normal_and_curvature(hit.position, 4e-4, &ball);
        let point = TranslucentPoint {
            normal,
            curvature,
            thickness: path_inside(hit.position, -normal, 0.05, 2e-4, ball),
            roughness: 0.4,
            specular: 0.028,
            shadow: 1.0,
            ao: 1.0,
        };
        self.0.shade(&self.1, -ray.dir, &point)
    }
    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        hit.map_or(0.0, |h| self.1.shade_clay(h.normal, -ray.dir, 1.0, 1.0))
    }
}

/// Solves the skin again on every call and returns the raw bits of the radiance.
fn radiance(backend: &impl ComputeBackend) -> Vec<u32> {
    let scene = Ball::new();
    let camera = scene.camera(0.0);
    let rows = backend.par_rows(90, |y| {
        let mut row = Vec::new();
        for x in 0..160 {
            let ray = camera.ray(x, y, 160, 90, (0.5, 0.5));
            let hit = scene.trace_primary(&ray, 0.0);
            row.extend(scene.shade_beauty(&ray, hit.as_ref(), 0.0).to_array());
        }
        row
    });
    rows.concat().into_iter().map(f32::to_bits).collect()
}

#[test]
fn skin_matches_bit_for_bit_across_backends_and_thread_counts() {
    let expected = radiance(&Serial);
    assert!(expected.iter().filter(|&&bits| bits != 0).count() > 10_000);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual = pool.install(|| radiance(&CpuRayonBackend));
        assert!(actual == expected, "{threads} threads");
    }
}

#[test]
fn red_light_leaks_past_the_terminator_and_clay_stays_neutral() {
    let cfg = RenderConfig {
        width: 160,
        height: 90,
        frame: 0,
        fps: 30,
        samples: 1,
    };
    let pair = render_dual(&Ball::new(), &CpuRayonBackend, cfg);
    let qa = QaReport::evaluate("ball", 0, &pair);
    assert!(qa.pass, "{}", qa.to_json());
    // The middle row, from the lit side to just behind the terminator.
    let pixel = |x: usize| {
        assert_eq!(pair.geometry[45 * 160 + x].surface_id, 1);
        <[u8; 3]>::try_from(&pair.beauty.rgb[(45 * 160 + x) * 3..][..3]).unwrap()
    };
    let (lit, dark) = (pixel(62), pixel(80));
    assert!(lit[0] > 120 && lit[2] > 80, "{lit:?}");
    assert!(dark[0] > 10 && dark[0] > 3 * dark[1], "{dark:?}");
}
