//! `Camera::project` must undo `Camera::ray`.
use symplect3d::camera::Camera;
use symplect3d::glam::Vec3;
use symplect3d::scenes::BuiltinScene;

/// The cameras of both built-in scenes at several times of their paths.
fn cameras() -> Vec<Camera> {
    BuiltinScene::all()
        .iter()
        .flat_map(|scene| {
            let scene = scene.build();
            [0.0, 1.3, 2.9, 7.5].map(|time| scene.camera(time))
        })
        .collect()
}

#[test]
fn projecting_a_point_on_a_ray_returns_its_pixel_and_depth() {
    for camera in cameras() {
        for (width, height) in [(3840, 2160), (2160, 3840)] {
            // Corners, centre and places in between.
            for i in 0..=16_u32 {
                for j in 0..=16_u32 {
                    let (px, py) = (i * (width - 1) / 16, j * (height - 1) / 16);
                    let jitter = [(0.5, 0.5), (0.0, 0.0), (0.93, 0.17)][((i + j) % 3) as usize];
                    let ray = camera.ray(px, py, width, height, jitter);
                    let along = ray.dir.as_dvec3().dot(camera.forward.as_dvec3());
                    for t in [1.0_f32, 3.7, 10.0, 100.0, 1000.0] {
                        let point = ray.origin + ray.dir * t;
                        let found = camera.project(point, width, height).unwrap();
                        let dx = f64::from(found.x) - (f64::from(px) + f64::from(jitter.0));
                        let dy = f64::from(found.y) - (f64::from(py) + f64::from(jitter.1));
                        let depth = f64::from(t) * along;
                        assert!(
                            dx.abs() < 0.01 && dy.abs() < 0.01,
                            "{dx} {dy} px at {t} m, pixel {px} {py} of {width}x{height}"
                        );
                        assert!(
                            (f64::from(found.z) / depth - 1.0).abs() < 1e-5,
                            "depth {} instead of {depth}",
                            found.z
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn points_outside_the_picture_get_coordinates_outside_it() {
    for camera in cameras() {
        for (width, height) in [(3840_u32, 2160_u32), (2160, 3840)] {
            let (w, h) = (width as f32, height as f32);
            // Coordinates from -1 to 1 cover the picture, with Y up.
            for (x, y) in [(-1.5_f32, 0.0_f32), (2.5, 0.25), (0.5, 1.75), (-3.0, -4.0)] {
                let depth = 12.0;
                let half = depth * camera.tan_half_fov;
                let point = camera.position
                    + camera.forward * depth
                    + camera.right * (x * half * w / h)
                    + camera.up * (y * half);
                let found = camera.project(point, width, height).unwrap();
                let (ex, ey) = (0.5 * (x + 1.0) * w, 0.5 * (1.0 - y) * h);
                assert!((found.x - ex).abs() < 0.02, "{} {ex}", found.x);
                assert!((found.y - ey).abs() < 0.02, "{} {ey}", found.y);
                assert!(found.x < 0.0 || found.x > w || found.y < 0.0 || found.y > h);
            }
        }
    }
}

#[test]
fn points_not_in_front_of_the_camera_have_no_pixel() {
    let slanted = Camera::look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y, 45.0);
    // Along an axis, an infinite coordinate leaves the other products finite or zero.
    let straight = Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 45.0);
    for camera in cameras().into_iter().chain([slanted, straight]) {
        let ahead = camera.position + camera.forward * 5.0;
        assert!(camera.project(ahead, 640, 360).is_some());
        for point in [
            camera.position,
            camera.position - camera.forward * 5.0,
            camera.position - camera.forward * 1e-3 + camera.right * 100.0,
            Vec3::splat(f32::MAX),
            Vec3::splat(-f32::MAX),
        ] {
            assert_eq!(camera.project(point, 640, 360), None, "{point}");
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for axis in 0..3 {
                let mut point = ahead;
                point[axis] = bad;
                assert_eq!(camera.project(point, 640, 360), None, "{point}");
            }
            assert_eq!(camera.project(Vec3::splat(bad), 640, 360), None);
        }
    }
    let inf = Vec3::new(0.0, 0.0, f32::INFINITY);
    assert_eq!(straight.project(inf, 640, 360), None);
}

#[test]
fn a_picture_without_pixels_counts_as_one_pixel_like_the_ray() {
    let camera = Camera::look_at(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y, 45.0);
    for (width, height) in [(0, 0), (0, 9), (16, 0)] {
        let ray = camera.ray(0, 0, width, height, (0.25, 0.75));
        let found = camera
            .project(ray.origin + ray.dir * 4.0, width, height)
            .unwrap();
        assert!((found.x - 0.25).abs() < 1e-4 && (found.y - 0.75).abs() < 1e-4);
        let point = Vec3::new(0.3, -0.2, 0.1);
        assert_eq!(
            camera.project(point, width, height),
            camera.project(point, width.max(1), height.max(1))
        );
    }
}
