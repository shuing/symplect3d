//! Physically based pinhole camera with orbital and macro glide trajectories.

use glam::Vec3;

use crate::math::portable::{cos, sin, tan};
use crate::math::Ray;

/// Camera with orthonormal basis and vertical field-of-view.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub position: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub tan_half_fov: f32,
}

impl Camera {
    /// Creates a camera looking from position toward target. A coincident target
    /// defaults to -Z. A parallel up vector gets a perpendicular replacement.
    pub fn look_at(position: Vec3, target: Vec3, world_up: Vec3, vfov_deg: f32) -> Self {
        let forward = (target - position).normalize_or(Vec3::NEG_Z);
        let side = forward.cross(world_up.normalize_or_zero());
        // The cross product of nearly parallel vectors is only rounding error and can
        // point anywhere. Otherwise drop its residue along the view direction.
        let right = if side.length_squared() > 1e-12 {
            (side - forward * forward.dot(side)).normalize()
        } else {
            forward.any_orthonormal_vector()
        };
        let up = right.cross(forward).normalize();
        let fov = if vfov_deg.is_finite() {
            vfov_deg.clamp(0.01, 179.99)
        } else {
            45.0
        };
        let tan_half_fov = tan(0.5 * fov.to_radians());
        Self {
            position,
            forward,
            right,
            up,
            tan_half_fov,
        }
    }

    /// Generates a primary world-space ray for pixel coordinates (px, py) in [0, width) x [0, height).
    #[inline]
    pub fn ray(&self, px: u32, py: u32, width: u32, height: u32, jitter: (f32, f32)) -> Ray {
        let (width, height) = (width.max(1), height.max(1));
        let aspect = width as f32 / height as f32;
        let ndc_x = ((px as f32 + jitter.0) / width as f32) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((py as f32 + jitter.1) / height as f32) * 2.0;
        let dir = (self.forward
            + self.right * (ndc_x * aspect * self.tan_half_fov)
            + self.up * (ndc_y * self.tan_half_fov))
            .normalize();
        Ray {
            origin: self.position,
            dir,
        }
    }

    /// Where `point` appears in a picture: the inverse of [Camera::ray]. X and Y are in
    /// pixels from the top left corner, so the centre of the first pixel lies at 0.5, and Z
    /// is the depth in m along the view. Points outside the picture get coordinates outside
    /// it. `None` if the point is not in front of the camera or a result is not finite.
    /// A width or height of 0 counts as 1. It does not test whether a surface hides the
    /// point, and far from the origin the precision of `f32` positions limits the result.
    ///
    /// ```
    /// use symplect3d::camera::Camera;
    /// use symplect3d::glam::Vec3;
    ///
    /// let camera = Camera::look_at(Vec3::new(0.0, 1.0, 4.0), Vec3::Y, Vec3::Y, 45.0);
    /// // Place a label 8 pixels above the top of a 2 m post.
    /// let (width, height) = (1280, 720);
    /// if let Some(top) = camera.project(Vec3::new(0.0, 2.0, 0.0), width, height) {
    ///     let (x, y) = (top.x, top.y - 8.0);
    ///     assert!((x - 640.0).abs() < 0.01 && y > 0.0 && y < 360.0);
    /// }
    /// // Nothing behind the camera appears in the picture.
    /// assert_eq!(camera.project(Vec3::new(0.0, 1.0, 5.0), width, height), None);
    /// ```
    #[inline]
    pub fn project(&self, point: Vec3, width: u32, height: u32) -> Option<Vec3> {
        let (width, height) = (width.max(1) as f32, height.max(1) as f32);
        let to = point - self.position;
        let depth = to.dot(self.forward);
        // Width of half the picture height at this depth.
        let unit = depth * self.tan_half_fov;
        let x = to.dot(self.right) * height / (width * unit);
        let y = to.dot(self.up) / unit;
        let pixel = Vec3::new((x + 1.0) * 0.5 * width, (1.0 - y) * 0.5 * height, depth);
        // An infinite point ahead would pass the first test alone.
        (unit > 0.0 && pixel.is_finite()).then_some(pixel)
    }
}

/// Smooth orbital camera trajectory around a focal point.
#[derive(Debug, Clone, Copy)]
pub struct OrbitTrajectory {
    pub target: Vec3,
    pub radius: f32,
    pub height: f32,
    pub start_angle_deg: f32,
    pub angular_speed_deg_per_sec: f32,
    pub vfov_deg: f32,
}

impl OrbitTrajectory {
    pub fn camera_at(&self, time_sec: f32) -> Camera {
        let angle = (self.start_angle_deg + self.angular_speed_deg_per_sec * time_sec).to_radians();
        let pos = self.target
            + Vec3::new(
                self.radius * cos(angle),
                self.height,
                self.radius * sin(angle),
            );
        Camera::look_at(pos, self.target, Vec3::Y, self.vfov_deg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::hash2;

    #[test]
    fn coincident_targets_and_parallel_up_have_finite_orthonormal_bases() {
        for target in [Vec3::ZERO, Vec3::Y, -Vec3::Y] {
            let cam = Camera::look_at(Vec3::ZERO, target, Vec3::Y, f32::NAN);
            assert!(
                cam.forward.is_normalized() && cam.up.is_normalized() && cam.right.is_normalized()
            );
            assert!(cam.forward.dot(cam.right).abs() < 1e-5);
            assert!(cam.ray(0, 0, 1, 1, (0.5, 0.5)).dir.is_normalized());
        }
    }

    #[test]
    fn off_axis_parallel_up_vectors_keep_an_orthogonal_basis() {
        for i in 0..512 {
            let dir = Vec3::new(hash2(i, 0), hash2(i, 1), hash2(i, 2)) - Vec3::splat(0.5);
            for up in [dir, dir * 3.7, dir * -0.31, dir + Vec3::X * 1e-5] {
                let cam = Camera::look_at(Vec3::ZERO, dir, up, 45.0);
                assert!(cam.right.is_normalized() && cam.up.is_normalized());
                for (a, b) in [
                    (cam.forward, cam.right),
                    (cam.forward, cam.up),
                    (cam.right, cam.up),
                ] {
                    assert!(a.dot(b).abs() < 1e-5, "{dir} with up {up}");
                }
            }
        }
        // A steep but valid view keeps the horizon implied by its up vector.
        let cam = Camera::look_at(Vec3::new(0.0, 100.0, 0.01), Vec3::ZERO, Vec3::Y, 45.0);
        assert!(cam.right.x > 0.999);
    }

    #[test]
    fn center_ray_points_at_target() {
        let cam = Camera::look_at(
            Vec3::new(0.0, 2.0, -5.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::Y,
            45.0,
        );
        let r = cam.ray(50, 50, 100, 100, (0.0, 0.0));
        assert!((r.dir - Vec3::Z).length() < 1e-4);
    }
}
