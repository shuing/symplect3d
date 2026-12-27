//! Built-in Scene 1: sunset_pole_clouds
//!
//! Weathered Japanese concrete utility pole with galvanized crossarms, ceramic insulators,
//! cylindrical transformer, and wind-swaying power lines
//! silhouetted against dramatic advected sunset cumulus clouds.

use glam::Vec3;

use crate::camera::{Camera, OrbitTrajectory};
use crate::field::{CloudField, WindField};
use crate::material::{weathered_concrete, weathered_steel, LightingRig, Material};
use crate::math::{lerp, smoothstep, Aabb, Ray};
use crate::render::Scene;
use crate::sdf::{
    sd_box, sd_capsule, sd_cylinder_y, sd_tapered_cylinder_y, sd_torus_y, soft_shadow,
    sphere_trace, Hit, SdfSample,
};

const SURF_POLE: u16 = 1;
const SURF_STEEL: u16 = 2;
const SURF_INSULATOR: u16 = 3;
const SURF_TRANSFORMER: u16 = 4;
const SURF_WIRE: u16 = 5;
const SPAN: f32 = 13.8;
const END_DROP: f32 = 1.10;

/// Weathered utility pole + wind-driven sunset volumetric clouds.
pub struct SunsetPoleCloudsScene {
    pub wind: WindField,
    pub clouds: CloudField,
    pub lighting: LightingRig,
    pub orbit: OrbitTrajectory,
    bounds: Aabb,
}

impl Default for SunsetPoleCloudsScene {
    fn default() -> Self {
        Self::new()
    }
}

impl SunsetPoleCloudsScene {
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.78, 0.20, 0.59).normalize();
        Self {
            wind: WindField {
                base_velocity: Vec3::new(9.5, 0.0, 2.5),
                gust_amplitude: 3.5,
                gust_frequency_hz: 0.28,
                turbulence_scale: 0.08,
            },
            clouds: CloudField {
                base_altitude: 22.0,
                top_altitude: 58.0,
                coverage: 0.62,
                density_scale: 0.32,
            },
            lighting: LightingRig {
                sun_dir,
                sun_color: Vec3::new(4.2, 1.65, 0.62),
                sky_zenith: Vec3::new(0.06, 0.13, 0.34),
                sky_horizon: Vec3::new(1.15, 0.44, 0.18),
                ground_bounce: Vec3::new(0.14, 0.10, 0.09),
                fog_density: 0.0025,
            },
            orbit: OrbitTrajectory {
                target: Vec3::new(0.0, 7.6, 0.0),
                radius: 6.4,
                height: -1.7,
                start_angle_deg: -68.0,
                angular_speed_deg_per_sec: 7.3,
                vfov_deg: 44.0,
            },
            bounds: Aabb::new(Vec3::new(-9.0, 0.0, -14.0), Vec3::new(9.0, 11.4, 14.0)),
        }
    }

    // Constant along a ray, so keep turbulent noise out of the sphere-tracing loop.
    fn wire_sway(&self, time_sec: f32) -> f32 {
        (time_sec * 2.1).sin() * 0.09 * self.wind.gust_envelope(time_sec)
    }

    fn eval_sdf(&self, p: Vec3, sway: f32) -> SdfSample {
        // Tapered concrete pole (y = 0..10.2 m)
        let mut res = SdfSample::new(sd_tapered_cylinder_y(p, 0.18, 0.115, 10.2), SURF_POLE);

        // The two far ends of each span also need a support when visible in the orbit.
        let remote = Vec3::new(p.x, p.y, p.z.abs() - SPAN);
        res = res.union(SdfSample::new(
            sd_tapered_cylinder_y(remote, 0.16, 0.11, 8.6),
            SURF_POLE,
        ));

        // Two steel crossarms + diagonal braces
        for arm_y in [8.95f32, 7.85f32] {
            let end_arm = remote - Vec3::Y * (arm_y - END_DROP);
            let bar = sd_box(end_arm + Vec3::Y * 0.16, Vec3::new(1.10, 0.045, 0.05));
            let pin = sd_cylinder_y(
                Vec3::new(end_arm.x.abs() - 0.95, end_arm.y + 0.06, end_arm.z),
                0.055,
                0.08,
            );
            res = res
                .union(SdfSample::new(bar, SURF_STEEL))
                .union(SdfSample::new(pin, SURF_INSULATOR));
            let d_arm = sd_box(
                p - Vec3::new(0.0, arm_y, 0.14),
                Vec3::new(1.15, 0.045, 0.045),
            );
            res = res.union(SdfSample::new(d_arm, SURF_STEEL));

            // Diagonal struts
            let b_l = sd_capsule(
                p,
                Vec3::new(-0.62, arm_y - 0.02, 0.14),
                Vec3::new(-0.08, arm_y - 0.58, 0.04),
                0.018,
            );
            let b_r = sd_capsule(
                p,
                Vec3::new(0.62, arm_y - 0.02, 0.14),
                Vec3::new(0.08, arm_y - 0.58, 0.04),
                0.018,
            );
            res = res.union(SdfSample::new(b_l.min(b_r), SURF_STEEL));

            // Ceramic pin insulators with ribbed skirts
            for ix in [-0.95f32, -0.38, 0.38, 0.95] {
                let ip = p - Vec3::new(ix, arm_y + 0.12, 0.14);
                let core = sd_cylinder_y(ip, 0.042, 0.08);
                let skirt = sd_torus_y(ip - Vec3::new(0.0, 0.02, 0.0), 0.052, 0.016);
                res = res.union(SdfSample::new(core.min(skirt), SURF_INSULATOR));
            }
        }

        // Cylindrical pole-mounted transformer with mounting bracket
        let tp = p - Vec3::new(-0.36, 6.55, 0.02);
        let body = sd_cylinder_y(tp, 0.24, 0.42);
        let cap = sd_cylinder_y(tp - Vec3::new(0.0, 0.43, 0.0), 0.26, 0.03);
        let bracket = sd_box(
            p - Vec3::new(-0.16, 6.55, 0.02),
            Vec3::new(0.16, 0.08, 0.08),
        );
        res = res.union(SdfSample::new(body.min(cap), SURF_TRANSFORMER));
        res = res.union(SdfSample::new(bracket, SURF_STEEL));

        // Piecewise linear wires attached to insulators
        for &(arm_y, ix) in &[
            (8.95f32, -0.95f32),
            (8.95, 0.95),
            (7.85, -0.95),
            (7.85, 0.95),
        ] {
            let anchor = Vec3::new(ix, arm_y + 0.18, 0.14);
            let far_pos = Vec3::new(ix, arm_y - END_DROP, SPAN);
            let far_neg = Vec3::new(ix, arm_y - END_DROP, -SPAN);
            let mid_pos = Vec3::new(ix + sway, arm_y - 0.62, SPAN * 0.5);
            let mid_neg = Vec3::new(ix - sway * 0.85, arm_y - 0.62, -SPAN * 0.5);

            let w1 = sd_capsule(p, anchor, mid_pos, 0.011);
            let w2 = sd_capsule(p, mid_pos, far_pos, 0.011);
            let w3 = sd_capsule(p, anchor, mid_neg, 0.011);
            let w4 = sd_capsule(p, mid_neg, far_neg, 0.011);
            res = res.union(SdfSample::new(w1.min(w2).min(w3).min(w4), SURF_WIRE));
        }

        res
    }

    /// Lightweight volumetric cumulus ray-march for sunset sky backdrop.
    fn march_clouds(&self, ray: &Ray, time_sec: f32) -> (Vec3, f32) {
        if ray.dir.y <= 0.02 {
            return (Vec3::ZERO, 1.0);
        }
        let t_base = ((self.clouds.base_altitude - ray.origin.y) / ray.dir.y).max(2.0);
        let t_top = ((self.clouds.top_altitude - ray.origin.y) / ray.dir.y).min(240.0);
        if t_top <= t_base {
            return (Vec3::ZERO, 1.0);
        }

        let steps = 14;
        let dt = (t_top - t_base) / steps as f32;
        let mut trans = 1.0f32;
        let mut light_acc = Vec3::ZERO;
        let sun_dot = ray.dir.dot(self.lighting.sun_dir).clamp(-1.0, 1.0);
        let phase = lerp(0.55, 1.75, smoothstep(-0.3, 0.95, sun_dot));

        for i in 0..steps {
            let t = t_base + (i as f32 + 0.5) * dt;
            let p = ray.at(t);
            let d = self.clouds.density(p, &self.wind, time_sec);
            if d > 0.002 {
                let d_sun =
                    self.clouds
                        .density(p + self.lighting.sun_dir * 4.5, &self.wind, time_sec);
                let beer = (-d_sun * 2.4).exp();
                let warm_lit = self.lighting.sun_color * (0.55 * beer * phase);
                let cool_shadow = Vec3::new(0.11, 0.16, 0.34) * (1.0 - beer * 0.6);
                let attenuation = (-d * dt * 0.18).exp();
                let scatter = (warm_lit + cool_shadow) * (1.0 - attenuation);
                light_acc += trans * scatter;
                trans *= attenuation;
                if trans < 0.04 {
                    break;
                }
            }
        }
        (light_acc, trans)
    }
}

impl Scene for SunsetPoleCloudsScene {
    fn name(&self) -> &'static str {
        "sunset_pole_clouds"
    }

    fn description(&self) -> &'static str {
        "Weathered utility pole with wind-swaying wires and sunset volumetric clouds"
    }

    fn camera(&self, time_sec: f32) -> Camera {
        self.orbit.camera_at(time_sec)
    }

    fn trace_primary(&self, ray: &Ray, time_sec: f32) -> Option<Hit> {
        let (t_near, t_far) = self.bounds.intersect(ray, 0.05, 40.0)?;
        let sway = self.wire_sway(time_sec);
        // A ray grazing a pole can take more than 120 short steps. Early exit keeps
        // the larger budget free for all other rays.
        sphere_trace(ray, t_near, t_far, 256, 1.2e-3, |p| self.eval_sdf(p, sway))
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> Vec3 {
        self.shade_pair(ray, hit, time_sec).0
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> f32 {
        self.shade_pair(ray, hit, time_sec).1
    }

    // The same shadow visibility and cloud transmittance drive both shaders.
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> (Vec3, f32) {
        if let Some(h) = hit {
            let mat = match h.surface_id {
                SURF_POLE => weathered_concrete(h.position),
                SURF_STEEL => weathered_steel(h.position),
                SURF_INSULATOR => Material {
                    albedo: Vec3::new(0.76, 0.74, 0.69),
                    roughness: 0.22,
                    metallic: 0.0,
                    specular: 0.07,
                },
                SURF_TRANSFORMER => Material {
                    albedo: Vec3::new(0.32, 0.35, 0.37),
                    roughness: 0.56,
                    metallic: 0.25,
                    specular: 0.05,
                },
                _ => Material::matte(Vec3::new(0.08, 0.08, 0.09), 0.75),
            };
            let sway = self.wire_sway(time_sec);
            let shadow = soft_shadow(
                h.position + h.normal * 0.015,
                self.lighting.sun_dir,
                0.03,
                5.0,
                10.0,
                20,
                |p| self.eval_sdf(p, sway),
            );
            let col = self
                .lighting
                .shade_beauty(&mat, h.normal, -ray.dir, shadow, 1.0);
            let beauty = self.lighting.apply_aerial_perspective(col, ray.dir, h.t);
            let clay = self.lighting.shade_clay(h.normal, -ray.dir, shadow, 1.0);
            (beauty, clay)
        } else {
            let sky = self.lighting.sample_sky(ray.dir);
            let (cloud_col, trans) = self.march_clouds(ray, time_sec);
            let base_bg = lerp(0.16, 0.34, smoothstep(-0.1, 0.65, ray.dir.y));
            (sky * trans + cloud_col, lerp(0.62, base_bg, trans))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grazing_rays_leave_no_holes_in_the_far_pole() {
        let scene = SunsetPoleCloudsScene::new();
        // A 96-step budget ran out on these rays although their neighbours hit.
        for (frame, x, y) in [(0, 189, 255), (30, 153, 252), (570, 434, 254)] {
            let time = frame as f32 / 30.0;
            let ray = scene.camera(time).ray(x, y, 640, 360, (0.5, 0.5));
            assert!(
                scene.trace_primary(&ray, time).is_some(),
                "hole in frame {frame} at {x},{y}"
            );
        }
    }

    #[test]
    fn all_wire_ends_contact_insulators_even_in_high_wind() {
        let scene = SunsetPoleCloudsScene::new();
        for sway in [-0.2, 0.2] {
            for y in [7.85, 8.95] {
                for x in [-0.95, 0.95] {
                    for z in [-SPAN, SPAN] {
                        let end = Vec3::new(x, y - END_DROP, z);
                        let sample = scene.eval_sdf(end, sway);
                        assert!(sample.dist < 0.0);
                        assert_eq!(sample.surface_id, SURF_INSULATOR);
                    }
                    let start = Vec3::new(x, y + 0.18, 0.14);
                    assert_eq!(scene.eval_sdf(start, sway).surface_id, SURF_INSULATOR);
                }
            }
        }
    }
}
