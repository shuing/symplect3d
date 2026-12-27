//! Built-in Scene 2: snow_shore_macro
//!
//! Snow-dusted shoreline with weathered coastal boulders, wet reflective sand,
//! breaking shoreline surf with lacy foam, and distant atmospheric snow peaks.

use glam::{Vec2, Vec3};

use crate::camera::Camera;
use crate::field::WaveField;
use crate::material::{snow_material, wet_sand_material, LightingRig, Material};
use crate::math::{fbm2, lerp, smoothstep, Ray};
use crate::render::Scene;
use crate::sdf::{op_smooth_union, sd_sphere, sphere_trace, Hit, SdfSample};

const SURF_SNOW: u16 = 10;
const SURF_WET_SAND: u16 = 11;
const SURF_ROCK: u16 = 12;
const SURF_WATER: u16 = 13;

/// Procedural snow-dusted shoreline scene with breaking waves and distant mountains.
pub struct SnowShoreMacroScene {
    pub waves: WaveField,
    pub lighting: LightingRig,
}

impl Default for SnowShoreMacroScene {
    fn default() -> Self {
        Self::new()
    }
}

impl SnowShoreMacroScene {
    pub fn new() -> Self {
        let sun_dir = Vec3::new(0.65, 0.32, 0.69).normalize();
        Self {
            waves: WaveField {
                amplitude: 0.14,
                wavelength: 4.6,
                speed: 1.4,
                direction: Vec2::new(-0.35, -0.94),
            },
            lighting: LightingRig {
                sun_dir,
                sun_color: Vec3::new(1.85, 1.72, 1.62),
                sky_zenith: Vec3::new(0.14, 0.24, 0.42),
                sky_horizon: Vec3::new(0.56, 0.63, 0.72),
                ground_bounce: Vec3::new(0.24, 0.26, 0.30),
                fog_density: 0.011,
            },
        }
    }

    /// Ground height profile: gently sloping snow-dusted shore on x < 0, wet sand near x = 0, water on x > 0.
    #[inline]
    fn ground_height(&self, xz: Vec2) -> f32 {
        let slope = -0.11 * xz.x;
        let undul = (fbm2(xz * 0.28, 3) - 0.5) * 0.38;
        let distant_peaks = if xz.y > 16.0 {
            let ridge = fbm2(xz * 0.045 + Vec2::new(4.2, -1.7), 4);
            smoothstep(16.0, 48.0, xz.y) * ridge * 11.5
        } else {
            0.0
        };
        slope + undul + distant_peaks
    }

    fn eval_sdf(&self, p: Vec3, time_sec: f32) -> SdfSample {
        let xz = Vec2::new(p.x, p.z);
        let gh = self.ground_height(xz);
        let d_ground = (p.y - gh) * 0.65;

        // Coastal boulders partially buried in snow & wet sand
        let r1 =
            sd_sphere(p - Vec3::new(-1.8, gh + 0.12, 5.2), 0.72) + (fbm2(xz * 2.5, 2) - 0.5) * 0.12;
        let r2 =
            sd_sphere(p - Vec3::new(-0.7, gh + 0.05, 7.6), 0.52) + (fbm2(xz * 3.1, 2) - 0.5) * 0.09;
        let d_rocks = r1.min(r2);

        let d_land = op_smooth_union(d_ground, d_rocks, 0.18);
        let land_id = if d_rocks < d_ground + 0.06 {
            SURF_ROCK
        } else if p.y > 0.22 {
            SURF_SNOW
        } else {
            SURF_WET_SAND
        };

        // Water plane with procedural shoreline swell
        let wh = self.waves.height(xz, time_sec);
        let d_water = (p.y - wh) * 0.75;

        let land = SdfSample::new(d_land, land_id);
        let water = SdfSample::new(d_water, SURF_WATER);
        land.union(water)
    }
}

impl Scene for SnowShoreMacroScene {
    fn name(&self) -> &'static str {
        "snow_shore_macro"
    }

    fn description(&self) -> &'static str {
        "Snow-dusted shoreline with wet reflective sand, breaking waves, foam, and distant snow peaks"
    }

    fn camera(&self, time_sec: f32) -> Camera {
        let glide = time_sec * 0.12;
        let pos = Vec3::new(-1.35 + glide * 0.25, 1.35, -1.8 + glide);
        let target = Vec3::new(0.45, 0.55, 9.5 + glide * 0.4);
        Camera::look_at(pos, target, Vec3::Y, 42.0)
    }

    fn trace_primary(&self, ray: &Ray, time_sec: f32) -> Option<Hit> {
        // Shallow rays can spend hundreds of short steps skimming a wave
        // before reaching a distant ridge. Early exit still handles close hits.
        sphere_trace(ray, 0.08, 95.0, 1024, 1.5e-3, |p| {
            self.eval_sdf(p, time_sec)
        })
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> Vec3 {
        if let Some(h) = hit {
            let xz = Vec2::new(h.position.x, h.position.z);
            let mat = match h.surface_id {
                SURF_SNOW => snow_material(h.position),
                SURF_WET_SAND => {
                    let wetness = 1.0 - smoothstep(-0.05, 0.35, h.position.y);
                    wet_sand_material(h.position, wetness)
                }
                SURF_ROCK => {
                    let snow_cap = smoothstep(0.55, 0.85, h.normal.y);
                    let rock = Material::matte(Vec3::new(0.18, 0.19, 0.21), 0.78);
                    let snow = snow_material(h.position);
                    Material {
                        albedo: rock.albedo.lerp(snow.albedo, snow_cap),
                        roughness: lerp(rock.roughness, snow.roughness, snow_cap),
                        metallic: 0.0,
                        specular: lerp(rock.specular, snow.specular, snow_cap),
                    }
                }
                _ => {
                    let foam = self.waves.foam(xz, time_sec);
                    let shore_foam = smoothstep(1.2, -0.2, h.position.x) * 0.65;
                    let f = (foam + shore_foam).clamp(0.0, 1.0);
                    Material {
                        albedo: Vec3::new(0.04, 0.09, 0.13).lerp(Vec3::new(0.86, 0.89, 0.93), f),
                        roughness: lerp(0.08, 0.72, f),
                        metallic: 0.0,
                        specular: lerp(0.08, 0.04, f),
                    }
                }
            };
            let col = self
                .lighting
                .shade_beauty(&mat, h.normal, -ray.dir, 1.0, 1.0);
            self.lighting.apply_aerial_perspective(col, ray.dir, h.t)
        } else {
            self.lighting.sample_sky(ray.dir)
        }
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, _time_sec: f32) -> f32 {
        if let Some(h) = hit {
            let base = self.lighting.shade_clay(h.normal, -ray.dir, 1.0, 1.0);
            // Subtle neutral depth fog for clean distant mountain readability
            let fog = 1.0 - (-h.t * self.lighting.fog_density).exp();
            lerp(base, 0.42, fog.clamp(0.0, 0.75))
        } else {
            lerp(0.42, 0.24, smoothstep(0.0, 0.55, ray.dir.y))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grazing_rays_reach_the_surface_beyond_the_first_wave() {
        let scene = SnowShoreMacroScene::new();
        let camera = scene.camera(0.0);
        // These frame-zero rays used to exhaust even a 512-step budget.
        for (x, y) in [(106, 131), (164, 161), (158, 173)] {
            let ray = camera.ray(x, y, 640, 360, (0.5, 0.5));
            assert!(
                scene.trace_primary(&ray, 0.0).is_some(),
                "sky gap at {x},{y}"
            );
        }
    }
}
