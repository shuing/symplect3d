//! Built-in Scene 2: snow_shore_macro
//!
//! Snow-dusted shoreline with weathered coastal boulders, wet reflective sand,
//! breaking shoreline surf with lacy foam, and distant atmospheric snow peaks.

use glam::{Vec2, Vec3};

use crate::camera::Camera;
use crate::field::{WaveField, WaveFrame, WaveHeight};
use crate::material::{snow_material, wet_sand_material, LightingRig, Material};
use crate::math::{fbm2, lerp, min, portable::exp, smoothstep, Fbm2Memo, Ray};
use crate::render::{RenderConfig, Scene, SceneFrame};
use crate::sdf::{op_smooth_union, sd_sphere, sphere_trace, Hit, SdfSample};

const SURF_SNOW: u16 = 10;
const SURF_WET_SAND: u16 = 11;
const SURF_ROCK: u16 = 12;
const SURF_WATER: u16 = 13;

/// Width of the smooth transition between the boulders and the ground.
const BLEND: f32 = 0.18;
/// Boulder centers, with Y relative to the ground.
const ROCK_1: Vec3 = Vec3::new(-1.8, 0.12, 5.2);
const ROCK_2: Vec3 = Vec3::new(-0.7, 0.05, 7.6);
const ROCK_1_RADIUS: f32 = 0.72;
const ROCK_2_RADIUS: f32 = 0.52;
// Centered fBM displaces each sphere by at most half its noise scale.
// Use the full scale as a conservative margin.
const ROCK_1_NOISE: f32 = 0.12;
const ROCK_2_NOISE: f32 = 0.09;
/// No boulder extends farther than this from its center.
const ROCK_REACH: f32 = ROCK_1_RADIUS + ROCK_1_NOISE;

/// Distance to the boulders on ground of height `gh`, or a lower bound without noise
/// where they are too far from the ground surface to blend with it.
#[inline]
fn rock_distance(p: Vec3, gh: f32, d_ground: f32) -> f32 {
    let on_ground = |rock: Vec3| Vec3::new(rock.x, gh + rock.y, rock.z);
    let r1 = sd_sphere(p - on_ground(ROCK_1), ROCK_1_RADIUS);
    let r2 = sd_sphere(p - on_ground(ROCK_2), ROCK_2_RADIUS);
    let bound = min(r1 - ROCK_1_NOISE, r2 - ROCK_2_NOISE);
    // Test the gap exactly as op_smooth_union does, so it never blends with a bound.
    if bound - d_ground >= BLEND {
        return bound;
    }
    let xz = Vec2::new(p.x, p.z);
    let a = r1 + (fbm2(xz * 2.5, 2) - 0.5) * ROCK_1_NOISE;
    let b = r2 + (fbm2(xz * 3.1, 2) - 0.5) * ROCK_2_NOISE;
    min(a, b)
}

/// Noise cells shared by the steps of one ray. Most steps are far shorter than
/// a cell of the low-frequency ground, so they can skip its hashes.
#[derive(Default)]
struct RayNoise {
    undulation: Fbm2Memo<3>,
    ridge: Fbm2Memo<4>,
    ripple: Fbm2Memo<{ WaveHeight::RIPPLE_OCTAVES }>,
}

/// Procedural snow-dusted shoreline scene with breaking waves and distant mountains.
pub struct SnowShoreMacroScene {
    pub waves: WaveField,
    pub lighting: LightingRig,
}

struct ShoreFrame<'a> {
    waves: WaveFrame,
    lighting: &'a LightingRig,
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

    fn frame(&self, time_sec: f32) -> ShoreFrame<'_> {
        ShoreFrame {
            waves: self.waves.at_time(time_sec),
            lighting: &self.lighting,
        }
    }
}

impl ShoreFrame<'_> {
    /// Ground height profile: gently sloping snow-dusted shore on x < 0, wet sand near x = 0, water on x > 0.
    #[inline]
    fn ground_height(&self, xz: Vec2, noise: &RayNoise) -> f32 {
        let slope = -0.11 * xz.x;
        let undul = (noise.undulation.sample(xz * 0.28) - 0.5) * 0.38;
        let distant_peaks = if xz.y > 16.0 {
            let ridge = noise.ridge.sample(xz * 0.045 + Vec2::new(4.2, -1.7));
            smoothstep(16.0, 48.0, xz.y) * ridge * 11.5
        } else {
            0.0
        };
        slope + undul + distant_peaks
    }

    fn eval_sdf(&self, p: Vec3, noise: &RayNoise) -> SdfSample {
        let xz = Vec2::new(p.x, p.z);
        let gh = self.ground_height(xz, noise);
        let d_ground = (p.y - gh) * 0.65;

        // Beyond the blend the smooth union is exactly ground, and the rock ID cannot
        // win either. Most steps are so far away in Z that they need no square root.
        let rock_row = min((p.z - ROCK_1.z).abs(), (p.z - ROCK_2.z).abs()) - ROCK_REACH;
        let d_rocks = if rock_row - d_ground >= BLEND {
            rock_row
        } else {
            rock_distance(p, gh, d_ground)
        };
        let d_land = op_smooth_union(d_ground, d_rocks, BLEND);
        let land_id = if d_rocks < d_ground + 0.06 {
            SURF_ROCK
        } else if p.y > 0.22 {
            SURF_SNOW
        } else {
            SURF_WET_SAND
        };

        let land = SdfSample::new(d_land, land_id);
        let water_distance = |height| (p.y - height) * 0.75;
        if land.dist <= water_distance(self.waves.max_height()) {
            return land;
        }
        let wave = self.waves.height_sample(xz);
        land.union_bounded(water_distance(wave.upper_bound()), || {
            let height = wave.evaluate(|p| noise.ripple.sample(p));
            SdfSample::new(water_distance(height), SURF_WATER)
        })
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

    fn prepare_frame(&self, cfg: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(self.frame(cfg.time_sec())))
    }

    fn trace_primary(&self, ray: &Ray, time_sec: f32) -> Option<Hit> {
        self.frame(time_sec).trace_primary(ray)
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> Vec3 {
        self.frame(time_sec).shade_beauty(ray, hit)
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> f32 {
        self.frame(time_sec).shade_clay(ray, hit)
    }
}

impl SceneFrame for ShoreFrame<'_> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        // Shallow rays can spend hundreds of short steps skimming a wave
        // before reaching a distant ridge. Early exit still handles close hits.
        let noise = RayNoise::default();
        sphere_trace(ray, 0.08, 95.0, 1024, 1.5e-3, |p| self.eval_sdf(p, &noise))
    }

    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        (self.shade_beauty(ray, hit), self.shade_clay(ray, hit))
    }
}

impl ShoreFrame<'_> {
    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>) -> Vec3 {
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
                    let foam = self.waves.foam(xz);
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

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>) -> f32 {
        if let Some(h) = hit {
            let base = self.lighting.shade_clay(h.normal, -ray.dir, 1.0, 1.0);
            // Subtle neutral depth fog for clean distant mountain readability
            let fog = 1.0 - exp(-h.t * self.lighting.fog_density);
            lerp(base, 0.42, fog.clamp(0.0, 0.75))
        } else {
            lerp(0.42, 0.24, smoothstep(0.0, 0.55, ray.dir.y))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Evaluate every noise octave at every point, as before culling and memos.
    fn unculled(scene: &SnowShoreMacroScene, p: Vec3, t: f32) -> SdfSample {
        let xz = Vec2::new(p.x, p.z);
        let peaks = if p.z > 16.0 {
            let ridge = fbm2(xz * 0.045 + Vec2::new(4.2, -1.7), 4);
            smoothstep(16.0, 48.0, p.z) * ridge * 11.5
        } else {
            0.0
        };
        let gh = -0.11 * p.x + (fbm2(xz * 0.28, 3) - 0.5) * 0.38 + peaks;
        let ground = (p.y - gh) * 0.65;
        let a =
            sd_sphere(p - Vec3::new(-1.8, gh + 0.12, 5.2), 0.72) + (fbm2(xz * 2.5, 2) - 0.5) * 0.12;
        let b =
            sd_sphere(p - Vec3::new(-0.7, gh + 0.05, 7.6), 0.52) + (fbm2(xz * 3.1, 2) - 0.5) * 0.09;
        let rocks = a.min(b);
        let id = if rocks < ground + 0.06 {
            SURF_ROCK
        } else if p.y > 0.22 {
            SURF_SNOW
        } else {
            SURF_WET_SAND
        };
        let land = SdfSample::new(op_smooth_union(ground, rocks, 0.18), id);
        land.union(SdfSample::new(
            (p.y - scene.waves.height(xz, t)) * 0.75,
            SURF_WATER,
        ))
    }

    #[test]
    fn culling_and_memos_preserve_distance_bits_and_materials_across_seams() {
        let mut scene = SnowShoreMacroScene::new();
        let noise = RayNoise::default();
        for (t, amplitude) in [(0.0, 0.14), (4.25, -0.31), (13.0, 0.0)] {
            scene.waves.amplitude = amplitude;
            let frame = scene.frame(t);
            for ix in -16..=8 {
                let x = ix as f32 * 0.2;
                for z in [
                    3.9, 4.1, 4.4, 5.2, 5.95, 6.4, 7.0, 7.6, 8.2, 8.65, 8.9, 18.0, 45.0,
                ] {
                    let xz = Vec2::new(x, z);
                    let ground = frame.ground_height(xz, &noise);
                    let water = scene.waves.height(xz, t);
                    for y in [ground - 0.1, ground, ground + 0.8, water, 0.22, 1.35] {
                        let p = Vec3::new(x, y, z);
                        let expected = unculled(&scene, p, t);
                        let actual = frame.eval_sdf(p, &noise);
                        assert_eq!(actual.surface_id, expected.surface_id, "{p} at {t}");
                        assert_eq!(actual.dist.to_bits(), expected.dist.to_bits(), "{p} at {t}");
                    }
                }
            }
        }
    }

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
