//! Built-in Scene 2: snow_shore_macro
//!
//! Snow-dusted shoreline with weathered coastal boulders, wet reflective sand,
//! breaking shoreline surf with lacy foam, and distant atmospheric snow peaks.

use std::sync::LazyLock;

use glam::{BVec4A, Vec2, Vec3, Vec4};

use crate::camera::Camera;
use crate::field::{WaveField, WaveFrame};
use crate::material::{snow_material, wet_sand_material, LightingRig, Material};
use crate::math::{any, lerp, portable::exp, sin4, smoothstep, Fbm2Batch, Fbm2Table, Ray};
use crate::render::{RenderConfig, Scene, SceneFrame};
use crate::sdf::{smooth_union4, sphere_trace_batch, Hit, SdfBatch, SdfLanes};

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
/// Noise cells per unit of length on the boulders.
const ROCK_1_GRAIN: f32 = 2.5;
const ROCK_2_GRAIN: f32 = 3.1;
/// No boulder extends farther than this from its center.
const ROCK_REACH: f32 = ROCK_1_RADIUS + ROCK_1_NOISE;

/// Rays are followed between these distances.
const NEAR: f32 = 0.08;
const FAR: f32 = 95.0;

/// Noise cells per unit of length on the ground.
const UNDULATION: f32 = 0.28;
const RIDGE: f32 = 0.045;
const RIDGE_OFFSET: Vec2 = Vec2::new(4.2, -1.7);

/// The noise of the ground from one corner to the other, and that of the boulders around them.
/// It does not change with time.
struct GroundTable {
    undulation: Fbm2Table<3, 65536>,
    ridge: Fbm2Table<4, 8192>,
    rock_1: Fbm2Table<2, 2048>,
    rock_2: Fbm2Table<2, 2048>,
}

static GROUND: LazyLock<GroundTable> = LazyLock::new(|| {
    let (min, max) = (GroundTable::MIN, GroundTable::MAX);
    let ridge = |xz: Vec2| xz * RIDGE + RIDGE_OFFSET;
    let (rocks_min, rocks_max) = (GroundTable::ROCKS_MIN, GroundTable::ROCKS_MAX);
    GroundTable {
        undulation: Fbm2Table::new(min * UNDULATION, max * UNDULATION),
        ridge: Fbm2Table::new(ridge(min), ridge(max)),
        rock_1: Fbm2Table::new(rocks_min * ROCK_1_GRAIN, rocks_max * ROCK_1_GRAIN),
        rock_2: Fbm2Table::new(rocks_min * ROCK_2_GRAIN, rocks_max * ROCK_2_GRAIN),
    }
});

impl GroundTable {
    // X and Z. The rays of the built-in camera stay inside for the first 50 seconds, even in
    // pictures of 21:9.
    const MIN: Vec2 = Vec2::new(-90.0, -4.0);
    const MAX: Vec2 = Vec2::new(86.0, 100.0);
    // Boulders need their noise only where they are less than BLEND farther away than the
    // ground. For a point `up` above and `h` beside the center of a boulder, the distance to
    // the center minus 0.65 * up is at least sqrt(1 - 0.65 * 0.65) * h. This keeps h below
    // 1.445 for the first boulder and below 1.083 for the second.
    const ROCKS_MIN: Vec2 = Vec2::new(-3.3, 3.7);
    const ROCKS_MAX: Vec2 = Vec2::new(0.4, 8.7);

    #[inline]
    fn height(&self, xz: [Vec4; 2]) -> Vec4 {
        ground_profile(xz, |p| self.undulation.sample(p), |p| self.ridge.sample(p))
    }

    /// Whether the table has every step along a ray. Rounding keeps the points of a ray in
    /// order, so all of them lie between the first and the last. The samples for a normal
    /// lie less than 4 mm away, and the tables have a whole cell to spare.
    fn covers(ray: &Ray) -> bool {
        [NEAR, FAR].iter().all(|&t| {
            let p = ray.at(t);
            let xz = Vec2::new(p.x, p.z);
            xz.cmpge(Self::MIN).all() && xz.cmple(Self::MAX).all()
        })
    }
}

/// Ground height profile: gently sloping snow-dusted shore on x < 0, wet sand near x = 0, water on x > 0.
#[inline]
fn ground_profile(
    [x, z]: [Vec4; 2],
    undulation: impl FnOnce([Vec4; 2]) -> Vec4,
    ridge: impl FnOnce([Vec4; 2]) -> Vec4,
) -> Vec4 {
    let slope = -0.11 * x;
    let undul = (undulation([x * UNDULATION, z * UNDULATION]) - 0.5) * 0.38;
    const PEAKS: Vec4 = Vec4::splat(16.0);
    let distant_peaks = if any(z.cmpgt(PEAKS)) {
        let ridge = ridge([x * RIDGE + RIDGE_OFFSET.x, z * RIDGE + RIDGE_OFFSET.y]);
        // smoothstep(16.0, 48.0, z) in lanes, exactly zero in front of the peaks
        let t = ((z - 16.0) / (48.0 - 16.0)).clamp(Vec4::ZERO, Vec4::ONE);
        t * t * (3.0 - 2.0 * t) * ridge * 11.5
    } else {
        Vec4::ZERO
    };
    slope + undul + distant_peaks
}

/// Noise cells shared by the steps of neighboring rays that leave the [GroundTable]. Most
/// steps are far shorter than a cell of the low-frequency ground, so they can skip its hashes.
#[derive(Default)]
struct RayNoise {
    undulation: Fbm2Batch<3>,
    ridge: Fbm2Batch<4>,
    ripple: RippleNoise,
}

type RippleNoise = Fbm2Batch<{ WaveFrame::RIPPLE_OCTAVES }>;

/// The noise of the ripples on the water near the camera.
struct RippleTable(Fbm2Table<{ WaveFrame::RIPPLE_OCTAVES }, 131072>);

static RIPPLES: LazyLock<RippleTable> =
    LazyLock::new(|| RippleTable(Fbm2Table::new(RippleTable::MIN, RippleTable::MAX)));

impl RippleTable {
    // In the coordinates of WaveFrame::ripple_coord, which drift with time. For the first 30
    // seconds of the built-in camera, at least 98% of the lookups are inside. Waves hide most
    // of the water behind, and a box for all of it would need four times the memory.
    const MIN: Vec2 = Vec2::new(-3.0, 0.0);
    const MAX: Vec2 = Vec2::new(48.0, 70.0);

    /// Takes any points. The memo serves those outside the table.
    #[inline(always)]
    fn sample(&self, [x, z]: [Vec4; 2], memo: &mut RippleNoise) -> Vec4 {
        const MIN: [Vec4; 2] = [
            Vec4::splat(RippleTable::MIN.x),
            Vec4::splat(RippleTable::MIN.y),
        ];
        const MAX: [Vec4; 2] = [
            Vec4::splat(RippleTable::MAX.x),
            Vec4::splat(RippleTable::MAX.y),
        ];
        let inside = x.cmpge(MIN[0]) & x.cmple(MAX[0]) & z.cmpge(MIN[1]) & z.cmple(MAX[1]);
        if any(!inside) {
            return Self::sample_outside([x, z], memo);
        }
        self.0.sample([x, z])
    }

    #[cold]
    #[inline(never)]
    fn sample_outside(xz: [Vec4; 2], memo: &mut RippleNoise) -> Vec4 {
        memo.sample(xz)
    }
}

impl RayNoise {
    #[inline]
    fn ground_height(&mut self, xz: [Vec4; 2]) -> Vec4 {
        ground_profile(xz, |p| self.undulation.sample(p), |p| self.ridge.sample(p))
    }
}

/// [WaveFrame::swell] at four points in lanes.
struct SwellLanes {
    amplitude: f32,
    primary: SineLanes,
    secondary: SineLanes,
}

/// One sine of the swell.
struct SineLanes {
    direction: Vec2,
    wave_number: f32,
    phase_offset: f32,
}

impl SwellLanes {
    // WaveField::at_time derives the same constants. Change both.
    fn new(waves: &WaveField, t: f32) -> Self {
        let d = waves.direction.normalize_or_zero();
        let k = std::f32::consts::TAU / waves.wavelength.max(0.1);
        let phase = t * waves.speed * k;
        Self {
            amplitude: waves.amplitude,
            primary: SineLanes {
                direction: d,
                wave_number: k,
                phase_offset: phase,
            },
            secondary: SineLanes {
                direction: Vec2::new(d.x * 0.85 - d.y * 0.52, d.x * 0.52 + d.y * 0.85),
                wave_number: k * 1.65,
                phase_offset: phase * 1.25,
            },
        }
    }

    #[inline]
    fn height(&self, xz: [Vec4; 2]) -> Vec4 {
        self.amplitude * (0.65 * self.primary.at(xz) + 0.25 * self.secondary.at(xz))
    }
}

impl SineLanes {
    #[inline]
    fn at(&self, [x, z]: [Vec4; 2]) -> Vec4 {
        let along = x * self.direction.x + z * self.direction.y;
        sin4(along * self.wave_number - self.phase_offset)
    }
}

/// Procedural snow-dusted shoreline scene with breaking waves and distant mountains.
pub struct SnowShoreMacroScene {
    pub waves: WaveField,
    pub lighting: LightingRig,
}

struct ShoreFrame<'a> {
    waves: WaveFrame,
    swell: SwellLanes,
    ground: &'a GroundTable,
    ripples: &'a RippleTable,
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
            swell: SwellLanes::new(&self.waves, time_sec),
            ground: &GROUND,
            ripples: &RIPPLES,
            lighting: &self.lighting,
        }
    }
}

/// The shore for rays that stay on the [GroundTable].
struct OnTable<'a>(&'a ShoreFrame<'a>);

/// The shore for other rays.
struct OffTable<'a>(&'a ShoreFrame<'a>);

impl SdfLanes for OnTable<'_> {
    type Cache = RippleNoise;

    #[inline(always)]
    fn sample(&self, p: [Vec4; 3], ripple: &mut RippleNoise) -> SdfBatch {
        self.0
            .eval_sdf(p, self.0.ground.height([p[0], p[2]]), ripple)
    }
}

impl SdfLanes for OffTable<'_> {
    type Cache = RayNoise;

    #[inline(always)]
    fn sample(&self, p: [Vec4; 3], noise: &mut RayNoise) -> SdfBatch {
        let gh = noise.ground_height([p[0], p[2]]);
        self.0.eval_sdf(p, gh, &mut noise.ripple)
    }
}

impl ShoreFrame<'_> {
    /// The distance from points above ground of height `gh`.
    #[inline(always)]
    fn eval_sdf(&self, [x, y, z]: [Vec4; 3], gh: Vec4, ripple: &mut RippleNoise) -> SdfBatch {
        const SNOW: Vec4 = SdfBatch::id(SURF_SNOW);
        const WET_SAND: Vec4 = SdfBatch::id(SURF_WET_SAND);
        const WATER: Vec4 = SdfBatch::id(SURF_WATER);
        const SNOW_LINE: Vec4 = Vec4::splat(0.22);
        let mut dist = (y - gh) * 0.65;
        let mut surface_id = Vec4::select(y.cmpgt(SNOW_LINE), SNOW, WET_SAND);

        // Most steps are so far away from the boulders in Z that they need no square root.
        let rock_row = (z - ROCK_1.z).abs().min((z - ROCK_2.z).abs()) - ROCK_REACH;
        if any(reaches(rock_row, dist)) {
            (dist, surface_id) = self.add_rocks([x, y, z], gh, dist, surface_id);
        }

        // Add the swell and then the ripples only where the water can be nearer than the land.
        let water_distance = |height: Vec4| (y - height) * 0.75;
        let near_water = !dist.cmple((y - self.waves.max_height()) * 0.75);
        if any(near_water) {
            let swell = self.swell.height([x, z]);
            if any(!dist.cmple(water_distance(swell + self.waves.max_ripple()))) {
                let coord = self.waves.ripple_coord([x, z]);
                let ripple = self.ripples.sample(coord, ripple);
                let water = water_distance(swell + self.waves.ripple(ripple));
                let wet = !dist.cmple(water);
                dist = Vec4::select(wet, water, dist);
                surface_id = Vec4::select(wet, WATER, surface_id);
            }
        }
        SdfBatch { dist, surface_id }
    }

    /// The distance and the surface after a smooth union of the boulders with the ground.
    // Not inlined, to leave the registers to the steps that are far from the boulders.
    #[inline(never)]
    fn add_rocks(
        &self,
        [x, y, z]: [Vec4; 3],
        gh: Vec4,
        d_ground: Vec4,
        surface_id: Vec4,
    ) -> (Vec4, Vec4) {
        const ROCK: Vec4 = SdfBatch::id(SURF_ROCK);
        // The lanes of sd_sphere.
        let sphere = |center: Vec3, radius: f32| {
            let (x, y, z) = (x - center.x, y - (gh + center.y), z - center.z);
            let square = x * x + y * y + z * z;
            Vec4::from_array(square.to_array().map(f32::sqrt)) - radius
        };
        let r1 = sphere(ROCK_1, ROCK_1_RADIUS);
        let r2 = sphere(ROCK_2, ROCK_2_RADIUS);
        let near = reaches((r1 - ROCK_1_NOISE).min(r2 - ROCK_2_NOISE), d_ground);
        if !any(near) {
            return (d_ground, surface_id);
        }
        let grain = |table: &Fbm2Table<2, 2048>, scale: f32| table.sample([x * scale, z * scale]);
        let a = r1 + (grain(&self.ground.rock_1, ROCK_1_GRAIN) - 0.5) * ROCK_1_NOISE;
        let b = r2 + (grain(&self.ground.rock_2, ROCK_2_GRAIN) - 0.5) * ROCK_2_NOISE;
        let rocks = a.min(b);
        // The table is wrong in the other lanes, which may lie anywhere.
        let is_rock = near & rocks.cmplt(d_ground + 0.06);
        (
            Vec4::select(near, smooth_union4(d_ground, rocks, BLEND), d_ground),
            Vec4::select(is_rock, ROCK, surface_id),
        )
    }
}

/// Where boulders can change the ground if they are at least `bound` away. Farther away the
/// smooth union is exactly ground, and the rock ID cannot win either.
#[inline(always)]
fn reaches(bound: Vec4, d_ground: Vec4) -> BVec4A {
    // Test the gap exactly as op_smooth_union does.
    const GAP: Vec4 = Vec4::splat(BLEND);
    !(bound - d_ground).cmpge(GAP)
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
        let mut hit = [None];
        self.trace_batch(std::slice::from_ref(ray), &mut hit);
        hit[0]
    }

    fn trace_batch(&self, rays: &[Ray], hits: &mut [Option<Hit>]) {
        // Shallow rays can spend hundreds of short steps skimming a wave
        // before reaching a distant ridge. Early exit still handles close hits.
        const STEPS: u32 = 1024;
        const EPSILON: f32 = 1.5e-3;
        if rays.iter().all(GroundTable::covers) {
            sphere_trace_batch(rays, hits, NEAR, FAR, STEPS, EPSILON, &OnTable(self));
        } else {
            sphere_trace_batch(rays, hits, NEAR, FAR, STEPS, EPSILON, &OffTable(self));
        }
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
    use crate::math::fbm2;
    use crate::sdf::{lanes_of, op_smooth_union, sd_sphere, sphere_trace, SdfSample};

    fn ground_height(xz: Vec2) -> f32 {
        let peaks = if xz.y > 16.0 {
            let ridge = fbm2(xz * 0.045 + Vec2::new(4.2, -1.7), 4);
            smoothstep(16.0, 48.0, xz.y) * ridge * 11.5
        } else {
            0.0
        };
        -0.11 * xz.x + (fbm2(xz * 0.28, 3) - 0.5) * 0.38 + peaks
    }

    // Evaluate every noise octave at one point, as before culling, memos and lanes.
    fn unculled(scene: &SnowShoreMacroScene, p: Vec3, t: f32) -> SdfSample {
        let xz = Vec2::new(p.x, p.z);
        let gh = ground_height(xz);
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
        let mut noise = RayNoise::default();
        for (t, amplitude) in [(0.0, 0.14), (4.25, -0.31), (13.0, 0.0)] {
            scene.waves.amplitude = amplitude;
            let frame = scene.frame(t);
            let mut points = Vec::new();
            for ix in -16..=8 {
                let x = ix as f32 * 0.2;
                for z in [
                    3.9, 4.1, 4.4, 5.2, 5.95, 6.4, 7.0, 7.6, 8.2, 8.65, 8.9, 16.1, 18.0, 45.0,
                ] {
                    let xz = Vec2::new(x, z);
                    let ground = ground_height(xz);
                    let water = scene.waves.height(xz, t);
                    let heights = [ground - 0.1, ground, ground + 0.8, water, 0.22, 1.35];
                    points.extend(heights.map(|y| Vec3::new(x, y, z)));
                }
            }
            let expected: Vec<_> = points.iter().map(|&p| unculled(&scene, p, t)).collect();
            // Lanes above one another, in neighboring places and far apart.
            for stride in [1, 7, 400] {
                for i in 0..points.len() {
                    let lanes = [0, 1, 2, 3].map(|lane| (i + lane * stride) % points.len());
                    let p = lanes_of(lanes.map(|i| points[i]));
                    let xz = [p[0], p[2]];
                    for gh in [GROUND.height(xz), noise.ground_height(xz)] {
                        let actual = frame.eval_sdf(p, gh, &mut noise.ripple);
                        for (lane, i) in lanes.into_iter().enumerate() {
                            let (p, expected) = (points[i], expected[i]);
                            let dist = actual.dist[lane];
                            let id = actual.surface_id[lane];
                            assert_eq!(id, f32::from(expected.surface_id), "{p} at {t}");
                            assert_eq!(dist.to_bits(), expected.dist.to_bits(), "{p} at {t}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn boulders_have_the_same_bits_wherever_they_reach_the_ground() {
        let scene = SnowShoreMacroScene::new();
        let frame = scene.frame(0.0);
        let mut points = Vec::new();
        for (rock, extent) in [
            (ROCK_1, ROCK_1_RADIUS + ROCK_1_NOISE),
            (ROCK_2, ROCK_2_RADIUS + ROCK_2_NOISE),
        ] {
            let slope = (1.0_f32 - 0.65 * 0.65).sqrt();
            let reach = (BLEND + extent + 0.65 * rock.y) / slope;
            let center = Vec2::new(rock.x, rock.z);
            assert!(GroundTable::ROCKS_MIN.cmplt(center - reach).all());
            assert!(GroundTable::ROCKS_MAX.cmpgt(center + reach).all());
            for i in 0..64 {
                let beside = Vec2::from_angle(i as f32 * std::f32::consts::TAU / 64.0);
                for h in [0.3, 0.6, 0.8, 0.85, 0.9, 0.95, 0.999, 1.001].map(|h| h * reach) {
                    let xz = center + beside * h;
                    // The height where the boulder reaches farthest, and some below.
                    for up in [1.0, 0.9, 0.5, 0.0].map(|share| share * h * 0.65 / slope) {
                        points.push(Vec3::new(xz.x, ground_height(xz) + rock.y + up, xz.y));
                    }
                }
            }
        }
        for stride in [1, 37] {
            for i in 0..points.len() {
                let lanes = [0, 1, 2, 3].map(|lane| points[(i + lane * stride) % points.len()]);
                let p = lanes_of(lanes);
                let gh = GROUND.height([p[0], p[2]]);
                let actual = frame.eval_sdf(p, gh, &mut RippleNoise::default());
                for (lane, p) in lanes.into_iter().enumerate() {
                    let expected = unculled(&scene, p, 0.0);
                    let (dist, id) = (actual.dist[lane], actual.surface_id[lane]);
                    assert_eq!(id, f32::from(expected.surface_id), "{p}");
                    assert_eq!(dist.to_bits(), expected.dist.to_bits(), "{p}");
                }
            }
        }
    }

    #[test]
    fn ripples_have_the_same_bits_on_and_off_their_table() {
        let (min, max) = (RippleTable::MIN, RippleTable::MAX);
        let mut points = Vec::new();
        for i in 0..200 {
            let place = min + (max - min) * (i as f32 / 199.0);
            // Next to the edge, and farther away than the spare cells of the table reach.
            for beyond in [-9.0, -0.001, 0.0, 0.001, 9.0] {
                points.extend([
                    Vec2::new(min.x - beyond, place.y),
                    Vec2::new(max.x + beyond, place.y),
                    Vec2::new(place.x, min.y - beyond),
                    Vec2::new(place.x, max.y + beyond),
                ]);
            }
        }
        points.extend([Vec2::NAN, Vec2::new(9.0, f32::INFINITY)]);
        let mut memo = RippleNoise::default();
        // All lanes at the same edge, at different edges and at different distances.
        for stride in [20, 1, 5, 4] {
            for i in 0..points.len() {
                let lanes = [0, 1, 2, 3].map(|lane| points[(i + lane * stride) % points.len()]);
                let xz = [lanes.map(|p| p.x), lanes.map(|p| p.y)].map(Vec4::from_array);
                let actual = RIPPLES.sample(xz, &mut memo).to_array().map(f32::to_bits);
                let expected = lanes.map(|p| fbm2(p, WaveFrame::RIPPLE_OCTAVES as u32).to_bits());
                assert_eq!(actual, expected, "{lanes:?}");
            }
        }
    }

    #[test]
    fn swell_lanes_have_the_bits_of_the_wave_field() {
        let mut waves = SnowShoreMacroScene::new().waves;
        for (t, amplitude, wavelength) in [(0.0, 0.14, 4.6), (29.97, -0.31, 4.6), (3.5, 0.2, 0.0)] {
            (waves.amplitude, waves.wavelength) = (amplitude, wavelength);
            let (frame, lanes) = (waves.at_time(t), SwellLanes::new(&waves, t));
            for i in 0..4000 {
                let points = [0, 1, 2, 3].map(|lane| {
                    let i = (4 * i + lane) as f32;
                    Vec2::new((i * 0.37) % 130.0 - 65.0, (i * 0.11) % 100.0 - 3.0)
                });
                let xz = [points.map(|p| p.x), points.map(|p| p.y)].map(Vec4::from_array);
                let actual = lanes.height(xz).to_array().map(f32::to_bits);
                assert_eq!(
                    actual,
                    points.map(|p| frame.swell(p).to_bits()),
                    "{points:?}"
                );
            }
        }
    }

    // The hits of a batch must be those of single rays without tables, culling, memos or lanes.
    fn assert_plain_hits(scene: &SnowShoreMacroScene, rays: &[Ray], t: f32) -> Vec<Option<Hit>> {
        let mut hits = vec![None; rays.len()];
        scene.frame(t).trace_batch(rays, &mut hits);
        for (ray, hit) in rays.iter().zip(&hits) {
            let expected = sphere_trace(ray, 0.08, 95.0, 1024, 1.5e-3, |p| unculled(scene, p, t));
            let bits = |hit: &Hit| (hit.t.to_bits(), hit.normal, hit.surface_id);
            assert_eq!(
                hit.as_ref().map(bits),
                expected.as_ref().map(bits),
                "{ray:?}"
            );
        }
        hits
    }

    #[test]
    fn rays_that_leave_the_ground_table_hit_the_same_ground() {
        let scene = SnowShoreMacroScene::new();
        let (min, max) = (GroundTable::MIN, GroundTable::MAX);
        let (mut inside, mut all) = (Vec::new(), Vec::new());
        for i in 0..32 {
            let place = min + (max - min) * (0.1 + 0.25 * (i / 8) as f32);
            // Next to the edge, and farther away than the spare cells reach.
            let beyond = [-9.0, -0.001, 0.001, 9.0][i % 4];
            for (edge, outward) in [
                (Vec2::new(min.x, place.y), Vec2::NEG_X),
                (Vec2::new(max.x, place.y), Vec2::X),
                (Vec2::new(place.x, min.y), Vec2::NEG_Y),
                (Vec2::new(place.x, max.y), Vec2::Y),
            ] {
                let end = edge + outward * beyond;
                let end = Vec3::new(end.x, 1.0 + (i % 8) as f32, end.y);
                let dir = Vec3::new(outward.x, -0.05, outward.y).normalize();
                // The last or the first step of the ray is at the end.
                let leaving = Ray {
                    origin: end - dir * FAR,
                    dir,
                };
                let dir = Vec3::new(-outward.x, -0.05, -outward.y).normalize();
                let entering = Ray {
                    origin: end - dir * NEAR,
                    dir,
                };
                for ray in [leaving, entering] {
                    assert_eq!(GroundTable::covers(&ray), beyond < 0.0, "{ray:?}");
                    all.push(ray);
                    if beyond < 0.0 {
                        inside.push(ray);
                    }
                }
            }
        }
        // One ray outside sends its whole batch along the other path.
        for rays in [&inside, &all] {
            let hits = assert_plain_hits(&scene, rays, 2.5);
            let met = hits.iter().flatten().count();
            assert!(met > rays.len() / 2, "{met} of {}", rays.len());
        }
        let lost = Ray {
            origin: Vec3::NAN,
            dir: Vec3::Z,
        };
        assert!(!GroundTable::covers(&lost));
    }

    #[test]
    fn the_ground_table_covers_the_built_in_camera() {
        let scene = SnowShoreMacroScene::new();
        for t in [0.0, 30.0, 50.0] {
            for (x, y) in [(0, 0), (2559, 0), (0, 1079), (2559, 1079), (1280, 540)] {
                let ray = scene.camera(t).ray(x, y, 2560, 1080, (0.5, 0.5));
                assert!(GroundTable::covers(&ray), "{x},{y} at {t}");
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
            let rays: Vec<_> = (x - 11..x + 12)
                .map(|x| camera.ray(x, y, 640, 360, (0.5, 0.5)))
                .collect();
            assert_plain_hits(&scene, &rays, 0.0);
        }
    }
}
