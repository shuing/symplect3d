//! The sky of [SunsetPoleCloudsScene] along many neighboring rays.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use glam::{Vec3, Vec4};

use super::{Points, SunsetPoleCloudsScene, CLOUD_SHADOW, CLOUD_STEPS};
use crate::field::CloudMemo;
use crate::math::portable::exp;
use crate::math::Ray;
use crate::render::{RenderConfig, SampleId};
use crate::sdf::{lanes_of, Hit};

/// As many samples as the renderer traces together.
const BATCH: usize = 64;

const NO_RAY: Ray = Ray {
    origin: Vec3::ZERO,
    dir: Vec3::ZERO,
};

/// A sky computed ahead, with the frame and the ray that it belongs to.
#[derive(Clone, Copy)]
struct Ahead {
    frame: usize,
    ray: Ray,
    sky: (Vec3, f32),
}

thread_local! {
    static AHEAD: RefCell<[Ahead; BATCH]> = const {
        RefCell::new([Ahead { frame: 0, ray: NO_RAY, sky: (Vec3::ZERO, 0.0) }; BATCH])
    };
}

/// Four rays through the cloud layer.
#[derive(Clone, Copy, Default)]
struct March {
    origin: Points,
    dir: Points,
    /// Where the rays enter the layer, and the length of their steps.
    start: Vec4,
    step: Vec4,
    phase: Vec4,
    light: Points,
    trans: Vec4,
}

/// Computes the sky of one prepared frame for a batch of samples. Neighboring rays share most
/// of the cloud noise, but shading sees one ray at a time. So this runs when the batch is
/// traced, and the skies wait on the same thread until each sample is shaded.
pub(super) struct Skies<'a> {
    scene: &'a SunsetPoleCloudsScene,
    time_sec: f32,
    samples: u32,
    /// Tells this frame from every other one in [AHEAD].
    frame: usize,
}

impl<'a> Skies<'a> {
    pub(super) fn new(scene: &'a SunsetPoleCloudsScene, cfg: &RenderConfig) -> Self {
        static FRAMES: AtomicUsize = AtomicUsize::new(1);
        Self {
            scene,
            time_sec: cfg.time_sec(),
            samples: cfg.samples,
            frame: FRAMES.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Different for all samples of a batch, which are consecutive in a row.
    fn place(&self, id: SampleId) -> usize {
        id.x.wrapping_mul(self.samples).wrapping_add(id.sample) as usize % BATCH
    }

    /// The sky behind a ray, with the bits of [SunsetPoleCloudsScene::shade_sky].
    #[inline]
    pub(super) fn shade(&self, ray: &Ray, id: SampleId) -> (Vec3, f32) {
        let bits = |ray: &Ray| [ray.origin, ray.dir].map(|v| v.to_array().map(f32::to_bits));
        let ahead = AHEAD.with_borrow(|ahead| ahead[self.place(id)]);
        if ahead.frame == self.frame && bits(&ahead.ray) == bits(ray) {
            return ahead.sky;
        }
        self.scene.shade_sky(ray, self.time_sec)
    }

    /// Computes the skies of the rays that hit nothing and cross the clouds.
    pub(super) fn prepare(&self, rays: &[Ray], ids: &[SampleId], hits: &[Option<Hit>]) {
        // The place, the ray, and where its steps start with their length.
        let mut hazy = [(0, NO_RAY, 0.0, 0.0); BATCH];
        let mut count = 0;
        for ((ray, id), _) in (rays.iter().zip(ids).zip(hits))
            .filter(|(_, hit)| hit.is_none())
            .take(BATCH)
        {
            if let Some((start, step)) = self.scene.cloud_steps(ray) {
                hazy[count] = (self.place(*id), *ray, start, step);
                count += 1;
            }
        }
        let hazy = &hazy[..count];
        let mut marches = [March::default(); BATCH / 4];
        let marches = &mut marches[..count.div_ceil(4)];
        for (march, hazy) in marches.iter_mut().zip(hazy.chunks(4)) {
            // The lanes that are left repeat the last ray.
            let lanes: [_; 4] = std::array::from_fn(|i| hazy[i.min(hazy.len() - 1)]);
            *march = March {
                origin: lanes_of(lanes.map(|(_, ray, ..)| ray.origin)),
                dir: lanes_of(lanes.map(|(_, ray, ..)| ray.dir)),
                start: Vec4::from_array(lanes.map(|(.., start, _)| start)),
                step: Vec4::from_array(lanes.map(|(.., step)| step)),
                phase: Vec4::from_array(lanes.map(|(_, ray, ..)| self.scene.cloud_phase(&ray))),
                light: [Vec4::ZERO; 3],
                trans: Vec4::ONE,
            };
        }
        self.march(marches);
        AHEAD.with_borrow_mut(|ahead| {
            for (march, hazy) in marches.iter().zip(hazy.chunks(4)) {
                for (lane, (place, ray, ..)) in hazy.iter().enumerate() {
                    let light = Vec3::from_array(march.light.map(|v| v[lane]));
                    ahead[*place] = Ahead {
                        frame: self.frame,
                        ray: *ray,
                        sky: self.scene.behind_clouds(ray, light, march.trans[lane]),
                    };
                }
            }
        });
    }

    /// The operations of [SunsetPoleCloudsScene::march_clouds], one step of all rays after the
    /// other. At the same step, neighboring rays mostly sample the same lattice cells.
    fn march(&self, marches: &mut [March]) {
        thread_local! {
            static CELLS: RefCell<[[CloudMemo; 2]; CLOUD_STEPS]> =
                const { RefCell::new([const { [const { CloudMemo::new() }; 2] }; CLOUD_STEPS]) };
        }
        let SunsetPoleCloudsScene {
            wind,
            clouds,
            lighting,
            ..
        } = self.scene;
        let density = |p, memo: &mut _| clouds.density_near(p, wind, self.time_sec, memo);
        let exp = |v: Vec4| Vec4::from_array(v.to_array().map(exp));
        let sunward = lighting.sun_dir * 4.5;
        CELLS.with_borrow_mut(|cells| {
            for (i, [on_ray, toward_sun]) in cells.iter_mut().enumerate() {
                for march in &mut *marches {
                    // A ray ends when hardly any light is left.
                    let ended = march.trans.cmplt(const { Vec4::splat(0.04) });
                    if ended.all() {
                        continue;
                    }
                    let t = march.start + (i as f32 + 0.5) * march.step;
                    let p = [0, 1, 2].map(|axis| march.origin[axis] + march.dir[axis] * t);
                    let d = density(p, on_ray);
                    let dense = d.cmpgt(const { Vec4::splat(0.002) }) & !ended;
                    if !dense.any() {
                        continue;
                    }
                    let d_sun = density([0, 1, 2].map(|axis| p[axis] + sunward[axis]), toward_sun);
                    let beer = exp(-d_sun * 2.4);
                    let warm = 0.55 * beer * march.phase;
                    let cool = 1.0 - beer * 0.6;
                    let attenuation = exp(-d * march.step * 0.18);
                    for (axis, light) in march.light.iter_mut().enumerate() {
                        let lit = lighting.sun_color[axis] * warm + CLOUD_SHADOW[axis] * cool;
                        let next = *light + march.trans * (lit * (1.0 - attenuation));
                        *light = Vec4::select(dense, next, *light);
                    }
                    march.trans = Vec4::select(dense, march.trans * attenuation, march.trans);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::hash2;

    fn frame(frame: u32, samples: u32) -> RenderConfig {
        RenderConfig {
            width: 64,
            height: 36,
            frame,
            fps: 30,
            samples,
        }
    }

    /// The bits of Beauty and Clay. All NaN are alike, because their signs depend on the CPU.
    fn bits((beauty, clay): (Vec3, f32)) -> [u32; 4] {
        let bits = |v: f32| if v.is_nan() { f32::NAN } else { v }.to_bits();
        beauty.extend(clay).to_array().map(bits)
    }

    /// Consecutive samples of a row, three per pixel.
    fn ids(first: u32, count: usize) -> Vec<SampleId> {
        let id = |i| SampleId {
            x: i / 3,
            y: 7,
            sample: i % 3,
        };
        (first..first + count as u32).map(id).collect()
    }

    /// Rays of all kinds. A third of them passes below or above the clouds.
    fn rays(seed: i32, count: usize) -> Vec<Ray> {
        let ray = |i: usize| {
            let random =
                |k: i32, low: f32, high: f32| low + (high - low) * hash2(seed * 1000 + i as i32, k);
            let height = [random(0, -3.0, 9.0), random(0, 20.0, 70.0)][usize::from(i % 4 == 3)];
            let up = [random(1, 0.02, 0.9), random(1, -0.2, 0.05)][usize::from(i % 5 == 4)];
            Ray {
                origin: Vec3::new(random(2, -8.0, 8.0), height, random(3, -8.0, 8.0)),
                dir: Vec3::new(random(4, -1.0, 1.0), up, random(5, -1.0, 1.0)).normalize(),
            }
        };
        (0..count).map(ray).collect()
    }

    fn kept(skies: &Skies) -> usize {
        AHEAD.with_borrow(|ahead| ahead.iter().filter(|a| a.frame == skies.frame).count())
    }

    #[test]
    fn skies_computed_together_match_single_ones() {
        let mut scene = SunsetPoleCloudsScene::new();
        let (mut hazy, mut opaque) = (0, 0);
        // Only the last clouds are thick enough to end a march early.
        for (number, density_scale) in [(0, 0.32), (420, 0.32), (150, 4.0)] {
            scene.clouds.density_scale = density_scale;
            let cfg = frame(number, 3);
            for (seed, count) in (0..).zip([1, 2, 3, 4, 5, 31, 63, 64, 65, 200, 0].repeat(4)) {
                let skies = Skies::new(&scene, &cfg);
                let (rays, ids) = (rays(seed, count), ids(seed as u32 * 50, count));
                skies.prepare(&rays, &ids, &vec![None; count]);
                let cloudy = |ray: &&Ray| scene.cloud_steps(ray).is_some();
                let expected = rays.iter().take(BATCH).filter(cloudy).count();
                assert_eq!(kept(&skies), expected, "{count} rays");
                for (ray, id) in rays.iter().zip(ids) {
                    let sky = scene.shade_sky(ray, cfg.time_sec());
                    assert_eq!(bits(skies.shade(ray, id)), bits(sky), "{ray:?}");
                    let (_, trans) = scene.march_clouds(ray, cfg.time_sec());
                    hazy += usize::from(trans < 1.0);
                    opaque += usize::from(trans < 0.04);
                }
            }
        }
        assert!(hazy > 1000 && opaque > 100, "{hazy} hazy, {opaque} opaque");
    }

    #[test]
    fn a_sky_is_used_only_for_its_frame_and_ray() {
        let scene = SunsetPoleCloudsScene::new();
        let mut other = SunsetPoleCloudsScene::new();
        other.clouds.coverage = 0.8;
        let cfg = frame(90, 3);
        let (rays, ids) = (rays(1, 64), ids(0, 64));
        let hits = [None; 64];
        // The same samples and rays at the same time, in two scenes.
        let (skies, others) = (Skies::new(&scene, &cfg), Skies::new(&other, &cfg));
        skies.prepare(&rays, &ids, &hits);
        others.prepare(&rays[..40], &ids[..40], &hits[..40]);
        let mut different = 0;
        for (i, (ray, id)) in rays.iter().zip(&ids).enumerate() {
            let expected = bits(scene.shade_sky(ray, cfg.time_sec()));
            let another = bits(other.shade_sky(ray, cfg.time_sec()));
            assert_eq!(bits(skies.shade(ray, *id)), expected, "{ray:?}");
            assert_eq!(bits(others.shade(ray, *id)), another, "{ray:?}");
            different += usize::from(i < 40 && expected != another);
        }
        assert!(different > 10, "{different} skies differ");
        // Another ray of the same sample.
        for (i, id) in ids.iter().enumerate() {
            for ray in [
                rays[(i + 1) % 64],
                Ray {
                    origin: rays[i].origin + Vec3::X,
                    ..rays[i]
                },
            ] {
                let expected = bits(scene.shade_sky(&ray, cfg.time_sec()));
                assert_eq!(bits(skies.shade(&ray, *id)), expected, "{ray:?}");
            }
        }
    }
}
