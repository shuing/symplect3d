//! The work of the kernels, taken from the built-in scenes of the engine where they do it.

use std::array::from_fn;

use symplect3d::glam::Vec3;
use symplect3d::math;
use symplect3d::render::{RenderConfig, Scene, SceneFrame};
use symplect3d::scenes::{SnowShoreMacroScene, SunsetPoleCloudsScene};
use symplect3d::sdf;

use crate::abi::{Air, Cloud, Hit, Ray, Step, Waves};
use crate::wide::STEPS;

const SIZE: [u32; 2] = [640, 360];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    NoiseNear,
    NoiseFar,
    March,
    Particles,
    Density,
}

impl Kernel {
    pub const ALL: [Self; 5] = [
        Self::NoiseNear,
        Self::NoiseFar,
        Self::March,
        Self::Particles,
        Self::Density,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::NoiseNear => "noise-near",
            Self::NoiseFar => "noise-far",
            Self::March => "march",
            Self::Particles => "particles",
            Self::Density => "density",
        }
    }

    /// Items for one call: a row of points, and the batches of the engine for the others.
    pub fn batch(self) -> usize {
        match self {
            Self::NoiseNear | Self::NoiseFar => 512,
            Self::March => 64,
            Self::Particles => 256,
            Self::Density => 64 * STEPS,
        }
    }
}

/// The shore at one instant. The engine and the other versions take different types.
pub struct Shore<'a> {
    pub waves: Waves,
    pub rays: Vec<Ray>,
    pub frame: Box<dyn SceneFrame + 'a>,
    pub engine_rays: Vec<math::Ray>,
}

impl<'a> Shore<'a> {
    pub fn new(scene: &'a SnowShoreMacroScene, frame: u32, rays: Vec<math::Ray>) -> Self {
        let [width, height] = SIZE;
        let config = RenderConfig {
            width,
            height,
            frame,
            fps: 30,
            samples: 1,
        };
        Self {
            waves: Waves::new(&scene.waves, config.time_sec()),
            rays: rays.iter().map(Ray::from).collect(),
            frame: scene
                .prepare_frame(config)
                .expect("the shore has no invalid frames"),
            engine_rays: rays,
        }
    }

    /// The rays of a picture of the shore, row by row.
    pub fn picture(scene: &'a SnowShoreMacroScene, frame: u32) -> Self {
        let camera = scene.camera(frame as f32 / 30.0);
        Self::new(
            scene,
            frame,
            picture(|x, y| Some(camera.ray(x, y, SIZE[0], SIZE[1], (0.5, 0.5)))),
        )
    }
}

fn picture(ray: impl Fn(u32, u32) -> Option<math::Ray>) -> Vec<math::Ray> {
    let [width, height] = SIZE;
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .filter_map(|(x, y)| ray(x, y))
        .collect()
}

pub struct Inputs<'a> {
    /// The wind and the clouds at `time` in s
    pub pole: SunsetPoleCloudsScene,
    pub time: f32,
    pub near: [Vec<f32>; 2],
    pub far: [Vec<f32>; 2],
    pub shore: Shore<'a>,
    pub air: Air,
    pub step: Step,
    pub positions: [Vec<f32>; 3],
    pub velocities: [Vec<f32>; 3],
    pub cloud: Cloud,
    pub samples: [Vec<f32>; 3],
}

impl<'a> Inputs<'a> {
    pub fn new(scene: &'a SnowShoreMacroScene) -> Self {
        // Neighbouring points of the ground 1 cm apart, and points all over it
        const POINTS: usize = 1 << 16;
        let spacing = 0.01 * 0.28;
        let row = Kernel::NoiseNear.batch();
        let near = [
            (0..POINTS).map(|i| (i % row) as f32 * spacing).collect(),
            (0..POINTS).map(|i| (i / row) as f32 * spacing).collect(),
        ];
        let mut random = Random(1);
        let far = from_fn(|_| (0..POINTS).map(|_| random.within(14.0)).collect());

        const PARTICLES: usize = 1 << 12;
        let mut spread = |sizes: [f32; 3]| {
            sizes.map(|size| (0..PARTICLES).map(|_| random.within(size)).collect())
        };
        let (positions, velocities) = (spread([20.0, 8.0, 20.0]), spread([3.0, 3.0, 3.0]));
        let pole = SunsetPoleCloudsScene::default();
        let samples = cloud_samples(&pole, 1.0);
        let shore = Shore::picture(scene, 0);
        Self::at(
            pole,
            1.0,
            [near, far],
            shore,
            [positions, velocities, samples],
        )
    }

    /// Any points, in the wind and the clouds of the pole at `time`.
    pub fn at(
        pole: SunsetPoleCloudsScene,
        time: f32,
        [near, far]: [[Vec<f32>; 2]; 2],
        shore: Shore<'a>,
        [positions, velocities, samples]: [[Vec<f32>; 3]; 3],
    ) -> Self {
        Self {
            near,
            far,
            shore,
            air: Air::new(&pole.wind, time),
            step: Step {
                gravity: [0.0, -9.81, 0.0],
                drag: 1.8,
                dt: 1.0 / 60.0,
            },
            positions,
            velocities,
            cloud: Cloud::new(&pole.clouds, &pole.wind, time),
            samples,
            pole,
            time,
        }
    }

    pub fn count(&self, kernel: Kernel) -> usize {
        match kernel {
            Kernel::NoiseNear => self.near[0].len(),
            Kernel::NoiseFar => self.far[0].len(),
            Kernel::March => self.shore.rays.len(),
            Kernel::Particles => self.positions[0].len(),
            Kernel::Density => self.samples[0].len(),
        }
    }
}

/// The points at which every fourth row of a picture of the pole asks for the clouds.
fn cloud_samples(pole: &SunsetPoleCloudsScene, time: f32) -> [Vec<f32>; 3] {
    let camera = pole.camera(time);
    let rays = picture(|x, y| {
        let ray = camera.ray(x, y, SIZE[0], SIZE[1], (0.5, 0.5));
        (y % 4 == 0 && ray.dir.y > 0.02).then_some(ray)
    });
    let mut samples = [(); 3].map(|_| Vec::new());
    for ray in rays {
        let base = ((pole.clouds.base_altitude - ray.origin.y) / ray.dir.y).max(2.0);
        let top = ((pole.clouds.top_altitude - ray.origin.y) / ray.dir.y).min(240.0);
        if top <= base {
            continue;
        }
        let dt = (top - base) / 14.0;
        for i in 0..STEPS {
            let p = ray.origin + ray.dir * (base + (i as f32 + 0.5) * dt);
            for (samples, p) in samples.iter_mut().zip(p.to_array()) {
                samples.push(p);
            }
        }
    }
    samples
}

pub struct Outputs {
    pub values: Vec<f32>,
    pub hits: Vec<Hit>,
    pub engine_hits: Vec<Option<sdf::Hit>>,
    pub velocities: [Vec<f32>; 3],
    /// For each call, whether all its particles stayed finite
    pub finite: Vec<bool>,
}

impl Outputs {
    /// Items after the last result, which no version should write
    pub const SPARE: usize = 16;

    /// Filled with values that no version computes, so that a missing result differs.
    pub fn new(inputs: &Inputs) -> Self {
        const UNWRITTEN: f32 = -12_345.678;
        let values = Kernel::ALL
            .map(|kernel| inputs.count(kernel))
            .into_iter()
            .max()
            .unwrap();
        let rays = inputs.shore.rays.len() + Self::SPARE;
        let particles = inputs.positions[0].len() + Self::SPARE;
        let unwritten = Hit {
            surface_id: u32::MAX,
            ..Hit::default()
        };
        Self {
            values: vec![UNWRITTEN; values + Self::SPARE],
            hits: vec![unwritten; rays],
            engine_hits: vec![None; rays],
            velocities: from_fn(|_| vec![UNWRITTEN; particles]),
            finite: vec![true; particles],
        }
    }
}

/// A sequence of numbers that is the same on every machine (SplitMix64).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let v = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (v >> 32) as u32
    }

    /// A number between `-size` and `size`.
    pub fn within(&mut self, size: f32) -> f32 {
        (self.next() >> 8) as f32 * (2.0 * size / 16_777_216.0) - size
    }

    pub fn direction(&mut self) -> Vec3 {
        Vec3::from_array(from_fn(|_| self.within(1.0))).normalize_or_zero()
    }
}
