//! Compares the results of every version with those of the public functions of the engine.

use std::array::from_fn;
use std::collections::BTreeMap;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::field::ParticleField;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::{self, fbm2};
use symplect3d::scenes::{SnowShoreMacroScene, SunsetPoleCloudsScene};

use crate::abi::Hit;
use crate::inputs::{Inputs, Kernel, Outputs, Random, Shore};
use crate::versions::{self, run};

/// Values at which rounding, conversion to integers or comparison may take another turn.
const EDGES: [f32; 23] = [
    0.0,
    -0.0,
    1e-30,
    -1e-30,
    0.5,
    0.999_999_94,
    1.0,
    -1.0,
    8_388_607.5,
    -8_388_608.0,
    8_388_609.0,
    16_777_216.0,
    2_147_483_520.0,
    2_147_483_648.0,
    -2_147_483_648.0,
    -2_147_483_904.0,
    1e10,
    -1e30,
    f32::MAX,
    f32::MIN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
];

/// Mostly numbers between `-size` and `size`, and one of [EDGES] every `rarity` times.
fn odd(random: &mut Random, size: f32, rarity: u32) -> f32 {
    if random.next() % rarity == 0 {
        EDGES[random.next() as usize % EDGES.len()]
    } else {
        random.within(size)
    }
}

/// The first items of the benchmark, for calls of all short lengths.
fn beginning<'a>(scene: &'a SnowShoreMacroScene, all: &Inputs) -> Inputs<'a> {
    const COUNT: usize = 1 << 10;
    // Rays through the horizon, where some hit and some miss
    let rays = all.shore.engine_rays[640 * 90 + 300..][..COUNT].to_vec();
    fn first<const N: usize>(axes: &[Vec<f32>; N]) -> [Vec<f32>; N] {
        axes.each_ref().map(|axis| axis[..COUNT].to_vec())
    }
    Inputs::at(
        SunsetPoleCloudsScene::default(),
        all.time,
        [first(&all.near), first(&all.far)],
        Shore::new(scene, 0, rays),
        [
            first(&all.positions),
            first(&all.velocities),
            first(&all.samples),
        ],
    )
}

/// Points and rays that a picture does not have, and the shore at another time.
fn oddities(scene: &SnowShoreMacroScene) -> Inputs<'_> {
    let mut random = Random(2);
    let pairs = EDGES
        .iter()
        .flat_map(|&x| EDGES.iter().map(move |&y| (x, y)));
    let mut points: Vec<_> = pairs.collect();
    points.extend((0..1 << 14).map(|_| (odd(&mut random, 20.0, 8), odd(&mut random, 20.0, 8))));
    let (x, y): (Vec<f32>, Vec<f32>) = points.into_iter().unzip();

    let rays = (0..1 << 13).map(|_| {
        let near = [6.0, 3.0, 12.0].map(|size| odd(&mut random, size, 40));
        let dir = match random.next() % 40 {
            0 => Vec3::ZERO,
            1 => Vec3::from_array(from_fn(|_| odd(&mut random, 1.0, 2))),
            _ => random.direction(),
        };
        math::Ray {
            origin: Vec3::from_array(near),
            dir,
        }
    });
    let shore = Shore::new(scene, 420, rays.collect());

    let mut axes = |sizes: [f32; 3], rarity: u32| {
        sizes.map(|size| {
            (0..1 << 13)
                .map(|_| odd(&mut random, size, rarity))
                .collect::<Vec<_>>()
        })
    };
    let (positions, velocities) = (axes([20.0; 3], 60), axes([3.0; 3], 60));
    let mut samples = axes([400.0, 1.0, 400.0], 40);
    let mut pole = SunsetPoleCloudsScene::default();
    // Now the second octave of the gusts overflows at some points that are finite.
    pole.wind.turbulence_scale = 1.0;
    let (base, top) = (pole.clouds.base_altitude, pole.clouds.top_altitude);
    samples[1]
        .iter_mut()
        .for_each(|y| *y = (base + top + *y * (top - base) * 1.1) / 2.0);
    let noise = [[x.clone(), y.clone()], [y, x]];
    Inputs::at(pole, 7.3, noise, shore, [positions, velocities, samples])
}

/// A whole picture at another time.
fn another_picture(scene: &SnowShoreMacroScene, frame: u32) -> Inputs<'_> {
    let none = || from_fn(|_| Vec::new());
    Inputs::at(
        SunsetPoleCloudsScene::default(),
        0.0,
        [from_fn(|_| Vec::new()), from_fn(|_| Vec::new())],
        Shore::picture(scene, frame),
        [none(), none(), none()],
    )
}

/// The results of the public functions of the engine.
fn reference(kernel: Kernel, inputs: &Inputs, batch: usize) -> Outputs {
    let mut out = Outputs::new(inputs);
    match kernel {
        Kernel::NoiseNear | Kernel::NoiseFar => {
            let [x, y] = if kernel == Kernel::NoiseNear {
                &inputs.near
            } else {
                &inputs.far
            };
            for (out, (&x, &y)) in out.values.iter_mut().zip(x.iter().zip(y)) {
                *out = fbm2(Vec2::new(x, y), 3);
            }
        }
        Kernel::March => {
            let Shore {
                frame, engine_rays, ..
            } = &inputs.shore;
            let hits = &mut out.engine_hits[..engine_rays.len()];
            frame.trace_batch(engine_rays, hits);
            for (out, &hit) in out.hits.iter_mut().zip(hits.iter()) {
                *out = hit.into();
            }
        }
        Kernel::Particles => {
            let (step, wind) = (&inputs.step, &inputs.pole.wind);
            let at = |axes: &[Vec<f32>; 3], i: usize| Vec3::from_array(from_fn(|a| axes[a][i]));
            let count = inputs.count(kernel);
            for start in (0..count).step_by(batch) {
                let range = start..count.min(start + batch);
                let mut field = ParticleField::with_capacity(batch);
                for i in range.clone() {
                    field.push(at(&inputs.positions, i), at(&inputs.velocities, i), 0.0);
                }
                let result = field.step_with(&CpuRayonBackend::new(), step.dt, |p, v| {
                    Vec3::from(step.gravity) + (wind.sample(p, inputs.time) - v) * step.drag
                });
                out.finite[start / batch] = result.is_ok();
                let next = [
                    &field.velocities.x,
                    &field.velocities.y,
                    &field.velocities.z,
                ];
                for (out, next) in out.velocities.iter_mut().zip(next) {
                    out[range.clone()].copy_from_slice(next);
                }
            }
        }
        Kernel::Density => {
            let [x, y, z] = &inputs.samples;
            let (clouds, wind) = (&inputs.pole.clouds, &inputs.pole.wind);
            for i in 0..x.len() {
                let p = Vec3::new(x[i], y[i], z[i]);
                out.values[i] = clouds.density(p, wind, inputs.time);
            }
        }
    }
    out
}

/// One result: a value, a velocity, or a distance, a position, a normal and a surface.
type Item = ([f32; 7], u32);

fn item(kernel: Kernel, out: &Outputs, batch: usize, i: usize) -> Item {
    match kernel {
        Kernel::March => {
            let Hit {
                t,
                position: [x, y, z],
                normal: [nx, ny, nz],
                surface_id,
            } = out.hits[i];
            ([t, x, y, z, nx, ny, nz], surface_id)
        }
        Kernel::Particles if !out.finite[i / batch] => ([0.0; 7], 1),
        Kernel::Particles => {
            let [x, y, z] = out.velocities.each_ref().map(|axis| axis[i]);
            ([x, y, z, 0.0, 0.0, 0.0, 0.0], 0)
        }
        _ => ([out.values[i], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0),
    }
}

#[derive(Default)]
struct Differences {
    compared: usize,
    different: usize,
    /// Another surface, a hit instead of a miss, or another verdict on finite particles
    kinds: usize,
    largest: f32,
}

impl Differences {
    fn add(&mut self, (a, kind_a): Item, (b, kind_b): Item) {
        // The bits of a NaN depend on the processor.
        let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
        if kind_a == kind_b && a.iter().zip(&b).all(same) {
            return;
        }
        self.different += 1;
        if kind_a != kind_b {
            self.kinds += 1;
            return;
        }
        let difference = |(a, b): (&f32, &f32)| if same((a, b)) { 0.0 } else { (a - b).abs() };
        self.largest = a
            .iter()
            .zip(&b)
            .map(difference)
            .fold(self.largest, f32::max);
    }
}

impl std::fmt::Display for Differences {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Self {
            compared,
            different,
            kinds,
            largest,
        } = *self;
        if different == 0 {
            return write!(f, "same");
        }
        let share = 100.0 * different as f64 / compared as f64;
        write!(f, "{share:.2}% differ by up to {largest:.1e}")?;
        if kinds > 0 {
            write!(f, ", {kinds} in kind")?;
        }
        Ok(())
    }
}

/// Prints how the versions differ from the engine. Returns whether those that should not differ
/// have the same bits.
pub fn check(scene: &SnowShoreMacroScene) -> bool {
    let picture = Inputs::new(scene);
    let short: Vec<usize> = (1..=17).collect();
    let beginning = beginning(scene, &picture);
    let others = [150, 420, 705].map(|frame| another_picture(scene, frame));
    let mut cases = vec![
        (&picture, None, true),
        (&beginning, Some(short.as_slice()), true),
    ];
    let oddities = oddities(scene);
    cases.push((&oddities, Some(&[1, 5, 8, 64]), false));
    cases.extend(others.iter().map(|inputs| (inputs, None, true)));

    let versions = versions::all();
    let mut found: BTreeMap<(usize, usize), Differences> = BTreeMap::new();
    for (inputs, batches, ordinary) in cases {
        for (column, kernel) in Kernel::ALL.into_iter().enumerate() {
            let count = inputs.count(kernel);
            for &batch in batches.unwrap_or(&[kernel.batch()]) {
                if count == 0 {
                    continue;
                }
                let expected = reference(kernel, inputs, batch);
                for (row, version) in versions.iter().enumerate() {
                    // The march of the engine is a public function. How far fused results
                    // are off matters only for ordinary inputs.
                    let itself = row == 0 && kernel == Kernel::March;
                    let able = version.has(kernel) && (ordinary || version.complete());
                    if itself || !able || !version.exact() && !ordinary {
                        continue;
                    }
                    // Not reused: the right results of one version would hide that the next one
                    // does not write them.
                    let mut out = Outputs::new(inputs);
                    run(&**version, kernel, inputs, batch, &mut out);
                    let differences = found.entry((row, column)).or_default();
                    differences.compared += count;
                    for i in 0..count + Outputs::SPARE {
                        let items = [&out, &expected].map(|out| item(kernel, out, batch, i));
                        differences.add(items[0], items[1]);
                    }
                }
            }
        }
    }

    println!(
        "| Version | {} |",
        Kernel::ALL.map(Kernel::name).join(" | ")
    );
    println!("|---|{}", "---|".repeat(Kernel::ALL.len()));
    let mut right = true;
    for (row, version) in versions.iter().enumerate() {
        let cells = from_fn::<_, { Kernel::ALL.len() }, _>(|column| {
            let Some(differences) = found.get(&(row, column)) else {
                return String::new();
            };
            right &= !version.exact() || differences.different == 0;
            differences.to_string()
        });
        println!("| {} | {} |", version.name(), cells.join(" | "));
    }
    let compared: usize = found.values().map(|differences| differences.compared).sum();
    println!("\n{compared} results compared");
    right
}
