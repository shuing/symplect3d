//! All versions of the kernels behind one interface.

use std::marker::PhantomData;
use std::ops::Range;

use crate::abi::{Air, Cloud, Hit, Ray, Step, Waves};
use crate::inputs::{Inputs, Kernel, Outputs, Shore};
use crate::lanes::{Array, Lanes, Twice};
use crate::{engine, loops, wide};

pub trait Version {
    fn name(&self) -> String;

    /// False if products and sums may be fused, which rounds differently.
    fn exact(&self) -> bool {
        true
    }

    /// Whether the version has the kernels with branches and takes points that are not finite.
    fn complete(&self) -> bool {
        true
    }

    fn has(&self, kernel: Kernel) -> bool {
        self.complete() || !matches!(kernel, Kernel::March | Kernel::Density)
    }

    fn noise_near(&self, x: &[f32], y: &[f32], out: &mut [f32]);
    fn noise_far(&self, x: &[f32], y: &[f32], out: &mut [f32]);
    fn march(&self, shore: &Shore, range: Range<usize>, out: &mut Outputs);
    fn particles(
        &self,
        air: &Air,
        step: &Step,
        p: [&[f32]; 3],
        v: [&[f32]; 3],
        next: [&mut [f32]; 3],
    ) -> bool;
    fn density(&self, cloud: &Cloud, p: [&[f32]; 3], out: &mut [f32]);
}

/// Everything that this machine can run. The engine comes first.
pub fn all() -> Vec<Box<dyn Version>> {
    let mut versions: Vec<Box<dyn Version>> = vec![
        Box::new(Engine("Engine")),
        Box::new(Loops),
        Box::new(Wide::<Array<f32>>("Rust arrays x4", PhantomData)),
        Box::new(Wide::<Twice<Array<f32>>>("Rust arrays x8", PhantomData)),
    ];
    #[cfg(target_arch = "aarch64")]
    {
        use crate::lanes::Neon;
        versions.push(Box::new(Wide::<Neon>("Rust NEON x4", PhantomData)));
        versions.push(Box::new(Wide::<Twice<Neon>>("Rust NEON x8", PhantomData)));
    }
    for foreign in FOREIGN.iter().filter(|foreign| foreign.runs_here()) {
        versions.push(Box::new(foreign));
    }
    versions
}

#[cfg(target_arch = "x86_64")]
fn has_feature(name: &str) -> bool {
    match name {
        "" => true,
        "avx2" => is_x86_feature_detected!("avx2"),
        "fma" => is_x86_feature_detected!("fma"),
        "avx512" => {
            is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512cd")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512dq")
        }
        _ => false,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn has_feature(name: &str) -> bool {
    name.is_empty()
}

fn part<const N: usize>(axes: &[Vec<f32>; N], range: Range<usize>) -> [&[f32]; N] {
    axes.each_ref().map(|axis| &axis[range.clone()])
}

/// Computes `kernel` for the whole input in calls of `batch` items.
pub fn run(
    version: &dyn Version,
    kernel: Kernel,
    inputs: &Inputs,
    batch: usize,
    out: &mut Outputs,
) {
    let count = inputs.count(kernel);
    for start in (0..count).step_by(batch) {
        let range = start..count.min(start + batch);
        let values = &mut out.values[range.clone()];
        match kernel {
            Kernel::NoiseNear => {
                let [x, y] = part(&inputs.near, range);
                version.noise_near(x, y, values);
            }
            Kernel::NoiseFar => {
                let [x, y] = part(&inputs.far, range);
                version.noise_far(x, y, values);
            }
            Kernel::March => version.march(&inputs.shore, range, out),
            Kernel::Particles => {
                let p = part(&inputs.positions, range.clone());
                let v = part(&inputs.velocities, range.clone());
                let next = out.velocities.each_mut().map(|v| &mut v[range.clone()]);
                out.finite[start / batch] =
                    version.particles(&inputs.air, &inputs.step, p, v, next);
            }
            Kernel::Density => version.density(&inputs.cloud, part(&inputs.samples, range), values),
        }
    }
}

/// The engine as it is.
pub struct Engine(pub &'static str);

impl Version for Engine {
    fn name(&self) -> String {
        self.0.into()
    }

    fn noise_near(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        engine::noise_near(x, y, out);
    }

    fn noise_far(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        engine::noise_far(x, y, out);
    }

    fn march(&self, shore: &Shore, range: Range<usize>, out: &mut Outputs) {
        let hits = &mut out.engine_hits[range.clone()];
        shore.frame.trace_batch(&shore.engine_rays[range], hits);
    }

    fn particles(
        &self,
        air: &Air,
        step: &Step,
        p: [&[f32]; 3],
        v: [&[f32]; 3],
        next: [&mut [f32]; 3],
    ) -> bool {
        engine::particles(air, step, p, v, next)
    }

    fn density(&self, cloud: &Cloud, p: [&[f32]; 3], out: &mut [f32]) {
        engine::density(cloud, p, out);
    }
}

struct Loops;

impl Version for Loops {
    fn name(&self) -> String {
        "Rust loops".into()
    }

    fn complete(&self) -> bool {
        false
    }

    fn noise_near(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        loops::noise(x, y, out);
    }

    fn noise_far(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        loops::noise(x, y, out);
    }

    fn march(&self, _: &Shore, _: Range<usize>, _: &mut Outputs) {
        unimplemented!()
    }

    fn particles(
        &self,
        air: &Air,
        step: &Step,
        p: [&[f32]; 3],
        v: [&[f32]; 3],
        next: [&mut [f32]; 3],
    ) -> bool {
        loops::particles(air, step, p, v, next)
    }

    fn density(&self, _: &Cloud, _: [&[f32]; 3], _: &mut [f32]) {
        unimplemented!()
    }
}

struct Wide<L>(&'static str, PhantomData<L>);

impl<L: Lanes> Version for Wide<L> {
    fn name(&self) -> String {
        self.0.into()
    }

    fn noise_near(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        wide::noise_near::<L>(x, y, out);
    }

    fn noise_far(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        wide::noise_far::<L>(x, y, out);
    }

    fn march(&self, shore: &Shore, range: Range<usize>, out: &mut Outputs) {
        let hits = &mut out.hits[range.clone()];
        wide::march::<L>(&shore.waves, &shore.rays[range], hits);
    }

    fn particles(
        &self,
        air: &Air,
        step: &Step,
        p: [&[f32]; 3],
        v: [&[f32]; 3],
        next: [&mut [f32]; 3],
    ) -> bool {
        wide::particles::<L>(air, step, p, v, next)
    }

    fn density(&self, cloud: &Cloud, p: [&[f32]; 3], out: &mut [f32]) {
        wide::density::<L>(cloud, p, out);
    }
}

type Noise = unsafe extern "C" fn(*const f32, *const f32, *mut f32, i32);
type March = unsafe extern "C" fn(*const Waves, *const Ray, *mut Hit, i32);
type Particles = unsafe extern "C" fn(
    *const Air,
    *const Step,
    *const *const f32,
    *const *const f32,
    *const *mut f32,
    i32,
) -> i32;
type Density = unsafe extern "C" fn(*const Cloud, *const *const f32, *mut f32, i32);

/// The functions in one object file from C++ or ISPC.
pub struct Foreign {
    pub name: &'static str,
    /// CPU features that the functions need, separated by commas
    pub features: &'static str,
    pub fused: bool,
    pub nothing: Option<unsafe extern "C" fn()>,
    pub noise_near: Option<Noise>,
    pub noise_far: Option<Noise>,
    pub particles: Option<Particles>,
    pub march: Option<March>,
    pub density: Option<Density>,
}

include!(concat!(env!("OUT_DIR"), "/foreign.rs"));

impl Foreign {
    /// Whether the processor has the features of these functions. None may be called without.
    pub fn runs_here(&self) -> bool {
        self.features.split(',').all(has_feature)
    }
}

/// The most items for one call. C++ and ISPC add up to 16, their widest lanes, to indices of
/// type `int`, which must not overflow.
const MOST_ITEMS: usize = i32::MAX as usize - 16;

/// The length of slices that the other languages take as a count.
fn count(lengths: &[usize]) -> i32 {
    assert!(lengths.iter().all(|&length| length == lengths[0]));
    assert!(lengths[0] <= MOST_ITEMS, "too many items for one call");
    lengths[0] as i32
}

// SAFETY of all calls below: `count` checks that the slices have the length passed along, the
// functions touch nothing else, and `all` has checked the CPU features.
impl Version for &Foreign {
    fn name(&self) -> String {
        let fused = if self.fused { ", fused" } else { "" };
        format!("{}{fused}", self.name)
    }

    fn exact(&self) -> bool {
        !self.fused
    }

    fn complete(&self) -> bool {
        self.march.is_some()
    }

    fn noise_near(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        let count = count(&[out.len(), x.len(), y.len()]);
        unsafe { self.noise_near.unwrap()(x.as_ptr(), y.as_ptr(), out.as_mut_ptr(), count) }
    }

    fn noise_far(&self, x: &[f32], y: &[f32], out: &mut [f32]) {
        let count = count(&[out.len(), x.len(), y.len()]);
        unsafe { self.noise_far.unwrap()(x.as_ptr(), y.as_ptr(), out.as_mut_ptr(), count) }
    }

    fn march(&self, shore: &Shore, range: Range<usize>, out: &mut Outputs) {
        let (rays, hits) = (&shore.rays[range.clone()], &mut out.hits[range]);
        let count = count(&[rays.len(), hits.len()]);
        unsafe { self.march.unwrap()(&shore.waves, rays.as_ptr(), hits.as_mut_ptr(), count) }
    }

    fn particles(
        &self,
        air: &Air,
        step: &Step,
        p: [&[f32]; 3],
        v: [&[f32]; 3],
        next: [&mut [f32]; 3],
    ) -> bool {
        let lengths = [
            p.map(<[f32]>::len),
            v.map(<[f32]>::len),
            next.each_ref().map(|n| n.len()),
        ];
        let count = count(lengths.as_flattened());
        let (p, v) = (p.map(<[f32]>::as_ptr), v.map(<[f32]>::as_ptr));
        let next = next.map(<[f32]>::as_mut_ptr);
        let call = self.particles.unwrap();
        unsafe { call(air, step, p.as_ptr(), v.as_ptr(), next.as_ptr(), count) != 0 }
    }

    fn density(&self, cloud: &Cloud, p: [&[f32]; 3], out: &mut [f32]) {
        let count = count(&[out.len(), p[0].len(), p[1].len(), p[2].len()]);
        let p = p.map(<[f32]>::as_ptr);
        unsafe { self.density.unwrap()(cloud, p.as_ptr(), out.as_mut_ptr(), count) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_up_to_the_most() {
        assert_eq!(count(&[MOST_ITEMS; 3]), i32::MAX - 16);
    }

    #[test]
    #[should_panic(expected = "too many items")]
    fn counts_no_more_than_that() {
        count(&[MOST_ITEMS + 1]);
    }
}
