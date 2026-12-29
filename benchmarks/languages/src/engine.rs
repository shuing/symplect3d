//! The kernels as the engine runs them, through its public functions where they exist. The
//! engine keeps its batched noise private, so `Fbm2Batch`, `Fbm3Batch` and `density_near` are
//! copies of `src/math.rs` and `src/field.rs` at commit 145e664. `check` compares them with
//! the public functions.

use std::array::from_fn;

use symplect3d::glam::{Vec2, Vec3, Vec4};
use symplect3d::math::{fbm2, fbm3, hash2, hash3};

use crate::abi::{Air, Cloud, Step};
use crate::wide::STEPS;

const WHOLE: f32 = 8_388_608.0;
const HALF: Vec4 = Vec4::splat(0.5);

fn fbm<const AXES: usize>(
    mut p: [Vec4; AXES],
    octaves: usize,
    noise: impl Fn(usize, &[Vec4; AXES]) -> Vec4,
    next: impl Fn([Vec4; AXES]) -> [Vec4; AXES],
) -> Vec4 {
    let (mut sum, mut amp, mut norm) = (Vec4::ZERO, 0.5, 0.0);
    for octave in 0..octaves {
        sum += amp * noise(octave, &p);
        norm += amp;
        p = next(p);
        amp *= 0.5;
    }
    sum / norm
}

fn fade(f: Vec4) -> Vec4 {
    f * f * (3.0 - 2.0 * f)
}

fn rotate_octave2([x, y]: [Vec4; 2]) -> [Vec4; 2] {
    [x * 1.62 - y * 1.21, x * 1.21 + y * 1.62]
}

fn shift_octave3([x, y, z]: [Vec4; 3]) -> [Vec4; 3] {
    [x * 2.03 + 13.7, y * 2.03 + -7.3, z * 2.03 + 5.1]
}

#[derive(Clone, Copy)]
struct LaneCells2 {
    cell: [Vec4; 2],
    edges: [[Vec4; 2]; 2],
}

impl LaneCells2 {
    #[inline]
    fn at(cell: [Vec4; 2]) -> Self {
        let [x, y] = cell.map(|axis| axis.to_array().map(|v| v as i32));
        let corner = |dx: i32, dy: i32| {
            let hash = |i: usize| hash2(x[i].wrapping_add(dx), y[i].wrapping_add(dy));
            Vec4::new(hash(0), hash(1), hash(2), hash(3))
        };
        let [a, b, c, d] = if x == [x[0]; 4] && y == [y[0]; 4] {
            let (x, y) = (x[0], y[0]);
            let (u, v) = (x.wrapping_add(1), y.wrapping_add(1));
            [hash2(x, y), hash2(u, y), hash2(x, v), hash2(u, v)].map(|v| Vec4::new(v, v, v, v))
        } else {
            [corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)]
        };
        let edges = [[a, b - a], [c, d - c]];
        Self { cell, edges }
    }

    #[inline(never)]
    fn enter(cells: &mut [Self], octaves: &[[Vec4; 2]]) -> bool {
        let finite = |[x, y]: &[Vec4; 2]| x.is_finite() && y.is_finite();
        if !octaves.last().is_some_and(finite) {
            return false;
        }
        for (cells, point) in cells.iter_mut().zip(octaves) {
            let cell = point.map(Vec4::floor);
            let same = cell[0].cmpeq(cells.cell[0]) & cell[1].cmpeq(cells.cell[1]);
            if !same.all() {
                *cells = Self::at(cell);
            }
        }
        true
    }

    #[inline]
    fn noise(&self, &[x, y]: &[Vec4; 2]) -> Vec4 {
        let (ux, uy) = (fade(x - self.cell[0]), fade(y - self.cell[1]));
        let [near, far] = self
            .edges
            .map(|[first, difference]| first + difference * ux);
        near + (far - near) * uy
    }
}

pub struct Fbm2Batch<const OCTAVES: usize>([LaneCells2; OCTAVES]);

impl<const OCTAVES: usize> Fbm2Batch<OCTAVES> {
    pub fn new() -> Self {
        let nowhere = LaneCells2 {
            cell: [Vec4::NAN; 2],
            edges: [[Vec4::NAN; 2]; 2],
        };
        Self([nowhere; OCTAVES])
    }

    // rustc inlines this in the ray march of the engine, but would not do so here.
    #[inline(always)]
    pub fn sample(&mut self, points: [Vec4; 2]) -> Vec4 {
        let mut octaves = [points; OCTAVES];
        for i in 1..OCTAVES {
            octaves[i] = rotate_octave2(octaves[i - 1]);
        }
        let mut inside = HALF.cmpeq(HALF);
        for (cells, point) in self.0.iter().zip(&octaves) {
            for (&v, &cell) in point.iter().zip(&cells.cell) {
                inside &= (v - cell - 0.5).abs().cmplt(HALF);
            }
        }
        if !inside.all() && !LaneCells2::enter(&mut self.0, &octaves) {
            let [x, y] = points.map(|axis| axis.to_array());
            let sample = |i| fbm2(Vec2::new(x[i], y[i]), OCTAVES as u32);
            return Vec4::from_array(from_fn(sample));
        }
        let noise = |octave: usize, p: &[Vec4; 2]| self.0[octave].noise(p);
        fbm(points, OCTAVES, noise, rotate_octave2)
    }
}

#[derive(Clone, Copy)]
struct LaneCells3 {
    cell: [Vec4; 3],
    center: [Vec4; 3],
    edges: [[Vec4; 2]; 4],
}

impl LaneCells3 {
    #[inline]
    fn at(cell: [Vec4; 3]) -> Self {
        let [x, y, z] = cell.map(|axis| axis.to_array().map(|v| v as i32));
        let corner = |dx: i32, dy: i32, dz: i32| {
            let hash = |i: usize| {
                let (x, y) = (x[i].wrapping_add(dx), y[i].wrapping_add(dy));
                hash3(x, y, z[i].wrapping_add(dz))
            };
            Vec4::new(hash(0), hash(1), hash(2), hash(3))
        };
        let (a, b) = (corner(0, 0, 0), corner(1, 0, 0));
        let (c, d) = (corner(0, 1, 0), corner(1, 1, 0));
        let (e, f) = (corner(0, 0, 1), corner(1, 0, 1));
        let (g, h) = (corner(0, 1, 1), corner(1, 1, 1));
        const LIMIT: Vec4 = Vec4::splat(WHOLE);
        Self {
            cell,
            center: cell.map(|v| Vec4::select(v.abs().cmplt(LIMIT), v + 0.5, Vec4::NAN)),
            edges: [[a, b - a], [c, d - c], [e, f - e], [g, h - g]],
        }
    }

    #[inline(never)]
    fn enter(cells: &mut [Self], octaves: &[[Vec4; 3]]) -> bool {
        let finite = |axes: &[Vec4; 3]| axes.iter().all(|axis| axis.is_finite());
        if !octaves.last().is_some_and(finite) {
            return false;
        }
        for (cells, point) in cells.iter_mut().zip(octaves) {
            let cell = point.map(Vec4::floor);
            let same = |axis: usize| cell[axis].cmpeq(cells.cell[axis]);
            if !(same(0) & same(1) & same(2)).all() {
                *cells = Self::at(cell);
            }
        }
        true
    }

    #[inline]
    fn noise(&self, &[x, y, z]: &[Vec4; 3]) -> Vec4 {
        let [ux, uy, uz] = [
            fade(x - self.cell[0]),
            fade(y - self.cell[1]),
            fade(z - self.cell[2]),
        ];
        let [a, b, c, d] = &self.edges;
        let along_x = |[start, difference]: &[Vec4; 2]| *start + *difference * ux;
        let mix = |a: Vec4, b: Vec4, u: Vec4| a + (b - a) * u;
        let near = mix(along_x(a), along_x(b), uy);
        let far = mix(along_x(c), along_x(d), uy);
        mix(near, far, uz)
    }
}

struct Fbm3Batch<const OCTAVES: usize>([LaneCells3; OCTAVES]);

impl<const OCTAVES: usize> Fbm3Batch<OCTAVES> {
    fn new() -> Self {
        let nowhere = LaneCells3 {
            cell: [Vec4::NAN; 3],
            center: [Vec4::NAN; 3],
            edges: [[Vec4::NAN; 2]; 4],
        };
        Self([nowhere; OCTAVES])
    }

    #[inline]
    fn sample(&mut self, points: [Vec4; 3]) -> Vec4 {
        let mut octaves = [points; OCTAVES];
        for i in 1..OCTAVES {
            octaves[i] = shift_octave3(octaves[i - 1]);
        }
        let mut inside = HALF.cmpeq(HALF);
        for (cells, point) in self.0.iter().zip(&octaves) {
            for (&v, &center) in point.iter().zip(&cells.center) {
                inside &= (v - center).abs().cmplt(HALF);
            }
        }
        if !inside.all() && !LaneCells3::enter(&mut self.0, &octaves) {
            let [x, y, z] = points.map(|axis| axis.to_array());
            let sample = |i| fbm3(Vec3::new(x[i], y[i], z[i]), OCTAVES as u32);
            return Vec4::from_array(from_fn(sample));
        }
        let noise = |octave: usize, p: &[Vec4; 3]| self.0[octave].noise(p);
        fbm(points, OCTAVES, noise, shift_octave3)
    }
}

/// Four values from `start`. Past the end, the last one repeats.
#[inline]
fn load(from: &[f32], start: usize) -> Vec4 {
    match from[start..].first_chunk::<4>() {
        Some(lanes) => Vec4::from(*lanes),
        None => Vec4::from_array(from_fn(|i| from[(start + i).min(from.len() - 1)])),
    }
}

#[inline]
fn store(v: Vec4, to: &mut [f32], start: usize) {
    let end = to.len().min(start + 4);
    to[start..end].copy_from_slice(&v.to_array()[..end - start]);
}

pub fn noise_near(x: &[f32], y: &[f32], out: &mut [f32]) {
    let mut noise = Fbm2Batch::<3>::new();
    // The last points are apart, as in `wide`.
    let whole = out.len() - out.len() % 4;
    let points = x.chunks_exact(4).zip(y.chunks_exact(4));
    for ((x, y), out) in points.zip(out.chunks_exact_mut(4)) {
        noise.sample([load(x, 0), load(y, 0)]).write_to_slice(out);
    }
    if whole < out.len() {
        store(noise.sample([load(x, whole), load(y, whole)]), out, whole);
    }
}

pub fn noise_far(x: &[f32], y: &[f32], out: &mut [f32]) {
    for (out, (&x, &y)) in out.iter_mut().zip(x.iter().zip(y)) {
        *out = fbm2(Vec2::new(x, y), 3);
    }
}

/// The velocity update of `ParticleField::step`.
pub fn particles(
    air: &Air,
    step: &Step,
    [px, py, pz]: [&[f32]; 3],
    [vx, vy, vz]: [&[f32]; 3],
    [nx, ny, nz]: [&mut [f32]; 3],
) -> bool {
    let (velocity, offset) = (Vec3::from(air.velocity), Vec3::from(air.offset));
    let gravity = Vec3::from(step.gravity);
    let sample = |p: Vec3| {
        let q = p * air.scale - offset;
        let nx = fbm3(q, 2) * 2.0 - 1.0;
        let ny = fbm3(q + Vec3::new(11.3, 4.7, -8.1), 2) * 2.0 - 1.0;
        let nz = fbm3(q + Vec3::new(-5.2, 17.1, 3.4), 2) * 2.0 - 1.0;
        velocity + Vec3::new(nx, ny * 0.35, nz) * air.turbulence
    };
    for i in 0..px.len() {
        let p = Vec3::new(px[i], py[i], pz[i]);
        let v = Vec3::new(vx[i], vy[i], vz[i]);
        let next_v = v + (gravity + (sample(p) - v) * step.drag) * step.dt;
        let next_p = p + next_v * step.dt;
        if !next_p.is_finite() || !next_v.is_finite() {
            return false;
        }
        [nx[i], ny[i], nz[i]] = next_v.to_array();
    }
    true
}

pub fn density(cloud: &Cloud, [x, y, z]: [&[f32]; 3], out: &mut [f32]) {
    let mut cells: [_; STEPS / 4] = from_fn(|_| (Fbm3Batch::<4>::new(), Fbm3Batch::<2>::new()));
    let whole = out.len() - out.len() % 4;
    let points = x.chunks_exact(4).zip(y.chunks_exact(4));
    let points = points.zip(z.chunks_exact(4));
    let groups = points.zip(out.chunks_exact_mut(4));
    for (i, (((x, y), z), out)) in groups.enumerate() {
        let cells = &mut cells[i % (STEPS / 4)];
        let p = [load(x, 0), load(y, 0), load(z, 0)];
        density_near(cloud, p, cells).write_to_slice(out);
    }
    if whole < out.len() {
        let cells = &mut cells[whole % STEPS / 4];
        let p = [load(x, whole), load(y, whole), load(z, whole)];
        store(density_near(cloud, p, cells), out, whole);
    }
}

#[inline]
fn smoothstep4(edge0: f32, edge1: f32, x: Vec4) -> Vec4 {
    let t = (x - edge0) / (edge1 - edge0);
    let t = Vec4::select(t.cmplt(Vec4::ZERO), Vec4::ZERO, t);
    let t = Vec4::select(t.cmpgt(Vec4::ONE), Vec4::ONE, t);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn density_near(
    cloud: &Cloud,
    [x, y, z]: [Vec4; 3],
    (body, detail): &mut (Fbm3Batch<4>, Fbm3Batch<2>),
) -> Vec4 {
    let (above, below) = (y - cloud.base, y - cloud.top);
    let inside = above.cmpgt(Vec4::ZERO) & below.cmplt(Vec4::ZERO);
    let h = above / (cloud.top - cloud.base);
    let height_profile = smoothstep4(0.0, 0.18, h) * (1.0 - smoothstep4(0.62, 1.0, h));
    let height_profile = Vec4::select(inside, height_profile, Vec4::NEG_INFINITY);
    const EMPTY: Vec4 = Vec4::splat(-1e-4);
    let threshold = 1.0 - cloud.coverage;
    if (height_profile - threshold).cmplt(EMPTY).all() {
        return Vec4::ZERO;
    }
    let q = [
        (x - cloud.advect[0]) * 0.018,
        (y - cloud.advect[1]) * 0.018,
        (z - cloud.advect[2]) * 0.018,
    ];
    let body = body.sample(q) * height_profile - threshold;
    if body.cmplt(EMPTY).all() {
        return Vec4::ZERO;
    }
    let [x, y, z] = q;
    let q = [x * 2.7 + 0.0, y * 2.7 + cloud.rise, z * 2.7 + 0.0];
    let raw = body - 0.18 * (1.0 - detail.sample(q));
    const LIMIT: Vec4 = Vec4::splat(1.5);
    let density = raw * cloud.density_scale.max(0.0);
    let density = Vec4::select(density.cmplt(LIMIT), density, LIMIT);
    Vec4::select(raw.cmpgt(Vec4::ZERO), density, Vec4::ZERO)
}
