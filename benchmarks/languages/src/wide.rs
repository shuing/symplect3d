//! The kernels in four or eight lanes, for any [Lanes]. `cpp/lanes.cpp` and `ispc/kernels.ispc`
//! take the same steps in the same order.
//!
//! What runs for every point is in functions with `inline(always)`, not in closures. The compiler
//! left larger closures out of line, and then every value goes through memory.

use std::array::from_fn;

use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::{fbm2, fbm3, hash2, hash3};

use crate::abi::{Air, Cloud, Hit, Ray, Step, Waves};
use crate::lanes::Lanes;

#[inline(always)]
fn c<L: Lanes>(v: f32) -> L {
    L::splat(v)
}

/// The hash of the engine on the combined lattice coordinates, as a number in [0, 1).
#[inline(always)]
fn hash<L: Lanes>(x: L::Bits) -> L {
    let int = L::int;
    let x = x * int(747796405) + int(2891336453);
    let word = (L::shift_right(x, L::shift_right(x, int(28)) + int(4)) ^ x) * int(277803737);
    let word = (L::shift_right(word, int(22)) ^ word) & int(0x00ff_ffff);
    L::float(word) * c(1.0 / 16_777_216.0)
}

/// The value of a lane if all lanes have the same.
#[inline(always)]
fn common<L: Lanes>(v: L) -> Option<f32> {
    let first = v.lane(0);
    let same = v.less_equal(c(first)) & c::<L>(first).less_equal(v);
    L::all(same).then_some(first)
}

/// Lattice values at the corners of 2D cells, in x-first order.
#[inline(always)]
fn corners2<L: Lanes>([x, y]: [L; 2]) -> [L; 4] {
    if let (Some(x), Some(y)) = (common(x), common(y)) {
        let (x, y) = (x as i32, y as i32);
        let (u, v) = (x.wrapping_add(1), y.wrapping_add(1));
        return [hash2(x, y), hash2(u, y), hash2(x, v), hash2(u, v)].map(L::splat);
    }
    corners2_apart([x, y])
}

#[inline(always)]
fn corners2_apart<L: Lanes>([x, y]: [L; 2]) -> [L; 4] {
    let along = |v: L, factor: u32| {
        let v = v.whole();
        [v * L::int(factor), (v + L::int(1)) * L::int(factor)]
    };
    let (x, y) = (along(x, 374761393), along(y, 668265263));
    let at = [x[0] ^ y[0], x[1] ^ y[0], x[0] ^ y[1], x[1] ^ y[1]];
    [hash(at[0]), hash(at[1]), hash(at[2]), hash(at[3])]
}

/// Lattice values at the corners of 3D cells, in x-first order.
#[inline(always)]
fn corners3<L: Lanes>(cell: [L; 3]) -> [L; 8] {
    if let [Some(x), Some(y), Some(z)] = cell.map(common) {
        let low = [x, y, z].map(|v| v as i32);
        return from_fn(|i| {
            let at = |axis: usize| low[axis].wrapping_add(((i >> axis) & 1) as i32);
            c(hash3(at(0), at(1), at(2)))
        });
    }
    corners3_apart(cell)
}

#[inline(always)]
fn corners3_apart<L: Lanes>([x, y, z]: [L; 3]) -> [L; 8] {
    let along = |v: L, factor: u32| {
        let v = v.whole();
        [v * L::int(factor), (v + L::int(1)) * L::int(factor)]
    };
    let (x, y) = (along(x, 374761393), along(y, 668265263));
    let z = along(z, 2147483647);
    let at = [x[0] ^ y[0], x[1] ^ y[0], x[0] ^ y[1], x[1] ^ y[1]];
    let [a, b, c, d] = at.map(|at| at ^ z[0]);
    let [e, f, g, h] = at.map(|at| at ^ z[1]);
    [
        hash(a),
        hash(b),
        hash(c),
        hash(d),
        hash(e),
        hash(f),
        hash(g),
        hash(h),
    ]
}

#[inline(always)]
fn fade<L: Lanes>(f: L) -> L {
    f * f * (c::<L>(3.0) - c::<L>(2.0) * f)
}

#[inline(always)]
fn next2<L: Lanes>([x, y]: [L; 2]) -> [L; 2] {
    [x * c(1.62) - y * c(1.21), x * c(1.21) + y * c(1.62)]
}

#[inline(always)]
fn next3<L: Lanes>([x, y, z]: [L; 3]) -> [L; 3] {
    [
        x * c(2.03) + c(13.7),
        y * c(2.03) + c(-7.3),
        z * c(2.03) + c(5.1),
    ]
}

/// The point in every octave. Each octave is farther from the origin than the one before.
#[inline(always)]
fn octaves<L: Lanes, const AXES: usize, const N: usize>(
    point: [L; AXES],
    next: impl Fn([L; AXES]) -> [L; AXES],
) -> ([[L; AXES]; N], bool) {
    let mut points = [point; N];
    for i in 1..N {
        points[i] = next(points[i - 1]);
    }
    let finite = points[N - 1].map(L::finite);
    let all = finite[1..].iter().fold(finite[0], |all, &axis| all & axis);
    (points, L::all(all))
}

/// A sum of octaves with halving amplitudes.
struct Sum<L> {
    sum: L,
    amp: f32,
    norm: f32,
}

impl<L: Lanes> Sum<L> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            sum: c(0.0),
            amp: 0.5,
            norm: 0.0,
        }
    }

    #[inline(always)]
    fn add(&mut self, noise: L) {
        self.sum = self.sum + c::<L>(self.amp) * noise;
        self.norm += self.amp;
        self.amp *= 0.5;
    }

    #[inline(always)]
    fn mean(self) -> L {
        self.sum / c(self.norm)
    }
}

#[inline(always)]
fn mix<L: Lanes>(a: L, b: L, u: L) -> L {
    a + (b - a) * u
}

/// The slow way, for points that are not finite.
#[cold]
#[inline(never)]
fn fbm2_each<L: Lanes>([x, y]: [L; 2], octaves: usize) -> L {
    L::from_fn(|i| fbm2(Vec2::new(x.lane(i), y.lane(i)), octaves as u32))
}

#[cold]
#[inline(never)]
fn fbm3_each<L: Lanes>([x, y, z]: [L; 3], octaves: usize) -> L {
    L::from_fn(|i| fbm3(Vec3::new(x.lane(i), y.lane(i), z.lane(i)), octaves as u32))
}

/// `fbm2` for points in unrelated cells.
#[inline(always)]
fn fbm2_far<L: Lanes, const N: usize>(point: [L; 2]) -> L {
    let (points, finite) = octaves::<L, 2, N>(point, next2);
    if !finite {
        return fbm2_each(point, N);
    }
    let mut sum = Sum::new();
    for [x, y] in points {
        let cell = [x.floor(), y.floor()];
        let [a, b, c, d] = corners2_apart(cell);
        let (ux, uy) = (fade(x - cell[0]), fade(y - cell[1]));
        sum.add(mix(mix(a, b, ux), mix(c, d, ux), uy));
    }
    sum.mean()
}

#[inline(always)]
fn noise3_apart<L: Lanes>([x, y, z]: [L; 3]) -> L {
    let cell = [x.floor(), y.floor(), z.floor()];
    let v = corners3_apart(cell);
    let ux = fade(x - cell[0]);
    let (uy, uz) = (fade(y - cell[1]), fade(z - cell[2]));
    let (a, b) = (mix(v[0], v[1], ux), mix(v[2], v[3], ux));
    let (c, d) = (mix(v[4], v[5], ux), mix(v[6], v[7], ux));
    mix(mix(a, b, uy), mix(c, d, uy), uz)
}

/// `fbm3` of two octaves for points in unrelated cells.
#[inline(always)]
fn fbm3_far<L: Lanes>(point: [L; 3]) -> L {
    let ([first, second], finite) = octaves::<L, 3, 2>(point, next3);
    if !finite {
        return fbm3_each(point, 2);
    }
    let mut sum = Sum::new();
    // Not a loop: rustc would keep it, and has no hint to unroll it.
    sum.add(noise3_apart(first));
    sum.add(noise3_apart(second));
    sum.mean()
}

/// The cells last visited in one octave. An edge holds the value at its start and the
/// difference to its end.
#[derive(Clone, Copy)]
struct Cells<L, const AXES: usize, const EDGES: usize> {
    cell: [L; AXES],
    edges: [[L; 2]; EDGES],
}

impl<L: Lanes, const AXES: usize, const EDGES: usize> Cells<L, AXES, EDGES> {
    /// No point lies in a cell at NaN.
    #[inline(always)]
    fn nowhere() -> Self {
        Self {
            cell: [c(f32::NAN); AXES],
            edges: [[c(f32::NAN); 2]; EDGES],
        }
    }

    /// Whether the offset of each point is inside its cell. Rejects offsets of zero, needlessly
    /// but safely.
    #[inline(always)]
    fn holds(&self, point: &[L; AXES]) -> L::Bits {
        let inside = |axis: usize| (point[axis] - self.cell[axis] - c(0.5)).abs().less(c(0.5));
        (1..AXES).fold(inside(0), |all, axis| all & inside(axis))
    }

    /// The value on an edge.
    #[inline(always)]
    fn along(&self, edge: usize, u: L) -> L {
        self.edges[edge][0] + self.edges[edge][1] * u
    }

    #[inline(always)]
    fn stays(&self, cell: &[L; AXES]) -> bool {
        let same = |axis: usize| {
            let (a, b) = (self.cell[axis], cell[axis]);
            a.less_equal(b) & b.less_equal(a)
        };
        L::all((1..AXES).fold(same(0), |all, axis| all & same(axis)))
    }
}

/// `fbm2` for neighbouring points, which mostly stay in the cells of the last ones.
struct Near2<L, const N: usize>([Cells<L, 2, 2>; N]);

impl<L: Lanes, const N: usize> Near2<L, N> {
    #[inline(always)]
    fn new() -> Self {
        Self([Cells::nowhere(); N])
    }

    #[inline(always)]
    fn sample(&mut self, point: [L; 2]) -> L {
        let mut points = [point; N];
        for i in 1..N {
            points[i] = next2(points[i - 1]);
        }
        let inside = |i: usize| self.0[i].holds(&points[i]);
        let inside = (1..N).fold(inside(0), |all, i| all & inside(i));
        if !L::all(inside) && !self.enter(&points) {
            return fbm2_each(point, N);
        }
        let mut sum = Sum::new();
        for ([x, y], cells) in points.into_iter().zip(&self.0) {
            let (ux, uy) = (fade(x - cells.cell[0]), fade(y - cells.cell[1]));
            sum.add(mix(cells.along(0, ux), cells.along(1, ux), uy));
        }
        sum.mean()
    }

    /// Returns false if a point is not finite.
    // Cold: the loops then keep their constants in registers, and only this path loads them again.
    #[cold]
    #[inline(never)]
    fn enter(&mut self, points: &[[L; 2]; N]) -> bool {
        let [x, y] = points[N - 1].map(L::finite);
        if !L::all(x & y) {
            return false;
        }
        for (cells, point) in self.0.iter_mut().zip(points) {
            let cell = point.map(L::floor);
            if !cells.stays(&cell) {
                let [a, b, c, d] = corners2(cell);
                let edges = [[a, b - a], [c, d - c]];
                *cells = Cells { cell, edges };
            }
        }
        true
    }
}

/// The counterpart of [Near2] for `fbm3`.
struct Near3<L, const N: usize>([Cells<L, 3, 4>; N]);

impl<L: Lanes, const N: usize> Near3<L, N> {
    #[inline(always)]
    fn new() -> Self {
        Self([Cells::nowhere(); N])
    }

    #[inline(always)]
    fn sample(&mut self, point: [L; 3]) -> L {
        let mut points = [point; N];
        for i in 1..N {
            points[i] = next3(points[i - 1]);
        }
        let inside = |i: usize| self.0[i].holds(&points[i]);
        let inside = (1..N).fold(inside(0), |all, i| all & inside(i));
        if !L::all(inside) && !self.enter(&points) {
            return fbm3_each(point, N);
        }
        let mut sum = Sum::new();
        for ([x, y, z], cells) in points.into_iter().zip(&self.0) {
            let ux = fade(x - cells.cell[0]);
            let (uy, uz) = (fade(y - cells.cell[1]), fade(z - cells.cell[2]));
            let near = mix(cells.along(0, ux), cells.along(1, ux), uy);
            let far = mix(cells.along(2, ux), cells.along(3, ux), uy);
            sum.add(mix(near, far, uz));
        }
        sum.mean()
    }

    #[cold]
    #[inline(never)]
    fn enter(&mut self, points: &[[L; 3]; N]) -> bool {
        let [x, y, z] = points[N - 1].map(L::finite);
        if !L::all(x & y & z) {
            return false;
        }
        for (cells, point) in self.0.iter_mut().zip(points) {
            let cell = point.map(L::floor);
            if !cells.stays(&cell) {
                let v = corners3(cell);
                let edges = from_fn(|i| [v[2 * i], v[2 * i + 1] - v[2 * i]]);
                *cells = Cells { cell, edges };
            }
        }
        true
    }
}

/// The values from `start`. Past the end, the last one repeats.
#[inline(always)]
fn load<L: Lanes>(from: &[f32], start: usize) -> L {
    let from = &from[start..];
    if from.len() < L::LANES {
        return L::from_fn(|i| from[i.min(from.len() - 1)]);
    }
    L::load(from)
}

#[inline(always)]
fn store<L: Lanes>(v: L, to: &mut [f32], start: usize) {
    let to = &mut to[start..];
    if to.len() < L::LANES {
        return to
            .iter_mut()
            .enumerate()
            .for_each(|(i, to)| *to = v.lane(i));
    }
    v.store(to);
}

/// `fbm2` with three octaves at consecutive points close to each other.
#[inline(always)]
pub fn noise_near<L: Lanes>(x: &[f32], y: &[f32], out: &mut [f32]) {
    let mut cells = Near2::<L, 3>::new();
    // The last points are apart, so that a full group needs no check of each slice.
    let whole = out.len() - out.len() % L::LANES;
    let points = x.chunks_exact(L::LANES).zip(y.chunks_exact(L::LANES));
    for ((x, y), out) in points.zip(out.chunks_exact_mut(L::LANES)) {
        cells.sample([L::load(x), L::load(y)]).store(out);
    }
    if whole < out.len() {
        store(cells.sample([load(x, whole), load(y, whole)]), out, whole);
    }
}

/// `fbm2` with three octaves at scattered points.
#[inline(always)]
pub fn noise_far<L: Lanes>(x: &[f32], y: &[f32], out: &mut [f32]) {
    let whole = out.len() - out.len() % L::LANES;
    let points = x.chunks_exact(L::LANES).zip(y.chunks_exact(L::LANES));
    for ((x, y), out) in points.zip(out.chunks_exact_mut(L::LANES)) {
        fbm2_far::<L, 3>([L::load(x), L::load(y)]).store(out);
    }
    if whole < out.len() {
        let v = fbm2_far::<L, 3>([load(x, whole), load(y, whole)]);
        store(v, out, whole);
    }
}

const SNOW: u32 = 10;
const WET_SAND: u32 = 11;
const ROCK: u32 = 12;
const WATER: u32 = 13;

const BLEND: f32 = 0.18;
const ROCKS: [[f32; 3]; 2] = [[-1.8, 0.12, 5.2], [-0.7, 0.05, 7.6]];
const ROCK_RADIUS: [f32; 2] = [0.72, 0.52];
const ROCK_NOISE: [f32; 2] = [0.12, 0.09];
const ROCK_REACH: f32 = ROCK_RADIUS[0] + ROCK_NOISE[0];

struct ShoreNoise<L> {
    undulation: Near2<L, 3>,
    ridge: Near2<L, 4>,
    ripple: Near2<L, 3>,
}

#[inline(always)]
fn ground_height<L: Lanes>([x, z]: [L; 2], noise: &mut ShoreNoise<L>) -> L {
    let slope = c::<L>(-0.11) * x;
    let undulation = noise.undulation.sample([x * c(0.28), z * c(0.28)]);
    let undulation = (undulation - c(0.5)) * c(0.38);
    let mut peaks = c(0.0);
    if L::any(c::<L>(16.0).less(z)) {
        let at = [x * c(0.045) + c(4.2), z * c(0.045) + c(-1.7)];
        let ridge = noise.ridge.sample(at);
        let t = ((z - c(16.0)) / c(48.0 - 16.0)).max(c(0.0)).min(c(1.0));
        peaks = fade(t) * ridge * c(11.5);
    }
    slope + undulation + peaks
}

#[inline(always)]
fn length<L: Lanes>([x, y, z]: [L; 3]) -> L {
    (x * x + y * y + z * z).sqrt()
}

/// Distance to a rock without its noise.
#[inline(always)]
fn sphere<L: Lanes>([x, y, z]: [L; 3], gh: L, i: usize) -> L {
    let [cx, cy, cz] = ROCKS[i];
    length([x - c(cx), y - (gh + c(cy)), z - c(cz)]) - c(ROCK_RADIUS[i])
}

#[inline(always)]
fn rock_noise<L: Lanes>([x, z]: [L; 2], scale: f32, height: f32) -> L {
    (fbm2_far::<L, 2>([x * c(scale), z * c(scale)]) - c(0.5)) * c(height)
}

/// Distance to the two rocks, or a lower bound where they are too far to touch the ground.
#[inline(always)]
fn rock_distance<L: Lanes>(p: [L; 3], gh: L, ground: L, near: L::Bits) -> L {
    let (r1, r2) = (sphere(p, gh, 0), sphere(p, gh, 1));
    let bound = (r1 - c(ROCK_NOISE[0])).min(r2 - c(ROCK_NOISE[1]));
    let close = near & !c::<L>(BLEND).less_equal(bound - ground);
    if !L::any(close) {
        return bound;
    }
    let at = [p[0], p[2]];
    let r1 = r1 + rock_noise(at, 2.5, ROCK_NOISE[0]);
    let r2 = r2 + rock_noise(at, 3.1, ROCK_NOISE[1]);
    L::select(close, r1.min(r2), bound)
}

#[inline(always)]
fn smooth_union<L: Lanes>(d1: L, d2: L, k: f32) -> L {
    let k = c::<L>(k);
    let one = c::<L>(1.0);
    let gap = d2 - d1;
    let h = c::<L>(0.5) + c::<L>(0.5) * gap / k;
    let blend = d2 * (one - h) + d1 * h - k * h * (one - h);
    let nearer = L::select(d1.less_equal(d2), d1, d2);
    L::select(gap.abs().less(k), blend, nearer)
}

#[inline(always)]
fn wave<L: Lanes>(waves: &Waves, [x, z]: [L; 2], i: usize) -> L {
    let [dx, dy] = waves.direction[i];
    ((x * c(dx) + z * c(dy)) * c(waves.wave_number[i]) - c(waves.phase[i])).sin()
}

/// Distance to the shore and the surface there.
#[inline(always)]
fn shore<L: Lanes>(waves: &Waves, p: [L; 3], noise: &mut ShoreNoise<L>) -> (L, L::Bits) {
    let [x, y, z] = p;
    let gh = ground_height([x, z], noise);
    let mut dist = (y - gh) * c(0.65);
    let snow = c::<L>(0.22).less(y);
    let mut id = L::pick(snow, L::int(SNOW), L::int(WET_SAND));

    let row = |i: usize| (z - c(ROCKS[i][2])).abs();
    let rock_row = row(0).min(row(1)) - c(ROCK_REACH);
    let near_rocks = !c::<L>(BLEND).less_equal(rock_row - dist);
    if L::any(near_rocks) {
        let rocks = rock_distance(p, gh, dist, near_rocks);
        let rock = near_rocks & rocks.less(dist + c(0.06));
        id = L::pick(rock, L::int(ROCK), id);
        dist = L::select(near_rocks, smooth_union(dist, rocks, BLEND), dist);
    }

    let above = |height: L| (y - height) * c(0.75);
    let near_water = !dist.less_equal(above(c(waves.max_height)));
    if L::any(near_water) {
        let sines = [wave(waves, [x, z], 0), wave(waves, [x, z], 1)];
        let swell = c::<L>(0.65) * sines[0] + c::<L>(0.25) * sines[1];
        let swell = c::<L>(waves.amplitude) * swell;
        let swell = L::select(near_water, swell, c(f32::NEG_INFINITY));
        if !L::all(dist.less_equal(above(swell + c(waves.max_ripple)))) {
            let [ox, oz] = waves.ripple_offset.map(c::<L>);
            let ripple = noise.ripple.sample([x * c(1.4) - ox, z * c(1.4) - oz]);
            let ripple = (ripple - c(0.5)) * c(waves.amplitude) * c(0.35);
            let water = above(swell + ripple);
            let wet = !dist.less_equal(water);
            dist = L::select(wet, water, dist);
            id = L::pick(wet, L::int(WATER), id);
        }
    }
    (dist, id)
}

const EPSILON: f32 = 1.5e-3;

#[inline(always)]
fn tolerance<L: Lanes>(t: L) -> L {
    c::<L>(EPSILON) * (c::<L>(1.0) + c::<L>(0.015) * t)
}

/// Marches rays into the shore, like `sphere_trace_batch` of the engine.
#[inline(always)]
pub fn march<L: Lanes>(waves: &Waves, rays: &[Ray], hits: &mut [Hit]) {
    let mut noise = ShoreNoise {
        undulation: Near2::new(),
        ridge: Near2::new(),
        ripple: Near2::new(),
    };
    for (rays, hits) in rays.chunks(L::LANES).zip(hits.chunks_mut(L::LANES)) {
        // Unused lanes repeat the last ray.
        let ray = |i: usize| &rays[i.min(rays.len() - 1)];
        let origin: [L; 3] = from_fn(|axis| L::from_fn(|i| ray(i).origin[axis]));
        let dir: [L; 3] = from_fn(|axis| L::from_fn(|i| ray(i).dir[axis]));
        let at = |t: L| -> [L; 3] { from_fn(|axis| origin[axis] + dir[axis] * t) };
        let mut t = c::<L>(0.08);
        let mut marching = t.less_equal(t);
        let mut found = L::int(0);
        for _ in 0..1024 {
            let p = at(t);
            let (dist, id) = shore(waves, p, &mut noise);
            let tol = tolerance(t);
            let [x, y, z] = p.map(L::finite);
            marching = marching & x & y & z & dist.finite() & tol.finite();
            let near = dist.less(tol);
            found = L::pick(marching & near, id, found);
            let next = t + dist.max(tol * c(0.5));
            marching = marching & !near & next.less_equal(c(95.0));
            if !L::any(marching) {
                break;
            }
            t = L::select(marching, next, t);
        }
        if !L::any(found) {
            hits.fill(Hit::default());
            continue;
        }
        let position = at(t);
        let normal = normal(waves, position, tolerance(t), &mut noise);
        for (i, hit) in hits.iter_mut().enumerate() {
            *hit = match L::int_lane(found, i) {
                0 => Hit::default(),
                surface_id => Hit {
                    t: t.lane(i),
                    position: position.map(|axis| axis.lane(i)),
                    normal: normal.map(|axis| axis.lane(i)),
                    surface_id,
                },
            };
        }
    }
}

/// The unit gradient from the corners of a tetrahedron around each point.
#[inline(always)]
fn normal<L: Lanes>(waves: &Waves, p: [L; 3], tol: L, noise: &mut ShoreNoise<L>) -> [L; 3] {
    let size = p.map(L::abs);
    let rounding = c::<L>(f32::EPSILON) * size[0].max(size[1].max(size[2]));
    let eps = tol.max((c::<L>(64.0) * rounding).min(c(1e-4)));
    let [x, y, z] = p;
    let ([x0, y0, z0], [x1, y1, z1]) = ([x - eps, y - eps, z - eps], [x + eps, y + eps, z + eps]);
    let [a, b, c_, d] = [[x1, y0, z0], [x0, y0, z1], [x0, y1, z0], [x1, y1, z1]]
        .map(|corner| shore(waves, corner, noise).0);
    let minus_a = a * c(-1.0);
    let n = [a - b - c_ + d, minus_a - b + c_ + d, minus_a + b - c_ + d];
    let len = length(n);
    let steep = len.finite() & c::<L>(1e-8).less(len);
    let up = [0.0, 1.0, 0.0];
    from_fn(|axis| L::select(steep, n[axis] / len, c(up[axis])))
}

/// Noise from -1 to 1.
#[inline(always)]
fn gust<L: Lanes>([x, y, z]: [L; 3]) -> L {
    fbm3_far([x, y, z]) * c(2.0) - c(1.0)
}

/// New velocities of particles in the wind. Returns false if a result is not finite.
#[inline(always)]
pub fn particles<L: Lanes>(
    air: &Air,
    step: &Step,
    p: [&[f32]; 3],
    v: [&[f32]; 3],
    next: [&mut [f32]; 3],
) -> bool {
    let mut finite = c::<L>(0.0).finite();
    let dt = c::<L>(step.dt);
    for i in (0..next[0].len()).step_by(L::LANES) {
        let p: [L; 3] = p.map(|axis| load(axis, i));
        let v: [L; 3] = v.map(|axis| load(axis, i));
        let [x, y, z]: [L; 3] = from_fn(|axis| p[axis] * c(air.scale) - c(air.offset[axis]));
        let gusts = [
            gust([x, y, z]),
            gust([x + c(11.3), y + c(4.7), z + c(-8.1)]) * c(0.35),
            gust([x + c(-5.2), y + c(17.1), z + c(3.4)]),
        ];
        for axis in 0..3 {
            let wind = c::<L>(air.velocity[axis]) + gusts[axis] * c(air.turbulence);
            let acceleration = c::<L>(step.gravity[axis]) + (wind - v[axis]) * c(step.drag);
            let next_v = v[axis] + acceleration * dt;
            let next_p = p[axis] + next_v * dt;
            finite = finite & next_v.finite() & next_p.finite();
            store(next_v, next[axis], i);
        }
    }
    L::all(finite)
}

/// Points along a ray that share their noise cells with the points of the next ray.
pub const STEPS: usize = 16;

/// Density of a cloud at `STEPS` points on each of many rays, as in `density_near`.
#[inline(always)]
pub fn density<L: Lanes>(cloud: &Cloud, [x, y, z]: [&[f32]; 3], out: &mut [f32]) {
    // Enough for four lanes. Eight lanes use half of them.
    let mut cells: [_; STEPS / 4] = from_fn(|_| (Near3::<L, 4>::new(), Near3::<L, 2>::new()));
    let whole = out.len() - out.len() % L::LANES;
    let points = x.chunks_exact(L::LANES).zip(y.chunks_exact(L::LANES));
    let points = points.zip(z.chunks_exact(L::LANES));
    let groups = points.zip(out.chunks_exact_mut(L::LANES));
    for (i, (((x, y), z), out)) in groups.enumerate() {
        let cells = &mut cells[i % (STEPS / L::LANES)];
        density_at(cloud, [L::load(x), L::load(y), L::load(z)], cells).store(out);
    }
    if whole < out.len() {
        let cells = &mut cells[whole % STEPS / L::LANES];
        let p = [load(x, whole), load(y, whole), load(z, whole)];
        store(density_at(cloud, p, cells), out, whole);
    }
}

#[inline(always)]
fn smoothstep<L: Lanes>(edge0: f32, edge1: f32, x: L) -> L {
    let (zero, one) = (c::<L>(0.0), c::<L>(1.0));
    let t = (x - c(edge0)) / c(edge1 - edge0);
    let t = L::select(t.less(zero), zero, t);
    let t = L::select(one.less(t), one, t);
    fade(t)
}

#[inline(always)]
fn density_at<L: Lanes>(
    cloud: &Cloud,
    [x, y, z]: [L; 3],
    (body, detail): &mut (Near3<L, 4>, Near3<L, 2>),
) -> L {
    let (zero, one, empty) = (c::<L>(0.0), c::<L>(1.0), c::<L>(-1e-4));
    let (above, below) = (y - c(cloud.base), y - c(cloud.top));
    let inside = zero.less(above) & below.less(zero);
    let h = above / c(cloud.top - cloud.base);
    let profile = smoothstep(0.0, 0.18, h) * (one - smoothstep(0.62, 1.0, h));
    let profile = L::select(inside, profile, c(f32::NEG_INFINITY));
    let threshold = c::<L>(1.0 - cloud.coverage);
    if L::all((profile - threshold).less(empty)) {
        return zero;
    }
    let scale = c::<L>(0.018);
    let [ax, ay, az] = cloud.advect.map(c::<L>);
    let q = [(x - ax) * scale, (y - ay) * scale, (z - az) * scale];
    let body = body.sample(q) * profile - threshold;
    if L::all(body.less(empty)) {
        return zero;
    }
    let [x, y, z] = q.map(|axis| axis * c(2.7));
    let detail = detail.sample([x + zero, y + c(cloud.rise), z + zero]);
    let raw = body - c::<L>(0.18) * (one - detail);
    let density = (raw * c(cloud.density_scale.max(0.0))).min(c(1.5));
    L::select(zero.less(raw), density, zero)
}
