//! Height fields over the xz plane, such as water or terrain, with a ray intersection.
//!
//! A height is not a distance, so [sphere_trace](crate::sdf::sphere_trace) needs a bound of
//! the steepest slope. [HeightMap::intersect] needs none. It walks the cells under a ray,
//! skips blocks of 16×16 and 4×4 cells whose largest height lies below the ray and solves
//! the quadratic of a bilinear cell for the crossing.

use glam::{Vec2, Vec3};

use crate::backend::{ComputeBackend, CpuRayonBackend};
use crate::math::Ray;
use crate::sdf::Hit;

/// Largest number of samples of a map.
const MAX_SAMPLES: usize = 1 << 26;

/// Cells along an edge of the two levels of bounds, coarse first.
const BLOCKS: [usize; 2] = [16, 4];

/// Heights over the xz plane on a square grid, bilinear in between.
///
/// Sample `(i, j)` lies at `origin + cell * (i, j)`, with x from `i` and z from `j`, so the
/// map covers `cell * (nx - 1)` by `cell * (nz - 1)`. There is no surface outside of that
/// rectangle: rays pass, and neither its sides nor the underside are walls.
///
/// The map does not filter its input. Detail finer than two cells aliases, and a surface
/// that overhangs, such as a curling wave, is not a height field.
///
/// ```
/// use symplect3d::glam::{Vec2, Vec3};
/// use symplect3d::heightmap::HeightMap;
/// use symplect3d::math::Ray;
///
/// let slope = HeightMap::from_fn(Vec2::ZERO, 0.5, 21, 21, |p| 0.1 * p.x)?;
/// let down = Ray::new(Vec3::new(4.0, 3.0, 5.0), Vec3::NEG_Y);
/// let hit = slope.intersect(&down, 0.0, 100.0, 7).unwrap();
/// assert!((hit.t - 2.6).abs() < 1e-5);
/// assert_eq!(hit.surface_id, 7);
/// # Ok::<(), &'static str>(())
/// ```
#[derive(Debug, Clone)]
pub struct HeightMap {
    origin: Vec2,
    cell: f32,
    nx: usize,
    nz: usize,
    /// Rows of `nx` samples.
    heights: Vec<f32>,
    /// Largest height in every block of [BLOCKS] cells, in rows.
    bounds: [Vec<f32>; 2],
    low: f32,
    high: f32,
}

impl HeightMap {
    /// Samples `height`, in m, at the `nx` by `nz` points of the grid on all CPU cores.
    /// See [Self::from_fn_with].
    pub fn from_fn(
        origin: Vec2,
        cell: f32,
        nx: usize,
        nz: usize,
        height: impl Fn(Vec2) -> f32 + Sync,
    ) -> Result<Self, &'static str> {
        Self::from_fn_with(&CpuRayonBackend, origin, cell, nx, nz, height)
    }

    /// Like [Self::from_fn] on a chosen backend. The result does not depend on it.
    ///
    /// Needs at least 2 samples along each axis and at most 2^26 in total (256 MiB of
    /// heights), a cell from 1e-4 to 1e4 m, and an origin and heights within 1e6 m.
    pub fn from_fn_with<B: ComputeBackend + ?Sized>(
        backend: &B,
        origin: Vec2,
        cell: f32,
        nx: usize,
        nz: usize,
        height: impl Fn(Vec2) -> f32 + Sync,
    ) -> Result<Self, &'static str> {
        if nx < 2 || nz < 2 || nx.checked_mul(nz).is_none_or(|n| n > MAX_SAMPLES) {
            return Err("height map needs 2 samples per axis and at most 2^26 in total");
        }
        if !(1e-4..=1e4).contains(&cell) {
            return Err("height map cells must measure between 1e-4 and 1e4 m");
        }
        if !(origin.x.abs() <= 1e6 && origin.y.abs() <= 1e6) {
            return Err("height map origin must lie within 1e6 m");
        }
        let mut heights = vec![0.0; nx * nz];
        let mut rows: Vec<_> = heights.chunks_exact_mut(nx).collect();
        backend.try_for_each_mut(&mut rows, |j, row| {
            for (i, h) in row.iter_mut().enumerate() {
                *h = height(origin + Vec2::new(i as f32, j as f32) * cell);
                if !h.is_finite() || h.abs() > 1e6 {
                    return Err("height map heights must be finite and within 1e6 m");
                }
            }
            Ok(())
        })?;
        let (mut low, mut high) = (heights[0], heights[0]);
        for &h in &heights {
            low = if h < low { h } else { low };
            high = if h > high { h } else { high };
        }
        let bounds = BLOCKS.map(|size| block_maxima(&heights, nx, nz, size));
        Ok(Self {
            origin,
            cell,
            nx,
            nz,
            heights,
            bounds,
            low,
            high,
        })
    }

    /// Height in m. Outside of the map this repeats the nearest edge, so that differences
    /// near an edge stay usable, although [Self::intersect] finds no surface there. NaN for
    /// a coordinate that is not finite.
    #[inline]
    pub fn height(&self, xz: Vec2) -> f32 {
        if !xz.is_finite() {
            return f32::NAN;
        }
        let (i, j, fx, fz) = self.locate(xz);
        let [a, b, c, d] = self.corners(i, j);
        let near = a + (b - a) * fx;
        let far = c + (d - c) * fx;
        near + (far - near) * fz
    }

    /// Unit normal that points up, continuous over the whole map.
    ///
    /// It interpolates central differences of the samples (one-sided at the edges), so that
    /// shading shows no facets. Inside a cell it differs from the normal of the bilinear
    /// patch itself. Outside of the map it repeats the nearest edge, and it is `+Y` for a
    /// coordinate that is not finite.
    pub fn normal(&self, xz: Vec2) -> Vec3 {
        if !xz.is_finite() {
            return Vec3::Y;
        }
        let (i, j, fx, fz) = self.locate(xz);
        let slope = |i: usize, j: usize| {
            let (west, east) = (i.saturating_sub(1), (i + 1).min(self.nx - 1));
            let (south, north) = (j.saturating_sub(1), (j + 1).min(self.nz - 1));
            let at = |i: usize, j: usize| self.heights[j * self.nx + i];
            Vec2::new(
                (at(east, j) - at(west, j)) / ((east - west) as f32 * self.cell),
                (at(i, north) - at(i, south)) / ((north - south) as f32 * self.cell),
            )
        };
        let near = slope(i, j).lerp(slope(i + 1, j), fx);
        let far = slope(i, j + 1).lerp(slope(i + 1, j + 1), fx);
        let s = near.lerp(far, fz);
        Vec3::new(-s.x, 1.0, -s.y).normalize()
    }

    /// First point from `t_min` to `t_max` where the ray passes from above the surface to
    /// on or below it.
    ///
    /// The hit has `position == ray.at(t)` on the bilinear surface, within the rounding of
    /// `f32` coordinates, the [Self::normal] there and the given `surface_id`. A ray that
    /// starts or enters the map below the surface finds nothing until it has come out on
    /// top, so rays from below and rays that leave the surface upwards pass. `None` also for
    /// a ray that is not finite or has no direction, and for `t_min` below zero or not
    /// finite or `t_max` below `t_min`. `t_max` may be infinite.
    pub fn intersect(&self, ray: &Ray, t_min: f32, t_max: f32, surface_id: u16) -> Option<Hit> {
        let t = self.crossing(ray, t_min, t_max, || {})? as f32;
        let t = t.clamp(t_min, t_max);
        // A ray that is slow enough gets past the range of f32.
        let position = ray.at(t);
        if !position.is_finite() {
            return None;
        }
        Some(Hit {
            t,
            position,
            normal: self.normal(Vec2::new(position.x, position.z)),
            surface_id,
        })
    }

    /// Distance of the crossing. Calls `query` for every bound and every cell it reads.
    #[inline]
    fn crossing(&self, ray: &Ray, t_min: f32, t_max: f32, mut query: impl FnMut()) -> Option<f64> {
        if !ray.is_finite()
            || ray.dir == Vec3::ZERO
            || !(t_min.is_finite() && t_min >= 0.0 && t_max >= t_min)
        {
            return None;
        }
        // Grid units horizontally and m vertically. f64 keeps the root on the surface at
        // large distances, and its basic operations are exact on every platform.
        let cell = f64::from(self.cell);
        let u0 = (f64::from(ray.origin.x) - f64::from(self.origin.x)) / cell;
        let v0 = (f64::from(ray.origin.z) - f64::from(self.origin.y)) / cell;
        let du = f64::from(ray.dir.x) / cell;
        let dv = f64::from(ray.dir.z) / cell;
        let (y0, dy) = (f64::from(ray.origin.y), f64::from(ray.dir.y));

        let (mut start, mut end) = (f64::from(t_min), f64::from(t_max));
        for (p, d, last) in [(u0, du, self.nx - 1), (v0, dv, self.nz - 1)] {
            let last = last as f64;
            if d == 0.0 {
                if !(0.0..=last).contains(&p) {
                    return None;
                }
                continue;
            }
            let (a, b) = (-p / d, (last - p) / d);
            let (near, far) = if a < b { (a, b) } else { (b, a) };
            start = if near > start { near } else { start };
            end = if far < end { far } else { end };
        }
        // Past the lowest or highest sample there is nothing left to cross.
        if dy != 0.0 {
            let limit = if dy < 0.0 { self.low } else { self.high };
            let past = (f64::from(limit) + dy.signum() - y0) / dy;
            end = if past < end { past } else { end };
        } else if y0 > f64::from(self.high) || y0 < f64::from(self.low) {
            return None;
        }
        if !(start <= end && end.is_finite()) {
            return None;
        }

        let mut t = start;
        let mut above = false;
        let high = f64::from(self.high);
        if dy < 0.0 && y0 + dy * t > high {
            t = (high - y0) / dy;
            if t > end {
                return None;
            }
            above = true;
        }
        let index = |p: f64, last: usize| (p.max(0.0) as usize).min(last - 1);
        let mut i = index(u0 + du * t, self.nx - 1);
        let mut j = index(v0 + dv * t, self.nz - 1);
        // Where the ray leaves the cells `first..first + size` along one axis.
        let leave = |p: f64, d: f64, first: usize, size: usize, cells: usize| {
            if d > 0.0 {
                ((first + size).min(cells) as f64 - p) / d
            } else if d < 0.0 {
                (first as f64 - p) / d
            } else {
                f64::INFINITY
            }
        };
        // The cell at `t` on the axis that stays inside the block. Never step backwards.
        let along = |p: f64, d: f64, now: usize, first: usize, size: usize, cells: usize| {
            let at = p.max(0.0) as usize;
            if d > 0.0 {
                at.clamp(now, (first + size).min(cells) - 1)
            } else if d < 0.0 {
                at.clamp(first, now)
            } else {
                now
            }
        };
        'march: loop {
            let mut size = 1;
            let mut skip = false;
            for (level, &block) in BLOCKS.iter().enumerate() {
                let (bi, bj) = (i / block, j / block);
                let width = (self.nx - 1).div_ceil(block);
                let bound = f64::from(self.bounds[level][bj * width + bi]);
                query();
                let y = y0 + dy * t;
                if y <= bound {
                    continue;
                }
                let exit = leave(u0, du, bi * block, block, self.nx - 1)
                    .min(leave(v0, dv, bj * block, block, self.nz - 1))
                    .min(end);
                if y0 + dy * exit > bound {
                    (size, skip) = (block, true);
                    above = true;
                    break;
                }
                // The ray sinks to the bound inside the block. Look closer from there.
                let sunk = (bound - y0) / dy;
                if sunk > t {
                    t = sunk;
                    above = true;
                    i = along(u0 + du * t, du, i, bi * block, block, self.nx - 1);
                    j = along(v0 + dv * t, dv, j, bj * block, block, self.nz - 1);
                }
            }
            let (first_i, first_j) = (i / size * size, j / size * size);
            let exit_i = leave(u0, du, first_i, size, self.nx - 1);
            let exit_j = leave(v0, dv, first_j, size, self.nz - 1);
            let exit = exit_i.min(exit_j).min(end).max(t);

            if !skip {
                query();
                let [h00, h10, h01, h11] = self.corners(i, j).map(f64::from);
                let (b, c, d) = (h10 - h00, h01 - h00, h11 - h10 - h01 + h00);
                let (fu, fv) = (u0 + du * t - i as f64, v0 + dv * t - j as f64);
                // Height of the ray over the patch at `t + s` is (qa s + qb) s + qc.
                let qa = -d * du * dv;
                let qb = dy - (b * du + c * dv + d * (fu * dv + fv * du));
                let qc = y0 + dy * t - (h00 + b * fu + c * fv + d * fu * fv);
                if let Some(s) = first_descent(qa, qb, qc, exit - t, &mut above) {
                    return Some(t + s);
                }
            }

            if exit >= end {
                return None;
            }
            t = exit;
            if exit_i <= exit_j {
                if du > 0.0 {
                    i = first_i + size;
                    if i >= self.nx - 1 {
                        return None;
                    }
                } else {
                    i = first_i.checked_sub(1)?;
                }
                j = along(v0 + dv * t, dv, j, first_j, size, self.nz - 1);
            } else {
                if dv > 0.0 {
                    j = first_j + size;
                    if j >= self.nz - 1 {
                        return None;
                    }
                } else {
                    j = first_j.checked_sub(1)?;
                }
                i = along(u0 + du * t, du, i, first_i, size, self.nx - 1);
            }
            continue 'march;
        }
    }

    /// Cell of a finite point, clamped to the map, and the position inside it.
    #[inline]
    fn locate(&self, xz: Vec2) -> (usize, usize, f32, f32) {
        let axis = |x: f32, origin: f32, samples: usize| {
            let u = ((x - origin) / self.cell).clamp(0.0, (samples - 1) as f32);
            let i = (u as usize).min(samples - 2);
            (i, u - i as f32)
        };
        let (i, fx) = axis(xz.x, self.origin.x, self.nx);
        let (j, fz) = axis(xz.y, self.origin.y, self.nz);
        (i, j, fx, fz)
    }

    /// Heights at (i, j), (i + 1, j), (i, j + 1) and (i + 1, j + 1).
    #[inline]
    fn corners(&self, i: usize, j: usize) -> [f32; 4] {
        let near = j * self.nx + i;
        let far = near + self.nx;
        [
            self.heights[near],
            self.heights[near + 1],
            self.heights[far],
            self.heights[far + 1],
        ]
    }
}

/// First `s` in `0..=length` where `(a s + b) s + c` falls from positive to zero or below.
/// `above` tells whether the ray was above just before, which closes the seams that
/// rounding leaves between cells, and returns whether it is above at the end.
#[inline]
fn first_descent(a: f64, b: f64, c: f64, length: f64, above: &mut bool) -> Option<f64> {
    if *above && c <= 0.0 {
        return Some(0.0);
    }
    *above = c > 0.0;
    // The parabola is monotone on either side of its vertex.
    let vertex = -0.5 * b / a;
    let middle = if vertex > 0.0 && vertex < length {
        vertex
    } else {
        length
    };
    let mut from = 0.0;
    for to in [middle, length] {
        let value = (a * to + b) * to + c;
        if *above && value <= 0.0 {
            // The stable form of the two roots. Only one of them lies in this piece.
            let root = (b * b - 4.0 * a * c).max(0.0).sqrt();
            let q = -0.5 * (b + if b < 0.0 { -root } else { root });
            let (r, s) = (q / a, c / q);
            let inside = |x: f64| x >= from && x <= to;
            let found = if inside(s) {
                s
            } else if inside(r) {
                r
            } else {
                // A root that rounding pushed just past an end of the piece.
                to
            };
            return Some(found);
        }
        *above = value > 0.0;
        from = to;
    }
    None
}

/// Largest sample of every block of `size` by `size` cells, including its far edges.
fn block_maxima(heights: &[f32], nx: usize, nz: usize, size: usize) -> Vec<f32> {
    let (columns, rows) = ((nx - 1).div_ceil(size), (nz - 1).div_ceil(size));
    let mut maxima = Vec::with_capacity(columns * rows);
    for bj in 0..rows {
        for bi in 0..columns {
            let mut top = f32::MIN;
            for j in bj * size..=((bj + 1) * size).min(nz - 1) {
                for &h in &heights[j * nx + bi * size..=j * nx + ((bi + 1) * size).min(nx - 1)] {
                    top = if h > top { h } else { top };
                }
            }
            maxima.push(top);
        }
    }
    maxima
}

/// The two surfaces of the issue, compared with a reference that shares no code with the map.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::field::WaveField;
    use crate::math::fbm2;
    use crate::sdf::{sphere_trace, SdfSample};
    use rayon::prelude::*;
    use std::cell::Cell;

    const FAR: f32 = 280.0;

    fn sea() -> impl Fn(Vec2) -> f32 + Sync {
        let waves = WaveField {
            amplitude: 0.8,
            wavelength: 12.0,
            speed: 3.0,
            direction: Vec2::new(0.3, -1.0),
        }
        .at_time(3.0);
        move |p| waves.height(p)
    }

    #[test]
    fn a_ray_over_low_ground_reads_one_bound_per_coarse_block() {
        // One peak off the path keeps the ray below the highest sample of the map.
        let peak = |p: Vec2| if p == Vec2::new(8.0, 32.0) { 1.0 } else { 0.0 };
        let map = HeightMap::from_fn(Vec2::ZERO, 1.0, 257, 33, peak).unwrap();
        let ray = Ray {
            origin: Vec3::new(0.0, 0.5, 4.5),
            dir: Vec3::X,
        };
        let mut queries = 0;
        let hit = map.crossing(&ray, 0.0, f32::INFINITY, || queries += 1);
        assert_eq!(hit, None);
        assert_eq!(queries, 256 / BLOCKS[0]);
    }

    fn rock(p: Vec2) -> f32 {
        let ridge = 1.0 - (2.0 * fbm2(p * 0.028, 7) - 1.0).abs();
        26.0 * ridge * ridge - 13.0
    }

    /// Its own samples and bilinear interpolation.
    struct Reference {
        n: usize,
        cell: f32,
        data: Vec<f32>,
        top: f32,
    }

    impl Reference {
        fn new(n: usize, cell: f32, f: impl Fn(Vec2) -> f32 + Sync) -> Self {
            let data: Vec<f32> = (0..n * n)
                .into_par_iter()
                .map(|i| f(Vec2::new((i % n) as f32, (i / n) as f32) * cell))
                .collect();
            let top = data.iter().copied().fold(f32::MIN, f32::max);
            Self { n, cell, data, top }
        }

        fn height(&self, p: Vec3) -> f32 {
            let hi = (self.n - 1) as f32;
            let x = (p.x / self.cell).clamp(0.0, hi);
            let z = (p.z / self.cell).clamp(0.0, hi);
            let ix = (x as usize).min(self.n - 2);
            let iz = (z as usize).min(self.n - 2);
            let (fx, fz) = (x - ix as f32, z - iz as f32);
            let at = |i: usize, j: usize| self.data[j * self.n + i];
            (at(ix, iz) * (1.0 - fx) + at(ix + 1, iz) * fx) * (1.0 - fz)
                + (at(ix, iz + 1) * (1.0 - fx) + at(ix + 1, iz + 1) * fx) * fz
        }

        fn max_slope(&self) -> f32 {
            let (n, mut steepest) = (self.n, 0.0f32);
            for j in 0..n - 1 {
                for i in 0..n - 1 {
                    let k = j * n + i;
                    let dx = self.data[k + 1] - self.data[k];
                    let dz = self.data[k + n] - self.data[k];
                    steepest = steepest.max(Vec2::new(dx, dz).length() / self.cell);
                }
            }
            steepest
        }

        /// Steps of 1 cm and a bisection, inside the map only.
        fn march(&self, ray: &Ray) -> Option<f32> {
            const STEP: f32 = 0.01;
            let side = (self.n - 1) as f32 * self.cell;
            let mut first = 0;
            if ray.origin.y > self.top {
                if ray.dir.y >= 0.0 {
                    return None;
                }
                first = ((ray.origin.y - self.top) / -ray.dir.y / STEP) as u32;
            }
            let mut above = false;
            for k in first..(FAR / STEP) as u32 {
                let t = k as f32 * STEP;
                let p = ray.at(t);
                if !(0.0..=side).contains(&p.x) || !(0.0..=side).contains(&p.z) {
                    above = false;
                    continue;
                }
                if p.y > self.height(p) {
                    above = true;
                    if p.y > self.top && ray.dir.y >= 0.0 {
                        return None;
                    }
                    continue;
                }
                if above {
                    let (mut a, mut b) = (t - STEP, t);
                    for _ in 0..20 {
                        let m = 0.5 * (a + b);
                        let q = ray.at(m);
                        if q.y > self.height(q) {
                            a = m;
                        } else {
                            b = m;
                        }
                    }
                    return Some(b);
                }
            }
            None
        }
    }

    /// From the highest of some points near the edge of the map, `eye` m above it.
    fn camera(map: &Reference, eye: f32) -> Camera {
        let from = (0..1540)
            .map(|i| Vec3::new(120.0 + 2.0 * (i % 35) as f32, 0.0, 2.0 + (i / 35) as f32))
            .max_by(|a, b| map.height(*a).total_cmp(&map.height(*b)))
            .unwrap();
        let from = from + Vec3::Y * (map.height(from).max(0.0) + eye);
        Camera::look_at(from, from + Vec3::new(0.0, -0.08, 1.0), Vec3::Y, 36.0)
    }

    #[derive(Debug)]
    struct Measure {
        hits: usize,
        agree: f64,
        holes: f64,
        false_hits: usize,
        /// Largest distance in height between a hit and the surface.
        off: f32,
        queries: f64,
        /// Mean queries of the march of the scaled sphere_trace, without its normals.
        traced: Vec<(u32, f64, f64)>,
    }

    /// `n` samples `cell` m apart and `w` by `h` rays.
    fn measure(
        n: usize,
        cell: f32,
        (w, h): (u32, u32),
        eye: f32,
        steps: &[u32],
        f: impl Fn(Vec2) -> f32 + Sync,
    ) -> Measure {
        let reference = Reference::new(n, cell, &f);
        let map = HeightMap::from_fn(Vec2::ZERO, cell, n, n, &f).unwrap();
        let camera = camera(&reference, eye);
        let rays: Vec<(Ray, Option<f32>)> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let ray = camera.ray(i % w, i / w, w, h, (0.5, 0.5));
                (ray, reference.march(&ray))
            })
            .collect();
        let hits = rays.iter().filter(|r| r.1.is_some()).count();
        let (mut agree, mut holes, mut false_hits, mut queries) = (0, 0, 0, 0u64);
        let mut off = 0.0f32;
        for (ray, exact) in &rays {
            let mut count = 0;
            map.crossing(ray, 0.0, FAR, || count += 1);
            queries += count;
            let hit = map.intersect(ray, 0.0, FAR, 1);
            if let Some(hit) = hit {
                let p = hit.position;
                off = off.max((p.y - reference.height(p)).abs());
            }
            match (exact, hit) {
                (Some(a), Some(b)) => agree += usize::from((a - b.t).abs() <= 0.01 * a + 0.1),
                (Some(_), None) => holes += 1,
                (None, Some(_)) => false_hits += 1,
                (None, None) => {}
            }
        }
        let scale = 1.0 / (1.0 + reference.max_slope().powi(2)).sqrt();
        let traced = steps
            .iter()
            .map(|&steps| {
                let out: Vec<(u32, bool)> = rays
                    .par_iter()
                    .map(|(ray, exact)| {
                        let count = Cell::new(0);
                        let hit = sphere_trace(ray, 0.0, FAR, steps, 1e-3, |p| {
                            count.set(count.get() + 1);
                            SdfSample::new((p.y - reference.height(p)) * scale, 1)
                        });
                        let normal = if hit.is_some() { 4 } else { 0 };
                        (count.get() - normal, exact.is_some() && hit.is_none())
                    })
                    .collect();
                let mean = out.iter().map(|o| f64::from(o.0)).sum::<f64>() / out.len() as f64;
                let lost = out.iter().filter(|o| o.1).count() as f64 / hits as f64;
                (steps, mean, lost)
            })
            .collect();
        Measure {
            hits,
            agree: agree as f64 / hits as f64,
            holes: holes as f64 / hits as f64,
            false_hits,
            off,
            queries: queries as f64 / rays.len() as f64,
            traced,
        }
    }

    fn accept(name: &str, m: &Measure, rays: usize) {
        assert!(m.hits > rays / 4, "{name}: {m:?}");
        assert!(m.agree >= 0.995, "{name}: {m:?}");
        assert!(m.holes < 0.0005, "{name}: {m:?}");
        assert!(m.false_hits * 200 <= m.hits, "{name}: {m:?}");
        // Rounding of t at 280 m, times the slope.
        assert!(m.off < 5e-4, "{name}: {m:?}");
        for &(steps, traced, _) in &m.traced {
            assert!(m.queries <= traced, "{name}, {steps} steps: {m:?}");
        }
    }

    // The same area as in the issue with coarser cells and fewer rays.
    #[test]
    fn the_sea_of_the_issue_matches_a_fine_march_with_fewer_queries() {
        let m = measure(512, 0.6, (64, 36), 2.5, &[256], sea());
        accept("sea", &m, 64 * 36);
    }

    #[test]
    fn the_rock_of_the_issue_matches_a_fine_march_with_fewer_queries() {
        let m = measure(512, 0.6, (64, 36), 6.0, &[256], rock);
        accept("rock", &m, 64 * 36);
    }

    /// The conditions of the issue:
    /// `cargo test --release --lib -- --ignored --nocapture conditions_of_the_issue`
    #[test]
    #[ignore = "full resolution, slow without optimizations"]
    fn conditions_of_the_issue() {
        let steps = [256, 2048];
        let sea = measure(3072, 0.1, (320, 180), 2.5, &steps, sea());
        let rock = measure(3072, 0.1, (320, 180), 6.0, &steps, rock);
        println!("sea: {sea:?}\nrock: {rock:?}");
        accept("sea", &sea, 320 * 180);
        accept("rock", &rock, 320 * 180);
    }
}
