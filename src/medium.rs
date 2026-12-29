//! Smoke, dust and powder snow: a density on a regular grid that surfaces can enter.
//!
//! [DensityGrid] holds extinction in 1/m. [optical_depth] integrates it from every cell towards a
//! direction, and [Medium::march] follows a ray through the grid up to the surface behind it.
//! A scene combines the result as `surface * transmittance + light`.
//!
//! # Grid
//!
//! Cell `(i, j, k)` covers one cube of edge `cell` from `origin + (i, j, k) * cell`, and its value
//! stands at the centre of that cube. Values between centres are trilinear. In the outer half of a
//! border cell the value of the nearest centres continues to the face, so that a uniform grid is
//! uniform up to its faces. Outside the box of the cells the density is zero. A cloud that should
//! not end in a flat face needs empty cells at the border.
//!
//! # Light
//!
//! Light is scattered once:
//!
//! - Sun: `albedo * sun_color * p(θ) * exp(-to_sun)`, where `p` is the Henyey-Greenstein phase
//!   function, normalized over the sphere, and `sun_color` is the irradiance that also lights the
//!   surfaces of [LightingRig].
//! - Sky: the mean of the ambient light that [LightingRig] gives a surface facing up and one
//!   facing down, scattered equally in all directions. It therefore carries the same factor as
//!   the ambient light of surfaces. With [Medium::to_sky] the upper half is dimmed by
//!   `exp(-to_sky)`, one direction standing for the whole hemisphere. The lower half is not
//!   dimmed.
//!
//! There is no multiple scattering, so thick clouds of high albedo come out darker than real
//! ones. There is no aerial perspective, and light that a surface reflects does not reach the
//! medium.

use glam::Vec3;

use crate::backend::ComputeBackend;
use crate::material::LightingRig;
use crate::math::portable::exp;
use crate::math::{Aabb, Ray};

/// Largest number of cells of a [DensityGrid].
pub const MAX_CELLS: usize = 1 << 24;

/// [Medium::march] stops once less than this share of the light from behind gets through. The
/// returned transmittance then exceeds the exact one by at most this much, and the returned
/// light lacks at most this share of the brightest light that the medium scatters.
pub const MIN_TRANSMITTANCE: f32 = 1e-3;

/// Largest number of steps of one [Medium::march]. A step that would need more is lengthened so
/// that the march still covers the whole segment.
pub const MAX_STEPS: usize = 1 << 14;

/// Values of [optical_depth] end here. `exp(-100)` is 4e-44.
const MAX_DEPTH: f32 = 100.0;

/// Values on a regular grid, x running fastest, then y, then z. As a density they are extinction
/// in 1/m, and as a result of [optical_depth] they are optical depths.
#[derive(Debug, Clone)]
pub struct DensityGrid {
    origin: Vec3,
    cell: f32,
    dims: [usize; 3],
    data: Vec<f32>,
}

impl DensityGrid {
    /// A grid of `dims` cells with edges of `cell` m whose lowest corner is `origin`.
    ///
    /// Fails if a dimension is zero, there are more than [MAX_CELLS] cells, the length of `data`
    /// is not the number of cells, a value is negative or not finite, or the box has no finite
    /// positive extent in f32.
    pub fn new(
        origin: Vec3,
        cell: f32,
        dims: [usize; 3],
        data: Vec<f32>,
    ) -> Result<Self, &'static str> {
        let cells = dims
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|n| (1..=MAX_CELLS).contains(n))
            .ok_or("a grid needs between 1 and 16777216 cells")?;
        if data.len() != cells {
            return Err("the data do not match the dimensions of the grid");
        }
        if !data.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err("grid values must be finite and not negative");
        }
        let grid = Self {
            origin,
            cell,
            dims,
            data,
        };
        let bounds = grid.bounds();
        let usable = cell.is_finite()
            && cell > 0.0
            && (1.0 / cell).is_finite()
            && bounds.min.is_finite()
            && bounds.max.is_finite()
            && bounds.min.cmplt(bounds.max).all();
        if !usable {
            return Err("the box of the grid must be finite and not empty");
        }
        Ok(grid)
    }

    /// Lowest corner of the box in m.
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    /// Edge of one cell in m.
    pub fn cell(&self) -> f32 {
        self.cell
    }

    /// Number of cells along x, y and z.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Values at the cell centres, `x + dims[0] * (y + dims[1] * z)`.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Trilinear value at `p`, or zero outside the box and for a `p` that is not a number.
    pub fn sample(&self, p: Vec3) -> f32 {
        let bounds = self.bounds();
        if p.cmpge(bounds.min).all() && p.cmple(bounds.max).all() {
            self.interpolate(p)
        } else {
            0.0
        }
    }

    fn bounds(&self) -> Aabb {
        let [x, y, z] = self.dims.map(|d| d as f32);
        Aabb::new(self.origin, self.origin + Vec3::new(x, y, z) * self.cell)
    }

    /// Value at a point of the box. Points that rounding put just outside count as on its face.
    #[inline(always)]
    fn interpolate(&self, p: Vec3) -> f32 {
        let q = (p - self.origin) / self.cell;
        let [nx, ny, nz] = self.dims;
        let axis = |q: f32, n: usize| {
            let q = (q - 0.5).clamp(0.0, (n - 1) as f32);
            let i = q as usize;
            (i, (i + 1).min(n - 1), q - i as f32)
        };
        let (x0, x1, fx) = axis(q.x, nx);
        let (y0, y1, fy) = axis(q.y, ny);
        let (z0, z1, fz) = axis(q.z, nz);
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let row = |y: usize, z: usize| {
            let start = nx * (y + ny * z);
            lerp(self.data[start + x0], self.data[start + x1], fx)
        };
        lerp(
            lerp(row(y0, z0), row(y1, z0), fy),
            lerp(row(y0, z1), row(y1, z1), fy),
            fz,
        )
    }
}

/// Optical depth from the centre of every cell to the face of the box in the direction `dir`,
/// plus `solid` at that centre. The result has the geometry of `grid` and ends at 100.
///
/// `solid` is the shadow of objects: the optical depth that bodies between a point and the light
/// add. Return 0 in the open and a large value or infinity behind a body. A cell in shadow then
/// gets no sunlight from [Medium::march], only light from the sky. The depth is interpolated
/// between cells, so a very large value widens a shadow by up to a cell; a value of a few units
/// that falls off over a cell gives a smoother edge. Cells inside a body are interpolated with
/// those around it, so give them the value of the nearest point of its surface.
///
/// The integral takes midpoint steps of half a cell. Fails if `dir` is zero or not finite,
/// `solid` returns a negative number or NaN, or the grid is so large that the length of a path
/// through it does not fit in f32.
pub fn optical_depth<B: ComputeBackend + ?Sized>(
    grid: &DensityGrid,
    dir: Vec3,
    solid: impl Fn(Vec3) -> f32 + Sync,
    backend: &B,
) -> Result<DensityGrid, &'static str> {
    // Scaling by the largest component first keeps very long and very short vectors in range.
    let scale = dir.abs().max_element();
    if !(dir.is_finite() && scale > 0.0) {
        return Err("the direction must be finite and not zero");
    }
    let dir = (dir / scale).normalize();
    let bounds = grid.bounds();
    let [nx, ny, nz] = grid.dims;
    // A ray from a centre leaves the box after at most `2 * (nx + ny + nz)` half cells, or
    // twice that where rounding stretched the box far from the origin.
    let most_steps = (8 * (nx + ny + nz)) as f32;
    let mut data = vec![0.0; grid.data.len()];
    let mut rows: Vec<_> = data.chunks_exact_mut(nx).collect();
    backend.try_for_each_mut(&mut rows, |row, values| {
        let (j, k) = (row % ny, row / ny);
        for (i, value) in values.iter_mut().enumerate() {
            let centre = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
            let p = grid.origin + centre * grid.cell;
            let shadow = solid(p);
            if shadow.is_nan() || shadow < 0.0 {
                return Err("the shadow of a solid must not be negative or NaN");
            }
            let length = bounds
                .intersect(&Ray { origin: p, dir }, 0.0, f32::INFINITY)
                .map_or(0.0, |(_, far)| far);
            let steps = (length / (0.5 * grid.cell)).ceil().max(1.0);
            // The far face of a huge box is infinitely far in f32.
            if !(length.is_finite() && steps <= most_steps) {
                return Err("the path through the grid is too long for f32");
            }
            let h = length / steps;
            let mut sum = 0.0;
            for s in 0..steps as usize {
                sum += grid.interpolate(p + dir * ((s as f32 + 0.5) * h));
                if sum * h >= MAX_DEPTH {
                    break;
                }
            }
            *value = (sum * h + shadow).min(MAX_DEPTH);
        }
        Ok(())
    })?;
    Ok(DensityGrid {
        origin: grid.origin,
        cell: grid.cell,
        dims: grid.dims,
        data,
    })
}

/// A start of the first step for the pixel `(x, y)`, in `[0, 1)`: interleaved gradient noise,
/// which spreads neighbouring pixels apart. It depends on nothing but the position.
///
/// A jittered start turns the bands of a long step into noise from pixel to pixel; it does not
/// remove the error. With `n` samples per pixel, give sample `s` the start
/// `(pixel_jitter(x, y) + s as f32 / n as f32).fract()`, which averages most of that noise out.
pub fn pixel_jitter(x: u32, y: u32) -> f32 {
    let v = (0.067_110_56 * x as f32 + 0.005_837_15 * y as f32).fract();
    (52.982_918 * v).fract()
}

/// A participating medium: what [Medium::march] draws.
#[derive(Debug, Clone, Copy)]
pub struct Medium<'a> {
    /// Extinction in 1/m.
    pub density: &'a DensityGrid,
    /// [optical_depth] towards the sun. Points outside its box are lit.
    pub to_sun: &'a DensityGrid,
    /// [optical_depth] straight up, which dims the light of the sky. `None` leaves it undimmed.
    pub to_sky: Option<&'a DensityGrid>,
    /// Share of the light that a grain scatters instead of absorbing it, per channel in `[0, 1]`.
    pub albedo: Vec3,
    /// Mean cosine of the Henyey-Greenstein phase function, strictly between -1 and 1. Positive
    /// values scatter forwards, so the medium brightens when seen against the sun.
    pub phase: f32,
}

impl Medium<'_> {
    /// Light that the medium scatters towards the origin of `ray`, and the share of the light
    /// from behind that gets through, up to the distance `t_max` of a surface or infinity.
    ///
    /// The march covers the part of the ray inside the box of the density and in front of
    /// `t_max`. `step` is in m. The first step is `jitter * step` long, where `jitter` is in
    /// `[0, 1)`, and the last one ends at the end of the segment. Each step takes the density
    /// and the light at its middle. See [MIN_TRANSMITTANCE] and [MAX_STEPS] for the limits.
    ///
    /// `detail` receives the middle of a step and the extinction of the grid there, and returns
    /// the extinction to use, which adds structure below the cell size. It is called only where
    /// the grid is not empty, so it cannot create a medium, and an empty grid gives exactly
    /// `(Vec3::ZERO, 1.0)`. The light grids do not see it.
    ///
    /// To march a ray in two pieces, march up to `a`, then march a ray from `ray.at(a)` up to
    /// `t_max - a`; the whole is `light1 + transmittance1 * light2` and the product of the two
    /// transmittances.
    ///
    /// Returns `None` if the ray is not finite or its direction not of unit length, `t_max` is
    /// NaN, `step` is not finite and positive, `jitter`, `albedo` or `phase` is outside its
    /// range, the light of `rig` is not finite, or `detail` returns a negative or non-finite
    /// value. A `t_max` of zero or less is an empty segment.
    pub fn march(
        &self,
        ray: &Ray,
        t_max: f32,
        step: f32,
        jitter: f32,
        rig: &LightingRig,
        detail: impl Fn(Vec3, f32) -> f32,
    ) -> Option<(Vec3, f32)> {
        let lit = [
            rig.sun_dir,
            rig.sun_color,
            rig.sky_zenith,
            rig.sky_horizon,
            rig.ground_bounce,
        ];
        let valid = ray.origin.is_finite()
            && ray.dir.is_finite()
            && ray.dir.is_normalized()
            && !t_max.is_nan()
            && step.is_finite()
            && step > 0.0
            && (0.0..1.0).contains(&jitter)
            && self.albedo.cmpge(Vec3::ZERO).all()
            && self.albedo.cmple(Vec3::ONE).all()
            && self.phase > -1.0
            && self.phase < 1.0
            && lit.iter().all(|v| v.is_finite());
        if !valid {
            return None;
        }
        let clear = Some((Vec3::ZERO, 1.0));
        if t_max <= 0.0 {
            return clear;
        }
        let Some((near, far)) = self.density.bounds().intersect(ray, 0.0, t_max) else {
            return clear;
        };
        let length = far - near;
        if !(length > 0.0 && length.is_finite()) {
            return clear;
        }
        let h = step.max(length / (MAX_STEPS - 2) as f32);
        let steps = ((length / h - jitter).ceil().max(0.0) as usize).min(MAX_STEPS - 1);

        let sun = rig.sun_dir.normalize_or_zero();
        // A rig without a direction to the sun has no sunlight.
        let phase = if sun == Vec3::ZERO {
            0.0
        } else {
            henyey_greenstein(ray.dir.dot(sun), self.phase)
        };
        let direct = self.albedo * rig.sun_color * phase;
        let above = rig.ambient(self.albedo, Vec3::Y, 1.0) * 0.5;
        let below = rig.ambient(self.albedo, Vec3::NEG_Y, 1.0) * 0.5;

        let (mut light, mut depth, mut through) = (Vec3::ZERO, 0.0f32, 1.0f32);
        let mut from = near;
        for k in 0..=steps {
            let to = if k == steps {
                far
            } else {
                (near + (jitter + k as f32) * h).min(far)
            };
            let size = to - from;
            let p = ray.at(from + 0.5 * size);
            from = to;
            if size <= 0.0 {
                continue;
            }
            let grid = self.density.interpolate(p);
            if grid <= 0.0 {
                continue;
            }
            let extinction = detail(p, grid);
            if !(extinction >= 0.0 && extinction.is_finite()) {
                return None;
            }
            if extinction == 0.0 {
                continue;
            }
            depth += extinction * size;
            let behind = exp(-depth);
            let open = self.to_sky.map_or(1.0, |g| exp(-g.sample(p)));
            let source = direct * exp(-self.to_sun.sample(p)) + above * open + below;
            light += source * (through - behind);
            through = behind;
            if through < MIN_TRANSMITTANCE {
                break;
            }
        }
        Some((light, through))
    }
}

/// Henyey-Greenstein phase function per steradian, for a cosine of the scattering angle.
fn henyey_greenstein(cos: f32, g: f32) -> f32 {
    // Mirroring a negative g keeps both terms of the base positive, so it cannot round to zero.
    let (g, cos) = if g < 0.0 { (-g, -cos) } else { (g, cos) };
    let base = (1.0 - g) * (1.0 - g) + 2.0 * g * (1.0 - cos.clamp(-1.0, 1.0));
    (1.0 - g) * (1.0 + g) / (4.0 * std::f32::consts::PI * base * base.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_phase_function_keeps_all_light_and_has_the_mean_cosine_g() {
        for g in [-0.8f32, -0.3, 0.0, 0.5, 0.9] {
            // Midpoint rule over the cosine; the solid angle of a ring is 2 pi d(cos).
            let n = 200_000;
            let (mut total, mut mean) = (0.0f64, 0.0f64);
            for i in 0..n {
                let cos = -1.0 + 2.0 * (i as f32 + 0.5) / n as f32;
                let ring = f64::from(henyey_greenstein(cos, g)) * std::f64::consts::TAU * 2.0
                    / f64::from(n);
                total += ring;
                mean += ring * f64::from(cos);
            }
            assert!((total - 1.0).abs() < 1e-4, "g {g}: {total}");
            assert!((mean - f64::from(g)).abs() < 1e-4, "g {g}: {mean}");
        }
        for g in [-0.999_999_94f32, 0.999_999_94] {
            assert!(henyey_greenstein(1.0, g).is_finite());
            assert!(henyey_greenstein(-1.0, g).is_finite());
        }
    }
}
