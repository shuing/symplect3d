//! Composable Signed Distance Field (SDF) primitives, boolean operations, and sphere tracing.

use glam::Vec3;

use crate::math::Ray;

/// Evaluation of an SDF at a 3D point: signed distance plus material/surface identifier.
#[derive(Debug, Clone, Copy)]
pub struct SdfSample {
    pub dist: f32,
    pub surface_id: u16,
}

impl SdfSample {
    #[inline]
    pub fn new(dist: f32, surface_id: u16) -> Self {
        Self { dist, surface_id }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        if self.dist <= other.dist {
            self
        } else {
            other
        }
    }
}

/// Ray-geometry intersection record shared identically by Beauty and Clay passes.
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub t: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub surface_id: u16,
}

/// Distance to a sphere of radius r centered at origin.
#[inline]
pub fn sd_sphere(p: Vec3, r: f32) -> f32 {
    p.length() - r
}

/// Distance to an axis-aligned box with half-extents b.
#[inline]
pub fn sd_box(p: Vec3, b: Vec3) -> f32 {
    let q = p.abs() - b;
    q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

/// Distance to a vertical cylinder of radius r and half-height h along Y.
#[inline]
pub fn sd_cylinder_y(p: Vec3, r: f32, h: f32) -> f32 {
    let dx = (p.x * p.x + p.z * p.z).sqrt() - r;
    let dy = p.y.abs() - h;
    dx.max(dy).min(0.0) + Vec3::new(dx.max(0.0), dy.max(0.0), 0.0).length()
}

/// Distance to a tapered vertical pole (frustum) from y = 0 to y = height.
/// Near the rims this is a lower bound, so sphere tracing never steps through.
#[inline]
pub fn sd_tapered_cylinder_y(p: Vec3, r_bottom: f32, r_top: f32, height: f32) -> f32 {
    if height <= 0.0 {
        return sd_cylinder_y(p, r_bottom.max(r_top), 0.0);
    }
    let t = (p.y / height).clamp(0.0, 1.0);
    let taper = r_top - r_bottom;
    // The horizontal gap is longer than the perpendicular to a slanted wall.
    let cos_slope = height / (height * height + taper * taper).sqrt();
    let radial = ((p.x * p.x + p.z * p.z).sqrt() - (r_bottom + taper * t)) * cos_slope;
    let vert = (p.y - 0.5 * height).abs() - 0.5 * height;
    radial.max(vert).min(0.0) + Vec3::new(radial.max(0.0), vert.max(0.0), 0.0).length()
}

/// Distance to a capsule (line segment from a to b with radius r).
#[inline]
pub fn sd_capsule(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = (pa.dot(ba) / ba.dot(ba).max(1e-8)).clamp(0.0, 1.0);
    (pa - ba * h).length() - r
}

/// Distance to a horizontal torus in the XZ plane with major radius r_major and tube radius r_minor.
#[inline]
pub fn sd_torus_y(p: Vec3, r_major: f32, r_minor: f32) -> f32 {
    let qx = (p.x * p.x + p.z * p.z).sqrt() - r_major;
    (qx * qx + p.y * p.y).sqrt() - r_minor
}

/// Polynomial smooth minimum for organic blends (snow drifts, rock seams).
#[inline]
pub fn op_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
    if k <= 0.0 || !k.is_finite() {
        return d1.min(d2);
    }
    let h = (0.5 + 0.5 * (d2 - d1) / k).clamp(0.0, 1.0);
    d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h)
}

/// Sphere-traces a scene SDF along ray from t_min to t_max.
pub fn sphere_trace<F>(
    ray: &Ray,
    t_min: f32,
    t_max: f32,
    max_steps: u32,
    epsilon: f32,
    sdf: F,
) -> Option<Hit>
where
    F: Fn(Vec3) -> SdfSample,
{
    if !t_min.is_finite()
        || t_min < 0.0
        || t_max.is_nan()
        || t_max < t_min
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return None;
    }
    let mut t = t_min;
    for _ in 0..max_steps {
        let p = ray.at(t);
        if !p.is_finite() {
            return None;
        }
        let sample = sdf(p);
        let tol = epsilon * (1.0 + 0.015 * t);
        if !sample.dist.is_finite() || !tol.is_finite() {
            return None;
        }
        if sample.dist < tol {
            let normal = estimate_normal(p, tol.max(1e-4), &sdf);
            return Some(Hit {
                t,
                position: p,
                normal,
                surface_id: sample.surface_id,
            });
        }
        t += sample.dist.max(tol * 0.5);
        if t > t_max {
            break;
        }
    }
    None
}

/// Tetrahedral central-difference normal estimation (4 SDF evaluations).
#[inline]
pub fn estimate_normal<F>(p: Vec3, eps: f32, sdf: &F) -> Vec3
where
    F: Fn(Vec3) -> SdfSample,
{
    let k0 = Vec3::new(1.0, -1.0, -1.0);
    let k1 = Vec3::new(-1.0, -1.0, 1.0);
    let k2 = Vec3::new(-1.0, 1.0, -1.0);
    let k3 = Vec3::new(1.0, 1.0, 1.0);
    let n = k0 * sdf(p + k0 * eps).dist
        + k1 * sdf(p + k1 * eps).dist
        + k2 * sdf(p + k2 * eps).dist
        + k3 * sdf(p + k3 * eps).dist;
    let len = n.length();
    if len.is_finite() && len > 1e-8 {
        n / len
    } else {
        Vec3::Y
    }
}

/// Soft shadow visibility factor in [0, 1] using cone-marching against an SDF.
pub fn soft_shadow<F>(
    origin: Vec3,
    dir: Vec3,
    t_min: f32,
    t_max: f32,
    k: f32,
    max_steps: u32,
    sdf: F,
) -> f32
where
    F: Fn(Vec3) -> SdfSample,
{
    let mut res = 1.0f32;
    let mut t = t_min.max(1e-6);
    if t > t_max {
        return res;
    }
    for _ in 0..max_steps {
        let h = sdf(origin + dir * t).dist;
        if !h.is_finite() {
            break;
        }
        if h < 1e-4 {
            return 0.0;
        }
        res = res.min(k * h / t);
        t += h.clamp(0.02, 1.5);
        if t > t_max {
            break;
        }
    }
    res.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use glam::Vec2;

    use super::*;

    #[test]
    fn degenerate_blends_and_invalid_trace_ranges() {
        assert_eq!(op_smooth_union(0.1, 0.1, 0.0), 0.1);
        assert_eq!(op_smooth_union(0.1, -0.2, -1.0), -0.2);
        assert_eq!(sd_tapered_cylinder_y(Vec3::ZERO, 1.0, 0.5, 0.0), 0.0);
        let ray = Ray::new(Vec3::ZERO, Vec3::Z);
        let inside = |_| SdfSample::new(-1.0, 3);
        assert!(sphere_trace(&ray, 3.0, 1.0, 8, 0.001, inside).is_none());
        assert!(sphere_trace(&ray, 0.0, 1.0, 8, 0.0, inside).is_none());
        for d in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            assert!(sphere_trace(&ray, 0.0, 1.0, 8, 0.001, |_| SdfSample::new(d, 3)).is_none());
        }
    }

    #[test]
    fn tapered_cylinder_never_overestimates_the_distance() {
        let to_edge = |q: Vec2, a: Vec2, b: Vec2| {
            let t = (q - a).dot(b - a) / (b - a).length_squared();
            q.distance(a.lerp(b, t.clamp(0.0, 1.0)))
        };
        for (bottom, top, height) in [(2.0, 0.1, 1.0), (0.1, 1.5, 0.8), (0.18, 0.115, 10.2)] {
            let corners = [
                Vec2::ZERO,
                Vec2::new(bottom, 0.0),
                Vec2::new(top, height),
                Vec2::Y * height,
            ];
            for (i, j) in (0..40).flat_map(|i| (0..40).map(move |j| (i, j))) {
                let q = Vec2::new(i as f32 * 0.1, (j as f32 * 0.05 - 0.5) * height);
                let exact = corners
                    .windows(2)
                    .map(|e| to_edge(q, e[0], e[1]))
                    .fold(f32::INFINITY, f32::min);
                let d = sd_tapered_cylinder_y(Vec3::new(q.x, q.y, 0.0), bottom, top, height);
                assert!(d.abs() <= exact + 1e-5, "{q}: {d} exceeds {exact}");
            }
        }
        // Beside the wall the perpendicular distance is exact.
        let d = sd_tapered_cylinder_y(Vec3::new(1.0, 0.5, 0.0), 1.0, 0.0, 1.0);
        assert!((d - 0.5 * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn sphere_trace_hits_unit_sphere() {
        let ray = Ray::new(Vec3::new(0.0, 0.0, -4.0), Vec3::Z);
        let hit = sphere_trace(&ray, 0.0, 20.0, 96, 1e-4, |p| {
            SdfSample::new(sd_sphere(p, 1.0), 7)
        });
        let hit = hit.expect("should hit sphere");
        assert_eq!(hit.surface_id, 7);
        assert!((hit.t - 3.0).abs() < 1e-2);
        assert!((hit.normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-2);
    }
}
