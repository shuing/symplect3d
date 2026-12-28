//! Bounding volume hierarchy over boxes, and a watertight ray and triangle test.
//!
//! The tree knows only boxes. A closure tests the primitive inside, so one type serves the
//! triangles of a mesh, the instances of a mesh and SDF objects: run
//! [crate::sdf::sphere_trace] in the closure.
//!
//! ```
//! use symplect3d::bvh::{ray_triangle, Aabb, Bvh};
//! use symplect3d::glam::Vec3;
//! use symplect3d::math::Ray;
//!
//! let triangles = [[Vec3::ZERO, Vec3::X, Vec3::Y], [Vec3::Z, Vec3::X, Vec3::Y]];
//! let boxes = triangles.map(|[a, b, c]| Aabb::new(a.min(b).min(c), a.max(b).max(c)));
//! let tree = Bvh::new(&boxes)?;
//! let ray = Ray::new(Vec3::new(0.2, 0.2, 5.0), Vec3::NEG_Z);
//! let test = |i: u32, t_max: f32| {
//!     let [a, b, c] = triangles[i as usize];
//!     ray_triangle(&ray, t_max, a, b, c).map(|hit| hit.0)
//! };
//! assert_eq!(tree.closest(&ray, 100.0, test).map(|hit| hit.1), Some(1));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::io::{self, ErrorKind};

use glam::Vec3;

pub use crate::math::Aabb;
use crate::math::Ray;

/// Node indices are `u32` and a tree has fewer than two nodes per box.
const MAX_BOXES: usize = 1 << 31;
const LEAF: usize = 4;
const BINS: usize = 16;
/// Below this depth splits follow the surface area heuristic. From here on they halve the
/// list, which ends within 31 more levels, so no tree is deeper than [STACK].
const SAH_DEPTH: usize = 32;
const STACK: usize = 64;
/// Widening of a box per metre of its distance from the ray origin. It covers the rounding
/// of the box test and of [ray_triangle], so that a box is not missed by less than that.
const PAD: f32 = 16.0 * f32::EPSILON;

#[derive(Debug, Clone, Copy)]
struct Node {
    min: Vec3,
    /// Leaf: first slot in `order`. Inner node: right child. The left child follows the node.
    link: u32,
    max: Vec3,
    /// Zero for an inner node.
    count: u32,
}

/// A binary tree of boxes. It holds box indices, not the primitives.
///
/// Building and queries run on the calling thread and give the same bits everywhere.
#[derive(Debug, Clone)]
pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<u32>,
}

impl Bvh {
    /// Builds the tree. Boxes must be finite with `min <= max`, and there may be at most
    /// 2147483648 of them, otherwise the error is [ErrorKind::InvalidInput]. An empty list
    /// gives a tree without hits.
    pub fn new(boxes: &[Aabb]) -> io::Result<Self> {
        check_count(boxes.len())?;
        let valid = |b: &Aabb| b.min.is_finite() && b.max.is_finite() && b.min.cmple(b.max).all();
        if !boxes.iter().all(valid) {
            return Err(invalid("BVH boxes must be finite with min <= max"));
        }
        let mut tree = Self {
            nodes: Vec::with_capacity(boxes.len() / 2),
            order: (0..boxes.len() as u32).collect(),
        };
        if !boxes.is_empty() {
            split(&mut tree.nodes, boxes, &mut tree.order, 0, 0);
        }
        Ok(tree)
    }

    /// The nearest hit with `0 <= t < t_max`, as distance and box index. Equal distances
    /// resolve to the lower index.
    ///
    /// `test(index, limit)` returns the distance along the ray to the primitive of that
    /// box, or `None`. It may skip anything at `limit` or beyond, and `limit` still admits
    /// a tie with the best hit so far. Other returned values outside the range are
    /// ignored. It must not depend on `limit` otherwise, and it must not report a hit
    /// where the ray misses the box by more than rounding. A ray that is not finite or has
    /// no direction hits nothing. The direction does not need unit length.
    pub fn closest(
        &self,
        ray: &Ray,
        t_max: f32,
        mut test: impl FnMut(u32, f32) -> Option<f32>,
    ) -> Option<(f32, u32)> {
        let mut best: Option<(f32, u32)> = None;
        let mut limit = t_max;
        self.walk(ray, t_max, |index| {
            if let Some(t) = test(index, limit) {
                let better = best.is_none_or(|(b, i)| t < b || (t == b && index < i));
                if t >= 0.0 && t < t_max && better {
                    best = Some((t, index));
                    limit = above(t).min(t_max);
                }
            }
            Some(limit)
        });
        best
    }

    /// True as soon as `test(index, t_max)` returns true for a box that the ray enters
    /// before `t_max`. For shadows and visibility.
    pub fn any(&self, ray: &Ray, t_max: f32, mut test: impl FnMut(u32, f32) -> bool) -> bool {
        let mut found = false;
        self.walk(ray, t_max, |index| {
            found = test(index, t_max);
            (!found).then_some(t_max)
        });
        found
    }

    /// Visits the indices of all leaves that the ray enters, near ones first. `visit`
    /// returns the distance up to which boxes still matter, or `None` to stop.
    #[inline]
    fn walk(&self, ray: &Ray, t_max: f32, mut visit: impl FnMut(u32) -> Option<f32>) {
        if self.nodes.is_empty() || !ray.is_finite() || ray.dir == Vec3::ZERO || t_max.is_nan() {
            return;
        }
        let slab = Slab {
            origin: ray.origin,
            inverse: ray.dir.recip(),
        };
        let mut limit = t_max;
        let Some(mut near) = slab.enter(&self.nodes[0], limit) else {
            return;
        };
        let mut stack = [(0_u32, 0.0_f32); STACK];
        let (mut depth, mut at) = (0, 0_u32);
        loop {
            if near <= limit {
                let node = &self.nodes[at as usize];
                if node.count > 0 {
                    let slots = node.link as usize..node.link as usize + node.count as usize;
                    for &index in &self.order[slots] {
                        let Some(next) = visit(index) else {
                            return;
                        };
                        limit = next;
                    }
                } else {
                    let (l, r) = (at + 1, node.link);
                    let a = slab.enter(&self.nodes[l as usize], limit);
                    let b = slab.enter(&self.nodes[r as usize], limit);
                    match (a, b) {
                        (Some(a), Some(b)) => {
                            let (first, second) = if a <= b {
                                ((l, a), (r, b))
                            } else {
                                ((r, b), (l, a))
                            };
                            stack[depth] = second;
                            depth += 1;
                            (at, near) = first;
                            continue;
                        }
                        (Some(a), None) => {
                            (at, near) = (l, a);
                            continue;
                        }
                        (None, Some(b)) => {
                            (at, near) = (r, b);
                            continue;
                        }
                        (None, None) => {}
                    }
                }
            }
            if depth == 0 {
                return;
            }
            depth -= 1;
            (at, near) = stack[depth];
        }
    }
}

struct Slab {
    origin: Vec3,
    inverse: Vec3,
}

impl Slab {
    /// Distance at which the ray enters the widened box, if it does so before `limit`.
    #[inline]
    fn enter(&self, node: &Node, limit: f32) -> Option<f32> {
        let (low, high) = (node.min - self.origin, node.max - self.origin);
        let mut reach = 0.0_f32;
        for v in [low.x, low.y, low.z, high.x, high.y, high.z] {
            if v.abs() > reach {
                reach = v.abs();
            }
        }
        let pad = reach * PAD;
        let (mut near, mut far) = (0.0_f32, f32::INFINITY);
        for axis in 0..3 {
            let inverse = self.inverse[axis];
            let (mut first, mut last) = (low[axis] - pad, high[axis] + pad);
            if inverse < 0.0 {
                std::mem::swap(&mut first, &mut last);
            }
            // A ray in the plane of a face gives 0 * inf = NaN. Both comparisons then fail
            // and leave the range open.
            let (first, last) = (first * inverse, last * inverse);
            if first > near {
                near = first;
            }
            if last < far {
                far = last;
            }
        }
        let near = near * (1.0 - PAD);
        (near <= far * (1.0 + PAD) && near <= limit).then_some(near)
    }
}

/// The next larger `f32` of a number that is zero or positive.
fn above(t: f32) -> f32 {
    if t == 0.0 {
        f32::from_bits(1)
    } else {
        f32::from_bits(t.to_bits() + 1)
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

fn check_count(boxes: usize) -> io::Result<()> {
    if boxes <= MAX_BOXES {
        Ok(())
    } else {
        Err(invalid("a BVH takes at most 2147483648 boxes"))
    }
}

/// Bounds of boxes or centres. Areas are `f64`, so that those of any finite boxes stay finite.
#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };

    fn grow(&mut self, min: Vec3, max: Vec3) {
        for axis in 0..3 {
            if min[axis] < self.min[axis] {
                self.min[axis] = min[axis];
            }
            if max[axis] > self.max[axis] {
                self.max[axis] = max[axis];
            }
        }
    }

    /// Half the surface area, or 0 without content.
    fn area(&self) -> f64 {
        if self.min.x > self.max.x {
            return 0.0;
        }
        let d = self.max.as_dvec3() - self.min.as_dvec3();
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}

/// Twice the centre would overflow for the largest boxes.
fn centre(b: &Aabb, axis: usize) -> f32 {
    b.min[axis] * 0.5 + b.max[axis] * 0.5
}

fn split(nodes: &mut Vec<Node>, boxes: &[Aabb], order: &mut [u32], base: usize, depth: usize) {
    let (mut all, mut centres) = (Bounds::EMPTY, Bounds::EMPTY);
    for &i in order.iter() {
        let b = &boxes[i as usize];
        all.grow(b.min, b.max);
        let c = Vec3::new(centre(b, 0), centre(b, 1), centre(b, 2));
        centres.grow(c, c);
    }
    let at = nodes.len();
    let leaf = order.len() <= LEAF;
    nodes.push(Node {
        min: all.min,
        link: base as u32,
        max: all.max,
        count: if leaf { order.len() as u32 } else { 0 },
    });
    if leaf {
        return;
    }
    let cut = (depth < SAH_DEPTH)
        .then(|| cheapest(boxes, order, &centres))
        .flatten();
    let mid = match cut {
        Some((axis, scale, bin)) => {
            let mut mid = 0;
            for i in 0..order.len() {
                let c = centre(&boxes[order[i] as usize], axis);
                if bin_of(c, centres.min[axis], scale) <= bin {
                    order.swap(i, mid);
                    mid += 1;
                }
            }
            mid
        }
        None => {
            let size = centres.max.as_dvec3() - centres.min.as_dvec3();
            let axis = if size.x >= size.y && size.x >= size.z {
                0
            } else if size.y >= size.z {
                1
            } else {
                2
            };
            let key = |i: u32| centre(&boxes[i as usize], axis);
            let mid = order.len() / 2;
            order.select_nth_unstable_by(mid, |a, b| key(*a).total_cmp(&key(*b)).then(a.cmp(b)));
            mid
        }
    };
    let (low, high) = order.split_at_mut(mid);
    split(nodes, boxes, low, base, depth + 1);
    nodes[at].link = nodes.len() as u32;
    split(nodes, boxes, high, base + mid, depth + 1);
}

#[inline]
fn bin_of(c: f32, low: f32, scale: f64) -> usize {
    (((f64::from(c) - f64::from(low)) * scale) as usize).min(BINS - 1)
}

/// Axis, bin scale and last bin of the left side with the smallest sum of area times count.
/// The lower axis and bin win a tie. `None` if all centres coincide.
fn cheapest(boxes: &[Aabb], order: &[u32], centres: &Bounds) -> Option<(usize, f64, usize)> {
    let mut best: Option<(f64, (usize, f64, usize))> = None;
    for axis in 0..3 {
        let extent = f64::from(centres.max[axis]) - f64::from(centres.min[axis]);
        if extent <= 0.0 {
            continue;
        }
        let scale = BINS as f64 / extent;
        let mut bins = [(Bounds::EMPTY, 0_usize); BINS];
        for &i in order {
            let b = &boxes[i as usize];
            let bin = &mut bins[bin_of(centre(b, axis), centres.min[axis], scale)];
            bin.0.grow(b.min, b.max);
            bin.1 += 1;
        }
        let mut right = [0.0_f64; BINS];
        let (mut bounds, mut count) = (Bounds::EMPTY, 0);
        for i in (1..BINS).rev() {
            bounds.grow(bins[i].0.min, bins[i].0.max);
            count += bins[i].1;
            right[i] = bounds.area() * count as f64;
        }
        let (mut bounds, mut count) = (Bounds::EMPTY, 0);
        for i in 0..BINS - 1 {
            bounds.grow(bins[i].0.min, bins[i].0.max);
            count += bins[i].1;
            if count == 0 || count == order.len() {
                continue;
            }
            let cost = bounds.area() * count as f64 + right[i + 1];
            if best.is_none_or(|(c, _)| cost < c) {
                best = Some((cost, (axis, scale, i)));
            }
        }
    }
    best.map(|(_, cut)| cut)
}

/// Ray and triangle test without gaps at shared edges and vertices (Woop, Benthin and Wald,
/// "Watertight Ray/Triangle Intersection", 2013). Returns the distance `t` and the weights
/// `u` of `b` and `v` of `c`, so the point is `a * (1 - u - v) + b * u + c * v`.
///
/// Both sides are hit, with `0 < t < t_max`. A ray from inside a closed mesh cannot leave
/// it between two triangles, as long as both are given the same bits for the shared
/// corners, in any order.
///
/// - A ray parallel to the plane or inside it misses.
/// - An origin exactly on the triangle misses. Rounding can still report a tiny `t` for an
///   origin near it, so move secondary rays off the surface.
/// - A triangle with two equal corners is never hit. Three different corners on one line
///   have no area either, but rounding can let a ray through that line hit them.
///
/// The direction does not need unit length and `t` is in multiples of it. Inputs that are
/// not finite miss. Keep coordinates relative to the origin below about 1e18 in size.
pub fn ray_triangle(ray: &Ray, t_max: f32, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let d = ray.dir;
    let size = d.abs();
    let kz = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.y >= size.z {
        1
    } else {
        2
    };
    let (kx, ky) = ((kz + 1) % 3, (kz + 2) % 3);
    if d[kz] == 0.0 {
        return None;
    }
    // Shear and scale the ray onto the z axis. Both triangles at an edge compute the same
    // bits for its corners.
    let (sx, sy) = (d[kx] / d[kz], d[ky] / d[kz]);
    let [a, b, c] = [a - ray.origin, b - ray.origin, c - ray.origin];
    let (ax, ay) = (a[kx] - sx * a[kz], a[ky] - sy * a[kz]);
    let (bx, by) = (b[kx] - sx * b[kz], b[ky] - sy * b[kz]);
    let (cx, cy) = (c[kx] - sx * c[kz], c[ky] - sy * c[kz]);
    // Signed areas opposite a, b and c.
    let (mut u, mut v, mut w) = (
        f64::from(cx * by - cy * bx),
        f64::from(ax * cy - ay * cx),
        f64::from(bx * ay - by * ax),
    );
    // Rounding keeps the sign of a difference of products but can round it to zero. Products
    // of `f32` are exact in `f64`.
    if u == 0.0 || v == 0.0 || w == 0.0 {
        let edge = |p: f32, q: f32, r: f32, s: f32| {
            f64::from(p) * f64::from(q) - f64::from(r) * f64::from(s)
        };
        u = edge(cx, by, cy, bx);
        v = edge(ax, cy, ay, cx);
        w = edge(bx, ay, by, ax);
    }
    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 {
        return None;
    }
    let along = u * f64::from(a[kz]) + v * f64::from(b[kz]) + w * f64::from(c[kz]);
    let t = (along / (det * f64::from(d[kz]))) as f32;
    (t > 0.0 && t < t_max).then_some((t, (v / det) as f32, (w / det) as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn depth(tree: &Bvh, at: usize) -> usize {
        let node = &tree.nodes[at];
        if node.count > 0 {
            1
        } else {
            1 + depth(tree, at + 1).max(depth(tree, node.link as usize))
        }
    }

    #[test]
    fn the_box_count_is_limited_to_what_node_indices_hold() {
        assert!(check_count(MAX_BOXES).is_ok());
        let error = check_count(MAX_BOXES + 1).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(check_count(usize::MAX).is_err());
    }

    #[test]
    fn hostile_distributions_stay_within_the_stack() {
        let cube = |x: f32| Aabb::new(Vec3::splat(x), Vec3::splat(x + 1.0));
        // Equal boxes leave nothing to separate. Points at powers of two on the three axes
        // make the area heuristic peel off only a few boxes per level.
        let equal = vec![cube(0.0); 10_000];
        let powers: Vec<_> = (0..3)
            .flat_map(|axis| {
                (-126..127).map(move |e: i32| {
                    let mut p = Vec3::ZERO;
                    p[axis] = f32::from_bits(((e + 127) as u32) << 23);
                    Aabb::new(p, p)
                })
            })
            .collect();
        for boxes in [equal, powers] {
            let tree = Bvh::new(&boxes).unwrap();
            assert!(depth(&tree, 0) <= STACK, "{}", depth(&tree, 0));
            let mut seen = vec![false; boxes.len()];
            tree.order.iter().for_each(|&i| seen[i as usize] = true);
            assert!(seen.iter().all(|&s| s));
        }
    }
}
