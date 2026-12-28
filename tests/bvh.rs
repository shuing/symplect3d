use std::time::Instant;

use symplect3d::bvh::{ray_triangle, Aabb, Bvh};
use symplect3d::glam::Vec3;
use symplect3d::math::Ray;

struct Random(u64);

impl Random {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1_u64 << 24) as f32
    }

    fn point(&mut self, half: f32) -> Vec3 {
        Vec3::new(self.unit(), self.unit(), self.unit()) * (2.0 * half) - half
    }
}

/// Distance at which the ray enters a box, 0 from inside.
fn entry(ray: &Ray, b: &Aabb, t_max: f32) -> Option<f32> {
    b.intersect(ray, 0.0, t_max)
        .map(|hit| hit.0)
        .filter(|&t| t < t_max)
}

/// The nearest hit by testing everything, ties to the lower index.
fn brute(count: usize, t_max: f32, test: impl Fn(u32) -> Option<f32>) -> Option<(f32, u32)> {
    let mut best: Option<(f32, u32)> = None;
    for i in 0..count as u32 {
        if let Some(t) = test(i) {
            if t >= 0.0 && t < t_max && best.is_none_or(|b| t < b.0) {
                best = Some((t, i));
            }
        }
    }
    best
}

fn bits(hit: Option<(f32, u32)>) -> Option<(u32, u32)> {
    hit.map(|(t, i)| (t.to_bits(), i))
}

/// Boxes on a lattice of quarter units, so that faces, edges and distances coincide often.
/// Every fifth box is flat in one direction.
fn lattice_boxes(random: &mut Random, count: usize) -> Vec<Aabb> {
    let mut boxes: Vec<_> = (0..count)
        .map(|i| {
            let snap = |v: Vec3| (v * 4.0).round() * 0.25;
            let min = snap(random.point(8.0));
            let mut size = snap(random.point(0.5).abs());
            if i % 5 == 0 {
                size[i % 3] = 0.0;
            }
            Aabb::new(min, min + size)
        })
        .collect();
    // Copies of earlier boxes tie at every distance.
    for i in (3..count).step_by(3) {
        boxes[i] = boxes[(random.unit() * i as f32) as usize];
    }
    boxes
}

/// Random rays, plus rays along the axes and origins on faces and inside boxes.
fn rays(random: &mut Random, boxes: &[Aabb], count: usize) -> Vec<Ray> {
    (0..count)
        .map(|i| {
            let b = boxes[(random.unit() * boxes.len() as f32) as usize];
            let inside = b.min.lerp(b.max, random.unit());
            let origin = match i % 4 {
                0 => random.point(12.0),
                1 => inside,
                2 => Vec3::new(b.min.x, inside.y, inside.z),
                _ => (random.point(12.0) * 4.0).round() * 0.25,
            };
            let mut dir = random.point(1.0);
            if i % 3 == 0 {
                dir = Vec3::ZERO;
                dir[i % 9 / 3] = if i % 2 == 0 { 1.0 } else { -1.0 };
            } else if i % 7 == 0 {
                dir[i % 3] = if i % 2 == 0 { 0.0 } else { -0.0 };
            }
            Ray::new(origin, dir)
        })
        .collect()
}

#[test]
fn closest_and_any_match_a_loop_over_random_boxes() {
    let mut random = Random(1);
    for count in [1, 4, 5, 37, 600] {
        let boxes = lattice_boxes(&mut random, count);
        let tree = Bvh::new(&boxes).unwrap();
        let (mut hits, mut ties) = (0, 0);
        for (i, ray) in rays(&mut random, &boxes, 1500).iter().enumerate() {
            let t_max = if i % 2 == 0 { 100.0 } else { 3.0 };
            let test = |p: u32, _| entry(ray, &boxes[p as usize], t_max);
            let expected = brute(count, t_max, |p| entry(ray, &boxes[p as usize], t_max));
            let found = tree.closest(ray, t_max, test);
            assert_eq!(
                bits(found),
                bits(expected),
                "{count} boxes, ray {i} {ray:?}"
            );
            let shadow = tree.any(ray, t_max, |p, limit| {
                entry(ray, &boxes[p as usize], limit).is_some()
            });
            assert_eq!(shadow, expected.is_some());
            hits += u32::from(expected.is_some());
            if let Some((t, first)) = expected {
                ties += u32::from((first + 1..count as u32).any(|p| test(p, t_max) == Some(t)));
            }
        }
        if count == 600 {
            assert!(hits > 500 && ties > 100, "{hits} hits, {ties} ties");
        }
    }
}

fn triangle_soup(random: &mut Random, count: usize) -> Vec<[Vec3; 3]> {
    (0..count)
        .map(|_| {
            let a = random.point(5.0);
            [a, a + random.point(0.6), a + random.point(0.6)]
        })
        .collect()
}

fn boxes_of(triangles: &[[Vec3; 3]]) -> Vec<Aabb> {
    triangles
        .iter()
        .map(|[a, b, c]| Aabb::new(a.min(*b).min(*c), a.max(*b).max(*c)))
        .collect()
}

#[test]
fn closest_matches_a_loop_over_random_and_axis_aligned_triangles() {
    let mut random = Random(2);
    let mut triangles = triangle_soup(&mut random, 500);
    // Flat boxes: triangles in planes of the axes, far from the origin of the rays.
    for i in 0..300 {
        let a = (random.point(5.0) * 4.0).round() * 0.25;
        let (mut e, mut f) = (Vec3::ZERO, Vec3::ZERO);
        e[i % 3] = 0.5;
        f[(i + 1) % 3] = 0.5;
        triangles.push([a, a + e, a + f]);
    }
    let boxes = boxes_of(&triangles);
    let tree = Bvh::new(&boxes).unwrap();
    let mut hits = 0;
    for (i, ray) in rays(&mut random, &boxes, 4000).iter().enumerate() {
        let test = |p: u32, limit| {
            let [a, b, c] = triangles[p as usize];
            ray_triangle(ray, limit, a, b, c).map(|hit| hit.0)
        };
        let expected = brute(triangles.len(), 50.0, |p| test(p, 50.0));
        assert_eq!(
            bits(tree.closest(ray, 50.0, test)),
            bits(expected),
            "ray {i} {ray:?}"
        );
        assert_eq!(
            tree.any(ray, 50.0, |p, t| test(p, t).is_some()),
            expected.is_some()
        );
        hits += u32::from(expected.is_some());
    }
    assert!(hits > 500, "{hits}");
}

#[test]
fn equal_distances_go_to_the_lower_index_in_any_input_order() {
    // Twelve copies of each of nine squares, in three planes of equal distance.
    let boxes: Vec<_> = (0..108)
        .map(|i| {
            let k = i * 41 % 108;
            let min = Vec3::new((k % 3) as f32, (k / 3 % 3) as f32, 0.0);
            Aabb::new(min, min + Vec3::new(1.0, 1.0, 0.0))
        })
        .collect();
    let reversed: Vec<_> = boxes.iter().rev().copied().collect();
    for boxes in [boxes, reversed] {
        let tree = Bvh::new(&boxes).unwrap();
        // Through the middle of a square, a shared edge and a corner shared by four.
        for target in [
            Vec3::new(0.5, 1.5, 0.0),
            Vec3::new(1.0, 0.5, 0.0),
            Vec3::new(2.0, 2.0, 0.0),
        ] {
            let ray = Ray::new(target + Vec3::Z * 3.0, Vec3::NEG_Z);
            let covers = |b: &Aabb| b.min.cmple(target).all() && b.max.cmpge(target).all();
            let lowest = boxes.iter().position(covers).unwrap() as u32;
            let hit = tree.closest(&ray, 10.0, |p, limit| {
                entry(&ray, &boxes[p as usize], limit)
            });
            assert_eq!(hit, Some((3.0, lowest)), "{target}");
        }
    }
}

#[test]
fn closest_ignores_values_outside_the_range_and_accepts_distance_zero() {
    let boxes = vec![Aabb::new(Vec3::splat(-1.0), Vec3::ONE); 40];
    let tree = Bvh::new(&boxes).unwrap();
    let ray = Ray::new(Vec3::ZERO, Vec3::X);
    for bad in [-1.0, f32::NAN, 5.0, f32::INFINITY] {
        assert_eq!(tree.closest(&ray, 5.0, |_, _| Some(bad)), None, "{bad}");
    }
    assert_eq!(tree.closest(&ray, 5.0, |_, _| Some(0.0)), Some((0.0, 0)));
    assert_eq!(
        tree.closest(&ray, 5.0, |i, _| Some(if i == 7 { -0.0 } else { 1.0 })),
        Some((-0.0, 7))
    );
}

#[test]
fn invalid_boxes_rays_and_empty_trees() {
    let good = Aabb::new(Vec3::ZERO, Vec3::ONE);
    for bad in [
        Aabb::new(Vec3::ONE, Vec3::ZERO),
        Aabb::new(Vec3::NAN, Vec3::ONE),
        Aabb::new(Vec3::ZERO, Vec3::splat(f32::INFINITY)),
        Aabb::new(Vec3::new(0.0, 2.0, 0.0), Vec3::ONE),
    ] {
        let error = Bvh::new(&[good, bad]).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{bad:?}");
    }
    let ray = Ray::new(Vec3::new(0.5, 0.5, 3.0), Vec3::NEG_Z);
    let empty = Bvh::new(&[]).unwrap();
    assert_eq!(empty.closest(&ray, 10.0, |_, _| Some(1.0)), None);
    assert!(!empty.any(&ray, 10.0, |_, _| true));
    let tree = Bvh::new(&[good]).unwrap();
    assert!(tree.any(&ray, 10.0, |_, _| true));
    for (ray, t_max) in [
        (
            Ray {
                origin: Vec3::NAN,
                dir: Vec3::X,
            },
            10.0,
        ),
        (
            Ray {
                origin: Vec3::ZERO,
                dir: Vec3::ZERO,
            },
            10.0,
        ),
        (
            Ray {
                origin: Vec3::ZERO,
                dir: Vec3::splat(f32::INFINITY),
            },
            10.0,
        ),
        (ray, f32::NAN),
        (ray, -1.0),
    ] {
        assert!(!tree.any(&ray, t_max, |_, _| true), "{ray:?} {t_max}");
    }
}

/// Far origins, huge and tiny boxes and boxes without thickness. A test that accepts every
/// box the exact ray crosses must see it.
#[test]
fn boxes_are_not_lost_to_rounding() {
    let mut random = Random(3);
    for scale in [1e-3_f32, 1.0, 1e3, 1e20, 1e37] {
        for i in 0..3000 {
            let target = random.point(scale);
            let mut size = random.point(scale * 1e-3).abs();
            size[i % 3] = 0.0;
            let flat = Aabb::new(target - size, target + size);
            let origin = if i % 2 == 0 {
                random.point(scale)
            } else {
                // In the plane of the flat box.
                let mut o = random.point(scale);
                o[i % 3] = target[i % 3];
                o
            };
            let dir = (target - origin).normalize_or(Vec3::X);
            if !dir.is_finite() || dir == Vec3::ZERO {
                continue;
            }
            // Aimed at the middle of the box, so only rounding can lose it.
            let ray = Ray {
                origin,
                dir: target - origin,
            };
            let tree = Bvh::new(&[flat]).unwrap();
            assert!(
                tree.any(&ray, 2.0, |_, _| true),
                "scale {scale}: {origin} to {target}"
            );
        }
    }
}

/// A sphere of `20 * 4^levels` triangles with shared vertices, bumped into a rock if `rough`.
fn ball(levels: u32, centre: Vec3, radius: f32, rough: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let g = (1.0 + 5.0_f32.sqrt()) / 2.0;
    let mut points: Vec<Vec3> = [
        (-1.0, g, 0.0),
        (1.0, g, 0.0),
        (-1.0, -g, 0.0),
        (1.0, -g, 0.0),
        (0.0, -1.0, g),
        (0.0, 1.0, g),
        (0.0, -1.0, -g),
        (0.0, 1.0, -g),
        (g, 0.0, -1.0),
        (g, 0.0, 1.0),
        (-g, 0.0, -1.0),
        (-g, 0.0, 1.0),
    ]
    .map(|(x, y, z)| Vec3::new(x, y, z).normalize())
    .to_vec();
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..levels {
        let mut middles = std::collections::HashMap::new();
        let mut middle = |a: u32, b: u32, points: &mut Vec<Vec3>| {
            *middles.entry((a.min(b), a.max(b))).or_insert_with(|| {
                points.push((points[a as usize] + points[b as usize]).normalize());
                points.len() as u32 - 1
            })
        };
        faces = faces
            .iter()
            .flat_map(|&[a, b, c]| {
                let ab = middle(a, b, &mut points);
                let bc = middle(b, c, &mut points);
                let ca = middle(c, a, &mut points);
                [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
            })
            .collect();
    }
    let mut random = Random(5);
    for p in &mut points {
        *p = centre + *p * radius * (1.0 + rough * (random.unit() - 0.5));
    }
    (points, faces)
}

/// Closed meshes from 1 mm to 1 km, near and far from the origin.
const BALLS: [(f32, [f32; 3], f32); 6] = [
    (1e-3, [0.0, 0.0, 0.0], 0.0),
    (0.03, [0.7, -0.2, 0.4], 0.5),
    (1.0, [0.0, 0.0, 0.0], 0.0),
    (2.5, [13.0, 4.0, -9.0], 0.6),
    (60.0, [-500.0, 20.0, 300.0], 0.3),
    (1000.0, [100.0, -50.0, 20.0], 0.4),
];

/// Aims `count` rays at the vertices and shared edges of each mesh, from its inside and
/// from outside toward its centre. Returns how many met no surface before the centre or,
/// from inside, none at all.
fn leaks(count: usize, levels: u32) -> (usize, usize) {
    let mut random = Random(9);
    let (mut rays, mut lost) = (0, 0);
    for (radius, centre, rough) in BALLS {
        let centre = Vec3::from(centre);
        let (points, faces) = ball(levels, centre, radius, rough);
        let triangles: Vec<_> = faces
            .iter()
            .map(|f| f.map(|i| points[i as usize]))
            .collect();
        let tree = Bvh::new(&boxes_of(&triangles)).unwrap();
        for i in 0..count {
            let face = faces[(random.unit() * faces.len() as f32) as usize];
            let [a, b] = [face[i % 3], face[(i + 1) % 3]].map(|v| points[v as usize]);
            let target = match i % 4 {
                0 => a,
                1 => a.lerp(b, 0.5),
                _ => a.lerp(b, random.unit()),
            };
            let from_inside = i % 2 == 0;
            let origin = if from_inside {
                centre + random.point(radius * 0.2)
            } else {
                centre + (target - centre) * (2.0 + 6.0 * random.unit())
            };
            let toward = if from_inside { target } else { centre };
            // From outside the ray passes the target on its way to the centre.
            let through = if from_inside {
                toward - origin
            } else {
                target - origin
            };
            let ray = Ray::new(origin, through);
            let hit = tree.closest(&ray, f32::INFINITY, |p, limit| {
                let [a, b, c] = triangles[p as usize];
                ray_triangle(&ray, limit, a, b, c).map(|hit| hit.0)
            });
            rays += 1;
            // A hit on the far side from outside means a leak through the near side.
            let limit = if from_inside {
                f32::INFINITY
            } else {
                origin.distance(centre)
            };
            lost += usize::from(!hit.is_some_and(|h| h.0 < limit));
        }
    }
    (rays, lost)
}

#[test]
fn no_ray_slips_through_shared_edges_or_vertices() {
    assert_eq!(leaks(4000, 3), (24_000, 0));
}

#[test]
#[ignore = "slow: cargo test --release --test bvh -- --ignored --nocapture"]
fn no_ray_slips_through_in_millions() {
    for levels in [2, 4, 6] {
        let (rays, lost) = leaks(200_000, levels);
        println!("level {levels}: {rays} rays, {lost} lost");
        assert_eq!(lost, 0);
    }
}

#[test]
fn an_edge_that_single_precision_cannot_see_still_has_one_side() {
    let (up, twice) = (1.0 + f32::EPSILON, 1.0 + 2.0 * f32::EPSILON);
    // The edge from b to c passes the ray at a distance of 1e-7. Both products of its edge
    // function round to 1 + 2^-22, and their exact difference is 2^-46.
    let b = Vec3::new(-up, -twice, -2.0);
    let c = Vec3::new(1.0, up, -2.0);
    let ray = Ray::new(Vec3::ZERO, Vec3::NEG_Z);
    let below = Vec3::new(1.0, -1.0, -2.0);
    let above = Vec3::new(-1.0, 1.0, -2.0);
    let hit = |a, b, c| ray_triangle(&ray, 10.0, a, b, c).is_some();
    let (first, second) = (hit(below, b, c), hit(above, c, b));
    assert!(first != second, "one side: {first} {second}");
}

#[test]
fn triangle_distances_weights_and_both_sides() {
    let (a, b, c) = (
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(4.0, 0.0, 1.0),
        Vec3::new(0.0, 2.0, 1.0),
    );
    for (z, dz) in [(5.0, -1.0), (-3.0, 1.0)] {
        // The direction has length 2, so t is half the distance.
        let ray = Ray {
            origin: Vec3::new(1.0, 0.5, z),
            dir: Vec3::new(0.0, 0.0, 2.0 * dz),
        };
        let (t, u, v) = ray_triangle(&ray, 10.0, a, b, c).unwrap();
        assert_eq!((t, u, v), (2.0, 0.25, 0.25));
        assert_eq!(a * (1.0 - u - v) + b * u + c * v, ray.at(t));
        assert!(
            ray_triangle(&ray, 2.0, a, b, c).is_none(),
            "t_max is excluded"
        );
        assert!(ray_triangle(&ray, 2.1, c, b, a).is_some(), "other winding");
    }
    // Oblique, checked against the plane equation in double precision.
    let mut random = Random(4);
    let mut hits = 0;
    for _ in 0..20_000 {
        let p = [(); 3].map(|_| random.point(3.0));
        let ray = Ray::new(random.point(6.0), random.point(1.0));
        let Some((t, u, v)) = ray_triangle(&ray, 100.0, p[0], p[1], p[2]) else {
            continue;
        };
        let [a, b, c] = p.map(|p| p.as_dvec3());
        let normal = (b - a).cross(c - a).normalize();
        let steep = ray.dir.as_dvec3().dot(normal);
        if steep.abs() < 0.1 || (b - a).cross(c - a).length() < 0.5 {
            continue;
        }
        hits += 1;
        let exact = (a - ray.origin.as_dvec3()).dot(normal) / steep;
        assert!((f64::from(t) - exact).abs() < 1e-4, "{t} {exact}");
        let at = a * f64::from(1.0 - u - v) + b * f64::from(u) + c * f64::from(v);
        assert!(at.distance(ray.at(t).as_dvec3()) < 1e-4);
    }
    assert!(hits > 100, "{hits}");
}

#[test]
fn degenerate_parallel_and_surface_rays_miss() {
    let (a, b, c) = (Vec3::ZERO, Vec3::X, Vec3::Y);
    let hit =
        |origin, dir, p: [Vec3; 3]| ray_triangle(&Ray { origin, dir }, 10.0, p[0], p[1], p[2]);
    let above = Vec3::new(0.25, 0.25, 1.0);
    assert!(hit(above, Vec3::NEG_Z, [a, b, c]).is_some());
    // Behind the origin, origin on the surface, parallel above it and inside its plane.
    assert!(hit(above, Vec3::Z, [a, b, c]).is_none());
    assert!(hit(Vec3::new(0.25, 0.25, 0.0), Vec3::NEG_Z, [a, b, c]).is_none());
    assert!(hit(above, Vec3::X, [a, b, c]).is_none());
    assert!(hit(Vec3::new(-1.0, 0.25, 0.0), Vec3::X, [a, b, c]).is_none());
    // No area: equal corners at any angle, and corners on a line along an axis.
    let mut random = Random(6);
    for _ in 0..3000 {
        let (p, q) = (random.point(3.0), random.point(3.0));
        let origin = random.point(5.0);
        let aim = p.lerp(q, random.unit()) - origin;
        for corners in [[p, p, q], [p, q, p], [q, p, p], [p, p, p]] {
            assert!(hit(origin, aim, corners).is_none(), "{corners:?}");
        }
    }
    let line = [Vec3::ZERO, Vec3::X, Vec3::X * 2.0];
    assert!(hit(Vec3::new(0.5, 0.0, 1.0), Vec3::NEG_Z, line).is_none());
    // Input that is not finite, and no direction.
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(hit(Vec3::splat(bad), Vec3::NEG_Z, [a, b, c]).is_none());
        assert!(hit(above, Vec3::splat(bad), [a, b, c]).is_none());
        assert!(hit(above, Vec3::NEG_Z, [a, Vec3::splat(bad), c]).is_none());
    }
    assert!(hit(above, Vec3::ZERO, [a, b, c]).is_none());
}

#[test]
fn trees_and_queries_have_the_same_bits_at_any_thread_count() {
    let mut random = Random(7);
    let triangles = triangle_soup(&mut random, 3000);
    let boxes = boxes_of(&triangles);
    let rays = rays(&mut random, &boxes, 4000);
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            use rayon::prelude::*;
            let tree = Bvh::new(&boxes).unwrap();
            let hits: Vec<_> = rays
                .par_iter()
                .map(|ray| {
                    bits(tree.closest(ray, 50.0, |p, limit| {
                        let [a, b, c] = triangles[p as usize];
                        ray_triangle(ray, limit, a, b, c).map(|hit| hit.0)
                    }))
                })
                .collect();
            (format!("{tree:?}"), hits)
        })
    };
    let one = run(1);
    assert!(one.1.iter().flatten().count() > 300);
    for threads in [2, 5] {
        assert!(run(threads) == one, "{threads} threads");
    }
}

#[test]
#[ignore = "timing: cargo test --release --test bvh -- --ignored --nocapture"]
fn rays_per_second_for_100000_boxes() {
    let mut random = Random(8);
    let boxes: Vec<_> = (0..100_000)
        .map(|_| {
            let min = random.point(50.0);
            Aabb::new(min, min + random.point(0.4).abs())
        })
        .collect();
    let rays: Vec<_> = (0..200_000)
        .map(|_| {
            let origin = random.point(60.0);
            Ray::new(origin, random.point(30.0) - origin)
        })
        .collect();
    let test = |ray: &Ray, p: u32, limit| entry(ray, &boxes[p as usize], limit);
    let mut builds = [0.0; 3];
    let mut tree = None;
    for time in &mut builds {
        let start = Instant::now();
        tree = Some(Bvh::new(&boxes).unwrap());
        *time = start.elapsed().as_secs_f64() * 1e3;
    }
    builds.sort_by(f64::total_cmp);
    let tree = tree.unwrap();
    let measure = |count: usize, query: &dyn Fn(&Ray) -> Option<(f32, u32)>| {
        let start = Instant::now();
        let hits: Vec<_> = rays[..count].iter().map(query).collect();
        (count as f64 / start.elapsed().as_secs_f64(), hits)
    };
    let (fast, found) = measure(rays.len(), &|ray| {
        tree.closest(ray, 1000.0, |p, limit| test(ray, p, limit))
    });
    let (slow, expected) = measure(1000, &|ray| {
        brute(boxes.len(), 1000.0, |p| test(ray, p, 1000.0))
    });
    assert!(found[..1000] == expected[..]);
    println!(
        "build {:.1} ms, tree {fast:.0} rays/s, loop {slow:.0} rays/s, {:.0} times, {} of {} hit",
        builds[1],
        fast / slow,
        found.iter().flatten().count(),
        rays.len()
    );
}
