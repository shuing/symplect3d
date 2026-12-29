use symplect3d::backend::CpuRayonBackend;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::heightmap::HeightMap;
use symplect3d::math::{portable::sin, Ray};
use symplect3d::sdf::{sphere_trace, Hit, SdfSample};

/// Samples from (-4, -3) to (6, 5) m.
fn map(f: impl Fn(Vec2) -> f32 + Sync) -> HeightMap {
    HeightMap::from_fn(Vec2::new(-4.0, -3.0), 0.25, 41, 33, f).unwrap()
}

fn cast(map: &HeightMap, origin: Vec3, dir: Vec3) -> Option<Hit> {
    map.intersect(&Ray::new(origin, dir), 0.0, 100.0, 3)
}

fn ramp(p: Vec2) -> f32 {
    0.2 * p.x - 0.1 * p.y + 0.5
}

#[test]
fn rejects_sizes_cells_origins_and_heights_that_are_invalid() {
    let new = |origin: Vec2, cell: f32, nx: usize, nz: usize, h: f32| {
        HeightMap::from_fn(origin, cell, nx, nz, move |_| h)
    };
    assert!(new(Vec2::ZERO, 0.1, 2, 2, 0.0).is_ok());
    let too_large = [(1 << 13, (1 << 13) + 1), (usize::MAX, 2), (2, usize::MAX)];
    for (nx, nz) in [(0, 5), (5, 0), (1, 5), (5, 1)]
        .into_iter()
        .chain(too_large)
    {
        assert!(new(Vec2::ZERO, 0.1, nx, nz, 0.0).is_err(), "{nx} x {nz}");
    }
    for cell in [0.0, -0.1, 9e-5, 1.1e4, f32::NAN, f32::INFINITY] {
        assert!(new(Vec2::ZERO, cell, 4, 4, 0.0).is_err(), "cell {cell}");
    }
    for x in [f32::NAN, f32::INFINITY, -2e6] {
        assert!(new(Vec2::new(x, 0.0), 0.1, 4, 4, 0.0).is_err());
        assert!(new(Vec2::new(0.0, x), 0.1, 4, 4, 0.0).is_err());
    }
    for h in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2e6] {
        assert!(new(Vec2::ZERO, 0.1, 4, 4, h).is_err(), "height {h}");
        // One bad sample is enough.
        let one = |p: Vec2| if p == Vec2::new(0.2, 0.3) { h } else { 0.0 };
        assert!(HeightMap::from_fn(Vec2::ZERO, 0.1, 4, 4, one).is_err());
    }
}

#[test]
fn heights_and_normals_follow_the_samples_and_repeat_the_edge_outside() {
    let plane = map(ramp);
    let normal = Vec3::new(-0.2, 1.0, 0.1).normalize();
    for p in [
        Vec2::new(-4.0, -3.0),
        Vec2::new(0.13, 1.71),
        Vec2::new(6.0, 5.0),
    ] {
        assert!((plane.height(p) - ramp(p)).abs() < 1e-6, "{p}");
        assert!((plane.normal(p) - normal).length() < 1e-6, "{p}");
    }
    let outside = Vec2::new(100.0, -100.0);
    assert!((plane.height(outside) - ramp(Vec2::new(6.0, -3.0))).abs() < 1e-6);
    assert!(plane.height(Vec2::new(f32::NAN, 0.0)).is_nan());
    assert!(plane.height(Vec2::new(0.0, f32::INFINITY)).is_nan());
    assert_eq!(plane.normal(Vec2::new(f32::NAN, 0.0)), Vec3::Y);

    // The bilinear patch of one cell reproduces x z exactly.
    let saddle = HeightMap::from_fn(Vec2::ZERO, 1.0, 2, 2, |p| p.x * p.y).unwrap();
    assert!((saddle.height(Vec2::new(0.3, 0.6)) - 0.18).abs() < 1e-7);

    let waves = map(|p| sin(p.x));
    let p = Vec2::new(0.6, 0.0);
    let slope = symplect3d::math::portable::cos(p.x);
    let exact = Vec3::new(-slope, 1.0, 0.0).normalize();
    assert!((waves.normal(p) - exact).length() < 0.01);
}

#[test]
fn a_hit_means_what_it_means_for_sphere_tracing() {
    let plane = map(ramp);
    let ray = Ray::new(Vec3::new(-3.0, 4.0, -2.0), Vec3::new(0.5, -0.6, 0.4));
    let hit = plane.intersect(&ray, 0.0, 100.0, 9).unwrap();
    // The plane is y = 0.2 x - 0.1 z + 0.5.
    let n = Vec3::new(-0.2, 1.0, 0.1);
    let t = (0.5 - n.dot(ray.origin)) / n.dot(ray.dir);
    assert!((hit.t - t).abs() < 1e-5);
    assert_eq!(hit.position, ray.at(hit.t));
    assert!((hit.normal - n.normalize()).length() < 1e-6);
    assert_eq!(hit.surface_id, 9);

    // An epsilon near the rounding of the coordinates would turn its normal into noise.
    let traced = sphere_trace(&ray, 0.0, 100.0, 512, 1e-4, |p| {
        SdfSample::new(n.dot(p) / n.length() - 0.5 / n.length(), 9)
    })
    .unwrap();
    // It stops within its tolerance above the surface, which is longer along the ray.
    assert!((hit.t - traced.t).abs() < 1e-3);
    assert!((hit.normal - traced.normal).length() < 1e-3);
}

#[test]
fn rays_straight_down_along_the_axes_and_at_the_edges_hit() {
    let plane = map(ramp);
    for p in [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.13, -0.77),
        Vec2::new(-4.0, -3.0),
        Vec2::new(6.0, 5.0),
        Vec2::new(6.0, -3.0),
    ] {
        let hit = cast(&plane, Vec3::new(p.x, 5.0, p.y), Vec3::NEG_Y).unwrap();
        assert!((hit.t - (5.0 - ramp(p))).abs() < 1e-5, "{p}");
    }
    // A hill of height 1 at the origin, hit level at y = 0.5 where 1 - r^2 / 4 = 0.5.
    let hill = map(|p| (1.0 - p.length_squared() / 4.0).max(0.0));
    for dir in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
        let from = -dir * 2.9 + Vec3::Y * 0.5;
        let hit = cast(&hill, from, dir).unwrap();
        assert!(
            (hit.t - (2.9 - 2f32.sqrt())).abs() < 0.01,
            "{dir}: {}",
            hit.t
        );
        assert!(
            (hit.position.y - hill.height(Vec2::new(hit.position.x, hit.position.z))).abs() < 1e-6
        );
    }
    // Level above the summit.
    assert!(cast(&hill, Vec3::new(-2.9, 1.01, 0.0), Vec3::X).is_none());
}

#[test]
fn two_crossings_inside_one_cell_are_not_stepped_over() {
    // Over the diagonal the patch -x z is the parabola -s^2. The straight ray dips below
    // it and comes out again: its height over the patch is (s - 0.5)^2 - 0.01.
    let saddle = HeightMap::from_fn(Vec2::ZERO, 1.0, 2, 2, |p| -p.x * p.y).unwrap();
    // y - h = y + s^2 with y = 0.24 - s, roots at 0.4 and 0.6.
    let origin = Vec3::new(0.0, 0.24, 0.0);
    let ray = Ray {
        origin,
        dir: Vec3::new(1.0, -1.0, 1.0),
    };
    let hit = saddle.intersect(&ray, 0.0, 10.0, 0).unwrap();
    assert!((hit.t - 0.4).abs() < 1e-6, "{}", hit.t);
    // A start between the roots is below, so there is no crossing from above.
    assert!(saddle.intersect(&ray, 0.5, 10.0, 0).is_none());
}

#[test]
fn a_single_sharp_peak_is_found_by_grazing_rays() {
    let peak = |p: Vec2| if p == Vec2::new(1.0, 1.0) { 1.0 } else { 0.0 };
    let map = map(peak);
    // Across the tip, where the peak is 5 cm wide at this height.
    let hit = cast(&map, Vec3::new(-4.0, 0.9, 1.0), Vec3::X).unwrap();
    assert!((hit.position.x - 0.975).abs() < 1e-5, "{}", hit.position.x);
}

#[test]
fn rays_upwards_and_from_below_pass() {
    let flat = map(|_| 0.0);
    let above = Vec3::new(0.0, 1.0, 0.0);
    let below = Vec3::new(0.0, -1.0, 0.0);
    for dir in [Vec3::Y, Vec3::new(1.0, 0.1, 0.0), Vec3::new(1.0, 0.0, 0.0)] {
        assert!(cast(&flat, above, dir).is_none(), "{dir}");
        assert!(cast(&flat, below, dir).is_none(), "{dir}");
    }
    for dir in [
        Vec3::NEG_Y,
        Vec3::new(0.3, -0.2, 0.1),
        Vec3::new(0.3, 1.0, 0.1),
    ] {
        assert!(cast(&flat, below, dir).is_none(), "{dir}");
    }
    // Rays that start on the surface and leave it, as shadow rays may, pass.
    assert!(cast(&flat, Vec3::ZERO, Vec3::new(0.5, 0.5, 0.0)).is_none());

    // Under one side of a ridge, out on top and down into the next.
    let ridges = map(|p| {
        if p.x.abs() < 0.3 || (p.x - 3.0).abs() < 0.3 {
            2.0
        } else {
            0.0
        }
    });
    let hit = cast(&ridges, Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0)).unwrap();
    assert!((2.5..3.0).contains(&hit.position.x), "{}", hit.position.x);
}

#[test]
fn there_is_no_surface_outside_of_the_map() {
    let flat = map(|_| 0.0);
    // Past every side of the map.
    for p in [
        (-4.01, 0.0),
        (6.01, 0.0),
        (0.0, -3.01),
        (0.0, 5.01),
        (1e9, 1e9),
    ] {
        assert!(
            cast(&flat, Vec3::new(p.0, 1.0, p.1), Vec3::NEG_Y).is_none(),
            "{p:?}"
        );
    }
    // From outside into the map, above the surface.
    let from = Vec3::new(-10.0, 4.0, 1.0);
    let target = Vec3::new(1.0, 0.0, 1.0);
    let hit = cast(&flat, from, target - from).unwrap();
    assert!((hit.position - target).length() < 1e-5);
    // It crosses y = 0 before it reaches the map, and the side is no wall.
    assert!(cast(&flat, Vec3::new(-10.0, 1.0, 1.0), Vec3::new(1.0, -0.5, 0.0)).is_none());
    // Over the map and away without a hit.
    assert!(cast(&flat, Vec3::new(-10.0, 4.0, 1.0), Vec3::new(1.0, -0.1, 0.0)).is_none());
}

#[test]
fn the_range_of_distances_is_respected() {
    let flat = map(|_| 0.0);
    let ray = Ray::new(Vec3::new(0.0, 2.0, 0.0), Vec3::NEG_Y);
    assert!(flat.intersect(&ray, 0.0, 1.9, 0).is_none());
    assert!(flat.intersect(&ray, 2.1, 9.0, 0).is_none());
    for (t_min, t_max) in [(0.0, 2.0), (1.0, 3.0), (0.0, f32::INFINITY)] {
        assert_eq!(flat.intersect(&ray, t_min, t_max, 0).unwrap().t, 2.0);
    }
    for (t_min, t_max) in [
        (-1.0, 9.0),
        (f32::NAN, 9.0),
        (f32::INFINITY, f32::INFINITY),
        (0.0, f32::NAN),
        (3.0, 2.0),
    ] {
        assert!(
            flat.intersect(&ray, t_min, t_max, 0).is_none(),
            "{t_min} {t_max}"
        );
    }
}

#[test]
fn invalid_and_extreme_rays_never_panic() {
    let waves = map(|p| sin(3.0 * p.x) * sin(2.0 * p.y));
    let values = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.25,
        1e-45,
        -1e-30,
        1e30,
        f32::MAX,
        f32::MIN,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut hits = 0;
    // Every pair of special values in two of the six components of a ray.
    for a in 0..6 {
        for b in 0..6 {
            for x in values {
                for y in values {
                    let mut r = [0.3, 2.0, 0.4, 0.3, -1.0, 0.2];
                    (r[a], r[b]) = (x, y);
                    let ray = Ray {
                        origin: Vec3::new(r[0], r[1], r[2]),
                        dir: Vec3::new(r[3], r[4], r[5]),
                    };
                    let hit = waves.intersect(&ray, 0.0, f32::INFINITY, 0);
                    if !(ray.origin.is_finite() && ray.dir.is_finite()) || ray.dir == Vec3::ZERO {
                        assert!(hit.is_none(), "{ray:?}");
                    }
                    if let Some(hit) = hit {
                        assert!(hit.t >= 0.0 && hit.normal.is_finite(), "{ray:?}: {hit:?}");
                        hits += 1;
                    }
                }
            }
        }
    }
    assert!(hits > 0);

    // So slow that the distance to the wall of water does not fit in f32.
    let step = map(|p| if p.x > 0.0 { 1.0 } else { 0.0 });
    let creeping = Ray {
        origin: Vec3::new(-1.0, 0.5, 0.0),
        dir: Vec3::new(1e-45, 0.0, 0.0),
    };
    assert!(step.intersect(&creeping, 0.0, f32::INFINITY, 0).is_none());
}

/// Rays in all directions from inside, outside, above and below, against steps of 0.5 mm.
#[test]
fn rays_in_all_directions_match_a_fine_march() {
    let bumps = map(|p| 0.6 * sin(2.3 * p.x) * sin(1.7 * p.y) + 0.2 * sin(5.0 * p.x + p.y));
    let inside = |p: Vec3| (-4.0..=6.0).contains(&p.x) && (-3.0..=5.0).contains(&p.z);
    let march = |ray: &Ray| {
        let mut above = false;
        for k in 0..24_000 {
            let t = k as f32 * 5e-4;
            let p = ray.at(t);
            if !inside(p) {
                above = false;
            } else if p.y > bumps.height(Vec2::new(p.x, p.z)) {
                above = true;
            } else if above {
                return Some(t);
            }
        }
        None
    };
    let mut found = 0;
    let rays = 600;
    for i in 0..rays {
        let r = |k| symplect3d::math::hash2(i, k) * 2.0 - 1.0;
        let origin = Vec3::new(1.0 + 7.0 * r(0), 1.5 * r(1), 1.0 + 6.0 * r(2));
        let target = Vec3::new(1.0 + 4.0 * r(3), 0.3 * r(4), 1.0 + 3.0 * r(5));
        let ray = Ray::new(origin, target - origin);
        let hit = bumps.intersect(&ray, 0.0, 12.0, 0);
        match (march(&ray), hit) {
            (Some(a), Some(b)) => {
                // The march may step over a graze that the exact solution finds.
                assert!(b.t <= a + 1e-4 && a - b.t < 0.01, "{i}: {a} {}", b.t);
                found += 1;
            }
            (None, None) => {}
            (a, b) => panic!("{i}: {a:?} {:?}", b.map(|h| h.t)),
        }
    }
    assert!(found > rays / 5, "{found}");
}

#[test]
fn the_bits_do_not_depend_on_the_number_of_threads() {
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let height = |p: Vec2| sin(3.1 * p.x) * sin(2.7 * p.y);
            let map = HeightMap::from_fn_with(&CpuRayonBackend, Vec2::ZERO, 0.05, 301, 203, height)
                .unwrap();
            let mut bits = Vec::new();
            for i in 0..15 {
                for j in 0..10 {
                    let p = Vec2::new(i as f32, j as f32) * 0.997;
                    bits.push(map.height(p).to_bits());
                    let ray = Ray::new(Vec3::new(0.1, 2.0, 0.1), Vec3::new(p.x, -2.0, p.y));
                    if let Some(hit) = map.intersect(&ray, 0.0, 50.0, 1) {
                        bits.push(hit.t.to_bits());
                        bits.extend(hit.normal.to_array().map(f32::to_bits));
                    }
                }
            }
            bits
        })
    };
    let one = run(1);
    assert!(one.len() > 300);
    for threads in [4, 11] {
        assert_eq!(run(threads), one, "{threads} threads");
    }
}

/// Numbers that look random and are the same on every platform.
fn numbers(mut state: u64) -> impl FnMut() -> f32 {
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn fnv(hash: u64, value: u32) -> u64 {
    value.to_le_bytes().iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Hits of many rays over maps that are large enough for blocks of more than 16 cells, to the
/// bit. The expected value was recorded with the walk over the blocks of 16 and 4 cells alone.
#[test]
fn large_maps_keep_the_bits_of_every_hit() {
    // A low plain with a few towers, so that most rays pass over large blocks.
    let towers = |p: Vec2| {
        let (i, j) = ((p.x / 4.0).floor() as i32, (p.y / 4.0).floor() as i32);
        if (i * 7 + j * 13).rem_euclid(97) == 0 {
            9.0
        } else {
            0.05 * ((i + j).rem_euclid(5)) as f32
        }
    };
    let maps = [
        HeightMap::from_fn(Vec2::new(-30.0, -41.0), 0.1, 700, 900, towers).unwrap(),
        HeightMap::from_fn(Vec2::ZERO, 1.0, 513, 513, towers).unwrap(),
        HeightMap::from_fn(Vec2::new(5.0, 5.0), 0.25, 1025, 300, towers).unwrap(),
    ];
    let sizes = [(69.9, 89.9), (512.0, 512.0), (256.0, 74.75)];
    let corners = [Vec2::new(-30.0, -41.0), Vec2::ZERO, Vec2::new(5.0, 5.0)];
    let mut hash = 0xcbf2_9ce4_8422_2325;
    let mut hits = 0;
    for (index, map) in maps.iter().enumerate() {
        let (size, corner) = (Vec2::from(sizes[index]), corners[index]);
        let mut next = numbers(index as u64);
        for n in 0..20_000 {
            let at = corner + Vec2::new(next(), next()) * size;
            let origin = Vec3::new(at.x, 0.1 + 12.0 * next() * next(), at.y);
            let slope = if n % 4 == 0 { 0.0 } else { -0.05 * next() };
            let turn = match n % 5 {
                0 => Vec2::new(1.0, 1.0),
                1 => Vec2::new(-1.0, 0.0),
                _ => Vec2::new(next() - 0.5, next() - 0.5),
            };
            let ray = Ray::new(origin, Vec3::new(turn.x, slope * turn.length(), turn.y));
            let hit = map.intersect(&ray, 0.0, f32::INFINITY, 1);
            hits += u32::from(hit.is_some());
            hash = hit.map_or(fnv(hash, u32::MAX), |hit| {
                [hit.t, hit.normal.x, hit.normal.y, hit.normal.z]
                    .iter()
                    .fold(hash, |hash, v| fnv(hash, v.to_bits()))
            });
        }
    }
    assert_eq!((hits, hash), (27257, 0x9a23_e8e8_50d5_0354), "{hash:#018x}");
}

/// The last sample can lie past the last cell in f64: a ray straight down there used to miss.
#[test]
fn rays_straight_down_onto_the_far_edges_hit() {
    let down = |map: &HeightMap, x: f32, z: f32| {
        let ray = Ray::new(Vec3::new(x, 1.0, z), Vec3::NEG_Y);
        map.intersect(&ray, 0.0, 10.0, 1).map(|hit| hit.t)
    };
    // 0.3f32 / 0.1f32 is 3.0000000745 cells in f64, past the last of 3.
    let x = HeightMap::from_fn(Vec2::ZERO, 0.1, 4, 2, |_| 0.0).unwrap();
    assert_eq!(down(&x, 0.3, 0.05), Some(1.0));
    let z = HeightMap::from_fn(Vec2::ZERO, 0.1, 2, 4, |_| 0.0).unwrap();
    assert_eq!(down(&z, 0.05, 0.3), Some(1.0));
    assert_eq!(down(&x, 0.3001, 0.05), None);
    assert_eq!(down(&z, 0.05, 0.3001), None);
    // Every far edge, wherever f32 puts it.
    for origin in [0.0, -4.0, 0.7, 1000.3] {
        for cell in [0.1, 0.25, 0.3, 0.7] {
            for samples in 2..40 {
                let corner = Vec2::splat(origin);
                let map = HeightMap::from_fn(corner, cell, samples, samples, |_| 0.0).unwrap();
                let edge = origin + (samples - 1) as f32 * cell;
                let inside = origin + 0.5 * cell;
                let at = format!("{origin} {cell} {samples}");
                assert_eq!(down(&map, edge, inside), Some(1.0), "x {at}");
                assert_eq!(down(&map, inside, edge), Some(1.0), "z {at}");
                assert_eq!(down(&map, edge, edge), Some(1.0), "corner {at}");
            }
        }
    }
}
