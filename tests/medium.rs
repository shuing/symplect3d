// Expected values come from the standard library, independently of `math::portable`.
#![allow(clippy::disallowed_methods)]

use std::cell::Cell;

use symplect3d::backend::{ComputeBackend, CpuRayonBackend};
use symplect3d::color::linear_to_srgb_channel;
use symplect3d::glam::Vec3;
use symplect3d::material::LightingRig;
use symplect3d::math::{fbm3, smoothstep, Ray};
use symplect3d::medium::{optical_depth, pixel_jitter, DensityGrid, Medium, MAX_STEPS};

const SIGMA: f32 = 1.3;

fn rig() -> LightingRig {
    LightingRig {
        sun_dir: Vec3::new(0.0, 1.0, 0.0),
        sun_color: Vec3::new(3.0, 2.5, 2.0),
        sky_zenith: Vec3::new(0.2, 0.3, 0.6),
        sky_horizon: Vec3::new(0.6, 0.7, 0.8),
        ground_bounce: Vec3::new(0.3, 0.25, 0.2),
        fog_density: 0.0,
    }
}

fn grid(origin: Vec3, cell: f32, dims: [usize; 3], value: impl Fn(Vec3) -> f32) -> DensityGrid {
    let [nx, ny, nz] = dims;
    let data = (0..nx * ny * nz)
        .map(|c| {
            let index = Vec3::new(
                (c % nx) as f32,
                (c / nx % ny) as f32,
                (c / (nx * ny)) as f32,
            );
            value(origin + (index + 0.5) * cell)
        })
        .collect();
    DensityGrid::new(origin, cell, dims, data).unwrap()
}

/// A box from (-1, 0, -1.5) to (1, 1, 1.5) with the extinction [SIGMA] everywhere.
fn uniform() -> DensityGrid {
    grid(Vec3::new(-1.0, 0.0, -1.5), 0.25, [8, 4, 12], |_| SIGMA)
}

/// A soft lump of about 2 m with smooth noise.
fn lump() -> DensityGrid {
    grid(Vec3::new(-1.0, -1.0, -1.0), 0.125, [16, 16, 16], |p| {
        let body = 1.0 - smoothstep(0.3, 1.0, p.length());
        3.0 * body * (0.4 + fbm3(p * 2.5, 3))
    })
}

fn medium<'a>(density: &'a DensityGrid, to_sun: &'a DensityGrid) -> Medium<'a> {
    Medium {
        density,
        to_sun,
        to_sky: None,
        albedo: Vec3::new(0.9, 0.8, 0.7),
        phase: 0.4,
    }
}

fn as_is(_: Vec3, extinction: f32) -> f32 {
    extinction
}

fn march(m: &Medium, ray: &Ray, t_max: f32, step: f32, jitter: f32) -> (Vec3, f32) {
    m.march(ray, t_max, step, jitter, &rig(), as_is).unwrap()
}

fn close(a: f32, b: f32, relative: f32) -> bool {
    (a - b).abs() <= relative * b.abs()
}

#[test]
fn a_uniform_box_absorbs_by_the_length_of_the_chord() {
    let density = uniform();
    let to_sun = grid(density.origin(), 0.25, density.dims(), |_| 0.0);
    let m = medium(&density, &to_sun);
    // Pairs of points on two faces of the box, along the axes, oblique and grazing an edge.
    let chords = [
        (Vec3::new(-1.0, 0.5, 0.1), Vec3::new(1.0, 0.5, 0.1)),
        (Vec3::new(0.3, 0.0, -0.2), Vec3::new(0.3, 1.0, -0.2)),
        (Vec3::new(0.2, 0.4, -1.5), Vec3::new(0.2, 0.4, 1.5)),
        (Vec3::new(-1.0, 0.05, -1.4), Vec3::new(1.0, 0.95, 1.4)),
        (Vec3::new(-1.0, 0.0, -1.5), Vec3::new(1.0, 1.0, 1.5)),
        (Vec3::new(-1.0, 0.98, 1.2), Vec3::new(-0.7, 1.0, 1.5)),
    ];
    for (a, b) in chords {
        let ray = Ray::new(a - (b - a).normalize() * 0.7, b - a);
        let exact = (-SIGMA * a.distance(b)).exp();
        for step in [0.02, 0.11, 0.4, 7.0] {
            for jitter in [0.0, 0.37, 0.999] {
                let t = march(&m, &ray, f32::INFINITY, step, jitter).1;
                let half = march(&m, &ray, f32::INFINITY, 0.5 * step, jitter).1;
                assert!(close(t, exact, 0.01), "{a} {b} {step}: {t} {exact}");
                assert!(close(half, t, 0.01), "{a} {b} {step}: {t} {half}");
            }
        }
    }
}

#[test]
fn halving_the_step_changes_an_uneven_cloud_by_less_than_one_percent() {
    let density = lump();
    let to_sun = optical_depth(&density, Vec3::Y, |_| 0.0, &CpuRayonBackend).unwrap();
    let m = medium(&density, &to_sun);
    for i in 0..25 {
        let target = Vec3::new((i % 5) as f32 - 2.0, (i / 5) as f32 - 2.0, 0.0) * 0.2;
        let ray = Ray::new(
            Vec3::new(0.0, 0.0, -3.0),
            target - Vec3::new(0.0, 0.0, -3.0),
        );
        let coarse = march(&m, &ray, f32::INFINITY, 0.06, 0.3);
        let fine = march(&m, &ray, f32::INFINITY, 0.03, 0.3);
        assert!(close(coarse.1, fine.1, 0.01), "{coarse:?} {fine:?}");
        assert!((coarse.0 - fine.0).length() <= 0.01 * fine.0.length());
    }
}

#[test]
fn a_surface_ends_the_march_and_two_segments_make_one() {
    let density = uniform();
    let to_sun = grid(density.origin(), 0.25, density.dims(), |_| 0.0);
    let m = medium(&density, &to_sun);
    let ray = Ray::new(Vec3::new(0.1, 0.5, -3.0), Vec3::Z);
    // The box starts 1.5 m down the ray, so a surface at 2.2 m lies 0.7 m inside.
    let (light, t) = march(&m, &ray, 2.2, 0.09, 0.6);
    assert!(close(t, (-SIGMA * 0.7).exp(), 0.01), "{t}");
    let (whole, _) = march(&m, &ray, f32::INFINITY, 0.09, 0.6);
    assert!(light.max_element() < whole.max_element());
    assert_eq!(march(&m, &ray, 1.4, 0.09, 0.6), (Vec3::ZERO, 1.0));
    assert_eq!(march(&m, &ray, -1.0, 0.09, 0.6), (Vec3::ZERO, 1.0));

    let density = lump();
    let to_sun = optical_depth(&density, Vec3::Y, |_| 0.0, &CpuRayonBackend).unwrap();
    let to_sky = to_sun.clone();
    let m = Medium {
        to_sky: Some(&to_sky),
        ..medium(&density, &to_sun)
    };
    let ray = Ray::new(Vec3::new(-0.4, 0.2, -2.5), Vec3::new(0.15, -0.05, 1.0));
    for (a, end) in [(1.9, 2.8), (2.45, f32::INFINITY), (2.601, 3.0)] {
        let one = march(&m, &ray, end, 0.05, 0.2);
        let first = march(&m, &ray, a, 0.05, 0.2);
        let rest = Ray::new(ray.at(a), ray.dir);
        let second = march(&m, &rest, end - a, 0.05, 0.2);
        let light = first.0 + second.0 * first.1;
        assert!(close(first.1 * second.1, one.1, 0.01), "{a} {end}");
        assert!(
            (light - one.0).length() <= 0.01 * one.0.length(),
            "{a} {end}"
        );
    }
}

#[test]
fn optical_depth_adds_the_extinction_up_to_the_face() {
    let density = uniform();
    let dir = Vec3::new(0.3, 0.8, -0.2).normalize();
    let depth = optical_depth(&density, dir * 5.0, |_| 0.0, &CpuRayonBackend).unwrap();
    assert_eq!(depth.dims(), density.dims());
    let max = Vec3::new(1.0, 1.0, 1.5);
    for c in 0..8 * 4 * 12 {
        let index = Vec3::new((c % 8) as f32, (c / 8 % 4) as f32, (c / 32) as f32);
        let p = density.origin() + (index + 0.5) * 0.25;
        let to_face =
            |d: f32, lo: f32, hi: f32, p: f32| (if d > 0.0 { hi - p } else { lo - p }) / d;
        let length = to_face(dir.x, -1.0, max.x, p.x)
            .min(to_face(dir.y, 0.0, max.y, p.y))
            .min(to_face(dir.z, -1.5, max.z, p.z));
        assert!(close(depth.data()[c], SIGMA * length, 1e-3), "{p}");
    }
}

#[test]
fn a_cell_behind_a_solid_receives_only_the_scattered_light() {
    let density = uniform();
    // A body shades the half x > 0 completely.
    let wall = |p: Vec3| if p.x > 0.0 { f32::INFINITY } else { 0.0 };
    let to_sun = optical_depth(&density, Vec3::Y, wall, &CpuRayonBackend).unwrap();
    assert_eq!(to_sun.sample(Vec3::new(0.625, 0.375, 0.125)), 100.0);
    let open = to_sun.sample(Vec3::new(-0.625, 0.375, 0.125));
    assert!(close(open, SIGMA * 0.625, 1e-3), "{open}");

    let m = medium(&density, &to_sun);
    let r = rig();
    let ray = Ray::new(Vec3::new(0.6, 0.5, -3.0), Vec3::Z);
    let (light, t) = march(&m, &ray, f32::INFINITY, 0.05, 0.5);
    let sky = (r.sky_horizon.lerp(r.sky_zenith, 0.4) + r.ground_bounce) * 0.38 * 0.5;
    let expected = m.albedo * sky * (1.0 - (-SIGMA * 3.0).exp());
    assert!(
        (light - expected).length() < 0.01 * expected.length(),
        "{light} {expected}"
    );
    assert!(close(t, (-SIGMA * 3.0).exp(), 0.01));
    // The open half also gets the sun.
    let lit = Ray::new(Vec3::new(-0.6, 0.5, -3.0), Vec3::Z);
    assert!(march(&m, &lit, f32::INFINITY, 0.05, 0.5).0.x > 1.2 * light.x);
}

#[test]
fn sunlight_is_scattered_once_with_the_phase_function_and_the_sky_from_above_dims() {
    let density = uniform();
    let dark = grid(density.origin(), 0.25, density.dims(), |_| 0.0);
    let black = LightingRig {
        sky_zenith: Vec3::ZERO,
        sky_horizon: Vec3::ZERO,
        ground_bounce: Vec3::ZERO,
        ..rig()
    };
    let ray = Ray::new(Vec3::new(0.1, -2.0, 0.0), Vec3::Y);
    let m = medium(&density, &dark);
    let (light, t) = m
        .march(&ray, f32::INFINITY, 0.05, 0.0, &black, as_is)
        .unwrap();
    // Looking straight at the sun: cos is 1.
    let g = m.phase;
    let p = (1.0 - g * g) / (4.0 * std::f32::consts::PI * (1.0 - g).powi(3));
    let expected = m.albedo * black.sun_color * p * (1.0 - t);
    assert!((light - expected).length() < 1e-4 * expected.length());

    // Under an optical depth of 0.5 of cloud, the upper half of the sky loses its share.
    let above = grid(density.origin(), 0.25, density.dims(), |_| 0.5);
    let r = LightingRig {
        sun_color: Vec3::ZERO,
        ..rig()
    };
    let m = Medium {
        to_sky: Some(&above),
        ..medium(&density, &dark)
    };
    let (light, t) = m.march(&ray, f32::INFINITY, 0.05, 0.0, &r, as_is).unwrap();
    let up = r.sky_horizon.lerp(r.sky_zenith, 0.4) * (-0.5f32).exp();
    let expected = m.albedo * (up + r.ground_bounce) * 0.19 * (1.0 - t);
    assert!((light - expected).length() < 1e-4 * expected.length());
}

#[test]
fn an_empty_grid_changes_no_bit_of_the_picture() {
    let density = grid(Vec3::splat(-1.0), 0.25, [8, 8, 8], |_| 0.0);
    let to_sun = optical_depth(&density, Vec3::Y, |_| 3.0, &CpuRayonBackend).unwrap();
    let m = medium(&density, &to_sun);
    let ray = Ray::new(Vec3::new(0.0, 0.1, -3.0), Vec3::Z);
    // Detail cannot create a medium.
    let (light, t) = m
        .march(&ray, f32::INFINITY, 0.05, 0.4, &rig(), |_, _| 5.0)
        .unwrap();
    assert_eq!(light.to_array().map(f32::to_bits), [0; 3]);
    assert_eq!(t.to_bits(), 1.0f32.to_bits());
    let surface = Vec3::new(0.1234567, 17.5, 1e-7);
    let through = surface * t + light;
    assert_eq!(
        through.to_array().map(f32::to_bits),
        surface.to_array().map(f32::to_bits)
    );
}

/// Edge of the test picture in pixels.
const WIDTH: usize = 96;

/// Root mean square of each pixel minus the mean of its four neighbours, in 8-bit levels.
fn pattern(picture: &[f32]) -> f64 {
    let (width, height) = (WIDTH, picture.len() / WIDTH);
    let mut sum = 0.0;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let i = y * width + x;
            let around = [i - 1, i + 1, i - width, i + width];
            let mean = around.iter().map(|&n| picture[n]).sum::<f32>() / 4.0;
            sum += f64::from(picture[i] - mean).powi(2);
        }
    }
    (sum / ((width - 2) * (height - 2)) as f64).sqrt()
}

/// The lump before a slanted wall in 8-bit levels, with `samples` marches per pixel along one ray.
/// Jittered marches start at [pixel_jitter] and spread the other samples evenly over one step.
/// `detail` is the frequency of a noise that modifies the extinction, or 0 for none.
fn draw_lump(step: f32, samples: u32, jittered: bool, detail: f32) -> Vec<f32> {
    let density = lump();
    let to_sun = optical_depth(&density, Vec3::Y, |_| 0.0, &CpuRayonBackend).unwrap();
    let m = medium(&density, &to_sun);
    let mut picture = Vec::with_capacity(WIDTH * WIDTH);
    for y in 0..WIDTH {
        for x in 0..WIDTH {
            let at = |i: usize| (i as f32 + 0.5) / WIDTH as f32 * 2.0 - 1.0;
            let origin = Vec3::new(0.0, 0.0, -3.0);
            let ray = Ray::new(origin, Vec3::new(at(x), -at(y), 0.0) - origin);
            let t_max = -origin.z / (ray.dir.z + 0.4 * ray.dir.x);
            let mut linear = 0.0;
            for s in 0..samples {
                let jitter = if jittered {
                    (pixel_jitter(x as u32, y as u32) + s as f32 / samples as f32).fract()
                } else {
                    0.0
                };
                let noise = |p: Vec3, extinction: f32| {
                    if detail > 0.0 {
                        extinction * (0.35 + 1.3 * fbm3(p * detail, 2))
                    } else {
                        extinction
                    }
                };
                let (light, t) = m.march(&ray, t_max, step, jitter, &rig(), noise).unwrap();
                linear += (0.3 * t + light.y) / samples as f32;
            }
            picture.push(255.0 * linear_to_srgb_channel(linear / (1.0 + linear)));
        }
    }
    picture
}

#[test]
fn starts_spread_over_the_samples_of_a_pixel_hide_the_jitter() {
    let one = pattern(&draw_lump(0.16, 1, true, 0.0));
    let four = pattern(&draw_lump(0.16, 4, true, 0.0));
    let none = pattern(&draw_lump(0.16, 1, false, 0.0));
    assert!(four < 0.5 * one, "{four} {one}");
    assert!(four <= none, "{four} {none}");
}

/// The comparison of issue #32: one jittered march per pixel with half the step, without
/// averaging. The noise ranges from coarser to far finer than a step. A picture with a much
/// shorter step is subtracted, so that only the pattern of the march counts.
#[test]
fn spread_starts_add_no_more_pattern_than_half_the_step() {
    for detail in [0.0, 7.0, 40.0, 160.0] {
        let exact = draw_lump(0.02, 4, true, detail);
        let added = |picture: Vec<f32>| {
            let rest: Vec<f32> = picture.iter().zip(&exact).map(|(a, b)| a - b).collect();
            pattern(&rest)
        };
        let spread = added(draw_lump(0.07, 4, true, detail));
        let halved = added(draw_lump(0.035, 1, true, detail));
        assert!(spread <= halved, "{detail}: {spread} {halved}");
    }
}

#[test]
fn results_do_not_depend_on_the_number_of_threads() {
    let density = lump();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let sun = Vec3::new(0.4, 0.7, -0.2);
            let solid = |p: Vec3| if p.y < 0.0 { p.x.abs() } else { 0.0 };
            let to_sun = optical_depth(&density, sun, solid, &CpuRayonBackend).unwrap();
            let m = medium(&density, &to_sun);
            let mut rows = vec![[0u32; 4]; 64];
            CpuRayonBackend
                .try_for_each_mut(&mut rows, |i, out| {
                    let x = i as f32 / 40.0 - 0.8;
                    let ray = Ray::new(Vec3::new(x, 0.1, -3.0), Vec3::Z);
                    let (l, t) = march(&m, &ray, 10.0, 0.05, pixel_jitter(i as u32, 0));
                    *out = [l.x, l.y, l.z, t].map(f32::to_bits);
                    Ok::<_, ()>(())
                })
                .unwrap();
            let bits: Vec<u32> = to_sun.data().iter().map(|v| v.to_bits()).collect();
            (bits, rows)
        })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn the_grid_puts_values_at_cell_centres_and_is_empty_outside() {
    let linear = |p: Vec3| 10.0 + 2.0 * p.x - p.y + 0.5 * p.z;
    let g = grid(Vec3::new(1.0, 2.0, 3.0), 0.5, [4, 3, 2], linear);
    // Trilinear values reproduce a linear field between the outermost centres.
    for p in [
        Vec3::new(1.25, 2.25, 3.25),
        Vec3::new(2.1, 2.7, 3.6),
        Vec3::new(2.75, 3.25, 3.75),
    ] {
        assert!((g.sample(p) - linear(p)).abs() < 1e-5, "{p}");
    }
    // The outer half of a border cell holds the value of its centre.
    let corner = g.sample(Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(corner, linear(Vec3::new(1.25, 2.25, 3.25)));
    for p in [
        Vec3::new(0.999, 2.5, 3.5),
        Vec3::new(2.0, 3.501, 3.5),
        Vec3::new(f32::NAN, 2.5, 3.5),
    ] {
        assert_eq!(g.sample(p), 0.0, "{p}");
    }
}

#[test]
fn invalid_grids_and_directions_are_rejected() {
    let new = |origin, cell, dims, data| DensityGrid::new(origin, cell, dims, data);
    assert!(new(Vec3::ZERO, 1.0, [2, 1, 1], vec![0.0; 2]).is_ok());
    assert!(new(Vec3::ZERO, 1.0, [2, 1, 1], vec![0.0; 3]).is_err());
    assert!(new(Vec3::ZERO, 1.0, [0, 1, 1], vec![]).is_err());
    assert!(new(Vec3::ZERO, 1.0, [usize::MAX, 2, 1], vec![0.0; 2]).is_err());
    assert!(new(Vec3::ZERO, 1.0, [1 << 13, 1 << 12, 1], vec![0.0]).is_err());
    for value in [-1.0, f32::NAN, f32::INFINITY] {
        assert!(new(Vec3::ZERO, 1.0, [1, 1, 1], vec![value]).is_err());
    }
    for cell in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-45, f32::MAX] {
        assert!(
            new(Vec3::splat(1.0), cell, [2, 1, 1], vec![0.0; 2]).is_err(),
            "{cell}"
        );
    }
    assert!(new(Vec3::splat(f32::NAN), 1.0, [1, 1, 1], vec![0.0]).is_err());

    let g = uniform();
    for dir in [
        Vec3::ZERO,
        Vec3::splat(f32::NAN),
        Vec3::splat(f32::INFINITY),
    ] {
        assert!(optical_depth(&g, dir, |_| 0.0, &CpuRayonBackend).is_err());
    }
    for shadow in [-1.0, f32::NAN] {
        assert!(optical_depth(&g, Vec3::Y, |_| shadow, &CpuRayonBackend).is_err());
    }
    for dir in [Vec3::splat(1e30), Vec3::splat(1e-40)] {
        assert!(optical_depth(&g, dir, |_| 0.0, &CpuRayonBackend).is_ok());
    }
    // Huge values end at the largest depth instead of overflowing.
    let full = grid(Vec3::ZERO, 1.0, [2, 2, 2], |_| f32::MAX);
    let depth = optical_depth(&full, Vec3::Y, |_| 0.0, &CpuRayonBackend).unwrap();
    assert!(depth.data().iter().all(|&v| v == 100.0));
}

/// The diagonal of this box is longer than f32 can say, but its edges are not.
#[test]
fn a_path_through_a_box_too_long_for_f32_is_an_error() {
    let g = DensityGrid::new(Vec3::ZERO, 1.5e38, [2; 3], vec![0.0; 8]).unwrap();
    let depth = |dir| optical_depth(&g, dir, |_| 0.0, &CpuRayonBackend).map(|d| d.data().to_vec());
    assert_eq!(
        depth(Vec3::ONE),
        Err("the path through the grid is too long for f32")
    );
    assert_eq!(depth(Vec3::X), Ok(vec![0.0; 8]));
}

#[test]
fn march_rejects_invalid_input_and_bounds_the_number_of_steps() {
    let density = uniform();
    let to_sun = grid(density.origin(), 0.25, density.dims(), |_| 0.0);
    let m = medium(&density, &to_sun);
    let ray = Ray::new(Vec3::new(0.0, 0.5, -3.0), Vec3::Z);
    let r = rig();
    let inf = f32::INFINITY;
    for step in [0.0, -0.1, f32::NAN, inf] {
        assert!(m.march(&ray, inf, step, 0.0, &r, as_is).is_none(), "{step}");
    }
    for jitter in [-0.1, 1.0, f32::NAN] {
        assert!(m.march(&ray, inf, 0.1, jitter, &r, as_is).is_none());
    }
    assert!(m.march(&ray, f32::NAN, 0.1, 0.0, &r, as_is).is_none());
    for dir in [Vec3::ZERO, Vec3::Z * 2.0, Vec3::splat(f32::NAN)] {
        let bad = Ray {
            origin: ray.origin,
            dir,
        };
        assert!(m.march(&bad, inf, 0.1, 0.0, &r, as_is).is_none());
    }
    for phase in [-1.0, 1.0, f32::NAN] {
        let bad = Medium { phase, ..m };
        assert!(bad.march(&ray, inf, 0.1, 0.0, &r, as_is).is_none());
    }
    for albedo in [Vec3::splat(1.01), Vec3::splat(-0.01)] {
        let bad = Medium { albedo, ..m };
        assert!(bad.march(&ray, inf, 0.1, 0.0, &r, as_is).is_none());
    }
    let broken = LightingRig {
        sun_color: Vec3::splat(f32::NAN),
        ..r
    };
    assert!(m.march(&ray, inf, 0.1, 0.0, &broken, as_is).is_none());
    for value in [-1.0, f32::NAN, inf] {
        assert!(m.march(&ray, inf, 0.1, 0.0, &r, |_, _| value).is_none());
    }

    // A ray that misses the box sees nothing, from any distance.
    for miss in [
        Ray::new(Vec3::new(0.0, 5.0, -3.0), Vec3::Z),
        Ray::new(Vec3::new(0.0, 0.5, -3.0), -Vec3::Z),
    ] {
        assert_eq!(
            m.march(&miss, inf, 0.1, 0.0, &r, as_is),
            Some((Vec3::ZERO, 1.0))
        );
    }

    // A tiny step is lengthened to cover the whole box in at most MAX_STEPS steps.
    let thin = grid(density.origin(), 0.25, density.dims(), |_| 0.1);
    let m = medium(&thin, &to_sun);
    for (step, jitter) in [(1e-30, 0.0), (f32::from_bits(1), 0.99)] {
        let calls = Cell::new(0);
        let count = |_, e| {
            calls.set(calls.get() + 1);
            e
        };
        let t = m.march(&ray, inf, step, jitter, &r, count).unwrap().1;
        assert!(close(t, (-0.1f32 * 3.0).exp(), 0.01), "{t}");
        // Many short steps, not one long one that happens to be exact in a uniform box.
        assert!(
            (MAX_STEPS / 2..=MAX_STEPS).contains(&calls.get()),
            "{}",
            calls.get()
        );
    }
}
