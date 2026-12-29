// Expected values come from the standard library, independently of `math::portable`.
#![allow(clippy::disallowed_methods)]

use std::cell::Cell;

use symplect3d::backend::{ComputeBackend, CpuRayonBackend};
use symplect3d::color::linear_to_srgb_channel;
use symplect3d::glam::Vec3;
use symplect3d::material::LightingRig;
use symplect3d::math::{fbm3, smoothstep, Ray};
use symplect3d::medium::{
    optical_depth, optical_depth_sweep, pixel_jitter, DensityGrid, Medium, MAX_STEPS,
};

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
    let one = run(1);
    assert_eq!(run(4), one);
    assert_eq!(run(11), one);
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

fn fnv(hash: &mut u64, values: impl IntoIterator<Item = f32>) {
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3);
        }
    }
}

/// Soft balls in a mostly empty box, made with arithmetic and square roots only.
fn cloudlets() -> DensityGrid {
    let mut next = numbers(7);
    let balls: Vec<(Vec3, f32)> = (0..14)
        .map(|_| {
            let centre = Vec3::new(next(), next(), next()) * Vec3::new(7.2, 3.6, 6.0);
            (centre, 0.15 + 0.6 * next())
        })
        .collect();
    grid(Vec3::new(-3.6, -1.8, -3.0), 0.15, [48, 24, 40], |p| {
        let q = p + Vec3::new(3.6, 1.8, 3.0);
        balls
            .iter()
            .map(|&(centre, radius)| 9.0 * (1.0 - q.distance(centre) / radius).max(0.0))
            .sum()
    })
}

/// The expected values are those of the walk that reads every sample, as released in 0.3.0.
#[test]
fn empty_space_keeps_the_bits_of_every_march_and_optical_depth() {
    let density = cloudlets();
    let empty = density.data().iter().filter(|&&v| v == 0.0).count();
    assert!(empty * 4 > 3 * density.data().len(), "{empty}");

    let mut depth_hash = 0xcbf2_9ce4_8422_2325;
    let sun = Vec3::new(-0.8, 0.4, -0.16);
    let solid = |p: Vec3| if p.y < -1.2 { 0.25 } else { 0.0 };
    let to_sun = optical_depth(&density, sun, solid, &CpuRayonBackend).unwrap();
    fnv(&mut depth_hash, to_sun.data().iter().copied());
    for dir in [Vec3::Y, Vec3::X, -Vec3::Z, Vec3::new(1.0, -1.0, 1.0)] {
        let depth = optical_depth(&density, dir, |_| 0.0, &CpuRayonBackend).unwrap();
        fnv(&mut depth_hash, depth.data().iter().copied());
    }

    let m = medium(&density, &to_sun);
    let mut march_hash = 0xcbf2_9ce4_8422_2325;
    let calls = Cell::new(0u32);
    let mut next = numbers(8);
    for n in 0..5000 {
        let mut point = || Vec3::new(next(), next(), next()) * 2.0 - 1.0;
        let origin = point() * 6.0;
        let target = point() * Vec3::new(3.6, 1.8, 3.0);
        // Every seventh ray runs along an axis.
        let dir = if n % 7 == 0 {
            [Vec3::X, Vec3::Y, Vec3::Z][n / 7 % 3]
        } else {
            (target - origin).normalize()
        };
        let origin = if n % 7 == 0 {
            target - dir * 6.0
        } else {
            origin
        };
        let step = [0.02, 0.075, 0.15, 0.6][n % 4];
        let t_max = if n % 3 == 0 {
            12.0 * next()
        } else {
            f32::INFINITY
        };
        let count = |_: Vec3, extinction: f32| {
            calls.set(calls.get() + 1);
            extinction
        };
        let (light, through) = m
            .march(
                &Ray { origin, dir },
                t_max,
                step,
                pixel_jitter(n as u32, 3),
                &rig(),
                count,
            )
            .unwrap();
        fnv(&mut march_hash, [light.x, light.y, light.z, through]);
    }
    assert_eq!(
        (calls.get(), march_hash, depth_hash),
        (23135, 0x07a6_44ba_7cdf_028c, 0xdad4_5030_5a35_0f97),
        "{} {march_hash:#x} {depth_hash:#x}",
        calls.get()
    );
}

/// Directions along the axes, along diagonals, oblique and nearly along a face.
const DIRECTIONS: [Vec3; 10] = [
    Vec3::X,
    Vec3::Y,
    Vec3::Z,
    Vec3::NEG_X,
    Vec3::NEG_Y,
    Vec3::NEG_Z,
    Vec3::ONE,
    Vec3::new(-0.8, 0.4, -0.16),
    Vec3::new(0.3, 0.8, -0.2),
    Vec3::new(1.0, -0.02, 0.0),
];

#[test]
fn a_sweep_of_a_uniform_box_is_exact() {
    let density = uniform();
    let flat = grid(Vec3::ZERO, 0.5, [1, 23, 1], |_| SIGMA);
    let plank = grid(Vec3::ZERO, 0.5, [31, 1, 2], |_| SIGMA);
    for g in [density, flat, plank] {
        for dir in DIRECTIONS {
            let exact = optical_depth(&g, dir, |_| 0.0, &CpuRayonBackend).unwrap();
            let swept = optical_depth_sweep(&g, dir * 3.0, |_| 0.0, &CpuRayonBackend).unwrap();
            assert_eq!(swept.dims(), g.dims());
            assert_eq!(swept.origin(), g.origin());
            for (c, (&a, &b)) in swept.data().iter().zip(exact.data()).enumerate() {
                assert!(close(a, b, 2e-5), "{:?} {dir} cell {c}: {a} {b}", g.dims());
            }
        }
    }
}

/// Along an axis the trilinear density is linear between two centres, so the integral from a
/// centre is a sum of trapezoids and the value of the last cell over its outer half.
#[test]
fn a_sweep_along_an_axis_is_the_sum_of_trapezoids() {
    let g = cloudlets();
    let dims = g.dims();
    let strides = [1, dims[0], dims[0] * dims[1]];
    for (n, dir) in DIRECTIONS[..6].iter().enumerate() {
        let (axis, back) = (n % 3, n >= 3);
        let swept = optical_depth_sweep(&g, *dir, |_| 0.0, &CpuRayonBackend).unwrap();
        for (c, &depth) in swept.data().iter().enumerate() {
            let at = c / strides[axis] % dims[axis];
            // The cells from this one to the face that the light enters.
            let last = if back { at } else { dims[axis] - 1 - at };
            let value = |step: usize| {
                let cell = if back {
                    c - step * strides[axis]
                } else {
                    c + step * strides[axis]
                };
                f64::from(g.data()[cell])
            };
            let sum: f64 = (0..last).map(|s| 0.5 * (value(s) + value(s + 1))).sum();
            let exact = (f64::from(g.cell()) * (sum + 0.5 * value(last))).min(100.0) as f32;
            assert!(
                (depth - exact).abs() <= 2e-5 * (1.0 + exact),
                "{dir} cell {c}: {depth} {exact}"
            );
        }
    }
}

/// Root mean square of the differences, in units of the root mean square of `exact`.
fn relative_rms(approximate: &DensityGrid, exact: &DensityGrid) -> f32 {
    let mut error = 0.0;
    let mut size = 0.0;
    for (&a, &b) in approximate.data().iter().zip(exact.data()) {
        error += (a - b) * (a - b);
        size += b * b;
    }
    (error / size).sqrt()
}

#[test]
fn a_sweep_of_a_smooth_cloud_is_within_two_percent_of_the_integral() {
    let g = grid(Vec3::splat(-1.0), 1.0 / 24.0, [48, 48, 48], |p| {
        let body = 1.0 - smoothstep(0.3, 1.0, p.length());
        3.0 * body * (0.4 + fbm3(p * 2.5, 3))
    });
    for dir in DIRECTIONS {
        let exact = optical_depth(&g, dir, |_| 0.0, &CpuRayonBackend).unwrap();
        let swept = optical_depth_sweep(&g, dir, |_| 0.0, &CpuRayonBackend).unwrap();
        let error = relative_rms(&swept, &exact);
        assert!(error < 0.02, "{dir}: {error}");
    }
}

#[test]
fn a_sweep_adds_a_solid_to_its_own_cell_only() {
    let g = cloudlets();
    let wall = |p: Vec3| {
        if p.x > 0.0 {
            f32::INFINITY
        } else if p.y < -1.0 {
            0.25
        } else {
            0.0
        }
    };
    let dir = Vec3::new(0.8, 0.4, -0.16);
    let open = optical_depth_sweep(&g, dir, |_| 0.0, &CpuRayonBackend).unwrap();
    let shaded = optical_depth_sweep(&g, dir, wall, &CpuRayonBackend).unwrap();
    let [nx, ny, _] = g.dims();
    for (c, (&a, &b)) in shaded.data().iter().zip(open.data()).enumerate() {
        let index = Vec3::new(
            (c % nx) as f32,
            (c / nx % ny) as f32,
            (c / (nx * ny)) as f32,
        );
        let solid = wall(g.origin() + (index + 0.5) * g.cell());
        assert_eq!(a.to_bits(), (b + solid).min(100.0).to_bits(), "cell {c}");
    }
}

#[test]
fn a_sweep_has_the_same_bits_with_any_number_of_threads() {
    let g = cloudlets();
    let solid = |p: Vec3| if p.y < -1.2 { 0.25 } else { 0.0 };
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut hash = 0xcbf2_9ce4_8422_2325;
            for dir in DIRECTIONS {
                let depth = optical_depth_sweep(&g, dir, solid, &CpuRayonBackend).unwrap();
                fnv(&mut hash, depth.data().iter().copied());
            }
            hash
        })
    };
    let one = run(1);
    assert_eq!(run(4), one);
    assert_eq!(run(11), one);
    // The same bits on every platform.
    assert_eq!(one, 0xb6b3_3be1_cb93_cf2c, "{one:#x}");
}

#[test]
fn a_sweep_rejects_what_the_integral_rejects() {
    let g = uniform();
    let run = |g: &DensityGrid, dir: Vec3, shadow: f32| {
        optical_depth_sweep(g, dir, |_| shadow, &CpuRayonBackend).map(|d| d.data().to_vec())
    };
    for dir in [
        Vec3::ZERO,
        Vec3::splat(f32::NAN),
        Vec3::splat(f32::INFINITY),
    ] {
        assert!(run(&g, dir, 0.0).is_err(), "{dir}");
    }
    for shadow in [-1.0, f32::NAN] {
        assert!(run(&g, Vec3::Y, shadow).is_err(), "{shadow}");
    }
    for dir in [Vec3::splat(1e30), Vec3::splat(1e-40), -Vec3::splat(1e-40)] {
        assert!(run(&g, dir, 0.0).is_ok(), "{dir}");
    }
    let full = grid(Vec3::ZERO, 1.0, [2, 2, 2], |_| f32::MAX);
    assert!(run(&full, Vec3::ONE, 0.0)
        .unwrap()
        .iter()
        .all(|&v| v == 100.0));
    // The diagonal of this box is longer than f32 can say, but its edges are not.
    let huge = DensityGrid::new(Vec3::ZERO, 1.5e38, [2; 3], vec![0.0; 8]).unwrap();
    assert_eq!(
        run(&huge, Vec3::ONE, 0.0),
        Err("the path through the grid is too long for f32")
    );
    assert_eq!(run(&huge, Vec3::X, 0.0), Ok(vec![0.0; 8]));
}

#[test]
fn a_sweep_averages_long_paths_before_it_caps_them() {
    let g = grid(Vec3::ZERO, 1.0, [4, 2, 1], |_| 40.0);
    let dir = Vec3::new(1.0, 0.25, 0.0);
    let swept = optical_depth_sweep(&g, dir, |_| 0.0, &CpuRayonBackend).unwrap();
    // The centre (0.5, 1.5, 0.5) leaves by the top, half a cell up, after sqrt(17) / 2 m.
    // Its neighbour rays are longer than 100.
    let expected = 40.0 * 17.0_f32.sqrt() / 2.0;
    let depth = swept.data()[4];
    assert!(close(depth, expected, 1e-5), "{depth} {expected}");
    assert!(swept.data().iter().all(|&d| d <= 100.0));
}
