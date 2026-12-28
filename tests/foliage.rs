//! Outlines, veins and translucency of leaves, checked against independent calculations.
// The expected values come from the standard library, apart from the code under test.
#![allow(clippy::disallowed_methods)]
use symplect3d::foliage::{Blade, LeafShape, Translucency};
use symplect3d::glam::Vec3;
use symplect3d::leaf::Leaf;

const SHAPES: [LeafShape; 4] = [
    LeafShape::Maple,
    LeafShape::Ginkgo,
    LeafShape::Camphor,
    LeafShape::Bamboo,
];

fn blade(shape: LeafShape) -> Blade {
    Blade::new(shape, &shape.leaf()).unwrap()
}

#[test]
fn outlines_fill_the_length_and_width_of_their_preset_within_one_percent() {
    let presets = [Leaf::MAPLE, Leaf::GINKGO, Leaf::CAMPHOR, Leaf::BAMBOO];
    for (shape, preset) in SHAPES.into_iter().zip(presets) {
        assert_eq!(shape.leaf(), preset);
        let blade = blade(shape);
        let half = [0.5 * preset.length, 0.5 * preset.width];
        for axis in 0..2 {
            for side in [-1.0_f32, 1.0] {
                // The nearest the outline comes to a line across the given side.
                let nearest = |at: f32| {
                    (-8000..=8000)
                        .map(|k| {
                            let along = k as f32 / 8000.0 * 1.2 * half[1 - axis];
                            let mut p = [along; 2];
                            p[axis] = side * at;
                            blade.outline(p[0], p[1])
                        })
                        .fold(f32::INFINITY, f32::min)
                };
                assert!(
                    nearest(0.99 * half[axis]) < 0.0,
                    "{shape:?} {axis} {side}: short"
                );
                for beyond in [1.01, 1.1, 1.5] {
                    let d = nearest(beyond * half[axis]);
                    assert!(d > 0.0, "{shape:?} {axis} {side}: sticks out at {beyond}");
                }
            }
        }
    }
}

/// Both halves are mirror images to the last bit, so the tolerance is zero.
#[test]
fn blades_are_mirror_images_across_the_midrib() {
    for shape in SHAPES {
        let blade = blade(shape).bent(0.3, 0.2).unwrap();
        let Leaf { length, width, .. } = shape.leaf();
        for i in -40..=40 {
            for k in 1..=40 {
                let (x, z) = (i as f32 / 70.0 * length, k as f32 / 70.0 * width);
                assert_eq!(blade.outline(x, z), blade.outline(x, -z));
                assert_eq!(blade.vein(x, z), blade.vein(x, -z));
                let (p, q) = (Vec3::new(x, 0.001, z), Vec3::new(x, 0.001, -z));
                assert_eq!(blade.distance(p), blade.distance(q));
            }
        }
    }
}

/// Steepest secant between neighbors on a regular grid around the blade, and the number of
/// points of the grid.
fn steepest(blade: &Blade, leaf: Leaf, rise: f32) -> (f32, usize) {
    let low = Vec3::new(-0.65 * leaf.length, -rise, -0.65 * leaf.width);
    let size = Vec3::new(1.3 * leaf.length, 2.0 * rise, 1.3 * leaf.width);
    let [nx, ny, nz] = [60_usize, 45, 50];
    let cell = size / Vec3::new(nx as f32, ny as f32, nz as f32);
    let at = |i: usize, j: usize, k: usize| low + cell * Vec3::new(i as f32, j as f32, k as f32);
    let mut values = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                values.push(blade.distance(at(i, j, k)));
            }
        }
    }
    let mut steepest = 0.0_f32;
    for i in 1..nx - 1 {
        for j in 1..ny - 1 {
            for k in 1..nz - 1 {
                let here = values[(i * ny + j) * nz + k];
                // The 13 directions to the 26 neighbors, without their opposites.
                for n in 14..27_usize {
                    let (a, b, c) = (i + n / 9 - 1, j + n / 3 % 3 - 1, k + n % 3 - 1);
                    let way = at(a, b, c) - at(i, j, k);
                    let rise = (values[(a * ny + b) * nz + c] - here).abs();
                    steepest = steepest.max(rise / way.length());
                }
            }
        }
    }
    (steepest, values.len())
}

/// The documented bound of the Lipschitz constant is 1.
#[test]
fn distances_are_never_steeper_than_one() {
    for shape in SHAPES {
        let leaf = shape.leaf();
        for (camber, fold) in [(0.0, 0.0), (0.25, 0.3), (-0.6, 1.0)] {
            let bent = blade(shape).bent(camber, fold).unwrap();
            let rise: f32 = 0.5 * leaf.length * camber.abs() + 0.5 * leaf.width * fold;
            let (slope, points) = steepest(&bent, leaf, rise.max(0.1 * leaf.width));
            assert!(points >= 100_000);
            println!("{shape:?} camber {camber} fold {fold}: {slope} at {points} points");
            assert!(slope <= 1.0 + 1e-3, "{shape:?} {camber} {fold}: {slope}");
            // A flat blade is an exact distance. A bent one reaches the bound only where its
            // outline runs across the steepest slope.
            assert!(camber != 0.0 || slope > 0.999, "{shape:?}: {slope}");
        }
    }
}

/// Points of the outline, found by bisecting its sign along fine lines of both directions.
fn boundary(blade: &Blade, half: [f32; 2]) -> Vec<[f32; 2]> {
    let mut points = Vec::new();
    for axis in 0..2 {
        let other = 1 - axis;
        for line in 0..=600 {
            let across = (line as f32 / 300.0 - 1.0) * half[other];
            let at = |t: f32| {
                let mut p = [across; 2];
                p[axis] = t;
                p
            };
            let inside = |t: f32| blade.outline(at(t)[0], at(t)[1]) < 0.0;
            let step = 2.2 * half[axis] / 400.0;
            let mut last = (-1.1 * half[axis], false);
            for k in 1..=400 {
                let t = -1.1 * half[axis] + step * k as f32;
                let now = inside(t);
                if now != last.1 {
                    let (mut a, mut b) = (last.0, t);
                    for _ in 0..20 {
                        let middle = 0.5 * (a + b);
                        if inside(middle) == last.1 {
                            a = middle;
                        } else {
                            b = middle;
                        }
                    }
                    points.push(at(0.5 * (a + b)));
                }
                last = (t, now);
            }
        }
    }
    points
}

#[test]
fn flat_blades_report_the_distance_to_their_outline() {
    for shape in SHAPES {
        let blade = blade(shape);
        let leaf = shape.leaf();
        let half = [0.5 * leaf.length, 0.5 * leaf.width];
        let edge = boundary(&blade, half);
        assert!(edge.len() > 1000);
        let mut worst = 0.0_f32;
        for i in 0..=40 {
            for k in 0..=40 {
                let x = (i as f32 / 20.0 - 1.0) * 1.4 * half[0];
                let z = (k as f32 / 20.0 - 1.0) * 1.4 * half[1];
                let nearest = edge
                    .iter()
                    .map(|&[a, b]| (x - a) * (x - a) + (z - b) * (z - b))
                    .fold(f32::INFINITY, f32::min)
                    .sqrt();
                let flat = if blade.outline(x, z) < 0.0 {
                    -nearest
                } else {
                    nearest
                };
                for y in [0.0_f32, 0.002, -0.05] {
                    // The exact distance to a prism of the thickness of the leaf.
                    let through: f32 = y.abs() - 0.5 * leaf.thickness;
                    let out = (flat.max(0.0), through.max(0.0));
                    let exact = flat.max(through).min(0.0) + (out.0 * out.0 + out.1 * out.1).sqrt();
                    worst = worst.max((blade.distance(Vec3::new(x, y, z)) - exact).abs());
                }
            }
        }
        println!("{shape:?}: {} of the length", worst / leaf.length);
        assert!(worst < 0.01 * leaf.length, "{shape:?}: {worst}");
    }
}

#[test]
fn veins_stay_on_the_blade_and_the_midrib_thins_toward_the_tip() {
    for shape in SHAPES {
        let blade = blade(shape);
        let Leaf { length, width, .. } = shape.leaf();
        let mut on_veins = 0;
        for i in -200..=200 {
            for k in 0..=100 {
                let (x, z) = (i as f32 / 400.0 * length, k as f32 / 200.0 * width);
                let vein = blade.vein(x, z);
                if vein.distance < 0.5 * vein.half_width {
                    on_veins += 1;
                    let out = blade.outline(x, z);
                    assert!(out < 0.01 * length, "{shape:?} ({x}, {z}): {out}");
                }
            }
        }
        assert!(on_veins > 100, "{shape:?}: {on_veins}");
        if shape != LeafShape::Ginkgo {
            let [near, far] = [-0.2, 0.3].map(|x| blade.vein(x * length, 0.0));
            assert!(near.distance < 1e-6 && far.distance < 1e-6, "{shape:?}");
            assert!(near.half_width > far.half_width, "{shape:?}");
        }
    }
}

#[test]
fn blades_reject_bad_sizes_and_bends() {
    let leaf = Leaf::MAPLE;
    for bad in [0.0, -0.01, f32::NAN, f32::INFINITY, 1e30] {
        for leaf in [
            Leaf {
                length: bad,
                ..leaf
            },
            Leaf { width: bad, ..leaf },
        ] {
            assert!(Blade::new(LeafShape::Maple, &leaf).is_err(), "{bad}");
        }
    }
    let thick = Leaf {
        thickness: -1.0,
        ..leaf
    };
    assert!(Blade::new(LeafShape::Maple, &thick).is_err());
    let flat = blade(LeafShape::Maple);
    for (camber, fold) in [(f32::NAN, 0.0), (0.0, f32::INFINITY), (2.1, 0.0)] {
        assert!(flat.clone().bent(camber, fold).is_err());
    }
    assert!(flat.distance(Vec3::new(f32::NAN, 0.0, 0.0)).is_nan());
    assert!(flat.outline(0.0, f32::NAN).is_nan());
}

/// Every preset at a grid of angles, veins, wetness and thickness.
#[test]
fn a_blade_never_returns_more_light_than_it_receives() {
    let directions: Vec<Vec3> = (-10..=10)
        .map(|k| {
            let y = k as f32 / 10.0;
            Vec3::new((1.0 - y * y).sqrt(), y, 0.0)
        })
        .collect();
    // Without absorption and with all or nothing scattered the sum is largest.
    let clear = [0.0, 1.0].map(|scatter| Translucency {
        absorption: Vec3::ZERO,
        scatter,
        thickness: 0.2e-3,
    });
    let presets = [Translucency::GREEN, Translucency::YELLOW, Translucency::RED];
    for blade in presets.into_iter().chain(clear) {
        for &light in &directions {
            for &view in &directions {
                for (vein, wet) in [(0.0, false), (0.5, true), (1.0, false), (0.0, true)] {
                    let split = blade.split(Vec3::Y, light, view, vein, wet).unwrap();
                    let (r, t) = (split.reflectance, split.transmittance);
                    for c in 0..3 {
                        assert!(r[c] >= 0.0 && t[c] >= 0.0, "{r} {t}");
                        assert!(r[c] + t[c] <= 1.0, "{r} + {t}");
                    }
                    // The same from the other side of the blade.
                    let flipped = blade.split(Vec3::NEG_Y, light, view, vein, wet);
                    assert_eq!(flipped, Some(split));
                    let under = blade.split(Vec3::Y, -light, -view, vein, wet);
                    assert_eq!(under, Some(split));
                }
            }
        }
    }
}

#[test]
fn light_through_a_blade_follows_beer_and_lambert() {
    for preset in [Translucency::GREEN, Translucency::YELLOW, Translucency::RED] {
        let through = |thickness: f32, vein: f32| {
            let blade = Translucency {
                thickness,
                ..preset
            };
            let split = blade.split(Vec3::Y, Vec3::Y, Vec3::Y, vein, false);
            split.unwrap().transmittance
        };
        // Head-on, two surfaces of Fresnel 0.034 and the share that is not turned back.
        let entering = (1.0 - 0.034_f64) * (1.0 - 0.034);
        let mut last = Vec3::ONE;
        for step in 0..=20 {
            let thickness = step as f32 * 5e-5;
            let t = through(thickness, 0.0);
            for c in 0..3 {
                let pass = (-f64::from(preset.absorption[c]) * f64::from(thickness)).exp();
                let expected = entering * (1.0 - f64::from(preset.scatter)) * pass;
                assert!((f64::from(t[c]) / expected - 1.0).abs() < 1e-5, "{t}");
                assert!(t[c] < last[c], "{t} after {last}");
            }
            last = t;
        }
        // A vein is three times as thick as the blade.
        let (on, thick) = (through(1e-4, 1.0), through(3e-4, 0.0));
        assert!((on - thick).abs().max_element() < 1e-6, "{on} {thick}");
    }
    let green = Translucency::GREEN;
    let split = |wet| green.split(Vec3::Y, Vec3::Y, Vec3::Y, 0.0, wet).unwrap();
    assert!(split(true).transmittance.y > split(false).transmittance.y);
    assert!(split(true).reflectance.y < split(false).reflectance.y);
}

#[test]
fn translucency_rejects_bad_input() {
    let green = Translucency::GREEN;
    let up = Vec3::Y;
    for bad in [Vec3::ZERO, Vec3::NAN, Vec3::INFINITY] {
        assert_eq!(green.split(bad, up, up, 0.0, false), None);
        assert_eq!(green.split(up, bad, up, 0.0, false), None);
        assert_eq!(green.split(up, up, bad, 0.0, false), None);
    }
    for vein in [-0.1, 1.1, f32::NAN] {
        assert_eq!(green.split(up, up, up, vein, false), None);
    }
    for blade in [
        Translucency {
            scatter: 1.5,
            ..green
        },
        Translucency {
            thickness: -1.0,
            ..green
        },
        Translucency {
            absorption: Vec3::new(-1.0, 0.0, 0.0),
            ..green
        },
    ] {
        assert_eq!(blade.split(up, up, up, 0.0, false), None);
    }
}

#[test]
fn normals_of_a_blade_stand_on_its_middle_surface() {
    for shape in SHAPES {
        let leaf = shape.leaf();
        let flat = blade(shape);
        assert_eq!(flat.normal(0.3 * leaf.length, 0.2 * leaf.width), Vec3::Y);
        for (camber, fold) in [(0.25_f32, 0.3_f32), (-0.6, 1.0)] {
            let bent = blade(shape).bent(camber, fold).unwrap();
            let mut compared = 0;
            for i in -20..=20 {
                for k in -20..=20 {
                    let (x, z) = (i as f32 / 40.0 * leaf.length, k as f32 / 40.0 * leaf.width);
                    let n = bent.normal(x, z);
                    assert!((n.length() - 1.0).abs() < 1e-6, "{n}");
                    let mirrored = bent.normal(x, -z);
                    assert_eq!(mirrored, Vec3::new(n.x, n.y, -n.z));
                    // Well inside the face, away from the outline and the fold.
                    let h = 2e-4;
                    if flat.outline(x, z) > -2.0 * h || z.abs() < 2.0 * h {
                        continue;
                    }
                    // Above the upper face by more than the step, so both sides stay above it.
                    let half = 0.5 * leaf.length;
                    let middle = camber * x * x / half + fold * z.abs();
                    let p = Vec3::new(x, middle + 5.0 * h, z);
                    let slope = |d: Vec3| bent.distance(p + d * h) - bent.distance(p - d * h);
                    let gradient = Vec3::new(slope(Vec3::X), slope(Vec3::Y), slope(Vec3::Z));
                    let gradient = gradient.normalize();
                    assert!(
                        n.dot(gradient) > 0.999,
                        "{shape:?} ({x}, {z}): {n} {gradient}"
                    );
                    compared += 1;
                }
            }
            assert!(compared > 50, "{shape:?}: {compared}");
            for far in [1.0, 1e30, f32::INFINITY] {
                assert!(bent.normal(far, far).is_finite());
                assert!(bent.normal(-far, -far).is_finite());
                // Beyond the tip the slope stays that of the tip.
                assert_eq!(bent.normal(far, 0.0), bent.normal(0.5 * leaf.length, 0.0));
            }
            assert!(bent.normal(f32::NAN, 0.0).is_nan());
        }
    }
}
