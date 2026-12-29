//! The layered BSDF: white furnace, reciprocity, sampling density and limits.
use glam::Vec3;
use rayon::prelude::*;
use symplect3d::material::{Bsdf, Material};
use symplect3d::math::portable::{cos, sin};
use symplect3d::math::{hash_u32, Ray};
use symplect3d::refraction::ClearMedium;

const TAU: f32 = std::f32::consts::TAU;

/// The unit direction with cosine `mu` to +Y, `turn` radians around it.
fn above(mu: f32, turn: f32) -> Vec3 {
    let s = (1.0 - mu * mu).max(0.0).sqrt();
    Vec3::new(s * cos(turn), mu, s * sin(turn))
}

/// Uniform numbers of a hashed counter.
fn random(seed: u32, i: u32) -> f32 {
    let x = hash_u32(hash_u32(seed).wrapping_add(i));
    (x >> 8) as f32 / 16_777_216.0
}

/// A unit direction anywhere on the sphere.
fn anywhere(seed: u32, i: u32) -> Vec3 {
    let z = 2.0 * random(seed, 2 * i) - 1.0;
    let y = above(z, TAU * random(seed, 2 * i + 1));
    Vec3::new(y.x, y.y, y.z)
}

/// The digits of `i` in `base`, mirrored behind the point.
fn radical_inverse(mut i: u32, base: u32) -> f32 {
    let (mut x, mut digit) = (0.0, 1.0 / base as f32);
    while i > 0 {
        x += (i % base) as f32 * digit;
        digit /= base as f32;
        i /= base;
    }
    x
}

/// Point `i` of `n` of the Hammersley set, the lobe number first.
fn point(i: u32, n: u32) -> Vec3 {
    Vec3::new(
        (i as f32 + 0.5) / n as f32,
        radical_inverse(i, 2),
        radical_inverse(i, 3),
    )
}

/// The share of the light of a white environment that the surface sends to `wo`, estimated
/// from `n` samples of [Bsdf::sample]. Light that crossed a solid boundary is weighted back
/// by the squared index, see [Bsdf].
fn furnace(bsdf: &Bsdf, wo: Vec3, n: u32) -> Vec3 {
    let normal = Vec3::Y;
    let mut sum = [0.0_f64; 3];
    for i in 0..n {
        let Some(s) = bsdf.sample(normal, wo, point(i, n)) else {
            continue;
        };
        let crossed = s.wi.dot(normal) * wo.dot(normal) < 0.0;
        let scale = if crossed && !bsdf.thin_walled {
            let eta = bsdf.ior.clamp(1.01, 2.5);
            let eta = if wo.dot(normal) > 0.0 { eta } else { 1.0 / eta };
            eta * eta
        } else {
            1.0
        };
        for (c, total) in sum.iter_mut().enumerate() {
            *total += f64::from(s.weight[c] * scale);
        }
    }
    let count = f64::from(n);
    Vec3::new(
        (sum[0] / count) as f32,
        (sum[1] / count) as f32,
        (sum[2] / count) as f32,
    )
}

/// White materials of every kind of lobe, with the name of each.
fn white_materials() -> Vec<(String, Bsdf)> {
    let mut all = Vec::new();
    let bases = [
        ("metal", 1.0, 0.0, false),
        ("dielectric", 0.0, 0.0, false),
        ("half metal", 0.5, 0.0, false),
        ("glass", 0.0, 1.0, false),
        ("thin glass", 0.0, 1.0, true),
        ("half glass", 0.3, 0.5, false),
    ];
    // (anisotropy, layers, coat, sheen): every layer with and without anisotropy.
    let layers = [
        (0.0, "bare", 0.0, 0.0),
        (0.0, "coat", 1.0, 0.0),
        (0.0, "sheen", 0.0, 1.0),
        (0.6, "bare", 0.0, 0.0),
        (-1.0, "coat and sheen", 0.7, 0.6),
    ];
    for (base, metallic, transmission, thin_walled) in bases {
        for roughness in [0.0, 0.15, 0.4, 0.6, 0.8, 1.0] {
            for (anisotropy, layer, clearcoat, sheen) in layers {
                let bsdf = Bsdf {
                    metallic,
                    transmission,
                    thin_walled,
                    roughness,
                    anisotropy,
                    clearcoat,
                    sheen_color: Vec3::splat(sheen),
                    ..Bsdf::default()
                };
                let name = format!("{base} r={roughness} a={anisotropy} {layer}");
                all.push((name, bsdf));
            }
        }
    }
    // Other indices, rough diffuse, rough coats and the narrowest and widest sheen.
    for ior in [1.0, 1.005, 1.05, 1.33, 2.0, 2.5] {
        for roughness in [0.1, 0.35, 0.7, 1.0] {
            for transmission in [0.0, 1.0] {
                let bsdf = Bsdf {
                    ior,
                    roughness,
                    transmission,
                    ..Bsdf::default()
                };
                let name = format!("ior={ior} r={roughness} t={transmission}");
                all.push((name, bsdf));
            }
        }
    }
    for rough in [0.0, 0.5, 1.0] {
        for sheen_roughness in [0.07, 0.3, 1.0] {
            let bsdf = Bsdf {
                diffuse_roughness: 1.0,
                roughness: rough,
                sheen_color: Vec3::ONE,
                sheen_roughness,
                clearcoat: 0.5,
                clearcoat_roughness: rough,
                clearcoat_ior: 2.2,
                ..Bsdf::default()
            };
            let name = format!("rough layers r={rough} sheen {sheen_roughness}");
            all.push((name, bsdf));
        }
    }
    for (name, bsdf) in [
        ("cotton", Bsdf::cotton(Vec3::ONE)),
        ("silk", Bsdf::silk(Vec3::ONE)),
        ("wool", Bsdf::wool(Vec3::ONE)),
        ("velvet", Bsdf::velvet(Vec3::ONE)),
    ] {
        all.push((name.to_string(), bsdf));
    }
    all
}

#[test]
fn a_white_surface_never_returns_more_light_than_it_gets() {
    let angles = [
        (1.0, 0.0),
        (0.73, 0.4),
        (0.45, 1.3),
        (0.21, 0.8),
        (0.08, 1.6),
        (0.02, 2.9),
        // From behind: black for opaque solids, the inside of glass.
        (-0.9, 0.3),
        (-0.6, 1.1),
        (-0.15, 2.0),
        (-0.005, 0.7),
    ];
    let cases: Vec<_> = white_materials();
    let results: Vec<(f32, String)> = cases
        .par_iter()
        .flat_map_iter(|(name, bsdf)| {
            angles.iter().map(move |&(mu, turn)| {
                let got = furnace(bsdf, above(mu, turn), 8192).max_element();
                (got, format!("{name} mu={mu} turn={turn}"))
            })
        })
        .collect();
    let worst = results
        .iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("cases");
    println!(
        "largest of {} furnaces: {} {}",
        results.len(),
        worst.0,
        worst.1
    );
    let over: Vec<_> = results
        .iter()
        .filter(|r| r.0.is_nan() || r.0 > 1.005)
        .collect();
    assert!(over.is_empty(), "{} over: {over:#?}", over.len());
}

/// Material `n` with parameters anywhere in their ranges, often at their ends.
fn any_material(n: u32) -> (Bsdf, Vec3) {
    let r = |i| random(1000 + n, i);
    let pick = |i| ((r(i) - 0.15) / 0.7).clamp(0.0, 1.0);
    let mut b = Bsdf {
        roughness: pick(0),
        ior: 1.0 + 1.6 * r(1) * r(1),
        ..Bsdf::default()
    };
    match n % 5 {
        0 => {
            b.metallic = 1.0;
            b.anisotropy = 2.0 * pick(2) - 1.0;
        }
        1 => {
            b.diffuse_roughness = pick(2);
            b.metallic = if r(3) < 0.5 { 0.0 } else { r(4) };
            b.anisotropy = if r(5) < 0.5 { 0.0 } else { r(6) };
        }
        2 => b.transmission = 1.0,
        3 => {
            b.transmission = pick(2);
            b.thin_walled = true;
            b.anisotropy = if r(5) < 0.5 { 0.0 } else { r(6) };
        }
        _ => {
            b.transmission = if r(7) < 0.6 { 0.0 } else { r(8) };
            b.clearcoat = pick(2);
            b.clearcoat_roughness = pick(4);
            b.clearcoat_ior = 1.0 + 1.5 * r(9);
            b.sheen_color = Vec3::splat(pick(10));
            b.sheen_roughness = r(11);
            b.anisotropy = if r(5) < 0.5 { 0.0 } else { 2.0 * r(6) - 1.0 };
        }
    }
    // Half of the angles are near grazing. Glass is also seen from inside.
    let x: f32 = r(12);
    let mut mu = if r(13) < 0.5 { x * x } else { x }.max(0.005);
    if b.transmission > 0.0 && r(14) < 0.5 {
        mu = -mu;
    }
    (b, above(mu, TAU * r(15)))
}

#[test]
fn random_materials_between_the_table_nodes_gain_no_light() {
    let results: Vec<(f32, u32)> = (0..1000_u32)
        .into_par_iter()
        .map(|n| {
            let (bsdf, wo) = any_material(n);
            (furnace(&bsdf, wo, 1 << 12).max_element(), n)
        })
        .collect();
    let worst = results
        .iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("cases");
    let (bsdf, wo) = any_material(worst.1);
    println!(
        "largest of {} random furnaces: {} {wo} {bsdf:?}",
        results.len(),
        worst.0
    );
    assert!(worst.0 <= 1.005, "{} {wo} {bsdf:?}", worst.0);
}

/// Views along the surface, down to where the surface stops carrying light and below.
#[test]
fn grazing_views_gain_no_light() {
    let cases = white_materials();
    let results: Vec<(f32, f32, String)> = cases
        .par_iter()
        .flat_map_iter(|(name, bsdf)| {
            [2e-6, 1e-4, 5e-4, 2e-3, -2e-6, -1e-4, -5e-4, -2e-3]
                .into_iter()
                .map(move |mu| {
                    let wo = above(mu, 0.5);
                    let mut largest = 0.0_f32;
                    for i in 0..4096 {
                        if let Some(s) = bsdf.sample(Vec3::Y, wo, point(i, 4096)) {
                            largest = largest.max(s.weight.max_element());
                        }
                    }
                    let got = furnace(bsdf, wo, 4096).max_element();
                    (got, largest, format!("{name} mu={mu}"))
                })
        })
        .collect();
    for (got, largest, name) in results {
        assert!(got <= 1.006, "{name}: {got}");
        assert!(largest <= 100.0, "{name}: weight {largest}");
    }
}

/// A sample that carries far more than its share shows as a firefly.
#[test]
fn no_sample_carries_an_outsized_weight() {
    let cases = [
        (1.0, 0.0, 1.5),
        (0.0, 0.0, 1.5),
        (0.0, 1.0, 1.05),
        (0.0, 1.0, 1.5),
        (0.0, 1.0, 2.4),
    ];
    let mut largest = 0.0_f32;
    for roughness in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0] {
        for (metallic, transmission, ior) in cases {
            let bsdf = Bsdf {
                roughness,
                metallic,
                transmission,
                ior,
                ..Bsdf::default()
            };
            for mu in [1.0, 0.7, 0.3, 0.1, 0.02, -0.9, -0.5, -0.1] {
                let wo = above(mu, 0.4);
                for i in 0..(1 << 14) {
                    if let Some(s) = bsdf.sample(Vec3::Y, wo, point(i, 1 << 14)) {
                        largest = largest.max(s.weight.max_element());
                    }
                }
            }
        }
    }
    println!("largest sample weight: {largest}");
    assert!(largest <= 50.0, "{largest}");
}

#[test]
fn multiple_scattering_keeps_rough_surfaces_bright() {
    // (name, material, share that must come back)
    let rough = |roughness: f32| Bsdf {
        roughness,
        metallic: 1.0,
        ..Bsdf::default()
    };
    let cases = [
        ("metal 0.8", rough(0.8), 0.98),
        ("metal 1.0", rough(1.0), 0.98),
        (
            "brushed metal",
            Bsdf {
                anisotropy: 0.8,
                ..rough(0.7)
            },
            0.95,
        ),
        (
            "plastic",
            Bsdf {
                metallic: 0.0,
                ..rough(0.8)
            },
            0.98,
        ),
        (
            "frosted glass",
            Bsdf {
                metallic: 0.0,
                transmission: 1.0,
                ..rough(0.8)
            },
            0.96,
        ),
        (
            "ice",
            Bsdf {
                metallic: 0.0,
                transmission: 1.0,
                ior: 1.31,
                ..rough(1.0)
            },
            0.96,
        ),
        (
            "frosted sheet",
            Bsdf {
                metallic: 0.0,
                transmission: 1.0,
                thin_walled: true,
                ..rough(0.9)
            },
            0.98,
        ),
    ];
    for (name, bsdf, floor) in cases {
        let mus: &[f32] = if bsdf.transmission > 0.0 && !bsdf.thin_walled {
            &[1.0, 0.6, 0.2, -1.0, -0.6, -0.2]
        } else {
            &[1.0, 0.6, 0.2]
        };
        for &mu in mus {
            let got = furnace(&bsdf, above(mu, 0.5), 32768);
            println!("{name} mu={mu}: {}", got.x);
            assert!(got.min_element() >= floor, "{name} mu={mu}: {got}");
        }
    }
}

/// The coat and the sheen lie outside, so they take nothing from light inside a solid.
#[test]
fn layers_take_no_light_from_the_inside_of_a_solid() {
    let glass = Bsdf {
        transmission: 1.0,
        roughness: 0.3,
        ..Bsdf::default()
    };
    let coated = Bsdf {
        clearcoat: 1.0,
        ..glass
    };
    let fibred = Bsdf {
        sheen_color: Vec3::ONE,
        ..glass
    };
    // Total internal reflection sends these back without ever reaching the layers.
    for mu in [-0.5, -0.2] {
        let wo = above(mu, 0.5);
        for bsdf in [coated, fibred] {
            let got = furnace(&bsdf, wo, 1 << 14).x;
            let bare = furnace(&glass, wo, 1 << 14).x;
            assert!(got > 0.9 * bare, "{mu}: {got} {bare} {bsdf:?}");
        }
    }
}

/// `∫ pdf dω` and `∫ f cos dω` over the sphere with a midpoint grid in cosine and azimuth.
fn integrate(bsdf: &Bsdf, wo: Vec3, z_steps: u32, turns: u32) -> (f64, Vec3) {
    let (mut density, mut value) = (0.0_f64, [0.0_f64; 3]);
    for i in 0..z_steps {
        let y = 2.0 * (i as f32 + 0.5) / z_steps as f32 - 1.0;
        for j in 0..turns {
            let wi = above(y, TAU * (j as f32 + 0.5) / turns as f32);
            density += f64::from(bsdf.pdf(Vec3::Y, wo, wi));
            let f = bsdf.eval(Vec3::Y, wo, wi);
            for (c, total) in value.iter_mut().enumerate() {
                *total += f64::from(f[c] * y.abs());
            }
        }
    }
    let area = 4.0 * std::f64::consts::PI / f64::from(z_steps * turns);
    (
        density * area,
        Vec3::new(
            (value[0] * area) as f32,
            (value[1] * area) as f32,
            (value[2] * area) as f32,
        ),
    )
}

/// Materials with lobes broad enough for a grid to resolve.
fn broad_materials() -> Vec<Bsdf> {
    let base = Bsdf {
        base_color: Vec3::new(0.9, 0.6, 0.3),
        roughness: 0.6,
        ..Bsdf::default()
    };
    vec![
        base,
        Bsdf {
            metallic: 1.0,
            anisotropy: 0.7,
            ..base
        },
        Bsdf {
            clearcoat: 1.0,
            clearcoat_roughness: 0.5,
            sheen_color: Vec3::splat(0.6),
            diffuse_roughness: 0.8,
            ..base
        },
        Bsdf {
            transmission: 1.0,
            ..base
        },
        Bsdf {
            transmission: 0.6,
            thin_walled: true,
            anisotropy: -0.5,
            ..base
        },
        Bsdf {
            metallic: 0.3,
            transmission: 0.5,
            clearcoat: 0.4,
            clearcoat_roughness: 0.6,
            roughness: 0.8,
            ..base
        },
    ]
}

#[test]
fn the_density_integrates_to_one_and_matches_the_value() {
    for (index, bsdf) in broad_materials().iter().enumerate() {
        for mu in [0.95, 0.4, 0.1, -0.7] {
            let wo = above(mu, 0.7);
            // Black from behind: no samples and no density.
            if mu < 0.0 && !bsdf.thin_walled && bsdf.transmission == 0.0 {
                assert_eq!(bsdf.sample(Vec3::Y, wo, Vec3::splat(0.5)), None);
                assert_eq!(bsdf.pdf(Vec3::Y, wo, Vec3::Y), 0.0);
                continue;
            }
            let (density, integral) = integrate(bsdf, wo, 400, 800);
            assert!((density - 1.0).abs() < 0.01, "{index} {mu}: pdf {density}");
            // The mean weight of the samples is the same integral as the grid.
            let mut mean = Vec3::ZERO;
            let n = 1 << 16;
            for i in 0..n {
                if let Some(s) = bsdf.sample(Vec3::Y, wo, point(i, n)) {
                    mean += s.weight;
                }
            }
            mean /= n as f32;
            let gap = (mean - integral).abs().max_element();
            let slack = 0.012 * integral.max_element().max(1.0);
            assert!(gap < slack, "{index} {mu}: {mean} {integral}");
        }
    }
}

#[test]
fn samples_fall_where_the_density_says() {
    // 8 rows of equal height times 8 sectors are cells of equal solid angle.
    const ROWS: usize = 8;
    const SECTORS: usize = 8;
    let cell = |w: Vec3, turn: f32| {
        let row = (((w.y + 1.0) * 0.5 * ROWS as f32) as usize).min(ROWS - 1);
        row * SECTORS + ((turn * SECTORS as f32) as usize).min(SECTORS - 1)
    };
    for (index, bsdf) in broad_materials().iter().enumerate() {
        let wo = above(0.55, 0.7);
        // The expected share of each cell, from a fine grid inside it.
        let mut expected = [0.0_f64; ROWS * SECTORS];
        let (z_steps, turns) = (320_u32, 320_u32);
        for i in 0..z_steps {
            let y = 2.0 * (i as f32 + 0.5) / z_steps as f32 - 1.0;
            for j in 0..turns {
                let turn = (j as f32 + 0.5) / turns as f32;
                let wi = above(y, TAU * turn);
                expected[cell(wi, turn)] +=
                    f64::from(bsdf.pdf(Vec3::Y, wo, wi)) * 4.0 * std::f64::consts::PI
                        / f64::from(z_steps * turns);
            }
        }
        const N: u32 = 200_000;
        let mut counts = [0_u32; ROWS * SECTORS];
        let mut lost = 0;
        for i in 0..N {
            let u = Vec3::new(random(3, 3 * i), random(3, 3 * i + 1), random(3, 3 * i + 2));
            // Only a direction along the surface itself gives no sample.
            // The sheen lobe is uniform, so up to 1 draw in 2000 lands there.
            let Some(s) = bsdf.sample(Vec3::Y, wo, u) else {
                lost += 1;
                continue;
            };
            // The azimuth of above(), recovered without atan2 by the sector boundaries.
            let sector = (0..SECTORS)
                .find(|&k| {
                    let a = above(0.0, TAU * k as f32 / SECTORS as f32);
                    let b = above(0.0, TAU * (k + 1) as f32 / SECTORS as f32);
                    a.z * s.wi.x - a.x * s.wi.z <= 0.0 && b.z * s.wi.x - b.x * s.wi.z > 0.0
                })
                .expect("a sector");
            counts[cell(s.wi, (sector as f32 + 0.5) / SECTORS as f32)] += 1;
        }
        assert!(lost < 200, "{index}: {lost}");
        for (k, (&count, &share)) in counts.iter().zip(&expected).enumerate() {
            let got = f64::from(count) / f64::from(N);
            // Five standard deviations of the count, and the error of the grid.
            let slack = 5.0 * (share.max(1e-5) / f64::from(N)).sqrt() + 0.01 * share + 1e-4;
            assert!(
                (got - share).abs() < slack,
                "{index} cell {k}: {got} {share}"
            );
        }
    }
}

#[test]
fn a_sample_carries_the_value_and_density_of_its_direction() {
    for (name, bsdf) in white_materials() {
        for mu in [0.9, 0.2, -0.5] {
            let wo = above(mu, 2.1);
            for i in 0..16 {
                let u = Vec3::new(random(4, 3 * i), random(4, 3 * i + 1), random(4, 3 * i + 2));
                let Some(s) = bsdf.sample(Vec3::Y, wo, u) else {
                    continue;
                };
                assert!((s.wi.length() - 1.0).abs() < 1e-5, "{name}: {}", s.wi);
                assert_eq!(s.value, bsdf.eval(Vec3::Y, wo, s.wi), "{name}");
                assert_eq!(s.pdf, bsdf.pdf(Vec3::Y, wo, s.wi), "{name}");
                assert!(s.pdf > 0.0 && s.value.cmpge(Vec3::ZERO).all(), "{name}");
                let weight = s.value * (s.wi.y.abs() / s.pdf);
                assert!(
                    (s.weight - weight).abs().max_element() <= 1e-4 * weight.max_element(),
                    "{name}: {} {weight}",
                    s.weight
                );
            }
        }
    }
}

#[test]
fn value_is_reciprocal() {
    let mut seed = 10;
    for (name, bsdf) in white_materials() {
        let bsdf = Bsdf {
            base_color: Vec3::new(0.9, 0.5, 0.2),
            tangent: Vec3::new(0.3, 0.2, -1.0),
            ..bsdf
        };
        seed += 1;
        let eta = bsdf.ior.clamp(1.01, 2.5);
        for i in 0..400 {
            let (wo, wi) = (anywhere(seed, 2 * i), anywhere(seed, 2 * i + 1));
            let there = bsdf.eval(Vec3::Y, wo, wi);
            let back = bsdf.eval(Vec3::Y, wi, wo);
            // A solid carries radiance: f(wo, wi) / n_o² == f(wi, wo) / n_i².
            let index = |w: Vec3| {
                if bsdf.thin_walled || w.y > 0.0 {
                    1.0
                } else {
                    eta
                }
            };
            // An opaque solid is black from behind, whichever way the light goes.
            if !bsdf.thin_walled && bsdf.transmission == 0.0 && (wo.y <= 0.0 || wi.y <= 0.0) {
                assert_eq!((there, back), (Vec3::ZERO, Vec3::ZERO), "{name}");
                continue;
            }
            let (a, b) = (
                there / (index(wo) * index(wo)),
                back / (index(wi) * index(wi)),
            );
            let slack = 5e-4 * a.max(b).max_element().max(1.0);
            assert!(
                (a - b).abs().max_element() <= slack,
                "{name} {wo} {wi}: {a} {b}"
            );
        }
    }
}

#[test]
fn the_narrow_refraction_lobe_is_reciprocal_near_its_peak() {
    let glass = Bsdf {
        roughness: 0.2,
        transmission: 1.0,
        ..Bsdf::default()
    };
    let water = ClearMedium {
        ior: 1.5,
        absorption: Vec3::ZERO,
    };
    for i in 0..200 {
        let wo = above(0.05 + 0.95 * random(20, i), TAU * random(21, i));
        let peak = water.split(-wo, Vec3::Y).refracted.expect("enters");
        let wi = (peak + (anywhere(22, i) * 0.02)).normalize();
        let there = glass.eval(Vec3::Y, wo, wi);
        let back = glass.eval(Vec3::Y, wi, wo) / (1.5 * 1.5);
        assert!(
            (there - back).abs().max_element() <= 2e-4 * there.max_element().max(1.0),
            "{wo} {wi}: {there} {back}"
        );
    }
}

#[test]
fn smooth_glass_refracts_by_snell_and_reflects_totally_beyond_the_critical_angle() {
    let glass = Bsdf {
        roughness: 0.0,
        transmission: 1.0,
        ..Bsdf::default()
    };
    let medium = ClearMedium {
        ior: 1.5,
        absorption: Vec3::ZERO,
    };
    // The critical angle from inside has a cosine of sqrt(1 - 1 / 1.5²) = 0.745.
    for (mu, total) in [
        (0.9, false),
        (0.8, false),
        (-0.9, false),
        (-0.8, false),
        (-0.69, true),
        (-0.4, true),
        (-0.05, true),
    ] {
        let wo = above(mu, 0.3);
        let split = medium.split(-wo, Vec3::Y);
        assert_eq!(split.refracted.is_none(), total, "{mu}");
        let (mut mirrored, mut through, n) = (0.0, 0.0, 4096);
        for i in 0..n {
            let Some(s) = glass.sample(Vec3::Y, wo, point(i, n)) else {
                continue;
            };
            // The tails of GGX are long, so the cone around each direction is wide.
            let near = |dir: Vec3| Ray::new(Vec3::ZERO, s.wi).dir.dot(dir) > 0.99;
            if near(split.reflected) {
                mirrored += s.weight.x;
            } else if split.refracted.is_some_and(near) {
                // Back from radiance to flux.
                let eta: f32 = if mu > 0.0 { 1.5 } else { 1.0 / 1.5 };
                through += s.weight.x * eta * eta;
            }
        }
        let (mirrored, through) = (mirrored / n as f32, through / n as f32);
        // Smooth glass absorbs nothing and sends almost all light into the two directions.
        assert!(mirrored + through > 0.97, "{mu}: {mirrored} {through}");
        assert!(
            (mirrored - split.reflectance).abs() < 0.02,
            "{mu}: {mirrored} {}",
            split.reflectance
        );
    }
}

#[test]
fn a_thin_sheet_lets_light_through_without_bending_it() {
    let pane = Bsdf {
        roughness: 0.0,
        transmission: 1.0,
        thin_walled: true,
        ..Bsdf::default()
    };
    for mu in [0.9, 0.3, -0.7] {
        let wo = above(mu, 1.0);
        let mut through = 0.0;
        for i in 0..2048 {
            let s = pane.sample(Vec3::Y, wo, point(i, 2048)).expect("a sample");
            if s.wi.dot(-wo) > 0.99 {
                through += s.weight.x;
            }
        }
        // Two faces: R = 2 F / (1 + F).
        let f = ClearMedium {
            ior: 1.5,
            absorption: Vec3::ZERO,
        }
        .split(-above(mu.abs(), 1.0), Vec3::Y)
        .reflectance;
        let expected = 1.0 - 2.0 * f / (1.0 + f);
        assert!(
            (through / 2048.0 - expected).abs() < 0.01,
            "{mu}: {through} {expected}"
        );
    }
}

#[test]
fn a_coat_dims_the_layers_below_it() {
    let red = Bsdf {
        base_color: Vec3::new(0.8, 0.1, 0.1),
        roughness: 1.0,
        ..Bsdf::default()
    };
    let coated = Bsdf {
        clearcoat: 1.0,
        clearcoat_roughness: 0.05,
        ..red
    };
    // Away from the mirror direction of the smooth coat, only the dimmed base is left.
    for (mu_o, mu_i) in [(0.9, 0.8), (0.5, 0.9), (0.1, 0.6), (0.6, 0.1)] {
        let (wo, wi) = (above(mu_o, 0.0), above(mu_i, 1.0));
        let (bare, under) = (red.eval(Vec3::Y, wo, wi), coated.eval(Vec3::Y, wo, wi));
        assert!(under.cmplt(bare).all(), "{mu_o} {mu_i}: {under} {bare}");
        assert!(under.x > 0.3 * bare.x, "{mu_o} {mu_i}: {under} {bare}");
    }
    // At the mirror direction the coat adds its highlight.
    let (wo, wi) = (above(0.7, 0.0), above(0.7, std::f32::consts::PI));
    assert!(coated.eval(Vec3::Y, wo, wi).z > 10.0 * red.eval(Vec3::Y, wo, wi).z);
    // A coat of weight 0 changes nothing.
    let none = Bsdf {
        clearcoat: 0.0,
        ..coated
    };
    assert_eq!(none.eval(Vec3::Y, wo, wi), red.eval(Vec3::Y, wo, wi));
}

#[test]
fn sheen_lifts_the_silhouette_without_a_sharp_peak() {
    let cloth = Bsdf {
        base_color: Vec3::splat(0.1),
        roughness: 0.9,
        ..Bsdf::default()
    };
    let velvet = Bsdf {
        sheen_color: Vec3::splat(0.8),
        sheen_roughness: 0.3,
        ..cloth
    };
    // Light from around the viewer, seen near the silhouette.
    let wo = above(0.1, 0.0);
    let lift = |turn: f32| {
        let wi = above(0.4, turn);
        velvet.eval(Vec3::Y, wo, wi).x / cloth.eval(Vec3::Y, wo, wi).x
    };
    for turn in [0.0, 1.0, 2.0] {
        assert!(lift(turn) > 4.0, "{turn}: {}", lift(turn));
    }
    // The lobe is broad: it changes by less than a factor of 2 over these directions.
    let value = |turn: f32| velvet.eval(Vec3::Y, wo, above(0.4, turn)).x;
    assert!(value(0.0) < 2.0 * value(2.0) && value(2.0) < 2.0 * value(0.0));
}

#[test]
fn anisotropy_stretches_the_highlight_across_the_smooth_axis() {
    let brushed = Bsdf {
        metallic: 1.0,
        roughness: 0.4,
        anisotropy: 0.8,
        tangent: Vec3::X,
        ..Bsdf::default()
    };
    let wo = Vec3::Y;
    // Tilted by the same angle towards the tangent and across it.
    let along = Vec3::new(0.3, 1.0, 0.0);
    let across = Vec3::new(0.0, 1.0, 0.3);
    let f = |b: &Bsdf, wi| b.eval(Vec3::Y, wo, wi).x;
    assert!(f(&brushed, along) > 4.0 * f(&brushed, across));
    // A negative value is a quarter turn, and so is a turned tangent.
    let negative = Bsdf {
        anisotropy: -0.8,
        ..brushed
    };
    let turned = Bsdf {
        tangent: Vec3::Z,
        ..brushed
    };
    for wi in [along, across] {
        let (a, b) = (f(&negative, wi), f(&turned, wi));
        assert!((a - b).abs() < 1e-4 * a, "{a} {b}");
    }
    assert!(f(&negative, across) > 4.0 * f(&negative, along));
    // Without anisotropy the tangent is not used.
    let round = Bsdf {
        anisotropy: 0.0,
        ..brushed
    };
    let skewed = Bsdf {
        tangent: Vec3::new(1.0, 2.0, 3.0),
        ..round
    };
    assert!((f(&round, along) - f(&skewed, along)).abs() < 1e-5 * f(&round, along));
}

#[test]
fn degenerate_tangents_fall_back_to_a_frame_of_the_normal() {
    let brushed = Bsdf {
        metallic: 1.0,
        anisotropy: 0.7,
        roughness: 0.3,
        ..Bsdf::default()
    };
    for normal in [Vec3::Y, -Vec3::Z, Vec3::Z, Vec3::new(1.0, 2.0, -0.5)] {
        let normal = normal.normalize();
        let wo = (normal + Vec3::new(0.2, 0.1, 0.3)).normalize();
        let wi = (normal * 2.0 - wo).normalize();
        let values: Vec<Vec3> = [
            Vec3::ZERO,
            normal,
            -normal * 3.0,
            Vec3::splat(f32::NAN),
            Vec3::splat(f32::INFINITY),
        ]
        .into_iter()
        .map(|tangent| Bsdf { tangent, ..brushed }.eval(normal, wo, wi))
        .collect();
        assert!(values[0].is_finite() && values[0].min_element() > 0.0);
        assert_eq!(values, vec![values[0]; 5], "{normal}");
    }
}

#[test]
fn extreme_inputs_give_finite_light() {
    let odd = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        0.0,
        1e-30,
        1.0,
        2.0,
        1e30,
    ];
    let directions = [
        Vec3::ZERO,
        Vec3::Y,
        -Vec3::Y,
        Vec3::X,
        Vec3::new(1.0, 1e-7, 0.0),
        Vec3::new(1.0, -1e-5, 0.0),
        Vec3::new(0.6, 0.8, 0.0),
        Vec3::new(-0.6, -0.8, 0.0),
        Vec3::splat(1e30),
        Vec3::splat(f32::NAN),
        Vec3::new(f32::INFINITY, 0.0, 0.0),
    ];
    let check = |bsdf: Bsdf| {
        for normal in [Vec3::Y, Vec3::ZERO, Vec3::splat(f32::NAN), directions[4]] {
            for wo in directions {
                for wi in directions {
                    let f = bsdf.eval(normal, wo, wi);
                    let p = bsdf.pdf(normal, wo, wi);
                    assert!(f.is_finite() && f.cmpge(Vec3::ZERO).all(), "{bsdf:?} {f}");
                    assert!(p.is_finite() && p >= 0.0, "{bsdf:?} {p}");
                }
                for u in [
                    Vec3::ZERO,
                    Vec3::ONE,
                    Vec3::splat(f32::NAN),
                    Vec3::splat(0.5),
                ] {
                    if let Some(s) = bsdf.sample(normal, wo, u) {
                        assert!(s.wi.is_finite() && s.value.is_finite() && s.weight.is_finite());
                        assert!(s.pdf > 0.0 && s.pdf.is_finite(), "{bsdf:?} {s:?}");
                        assert!(s.weight.max_element() <= 100.0, "{bsdf:?} {s:?}");
                    }
                }
            }
        }
    };
    for x in odd {
        let v = Vec3::splat(x);
        for thin_walled in [false, true] {
            check(Bsdf {
                base_color: v,
                metallic: x,
                roughness: x,
                ior: x,
                anisotropy: x,
                tangent: v,
                diffuse_roughness: x,
                transmission: x,
                thin_walled,
                clearcoat: x,
                clearcoat_roughness: x,
                clearcoat_ior: x,
                sheen_color: v,
                sheen_roughness: x,
            });
        }
    }
    // The smoothest surfaces of every kind.
    for (metallic, transmission) in [(1.0, 0.0), (0.0, 0.0), (0.0, 1.0)] {
        check(Bsdf {
            metallic,
            transmission,
            roughness: 0.0,
            anisotropy: 1.0,
            clearcoat: 1.0,
            clearcoat_roughness: 0.0,
            sheen_color: Vec3::ONE,
            sheen_roughness: 0.0,
            ..Bsdf::default()
        });
    }
}

#[test]
fn black_surfaces_scatter_nothing() {
    let black_metal = Bsdf {
        base_color: Vec3::ZERO,
        metallic: 1.0,
        ..Bsdf::default()
    };
    // Schlick keeps the grazing reflection of a black metal, which is small head-on.
    assert!(furnace(&black_metal, Vec3::Y, 2048).max_element() < 0.02);
    let void = Bsdf {
        base_color: Vec3::ZERO,
        ior: 1.0,
        ..Bsdf::default()
    };
    assert_eq!(furnace(&void, above(0.4, 0.0), 2048), Vec3::ZERO);
}

#[test]
fn a_material_keeps_its_parameters() {
    let material = Material {
        albedo: Vec3::new(0.4, 0.3, 0.2),
        roughness: 0.7,
        metallic: 0.25,
        specular: 0.04,
    };
    let bsdf = Bsdf::from(&material);
    assert_eq!(bsdf, Bsdf::from(material));
    assert_eq!(
        (bsdf.base_color, bsdf.roughness, bsdf.metallic),
        (material.albedo, material.roughness, material.metallic)
    );
    assert!((bsdf.ior - 1.5).abs() < 1e-6);
    assert_eq!(
        bsdf,
        Bsdf {
            base_color: bsdf.base_color,
            roughness: bsdf.roughness,
            metallic: bsdf.metallic,
            ior: bsdf.ior,
            ..Bsdf::default()
        }
    );
}

/// One value, density and sample of every material, as bits.
fn fingerprint((index, (_, bsdf)): (usize, &(String, Bsdf))) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |x: f32| {
        hash = (hash ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3);
    };
    let seed = index as u32;
    let normal = Vec3::new(0.1, 0.9, -0.2);
    for i in 0..8 {
        let (wo, wi) = (anywhere(seed, 2 * i), anywhere(seed, 2 * i + 1));
        bsdf.eval(normal, wo, wi)
            .to_array()
            .into_iter()
            .for_each(&mut add);
        add(bsdf.pdf(normal, wo, wi));
        let u = Vec3::new(
            random(seed, 3 * i),
            random(seed, 3 * i + 1),
            random(seed, 3 * i + 2),
        );
        if let Some(s) = bsdf.sample(normal, wo, u) {
            s.wi.to_array().into_iter().for_each(&mut add);
            s.weight.to_array().into_iter().for_each(&mut add);
            add(s.pdf);
        }
    }
    hash
}

#[test]
fn every_thread_count_and_platform_returns_the_same_bits() {
    let cases = white_materials();
    // The pools go first, so that they build the tables when this test runs alone.
    let pooled = [7, 1].map(|threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| -> Vec<u64> { cases.par_iter().enumerate().map(fingerprint).collect() })
    });
    let serial: Vec<u64> = cases.iter().enumerate().map(fingerprint).collect();
    for parallel in pooled {
        assert_eq!(parallel, serial);
    }
    let all = serial
        .iter()
        .fold(0_u64, |a, &b| (a ^ b).wrapping_mul(0x0100_0000_01b3));
    assert_eq!(all, 0x0843_ff77_f0fb_99a4, "{all:#x}");
}

#[test]
fn a_sheen_at_normal_incidence_stays_finite_when_the_cosine_rounds_above_one() {
    let sheen = Bsdf {
        sheen_color: Vec3::ONE,
        ..Bsdf::default()
    };
    let n = Vec3::new(1.0, 1.0, 4.0).normalize();
    assert!(n.dot(n) > 1.0);
    let value = sheen.eval(n, n, n);
    assert!(value.is_finite() && value.min_element() >= 0.0, "{value}");
    assert!(sheen.pdf(n, n, n).is_finite());
    // The same direction with every other material of this file.
    for (name, bsdf) in white_materials() {
        assert!(bsdf.eval(n, n, n).is_finite(), "{name}");
        assert!(bsdf.pdf(n, n, n).is_finite(), "{name}");
    }
    for i in 0..64 {
        if let Some(s) = sheen.sample(n, n, point(i, 64)) {
            assert!(s.weight.is_finite() && s.pdf.is_finite(), "{i}");
        }
    }
}
