//! Procedural surfaces: bounds, water, filtering, weaves, export and bit-exactness.

use symplect3d::glam::{Vec2, Vec3};
use symplect3d::material::Bsdf;
use symplect3d::surface::{Surface, SurfaceError, SurfaceKind, SurfaceParams, SurfaceSample};

const WOVEN: [SurfaceKind; 2] = [SurfaceKind::PlainWeave, SurfaceKind::TwillWeave];

fn with(kind: SurfaceKind, change: impl Fn(&mut SurfaceParams)) -> Surface {
    let mut params = kind.defaults();
    change(&mut params);
    Surface::new(kind, params).unwrap()
}

/// Points spread over a patch of about 2 m, at different heights.
fn points() -> impl Iterator<Item = Vec3> {
    (0..2000).map(|i| {
        let t = i as f32;
        Vec3::new(t * 0.6180339, t * 0.4142135, t * 0.7320508).fract_gl() * 2.0
    })
}

fn check(sample: &SurfaceSample, context: &str) {
    let b = &sample.bsdf;
    for x in b.base_color.to_array() {
        assert!((0.0..=1.0).contains(&x), "{context}: {b:?}");
    }
    assert!((0.05..=1.0).contains(&b.roughness), "{context}: {b:?}");
    assert!((0.0..=1.0).contains(&b.clearcoat), "{context}: {b:?}");
    assert!(b.ior > 1.0 && b.ior <= 2.5, "{context}: {b:?}");
    assert!(
        (sample.normal.length() - 1.0).abs() < 1e-5,
        "{context}: {}",
        sample.normal
    );
    assert!(sample.height.is_finite(), "{context}");
    let m = sample.material();
    assert!(m.albedo.is_finite() && (0.05..=1.0).contains(&m.roughness));
    assert!((0.0..=0.2).contains(&m.specular), "{context}: {m:?}");
    assert!(!sample.parameters().to_json().contains("null"), "{context}");
}

#[test]
fn every_preset_stays_in_bounds() {
    for kind in SurfaceKind::ALL {
        let surface = Surface::preset(kind);
        for (i, p) in points().enumerate() {
            let n = [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(-1.0, 0.3, 0.5)][i % 4];
            let sample = surface.sample(p, n);
            check(&sample, kind.name());
            // The relief tilts the normal but does not turn it away.
            assert!(sample.normal.dot(n.normalize()) > 0.2, "{}", kind.name());
            let color = sample
                .bsdf
                .eval(sample.normal, sample.normal, sample.normal);
            assert!(color.is_finite() && color.min_element() >= 0.0);
        }
    }
}

#[test]
fn extreme_arguments_stay_finite() {
    let coordinates = [
        0.0,
        -1e-30,
        1e30,
        f32::MAX,
        f32::MIN,
        f32::NAN,
        f32::INFINITY,
    ];
    let footprints = [0.0, -1.0, 1e-30, 1e30, f32::MAX, f32::NAN, f32::INFINITY];
    let normals = [
        Vec3::ZERO,
        Vec3::splat(f32::NAN),
        Vec3::splat(f32::MAX),
        Vec3::new(0.0, -1.0, 0.0),
    ];
    for kind in SurfaceKind::ALL {
        for (scale, wetness, weathering, relief, seed) in [
            (0.01, 0.0, 0.0, 0.0, 0),
            (0.01, 1.0, 1.0, 4.0, u32::MAX),
            (100.0, 1.0, 1.0, 4.0, 1),
        ] {
            let surface = with(kind, |p| {
                p.scale = scale;
                p.wetness = wetness;
                p.weathering = weathering;
                p.relief = relief;
                p.seed = seed;
                p.tint = Vec3::splat(4.0);
            });
            for x in coordinates {
                for (footprint, normal) in footprints.into_iter().zip(normals.into_iter().cycle()) {
                    for p in [Vec3::splat(x), Vec3::new(x, 0.1, -x)] {
                        let sample = surface.sample_filtered(p, normal, footprint);
                        check(&sample, &format!("{} {p} {footprint}", kind.name()));
                        assert!(surface.height(p, footprint).is_finite());
                        let uv = Vec2::new(p.x, p.y);
                        if let Some(sample) = surface.sample_weave(uv, normal, normal, footprint) {
                            check(&sample, &format!("{} {uv}", kind.name()));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    type Set = fn(&mut SurfaceParams, f32);
    let fields: [(&str, Set, f32, f32); 7] = [
        ("scale", |p, v| p.scale = v, 0.01, 100.0),
        ("wetness", |p, v| p.wetness = v, 0.0, 1.0),
        ("weathering", |p, v| p.weathering = v, 0.0, 1.0),
        ("relief", |p, v| p.relief = v, 0.0, 4.0),
        ("tint", |p, v| p.tint.x = v, 0.0, 4.0),
        ("tint", |p, v| p.tint.y = v, 0.0, 4.0),
        ("tint", |p, v| p.tint.z = v, 0.0, 4.0),
    ];
    for (name, set, low, high) in fields {
        let new = |value| {
            let mut params = SurfaceKind::Snow.defaults();
            set(&mut params, value);
            Surface::new(SurfaceKind::Snow, params).map(|_| ())
        };
        assert_eq!(new(low), Ok(()), "{name}");
        assert_eq!(new(high), Ok(()), "{name}");
        for value in [f32::NAN, f32::INFINITY, low - 0.001, high + 0.001] {
            assert_eq!(new(value), Err(SurfaceError(name)), "{name} {value}");
        }
    }
    assert_eq!(
        SurfaceError("scale").to_string(),
        "surface field scale is out of range"
    );
}

#[test]
fn presets_are_the_defaults_and_names_round_trip() {
    for kind in SurfaceKind::ALL {
        let preset = Surface::preset(kind);
        assert_eq!(Surface::new(kind, kind.defaults()), Ok(preset));
        assert_eq!(SurfaceKind::from_name(kind.name()), Some(kind));
        assert_eq!(preset.kind(), kind);
        assert_eq!(*preset.params(), kind.defaults());
    }
    assert_eq!(SurfaceKind::from_name("marble"), None);
}

fn mean(surface: &Surface, value: impl Fn(&SurfaceSample) -> f32) -> f32 {
    points()
        .map(|p| value(&surface.sample(p, Vec3::Y)))
        .sum::<f32>()
        / 2000.0
}

fn luminance(sample: &SurfaceSample) -> f32 {
    sample
        .bsdf
        .base_color
        .dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[test]
fn the_materials_have_their_colours() {
    let light = |kind| mean(&Surface::preset(kind), luminance);
    let snow = light(SurfaceKind::Snow);
    assert!(snow > 0.8, "{snow}");
    assert!(snow > light(SurfaceKind::Plaster));
    assert!(light(SurfaceKind::Plaster) > light(SurfaceKind::Limestone));
    assert!(light(SurfaceKind::Limestone) > light(SurfaceKind::PoleConcrete));
    assert!(light(SurfaceKind::PoleConcrete) > light(SurfaceKind::Basalt));
    assert!(light(SurfaceKind::Basalt) < 0.1);
    let twill = Surface::preset(SurfaceKind::TwillWeave);
    let blue = mean(&twill, |s| s.bsdf.base_color.z - s.bsdf.base_color.x);
    assert!(blue > 0.05, "{blue}");
}

#[test]
fn water_darkens_smooths_and_coats() {
    for kind in SurfaceKind::ALL {
        // Without weathering, so that no snow grain glints.
        let water = |wetness| {
            with(kind, |p| {
                p.wetness = wetness;
                p.weathering = 0.0;
            })
        };
        let (dry, wet) = (water(0.0), water(1.0));
        for p in points().take(200) {
            let (a, b) = (dry.sample(p, Vec3::Y), wet.sample(p, Vec3::Y));
            assert!(luminance(&b) < luminance(&a), "{}", kind.name());
            assert!(b.bsdf.roughness < a.bsdf.roughness, "{}", kind.name());
            assert_eq!(a.bsdf.clearcoat, 0.0);
            assert!(b.bsdf.clearcoat > 0.1, "{}", kind.name());
            assert_eq!(b.bsdf.clearcoat_ior, 1.33);
            assert!(b.material().specular > a.material().specular);
            assert!(b.material().roughness < a.material().roughness);
        }
    }
}

#[test]
fn weathering_and_seed_change_the_surface() {
    for kind in SurfaceKind::ALL {
        let base = Surface::preset(kind);
        let changes = [
            with(kind, |p| p.seed = 7),
            // Snow glints are rare, so compare none with all of them.
            with(kind, |p| p.weathering = 1.0),
        ];
        for other in changes {
            let plain = with(kind, |p| {
                if other.params().seed == 0 {
                    p.weathering = 0.0;
                }
            });
            let differs = (0..20_000).any(|i| {
                let p = Vec3::new(i as f32 * 0.00173, 0.0, i as f32 * 0.00091);
                plain.sample(p, Vec3::Y) != other.sample(p, Vec3::Y)
            });
            assert!(differs, "{}", kind.name());
        }
        assert_eq!(
            base.sample(Vec3::ONE, Vec3::Y),
            base.sample(Vec3::ONE, Vec3::Y)
        );
    }
}

#[test]
fn some_snow_grains_glint() {
    let glints = |weathering| {
        let snow = with(SurfaceKind::Snow, |p| p.weathering = weathering);
        (0..10_000)
            .filter(|&i| {
                // The middles of the 2.5 mm cells of the grains.
                let p = Vec3::new((i % 100) as f32, 0.0, (i / 100) as f32) * 0.0025 + 0.00125;
                snow.sample(p, Vec3::Y).bsdf.roughness < 0.2
            })
            .count()
    };
    assert_eq!(glints(0.0), 0);
    let some = glints(0.5);
    assert!((300..700).contains(&some), "{some}");
    assert!(glints(1.0) > some);
    let soaked = with(SurfaceKind::Snow, |p| {
        p.wetness = 1.0;
        p.weathering = 1.0;
    });
    for p in points() {
        assert_eq!(soaked.sample(p, Vec3::Y).bsdf.ior, 1.31);
    }
}

#[test]
fn scale_enlarges_the_pattern() {
    for kind in SurfaceKind::ALL {
        let one = Surface::preset(kind);
        let two = with(kind, |p| p.scale = 2.0);
        for p in points().take(300) {
            let (a, b) = (one.sample(p, Vec3::Y), two.sample(p * 2.0, Vec3::Y));
            assert!((a.bsdf.base_color - b.bsdf.base_color).length() < 1e-5);
            assert!((a.height * 2.0 - b.height).abs() < 1e-6);
            assert!((a.normal - b.normal).length() < 1e-2, "{}", kind.name());
        }
    }
}

#[test]
fn far_away_the_detail_fades_out() {
    for kind in SurfaceKind::ALL {
        let surface = Surface::preset(kind);
        let spread = |footprint| {
            let (mut low, mut high) = (Vec3::ONE, Vec3::ZERO);
            let mut tilt = 0.0_f32;
            for p in points().take(500) {
                let p = Vec3::new(p.x, 0.0, p.z);
                let s = surface.sample_filtered(p, Vec3::Y, footprint);
                low = low.min(s.bsdf.base_color);
                high = high.max(s.bsdf.base_color);
                tilt = tilt.max(1.0 - s.normal.y);
            }
            ((high - low).max_element(), tilt)
        };
        let (near_color, near_tilt) = spread(0.0);
        let (far_color, far_tilt) = spread(10.0);
        assert!(near_color > 0.01 && near_tilt > 1e-4, "{}", kind.name());
        assert!(far_color < 1e-6, "{} {far_color}", kind.name());
        assert!(far_tilt < 1e-6, "{} {far_tilt}", kind.name());
    }
}

#[test]
fn relief_scales_heights_and_normals() {
    for kind in SurfaceKind::ALL {
        let one = Surface::preset(kind);
        let flat = with(kind, |p| p.relief = 0.0);
        let deep = with(kind, |p| p.relief = 2.0);
        for p in points().take(200) {
            assert_eq!(flat.height(p, 0.0), 0.0);
            assert!((deep.height(p, 0.0) - 2.0 * one.height(p, 0.0)).abs() < 1e-7);
            let p = Vec3::new(p.x, 0.0, p.z);
            assert_eq!(one.height(p, 0.0), one.sample(p, Vec3::Y).height);
            // Snow glints tilt their grains without relief.
            if kind != SurfaceKind::Snow {
                assert!((flat.sample(p, Vec3::Y).normal - Vec3::Y).length() < 1e-6);
            }
        }
    }
}

#[test]
fn normals_follow_the_height() {
    // A plain slope of the height field, measured at a finer step than the sample uses.
    let surface = Surface::preset(SurfaceKind::Limestone);
    let mut agreement = 0.0;
    for p in points().take(500) {
        let p = Vec3::new(p.x, 0.0, p.z);
        let h = |dx: f32, dz: f32| surface.height(p + Vec3::new(dx, 0.0, dz), 0.0);
        let step = 0.0005;
        let slope = Vec3::new(
            (h(step, 0.0) - h(-step, 0.0)) / (2.0 * step),
            0.0,
            (h(0.0, step) - h(0.0, -step)) / (2.0 * step),
        );
        let want = (Vec3::Y - slope).normalize();
        agreement += surface.sample(p, Vec3::Y).normal.dot(want);
    }
    assert!(agreement / 500.0 > 0.99, "{}", agreement / 500.0);
}

/// Whether the warp is on top in the cell at column `i`, row `j`.
fn warp_on_top(surface: &Surface, i: i32, j: i32) -> bool {
    let uv = Vec2::new(i as f32 + 0.5, j as f32 + 0.5) * 0.0012;
    let s = surface.sample_weave(uv, Vec3::Z, Vec3::Y, 0.0).unwrap();
    // The tangent runs along the yarn on top.
    s.bsdf.tangent.y.abs() > 0.5
}

#[test]
fn yarns_cross_as_woven() {
    let plain = Surface::preset(SurfaceKind::PlainWeave);
    let twill = Surface::preset(SurfaceKind::TwillWeave);
    let (mut plain_warps, mut twill_warps) = (0, 0);
    for j in -6..6 {
        for i in -6..6 {
            assert_ne!(warp_on_top(&plain, i, j), warp_on_top(&plain, i + 1, j));
            assert_ne!(warp_on_top(&plain, i, j), warp_on_top(&plain, i, j + 1));
            // The diagonal of a twill.
            assert_eq!(warp_on_top(&twill, i, j), warp_on_top(&twill, i + 1, j + 1));
            plain_warps += i32::from(warp_on_top(&plain, i, j));
            twill_warps += i32::from(warp_on_top(&twill, i, j));
        }
    }
    assert_eq!(plain_warps, 72);
    assert_eq!(twill_warps, 96);
}

/// Height differences are taken along the surface, so they check the direction of the relief
/// without knowing how the surface is projected.
#[test]
fn woven_normals_follow_the_height_on_every_side() {
    const PITCH: f32 = 0.0012;
    const STEP: f32 = 1e-5;
    let normals = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::new(-3.0, 1.0, -2.0),
        Vec3::new(0.2, -1.0, 0.4),
        Vec3::new(-1.0, -0.3, 0.5),
        Vec3::new(0.4, 0.5, -1.0),
        Vec3::new(-0.6, -0.7, -0.8),
    ];
    for kind in WOVEN {
        let surface = Surface::preset(kind);
        for normal in normals {
            let n = normal.normalize();
            let (a, b) = n.any_orthonormal_pair();
            for i in 0..64 {
                // A quarter into a yarn in every axis, away from the steps between yarns.
                let cell = Vec3::new((i % 4) as f32, (i / 4 % 4) as f32, (i / 16) as f32);
                let p = (cell + Vec3::new(0.25, 0.75, 0.25)) * PITCH;
                let slope = |t: Vec3| {
                    let height = |p: Vec3| surface.sample(p, normal).height;
                    (height(p + t * STEP) - height(p - t * STEP)) / (2.0 * STEP)
                };
                let want = (n - a * slope(a) - b * slope(b)).normalize();
                let sample = surface.sample(p, normal);
                let context = format!("{} {normal} {p}: {}", kind.name(), sample.normal);
                assert!(sample.normal.dot(want) > 0.99999, "{context} not {want}");
                assert!(sample.normal.dot(n) < 0.99, "flat: {context}");
                // The yarn on top runs along the tangent, at one height.
                let tangent = sample.bsdf.tangent;
                assert!((tangent.length() - 1.0).abs() < 1e-5, "{context}");
                assert!(tangent.dot(n).abs() < 1e-5, "{context}");
                assert!(slope(tangent).abs() < 1e-3, "{context}");
            }
        }
    }
}

#[test]
fn any_length_of_warp_gives_the_same_yarns() {
    let uv = Vec2::splat(0.25 * 0.0012);
    for kind in WOVEN {
        let surface = Surface::preset(kind);
        let along = |warp: Vec3| surface.sample_weave(uv, Vec3::Z, warp, 0.0).unwrap();
        for direction in [Vec3::X, Vec3::new(1.0, 1.0, 0.0)] {
            let want = along(direction);
            for length in [1e-30, 1e20, f32::MAX] {
                let got = along(direction * length);
                assert!(
                    got.normal.dot(want.normal) > 0.99999
                        && got.bsdf.tangent.dot(want.bsdf.tangent) > 0.99999,
                    "{} {direction} {length}: {got:?}",
                    kind.name()
                );
            }
        }
    }
}

#[test]
fn far_fabric_is_the_mix_of_its_yarns() {
    for (kind, share) in WOVEN.into_iter().zip([0.5, 2.0 / 3.0]) {
        let surface = Surface::preset(kind);
        let near: Vec3 = (0..3600)
            .map(|i| {
                let uv = Vec2::new((i % 60) as f32 + 0.5, (i / 60) as f32 + 0.5) * 0.0012 / 10.0;
                let s = surface.sample_weave(uv, Vec3::Z, Vec3::Y, 0.0).unwrap();
                s.bsdf.base_color
            })
            .sum::<Vec3>()
            / 3600.0;
        let far = surface
            .sample_weave(Vec2::ZERO, Vec3::Z, Vec3::Y, 1.0)
            .unwrap();
        assert!(
            (near - far.bsdf.base_color).length() < 0.03,
            "{near} {share}"
        );
        assert_eq!(far.normal, Vec3::Z);
    }
    for kind in SurfaceKind::ALL {
        let sample = Surface::preset(kind).sample_weave(Vec2::ZERO, Vec3::Z, Vec3::Y, 0.0);
        assert_eq!(sample.is_some(), WOVEN.contains(&kind));
    }
}

#[test]
fn parameters_round_trip_to_the_bsdf() {
    for kind in SurfaceKind::ALL {
        let surface = with(kind, |p| p.wetness = 0.5);
        for p in points().take(20) {
            let sample = surface.sample(p, Vec3::Y);
            assert_eq!(sample.parameters().to_bsdf(), sample.bsdf);
        }
    }
}

#[test]
fn json_names_every_field() {
    let mut parameters = symplect3d::surface::BsdfParameters::from(&Bsdf::default());
    parameters.coat = 0.25;
    let json = parameters.to_json();
    assert_eq!(
        json,
        "{\"base_color\":[1,1,1],\"metalness\":0,\"specular_roughness\":0.5,\
         \"specular_ior\":1.5,\"specular_anisotropy\":0,\"tangent\":[1,0,0],\
         \"diffuse_roughness\":0,\"transmission\":0,\"thin_walled\":false,\
         \"coat\":0.25,\"coat_roughness\":0.1,\"coat_ior\":1.5,\
         \"sheen_color\":[0,0,0],\"sheen_roughness\":0.3}"
    );
    parameters.metalness = f32::NAN;
    parameters.base_color[1] = f32::INFINITY;
    let json = parameters.to_json();
    assert!(json.contains("\"metalness\":null") && json.contains("[1,null,1]"));

    let recipe = with(SurfaceKind::PlainWeave, |p| p.seed = 3).to_json();
    assert_eq!(
        recipe,
        "{\"surface\":\"plain_weave\",\"scale\":1,\"wetness\":0,\"weathering\":0.5,\
         \"relief\":1,\"tint\":[1,1,1],\"seed\":3}"
    );
}

fn fnv(hash: &mut u64, word: u32) {
    for byte in word.to_le_bytes() {
        *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
}

#[test]
fn samples_keep_their_bits() {
    let hashes: Vec<String> = SurfaceKind::ALL
        .into_iter()
        .map(|kind| {
            let surface = with(kind, |p| p.seed = 11);
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for (i, p) in points().take(400).enumerate() {
                let footprint = [0.0, 0.0004, 0.01][i % 3];
                let s = surface.sample_filtered(p, Vec3::new(0.2, 1.0, -0.4), footprint);
                let b = &s.bsdf;
                for v in [b.base_color, s.normal, b.tangent, b.sheen_color] {
                    for x in v.to_array() {
                        fnv(&mut hash, x.to_bits());
                    }
                }
                for x in [s.height, b.roughness, b.ior, b.clearcoat] {
                    fnv(&mut hash, x.to_bits());
                }
            }
            format!("{} {hash:#018x}", kind.name())
        })
        .collect();
    assert_eq!(
        hashes,
        [
            "pole_concrete 0x172723d7223c8ddb",
            "limestone 0x4f9ed28130464c69",
            "basalt 0xe580780ac338b60f",
            "snow 0xbadf4e40edb2b3ca",
            "plaster 0x2f7902860d2f17b4",
            "plain_weave 0xa86fd147a1cd3871",
            "twill_weave 0xd5c709fc32ff3d47",
        ]
    );
}
