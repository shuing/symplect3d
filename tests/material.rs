//! Lighting rig: sky reflection and aerial perspective.
use glam::Vec3;
use symplect3d::color::{linear_to_srgb, tonemap_agx};
use symplect3d::material::{limestone_material, AerialPerspective, LightingRig, Material};
use symplect3d::math::portable::exp;

/// A level surface seen `degrees` above its plane by a viewer looking along +Z.
#[allow(clippy::disallowed_methods)]
fn viewer(degrees: f64) -> Vec3 {
    let (s, c) = degrees.to_radians().sin_cos();
    Vec3::new(0.0, s as f32, -c as f32)
}

fn sunless(sun_dir: Vec3) -> LightingRig {
    LightingRig {
        sun_dir,
        sun_color: Vec3::ZERO,
        sky_zenith: Vec3::ONE,
        sky_horizon: Vec3::ONE,
        ground_bounce: Vec3::ZERO,
        fog_density: 0.0,
    }
}

const SUNS: [Vec3; 5] = [
    Vec3::new(0.0, 0.2, 1.0),
    Vec3::Y,
    Vec3::new(0.0, 0.2, -1.0),
    Vec3::new(-0.7, 0.1, 0.3),
    Vec3::new(0.3, -0.9, 0.1),
];

#[test]
#[allow(clippy::disallowed_methods)]
fn a_dark_sun_cannot_change_a_bit() {
    // Glossy, rough and metallic surfaces, seen from the front, at grazing and from behind.
    for (roughness, metallic) in [(0.0, 0.0), (0.22, 0.0), (0.7, 0.5), (1.0, 1.0)] {
        let material = Material {
            albedo: Vec3::new(0.4, 0.3, 0.2),
            roughness,
            metallic,
            specular: 0.04,
        };
        for degrees in [90.0, 45.0, 10.0, 2.0, -5.0] {
            let bits = SUNS.map(|sun| {
                sunless(sun.normalize())
                    .shade_beauty(&material, Vec3::Y, viewer(degrees), 1.0, 1.0)
                    .to_array()
                    .map(f32::to_bits)
            });
            assert_eq!(bits, [bits[0]; 5], "{roughness} {metallic} {degrees}");
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)]
fn the_sky_reflection_follows_schlick_of_the_view_angle() {
    let water = Material {
        albedo: Vec3::ZERO,
        roughness: 0.0,
        metallic: 0.0,
        specular: 0.02,
    };
    for degrees in [90.0, 60.0, 45.0, 20.0, 10.0, 5.0, 2.0f64] {
        // n·v of a level surface is the sine of the angle above it.
        let schlick = 0.02 + 0.98 * (1.0 - degrees.to_radians().sin()).powi(5);
        for sun in SUNS {
            let rig = sunless(sun.normalize());
            let shaded = rig.shade_beauty(&water, Vec3::Y, viewer(degrees), 1.0, 1.0);
            // 0.55 is the strength of the sky term.
            let share = f64::from(shaded.x) / 0.55;
            assert!(
                (share - schlick).abs() < 1e-5,
                "{degrees}: {share} {schlick}"
            );
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)]
fn roughness_caps_the_sky_reflection_at_grazing_angles() {
    for (roughness, specular) in [(0.25, 0.04), (0.75, 0.04), (0.98, 0.5)] {
        let material = Material {
            albedo: Vec3::ZERO,
            roughness,
            metallic: 0.0,
            specular,
        };
        let (r, f0) = (f64::from(roughness), f64::from(specular));
        // -5° looks at the back of the surface, which counts as grazing.
        for degrees in [90.0, 20.0, 2.0, -5.0f64] {
            let grazing = (1.0 - degrees.to_radians().sin().max(0.0)).powi(5);
            let fresnel = f0 + ((1.0 - r).max(f0) - f0) * grazing;
            let expected = fresnel * (1.0 - r).powi(2) * 0.55;
            let shaded =
                sunless(Vec3::Y).shade_beauty(&material, Vec3::Y, viewer(degrees), 1.0, 1.0);
            let got = f64::from(shaded.x);
            // The engine keeps n·v at 1e-4 or more.
            assert!(
                (got - expected).abs() < 1e-3 * expected,
                "{roughness} {degrees}: {got} {expected}"
            );
        }
    }
}

/// A sunset-like sky with a sun, so that the haze colour depends on the direction.
fn evening() -> LightingRig {
    LightingRig {
        sun_dir: Vec3::new(0.0, 0.2, 1.0).normalize(),
        sun_color: Vec3::new(4.2, 1.65, 0.62),
        sky_zenith: Vec3::new(0.06, 0.13, 0.34),
        sky_horizon: Vec3::new(1.15, 0.44, 0.18),
        ground_bounce: Vec3::ZERO,
        fog_density: 0.01,
    }
}

const RAYS: [Vec3; 3] = [
    Vec3::Z,
    Vec3::new(0.6, 0.0, -0.8),
    Vec3::new(0.0, -0.6, 0.8),
];
const SURFACES: [Vec3; 4] = [
    Vec3::ZERO,
    Vec3::ONE,
    Vec3::new(8.0, 0.1, 2.0),
    Vec3::splat(0.18),
];

#[test]
fn a_horizon_haze_reaches_the_sky_at_an_optical_depth_of_12() {
    let rig = evening();
    let haze = AerialPerspective::horizon(0.01);
    let encoded = |c: Vec3| linear_to_srgb(tonemap_agx(c));
    for ray in RAYS {
        let sky = rig.sample_sky(ray);
        for surface in SURFACES {
            for distance in [1200.0, 1e6, f32::INFINITY] {
                let seen = rig
                    .apply_aerial_perspective_with(&haze, surface, ray, distance)
                    .unwrap();
                // Both as radiance and after the tone curve.
                assert!(
                    (seen - sky).abs().max_element() < 1.0 / 255.0,
                    "{seen} {sky}"
                );
                let step = (encoded(seen) - encoded(sky)).abs().max_element();
                assert!(step < 1.0 / 255.0, "{ray} {surface} {distance}: {step}");
            }
        }
    }
}

#[test]
fn more_distance_is_never_farther_from_the_sky() {
    let rig = evening();
    for ray in RAYS {
        for (tint, limit) in [(1.0, 1.0), (0.85, 0.92), (0.5, 0.3)] {
            let haze = AerialPerspective {
                density: 0.01,
                tint,
                limit,
            };
            let goal = rig.sample_sky(ray) * tint;
            for surface in SURFACES {
                let mut last = (surface - goal).abs();
                for step in 0..2000 {
                    let distance = step as f32;
                    let seen = rig
                        .apply_aerial_perspective_with(&haze, surface, ray, distance)
                        .unwrap();
                    let gap = (seen - goal).abs();
                    // The blend may round up by a few units in the last place.
                    let slack = 4.0 * f32::EPSILON * surface.max(goal).max_element();
                    assert!(gap.cmple(last + slack).all(), "{surface} {distance}: {gap}");
                    last = gap;
                }
                // Full haze minus the limit is what stays of the surface.
                let rest = (surface - goal).abs() * (1.0 - limit);
                assert!((last - rest).abs().max_element() < 1e-5, "{last} {rest}");
            }
        }
    }
}

#[test]
fn the_old_haze_keeps_its_bits() {
    let rig = evening();
    for ray in RAYS {
        for surface in SURFACES {
            for distance in [-5.0, 0.0, 3.0, 40.0, 251.0, 1e6, f32::INFINITY, f32::NAN] {
                // The formula of v0.1.3, also for distances that the new method rejects.
                let t = 1.0 - exp(-distance * rig.fog_density);
                let old = surface.lerp(rig.sample_sky(ray) * 0.85, t.clamp(0.0, 0.92));
                let now = rig.apply_aerial_perspective(surface, ray, distance);
                assert_eq!(
                    now.to_array().map(f32::to_bits),
                    old.to_array().map(f32::to_bits),
                    "{surface} {distance}"
                );
            }
        }
    }
}

#[test]
fn invalid_haze_input_gives_none() {
    let rig = evening();
    let haze = AerialPerspective::horizon(0.01);
    let apply = |haze: AerialPerspective, color, ray, distance| {
        rig.apply_aerial_perspective_with(&haze, color, ray, distance)
    };
    for bad in [-1.0, -f32::MIN_POSITIVE, f32::NAN, f32::INFINITY] {
        assert_eq!(
            apply(
                AerialPerspective {
                    density: bad,
                    ..haze
                },
                Vec3::ONE,
                Vec3::Z,
                1.0
            ),
            None
        );
        assert_eq!(
            apply(
                AerialPerspective { tint: bad, ..haze },
                Vec3::ONE,
                Vec3::Z,
                1.0
            ),
            None
        );
        assert_eq!(
            apply(
                AerialPerspective { limit: bad, ..haze },
                Vec3::ONE,
                Vec3::Z,
                1.0
            ),
            None
        );
    }
    assert_eq!(
        apply(
            AerialPerspective {
                limit: 1.001,
                ..haze
            },
            Vec3::ONE,
            Vec3::Z,
            1.0
        ),
        None
    );
    for distance in [-1.0, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(apply(haze, Vec3::ONE, Vec3::Z, distance), None);
    }
    assert_eq!(apply(haze, Vec3::splat(f32::NAN), Vec3::Z, 1.0), None);
    assert_eq!(
        apply(haze, Vec3::ONE, Vec3::splat(f32::INFINITY), 1.0),
        None
    );
    // No haze at density 0, even infinitely far away, and none at distance 0.
    let clear = AerialPerspective::horizon(0.0);
    assert_eq!(
        apply(clear, Vec3::ONE, Vec3::Z, f32::INFINITY),
        Some(Vec3::ONE)
    );
    assert_eq!(apply(haze, Vec3::ONE, Vec3::Z, 0.0), Some(Vec3::ONE));
}

#[test]
fn a_grey_plane_meets_the_sky_without_a_step() {
    let rig = LightingRig {
        sun_color: Vec3::ZERO,
        fog_density: 0.02,
        ..evening()
    };
    let grey = Material::matte(Vec3::splat(0.3), 0.9);
    // One pixel below and above the horizon of a level camera, 2 m over the ground.
    let below = Vec3::new(0.0, -0.002, 1.0).normalize();
    let above = Vec3::new(0.0, 0.002, 1.0).normalize();
    let surface = rig.shade_beauty(&grey, Vec3::Y, -below, 1.0, 1.0);
    let distance = 2.0 / -below.y;
    let sky = rig.sample_sky(above);
    let step = |seen: Vec3| {
        let encoded = |c: Vec3| linear_to_srgb(tonemap_agx(c));
        255.0 * (encoded(seen) - encoded(sky)).abs().max_element()
    };
    let old = step(rig.apply_aerial_perspective(surface, below, distance));
    let haze = AerialPerspective::horizon(rig.fog_density);
    let new = step(
        rig.apply_aerial_perspective_with(&haze, surface, below, distance)
            .unwrap(),
    );
    assert!(old > 5.0 && new < 1.0, "old {old}, new {new}");
}

fn under(sun_dir: Vec3) -> LightingRig {
    LightingRig {
        sun_color: Vec3::ONE,
        sky_zenith: Vec3::ZERO,
        sky_horizon: Vec3::ZERO,
        ..sunless(sun_dir)
    }
}

/// The part of the Beauty radiance that comes straight from the sun.
fn direct(rig: &LightingRig, material: &Material, normal: Vec3, view: Vec3) -> Vec3 {
    let shade = |shadow| rig.shade_beauty(material, normal, view, shadow, 1.0);
    shade(1.0) - shade(0.0)
}

/// A direction `cos` above the level plane, `turn` radians around the vertical.
#[allow(clippy::disallowed_methods)]
fn above(cos: f64, turn: f64) -> Vec3 {
    let sin = (1.0 - cos * cos).sqrt();
    Vec3::new(
        (sin * turn.cos()) as f32,
        cos as f32,
        (sin * turn.sin()) as f32,
    )
}

fn metal(albedo: f32, roughness: f32) -> Material {
    Material {
        albedo: Vec3::splat(albedo),
        roughness,
        metallic: 1.0,
        specular: 0.04,
    }
}

#[test]
fn a_metal_takes_no_diffuse_light_from_the_sky_and_the_ground() {
    let rig = LightingRig {
        ground_bounce: Vec3::new(0.3, 0.2, 0.1),
        ..evening()
    };
    // At roughness 1 there is no sky reflection, so without the sun nothing is left.
    let material = metal(0.8, 1.0);
    let dielectric = Material {
        metallic: 0.0,
        ..material
    };
    let half = Material {
        metallic: 0.5,
        ..material
    };
    for normal in [Vec3::Y, Vec3::X, -Vec3::Y] {
        let shade = |m: &Material| rig.shade_beauty(m, normal, above(0.6, 1.0), 0.0, 1.0);
        assert_eq!(shade(&material), Vec3::ZERO, "{normal}");
        let ambient = shade(&dielectric);
        assert!(ambient.min_element() > 0.0, "{normal} {ambient}");
        assert!((shade(&half) - ambient * 0.5).abs().max_element() < 1e-6);
    }
}

#[test]
#[allow(clippy::disallowed_methods)]
fn the_highlight_is_ggx_with_the_height_correlated_smith_term() {
    // A specular of 1 makes the Fresnel term 1, and black has no diffuse light.
    let mut material = metal(0.0, 0.0);
    (material.metallic, material.specular) = (0.0, 1.0);
    for cos in [1.0, 0.8, 0.3, 0.05f64] {
        let mut last = f64::INFINITY;
        for roughness in [0.05, 0.1, 0.2, 0.4, 0.8, 1.0f32] {
            material.roughness = roughness;
            let rig = under(above(cos, 0.0));
            let got = direct(&rig, &material, Vec3::Y, above(cos, std::f64::consts::PI));
            // In the mirror direction D is 1/(π α²) and V is 1/(4 n·v λ).
            let a2 = f64::from(roughness).powi(4);
            let lambda = (cos * cos * (1.0 - a2) + a2).sqrt();
            let expected = 0.25 / (std::f64::consts::PI * a2 * lambda);
            let got = f64::from(got.x);
            assert!(
                (got - expected).abs() < 1e-4 * expected,
                "{cos} {roughness}: {got} {expected}"
            );
            // Rougher surfaces have lower peaks.
            assert!(got < last, "{cos} {roughness}: {got} {last}");
            last = got;
        }
    }
}

/// The share of the light from a white surrounding that the sun's highlight term returns
/// toward `view`, over a level surface. The light directions follow the GGX distribution.
#[allow(clippy::disallowed_methods)]
fn furnace(material: &Material, view: Vec3) -> f64 {
    const N: u32 = 128;
    let a2 = f64::from(material.roughness).powi(4);
    let mut sum = 0.0;
    for (i, j) in (0..N).flat_map(|i| (0..N).map(move |j| (i, j))) {
        let u = (f64::from(i) + 0.5) / f64::from(N);
        let turn = (f64::from(j) + 0.5) / f64::from(N) * std::f64::consts::TAU;
        let ndh2 = (1.0 - u) / (1.0 + (a2 - 1.0) * u);
        let h = above(ndh2.sqrt(), turn);
        let l = h * 2.0 * view.dot(h) - view;
        if view.dot(h) <= 0.0 || l.y <= 0.0 {
            continue;
        }
        let d = a2 / (std::f64::consts::PI * (ndh2 * (a2 - 1.0) + 1.0).powi(2));
        let pdf = d * ndh2.sqrt() / (4.0 * f64::from(view.dot(h)));
        sum += f64::from(direct(&under(l), material, Vec3::Y, view).x) / pdf;
    }
    sum / f64::from(N * N)
}

#[test]
fn a_white_metal_returns_no_more_light_than_it_gets() {
    for cos in [1.0, 0.7, 0.3, 0.1, 0.05] {
        let view = above(cos, 0.3);
        let mut last = 1.0;
        for roughness in [0.1, 0.25, 0.5, 0.75, 1.0] {
            let white = furnace(&metal(1.0, roughness), view);
            assert!(white <= 1.001, "{cos} {roughness}: {white}");
            // One bounce on the microfacets loses more light the rougher they are. Closer to
            // the horizon this no longer holds: at 0.05, 0.5 returns more than 0.25.
            assert!(
                cos < 0.1 || white <= last + 0.005,
                "{cos} {roughness}: {white} {last}"
            );
            assert!(white > 0.25, "{cos} {roughness}: {white}");
            last = white;
            // A grey metal returns at least its share of that, and no more than all of it.
            let grey = furnace(&metal(0.5, roughness), view);
            assert!(
                grey >= 0.5 * white - 1e-6 && grey <= white + 1e-6,
                "{cos} {roughness}: {grey} {white}"
            );
        }
        // A smooth metal mirrors nearly everything.
        let smooth = furnace(&metal(1.0, 0.1), view);
        assert!(smooth > 0.95, "{cos}: {smooth}");
    }
}

#[test]
fn the_sun_light_is_the_same_both_ways() {
    let plastic = Material::matte(Vec3::new(0.4, 0.3, 0.2), 0.05);
    for material in [plastic, metal(0.9, 0.05)] {
        for roughness in [0.05, 0.3, 1.0] {
            let material = Material {
                roughness,
                ..material
            };
            let v = above(0.05, 0.0);
            for step in 1..=20 {
                for turn in [0.0, 1.0, 3.0, std::f64::consts::PI] {
                    let l = above(f64::from(step) * 0.05, turn);
                    // The BRDF, without the cosine of the light.
                    let there = direct(&under(l), &material, Vec3::Y, v) / l.y;
                    let back = direct(&under(v), &material, Vec3::Y, l) / v.y;
                    assert!(there.is_finite() && there.cmpge(Vec3::ZERO).all());
                    let slack = 1e-3 * there.max_element() + 1e-6;
                    assert!(
                        (there - back).abs().max_element() <= slack,
                        "{roughness} {l}: {there} {back}"
                    );
                }
            }
        }
    }
}

#[test]
fn directions_without_a_highlight_give_finite_light() {
    let directions = [
        Vec3::ZERO,
        Vec3::Y,
        -Vec3::Y,
        Vec3::X,
        -Vec3::X,
        Vec3::new(0.6, 0.8, 0.0),
        Vec3::new(-0.6, -0.8, 0.0),
        Vec3::new(1.0, 1e-7, 0.0),
    ];
    for roughness in [-1.0, 0.0, 0.05, 1.0, 2.0] {
        for metallic in [0.0, 1.0, 1.5] {
            let material = Material {
                albedo: Vec3::splat(0.5),
                roughness,
                metallic,
                specular: 0.04,
            };
            for normal in directions {
                // Includes a sun opposite to the viewer, where there is no half vector.
                for sun in directions {
                    for view in directions {
                        let shaded = under(sun).shade_beauty(&material, normal, view, 1.0, 1.0);
                        assert!(
                            shaded.is_finite(),
                            "{roughness} {metallic} {normal} {sun} {view}: {shaded}"
                        );
                    }
                }
            }
        }
    }
}

fn bits(material: &Material) -> [u32; 6] {
    let [r, g, b] = material.albedo.to_array();
    [
        r,
        g,
        b,
        material.roughness,
        material.metallic,
        material.specular,
    ]
    .map(f32::to_bits)
}

#[test]
fn a_dry_surface_keeps_its_bits() {
    let dry = limestone_material(Vec3::new(0.2, 0.4, -0.7));
    for wetness in [0.0, -0.0, -3.0, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(bits(&dry.wetted(wetness)), bits(&dry), "{wetness}");
    }
    assert_eq!(bits(&dry.wetted(7.0)), bits(&dry.wetted(1.0)));
}

/// Light that is scattered up inside the water leaves it or comes back, again and again.
#[test]
fn a_wet_surface_is_as_dark_as_the_bounces_under_its_film_make_it() {
    let escape = 1.0 / (1.333_f64 * 1.333);
    for albedo in [0.0_f32, 0.05, 0.3, 0.6, 0.9, 1.0] {
        let dry = Material {
            albedo: Vec3::splat(albedo),
            roughness: 0.9,
            metallic: 0.0,
            specular: 0.04,
        };
        let a = f64::from(albedo);
        let (mut inside, mut out) = (1.0, 0.0);
        for _ in 0..200 {
            out += inside * a * escape;
            inside *= a * (1.0 - escape);
        }
        let wet = dry.wetted(1.0);
        assert!((f64::from(wet.albedo.x) - out).abs() < 1e-5, "{albedo}");
        assert!((wet.specular - 0.0204).abs() < 1e-6);
    }
}

#[test]
fn an_albedo_outside_the_range_stays_bounded_when_wet() {
    // The formula alone has a pole near 2.29, between these values.
    let wide = [-1.0_f32, -1e-3, 1.001, 2.0, 2.288, 2.3, 3.0, 1e6];
    for albedo in wide {
        let dry = Material {
            albedo: Vec3::new(albedo, 0.5, albedo),
            roughness: 0.9,
            metallic: 0.0,
            specular: 0.04,
        };
        let end = albedo.clamp(0.0, 1.0);
        for i in 0..=100 {
            let wet = dry.wetted(i as f32 / 100.0).albedo;
            let (low, high) = (albedo.min(end), albedo.max(end));
            assert!(
                (low..=high).contains(&wet.x) && wet.x == wet.z,
                "{albedo}: {wet}"
            );
        }
        let wet = dry.wetted(1.0).albedo;
        assert!((wet.x - end).abs() < 1e-6, "{albedo}: {wet}");
        // The other channel does not notice.
        let inside = Material {
            albedo: Vec3::splat(0.5),
            ..dry
        };
        assert_eq!(wet.y, inside.wetted(1.0).albedo.y);
        // Metal keeps even such a value.
        let metal = Material {
            metallic: 1.0,
            ..dry
        };
        assert_eq!(metal.wetted(1.0).albedo, dry.albedo);
    }
}

#[test]
fn wetting_darkens_first_and_then_shines() {
    let dry = limestone_material(Vec3::new(1.0, 2.0, 3.0));
    let steps: Vec<_> = (0..=100).map(|i| dry.wetted(i as f32 / 100.0)).collect();
    for pair in steps.windows(2) {
        assert!(pair[1].albedo.cmple(pair[0].albedo).all());
        assert!(pair[1].roughness <= pair[0].roughness);
        assert!(pair[1].specular <= pair[0].specular);
    }
    // A drying stone is dull while it is still dark.
    assert_eq!(steps[30].roughness, dry.roughness);
    assert!(steps[30].albedo.x < 0.95 * dry.albedo.x);
    assert_eq!(steps[60].albedo, steps[100].albedo);
    assert!(steps[60].roughness > steps[100].roughness + 0.1);
    assert!((steps[100].roughness - 0.12).abs() < 1e-6);
    // The colour gets richer.
    let contrast = |m: &Material| m.albedo.x / m.albedo.z;
    assert!(contrast(&steps[100]) > contrast(&dry));
}

#[test]
fn water_never_roughens_a_surface_nor_changes_the_colour_of_metal() {
    let polished = Material {
        roughness: 0.03,
        ..limestone_material(Vec3::ONE)
    };
    assert_eq!(polished.wetted(1.0).roughness, 0.03);
    let metal = Material {
        albedo: Vec3::new(0.9, 0.7, 0.3),
        roughness: 0.6,
        metallic: 1.0,
        specular: 0.5,
    };
    let wet = metal.wetted(1.0);
    assert_eq!((wet.albedo, wet.specular), (metal.albedo, metal.specular));
    assert!((wet.roughness - 0.12).abs() < 1e-6);
}

#[test]
fn dry_limestone_is_pale_rough_and_warm() {
    let (mut dark, mut light) = (f32::MAX, 0.0_f32);
    for i in 0..4_000_u32 {
        let p = Vec3::new(
            i as f32 * 0.137,
            (i % 61) as f32 * 0.211,
            (i % 47) as f32 * 0.173,
        );
        let stone = limestone_material(p);
        assert!(stone.albedo.x > stone.albedo.z, "{p}");
        assert!((0.8..=0.96).contains(&stone.roughness), "{p}");
        assert_eq!((stone.metallic, stone.specular), (0.0, 0.04));
        dark = dark.min(stone.albedo.y);
        light = light.max(stone.albedo.y);
    }
    assert!(dark > 0.25 && light < 0.7, "{dark} {light}");
    assert!(light - dark > 0.1, "{dark} {light}");
}
