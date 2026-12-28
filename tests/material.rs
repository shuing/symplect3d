//! Lighting rig: sky reflection and aerial perspective.
use glam::Vec3;
use symplect3d::color::{linear_to_srgb, tonemap_agx};
use symplect3d::material::{AerialPerspective, LightingRig, Material};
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
