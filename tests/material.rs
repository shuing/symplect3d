//! Lighting rig: sky reflection and aerial perspective.
use glam::Vec3;
use symplect3d::material::{LightingRig, Material};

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
