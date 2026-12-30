//! A clear cove from the parts for it: whitewater wets the limestone, waves focus the sun on
//! the floor, and the sea takes its share of the colours.

use symplect3d::backend::CpuRayonBackend;
use symplect3d::caustics::{caustics, FloorGrid};
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::material::limestone_material;
use symplect3d::math::portable;
use symplect3d::refraction::ClearMedium;
use symplect3d::sdf::SdfSample;
use symplect3d::shore::{WaterSample, Whitewater, WhitewaterConfig};

fn boulder(p: Vec3) -> SdfSample {
    SdfSample::new(p.length() - 0.5, 1)
}

#[test]
fn the_surge_darkens_the_limestone_that_it_hits() {
    let mut water = Whitewater::new(WhitewaterConfig::default(), boulder).unwrap();
    let hit = Vec3::new(-0.495, 0.07, 0.0);
    let lee = Vec3::new(0.495, 0.07, 0.0);
    let look = |water: &Whitewater, p: Vec3| {
        let dry = limestone_material(p);
        (dry, dry.wetted(water.wetness(p)))
    };
    let (dry, before) = look(&water, hit);
    assert_eq!(before.albedo, dry.albedo);
    for _ in 0..10 {
        let surge = |_: Vec2| WaterSample {
            height: 0.02,
            velocity: Vec3::new(2.5, 0.0, 0.0),
        };
        water.step(surge, boulder).unwrap();
    }
    let (dry, wet) = look(&water, hit);
    assert!(wet.albedo.cmplt(dry.albedo * 0.95).all());
    let (dry, spared) = look(&water, lee);
    assert!((spared.albedo - dry.albedo).abs().max_element() < 0.03);
    assert_eq!(spared.roughness, dry.roughness);
}

#[test]
fn a_pale_floor_turns_turquoise_and_emerald_with_depth() {
    let grid = FloorGrid {
        origin: Vec2::splat(-0.4),
        cell: 0.05,
        nx: 16,
        nz: 16,
    };
    let ripples = |xz: Vec2| {
        let phase = 9.0 * xz.x + 4.0 * xz.y;
        let slope = 0.012 * portable::cos(phase);
        (0.012 * portable::sin(phase), Vec2::new(9.0, 4.0) * slope)
    };
    for (sea, strongest) in [
        (ClearMedium::mediterranean_turquoise(), 2),
        (ClearMedium::mediterranean_emerald(), 1),
    ] {
        let mean = |depth: f32| {
            let light = caustics(
                grid,
                Vec3::new(0.2, 0.9, 0.1).normalize(),
                sea.ior,
                ripples,
                |_| -depth,
                &CpuRayonBackend,
            )
            .unwrap();
            let floor = limestone_material(Vec3::new(0.3, -depth, 0.2)).wetted(1.0);
            let sun = light.iter().sum::<f32>() / light.len() as f32;
            // Down through the water and up again.
            let seen = floor.albedo * sea.transmittance(2.0 * depth) * sun;
            (seen, floor.albedo)
        };
        let (shallow, stone) = mean(0.3);
        let (deep, _) = mean(5.0);
        assert!(shallow.is_finite() && shallow.min_element() > 0.0);
        // The stone is warm, and five metres of water make it the colour of the sea.
        assert!(stone.x > stone.z && deep.x < 0.2 * deep.max_element());
        assert_eq!(deep.max_position(), strongest, "{deep}");
        assert!(deep.y > 0.25 * shallow.y, "{shallow} {deep}");
    }
}
