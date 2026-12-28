//! The built-in scenes must render the same bits on every platform and in every release.
use symplect3d::backend::CpuRayonBackend;
use symplect3d::render::{try_render_dual, DualRenderOutput, RenderConfig};
use symplect3d::scenes::BuiltinScene;

/// FNV-1a over both images and the raw geometry, which `geometry_hash` rounds to 0.1 mm.
fn hash(out: &DualRenderOutput) -> u64 {
    let geometry = out.geometry.iter().flat_map(|pixel| {
        let [a, b] = pixel.surface_id.to_le_bytes();
        let [c, d, e, f] = pixel.depth.to_bits().to_le_bytes();
        [a, b, c, d, e, f]
    });
    let images = out.beauty.rgb.iter().chain(&out.clay.rgb).copied();
    images
        .chain(geometry)
        .fold(0xcbf2_9ce4_8422_2325, |h, byte| {
            (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

#[test]
fn scene_bits_never_change() {
    // An intended change of a scene may update these values. Say so in the changelog.
    let expected = [
        (
            "sunset_pole_clouds",
            [0xf163_789c_b77b_d92b, 0x40ec_e8c1_ca11_82fd],
        ),
        (
            "snow_shore_macro",
            [0x44aa_c942_046d_f54a, 0x519c_7b97_c881_4697],
        ),
    ];
    // The odd width leaves a rest behind any fixed group of rays.
    let small = RenderConfig {
        width: 97,
        height: 55,
        samples: 1,
        frame: 0,
        fps: 30,
    };
    let later = RenderConfig {
        samples: 3,
        frame: 75,
        ..small
    };
    let actual: Vec<_> = BuiltinScene::all()
        .iter()
        .map(|scene| {
            let hashes = [small, later].map(|cfg| {
                hash(&try_render_dual(scene.build().as_ref(), &CpuRayonBackend, cfg).unwrap())
            });
            (scene.name(), hashes)
        })
        .collect();
    assert_eq!(actual, expected, "{actual:#x?}");
}
