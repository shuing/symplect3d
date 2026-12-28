//! The shishi-odoshi and its sound must return the same bits for any thread count and run.
use symplect3d::audio::ring;
use symplect3d::shishi_odoshi::{ShishiOdoshi, Tube, TubeStep};

/// Fills and tips the tube twice, then renders all blows. Returns every output bit.
fn garden(tube: Tube) -> (u64, Vec<u64>, Vec<u32>) {
    let mut shishi = ShishiOdoshi::new(tube).unwrap();
    let mut path = Vec::new();
    for _ in 0..16 * 30 {
        let spout = |_, angle| if angle > 0.2 { 1e-4 } else { 0.0 };
        shishi.step_with(TubeStep::default(), spout).unwrap();
        path.extend([
            shishi.volume().to_bits(),
            u64::from(shishi.angle().to_bits()),
            u64::from(shishi.spin().to_bits()),
            u64::from(shishi.water_level().to_bits()),
            u64::from(shishi.outflow().to_bits()),
            shishi.poured().to_bits(),
        ]);
    }
    let blows: Vec<_> = shishi.strikes().iter().map(|s| s.blow(&tube)).collect();
    let samples = ring(&tube.modes().unwrap(), &blows, 16 * 48_000).unwrap();
    let samples = samples.into_iter().map(f32::to_bits).collect();
    (shishi.state_hash(), path, samples)
}

#[test]
fn motion_and_sound_match_bit_for_bit_across_thread_counts() {
    let expected = garden(Tube::BAMBOO);
    assert!(expected.2.iter().any(|&s| f32::from_bits(s).abs() > 0.1));
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert!(
            pool.install(|| garden(Tube::BAMBOO)) == expected,
            "{threads} threads"
        );
    }
}

#[test]
fn motion_and_sound_bits_never_change() {
    // An intended change of the solver may update these values. Say so in the changelog.
    let small = Tube {
        mouth: 0.2,
        tail: 0.22,
        counterweight: 0.08,
        ..Tube::BAMBOO
    };
    let hashes = [Tube::BAMBOO, small].map(|tube| {
        let (state, _, samples) = garden(tube);
        let sound = samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
            });
        [state, sound]
    });
    let expected = [
        [0x0ee8_b0e3_75ab_08ba, 0xd0da_2d73_818f_58fd],
        [0x8724_5c3c_b567_c6f1, 0x84f4_1962_bf58_5de6],
    ];
    assert_eq!(hashes, expected, "{hashes:#x?}");
}
