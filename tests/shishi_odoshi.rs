//! The shishi-odoshi and its sound must return the same bits for any thread count and run.
use symplect3d::audio::ring;
use symplect3d::shishi_odoshi::{ShishiOdoshi, Strike, Tube, TubeState, TubeStep};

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

/// A litre a second while the tube is raised.
fn pour_on(shishi: &mut ShishiOdoshi, frames: u32) {
    for _ in 0..frames {
        let spout = |_, angle| if angle > 0.2 { 1e-3 } else { 0.0 };
        shishi.step_with(TubeStep::default(), spout).unwrap();
    }
}

fn load(from: &ShishiOdoshi) -> ShishiOdoshi {
    let mut to = ShishiOdoshi::new(*from.tube()).unwrap();
    to.set_state(from.state(), from.strikes()).unwrap();
    to
}

#[test]
fn a_saved_tube_resumes_with_the_same_bits() {
    // After a second, and once there are knocks to carry over.
    for saved_at in [30, 150] {
        let mut running = ShishiOdoshi::new(Tube::BAMBOO).unwrap();
        pour_on(&mut running, saved_at);
        assert_eq!(running.strikes().is_empty(), saved_at == 30);
        let mut loaded = load(&running);
        assert_eq!(loaded.state_hash(), running.state_hash());
        pour_on(&mut running, 300);
        pour_on(&mut loaded, 300);
        assert!(running.strikes().len() > 2);
        assert_eq!(loaded.state_hash(), running.state_hash());
        assert_eq!(loaded.strikes(), running.strikes());
    }
}

#[test]
fn every_state_of_a_running_tube_can_be_restored() {
    let lively = Tube {
        restitution: 0.9,
        friction: 0.0,
        ..Tube::BAMBOO
    };
    let heavy = Tube {
        counterweight: 1.0,
        ..Tube::BAMBOO
    };
    for tube in [Tube::BAMBOO, lively, heavy] {
        // A trickle, and a torrent that fills the chamber to the brim.
        for flow in [1e-4, 2e-3, 1.0] {
            let mut running = ShishiOdoshi::new(tube).unwrap();
            assert_eq!(load(&running).state_hash(), running.state_hash());
            for frame in 0..90 {
                let flow = if frame < 60 { flow } else { 0.0 };
                running.step_with(TubeStep::default(), |_, _| flow).unwrap();
                assert_eq!(load(&running).state_hash(), running.state_hash());
            }
            running.set(tube.dip, 0.0).unwrap();
            assert_eq!(load(&running).state_hash(), running.state_hash());
        }
    }
}

#[test]
fn an_impossible_tube_state_is_rejected_and_changes_nothing() {
    let mut shishi = ShishiOdoshi::new(Tube::BAMBOO).unwrap();
    pour_on(&mut shishi, 150);
    let good = shishi.state();
    let blows = shishi.strikes().to_vec();
    assert!(blows.len() >= 2 && good.volume > 0.0);
    let before = shishi.state_hash();
    let mut reject = |state: TubeState, blows: &[Strike]| {
        assert!(
            shishi.set_state(state, blows).is_err(),
            "{state:?} {blows:?}"
        );
        assert_eq!(shishi.state_hash(), before);
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in 0..7 {
            let mut s = good;
            *[
                &mut s.angle,
                &mut s.spin,
                &mut s.volume,
                &mut s.level,
                &mut s.time,
                &mut s.poured,
                &mut s.outflow,
            ][field] = bad;
            reject(s, &blows);
        }
    }
    for state in [
        TubeState { angle: 0.6, ..good },
        TubeState {
            angle: -0.6,
            ..good
        },
        TubeState { spin: 1e39, ..good },
        TubeState {
            volume: -1e-6,
            ..good
        },
        // The chamber holds less than a litre.
        TubeState {
            volume: 1e-2,
            ..good
        },
        TubeState {
            volume: good.volume + 1e-5,
            ..good
        },
        TubeState {
            level: good.level + 0.01,
            ..good
        },
        TubeState { level: 1.0, ..good },
        TubeState { time: -1.0, ..good },
        TubeState {
            poured: -1e-6,
            ..good
        },
        TubeState {
            outflow: -1e-6,
            ..good
        },
    ] {
        reject(state, &blows);
    }
    let first = blows[0];
    for blow in [
        Strike {
            time: -1.0,
            ..first
        },
        Strike {
            time: f64::NAN,
            ..first
        },
        Strike {
            time: good.time + 1.0,
            ..first
        },
        Strike {
            speed: -1.0,
            ..first
        },
        Strike {
            speed: f32::NAN,
            ..first
        },
        Strike {
            mass: -1.0,
            ..first
        },
        Strike {
            mass: f32::INFINITY,
            ..first
        },
    ] {
        reject(good, &[blow]);
    }
    let reversed: Vec<_> = blows.iter().rev().copied().collect();
    reject(good, &reversed);
}
