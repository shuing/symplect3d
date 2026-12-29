// SPDX-License-Identifier: MIT
// Adapted from mino-minomushi/NatuPy · MIT · Copyright (c) 2026 るー (@ru__ru__ru__ru)
// dfc65a6cee27d32ca167632c95808764f6039b1a · src/natupy/model.py
// Rust translation for 400_bra with portable arithmetic and checked state updates.
// Adult avatars only. No medical or garment performance claims. See LICENSES/NatuPy-MIT.txt.

use super::*;

const DT: f64 = 1.0 / 60.0;
const LEFT: SwayConfig = SwayConfig {
    adult: true,
    side: Side::Left,
    softness: 1.0,
    damping: 1.0,
};

fn drive(tick: usize) -> ThoraxDrive {
    let (s, c) = (tick as f64 * 0.17).sin_cos();
    ThoraxDrive {
        specific_force: [3.0 * s, -GRAVITY + 5.0 * c, -2.0 * s],
        omega: [0.3 * c, -1.4 * s, 0.8 * c],
        alpha: [9.0 * s, 12.0 * c, -5.0 * s],
        arm: 0.75 * c,
    }
}

fn bits(points: Points19) -> [[u64; 3]; 19] {
    points.map(|xyz| xyz.map(f64::to_bits))
}

#[test]
fn adult_confirmation_precedes_tuning_and_rejected_steps_are_atomic() {
    assert!(matches!(
        SwayModel::new(SwayConfig {
            adult: false,
            softness: f64::NAN,
            ..LEFT
        }),
        Err(SwayError::NotAdult)
    ));
    let mut model = SwayModel::new(LEFT).unwrap();
    model.step(DT, drive(1)).unwrap();
    let mut control = model.clone();
    for dt in [0.0, -DT, f64::NAN, f64::INFINITY, 1.01] {
        assert!(model.step(dt, drive(3)).is_err());
    }
    for bad in [
        ThoraxDrive {
            arm: -1.00002,
            ..drive(2)
        },
        ThoraxDrive {
            alpha: [f64::NAN; 3],
            ..drive(2)
        },
        ThoraxDrive {
            omega: [f64::MAX; 3],
            ..drive(2)
        },
        ThoraxDrive {
            specific_force: [1e90; 3],
            ..drive(2)
        },
    ] {
        assert!(model.step(DT, bad).is_err());
    }
    for (s, d) in [(0.9, 1.0), (2.1, 1.0), (1.0, 0.2), (1.0, f64::NAN)] {
        assert_eq!(model.tune(s, d), Err(SwayError::InvalidTuning));
    }
    assert_eq!(
        bits(model.step(DT, drive(2)).unwrap()),
        bits(control.step(DT, drive(2)).unwrap())
    );
}

#[test]
fn standing_still_has_zero_displacement() {
    let mut model = SwayModel::new(LEFT).unwrap();
    for _ in 0..30 {
        let d = model.step(DT, ThoraxDrive::AT_REST).unwrap();
        assert_eq!(d, [[0.0; 3]; 19]);
        assert_eq!(model.positions(&d), *model.rest());
    }
}

#[test]
fn sine_and_abrupt_stop_match_python() {
    // Synthetic drive above, NatuPy dfc65a6c, left side. Millimetres at
    // tick 80, the first stationary input following 80 moving samples.
    let expected_mm = [
        [-0.9606242304, 0.3413565437, -0.2268718012],
        [-0.8412962342, 1.7901915056, -0.6490555631],
        [-1.2940543046, 0.0607627196, -0.1537232322],
        [-1.4032889109, 2.3300333620, -0.8415089539],
        [0.9476282363, 4.0306641815, -2.7443468721],
        [3.0518373669, 2.5952506023, -3.5586318878],
        [2.3888883052, 0.8239685444, -3.0158641052],
        [-0.4255179566, -1.6667343845, -0.4037995377],
        [-1.7715011153, 2.6083701132, -2.0057582296],
        [-1.2731928876, 4.8649277331, -4.6749242156],
        [1.4243538239, 0.6789383693, -4.8125133774],
        [1.1964535514, -0.5083716618, -2.8778920377],
        [-0.9912448501, -1.2654226787, -0.3944094049],
        [-1.0549575407, 2.5093247246, -1.2624504234],
        [-2.6450090148, 6.1825588587, -1.9429118479],
        [-1.1934199529, 1.7957389097, -2.0986869315],
        [0.9095087924, -0.7840019466, -2.6669731984],
        [0.5558612475, 1.3388984765, -0.3433521227],
        [-0.6224499992, 3.5747862414, -0.1390737403],
    ];
    let mut model = SwayModel::new(LEFT).unwrap();
    for tick in 0..80 {
        let d = model.step(DT, drive(tick)).unwrap();
        if tick == 0 {
            assert!((d[14][2] * 1000.0 - 12.4254597108).abs() < 1e-8);
        }
    }
    let actual = model.step(DT, ThoraxDrive::AT_REST).unwrap();
    for (i, xyz) in actual.iter().enumerate() {
        for (axis, x) in xyz.iter().enumerate() {
            assert!(
                (x * 1000.0 - expected_mm[i][axis]).abs() < 1e-8,
                "{} axis {axis}",
                POINTS[i]
            );
        }
    }
}

#[test]
fn right_side_mirrors_polar_and_axial_inputs() {
    let mut left = SwayModel::new(LEFT).unwrap();
    let mut right = SwayModel::new(SwayConfig {
        side: Side::Right,
        ..LEFT
    })
    .unwrap();
    let reflect = |[x, y, z]: [f64; 3]| [-x, y, z];
    assert_eq!(bits(left.rest().map(reflect)), bits(*right.rest()));
    for tick in 0..60 {
        let d = drive(tick);
        let mirrored = ThoraxDrive {
            specific_force: reflect(d.specific_force),
            omega: [d.omega[0], -d.omega[1], -d.omega[2]],
            alpha: [d.alpha[0], -d.alpha[1], -d.alpha[2]],
            arm: -d.arm,
        };
        let l = left.step(DT, d).unwrap();
        let r = right.step(DT, mirrored).unwrap();
        assert_eq!(bits(l.map(reflect)), bits(r));
        assert_eq!(
            bits(left.positions(&l).map(reflect)),
            bits(right.positions(&r))
        );
    }
}

#[test]
fn checkpoints_preserve_history_and_reset_preserves_tuning() {
    let mut model = SwayModel::new(LEFT).unwrap();
    for i in 0..32 {
        model.step(DT, drive(i)).unwrap();
    }
    let mut standard = model.clone();
    model.tune(2.0, 0.25).unwrap();
    assert_ne!(
        bits(model.step(DT, drive(32)).unwrap()),
        bits(standard.step(DT, drive(32)).unwrap())
    );
    let mut resumed = model.clone();
    for i in 33..90 {
        assert_eq!(
            bits(model.step(DT, drive(i)).unwrap()),
            bits(resumed.step(DT, drive(i)).unwrap())
        );
    }
    model.reset();
    let mut fresh = SwayModel::new(SwayConfig {
        softness: 2.0,
        damping: 0.25,
        ..LEFT
    })
    .unwrap();
    for (i, dt) in [DT, 0.001999, 0.002, 0.002001, DT].into_iter().enumerate() {
        assert_eq!(
            bits(model.step(dt, drive(i)).unwrap()),
            bits(fresh.step(dt, drive(i)).unwrap())
        );
    }
}
