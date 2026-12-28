//! Elementary functions that return the same bits on every platform.
//!
//! `f32::sin`, `exp`, `powf` and their relatives call the C math library, whose rounding
//! differs between operating systems, library releases and even processors. The functions
//! here use only additions, multiplications, divisions and integer operations, which
//! IEEE 754 rounds alike everywhere. Call them in every kernel that shapes an image, a
//! simulation or a sound. `clippy.toml` rejects the methods of the standard library.
//!
//! [sin], [cos], [exp] and [powf] evaluate the polynomials of the Arm Optimized Routines
//! in `f64`, as glibc does since release 2.28. NaN results always have the bits of
//! [f32::NAN].
//!
//! ```
//! use symplect3d::math::portable::{cos, exp, powf, sin};
//!
//! assert_eq!(sin(1.0).to_bits(), 0x3f57_6aa4);
//! assert_eq!(cos(1.0).to_bits(), 0x3f0a_5140);
//! assert_eq!(exp(1.0).to_bits(), 0x402d_f854);
//! assert_eq!(powf(2.0, 0.5).to_bits(), 0x3fb5_04f3);
//! ```

// The constants, tables and evaluation order of sin, cos, exp and powf come from the Arm
// Optimized Routines, Copyright (c) 2017-2019 Arm Limited, used under the MIT License. Its
// permission notice is the one in the LICENSE file of this repository.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI, FRAC_PI_2, LN_10, LN_2, LOG2_E};

/// Adding this to an f64 far below 2^51 rounds it to an integer, ties to even, and leaves
/// that integer in the low bits.
const ROUND: f64 = 6_755_399_441_055_744.0;

/// The bits of 2/π. Each word starts 8 bits after the one before.
const TWO_OVER_PI_BITS: [u32; 24] = [
    0xa2, 0xa2f9, 0xa2f983, 0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529, 0x441529fc,
    0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db,
    0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
];

/// The nearest multiple of π/2, modulo 4, and what remains of `x`. The magnitude of `x`
/// must be below 120.
#[inline]
fn quadrant(x: f64) -> (i32, f64) {
    let shifted = x * FRAC_2_PI + ROUND;
    let turns = shifted - ROUND;
    (shifted.to_bits() as i32, x - turns * FRAC_PI_2)
}

/// [quadrant] for any finite `x` of at least 2 in magnitude, from an exact product with 2/π.
#[cold]
fn quadrant_large(x: f32) -> (i32, f64) {
    let bits = x.to_bits();
    let words = &TWO_OVER_PI_BITS[((bits >> 26) & 15) as usize..];
    let mantissa = ((bits & 0x00ff_ffff) | 0x0080_0000) << ((bits >> 23) & 7);
    let product = |word: u32| u64::from(mantissa) * u64::from(word);
    let turns =
        ((product(words[8]) >> 32) | (product(words[0]) << 32)).wrapping_add(product(words[4]));
    let whole = turns.wrapping_add(1 << 61) >> 62;
    let rest = turns.wrapping_sub(whole << 62) as i64 as f64 * (FRAC_PI_2 / (1_u64 << 62) as f64);
    if x < 0.0 {
        (-(whole as i32), -rest)
    } else {
        (whole as i32, rest)
    }
}

/// Sine of `quadrant` quarter turns plus `x`, for `|x|` up to π/4.
#[inline]
fn sine(quadrant: i32, x: f64) -> f32 {
    let x2 = x * x;
    // The compiler can evaluate both in one vector, which beats a mispredicted branch.
    let sin = {
        let x3 = x * x2;
        let high = 0.008_332_178_146_138_854 + x2 * -0.000_195_172_989_813_857_25;
        (x + x3 * -0.166_666_549_437_010_84) + x3 * x2 * high
    };
    let cos = {
        let x4 = x2 * x2;
        let high = -0.001_388_676_379_437_604 + x2 * 2.439_045_070_356_454_2e-5;
        let low = 1.0 + x2 * -0.499_999_997_251_082_24;
        (low + x4 * 0.041_666_623_324_344_516) + x4 * x2 * high
    };
    let value = if quadrant & 1 == 0 { sin } else { cos } as f32;
    if quadrant & 2 == 0 {
        value
    } else {
        -value
    }
}

/// Sine of `x` radians, within 0.57 ULP.
#[inline]
pub fn sin(x: f32) -> f32 {
    if x.abs() < 120.0 {
        if x.abs() < 1.0 / 4096.0 {
            // Exact to rounding, and keeps the sign of zero.
            return x;
        }
        let (quadrant, rest) = quadrant(f64::from(x));
        return sine(quadrant, rest);
    }
    sin_large(x, 0)
}

/// Cosine of `x` radians, within 0.57 ULP.
#[inline]
pub fn cos(x: f32) -> f32 {
    if x.abs() < 120.0 {
        let (quadrant, rest) = quadrant(f64::from(x));
        return sine(quadrant.wrapping_add(1), rest);
    }
    sin_large(x, 1)
}

#[cold]
fn sin_large(x: f32, quarter_turns: i32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    let (quadrant, rest) = quadrant_large(x);
    sine(quadrant + quarter_turns, rest)
}

/// Tangent of `x` radians, within 0.52 ULP. Slower than [sin] and [cos].
pub fn tan(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let (quadrant, rest) = if x.abs() < 120.0 {
        quadrant(f64::from(x))
    } else {
        quadrant_large(x)
    };
    let (sin, cos) = super::sin_cos(rest);
    if quadrant & 1 == 0 {
        (sin / cos) as f32
    } else {
        (-cos / sin) as f32
    }
}

/// The bits of 2^(i/32), minus `i << 47` so that adding `k << 47` gives 2^(k/32).
const EXP2: [u64; 32] = [
    0x3ff0000000000000,
    0x3fefd9b0d3158574,
    0x3fefb5586cf9890f,
    0x3fef9301d0125b51,
    0x3fef72b83c7d517b,
    0x3fef54873168b9aa,
    0x3fef387a6e756238,
    0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715,
    0x3feef1a7373aa9cb,
    0x3feedea64c123422,
    0x3feece086061892d,
    0x3feebfdad5362a27,
    0x3feeb42b569d4f82,
    0x3feeab07dd485429,
    0x3feea47eb03a5585,
    0x3feea09e667f3bcd,
    0x3fee9f75e8ec5f74,
    0x3feea11473eb0187,
    0x3feea589994cce13,
    0x3feeace5422aa0db,
    0x3feeb737b0cdc5e5,
    0x3feec49182a3f090,
    0x3feed503b23e255d,
    0x3feee89f995ad3ad,
    0x3feeff76f2fb5e47,
    0x3fef199bdd85529c,
    0x3fef3720dcef9069,
    0x3fef5818dcfba487,
    0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da,
    0x3fefd0765b6e4540,
];

/// Polynomial for 2^r with `|r|` up to 1/64, without the constant term 1.
const EXP2_TERMS: [f64; 3] = [
    0.055_503_615_593_415_35,
    0.240_228_452_244_572_2,
    0.693_147_180_691_620_3,
];

/// 2^(k/32) times a power of two or of `e` near 1, given by the polynomial
/// `1 + c r + b r^2 + a r^3` in the remainder `r`.
#[inline]
fn exp2_split(k: u64, r: f64, [a, b, c]: [f64; 3]) -> f64 {
    let scale = f64::from_bits(EXP2[(k % 32) as usize].wrapping_add(k << 47));
    ((a * r + b) * (r * r) + (c * r + 1.0)) * scale
}

/// `e` to the power of `x`, within 0.51 ULP.
#[inline]
pub fn exp(x: f32) -> f32 {
    const TERMS: [f64; 3] = [
        EXP2_TERMS[0] / 32768.0,
        EXP2_TERMS[1] / 1024.0,
        EXP2_TERMS[2] / 32.0,
    ];
    // Beyond this range every result is 0 or infinite in f32.
    if x.abs() < 150.0 {
        let z = 32.0 * LOG2_E * f64::from(x);
        let k = z + ROUND;
        return exp2_split(k.to_bits(), z - (k - ROUND), TERMS) as f32;
    }
    if x.is_nan() {
        f32::NAN
    } else if x > 0.0 {
        f32::INFINITY
    } else {
        0.0
    }
}

/// `1/c` and `log2(c)` for 16 values `c` spread over [0.7, 1.4).
const LOG2: [(f64, f64); 16] = [
    (1.398907162146528, -0.48430022186289673),
    (1.3403141896637998, -0.42257122959194704),
    (1.286432210124115, -0.3633754347673556),
    (1.2367150214269895, -0.30651309567405577),
    (1.1906977166711752, -0.25180720160537634),
    (1.1479821020556429, -0.19910014943794563),
    (1.1082251448272158, -0.14825100623281615),
    (1.0711297413057381, -0.09913323807318392),
    (1.036437278977283, -0.051632812977629436),
    (1.0, 0.0),
    (0.9492859795739057, 0.07508531937943004),
    (0.8951049428609004, 0.15987125980713107),
    (0.8476821620351103, 0.2384046664317681),
    (0.8050314851692001, 0.31288288605863257),
    (0.7664671008843108, 0.38370422656453185),
    (0.731428603316328, 0.451211048935815),
];

/// Base-2 logarithm of a positive number with the bits of an f32. The exponent may lie
/// below the range of f32, so that subnormal numbers can be normalized first.
#[inline]
fn log2(bits: u32) -> f64 {
    let offset = bits.wrapping_sub(0x3f33_0000);
    let (inverse, log) = LOG2[((offset >> 19) & 15) as usize];
    let exponent = offset & 0xff80_0000;
    let r = f64::from(f32::from_bits(bits.wrapping_sub(exponent))) * inverse - 1.0;
    let r2 = r * r;
    let high = 0.288_457_581_109_214 * r + -0.360_926_062_297_131_64;
    let mid = 0.480_898_481_472_577 * r + -0.721_347_467_500_629_1;
    let low = 1.442_695_040_877_434_2 * r + (log + f64::from(exponent as i32 >> 23));
    high * (r2 * r2) + (mid * r2 + low)
}

/// `x` to the power of `y`, within 0.83 ULP. Special cases follow IEEE 754, so
/// `powf(x, 0.0)` and `powf(1.0, y)` are 1 even for NaN.
#[inline]
pub fn powf(x: f32, y: f32) -> f32 {
    if (f32::MIN_POSITIVE..f32::INFINITY).contains(&x) && y.is_finite() {
        return exp2(f64::from(y) * log2(x.to_bits()));
    }
    powf_special(x, y)
}

/// Rounds 2^x to f32.
#[inline]
fn exp2(x: f64) -> f32 {
    if x >= 128.0 {
        return f32::INFINITY;
    }
    if x <= -150.0 {
        return 0.0;
    }
    let k = x + ROUND / 32.0;
    exp2_split(k.to_bits(), x - (k - ROUND / 32.0), EXP2_TERMS) as f32
}

/// Bases that are not positive normal numbers, and exponents that are not finite.
#[cold]
fn powf_special(x: f32, y: f32) -> f32 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let magnitude = x.abs();
    if y.is_infinite() {
        return if magnitude == 1.0 {
            1.0
        } else if (magnitude > 1.0) == (y > 0.0) {
            f32::INFINITY
        } else {
            0.0
        };
    }
    // Every f32 from 2^24 upward is an even integer. Below that the cast is exact.
    let even = y.abs() >= 16_777_216.0;
    let odd = !even && y as i32 & 1 == 1;
    let whole = even || y as i32 as f32 == y;
    let result = if magnitude == 0.0 || magnitude.is_infinite() {
        if (magnitude == 0.0) == (y > 0.0) {
            0.0
        } else {
            f32::INFINITY
        }
    } else if x < 0.0 && !whole {
        return f32::NAN;
    } else if magnitude < f32::MIN_POSITIVE {
        let normal = (magnitude * 8_388_608.0).to_bits();
        exp2(f64::from(y) * log2(normal.wrapping_sub(23 << 23)))
    } else {
        exp2(f64::from(y) * log2(magnitude.to_bits()))
    };
    if x.is_sign_negative() && whole && odd {
        -result
    } else {
        result
    }
}

/// `e^x - 1` for `|x|` up to 0.35 from its Taylor series.
fn exp_m1_taylor(x: f64) -> f64 {
    let mut sum = 0.0;
    for n in (3..=14).rev() {
        sum = (1.0 + sum) * x / f64::from(n);
    }
    x + x * x * 0.5 * (1.0 + sum)
}

/// `e` to the power of `x`, within 1 ULP of f64 for normal results.
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    // Results outside the range of f64 overflow or vanish below without special cases.
    let x = x.clamp(-746.0, 710.0);
    const LN2_HIGH: f64 = 0.693_147_180_558_298_7;
    const LN2_LOW: f64 = 1.646_594_958_289_708_2e-12;
    let k = (x * LOG2_E + ROUND) - ROUND;
    let rest = exp_m1_taylor((x - k * LN2_HIGH) - k * LN2_LOW);
    // Two factors keep each power of two inside the range of f64.
    let half = k as i64 / 2;
    let power = |n: i64| f64::from_bits(((n + 1023) as u64) << 52);
    (1.0 + rest) * power(half) * power(k as i64 - half)
}

/// `e^x - 1`, accurate near zero.
pub(crate) fn exp_m1_f64(x: f64) -> f64 {
    if x.abs() < 0.35 {
        // Keeps the sign of zero.
        return if x == 0.0 { x } else { exp_m1_taylor(x) };
    }
    exp_f64(x) - 1.0
}

/// Natural logarithm of a positive normal number.
pub(crate) fn ln_f64(x: f64) -> f64 {
    debug_assert!((f64::MIN_POSITIVE..f64::INFINITY).contains(&x));
    // Split x into 2^k m with m near 1, then sum the series of 2 artanh((m - 1) / (m + 1)).
    let offset = x.to_bits().wrapping_sub(FRAC_1_SQRT_2.to_bits());
    let k = offset as i64 >> 52;
    let m = f64::from_bits(x.to_bits().wrapping_sub((k as u64) << 52));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut sum = 0.0;
    for n in (1..=11).rev() {
        sum = (sum + 1.0 / f64::from(2 * n + 1)) * z;
    }
    2.0 * s * sum + 2.0 * s + k as f64 * LN_2
}

/// Decimal logarithm of a positive normal number.
pub(crate) fn log10_f64(x: f64) -> f64 {
    ln_f64(x) / LN_10
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Name, function, reference and largest error in ULP.
    type Unary = (&'static str, fn(f32) -> f32, fn(f64) -> f64, f64);

    const UNARY: [Unary; 4] = [
        ("sin", sin, f64::sin, 0.57),
        ("cos", cos, f64::cos, 0.57),
        ("tan", tan, f64::tan, 0.52),
        ("exp", exp, f64::exp, 0.51),
    ];

    /// Every 65,537th bit pattern, so all exponents, both signs, infinities and NaN occur.
    fn sweep() -> impl Iterator<Item = f32> {
        (0..=u32::MAX).step_by(65_537).map(f32::from_bits)
    }

    /// Pairs whose powers mostly stay finite, then pairs of arbitrary bits.
    fn pairs() -> impl Iterator<Item = (f32, f32)> {
        let word = |i, salt| crate::math::hash_u32(crate::math::hash_u32(i) ^ salt);
        let near = move |i| {
            let x = f32::from_bits(0x3c00_0000 + (word(i, 1) >> 5));
            (x, (word(i, 2) as f32 / 2.0_f32.powi(31) - 1.0) * 14.0)
        };
        let any = move |i| (f32::from_bits(word(i, 3)), f32::from_bits(word(i, 4)));
        (0..40_000).map(near).chain((0..40_000).map(any))
    }

    /// Distance from the exact result in units of the last place of an f32.
    fn error(result: f32, exact: f64) -> f64 {
        let magnitude = (exact.abs() as f32).max(f32::MIN_POSITIVE);
        let power_of_two = f32::from_bits(magnitude.to_bits() & 0x7f80_0000);
        let ulp = f64::from(power_of_two) * f64::from(f32::EPSILON);
        (f64::from(result) - exact).abs() / ulp
    }

    #[test]
    fn every_platform_returns_the_same_bits() {
        let checksum = |results: &mut dyn Iterator<Item = f32>| {
            results.fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
                (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
            })
        };
        let [sine, cosine, tangent, power_of_e] =
            UNARY.map(|(_, f, ..)| checksum(&mut sweep().map(f)));
        let power = checksum(&mut pairs().map(|(x, y)| powf(x, y)));
        // Kernels round the f64 results to f32, but their last bits must agree as well.
        let wide = checksum(&mut (-3000..3000).flat_map(|i| {
            let x = f64::from(i) / 64.0;
            let positive = x * x + 0.01;
            [
                exp_f64(x),
                exp_m1_f64(x),
                ln_f64(positive),
                log10_f64(positive),
            ]
            .map(|value| f32::from_bits(value.to_bits() as u32))
        }));
        let sums = [sine, cosine, tangent, power_of_e, power, wide];
        let expected = [
            0xda06_65bd_831a_5548,
            0xff86_097f_3a12_5874,
            0x0117_b118_7f00_ad58,
            0xb7b7_653c_7508_e5fc,
            0xc5ec_9bed_42b5_faf4,
            0x864d_e1fb_d4f5_14f4,
        ];
        assert_eq!(sums, expected, "{sums:#x?}");
    }

    #[test]
    fn results_are_accurate() {
        for (name, f, exact, bound) in UNARY {
            for x in sweep().filter(|x| x.is_finite()) {
                let exact = exact(f64::from(x));
                if exact.abs() < f64::from(f32::MAX) {
                    let error = error(f(x), exact);
                    assert!(error < bound, "{name}({x:e}) is off by {error} ULP");
                }
            }
        }
        for (x, y) in pairs() {
            let exact = f64::from(x).powf(f64::from(y));
            if exact.abs() < f64::from(f32::MAX) {
                let error = error(powf(x, y), exact);
                assert!(error < 0.83, "powf({x:e}, {y:e}) is off by {error} ULP");
            }
        }
        for i in -40_000..40_000 {
            let x = f64::from(i) / 57.0;
            for (ours, exact, bound) in [
                (exp_f64(x), x.exp(), 2.0),
                (exp_m1_f64(x), x.exp_m1(), 5.0),
                (ln_f64(1.0 + x.abs()), (1.0 + x.abs()).ln(), 4.0),
                (log10_f64(1.0 + x.abs()), (1.0 + x.abs()).log10(), 5.0),
            ] {
                assert!(
                    (ours - exact).abs() <= bound * f64::EPSILON * exact.abs(),
                    "{x}"
                );
            }
        }
    }

    #[test]
    fn special_values_follow_the_standard_library() {
        // Equal bits, except that every NaN is the canonical one. The reference is computed
        // in f64 and rounded once, because the f32 functions of some C libraries round
        // powf(16777215.0, 1.5) the wrong way.
        let agree = |ours: f32, std: f64| {
            let std = if std.is_nan() { f32::NAN } else { std as f32 };
            ours.to_bits() == std.to_bits()
        };
        let tiny = f32::from_bits(1);
        let mut values = vec![
            0.0,
            tiny,
            f32::MIN_POSITIVE,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            88.8,
            104.0,
        ];
        values.extend([
            8_388_607.0,
            16_777_215.0,
            16_777_216.0,
            f32::MAX,
            f32::INFINITY,
        ]);
        values.push(f32::NAN);
        values.extend(values.clone().iter().map(|x| -x));
        assert_eq!(powf(16_777_215.0, 1.5).to_bits(), 0x517f_ffff);
        for &x in &values {
            let wide = f64::from(x);
            for (name, ours, std) in [
                ("sin", sin(x), wide.sin()),
                ("cos", cos(x), wide.cos()),
                ("exp", exp(x), wide.exp()),
            ] {
                assert!(agree(ours, std), "{name}({x:e}) = {ours:e}, not {std:e}");
            }
            for &y in &values {
                let (ours, std) = (powf(x, y), wide.powf(f64::from(y)));
                assert!(
                    agree(ours, std),
                    "powf({x:e}, {y:e}) = {ours:e}, not {std:e}"
                );
            }
        }
        assert_eq!(tan(-0.0).to_bits(), (-0.0_f32).to_bits());
        assert!(tan(f32::INFINITY).is_nan() && tan(f32::NAN).is_nan());
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_m1_f64(f64::NEG_INFINITY), -1.0);
        assert!(exp_f64(f64::NAN).is_nan() && exp_m1_f64(f64::NAN).is_nan());
        assert_eq!(exp_m1_f64(-0.0).to_bits(), (-0.0_f64).to_bits());
    }
}
