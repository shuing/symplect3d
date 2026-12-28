//! Lanes of `f32`: four in an array that the compiler turns into a vector, four in a NEON
//! register through `std::arch`, and [Twice] as many of either.

use std::array::from_fn;
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Not, Sub};

use symplect3d::math::portable;

pub trait Lanes
where
    Self: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>,
{
    /// Integers that wrap on overflow. In a mask, each lane has all bits set or none.
    type Bits: Copy
        + Add<Output = Self::Bits>
        + Mul<Output = Self::Bits>
        + BitAnd<Output = Self::Bits>
        + BitOr<Output = Self::Bits>
        + BitXor<Output = Self::Bits>
        + Not<Output = Self::Bits>;

    const LANES: usize;

    fn splat(v: f32) -> Self;
    fn from_fn(lane: impl Fn(usize) -> f32) -> Self;
    fn lane(self, i: usize) -> f32;
    /// Reads the first values of a slice that has enough of them.
    fn load(from: &[f32]) -> Self;
    fn store(self, to: &mut [f32]);

    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    fn less(self, other: Self) -> Self::Bits;
    fn less_equal(self, other: Self) -> Self::Bits;
    fn select(mask: Self::Bits, yes: Self, no: Self) -> Self;

    fn int(v: u32) -> Self::Bits;
    fn int_lane(v: Self::Bits, i: usize) -> u32;
    /// Rounds toward zero and saturates like `as i32`.
    fn whole(self) -> Self::Bits;
    /// The value of integers below 2^31.
    fn float(v: Self::Bits) -> Self;
    fn shift_right(v: Self::Bits, by: Self::Bits) -> Self::Bits;
    fn pick(mask: Self::Bits, yes: Self::Bits, no: Self::Bits) -> Self::Bits;
    /// Whether any bit is set.
    fn any(v: Self::Bits) -> bool;

    /// [portable::sin] for magnitudes from 1/4096 up to 120.
    fn sin_moderate(self) -> Self;

    #[inline(always)]
    fn all(mask: Self::Bits) -> bool {
        !Self::any(!mask)
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Self::select(self.less(other), self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Self::select(other.less(self), self, other)
    }

    /// Not NaN and not infinite.
    #[inline(always)]
    fn finite(self) -> Self::Bits {
        self.abs().less(Self::splat(f32::INFINITY))
    }

    #[inline(always)]
    fn sin(self) -> Self {
        let size = self.abs();
        let small = size.less(Self::splat(1.0 / 4096.0));
        let sin = Self::select(small, self, self.sin_moderate());
        if Self::all(size.less(Self::splat(120.0))) {
            return sin;
        }
        Self::from_fn(|i| match size.lane(i) < 120.0 {
            true => sin.lane(i),
            false => portable::sin(self.lane(i)),
        })
    }
}

/// Two of the same, for twice as many lanes.
#[derive(Clone, Copy)]
pub struct Twice<T>([T; 2]);

impl<T: Copy> Twice<T> {
    #[inline(always)]
    fn both(v: T) -> Self {
        Self([v, v])
    }

    #[inline(always)]
    fn each<U>(self, f: impl Fn(T) -> U) -> Twice<U> {
        let [a, b] = self.0;
        Twice([f(a), f(b)])
    }

    #[inline(always)]
    fn with<U: Copy, V>(self, other: Twice<U>, f: impl Fn(T, U) -> V) -> Twice<V> {
        let ([a, b], [c, d]) = (self.0, other.0);
        Twice([f(a, c), f(b, d)])
    }
}

macro_rules! twice {
    ($($trait:ident $method:ident;)*) => {$(
        impl<T: Copy + $trait<Output = T>> $trait for Twice<T> {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                self.with(other, T::$method)
            }
        }
    )*};
}

twice! {
    Add add;
    Sub sub;
    Mul mul;
    Div div;
    BitAnd bitand;
    BitOr bitor;
    BitXor bitxor;
}

impl<T: Copy + Not<Output = T>> Not for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        self.each(T::not)
    }
}

impl<L: Lanes> Lanes for Twice<L> {
    type Bits = Twice<L::Bits>;

    const LANES: usize = 2 * L::LANES;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self::both(L::splat(v))
    }

    #[inline(always)]
    fn from_fn(lane: impl Fn(usize) -> f32) -> Self {
        Self([L::from_fn(&lane), L::from_fn(|i| lane(L::LANES + i))])
    }

    #[inline(always)]
    fn lane(self, i: usize) -> f32 {
        self.0[i / L::LANES].lane(i % L::LANES)
    }

    #[inline(always)]
    fn load(from: &[f32]) -> Self {
        let (low, high) = from.split_at(L::LANES);
        Self([L::load(low), L::load(high)])
    }

    #[inline(always)]
    fn store(self, to: &mut [f32]) {
        let (low, high) = to.split_at_mut(L::LANES);
        self.0[0].store(low);
        self.0[1].store(high);
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.each(L::abs)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.each(L::sqrt)
    }

    #[inline(always)]
    fn floor(self) -> Self {
        self.each(L::floor)
    }

    #[inline(always)]
    fn less(self, other: Self) -> Self::Bits {
        self.with(other, L::less)
    }

    #[inline(always)]
    fn less_equal(self, other: Self) -> Self::Bits {
        self.with(other, L::less_equal)
    }

    #[inline(always)]
    fn select(mask: Self::Bits, yes: Self, no: Self) -> Self {
        let ([a, b], [c, d], [e, f]) = (mask.0, yes.0, no.0);
        Self([L::select(a, c, e), L::select(b, d, f)])
    }

    #[inline(always)]
    fn int(v: u32) -> Self::Bits {
        Twice::both(L::int(v))
    }

    #[inline(always)]
    fn int_lane(v: Self::Bits, i: usize) -> u32 {
        L::int_lane(v.0[i / L::LANES], i % L::LANES)
    }

    #[inline(always)]
    fn whole(self) -> Self::Bits {
        self.each(L::whole)
    }

    #[inline(always)]
    fn float(v: Self::Bits) -> Self {
        v.each(L::float)
    }

    #[inline(always)]
    fn shift_right(v: Self::Bits, by: Self::Bits) -> Self::Bits {
        v.with(by, L::shift_right)
    }

    #[inline(always)]
    fn pick(mask: Self::Bits, yes: Self::Bits, no: Self::Bits) -> Self::Bits {
        let ([a, b], [c, d], [e, f]) = (mask.0, yes.0, no.0);
        Twice([L::pick(a, c, e), L::pick(b, d, f)])
    }

    #[inline(always)]
    fn any(v: Self::Bits) -> bool {
        L::any(v.0[0] | v.0[1])
    }

    #[inline(always)]
    fn sin_moderate(self) -> Self {
        self.each(L::sin_moderate)
    }
}

/// Rounds to an integer in the low bits, as in [portable].
const ROUND: f64 = 6_755_399_441_055_744.0;
/// Coefficients of [portable::sin] and [portable::cos].
const SIN: [f64; 3] = [
    -0.166_666_549_437_010_84,
    0.008_332_178_146_138_854,
    -0.000_195_172_989_813_857_25,
];
const COS: [f64; 4] = [
    -0.499_999_997_251_082_24,
    0.041_666_623_324_344_516,
    -0.001_388_676_379_437_604,
    2.439_045_070_356_454_2e-5,
];

/// Four lanes and not more: in a longer array, rustc makes a loop of a list of equal lanes, and
/// on macOS LLVM makes a call to `memset_pattern16` of the loop, for every constant.
#[derive(Clone, Copy)]
pub struct Array<T>([T; 4]);

impl<T: Copy> Array<T> {
    #[inline(always)]
    fn all(v: T) -> Self {
        Self([v, v, v, v])
    }

    #[inline(always)]
    fn each<U>(self, f: impl Fn(T) -> U) -> Array<U> {
        Array(from_fn(|i| f(self.0[i])))
    }

    #[inline(always)]
    fn with<U: Copy, V>(self, other: Array<U>, f: impl Fn(T, U) -> V) -> Array<V> {
        Array(from_fn(|i| f(self.0[i], other.0[i])))
    }
}

macro_rules! array {
    ($($type:ident $trait:ident $method:ident $lane:expr;)*) => {$(
        impl $trait for Array<$type> {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                self.with(other, $lane)
            }
        }
    )*};
}

array! {
    f32 Add add |a, b| a + b;
    f32 Sub sub |a, b| a - b;
    f32 Mul mul |a, b| a * b;
    f32 Div div |a, b| a / b;
    f64 Add add |a, b| a + b;
    f64 Sub sub |a, b| a - b;
    f64 Mul mul |a, b| a * b;
    u32 Add add u32::wrapping_add;
    u32 Mul mul u32::wrapping_mul;
    u32 BitAnd bitand |a, b| a & b;
    u32 BitOr bitor |a, b| a | b;
    u32 BitXor bitxor |a, b| a ^ b;
}

impl Not for Array<u32> {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        self.each(|v| !v)
    }
}

#[inline(always)]
fn mask(v: bool) -> u32 {
    if v {
        !0
    } else {
        0
    }
}

impl Lanes for Array<f32> {
    type Bits = Array<u32>;

    const LANES: usize = 4;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        Self::all(v)
    }

    #[inline(always)]
    fn from_fn(lane: impl Fn(usize) -> f32) -> Self {
        Self(from_fn(lane))
    }

    #[inline(always)]
    fn lane(self, i: usize) -> f32 {
        self.0[i]
    }

    #[inline(always)]
    fn load(from: &[f32]) -> Self {
        Self(*from.first_chunk().expect("too few values"))
    }

    #[inline(always)]
    fn store(self, to: &mut [f32]) {
        *to.first_chunk_mut().expect("too few values") = self.0;
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.each(f32::abs)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.each(f32::sqrt)
    }

    #[inline(always)]
    fn floor(self) -> Self {
        self.each(f32::floor)
    }

    #[inline(always)]
    fn less(self, other: Self) -> Self::Bits {
        self.with(other, |a, b| mask(a < b))
    }

    #[inline(always)]
    fn less_equal(self, other: Self) -> Self::Bits {
        self.with(other, |a, b| mask(a <= b))
    }

    #[inline(always)]
    fn select(mask: Self::Bits, yes: Self, no: Self) -> Self {
        Self(from_fn(|i| match mask.0[i] {
            0 => no.0[i],
            _ => yes.0[i],
        }))
    }

    #[inline(always)]
    fn int(v: u32) -> Self::Bits {
        Array::all(v)
    }

    #[inline(always)]
    fn int_lane(v: Self::Bits, i: usize) -> u32 {
        v.0[i]
    }

    #[inline(always)]
    fn whole(self) -> Self::Bits {
        self.each(|v| v as i32 as u32)
    }

    #[inline(always)]
    fn float(v: Self::Bits) -> Self {
        v.each(|v| v as i32 as f32)
    }

    #[inline(always)]
    fn shift_right(v: Self::Bits, by: Self::Bits) -> Self::Bits {
        v.with(by, u32::wrapping_shr)
    }

    #[inline(always)]
    fn pick(mask: Self::Bits, yes: Self::Bits, no: Self::Bits) -> Self::Bits {
        Array(from_fn(|i| match mask.0[i] {
            0 => no.0[i],
            _ => yes.0[i],
        }))
    }

    #[inline(always)]
    fn any(v: Self::Bits) -> bool {
        v.0.into_iter().fold(0, BitOr::bitor) != 0
    }

    #[inline(always)]
    fn sin_moderate(self) -> Self {
        let all = Array::<f64>::all;
        let x = self.each(f64::from);
        let shifted = x * all(FRAC_2_PI) + all(ROUND);
        let x = x - (shifted - all(ROUND)) * all(FRAC_PI_2);
        let x2 = x * x;
        let x3 = x * x2;
        let x4 = x2 * x2;
        let sin = (x + x3 * all(SIN[0])) + x3 * x2 * (all(SIN[1]) + x2 * all(SIN[2]));
        let cos = ((all(1.0) + x2 * all(COS[0])) + x4 * all(COS[1]))
            + x4 * x2 * (all(COS[2]) + x2 * all(COS[3]));
        Self(from_fn(|i| {
            let quadrant = shifted.0[i].to_bits();
            let value = match quadrant & 1 {
                0 => sin.0[i],
                _ => cos.0[i],
            } as f32;
            f32::from_bits(value.to_bits() ^ ((quadrant as u32 & 2) << 30))
        }))
    }
}

#[cfg(target_arch = "aarch64")]
pub use neon::Neon;

// NEON belongs to every aarch64 target, so its functions need no check. Newer compilers
// accept these calls without unsafe.
#[cfg(target_arch = "aarch64")]
#[allow(unused_unsafe)]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct Neon(float32x4_t);

    #[derive(Clone, Copy)]
    pub struct NeonBits(uint32x4_t);

    macro_rules! neon {
        ($($type:ident $trait:ident $method:ident $function:ident;)*) => {$(
            impl $trait for $type {
                type Output = Self;
                #[inline(always)]
                fn $method(self, other: Self) -> Self {
                    unsafe { Self($function(self.0, other.0)) }
                }
            }
        )*};
    }

    neon! {
        Neon Add add vaddq_f32;
        Neon Sub sub vsubq_f32;
        Neon Mul mul vmulq_f32;
        Neon Div div vdivq_f32;
        NeonBits Add add vaddq_u32;
        NeonBits Mul mul vmulq_u32;
        NeonBits BitAnd bitand vandq_u32;
        NeonBits BitOr bitor vorrq_u32;
        NeonBits BitXor bitxor veorq_u32;
    }

    impl Not for NeonBits {
        type Output = Self;
        #[inline(always)]
        fn not(self) -> Self {
            unsafe { Self(vmvnq_u32(self.0)) }
        }
    }

    impl Lanes for Neon {
        type Bits = NeonBits;

        const LANES: usize = 4;

        #[inline(always)]
        fn splat(v: f32) -> Self {
            unsafe { Self(vdupq_n_f32(v)) }
        }

        #[inline(always)]
        fn from_fn(lane: impl Fn(usize) -> f32) -> Self {
            let v: [f32; 4] = from_fn(lane);
            Self::load(&v)
        }

        #[inline(always)]
        fn lane(self, i: usize) -> f32 {
            let mut v = [0.0; 4];
            self.store(&mut v);
            v[i]
        }

        #[inline(always)]
        fn load(from: &[f32]) -> Self {
            let from: &[f32; 4] = from.first_chunk().expect("too few values");
            unsafe { Self(vld1q_f32(from.as_ptr())) }
        }

        #[inline(always)]
        fn store(self, to: &mut [f32]) {
            let to: &mut [f32; 4] = to.first_chunk_mut().expect("too few values");
            unsafe { vst1q_f32(to.as_mut_ptr(), self.0) }
        }

        #[inline(always)]
        fn abs(self) -> Self {
            unsafe { Self(vabsq_f32(self.0)) }
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(vsqrtq_f32(self.0)) }
        }

        #[inline(always)]
        fn floor(self) -> Self {
            unsafe { Self(vrndmq_f32(self.0)) }
        }

        #[inline(always)]
        fn less(self, other: Self) -> NeonBits {
            unsafe { NeonBits(vcltq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        fn less_equal(self, other: Self) -> NeonBits {
            unsafe { NeonBits(vcleq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        fn select(mask: NeonBits, yes: Self, no: Self) -> Self {
            unsafe { Self(vbslq_f32(mask.0, yes.0, no.0)) }
        }

        #[inline(always)]
        fn int(v: u32) -> NeonBits {
            unsafe { NeonBits(vdupq_n_u32(v)) }
        }

        #[inline(always)]
        fn int_lane(v: NeonBits, i: usize) -> u32 {
            let mut out = [0; 4];
            unsafe { vst1q_u32(out.as_mut_ptr(), v.0) };
            out[i]
        }

        #[inline(always)]
        fn whole(self) -> NeonBits {
            unsafe { NeonBits(vreinterpretq_u32_s32(vcvtq_s32_f32(self.0))) }
        }

        #[inline(always)]
        fn float(v: NeonBits) -> Self {
            unsafe { Self(vcvtq_f32_s32(vreinterpretq_s32_u32(v.0))) }
        }

        #[inline(always)]
        fn shift_right(v: NeonBits, by: NeonBits) -> NeonBits {
            // A shift by a negative number of bits goes to the right.
            unsafe {
                let by = vnegq_s32(vreinterpretq_s32_u32(by.0));
                NeonBits(vshlq_u32(v.0, by))
            }
        }

        #[inline(always)]
        fn pick(mask: NeonBits, yes: NeonBits, no: NeonBits) -> NeonBits {
            unsafe { NeonBits(vbslq_u32(mask.0, yes.0, no.0)) }
        }

        #[inline(always)]
        fn any(v: NeonBits) -> bool {
            unsafe { vmaxvq_u32(v.0) != 0 }
        }

        #[inline(always)]
        fn sin_moderate(self) -> Self {
            unsafe {
                let (low, high) = (vget_low_f32(self.0), vget_high_f32(self.0));
                Self(vcombine_f32(sin_pair(low), sin_pair(high)))
            }
        }
    }

    #[inline(always)]
    fn sin_pair(x: float32x2_t) -> float32x2_t {
        unsafe {
            let mul = |a, b| vmulq_f64(a, b);
            let add = |a, b| vaddq_f64(a, b);
            let all = |v| vdupq_n_f64(v);
            let x = vcvt_f64_f32(x);
            let shifted = add(mul(x, all(FRAC_2_PI)), all(ROUND));
            let turns = vsubq_f64(shifted, all(ROUND));
            let x = vsubq_f64(x, mul(turns, all(FRAC_PI_2)));
            let x2 = mul(x, x);
            let x3 = mul(x, x2);
            let x4 = mul(x2, x2);
            let high = add(all(SIN[1]), mul(x2, all(SIN[2])));
            let sin = add(add(x, mul(x3, all(SIN[0]))), mul(mul(x3, x2), high));
            let high = add(all(COS[2]), mul(x2, all(COS[3])));
            let low = add(all(1.0), mul(x2, all(COS[0])));
            let cos = add(add(low, mul(x4, all(COS[1]))), mul(mul(x4, x2), high));
            let quadrant = vreinterpretq_u64_f64(shifted);
            let value = vbslq_f64(vtstq_u64(quadrant, vdupq_n_u64(1)), cos, sin);
            let sign = vshl_n_u32::<30>(vand_u32(vmovn_u64(quadrant), vdup_n_u32(2)));
            let value = vreinterpret_u32_f32(vcvt_f32_f64(value));
            vreinterpret_f32_u32(veor_u32(value, sign))
        }
    }
}
