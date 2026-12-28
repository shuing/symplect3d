// Addition and multiplication on native f32, with the bits of exact.wgsl. Needs real.wgsl.
//
// A driver may flush subnormals, assume that nothing overflows, and fuse or reorder
// operations. So every result passes through an XOR with a word that is zero at run time.
// No compiler can know that, which keeps operations apart. Results that flushing or
// overflow could affect make the item doubtful, and it runs again with exact.wgsl. What
// remains is the rounding of ordinary results, which src/gpu.rs checks on every device.

// Magnitudes from 2^-100 up to 2^127. A flushed subnormal operand is too small to change
// a sum in this range, and it turns a product into zero.
const TRUSTED = 0x0d800000u;
const TRUSTED_SPAN = 0x71800000u;

// Marks the item unless the result is certain or `known` from the operands alone.
fn vouch(bits: u32, known: bool, largest: u32) {
    let trusted = (bits & ~SIGN) - TRUSTED < TRUSTED_SPAN;
    doubtful |= !(trusted | known) | (largest >= INF);
}

fn add(a: real, b: real) -> real {
    let bits = bitcast<u32>(bitcast<f32>(a) + bitcast<f32>(b)) ^ runtime_zero;
    let largest = max(a & ~SIGN, b & ~SIGN);
    // x - x is +0, and only -0 plus -0 is -0.
    let zero = ((a ^ b) == SIGN) | (largest == 0u);
    vouch(bits, zero, largest);
    return select(bits, a & b & SIGN, zero);
}

fn mul(a: real, b: real) -> real {
    let bits = bitcast<u32>(bitcast<f32>(a) * bitcast<f32>(b)) ^ runtime_zero;
    let aa = a & ~SIGN;
    let ab = b & ~SIGN;
    let zero = min(aa, ab) == 0u;
    vouch(bits, zero, max(aa, ab));
    return select(bits, (a ^ b) & SIGN, zero);
}
