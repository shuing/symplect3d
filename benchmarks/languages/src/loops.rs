//! Plain loops over single points, written without branches so that the compiler can turn them
//! into vectors. `cpp/loops.cpp` has the same loops. A march has no such form, because its rays
//! take different numbers of steps.

use crate::abi::{Air, Step};

#[inline(always)]
fn hash(x: u32) -> f32 {
    let x = x.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277803737);
    let word = ((word >> 22) ^ word) & 0x00ff_ffff;
    word as i32 as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The products of a lattice coordinate and the next one, and the smoothed offset between.
#[inline(always)]
fn split(v: f32, factor: u32) -> ([u32; 2], f32) {
    let cell = v.floor();
    let (f, low) = (v - cell, cell as i32 as u32);
    let next = low.wrapping_add(1);
    let products = [low.wrapping_mul(factor), next.wrapping_mul(factor)];
    (products, f * f * (3.0 - 2.0 * f))
}

#[inline(always)]
fn value_noise2(x: f32, y: f32) -> f32 {
    let ([x0, x1], u) = split(x, 374761393);
    let ([y0, y1], v) = split(y, 668265263);
    let near = mix(hash(x0 ^ y0), hash(x1 ^ y0), u);
    let far = mix(hash(x0 ^ y1), hash(x1 ^ y1), u);
    mix(near, far, v)
}

#[inline(always)]
fn value_noise3(x: f32, y: f32, z: f32) -> f32 {
    let ([x0, x1], u) = split(x, 374761393);
    let ([y0, y1], v) = split(y, 668265263);
    let ([z0, z1], w) = split(z, 2147483647);
    let face = |z: u32| {
        let near = mix(hash(x0 ^ y0 ^ z), hash(x1 ^ y0 ^ z), u);
        let far = mix(hash(x0 ^ y1 ^ z), hash(x1 ^ y1 ^ z), u);
        mix(near, far, v)
    };
    mix(face(z0), face(z1), w)
}

/// Three octaves of 2D noise. NaN and infinite points are not supported.
#[inline(always)]
fn fbm2(x: f32, y: f32) -> f32 {
    let next = |x: f32, y: f32| (x * 1.62 - y * 1.21, x * 1.21 + y * 1.62);
    let (x1, y1) = next(x, y);
    let (x2, y2) = next(x1, y1);
    let sum = 0.0 + 0.5 * value_noise2(x, y);
    let sum = sum + 0.25 * value_noise2(x1, y1);
    let sum = sum + 0.125 * value_noise2(x2, y2);
    sum / 0.875
}

/// Two octaves of 3D noise.
#[inline(always)]
fn fbm3(x: f32, y: f32, z: f32) -> f32 {
    let sum = 0.0 + 0.5 * value_noise3(x, y, z);
    let (x, y, z) = (x * 2.03 + 13.7, y * 2.03 + -7.3, z * 2.03 + 5.1);
    (sum + 0.25 * value_noise3(x, y, z)) / 0.75
}

pub fn noise(x: &[f32], y: &[f32], out: &mut [f32]) {
    let (x, y) = (&x[..out.len()], &y[..out.len()]);
    for i in 0..out.len() {
        out[i] = fbm2(x[i], y[i]);
    }
}

pub fn particles(
    air: &Air,
    step: &Step,
    p: [&[f32]; 3],
    v: [&[f32]; 3],
    next: [&mut [f32]; 3],
) -> bool {
    let n = next[0].len();
    let ([px, py, pz], [vx, vy, vz]) = (p.map(|axis| &axis[..n]), v.map(|axis| &axis[..n]));
    let [nx, ny, nz] = next.map(|axis| &mut axis[..n]);
    let mut finite = !0;
    for i in 0..n {
        let x = px[i] * air.scale - air.offset[0];
        let y = py[i] * air.scale - air.offset[1];
        let z = pz[i] * air.scale - air.offset[2];
        let gust = [
            fbm3(x, y, z) * 2.0 - 1.0,
            (fbm3(x + 11.3, y + 4.7, z + -8.1) * 2.0 - 1.0) * 0.35,
            fbm3(x + -5.2, y + 17.1, z + 3.4) * 2.0 - 1.0,
        ];
        let (p, v) = ([px[i], py[i], pz[i]], [vx[i], vy[i], vz[i]]);
        let mut next = [0.0; 3];
        for axis in 0..3 {
            let wind = air.velocity[axis] + gust[axis] * air.turbulence;
            next[axis] = v[axis] + (step.gravity[axis] + (wind - v[axis]) * step.drag) * step.dt;
            let next_p = p[axis] + next[axis] * step.dt;
            for v in [next[axis], next_p] {
                finite &= if v.abs() < f32::INFINITY { !0 } else { 0_u32 };
            }
        }
        [nx[i], ny[i], nz[i]] = next;
    }
    finite == !0
}
