// The loops of src/loops.rs. The compiler alone decides how to turn them into vectors.

#include "kernels.h"

#include <cmath>

INLINE float hash(uint32_t x) {
    x = x * 747796405u + 2891336453u;
    uint32_t word = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    word = ((word >> 22) ^ word) & 0x00ffffffu;
    return float(int32_t(word)) * (1.0f / 16777216.0f);
}

INLINE float mix(float a, float b, float t) { return a + (b - a) * t; }

// The products of a lattice coordinate and the next one, and the smoothed offset between.
struct Split {
    uint32_t low, high;
    float fade;
};

INLINE Split split(float v, uint32_t factor) {
    float cell = std::floor(v), f = v - cell;
    uint32_t low = uint32_t(int32_t(cell));
    return {low * factor, (low + 1u) * factor, f * f * (3.0f - 2.0f * f)};
}

INLINE float value_noise2(float px, float py) {
    Split x = split(px, 374761393u), y = split(py, 668265263u);
    float near = mix(hash(x.low ^ y.low), hash(x.high ^ y.low), x.fade);
    float far = mix(hash(x.low ^ y.high), hash(x.high ^ y.high), x.fade);
    return mix(near, far, y.fade);
}

INLINE float value_noise3(float px, float py, float pz) {
    Split x = split(px, 374761393u), y = split(py, 668265263u), z = split(pz, 2147483647u);
    auto face = [&](uint32_t z) __attribute__((always_inline)) {
        float near = mix(hash(x.low ^ y.low ^ z), hash(x.high ^ y.low ^ z), x.fade);
        float far = mix(hash(x.low ^ y.high ^ z), hash(x.high ^ y.high ^ z), x.fade);
        return mix(near, far, y.fade);
    };
    return mix(face(z.low), face(z.high), z.fade);
}

INLINE float fbm2(float x, float y) {
    float x1 = x * 1.62f - y * 1.21f, y1 = x * 1.21f + y * 1.62f;
    float x2 = x1 * 1.62f - y1 * 1.21f, y2 = x1 * 1.21f + y1 * 1.62f;
    float sum = 0.0f + 0.5f * value_noise2(x, y);
    sum = sum + 0.25f * value_noise2(x1, y1);
    sum = sum + 0.125f * value_noise2(x2, y2);
    return sum / 0.875f;
}

INLINE float fbm3(float x, float y, float z) {
    float sum = 0.0f + 0.5f * value_noise3(x, y, z);
    x = x * 2.03f + 13.7f, y = y * 2.03f + -7.3f, z = z * 2.03f + 5.1f;
    return (sum + 0.25f * value_noise3(x, y, z)) / 0.75f;
}

INLINE void noise(const float *__restrict x, const float *__restrict y, float *__restrict out,
                  int n) {
    for (int i = 0; i < n; i++) out[i] = fbm2(x[i], y[i]);
}

EXPORT(void, noise_near)(const float *x, const float *y, float *out, int n) { noise(x, y, out, n); }

EXPORT(void, noise_far)(const float *x, const float *y, float *out, int n) { noise(x, y, out, n); }

INLINE bool update(const Air &air, const Step &step, const float *__restrict px,
                   const float *__restrict py, const float *__restrict pz,
                   const float *__restrict vx, const float *__restrict vy,
                   const float *__restrict vz, float *__restrict nx, float *__restrict ny,
                   float *__restrict nz, int n) {
    uint32_t finite = ~0u;
    for (int i = 0; i < n; i++) {
        float x = px[i] * air.scale - air.offset[0];
        float y = py[i] * air.scale - air.offset[1];
        float z = pz[i] * air.scale - air.offset[2];
        float gust[3] = {
            fbm3(x, y, z) * 2.0f - 1.0f,
            (fbm3(x + 11.3f, y + 4.7f, z + -8.1f) * 2.0f - 1.0f) * 0.35f,
            fbm3(x + -5.2f, y + 17.1f, z + 3.4f) * 2.0f - 1.0f,
        };
        float p[3] = {px[i], py[i], pz[i]}, v[3] = {vx[i], vy[i], vz[i]}, next[3];
        for (int axis = 0; axis < 3; axis++) {
            float wind = air.velocity[axis] + gust[axis] * air.turbulence;
            next[axis] = v[axis] + (step.gravity[axis] + (wind - v[axis]) * step.drag) * step.dt;
            float next_p = p[axis] + next[axis] * step.dt;
            finite &= std::fabs(next[axis]) < INFINITY ? ~0u : 0u;
            finite &= std::fabs(next_p) < INFINITY ? ~0u : 0u;
        }
        nx[i] = next[0], ny[i] = next[1], nz[i] = next[2];
    }
    return finite == ~0u;
}

EXPORT(int, particles)(const Air *air, const Step *step, const float *const p[3],
                       const float *const v[3], float *const next[3], int n) {
    return update(*air, *step, p[0], p[1], p[2], v[0], v[1], v[2], next[0], next[1], next[2], n);
}

// Measures a call.
EXPORT(void, nothing)() {}
