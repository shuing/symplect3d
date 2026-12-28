// The kernels in four or eight lanes (LANES), with the steps of src/wide.rs in the same order.
// The lanes are vectors of the compiler if VECTOR is 1, or arrays with a loop for each operation.

#include "kernels.h"

#include <cmath>
#include <cstring>

namespace {

constexpr double ROUND = 6755399441055744.0;
constexpr double TWO_OVER_PI = 0.63661977236758134308, HALF_PI = 1.57079632679489661923;
constexpr double SIN[3] = {-0.16666654943701084, 0.008332178146138854, -0.00019517298981385725};
constexpr double COS[4] = {-0.49999999725108224, 0.041666623324344516, -0.001388676379437604,
                           2.4390450703564542e-5};

#if VECTOR

typedef float F __attribute__((ext_vector_type(LANES)));
typedef uint32_t I __attribute__((ext_vector_type(LANES)));
typedef int32_t Signed __attribute__((ext_vector_type(LANES)));
typedef double Wide __attribute__((ext_vector_type(LANES)));
typedef uint64_t WideInt __attribute__((ext_vector_type(LANES)));

INLINE F c(float v) { return (F)v; }
INLINE I n(uint32_t v) { return (I)v; }
INLINE F load(const float *from) {
    F v;
    std::memcpy(&v, from, sizeof v);
    return v;
}
INLINE void store(void *to, F v) { std::memcpy(to, &v, sizeof v); }
INLINE void store(void *to, I v) { std::memcpy(to, &v, sizeof v); }
INLINE F abs(F v) { return __builtin_elementwise_abs(v); }
INLINE F sqrt(F v) { return __builtin_elementwise_sqrt(v); }
INLINE F floor(F v) { return __builtin_elementwise_floor(v); }
INLINE I less(F a, F b) { return (I)(a < b); }
INLINE I less_equal(F a, F b) { return (I)(a <= b); }
INLINE F select(I mask, F yes, F no) { return (F)((mask & (I)yes) | (~mask & (I)no)); }
INLINE I pick(I mask, I yes, I no) { return (mask & yes) | (~mask & no); }
INLINE bool any(I mask) { return __builtin_reduce_or(mask) != 0; }
INLINE I shift_right(I v, I by) { return v >> by; }
INLINE I whole(F v) {
    I ints = (I)__builtin_convertvector(v, Signed);
#ifndef __aarch64__
    // Beyond the largest integer, x86 gives the smallest.
    ints = pick((I)(v >= 2147483648.0f), n(INT32_MAX), ints);
#endif
    return ints;
}
INLINE F to_float(I v) { return __builtin_convertvector((Signed)v, F); }

INLINE F sin_moderate(F v) {
    Wide x = __builtin_convertvector(v, Wide);
    Wide shifted = x * TWO_OVER_PI + ROUND;
    WideInt quadrant = (WideInt)shifted;
    x = x - (shifted - ROUND) * HALF_PI;
    Wide x2 = x * x, x3 = x * x2, x4 = x2 * x2;
    Wide sin = (x + x3 * SIN[0]) + x3 * x2 * (SIN[1] + x2 * SIN[2]);
    Wide cos = ((1.0 + x2 * COS[0]) + x4 * COS[1]) + x4 * x2 * (COS[2] + x2 * COS[3]);
    WideInt odd = (WideInt)((quadrant & 1) != 0);
    Wide value = (Wide)((odd & (WideInt)cos) | (~odd & (WideInt)sin));
    I sign = (__builtin_convertvector(quadrant, I) & 2) << 30;
    return (F)((I)__builtin_convertvector(value, F) ^ sign);
}

#else

struct F {
    float v[LANES];
};
struct I {
    uint32_t v[LANES];
};

#define EACH(Type, value)                                                                         \
    Type result;                                                                                  \
    for (int i = 0; i < LANES; i++) result.v[i] = value;                                          \
    return result

INLINE F operator+(F a, F b) { EACH(F, a.v[i] + b.v[i]); }
INLINE F operator-(F a, F b) { EACH(F, a.v[i] - b.v[i]); }
INLINE F operator*(F a, F b) { EACH(F, a.v[i] * b.v[i]); }
INLINE F operator/(F a, F b) { EACH(F, a.v[i] / b.v[i]); }
INLINE I operator+(I a, I b) { EACH(I, a.v[i] + b.v[i]); }
INLINE I operator*(I a, I b) { EACH(I, a.v[i] * b.v[i]); }
INLINE I operator&(I a, I b) { EACH(I, a.v[i] & b.v[i]); }
INLINE I operator^(I a, I b) { EACH(I, a.v[i] ^ b.v[i]); }
INLINE I operator~(I a) { EACH(I, ~a.v[i]); }

INLINE F c(float v) { return {{v, v, v, v, v, v, v, v}}; }
INLINE I n(uint32_t v) { return {{v, v, v, v, v, v, v, v}}; }
INLINE F load(const float *from) { EACH(F, from[i]); }
INLINE void store(void *to, F v) { std::memcpy(to, &v, sizeof v); }
INLINE void store(void *to, I v) { std::memcpy(to, &v, sizeof v); }
INLINE F abs(F v) { EACH(F, std::fabs(v.v[i])); }
INLINE F sqrt(F v) { EACH(F, std::sqrt(v.v[i])); }
INLINE F floor(F v) { EACH(F, std::floor(v.v[i])); }
INLINE I less(F a, F b) { EACH(I, a.v[i] < b.v[i] ? ~0u : 0u); }
INLINE I less_equal(F a, F b) { EACH(I, a.v[i] <= b.v[i] ? ~0u : 0u); }
INLINE F select(I mask, F yes, F no) { EACH(F, mask.v[i] ? yes.v[i] : no.v[i]); }
INLINE I pick(I mask, I yes, I no) { EACH(I, mask.v[i] ? yes.v[i] : no.v[i]); }
INLINE bool any(I mask) {
    uint32_t all = 0;
    for (int i = 0; i < LANES; i++) all |= mask.v[i];
    return all != 0;
}
INLINE I shift_right(I v, I by) { EACH(I, v.v[i] >> by.v[i]); }
INLINE I whole(F v) {
    EACH(I, uint32_t(v.v[i] >= 2147483648.0f ? INT32_MAX : int32_t(v.v[i])));
}
INLINE F to_float(I v) { EACH(F, float(int32_t(v.v[i]))); }

INLINE float sin_moderate(float v) {
    double x = v;
    double shifted = x * TWO_OVER_PI + ROUND;
    uint64_t quadrant;
    std::memcpy(&quadrant, &shifted, sizeof quadrant);
    x = x - (shifted - ROUND) * HALF_PI;
    double x2 = x * x, x3 = x * x2, x4 = x2 * x2;
    double sin = (x + x3 * SIN[0]) + x3 * x2 * (SIN[1] + x2 * SIN[2]);
    double cos = ((1.0 + x2 * COS[0]) + x4 * COS[1]) + x4 * x2 * (COS[2] + x2 * COS[3]);
    float value = float(quadrant & 1 ? cos : sin);
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    bits ^= (uint32_t(quadrant) & 2) << 30;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}
INLINE F sin_moderate(F v) { EACH(F, sin_moderate(v.v[i])); }

#endif

INLINE bool all(I mask) { return !any(~mask); }
INLINE F min(F a, F b) { return select(less(a, b), a, b); }
INLINE F max(F a, F b) { return select(less(b, a), a, b); }
INLINE I finite(F v) { return less(abs(v), c(INFINITY)); }

// portable::sin for magnitudes of at least 120, from an exact product with 2/pi.
__attribute__((cold, noinline)) float sin_large(float v) {
    if (!std::isfinite(v)) return NAN;
    static const uint32_t TWO_OVER_PI_BITS[24] = {
        0xa2,       0xa2f9,     0xa2f983,   0xa2f9836e, 0xf9836e4e, 0x836e4e44,
        0x6e4e4415, 0x4e441529, 0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1,
        0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db, 0xddc0db62,
        0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
    };
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    const uint32_t *words = &TWO_OVER_PI_BITS[(bits >> 26) & 15];
    uint32_t mantissa = ((bits & 0x00ffffff) | 0x00800000) << ((bits >> 23) & 7);
    auto product = [=](uint32_t word) { return uint64_t(mantissa) * word; };
    uint64_t turns = ((product(words[8]) >> 32) | (product(words[0]) << 32)) + product(words[4]);
    uint64_t whole = (turns + (uint64_t(1) << 61)) >> 62;
    double x = double(int64_t(turns - (whole << 62))) * (HALF_PI / 4611686018427387904.0);
    uint32_t quadrant = uint32_t(whole);
    if (v < 0.0f) quadrant = 0u - quadrant, x = -x;
    double x2 = x * x, x3 = x * x2, x4 = x2 * x2;
    double sin = (x + x3 * SIN[0]) + x3 * x2 * (SIN[1] + x2 * SIN[2]);
    double cos = ((1.0 + x2 * COS[0]) + x4 * COS[1]) + x4 * x2 * (COS[2] + x2 * COS[3]);
    float value = float(quadrant & 1 ? cos : sin);
    return quadrant & 2 ? -value : value;
}

INLINE F sin(F v) {
    F size = abs(v);
    F sin = select(less(size, c(1.0f / 4096.0f)), v, sin_moderate(v));
    if (all(less(size, c(120.0f)))) return sin;
    float x[LANES], values[LANES];
    store(x, v), store(values, sin);
    for (int i = 0; i < LANES; i++)
        if (!(std::fabs(x[i]) < 120.0f)) values[i] = sin_large(x[i]);
    return load(values);
}

// The hash of the engine on the combined lattice coordinates, as a number in [0, 1).
INLINE F hash(I x) {
    x = x * n(747796405u) + n(2891336453u);
    I word = (shift_right(x, shift_right(x, n(28)) + n(4)) ^ x) * n(277803737u);
    word = (shift_right(word, n(22)) ^ word) & n(0x00ffffff);
    return to_float(word) * c(1.0f / 16777216.0f);
}

constexpr uint32_t FACTORS[3] = {374761393u, 668265263u, 2147483647u};

INLINE bool same(F a, F b) { return all(less_equal(a, b) & less_equal(b, a)); }

// Lattice values at the 4 or 8 corners of cells, in x-first order.
template <int AXES> INLINE void corners_apart(const F (&cell)[AXES], F (&out)[1 << AXES]) {
    I products[AXES][2];
    for (int axis = 0; axis < AXES; axis++) {
        I v = whole(cell[axis]);
        products[axis][0] = v * n(FACTORS[axis]);
        products[axis][1] = (v + n(1)) * n(FACTORS[axis]);
    }
    for (int i = 0; i < 1 << AXES; i++) {
        I x = products[0][i & 1] ^ products[1][i >> 1 & 1];
        if constexpr (AXES == 3) x = x ^ products[2][i >> 2];
        out[i] = hash(x);
    }
}

INLINE float hash_one(uint32_t x) {
    x = x * 747796405u + 2891336453u;
    uint32_t word = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    word = ((word >> 22) ^ word) & 0x00ffffffu;
    return float(int32_t(word)) * (1.0f / 16777216.0f);
}

// The same with one hash for all lanes if they share a cell.
template <int AXES> INLINE void corners(const F (&cell)[AXES], F (&out)[1 << AXES]) {
    float first[AXES];
    bool shared = true;
    for (int axis = 0; axis < AXES; axis++) {
        float lanes[LANES];
        store(lanes, cell[axis]);
        first[axis] = lanes[0];
        shared = shared && same(cell[axis], c(lanes[0]));
    }
    if (!shared) return corners_apart(cell, out);
    for (int i = 0; i < 1 << AXES; i++) {
        uint32_t x = 0;
        for (int axis = 0; axis < AXES; axis++) {
            float v = first[axis];
            uint32_t low = uint32_t(v >= 2147483648.0f ? INT32_MAX : int32_t(v));
            x ^= (low + uint32_t(i >> axis & 1)) * FACTORS[axis];
        }
        out[i] = c(hash_one(x));
    }
}

INLINE F fade(F f) { return f * f * (c(3.0f) - c(2.0f) * f); }
INLINE F mix(F a, F b, F u) { return a + (b - a) * u; }

INLINE void next_octave(const F (&p)[2], F (&next)[2]) {
    next[0] = p[0] * c(1.62f) - p[1] * c(1.21f);
    next[1] = p[0] * c(1.21f) + p[1] * c(1.62f);
}

INLINE void next_octave(const F (&p)[3], F (&next)[3]) {
    next[0] = p[0] * c(2.03f) + c(13.7f);
    next[1] = p[1] * c(2.03f) + c(-7.3f);
    next[2] = p[2] * c(2.03f) + c(5.1f);
}

template <int AXES> INLINE I finite(const F (&p)[AXES]) {
    I all = finite(p[0]);
    for (int axis = 1; axis < AXES; axis++) all = all & finite(p[axis]);
    return all;
}

template <int AXES> INLINE F noise_apart(const F (&p)[AXES]) {
    F cell[AXES], u[AXES], v[1 << AXES];
    for (int axis = 0; axis < AXES; axis++) {
        cell[axis] = floor(p[axis]);
        u[axis] = fade(p[axis] - cell[axis]);
    }
    corners_apart(cell, v);
    F near = mix(mix(v[0], v[1], u[0]), mix(v[2], v[3], u[0]), u[1]);
    if constexpr (AXES == 2) {
        return near;
    } else {
        return mix(near, mix(mix(v[4], v[5], u[0]), mix(v[6], v[7], u[0]), u[1]), u[2]);
    }
}

// Sums octaves with halving amplitudes.
template <int N, typename Noise> INLINE F sum(Noise noise) {
    F sum = c(0.0f);
    float amp = 0.5f, norm = 0.0f;
    // Otherwise clang keeps the loop of 3D noise, which is slower.
#pragma clang loop unroll(full)
    for (int octave = 0; octave < N; octave++) {
        sum = sum + c(amp) * noise(octave);
        norm += amp;
        amp *= 0.5f;
    }
    return sum / c(norm);
}

// The noise of an octave is zero where its point is not finite.
template <int N, int AXES>
__attribute__((cold, noinline)) void fbm_checked(const F (&points)[N][AXES], F &out) {
    out = sum<N>([&](int octave) {
        return select(finite(points[octave]), noise_apart(points[octave]), c(0.0f));
    });
}

// Noise at points in unrelated cells.
template <int N, int AXES> INLINE F fbm_far(const F (&p)[AXES]) {
    F points[N][AXES];
    for (int axis = 0; axis < AXES; axis++) points[0][axis] = p[axis];
    for (int i = 1; i < N; i++) next_octave(points[i - 1], points[i]);
    if (!all(finite(points[N - 1]))) {
        F out;
        fbm_checked(points, out);
        return out;
    }
    return sum<N>([&](int octave) __attribute__((always_inline)) {
        return noise_apart(points[octave]);
    });
}

// Noise at neighbouring points, which mostly stay in the cells of the last ones. An edge holds
// the value at its start and the difference to its end.
template <int N, int AXES> struct Near {
    static constexpr int EDGES = 1 << (AXES - 1);
    struct Cells {
        F cell[AXES], edges[EDGES][2];
    } octaves[N];

    __attribute__((always_inline)) Near() {
        // No point lies in a cell at NaN.
        for (Cells &cells : octaves) {
            for (F &axis : cells.cell) axis = c(NAN);
            for (auto &edge : cells.edges) edge[0] = edge[1] = c(NAN);
        }
    }

    __attribute__((always_inline)) F sample(const F (&p)[AXES]) {
        F points[N][AXES];
        for (int axis = 0; axis < AXES; axis++) points[0][axis] = p[axis];
        for (int i = 1; i < N; i++) next_octave(points[i - 1], points[i]);
        I inside = n(~0u);
        for (int i = 0; i < N; i++)
            for (int axis = 0; axis < AXES; axis++) {
                F offset = points[i][axis] - octaves[i].cell[axis] - c(0.5f);
                inside = inside & less(abs(offset), c(0.5f));
            }
        if (__builtin_expect(!all(inside), 0) && !enter(points)) {
            F out;
            fbm_checked(points, out);
            return out;
        }
        return sum<N>([&](int octave) __attribute__((always_inline)) {
            const Cells &cells = octaves[octave];
            F u[AXES], x[EDGES];
            for (int axis = 0; axis < AXES; axis++)
                u[axis] = fade(points[octave][axis] - cells.cell[axis]);
            for (int i = 0; i < EDGES; i++) x[i] = cells.edges[i][0] + cells.edges[i][1] * u[0];
            F near = mix(x[0], x[1], u[1]);
            if constexpr (AXES == 2) {
                return near;
            } else {
                return mix(near, mix(x[2], x[3], u[1]), u[2]);
            }
        });
    }

    // Returns false if a point is not finite. Not marked cold: clang would optimize it for size.
    __attribute__((noinline)) bool enter(const F (&points)[N][AXES]) {
        // Each octave is farther from the origin than the one before.
        if (!all(finite(points[N - 1]))) return false;
        for (int i = 0; i < N; i++) {
            F cell[AXES], v[1 << AXES];
            bool stays = true;
            for (int axis = 0; axis < AXES; axis++) {
                cell[axis] = floor(points[i][axis]);
                stays = stays & same(cell[axis], octaves[i].cell[axis]);
            }
            if (stays) continue;
            corners(cell, v);
            for (int axis = 0; axis < AXES; axis++) octaves[i].cell[axis] = cell[axis];
            for (int j = 0; j < EDGES; j++) {
                octaves[i].edges[j][0] = v[2 * j];
                octaves[i].edges[j][1] = v[2 * j + 1] - v[2 * j];
            }
        }
        return true;
    }
};

// The values from `start`. Past the end, the last one repeats.
INLINE F load(const float *from, int start, int count) {
    if (start + LANES <= count) return load(from + start);
    float lanes[LANES];
    for (int i = 0; i < LANES; i++) lanes[i] = from[start + i < count ? start + i : count - 1];
    return load(lanes);
}

INLINE void store(F v, float *to, int start, int count) {
    if (start + LANES <= count) return store(to + start, v);
    float lanes[LANES];
    store(lanes, v);
    for (int i = 0; start + i < count; i++) to[start + i] = lanes[i];
}

constexpr uint32_t SNOW = 10, WET_SAND = 11, ROCK = 12, WATER = 13;
constexpr float BLEND = 0.18f;
constexpr float ROCKS[2][3] = {{-1.8f, 0.12f, 5.2f}, {-0.7f, 0.05f, 7.6f}};
constexpr float ROCK_RADIUS[2] = {0.72f, 0.52f}, ROCK_NOISE[2] = {0.12f, 0.09f};
constexpr float ROCK_REACH = ROCK_RADIUS[0] + ROCK_NOISE[0];

struct ShoreNoise {
    Near<3, 2> undulation;
    Near<4, 2> ridge;
    Near<3, 2> ripple;
};

INLINE F ground_height(F x, F z, ShoreNoise &noise) {
    F slope = c(-0.11f) * x;
    F undulation = noise.undulation.sample({x * c(0.28f), z * c(0.28f)});
    undulation = (undulation - c(0.5f)) * c(0.38f);
    F peaks = c(0.0f);
    if (any(less(c(16.0f), z))) {
        F ridge = noise.ridge.sample({x * c(0.045f) + c(4.2f), z * c(0.045f) + c(-1.7f)});
        F t = min(max((z - c(16.0f)) / c(48.0f - 16.0f), c(0.0f)), c(1.0f));
        peaks = fade(t) * ridge * c(11.5f);
    }
    return slope + undulation + peaks;
}

// Distance to the two rocks, or a lower bound where they are too far to touch the ground.
INLINE F rock_distance(const F (&p)[3], F gh, F ground, I near) {
    F r[2];
    for (int i = 0; i < 2; i++) {
        F dx = p[0] - c(ROCKS[i][0]), dy = p[1] - (gh + c(ROCKS[i][1])), dz = p[2] - c(ROCKS[i][2]);
        r[i] = sqrt(dx * dx + dy * dy + dz * dz) - c(ROCK_RADIUS[i]);
    }
    F bound = min(r[0] - c(ROCK_NOISE[0]), r[1] - c(ROCK_NOISE[1]));
    I close = near & ~less_equal(c(BLEND), bound - ground);
    if (!any(close)) return bound;
    constexpr float SCALE[2] = {2.5f, 3.1f};
    for (int i = 0; i < 2; i++) {
        F noise = fbm_far<2, 2>({p[0] * c(SCALE[i]), p[2] * c(SCALE[i])});
        r[i] = r[i] + (noise - c(0.5f)) * c(ROCK_NOISE[i]);
    }
    return select(close, min(r[0], r[1]), bound);
}

INLINE F smooth_union(F d1, F d2, float k) {
    F one = c(1.0f), gap = d2 - d1;
    F h = c(0.5f) + c(0.5f) * gap / c(k);
    F blend = d2 * (one - h) + d1 * h - c(k) * h * (one - h);
    F nearer = select(less_equal(d1, d2), d1, d2);
    return select(less(abs(gap), c(k)), blend, nearer);
}

// Distance to the shore and the surface there.
INLINE F shore(const Waves &waves, const F (&p)[3], ShoreNoise &noise, I &id) {
    F x = p[0], y = p[1], z = p[2];
    F gh = ground_height(x, z, noise);
    F dist = (y - gh) * c(0.65f);
    id = pick(less(c(0.22f), y), n(SNOW), n(WET_SAND));

    F row = min(abs(z - c(ROCKS[0][2])), abs(z - c(ROCKS[1][2]))) - c(ROCK_REACH);
    I near_rocks = ~less_equal(c(BLEND), row - dist);
    if (any(near_rocks)) {
        F rocks = rock_distance(p, gh, dist, near_rocks);
        id = pick(near_rocks & less(rocks, dist + c(0.06f)), n(ROCK), id);
        dist = select(near_rocks, smooth_union(dist, rocks, BLEND), dist);
    }

    auto above = [&](F height) __attribute__((always_inline)) { return (y - height) * c(0.75f); };
    I near_water = ~less_equal(dist, above(c(waves.max_height)));
    if (any(near_water)) {
        auto sine = [&](int i) __attribute__((always_inline)) {
            F along = x * c(waves.direction[i][0]) + z * c(waves.direction[i][1]);
            return sin(along * c(waves.wave_number[i]) - c(waves.phase[i]));
        };
        F swell = c(waves.amplitude) * (c(0.65f) * sine(0) + c(0.25f) * sine(1));
        swell = select(near_water, swell, c(-INFINITY));
        if (!all(less_equal(dist, above(swell + c(waves.max_ripple))))) {
            F ripple = noise.ripple.sample({x * c(1.4f) - c(waves.ripple_offset[0]),
                                            z * c(1.4f) - c(waves.ripple_offset[1])});
            ripple = (ripple - c(0.5f)) * c(waves.amplitude) * c(0.35f);
            F water = above(swell + ripple);
            I wet = ~less_equal(dist, water);
            dist = select(wet, water, dist);
            id = pick(wet, n(WATER), id);
        }
    }
    return dist;
}

INLINE F tolerance(F t) { return c(1.5e-3f) * (c(1.0f) + c(0.015f) * t); }

// The unit gradient from the corners of a tetrahedron around each point.
INLINE void normals(const Waves &waves, const F (&p)[3], F tol, ShoreNoise &noise, F (&out)[3]) {
    F rounding = c(1.1920929e-7f) * max(abs(p[0]), max(abs(p[1]), abs(p[2])));
    F eps = max(tol, min(c(64.0f) * rounding, c(1e-4f)));
    F low[3], high[3];
    for (int axis = 0; axis < 3; axis++) low[axis] = p[axis] - eps, high[axis] = p[axis] + eps;
    I id;
    F d0 = shore(waves, {high[0], low[1], low[2]}, noise, id);
    F d1 = shore(waves, {low[0], low[1], high[2]}, noise, id);
    F d2 = shore(waves, {low[0], high[1], low[2]}, noise, id);
    F d3 = shore(waves, {high[0], high[1], high[2]}, noise, id);
    F minus_d0 = d0 * c(-1.0f);
    F v[3] = {d0 - d1 - d2 + d3, minus_d0 - d1 + d2 + d3, minus_d0 + d1 - d2 + d3};
    F len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    I steep = finite(len) & less(c(1e-8f), len);
    for (int axis = 0; axis < 3; axis++)
        out[axis] = select(steep, v[axis] / len, c(axis == 1 ? 1.0f : 0.0f));
}

INLINE F smoothstep(float edge0, float edge1, F x) {
    F t = (x - c(edge0)) / c(edge1 - edge0);
    t = select(less(t, c(0.0f)), c(0.0f), t);
    t = select(less(c(1.0f), t), c(1.0f), t);
    return fade(t);
}

struct CloudNoise {
    Near<4, 3> body;
    Near<2, 3> detail;
};

INLINE F density_at(const Cloud &cloud, const F (&p)[3], CloudNoise &noise) {
    F zero = c(0.0f), one = c(1.0f), empty = c(-1e-4f);
    F above = p[1] - c(cloud.base), below = p[1] - c(cloud.top);
    I inside = less(zero, above) & less(below, zero);
    F h = above / c(cloud.top - cloud.base);
    F profile = smoothstep(0.0f, 0.18f, h) * (one - smoothstep(0.62f, 1.0f, h));
    profile = select(inside, profile, c(-INFINITY));
    F threshold = c(1.0f - cloud.coverage);
    if (all(less(profile - threshold, empty))) return zero;
    F q[3];
    for (int axis = 0; axis < 3; axis++) q[axis] = (p[axis] - c(cloud.advect[axis])) * c(0.018f);
    F body = noise.body.sample(q) * profile - threshold;
    if (all(less(body, empty))) return zero;
    F detail = noise.detail.sample(
        {q[0] * c(2.7f) + zero, q[1] * c(2.7f) + c(cloud.rise), q[2] * c(2.7f) + zero});
    F raw = body - c(0.18f) * (one - detail);
    F scale = c(cloud.density_scale > 0.0f ? cloud.density_scale : 0.0f);
    return select(less(zero, raw), min(raw * scale, c(1.5f)), zero);
}

} // namespace

EXPORT(void, noise_near)(const float *x, const float *y, float *out, int count) {
    Near<3, 2> noise;
    // The last points are apart, as in src/wide.rs.
    int whole = count - count % LANES;
    for (int i = 0; i < whole; i += LANES)
        store(out + i, noise.sample({load(x + i), load(y + i)}));
    if (whole < count)
        store(noise.sample({load(x, whole, count), load(y, whole, count)}), out, whole, count);
}

EXPORT(void, noise_far)(const float *x, const float *y, float *out, int count) {
    int whole = count - count % LANES;
    for (int i = 0; i < whole; i += LANES)
        store(out + i, fbm_far<3, 2>({load(x + i), load(y + i)}));
    if (whole < count)
        store(fbm_far<3, 2>({load(x, whole, count), load(y, whole, count)}), out, whole, count);
}

EXPORT(void, march)(const Waves *waves, const Ray *rays, Hit *hits, int count) {
    ShoreNoise noise;
    for (int start = 0; start < count; start += LANES) {
        // Unused lanes repeat the last ray.
        F origin[3], dir[3];
        for (int axis = 0; axis < 3; axis++) {
            float o[LANES], d[LANES];
            for (int i = 0; i < LANES; i++) {
                const Ray &ray = rays[start + i < count ? start + i : count - 1];
                o[i] = ray.origin[axis], d[i] = ray.dir[axis];
            }
            origin[axis] = load(o), dir[axis] = load(d);
        }
        F t = c(0.08f), p[3];
        I marching = n(~0u), found = n(0);
        for (int step = 0; step < 1024; step++) {
            for (int axis = 0; axis < 3; axis++) p[axis] = origin[axis] + dir[axis] * t;
            I id;
            F dist = shore(*waves, p, noise, id), tol = tolerance(t);
            marching = marching & finite(p) & finite(dist) & finite(tol);
            I near = less(dist, tol);
            found = pick(marching & near, id, found);
            F next = t + max(dist, tol * c(0.5f));
            marching = marching & ~near & less_equal(next, c(95.0f));
            if (!any(marching)) break;
            t = select(marching, next, t);
        }
        uint32_t ids[LANES];
        store(ids, found);
        F normal[3];
        float ts[LANES], positions[3][LANES], normals_[3][LANES];
        if (any(~less_equal(to_float(found), c(0.0f)))) {
            for (int axis = 0; axis < 3; axis++) p[axis] = origin[axis] + dir[axis] * t;
            normals(*waves, p, tolerance(t), noise, normal);
            store(ts, t);
            for (int axis = 0; axis < 3; axis++)
                store(positions[axis], p[axis]), store(normals_[axis], normal[axis]);
        }
        for (int i = 0; i < LANES && start + i < count; i++) {
            Hit hit = {};
            if (ids[i] != 0) {
                hit.t = ts[i], hit.surface_id = ids[i];
                for (int axis = 0; axis < 3; axis++)
                    hit.position[axis] = positions[axis][i], hit.normal[axis] = normals_[axis][i];
            }
            hits[start + i] = hit;
        }
    }
}

EXPORT(int, particles)(const Air *air, const Step *step, const float *const p[3],
                       const float *const v[3], float *const next[3], int count) {
    constexpr float SHIFT[3][3] = {{0, 0, 0}, {11.3f, 4.7f, -8.1f}, {-5.2f, 17.1f, 3.4f}};
    I ok = n(~0u);
    F dt = c(step->dt);
    for (int i = 0; i < count; i += LANES) {
        F position[3], q[3], gust[3];
        for (int axis = 0; axis < 3; axis++) {
            position[axis] = load(p[axis], i, count);
            q[axis] = position[axis] * c(air->scale) - c(air->offset[axis]);
        }
        gust[0] = fbm_far<2>(q) * c(2.0f) - c(1.0f);
        for (int j = 1; j < 3; j++)
            gust[j] = fbm_far<2, 3>({q[0] + c(SHIFT[j][0]), q[1] + c(SHIFT[j][1]),
                                     q[2] + c(SHIFT[j][2])}) * c(2.0f) - c(1.0f);
        gust[1] = gust[1] * c(0.35f);
        for (int axis = 0; axis < 3; axis++) {
            F velocity = load(v[axis], i, count);
            F wind = c(air->velocity[axis]) + gust[axis] * c(air->turbulence);
            F acceleration = c(step->gravity[axis]) + (wind - velocity) * c(step->drag);
            F next_v = velocity + acceleration * dt;
            ok = ok & finite(next_v) & finite(position[axis] + next_v * dt);
            store(next_v, next[axis], i, count);
        }
    }
    return all(ok);
}

EXPORT(void, density)(const Cloud *cloud, const float *const p[3], float *out, int count) {
    constexpr int STEPS = 16;
    CloudNoise noise[STEPS / LANES];
    int whole = count - count % LANES;
    for (int i = 0; i < whole; i += LANES) {
        F at[3] = {load(p[0] + i), load(p[1] + i), load(p[2] + i)};
        store(out + i, density_at(*cloud, at, noise[i / LANES % (STEPS / LANES)]));
    }
    if (whole < count) {
        F at[3] = {load(p[0], whole, count), load(p[1], whole, count), load(p[2], whole, count)};
        store(density_at(*cloud, at, noise[whole / LANES % (STEPS / LANES)]), out, whole, count);
    }
}

EXPORT(void, nothing)() {}
