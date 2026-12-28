// The kernels of src/wide.rs, one lane for each program instance. PREFIX tells the targets
// apart. The structures repeat cpp/kernels.h.

struct Ray {
    float origin[3], dir[3];
};

struct Hit {
    float t, position[3], normal[3];
    unsigned int surface_id; // 0 for a miss
};

struct Waves {
    float amplitude, max_ripple, max_height;
    float direction[2][2], wave_number[2], phase[2], ripple_offset[2];
};

struct Air {
    float velocity[3], offset[3], scale, turbulence;
};

struct Step {
    float gravity[3], drag, dt;
};

struct Cloud {
    float base, top, coverage, density_scale, advect[3], rise;
};

#define JOIN_(a, b) a##_##b
#define JOIN(a, b) JOIN_(a, b)
#define NAME(kernel) JOIN(PREFIX, kernel)
#define INLINE static inline

#define INFINITE floatbits(0x7f800000)
#define NOT_A_NUMBER floatbits(0x7fc00000)

// all() of the library takes more instructions than this for eight lanes of NEON.
INLINE uniform bool every(bool v) {
#if defined(ISPC_TARGET_NEON) && TARGET_WIDTH == 8
    return reduce_min(select(v, 1u, 0u)) != 0;
#else
    return all(v);
#endif
}
INLINE bool finite(float v) { return abs(v) < INFINITE; }
// The library versions treat NaN differently on each target.
INLINE float min_(float a, float b) { return select(a < b, a, b); }
INLINE float max_(float a, float b) { return select(b < a, a, b); }

INLINE int whole(float v) {
#ifdef ISPC_TARGET_NEON
    return (int)v;
#else
    // Beyond the largest integer, x86 would give the smallest.
    return select(v >= 2147483648.0f, 2147483647, (int)v);
#endif
}

// portable::sin of the engine: a polynomial in double after removing quarter turns.
INLINE float sine(unsigned int quadrant, double x) {
    double x2 = x * x;
    double x3 = x * x2;
    double x4 = x2 * x2;
    double sin = (x + x3 * -0.16666654943701084d) +
                 x3 * x2 * (0.008332178146138854d + x2 * -0.00019517298981385725d);
    double cos = ((1.0d + x2 * -0.49999999725108224d) + x4 * 0.041666623324344516d) +
                 x4 * x2 * (-0.001388676379437604d + x2 * 2.4390450703564542e-5d);
    float value = (float)select((quadrant & 1) != 0, cos, sin);
    return floatbits(intbits(value) ^ ((quadrant & 2) << 30));
}

static const uniform unsigned int TWO_OVER_PI_BITS[24] = {
    0xa2,       0xa2f9,     0xa2f983,   0xa2f9836e, 0xf9836e4e, 0x836e4e44, 0x6e4e4415, 0x4e441529,
    0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1, 0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0,
    0x34ddc0db, 0xddc0db62, 0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
};

// For magnitudes of at least 120, from an exact product with 2/pi.
static noinline float sin_large(float v) {
    unsigned int bits = intbits(v);
    int word = (bits >> 26) & 15;
    unsigned int64 mantissa = ((bits & 0x00ffffff) | 0x00800000) << ((bits >> 23) & 7);
    unsigned int64 low = (mantissa * TWO_OVER_PI_BITS[word + 8]) >> 32;
    unsigned int64 high = (mantissa * TWO_OVER_PI_BITS[word]) << 32;
    unsigned int64 turns = (low | high) + mantissa * TWO_OVER_PI_BITS[word + 4];
    unsigned int64 quadrant = (turns + ((unsigned int64)1 << 61)) >> 62;
    double x = (double)(int64)(turns - (quadrant << 62));
    x *= 1.57079632679489661923d / 4611686018427387904.0d;
    unsigned int quarter = (unsigned int)quadrant;
    if (v < 0) {
        quarter = 0 - quarter;
        x = -x;
    }
    return select(finite(v), sine(quarter, x), NOT_A_NUMBER);
}

INLINE float portable_sin(float v) {
    float size = abs(v);
    double x = v;
    double shifted = x * 0.63661977236758134308d + 6755399441055744.0d;
    double rest = x - (shifted - 6755399441055744.0d) * 1.57079632679489661923d;
    float value = sine((unsigned int)intbits(shifted), rest);
    value = select(size < 1.0f / 4096.0f, v, value);
    if (any(!(size < 120.0f))) {
        if (!(size < 120.0f))
            value = sin_large(v);
    }
    return value;
}

// The hash of the engine on the combined lattice coordinates, as a number in [0, 1).
INLINE float hash(unsigned int x) {
    x = x * 747796405u + 2891336453u;
    unsigned int word = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    word = ((word >> 22) ^ word) & 0x00ffffff;
    return (float)(int)word * (1.0f / 16777216.0f);
}

INLINE uniform float hash(uniform unsigned int x) {
    x = x * 747796405u + 2891336453u;
    uniform unsigned int word = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    word = ((word >> 22) ^ word) & 0x00ffffff;
    return (uniform float)(uniform int)word * (1.0f / 16777216.0f);
}

INLINE float fade(float f) { return f * f * (3.0f - 2.0f * f); }
INLINE float mix(float a, float b, float u) { return a + (b - a) * u; }

#define X_FACTOR 374761393u
#define Y_FACTOR 668265263u
#define Z_FACTOR 2147483647u

// Lattice values at the corners of cells, in x-first order.
INLINE void corners2_apart(float cx, float cy, float v[4]) {
    unsigned int x = whole(cx), y = whole(cy);
    unsigned int x0 = x * X_FACTOR, x1 = (x + 1) * X_FACTOR;
    unsigned int y0 = y * Y_FACTOR, y1 = (y + 1) * Y_FACTOR;
    v[0] = hash(x0 ^ y0);
    v[1] = hash(x1 ^ y0);
    v[2] = hash(x0 ^ y1);
    v[3] = hash(x1 ^ y1);
}

INLINE void corners3_apart(float cx, float cy, float cz, float v[8]) {
    unsigned int x = whole(cx), y = whole(cy), z = whole(cz);
    unsigned int x0 = x * X_FACTOR, x1 = (x + 1) * X_FACTOR;
    unsigned int y0 = y * Y_FACTOR, y1 = (y + 1) * Y_FACTOR;
    unsigned int z0 = z * Z_FACTOR, z1 = (z + 1) * Z_FACTOR;
    v[0] = hash(x0 ^ y0 ^ z0);
    v[1] = hash(x1 ^ y0 ^ z0);
    v[2] = hash(x0 ^ y1 ^ z0);
    v[3] = hash(x1 ^ y1 ^ z0);
    v[4] = hash(x0 ^ y0 ^ z1);
    v[5] = hash(x1 ^ y0 ^ z1);
    v[6] = hash(x0 ^ y1 ^ z1);
    v[7] = hash(x1 ^ y1 ^ z1);
}

// The same with one hash for all lanes if they share a cell.
INLINE void corners2(float cx, float cy, float v[4]) {
    unsigned int x = whole(cx), y = whole(cy);
    uniform unsigned int ux = extract(x, 0), uy = extract(y, 0);
    if (every(x == ux & y == uy)) {
        for (uniform int i = 0; i < 4; i++)
            v[i] = hash((ux + (i & 1)) * X_FACTOR ^ (uy + (i >> 1)) * Y_FACTOR);
        return;
    }
    corners2_apart(cx, cy, v);
}

INLINE void corners3(float cx, float cy, float cz, float v[8]) {
    unsigned int x = whole(cx), y = whole(cy), z = whole(cz);
    uniform unsigned int ux = extract(x, 0), uy = extract(y, 0), uz = extract(z, 0);
    if (every(x == ux & y == uy & z == uz)) {
        for (uniform int i = 0; i < 8; i++)
            v[i] = hash((ux + (i & 1)) * X_FACTOR ^ (uy + (i >> 1 & 1)) * Y_FACTOR ^
                        (uz + (i >> 2)) * Z_FACTOR);
        return;
    }
    corners3_apart(cx, cy, cz, v);
}

INLINE float noise2(float x, float y) {
    float cx = floor(x), cy = floor(y);
    float v[4];
    corners2_apart(cx, cy, v);
    float ux = fade(x - cx), uy = fade(y - cy);
    return mix(mix(v[0], v[1], ux), mix(v[2], v[3], ux), uy);
}

INLINE float noise3(float x, float y, float z) {
    float cx = floor(x), cy = floor(y), cz = floor(z);
    float v[8];
    corners3_apart(cx, cy, cz, v);
    float ux = fade(x - cx), uy = fade(y - cy), uz = fade(z - cz);
    float near = mix(mix(v[0], v[1], ux), mix(v[2], v[3], ux), uy);
    float far = mix(mix(v[4], v[5], ux), mix(v[6], v[7], ux), uy);
    return mix(near, far, uz);
}

INLINE void next2(float &x, float &y) {
    float nx = x * 1.62f - y * 1.21f;
    y = x * 1.21f + y * 1.62f;
    x = nx;
}

INLINE void next3(float &x, float &y, float &z) {
    x = x * 2.03f + 13.7f;
    y = y * 2.03f + -7.3f;
    z = z * 2.03f + 5.1f;
}

#define MOST_OCTAVES 4

// The slow way, for points that are not finite: their octaves are zero.
static noinline unmasked float fbm2_each(float x, float y, uniform int octaves) {
    float sum = 0.0f;
    uniform float amp = 0.5f, norm = 0.0f;
    for (uniform int i = 0; i < octaves; i++) {
        sum = sum + amp * select(finite(x) & finite(y), noise2(x, y), 0.0f);
        norm += amp;
        amp *= 0.5f;
        next2(x, y);
    }
    return sum / norm;
}

static noinline unmasked float fbm3_each(float x, float y, float z, uniform int octaves) {
    float sum = 0.0f;
    uniform float amp = 0.5f, norm = 0.0f;
    for (uniform int i = 0; i < octaves; i++) {
        bool ok = finite(x) & finite(y) & finite(z);
        sum = sum + amp * select(ok, noise3(x, y, z), 0.0f);
        norm += amp;
        amp *= 0.5f;
        next3(x, y, z);
    }
    return sum / norm;
}

// The point in every octave. Each octave is farther from the origin than the one before.
INLINE void octaves2(float px[], float py[], uniform int octaves, float x, float y) {
    for (uniform int i = 0; i < octaves; i++) {
        px[i] = x;
        py[i] = y;
        next2(x, y);
    }
}

INLINE void octaves3(float px[], float py[], float pz[], uniform int octaves, float x, float y,
                     float z) {
    for (uniform int i = 0; i < octaves; i++) {
        px[i] = x;
        py[i] = y;
        pz[i] = z;
        next3(x, y, z);
    }
}

// Noise at points in unrelated cells.
INLINE float fbm2_far(float x, float y, uniform int octaves) {
    float px[MOST_OCTAVES], py[MOST_OCTAVES];
    octaves2(px, py, octaves, x, y);
    if (!every(finite(px[octaves - 1]) & finite(py[octaves - 1])))
        return fbm2_each(x, y, octaves);
    float sum = 0.0f;
    uniform float amp = 0.5f, norm = 0.0f;
    // Otherwise ISPC keeps the loop, which is slower.
    #pragma unroll
    for (uniform int i = 0; i < octaves; i++) {
        sum = sum + amp * noise2(px[i], py[i]);
        norm += amp;
        amp *= 0.5f;
    }
    return sum / norm;
}

INLINE float fbm3_far(float x, float y, float z, uniform int octaves) {
    float px[MOST_OCTAVES], py[MOST_OCTAVES], pz[MOST_OCTAVES];
    octaves3(px, py, pz, octaves, x, y, z);
    uniform int last = octaves - 1;
    if (!every(finite(px[last]) & finite(py[last]) & finite(pz[last])))
        return fbm3_each(x, y, z, octaves);
    float sum = 0.0f;
    uniform float amp = 0.5f, norm = 0.0f;
    #pragma unroll
    for (uniform int i = 0; i < octaves; i++) {
        sum = sum + amp * noise3(px[i], py[i], pz[i]);
        norm += amp;
        amp *= 0.5f;
    }
    return sum / norm;
}

// The cells last visited in one octave. An edge holds the value at its start and the
// difference to its end.
struct Cells2 {
    float cx, cy;
    float start[2], difference[2];
};

struct Cells3 {
    float cx, cy, cz;
    float start[4], difference[4];
};

// No point lies in a cell at NaN.
INLINE void forget(Cells2 cells[], uniform int octaves) {
    for (uniform int i = 0; i < octaves; i++) {
        cells[i].cx = NOT_A_NUMBER;
        cells[i].cy = NOT_A_NUMBER;
    }
}

INLINE void forget(Cells3 cells[], uniform int octaves) {
    for (uniform int i = 0; i < octaves; i++) {
        cells[i].cx = NOT_A_NUMBER;
        cells[i].cy = NOT_A_NUMBER;
        cells[i].cz = NOT_A_NUMBER;
    }
}

INLINE bool inside(float v, float cell) { return abs(v - cell - 0.5f) < 0.5f; }

// Moves the cells to the points. Returns false if a point is not finite.
static noinline unmasked uniform bool enter2(Cells2 cells[], uniform int octaves,
                                             const float px[], const float py[]) {
    if (!every(finite(px[octaves - 1]) & finite(py[octaves - 1])))
        return false;
    for (uniform int i = 0; i < octaves; i++) {
        float cx = floor(px[i]), cy = floor(py[i]);
        if (every(cx == cells[i].cx & cy == cells[i].cy))
            continue;
        float v[4];
        corners2(cx, cy, v);
        cells[i].cx = cx;
        cells[i].cy = cy;
        for (uniform int j = 0; j < 2; j++) {
            cells[i].start[j] = v[2 * j];
            cells[i].difference[j] = v[2 * j + 1] - v[2 * j];
        }
    }
    return true;
}

static noinline unmasked uniform bool enter3(Cells3 cells[], uniform int octaves,
                                             const float px[], const float py[],
                                             const float pz[]) {
    uniform int last = octaves - 1;
    if (!every(finite(px[last]) & finite(py[last]) & finite(pz[last])))
        return false;
    for (uniform int i = 0; i < octaves; i++) {
        float cx = floor(px[i]), cy = floor(py[i]), cz = floor(pz[i]);
        if (every(cx == cells[i].cx & cy == cells[i].cy & cz == cells[i].cz))
            continue;
        float v[8];
        corners3(cx, cy, cz, v);
        cells[i].cx = cx;
        cells[i].cy = cy;
        cells[i].cz = cz;
        for (uniform int j = 0; j < 4; j++) {
            cells[i].start[j] = v[2 * j];
            cells[i].difference[j] = v[2 * j + 1] - v[2 * j];
        }
    }
    return true;
}

// Noise at neighbouring points, which mostly stay in the cells of the last ones.
INLINE float fbm2_near(Cells2 cells[], uniform int octaves, float x, float y) {
    float px[MOST_OCTAVES], py[MOST_OCTAVES];
    octaves2(px, py, octaves, x, y);
    bool stays = true;
    for (uniform int i = 0; i < octaves; i++)
        stays = stays & inside(px[i], cells[i].cx) & inside(py[i], cells[i].cy);
    if (!every(stays)) {
        if (!enter2(cells, octaves, px, py))
            return fbm2_each(x, y, octaves);
    }
    float sum = 0.0f;
    uniform float amp = 0.5f, norm = 0.0f;
    for (uniform int i = 0; i < octaves; i++) {
        float ux = fade(px[i] - cells[i].cx), uy = fade(py[i] - cells[i].cy);
        float near = cells[i].start[0] + cells[i].difference[0] * ux;
        float far = cells[i].start[1] + cells[i].difference[1] * ux;
        sum = sum + amp * mix(near, far, uy);
        norm += amp;
        amp *= 0.5f;
    }
    return sum / norm;
}

INLINE float fbm3_near(Cells3 cells[], uniform int octaves, float x, float y, float z) {
    float px[MOST_OCTAVES], py[MOST_OCTAVES], pz[MOST_OCTAVES];
    octaves3(px, py, pz, octaves, x, y, z);
    bool stays = true;
    for (uniform int i = 0; i < octaves; i++)
        stays = stays & inside(px[i], cells[i].cx) & inside(py[i], cells[i].cy) &
                inside(pz[i], cells[i].cz);
    if (!every(stays)) {
        if (!enter3(cells, octaves, px, py, pz))
            return fbm3_each(x, y, z, octaves);
    }
    float sum = 0.0f;
    uniform float amp = 0.5f, norm = 0.0f;
    for (uniform int i = 0; i < octaves; i++) {
        float ux = fade(px[i] - cells[i].cx), uy = fade(py[i] - cells[i].cy);
        float uz = fade(pz[i] - cells[i].cz);
        float along[4];
        for (uniform int j = 0; j < 4; j++)
            along[j] = cells[i].start[j] + cells[i].difference[j] * ux;
        float near = mix(along[0], along[1], uy), far = mix(along[2], along[3], uy);
        sum = sum + amp * mix(near, far, uz);
        norm += amp;
        amp *= 0.5f;
    }
    return sum / norm;
}

// The unmasked functions above read every lane, so no group may run with some of its lanes off.
// The exported functions run foreach over the whole groups only. In the group of the rest, the
// last item repeats and only the real items are stored.

export void NAME(noise_near)(const uniform float x[], const uniform float y[],
                             uniform float out[], uniform int count) {
    Cells2 cells[3];
    forget(cells, 3);
    uniform int whole = count - count % programCount;
    foreach (i = 0 ... whole)
        out[i] = fbm2_near(cells, 3, x[i], y[i]);
    if (whole < count) {
        int lane = min(whole + programIndex, count - 1);
        float value = fbm2_near(cells, 3, x[lane], y[lane]);
        if (whole + programIndex < count)
            out[lane] = value;
    }
}

export void NAME(noise_far)(const uniform float x[], const uniform float y[],
                            uniform float out[], uniform int count) {
    uniform int whole = count - count % programCount;
    foreach (i = 0 ... whole)
        out[i] = fbm2_far(x[i], y[i], 3);
    if (whole < count) {
        int lane = min(whole + programIndex, count - 1);
        float value = fbm2_far(x[lane], y[lane], 3);
        if (whole + programIndex < count)
            out[lane] = value;
    }
}

#define SNOW 10
#define WET_SAND 11
#define ROCK 12
#define WATER 13
#define BLEND 0.18f

struct ShoreNoise {
    Cells2 undulation[3], ridge[4], ripple[3];
};

INLINE float ground_height(float x, float z, ShoreNoise &noise) {
    float slope = -0.11f * x;
    float undulation = (fbm2_near(noise.undulation, 3, x * 0.28f, z * 0.28f) - 0.5f) * 0.38f;
    float peaks = 0.0f;
    if (any(z > 16.0f)) {
        float ridge = fbm2_near(noise.ridge, 4, x * 0.045f + 4.2f, z * 0.045f + -1.7f);
        float t = min_(max_((z - 16.0f) / (48.0f - 16.0f), 0.0f), 1.0f);
        peaks = fade(t) * ridge * 11.5f;
    }
    return slope + undulation + peaks;
}

INLINE float sphere(float x, float y, float z, uniform float radius) {
    return sqrt(x * x + y * y + z * z) - radius;
}

// Distance to the two rocks, or a lower bound where they are too far to touch the ground.
INLINE float rock_distance(float x, float y, float z, float gh, float ground, bool near) {
    float r1 = sphere(x - -1.8f, y - (gh + 0.12f), z - 5.2f, 0.72f);
    float r2 = sphere(x - -0.7f, y - (gh + 0.05f), z - 7.6f, 0.52f);
    float bound = min_(r1 - 0.12f, r2 - 0.09f);
    bool close = near & !(bound - ground >= BLEND);
    if (!any(close))
        return bound;
    float a = r1 + (fbm2_far(x * 2.5f, z * 2.5f, 2) - 0.5f) * 0.12f;
    float b = r2 + (fbm2_far(x * 3.1f, z * 3.1f, 2) - 0.5f) * 0.09f;
    return select(close, min_(a, b), bound);
}

INLINE float smooth_union(float d1, float d2, uniform float k) {
    float gap = d2 - d1;
    float h = 0.5f + 0.5f * gap / k;
    float blend = d2 * (1.0f - h) + d1 * h - k * h * (1.0f - h);
    return select(abs(gap) < k, blend, select(d1 <= d2, d1, d2));
}

INLINE float swell(const uniform Waves &waves, float x, float z, uniform int i) {
    float along = x * waves.direction[i][0] + z * waves.direction[i][1];
    return portable_sin(along * waves.wave_number[i] - waves.phase[i]);
}

// Distance to the shore and the surface there.
INLINE float shore(const uniform Waves &waves, float x, float y, float z, ShoreNoise &noise,
                   int &id) {
    float gh = ground_height(x, z, noise);
    float dist = (y - gh) * 0.65f;
    id = select(y > 0.22f, SNOW, WET_SAND);

    float row = min_(abs(z - 5.2f), abs(z - 7.6f)) - (0.72f + 0.12f);
    bool near_rocks = !(row - dist >= BLEND);
    if (any(near_rocks)) {
        float rocks = rock_distance(x, y, z, gh, dist, near_rocks);
        id = select(near_rocks & (rocks < dist + 0.06f), ROCK, id);
        dist = select(near_rocks, smooth_union(dist, rocks, BLEND), dist);
    }

    bool near_water = !(dist <= (y - waves.max_height) * 0.75f);
    if (any(near_water)) {
        float height = waves.amplitude * (0.65f * swell(waves, x, z, 0) +
                                          0.25f * swell(waves, x, z, 1));
        height = select(near_water, height, -INFINITE);
        if (!every(dist <= (y - (height + waves.max_ripple)) * 0.75f)) {
            float ripple = fbm2_near(noise.ripple, 3, x * 1.4f - waves.ripple_offset[0],
                                     z * 1.4f - waves.ripple_offset[1]);
            ripple = (ripple - 0.5f) * waves.amplitude * 0.35f;
            float water = (y - (height + ripple)) * 0.75f;
            bool wet = !(dist <= water);
            dist = select(wet, water, dist);
            id = select(wet, WATER, id);
        }
    }
    return dist;
}

INLINE float tolerance(float t) { return 1.5e-3f * (1.0f + 0.015f * t); }

export void NAME(march)(const uniform Waves *uniform waves, const uniform Ray rays[],
                        uniform Hit hits[], uniform int count) {
    ShoreNoise noise;
    forget(noise.undulation, 3);
    forget(noise.ridge, 4);
    forget(noise.ripple, 3);
    for (uniform int start = 0; start < count; start += programCount) {
        // Unused lanes repeat the last ray.
        int lane = min(start + programIndex, count - 1);
        float ox = rays[lane].origin[0], oy = rays[lane].origin[1], oz = rays[lane].origin[2];
        float dx = rays[lane].dir[0], dy = rays[lane].dir[1], dz = rays[lane].dir[2];
        float t = 0.08f;
        bool marching = true;
        int found = 0;
        for (uniform int step = 0; step < 1024; step++) {
            float x = ox + dx * t, y = oy + dy * t, z = oz + dz * t;
            int id;
            float dist = shore(*waves, x, y, z, noise, id);
            float tol = tolerance(t);
            marching = marching & finite(x) & finite(y) & finite(z) & finite(dist) & finite(tol);
            bool near = dist < tol;
            found = select(marching & near, id, found);
            float next = t + max_(dist, tol * 0.5f);
            marching = marching & !near & (next <= 95.0f);
            if (!any(marching))
                break;
            t = select(marching, next, t);
        }

        float x = ox + dx * t, y = oy + dy * t, z = oz + dz * t;
        float nx = 0.0f, ny = 1.0f, nz = 0.0f;
        if (any(found != 0)) {
            // The unit gradient from the corners of a tetrahedron around each point.
            float rounding = 1.1920929e-7f * max_(abs(x), max_(abs(y), abs(z)));
            float eps = max_(tolerance(t), min_(64.0f * rounding, 1e-4f));
            float x0 = x - eps, x1 = x + eps, y0 = y - eps, y1 = y + eps;
            float z0 = z - eps, z1 = z + eps;
            int id;
            float a = shore(*waves, x1, y0, z0, noise, id);
            float b = shore(*waves, x0, y0, z1, noise, id);
            float c = shore(*waves, x0, y1, z0, noise, id);
            float d = shore(*waves, x1, y1, z1, noise, id);
            float gx = a - b - c + d, gy = -a - b + c + d, gz = -a + b - c + d;
            float len = sqrt(gx * gx + gy * gy + gz * gz);
            bool steep = finite(len) & (len > 1e-8f);
            nx = select(steep, gx / len, nx);
            ny = select(steep, gy / len, ny);
            nz = select(steep, gz / len, nz);
        }
        if (start + programIndex < count) {
            bool hit = found != 0;
            hits[lane].surface_id = found;
            hits[lane].t = select(hit, t, 0.0f);
            hits[lane].position[0] = select(hit, x, 0.0f);
            hits[lane].position[1] = select(hit, y, 0.0f);
            hits[lane].position[2] = select(hit, z, 0.0f);
            hits[lane].normal[0] = select(hit, nx, 0.0f);
            hits[lane].normal[1] = select(hit, ny, 0.0f);
            hits[lane].normal[2] = select(hit, nz, 0.0f);
        }
    }
}

// Moves one particle. `pos` and `vel` are its position and velocity, and `vel` becomes the next
// velocity. Returns whether the next velocity and position are finite.
INLINE bool drift(const uniform Air &air, const uniform Step &step, const float pos[3],
                  float vel[3]) {
    float x = pos[0] * air.scale - air.offset[0];
    float y = pos[1] * air.scale - air.offset[1];
    float z = pos[2] * air.scale - air.offset[2];
    float gx = fbm3_far(x, y, z, 2) * 2.0f - 1.0f;
    float gy = fbm3_far(x + 11.3f, y + 4.7f, z + -8.1f, 2) * 2.0f - 1.0f;
    float gz = fbm3_far(x + -5.2f, y + 17.1f, z + 3.4f, 2) * 2.0f - 1.0f;
    float wx = air.velocity[0] + gx * air.turbulence;
    float wy = air.velocity[1] + (gy * 0.35f) * air.turbulence;
    float wz = air.velocity[2] + gz * air.turbulence;
    float vx = vel[0], vy = vel[1], vz = vel[2];
    vx = vx + (step.gravity[0] + (wx - vx) * step.drag) * step.dt;
    vy = vy + (step.gravity[1] + (wy - vy) * step.drag) * step.dt;
    vz = vz + (step.gravity[2] + (wz - vz) * step.drag) * step.dt;
    vel[0] = vx;
    vel[1] = vy;
    vel[2] = vz;
    return finite(vx) & finite(vy) & finite(vz) & finite(pos[0] + vx * step.dt) &
           finite(pos[1] + vy * step.dt) & finite(pos[2] + vz * step.dt);
}

export uniform int NAME(particles)(const uniform Air *uniform air, const uniform Step *uniform step,
                                   const uniform float *uniform const uniform p[],
                                   const uniform float *uniform const uniform v[],
                                   uniform float *uniform const uniform next[],
                                   uniform int count) {
    bool ok = true;
    uniform int whole = count - count % programCount;
    foreach (i = 0 ... whole) {
        float pos[3] = {p[0][i], p[1][i], p[2][i]};
        float vel[3] = {v[0][i], v[1][i], v[2][i]};
        ok = ok & drift(*air, *step, pos, vel);
        next[0][i] = vel[0];
        next[1][i] = vel[1];
        next[2][i] = vel[2];
    }
    if (whole < count) {
        int lane = min(whole + programIndex, count - 1);
        float pos[3] = {p[0][lane], p[1][lane], p[2][lane]};
        float vel[3] = {v[0][lane], v[1][lane], v[2][lane]};
        ok = ok & drift(*air, *step, pos, vel);
        if (whole + programIndex < count) {
            next[0][lane] = vel[0];
            next[1][lane] = vel[1];
            next[2][lane] = vel[2];
        }
    }
    return every(ok) ? 1 : 0;
}

INLINE float smoothstep_(uniform float edge0, uniform float edge1, float x) {
    float t = (x - edge0) / (edge1 - edge0);
    t = select(t < 0.0f, 0.0f, t);
    t = select(t > 1.0f, 1.0f, t);
    return fade(t);
}

struct CloudNoise {
    Cells3 body[4], detail[2];
};

INLINE float density_at(const uniform Cloud &cloud, float x, float y, float z,
                        CloudNoise &noise) {
    float above = y - cloud.base, below = y - cloud.top;
    bool inside = (above > 0.0f) & (below < 0.0f);
    float h = above / (cloud.top - cloud.base);
    float profile = smoothstep_(0.0f, 0.18f, h) * (1.0f - smoothstep_(0.62f, 1.0f, h));
    profile = select(inside, profile, -INFINITE);
    uniform float threshold = 1.0f - cloud.coverage;
    if (every(profile - threshold < -1e-4f))
        return 0.0f;
    x = (x - cloud.advect[0]) * 0.018f;
    y = (y - cloud.advect[1]) * 0.018f;
    z = (z - cloud.advect[2]) * 0.018f;
    float body = fbm3_near(noise.body, 4, x, y, z) * profile - threshold;
    if (every(body < -1e-4f))
        return 0.0f;
    float detail = fbm3_near(noise.detail, 2, x * 2.7f + 0.0f, y * 2.7f + cloud.rise,
                             z * 2.7f + 0.0f);
    float raw = body - 0.18f * (1.0f - detail);
    uniform float scale = cloud.density_scale > 0.0f ? cloud.density_scale : 0.0f;
    return select(raw > 0.0f, min_(raw * scale, 1.5f), 0.0f);
}

// 16 points along each ray share their noise cells with the points of the next ray.
#define GROUPS (16 / TARGET_WIDTH)

export void NAME(density)(const uniform Cloud *uniform cloud,
                          const uniform float *uniform const uniform p[], uniform float out[],
                          uniform int count) {
    CloudNoise noise[GROUPS];
    for (uniform int i = 0; i < GROUPS; i++) {
        forget(noise[i].body, 4);
        forget(noise[i].detail, 2);
    }
    uniform int whole = count - count % programCount;
    foreach (i = 0 ... whole) {
        uniform int group = extract(i, 0) / programCount;
        out[i] = density_at(*cloud, p[0][i], p[1][i], p[2][i], noise[group % GROUPS]);
    }
    if (whole < count) {
        int lane = min(whole + programIndex, count - 1);
        uniform int group = whole / programCount;
        float value = density_at(*cloud, p[0][lane], p[1][lane], p[2][lane], noise[group % GROUPS]);
        if (whole + programIndex < count)
            out[lane] = value;
    }
}

// Measures a call.
export void NAME(nothing)() {}
