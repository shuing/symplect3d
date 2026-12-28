// The data and the functions that src/abi.rs declares for Rust. PREFIX tells the versions apart.
#pragma once

#include <cstdint>

struct Ray {
    float origin[3], dir[3];
};

struct Hit {
    float t, position[3], normal[3];
    uint32_t surface_id; // 0 for a miss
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
#define EXPORT(result, name) extern "C" result JOIN(PREFIX, name)
#define INLINE static inline __attribute__((always_inline))
