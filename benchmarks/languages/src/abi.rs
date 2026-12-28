//! What C++ and ISPC see of the engine. `cpp/kernels.h` and `ispc/kernels.ispc` repeat these
//! layouts.

use std::f32::consts::TAU;

use symplect3d::field::{CloudField, WaveField, WindField};
use symplect3d::math::{
    self,
    portable::{cos, sin},
};
use symplect3d::sdf;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ray {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
}

impl From<&math::Ray> for Ray {
    fn from(ray: &math::Ray) -> Self {
        Self {
            origin: ray.origin.to_array(),
            dir: ray.dir.to_array(),
        }
    }
}

/// A `surface_id` of 0 is a miss, and then the other values mean nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub surface_id: u32,
}

impl From<Option<sdf::Hit>> for Hit {
    fn from(hit: Option<sdf::Hit>) -> Self {
        hit.map_or(Self::default(), |hit| Self {
            t: hit.t,
            position: hit.position.to_array(),
            normal: hit.normal.to_array(),
            surface_id: hit.surface_id.into(),
        })
    }
}

impl From<Hit> for Option<sdf::Hit> {
    fn from(hit: Hit) -> Self {
        let surface_id = hit.surface_id.try_into().ok()?;
        (surface_id != 0).then_some(sdf::Hit {
            t: hit.t,
            position: hit.position.into(),
            normal: hit.normal.into(),
            surface_id,
        })
    }
}

/// The waves of the shore at one instant: `WaveFrame` of the engine without the foam.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Waves {
    pub amplitude: f32,
    pub max_ripple: f32,
    pub max_height: f32,
    /// Direction, wave number and phase of the two swells
    pub direction: [[f32; 2]; 2],
    pub wave_number: [f32; 2],
    pub phase: [f32; 2],
    pub ripple_offset: [f32; 2],
}

impl Waves {
    pub fn new(field: &WaveField, t: f32) -> Self {
        let d = field.direction.normalize_or_zero();
        let k = TAU / field.wavelength.max(0.1);
        let phase = t * field.speed * k;
        let max_ripple = 0.51 * field.amplitude.abs() * 0.35;
        let offset = d * (t * 0.6);
        Self {
            amplitude: field.amplitude,
            max_ripple,
            max_height: field.amplitude.abs() * (0.65 + 0.25) + max_ripple,
            direction: [
                [d.x, d.y],
                [d.x * 0.85 - d.y * 0.52, d.x * 0.52 + d.y * 0.85],
            ],
            wave_number: [k, k * 1.65],
            phase: [phase, phase * 1.25],
            ripple_offset: [offset.x, offset.y],
        }
    }
}

/// The wind at one instant: `FrozenWind` of the engine.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Air {
    pub velocity: [f32; 3],
    pub offset: [f32; 3],
    pub scale: f32,
    pub turbulence: f32,
}

impl Air {
    pub fn new(wind: &WindField, t: f32) -> Self {
        let phase = t * wind.gust_frequency_hz * TAU;
        let gust = 0.55 * sin(phase) + 0.30 * sin(phase * 1.73 + 1.1) + 0.15 * cos(phase * 3.1);
        let dir = wind.base_velocity.normalize_or_zero();
        let velocity = wind.base_velocity + dir * (gust * wind.gust_amplitude);
        Self {
            velocity: velocity.to_array(),
            offset: (wind.base_velocity * (t * 0.15)).to_array(),
            scale: wind.turbulence_scale,
            turbulence: 0.35 * wind.gust_amplitude,
        }
    }
}

/// Forces and time step of the particles.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Step {
    pub gravity: [f32; 3],
    pub drag: f32,
    pub dt: f32,
}

/// A cloud layer at one instant.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cloud {
    pub base: f32,
    pub top: f32,
    pub coverage: f32,
    pub density_scale: f32,
    pub advect: [f32; 3],
    /// Offset of the fine noise along Y
    pub rise: f32,
}

impl Cloud {
    pub fn new(field: &CloudField, wind: &WindField, t: f32) -> Self {
        Self {
            base: field.base_altitude,
            top: field.top_altitude,
            coverage: field.coverage,
            density_scale: field.density_scale,
            advect: (wind.base_velocity * (t * 0.65)).to_array(),
            rise: t * 0.03,
        }
    }
}
