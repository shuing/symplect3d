//! Composable physical field kernels inspired by NVIDIA Warp's modular design,
//! implemented in strictly CUDA-independent Rust with SoA layouts.

use glam::{Vec2, Vec3};

use crate::backend::{ComputeBackend, CpuRayonBackend};
use crate::math::{fbm2, fbm3, smoothstep, Vec3SoA};

/// Time-evolving 3D wind velocity field with synoptic drift and turbulent gusts.
#[derive(Debug, Clone, Copy)]
pub struct WindField {
    pub base_velocity: Vec3,
    pub gust_amplitude: f32,
    pub gust_frequency_hz: f32,
    pub turbulence_scale: f32,
}

impl WindField {
    /// Evaluates the instantaneous wind vector at world position p and time t (seconds).
    #[inline]
    pub fn sample(&self, p: Vec3, t: f32) -> Vec3 {
        let phase = t * self.gust_frequency_hz * std::f32::consts::TAU;
        let gust =
            0.55 * phase.sin() + 0.30 * (phase * 1.73 + 1.1).sin() + 0.15 * (phase * 3.1).cos();
        let turb_p = p * self.turbulence_scale - self.base_velocity * (t * 0.15);
        let nx = fbm3(turb_p, 2) * 2.0 - 1.0;
        let ny = fbm3(turb_p + Vec3::new(11.3, 4.7, -8.1), 2) * 2.0 - 1.0;
        let nz = fbm3(turb_p + Vec3::new(-5.2, 17.1, 3.4), 2) * 2.0 - 1.0;
        let dir = self.base_velocity.normalize_or_zero();
        self.base_velocity
            + dir * (gust * self.gust_amplitude)
            + Vec3::new(nx, ny * 0.35, nz) * (0.35 * self.gust_amplitude)
    }

    /// Wind speed at the origin relative to the base speed, clamped to [0.2, 2.5].
    /// Useful for driving cable sway.
    #[inline]
    pub fn gust_envelope(&self, t: f32) -> f32 {
        let v = self.sample(Vec3::ZERO, t).length();
        let base = self.base_velocity.length().max(0.1);
        (v / base).clamp(0.2, 2.5)
    }
}

/// Shoreline wave height and foam field combining directional swells and capillary ripples.
#[derive(Debug, Clone, Copy)]
pub struct WaveField {
    pub amplitude: f32,
    pub wavelength: f32,
    pub speed: f32,
    pub direction: Vec2,
}

impl WaveField {
    #[inline]
    fn phase(&self, xz: Vec2, t: f32) -> (Vec2, f32, f32) {
        let d = self.direction.normalize_or_zero();
        let k = std::f32::consts::TAU / self.wavelength.max(0.1);
        let phase1 = xz.dot(d) * k - t * self.speed * k;
        (d, k, phase1.sin())
    }

    /// Surface elevation without evaluating the foam texture during ray marching.
    #[inline]
    pub fn height(&self, xz: Vec2, t: f32) -> f32 {
        let (d, k, swell_sin) = self.phase(xz, t);
        let phase2 = xz.dot(Vec2::new(d.x * 0.85 - d.y * 0.52, d.x * 0.52 + d.y * 0.85))
            * (k * 1.65)
            - t * self.speed * k * 1.25;
        let swell = self.amplitude * (0.65 * swell_sin + 0.25 * phase2.sin());
        let ripple = (fbm2(xz * 1.4 - d * (t * 0.6), 3) - 0.5) * self.amplitude * 0.35;
        swell + ripple
    }

    /// Foam intensity in [0, 1] for surface shading.
    #[inline]
    pub fn foam(&self, xz: Vec2, t: f32) -> f32 {
        let (d, _, swell_sin) = self.phase(xz, t);
        let crest = smoothstep(0.35, 0.92, swell_sin * 0.5 + 0.5);
        let foam_noise = fbm2(xz * 3.8 - d * (t * 0.45), 3);
        (crest * smoothstep(0.42, 0.78, foam_noise)).clamp(0.0, 1.0)
    }

    /// Returns (surface_height_y, foam_intensity_0_1) at horizontal coordinate xz and time t.
    pub fn sample(&self, xz: Vec2, t: f32) -> (f32, f32) {
        (self.height(xz, t), self.foam(xz, t))
    }
}

/// Advected volumetric cumulus cloud field driven by a WindField.
#[derive(Debug, Clone, Copy)]
pub struct CloudField {
    pub base_altitude: f32,
    pub top_altitude: f32,
    pub coverage: f32,
    pub density_scale: f32,
}

impl CloudField {
    /// Evaluates cloud optical density at world position p and time t.
    #[inline]
    pub fn density(&self, p: Vec3, wind: &WindField, t: f32) -> f32 {
        if p.y <= self.base_altitude || p.y >= self.top_altitude {
            return 0.0;
        }
        let h = (p.y - self.base_altitude) / (self.top_altitude - self.base_altitude);
        let height_profile = smoothstep(0.0, 0.18, h) * (1.0 - smoothstep(0.62, 1.0, h));
        let advect = wind.base_velocity * (t * 0.65);
        let q = (p - advect) * 0.018;
        let base = fbm3(q, 4);
        let detail = fbm3(q * 2.7 + Vec3::new(0.0, t * 0.03, 0.0), 2);
        let raw = base * height_profile - (1.0 - self.coverage) - 0.18 * (1.0 - detail);
        (raw.max(0.0) * self.density_scale.max(0.0)).min(1.5)
    }
}

/// Structure-of-Arrays (SoA) particle field for snow, sea spray, or atmospheric dust.
#[derive(Debug, Clone)]
pub struct ParticleField {
    pub positions: Vec3SoA,
    pub velocities: Vec3SoA,
    pub radii: Vec<f32>,
}

impl ParticleField {
    pub fn with_capacity(n: usize) -> Self {
        Self {
            positions: Vec3SoA::with_capacity(n),
            velocities: Vec3SoA::with_capacity(n),
            radii: Vec::with_capacity(n),
        }
    }

    pub fn push(&mut self, pos: Vec3, vel: Vec3, radius: f32) {
        self.positions.push(pos);
        self.velocities.push(vel);
        self.radii.push(radius);
    }

    pub fn len(&self) -> usize {
        self.radii.len()
    }

    pub fn is_empty(&self) -> bool {
        self.radii.is_empty()
    }

    /// Semi-implicit Euler advection under wind and gravity. For custom forces or
    /// fallible input validation use [Self::step_with]. This wrapper panics if a
    /// component length, time step or computed state is invalid.
    pub fn step(&mut self, wind: &WindField, gravity: Vec3, drag: f32, dt: f32, t: f32) {
        self.step_with(&CpuRayonBackend::new(), dt, |p, v| {
            gravity + (wind.sample(p, t) - v) * drag
        })
        .expect("invalid particle step");
    }

    /// Apply a pure acceleration kernel to independent SoA blocks. Velocity is
    /// updated before position. Invalid layouts and time steps fail before dispatch.
    /// A temporary velocity buffer keeps the state unchanged if a numerical
    /// failure occurs in any block.
    ///
    /// ```
    /// use symplect3d::{backend::CpuRayonBackend, field::ParticleField, glam::Vec3};
    ///
    /// let mut snow = ParticleField::with_capacity(1);
    /// snow.push(Vec3::Y * 10.0, Vec3::ZERO, 0.01);
    /// // Any pure Fn(position, velocity) -> acceleration is a kernel.
    /// snow.step_with(&CpuRayonBackend::new(), 0.5, |_, v| Vec3::NEG_Y * 9.8 - v * 0.2)?;
    /// assert_eq!(snow.velocities.get(0), Vec3::NEG_Y * 4.9);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn step_with<B, F>(
        &mut self,
        backend: &B,
        dt: f32,
        acceleration: F,
    ) -> Result<(), &'static str>
    where
        B: ComputeBackend + ?Sized,
        F: Fn(Vec3, Vec3) -> Vec3 + Send + Sync,
    {
        if !dt.is_finite() || dt < 0.0 {
            return Err("dt must be finite and nonnegative");
        }
        for field in [&self.positions, &self.velocities] {
            if [field.x.len(), field.y.len(), field.z.len()] != [self.len(); 3] {
                return Err("particle component lengths differ");
            }
        }
        if dt == 0.0 || self.is_empty() {
            return Ok(());
        }
        let mut next = self.velocities.clone();
        let mut blocks: Vec<_> = self.positions.blocks_mut().zip(next.blocks_mut()).collect();
        backend.try_for_each_mut(&mut blocks, |_, ([px, py, pz], [vx, vy, vz])| {
            for i in 0..px.len() {
                let p = Vec3::new(px[i], py[i], pz[i]);
                let v = Vec3::new(vx[i], vy[i], vz[i]);
                let next_v = v + acceleration(p, v) * dt;
                let next_p = p + next_v * dt;
                if !next_p.is_finite() || !next_v.is_finite() {
                    return Err("non-finite particle update");
                }
                [vx[i], vy[i], vz[i]] = next_v.to_array();
            }
            Ok(())
        })?;

        // Contiguous component arrays let the compiler vectorize this update.
        for (positions, speeds) in [
            (&mut self.positions.x, &next.x),
            (&mut self.positions.y, &next.y),
            (&mut self.positions.z, &next.z),
        ] {
            for (position, speed) in positions.iter_mut().zip(speeds) {
                *position += speed * dt;
            }
        }
        self.velocities = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_and_particles_evolve_deterministically() {
        let wind = WindField {
            base_velocity: Vec3::new(6.0, 0.0, 1.5),
            gust_amplitude: 2.0,
            gust_frequency_hz: 0.25,
            turbulence_scale: 0.1,
        };
        let mut pf = ParticleField::with_capacity(2);
        pf.push(Vec3::new(0.0, 5.0, 0.0), Vec3::ZERO, 0.02);
        pf.step(&wind, Vec3::new(0.0, -9.81, 0.0), 0.5, 1.0 / 30.0, 1.0);
        let p = pf.positions.get(0);
        assert!(p.x > 0.0);
        assert!(p.y < 5.0);
    }

    #[test]
    fn custom_particle_kernel_advances_every_block_including_the_tail() {
        let backend = CpuRayonBackend::new();
        let mut pf = ParticleField::with_capacity(1025);
        for i in 0..1025 {
            pf.push(Vec3::X * i as f32, Vec3::Y, 0.2);
        }
        pf.step_with(&backend, 0.5, |_, v| -2.0 * v + Vec3::Z)
            .unwrap();
        for i in 0..pf.len() {
            assert_eq!(pf.velocities.get(i), Vec3::Z * 0.5);
            assert_eq!(pf.positions.get(i), Vec3::new(i as f32, 0.0, 0.25));
        }
        assert!(pf.step_with(&backend, f32::NAN, |_, _| Vec3::ZERO).is_err());
        pf.velocities.y.pop();
        assert!(pf.step_with(&backend, 1.0, |_, _| Vec3::ZERO).is_err());
    }

    #[test]
    fn numerical_failure_does_not_partially_advance_particles() {
        let mut particles = ParticleField::with_capacity(513);
        for i in 0..513 {
            particles.push(Vec3::X * i as f32, Vec3::Y, 0.01);
        }
        let result = particles.step_with(&CpuRayonBackend, 1.0, |p, _| {
            if p.x == 512.0 {
                Vec3::NAN
            } else {
                Vec3::Z
            }
        });
        assert!(result.is_err());
        for i in 0..particles.len() {
            assert_eq!(particles.positions.get(i), Vec3::X * i as f32);
            assert_eq!(particles.velocities.get(i), Vec3::Y);
        }
    }

    #[test]
    fn cloud_density_is_bounded_and_zero_outside_the_layer() {
        let wind = WindField {
            base_velocity: Vec3::X,
            gust_amplitude: 0.0,
            gust_frequency_hz: 1.0,
            turbulence_scale: 0.5,
        };
        let cloud = CloudField {
            base_altitude: 1.0,
            top_altitude: 1.5,
            coverage: 1.0,
            density_scale: 5.0,
        };
        for y in [0.0, 1.0, 1.5, 2.0] {
            assert_eq!(cloud.density(Vec3::Y * y, &wind, 0.0), 0.0);
        }
        assert!((0.0..=1.5).contains(&cloud.density(Vec3::Y * 1.25, &wind, 1.0)));
    }

    #[test]
    fn wave_field_stays_bounded() {
        let wf = WaveField {
            amplitude: 0.25,
            wavelength: 4.0,
            speed: 1.5,
            direction: Vec2::new(0.0, 1.0),
        };
        let (h, foam) = wf.sample(Vec2::new(1.5, 2.3), 2.0);
        assert!(h.abs() <= 0.5);
        assert!((0.0..=1.0).contains(&foam));
    }
}
