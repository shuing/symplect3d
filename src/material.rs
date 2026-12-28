//! Physically-based procedural materials, weathering, and lighting rig.

use glam::Vec3;

use crate::math::portable::{exp, powf};
use crate::math::{fbm3, lerp, pow5, smoothstep};

/// Physically-based surface material parameters evaluated at a hit point.
#[derive(Debug, Clone, Copy)]
pub struct Material {
    pub albedo: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub specular: f32,
}

impl Material {
    pub fn matte(albedo: Vec3, roughness: f32) -> Self {
        Self {
            albedo,
            roughness: roughness.clamp(0.05, 1.0),
            metallic: 0.0,
            specular: 0.04,
        }
    }
}

/// Directional sun + hemispherical sky + atmospheric fog lighting rig.
#[derive(Debug, Clone, Copy)]
pub struct LightingRig {
    /// Unit vector pointing toward the sun.
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub sky_zenith: Vec3,
    pub sky_horizon: Vec3,
    pub ground_bounce: Vec3,
    pub fog_density: f32,
}

impl LightingRig {
    /// Evaluates physical sky radiance along a unit view direction.
    #[inline]
    pub fn sample_sky(&self, dir: Vec3) -> Vec3 {
        let elev = dir.y.clamp(-0.2, 1.0);
        let t = smoothstep(-0.05, 0.55, elev);
        let mut col = self.sky_horizon.lerp(self.sky_zenith, t);
        let sun_dot = dir.dot(self.sun_dir).clamp(0.0, 1.0);
        let halo = powf(sun_dot, 12.0) * 0.45 + powf(sun_dot, 96.0) * 1.8;
        col += self.sun_color * halo;
        col
    }

    /// Evaluates physically-based direct + hemispherical + rim shading for Beauty pass.
    /// The sky reflection uses Schlick's term of `n·v`, which rises to `max(1 - roughness, f0)`
    /// at grazing angles instead of 1. A normal that faces away counts as grazing.
    #[inline]
    pub fn shade_beauty(
        &self,
        mat: &Material,
        normal: Vec3,
        view_dir: Vec3,
        shadow: f32,
        ao: f32,
    ) -> Vec3 {
        let n = normal.normalize_or(Vec3::Y);
        let l = self.sun_dir.normalize_or_zero();
        let v = view_dir.normalize_or_zero();
        let h = (l + v).normalize_or_zero();

        let ndl = n.dot(l).max(0.0);
        let ndv = n.dot(v).max(1e-4);
        let ndh = n.dot(h).max(0.0);
        let vdh = v.dot(h).max(0.0);

        // Schlick Fresnel
        let f0 = Vec3::splat(mat.specular).lerp(mat.albedo, mat.metallic);
        let fresnel = f0 + (Vec3::ONE - f0) * pow5(1.0 - vdh);

        // GGX microfacet specular
        let a = (mat.roughness * mat.roughness).max(0.002);
        let a2 = a * a;
        let denom = ndh * ndh * (a2 - 1.0) + 1.0;
        let d = a2 / (std::f32::consts::PI * denom * denom).max(1e-6);
        let spec = fresnel * (d / (4.0 * ndl * ndv + 0.08));

        let kd = (Vec3::ONE - fresnel) * (1.0 - mat.metallic);
        let diffuse = kd * mat.albedo / std::f32::consts::PI;

        let direct = (diffuse + spec) * self.sun_color * ndl * shadow;

        let ambient = self.ambient(mat.albedo, n, ao);

        // Subtle grazing specular sky reflection (crucial for wet sand & porcelain insulators)
        let r_dir = (-v).reflect(n);
        let gloss = 1.0 - mat.roughness;
        // The sky is mirrored about the normal, so its Fresnel term must not know the sun.
        // Capping it by the gloss keeps the silhouettes of rough surfaces from lighting up.
        let grazing = Vec3::splat(1.0 - mat.roughness).max(f0);
        let sky_fresnel = f0 + (grazing - f0) * pow5(1.0 - ndv.min(1.0));
        let sky_refl = self.sample_sky(r_dir) * sky_fresnel * (gloss * gloss) * 0.55;

        direct + ambient + sky_refl
    }

    /// Hemispherical sky and ground bounce for a unit normal.
    #[inline]
    pub(crate) fn ambient(&self, albedo: Vec3, normal: Vec3, ao: f32) -> Vec3 {
        let sky_w = (normal.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let ambient_light = self
            .ground_bounce
            .lerp(self.sky_horizon.lerp(self.sky_zenith, 0.4), sky_w);
        albedo * ambient_light * (0.38 * ao)
    }

    /// Evaluates opaque neutral-grey Clay luminance (scalar only, guaranteeing 0 chroma offset).
    #[inline]
    pub fn shade_clay(&self, normal: Vec3, view_dir: Vec3, shadow: f32, ao: f32) -> f32 {
        let n = normal.normalize_or(Vec3::Y);
        let l = self.sun_dir.normalize_or_zero();
        let v = view_dir.normalize_or_zero();
        let ndl = n.dot(l).max(0.0);
        let sky_w = (n.y * 0.5 + 0.5).clamp(0.0, 1.0);
        let rim = powf(1.0 - n.dot(v).abs(), 3.0) * 0.14;
        // Neutral 0.46 matte clay albedo with clear key/fill separation
        let direct = 0.78 * ndl * (0.28 + 0.72 * shadow);
        let fill = lerp(0.14, 0.34, sky_w) * ao;
        (0.46 * (direct + fill) + rim).max(0.01)
    }

    /// Applies exponential atmospheric aerial perspective to Beauty radiance.
    #[inline]
    pub fn apply_aerial_perspective(&self, color: Vec3, ray_dir: Vec3, distance: f32) -> Vec3 {
        let t = 1.0 - exp(-distance * self.fog_density);
        let fog_col = self.sample_sky(ray_dir) * 0.85;
        color.lerp(fog_col, t.clamp(0.0, 0.92))
    }
}

/// Procedural weathered concrete material with aggregate grain and vertical rain streaks.
pub fn weathered_concrete(p: Vec3) -> Material {
    let grain = fbm3(p * 14.0, 3);
    let streak = fbm3(Vec3::new(p.x * 9.0, p.y * 1.4, p.z * 9.0), 3);
    let grime = smoothstep(0.45, 0.82, streak);
    let base = Vec3::new(0.44, 0.43, 0.41) * lerp(0.86, 1.08, grain);
    let stained = base.lerp(Vec3::new(0.24, 0.22, 0.20), grime * 0.42);
    Material {
        albedo: stained,
        roughness: lerp(0.76, 0.94, grain),
        metallic: 0.0,
        specular: 0.04,
    }
}

/// Procedural rusted galvanized steel material for brackets, crossarms, and transformers.
pub fn weathered_steel(p: Vec3) -> Material {
    let rust_noise = fbm3(p * 7.5 + Vec3::new(3.1, 0.0, -2.4), 3);
    let rust = smoothstep(0.48, 0.72, rust_noise);
    let steel = Vec3::new(0.42, 0.44, 0.46);
    let oxide = Vec3::new(0.36, 0.14, 0.06);
    Material {
        albedo: steel.lerp(oxide, rust),
        roughness: lerp(0.38, 0.88, rust),
        metallic: lerp(0.75, 0.08, rust),
        specular: 0.06,
    }
}

/// Procedural snow material with subtle micro-roughness variation.
pub fn snow_material(p: Vec3) -> Material {
    let drift = fbm3(p * 3.5, 3);
    let sparkle = smoothstep(0.78, 0.94, fbm3(p * 42.0, 2));
    Material {
        albedo: Vec3::new(0.82, 0.86, 0.92) * lerp(0.92, 1.04, drift),
        roughness: lerp(0.68, 0.25, sparkle),
        metallic: 0.0,
        specular: lerp(0.05, 0.14, sparkle),
    }
}

/// Procedural wet shoreline sand with high grazing specular reflectivity.
pub fn wet_sand_material(p: Vec3, wetness: f32) -> Material {
    let grain = fbm3(p * 18.0, 3);
    let dry = Vec3::new(0.34, 0.30, 0.25) * lerp(0.9, 1.1, grain);
    let wet = Vec3::new(0.11, 0.10, 0.095) * lerp(0.92, 1.08, grain);
    let w = wetness.clamp(0.0, 1.0);
    Material {
        albedo: dry.lerp(wet, w),
        roughness: lerp(0.82, 0.10, w),
        metallic: 0.0,
        specular: lerp(0.04, 0.09, w),
    }
}
