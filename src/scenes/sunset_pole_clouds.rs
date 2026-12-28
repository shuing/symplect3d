//! Built-in Scene 1: sunset_pole_clouds
//!
//! Weathered Japanese concrete utility pole with galvanized crossarms, ceramic insulators,
//! cylindrical transformer, and wind-swaying power lines
//! silhouetted against dramatic advected sunset cumulus clouds.

use std::cell::RefCell;

use glam::{Vec2, Vec3, Vec3Swizzles, Vec4};

use crate::camera::{Camera, OrbitTrajectory};
use crate::field::{CloudField, CloudMemo, WindField};
use crate::material::{weathered_concrete, weathered_steel, LightingRig, Material};
use crate::math::portable::{exp, sin};
use crate::math::{lerp, max, min, smoothstep, Aabb, Ray};
use crate::render::{RenderConfig, Scene, SceneFrame};
use crate::sdf::{
    sd_box, sd_capsule, sd_cylinder_y, sd_tapered_cylinder_y, sd_torus_y, soft_shadow,
    sphere_trace, CapsuleBatch, Hit, SdfSample,
};

const SURF_POLE: u16 = 1;
const SURF_STEEL: u16 = 2;
const SURF_INSULATOR: u16 = 3;
const SURF_TRANSFORMER: u16 = 4;
const SURF_WIRE: u16 = 5;
const SPAN: f32 = 13.8;
const END_DROP: f32 = 1.10;
const ANCHOR_RISE: f32 = 0.18;
const ANCHOR_Z: f32 = 0.14;
const MID_DROP: f32 = 0.62;
const WIRE_X: f32 = 0.95;
const WIRE_RADIUS: f32 = 0.011;
const WIRE_ANCHORS: [(f32, f32); 4] = [
    (-WIRE_X, 7.85),
    (WIRE_X, 7.85),
    (-WIRE_X, 8.95),
    (WIRE_X, 8.95),
];

/// Bottom radius, top radius and height.
const POLE: [f32; 3] = [0.18, 0.115, 10.2];
const FAR_POLE: [f32; 3] = [0.16, 0.11, 8.6];
const ARM_HEIGHTS: [f32; 2] = [8.95, 7.85];

// Center and half-extents of boxes around groups of shapes. Those of the arms are
// relative to the height of the arm.
const ARM_BOX: [Vec3; 2] = [Vec3::new(0.0, -0.199, 0.115), Vec3::new(1.15, 0.40, 0.094)];
const FAR_ARM_BOX: [Vec3; 2] = [Vec3::new(0.0, -0.0925, 0.0), Vec3::new(1.10, 0.1125, 0.055)];
const TRANSFORMER_BOX: [Vec3; 2] = [Vec3::new(-0.31, 6.57, 0.02), Vec3::new(0.31, 0.44, 0.26)];

/// Largest wire sway in meters, at the upper limit of the gust envelope.
const MAX_SWAY: f32 = 0.09 * 2.5;
// Allow 1 mm for roundoff in distance and projection calculations at this scale.
const BOUND_MARGIN: f32 = 0.001;

const TRACE_END: f32 = 40.0;
const TRACE_EPSILON: f32 = 1.2e-3;
/// No ray can hit a shape from farther away than this. The hit tolerance of
/// [sphere_trace] is largest at the end of the ray.
const REACH: f32 = TRACE_EPSILON * (1.0 + 0.015 * TRACE_END) + BOUND_MARGIN;

/// Distance to a centered box in the maximum norm. It never exceeds the signed
/// distance to a shape inside the box, whether `p` lies inside or outside.
#[inline]
fn box_bound(p: Vec3, half: Vec3) -> f32 {
    (p.abs() - half).max_element() - BOUND_MARGIN
}

// All four pin cores and skirts fit within 8 cm of the row axis in Y and Z.
#[inline]
fn pin_row_bound(row: Vec3) -> f32 {
    max(row.y.abs(), row.z.abs()) - (0.08 + BOUND_MARGIN)
}

#[inline]
fn pin_row_distance(row: Vec3) -> f32 {
    let mut dist = f32::INFINITY;
    for ix in [-0.95f32, -0.38, 0.38, 0.95] {
        let ip = Vec3::new(row.x - ix, row.y, row.z);
        let core = sd_cylinder_y(ip, 0.042, 0.08);
        let skirt = sd_torus_y(ip - Vec3::Y * 0.02, 0.052, 0.016);
        dist = min(dist, min(core, skirt));
    }
    dist
}

/// X and Y offset of a wire from its crossarm at depth `z`, constant past the ends.
#[inline]
fn wire_offset(z: f32, sway: f32) -> Vec2 {
    const MID: f32 = 0.5 * SPAN;
    let forward = z > ANCHOR_Z;
    let mid_x = if forward { sway } else { sway * -0.85 };
    if z.abs() < MID {
        let end = if forward { MID } else { -MID };
        let s = (z - ANCHOR_Z) / (end - ANCHOR_Z);
        Vec2::new(mid_x * s, ANCHOR_RISE - (ANCHOR_RISE + MID_DROP) * s)
    } else {
        let s = ((z.abs() - MID) / MID).min(1.0);
        Vec2::new(mid_x * (1.0 - s), -MID_DROP - (END_DROP - MID_DROP) * s)
    }
}

/// Along z a wire moves at most 0.119 m in Y and 0.034 m in X per meter. Its distance
/// is therefore at least the gap at the same depth over sqrt(1 + 0.119^2 + 0.034^2).
#[inline]
fn wire_bounds(p: Vec3, sway: f32) -> [f32; 4] {
    // A stronger sway is steeper. An invalid one must reach the exact distance.
    if sway.is_nan() || sway.abs() > MAX_SWAY {
        return [f32::NEG_INFINITY; 4];
    }
    let offset = wire_offset(p.z, sway);
    WIRE_ANCHORS.map(|(ix, arm_y)| {
        let gap = Vec2::new(p.x - ix, p.y - arm_y) - offset;
        gap.length() * 0.99 - (WIRE_RADIUS + BOUND_MARGIN)
    })
}

#[inline]
fn wire(ix: f32, arm_y: f32, sway: f32) -> CapsuleBatch {
    CapsuleBatch::new(wire_segments(ix, arm_y, sway), WIRE_RADIUS)
}

/// The axis of one wire.
#[inline]
fn wire_segments(ix: f32, arm_y: f32, sway: f32) -> [(Vec3, Vec3); 4] {
    let anchor = Vec3::new(ix, arm_y + ANCHOR_RISE, ANCHOR_Z);
    let far_pos = Vec3::new(ix, arm_y - END_DROP, SPAN);
    let far_neg = Vec3::new(ix, arm_y - END_DROP, -SPAN);
    let mid_pos = Vec3::new(ix + sway, arm_y - MID_DROP, SPAN * 0.5);
    let mid_neg = Vec3::new(ix - sway * 0.85, arm_y - MID_DROP, -SPAN * 0.5);

    [
        (anchor, mid_pos),
        (mid_pos, far_pos),
        (anchor, mid_neg),
        (mid_neg, far_neg),
    ]
}

/// Where the point of a wire at `p` is once the sway has changed from `from` to `to`: it
/// keeps its place along its segment and its offset from the axis. The offset would turn
/// with the segment, by less than 0.1 mm at this radius, which this ignores.
fn swayed(p: Vec3, from: f32, to: f32) -> Vec3 {
    let mut nearest = (f32::INFINITY, Vec3::ZERO);
    for (ix, arm_y) in WIRE_ANCHORS {
        let segments = wire_segments(ix, arm_y, from)
            .into_iter()
            .zip(wire_segments(ix, arm_y, to));
        for ((a, b), (next_a, next_b)) in segments {
            let along = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            let axis = a.lerp(b, along);
            let distance = p.distance_squared(axis);
            if distance < nearest.0 {
                nearest = (distance, next_a.lerp(next_b, along) - axis);
            }
        }
    }
    p + nearest.1
}

/// The part of a ray inside the scene bounds.
struct Sightline {
    origin: Vec3,
    dir: Vec3,
    inverse: Vec3,
    near: f32,
    far: f32,
}

/// Four boxes widened by [REACH], to test a ray against all of them together.
struct BoxBatch {
    center: [Vec4; 3],
    half: [Vec4; 3],
}

impl BoxBatch {
    fn new(boxes: [[Vec3; 2]; 4]) -> Self {
        let pack = |v: [Vec3; 4]| [0, 1, 2].map(|i| Vec4::from_array(v.map(|v| v[i])));
        Self {
            center: pack(boxes.map(|[center, _]| center)),
            half: pack(boxes.map(|[_, half]| half + Vec3::splat(REACH))),
        }
    }

    /// Whether the ray enters any of the boxes.
    #[inline]
    fn crossed(&self, ray: &Sightline) -> bool {
        let (mut enter, mut leave) = (Vec4::splat(ray.near), Vec4::splat(ray.far));
        for i in 0..3 {
            let middle = (self.center[i] - ray.origin[i]) * ray.inverse[i];
            let extent = self.half[i] * ray.inverse[i].abs();
            enter = enter.max(middle - extent);
            leave = leave.min(middle + extent);
        }
        enter.cmple(leave).any()
    }
}

/// A straight part of the wires between two depths, where their X and Y offset from
/// the crossarm is `offset + slope * z`. The round tips past the last depth lie inside
/// the boxes of the far arms.
struct WireCourse {
    ends: [f32; 2],
    offset: Vec2,
    slope: Vec2,
}

impl WireCourse {
    fn new(ends: [f32; 2], sway: f32) -> Self {
        let [a, b] = ends.map(|z| wire_offset(z, sway));
        let slope = (b - a) / (ends[1] - ends[0]);
        Self {
            ends,
            offset: a - slope * ends[0],
            slope,
        }
    }

    /// Whether the ray comes within reach of a wire. See [wire_bounds] for the factor.
    #[inline]
    fn crossed(&self, ray: &Sightline) -> bool {
        const LIMIT: f32 = (WIRE_RADIUS + REACH) / 0.99;
        let [a, b] = self.ends.map(|z| (z - ray.origin.z) * ray.inverse.z);
        let (enter, leave) = (a.min(b).max(ray.near), a.max(b).min(ray.far));
        if enter > leave {
            return false;
        }
        // At the same depth, the gap between ray and wire is linear in t.
        let gap = ray.origin.xy() - self.offset - self.slope * ray.origin.z;
        let step = ray.dir.xy() - self.slope * ray.dir.z;
        let x = gap.x - Vec4::from_array(WIRE_ANCHORS.map(|(x, _)| x));
        let y = gap.y - Vec4::from_array(WIRE_ANCHORS.map(|(_, y)| y));
        let t = ((x * step.x + y * step.y) / -step.length_squared())
            .clamp(Vec4::splat(enter), Vec4::splat(leave));
        let (x, y) = (x + t * step.x, y + t * step.y);
        !(x * x + y * y).cmpgt(Vec4::splat(LIMIT * LIMIT)).all()
    }
}

struct PoleGeometry {
    sway: f32,
    wires: [CapsuleBatch; 4],
    courses: [WireCourse; 4],
}

/// Weathered utility pole + wind-driven sunset volumetric clouds.
pub struct SunsetPoleCloudsScene {
    pub wind: WindField,
    pub clouds: CloudField,
    pub lighting: LightingRig,
    pub orbit: OrbitTrajectory,
    bounds: Aabb,
    boxes: [BoxBatch; 3],
}

struct PoleFrame<'a> {
    scene: &'a SunsetPoleCloudsScene,
    time_sec: f32,
    geometry: PoleGeometry,
}

impl Default for SunsetPoleCloudsScene {
    fn default() -> Self {
        Self::new()
    }
}

impl SunsetPoleCloudsScene {
    pub fn new() -> Self {
        let sun_dir = Vec3::new(-0.78, 0.20, 0.59).normalize();
        Self {
            wind: WindField {
                base_velocity: Vec3::new(9.5, 0.0, 2.5),
                gust_amplitude: 3.5,
                gust_frequency_hz: 0.28,
                turbulence_scale: 0.08,
            },
            clouds: CloudField {
                base_altitude: 22.0,
                top_altitude: 58.0,
                coverage: 0.62,
                density_scale: 0.32,
            },
            lighting: LightingRig {
                sun_dir,
                sun_color: Vec3::new(4.2, 1.65, 0.62),
                sky_zenith: Vec3::new(0.06, 0.13, 0.34),
                sky_horizon: Vec3::new(1.15, 0.44, 0.18),
                ground_bounce: Vec3::new(0.14, 0.10, 0.09),
                fog_density: 0.0025,
            },
            orbit: OrbitTrajectory {
                target: Vec3::new(0.0, 7.6, 0.0),
                radius: 6.4,
                height: -1.7,
                start_angle_deg: -68.0,
                angular_speed_deg_per_sec: 7.3,
                vfov_deg: 44.0,
            },
            bounds: Aabb::new(Vec3::new(-9.0, 0.0, -14.0), Vec3::new(9.0, 11.4, 14.0)),
            boxes: Self::boxes(),
        }
    }

    /// Boxes around every shape except the wires.
    fn boxes() -> [BoxBatch; 3] {
        let arm = |[center, half]: [Vec3; 2], y, z| [center + Vec3::new(0.0, y, z), half];
        let far_arm = |y, z| arm(FAR_ARM_BOX, y - END_DROP, z);
        let [high, low] = ARM_HEIGHTS;
        let upright = |radius, foot, height, z| {
            let half = Vec3::new(radius, 0.5 * height, radius);
            [Vec3::new(0.0, foot + half.y, z), half]
        };
        let far_pole = |z| upright(FAR_POLE[0], 0.0, FAR_POLE[2], z);
        // The near pole in thirds, each as wide as its lower end.
        let [bottom, top, height] = POLE;
        let third = |i: f32| {
            let height = height / 3.0;
            upright(lerp(bottom, top, i / 3.0), i * height, height, 0.0)
        };
        [
            [TRANSFORMER_BOX, third(0.0), third(1.0), third(2.0)],
            [
                arm(ARM_BOX, high, 0.0),
                arm(ARM_BOX, low, 0.0),
                far_pole(SPAN),
                far_pole(-SPAN),
            ],
            [
                far_arm(high, SPAN),
                far_arm(high, -SPAN),
                far_arm(low, SPAN),
                far_arm(low, -SPAN),
            ],
        ]
        .map(BoxBatch::new)
    }

    fn frame(&self, time_sec: f32) -> PoleFrame<'_> {
        PoleFrame {
            scene: self,
            time_sec,
            geometry: PoleGeometry::new(self.wire_sway(time_sec)),
        }
    }

    fn wire_sway(&self, time_sec: f32) -> f32 {
        sin(time_sec * 2.1) * 0.09 * self.wind.gust_envelope(time_sec)
    }
}

impl PoleGeometry {
    fn new(sway: f32) -> Self {
        Self {
            sway,
            wires: WIRE_ANCHORS.map(|(ix, y)| wire(ix, y, sway)),
            courses: [
                [-SPAN, -0.5 * SPAN],
                [-0.5 * SPAN, ANCHOR_Z],
                [ANCHOR_Z, 0.5 * SPAN],
                [0.5 * SPAN, SPAN],
            ]
            .map(|ends| WireCourse::new(ends, sway)),
        }
    }

    fn eval_sdf(&self, p: Vec3) -> SdfSample {
        // Tapered concrete pole (y = 0..10.2 m)
        let [bottom, top, height] = POLE;
        let mut res = SdfSample::new(sd_tapered_cylinder_y(p, bottom, top, height), SURF_POLE);

        // The two far ends of each span also need a support when visible in the orbit.
        let remote = Vec3::new(p.x, p.y, p.z.abs() - SPAN);
        let [bottom, top, height] = FAR_POLE;
        res = res.union(SdfSample::new(
            sd_tapered_cylinder_y(remote, bottom, top, height),
            SURF_POLE,
        ));

        // Each group fits in one box, so most steps skip all of its shapes.
        for arm_y in ARM_HEIGHTS {
            // Steel bar and two insulators on the far poles
            let end_arm = remote - Vec3::Y * (arm_y - END_DROP);
            let [center, half] = FAR_ARM_BOX;
            res = res.union_bounded(box_bound(end_arm - center, half), || {
                let bar = sd_box(end_arm + Vec3::Y * 0.16, Vec3::new(1.10, 0.045, 0.05));
                let pin = sd_cylinder_y(
                    Vec3::new(end_arm.x.abs() - 0.95, end_arm.y + 0.06, end_arm.z),
                    0.055,
                    0.08,
                );
                SdfSample::new(bar, SURF_STEEL).union(SdfSample::new(pin, SURF_INSULATOR))
            });

            // Steel crossarm, diagonal struts and ceramic pin insulators
            let [center, half] = ARM_BOX;
            let arm_bound = box_bound(p - (center + Vec3::Y * arm_y), half);
            res = res.union_bounded(arm_bound, || {
                let d_arm = sd_box(
                    p - Vec3::new(0.0, arm_y, 0.14),
                    Vec3::new(1.15, 0.045, 0.045),
                );
                let b_l = sd_capsule(
                    p,
                    Vec3::new(-0.62, arm_y - 0.02, 0.14),
                    Vec3::new(-0.08, arm_y - 0.58, 0.04),
                    0.018,
                );
                let b_r = sd_capsule(
                    p,
                    Vec3::new(0.62, arm_y - 0.02, 0.14),
                    Vec3::new(0.08, arm_y - 0.58, 0.04),
                    0.018,
                );
                let row = p - Vec3::new(0.0, arm_y + 0.12, 0.14);
                SdfSample::new(min(d_arm, min(b_l, b_r)), SURF_STEEL)
                    .union_bounded(pin_row_bound(row), || {
                        SdfSample::new(pin_row_distance(row), SURF_INSULATOR)
                    })
            });
        }

        // Cylindrical pole-mounted transformer with mounting bracket
        let [center, half] = TRANSFORMER_BOX;
        res = res.union_bounded(box_bound(p - center, half), || {
            let tp = p - Vec3::new(-0.36, 6.55, 0.02);
            let body = sd_cylinder_y(tp, 0.24, 0.42);
            let cap = sd_cylinder_y(tp - Vec3::new(0.0, 0.43, 0.0), 0.26, 0.03);
            let bracket = sd_box(
                p - Vec3::new(-0.16, 6.55, 0.02),
                Vec3::new(0.16, 0.08, 0.08),
            );
            SdfSample::new(min(body, cap), SURF_TRANSFORMER)
                .union(SdfSample::new(bracket, SURF_STEEL))
        });

        for (wire, bound) in self.wires.iter().zip(wire_bounds(p, self.sway)) {
            res = res.union_bounded(bound, || SdfSample::new(wire.distance(p), SURF_WIRE));
        }

        res
    }
}

impl SunsetPoleCloudsScene {
    fn shade_sky(&self, ray: &Ray, time_sec: f32) -> (Vec3, f32) {
        let sky = self.lighting.sample_sky(ray.dir);
        let (cloud_col, trans) = self.march_clouds(ray, time_sec);
        let base_bg = lerp(0.16, 0.34, smoothstep(-0.1, 0.65, ray.dir.y));
        (sky * trans + cloud_col, lerp(0.62, base_bg, trans))
    }

    /// Lightweight volumetric cumulus ray-march for sunset sky backdrop.
    fn march_clouds(&self, ray: &Ray, time_sec: f32) -> (Vec3, f32) {
        if ray.dir.y <= 0.02 {
            return (Vec3::ZERO, 1.0);
        }
        let t_base = ((self.clouds.base_altitude - ray.origin.y) / ray.dir.y).max(2.0);
        let t_top = ((self.clouds.top_altitude - ray.origin.y) / ray.dir.y).min(240.0);
        if t_top <= t_base {
            return (Vec3::ZERO, 1.0);
        }

        const STEPS: usize = 14;
        const GROUPS: usize = STEPS.div_ceil(4);
        let dt = (t_top - t_base) / STEPS as f32;
        let mut trans = 1.0f32;
        let mut light_acc = Vec3::ZERO;
        let sun_dot = ray.dir.dot(self.lighting.sun_dir).clamp(-1.0, 1.0);
        let phase = lerp(0.55, 1.75, smoothstep(-0.3, 0.95, sun_dot));

        // At the same step, adjacent rays mostly sample the same lattice cells, both on the
        // ray and toward the sun. Corner values depend only on the cell, so each worker
        // can keep its memos across rays, frames and scenes.
        thread_local! {
            static CELLS: RefCell<[[CloudMemo; 2]; GROUPS]> =
                const { RefCell::new([const { [const { CloudMemo::new() }; 2] }; GROUPS]) };
        }
        CELLS.with_borrow_mut(|cells| {
            let density = |p, memo: &mut _| self.clouds.density_near(p, &self.wind, time_sec, memo);
            let point = |group: usize| {
                let i = (4 * group) as f32;
                let t = t_base + (Vec4::new(i, i + 1.0, i + 2.0, i + 3.0) + 0.5) * dt;
                [0, 1, 2].map(|axis| ray.origin[axis] + ray.dir[axis] * t)
            };
            // Four steps at a time. Computing all of them before the first branch on a density
            // is faster, although the march may end early.
            let mut on_ray = [[0.0; 4]; GROUPS];
            for (group, [memo, _]) in cells.iter_mut().enumerate() {
                on_ray[group] = density(point(group), memo).to_array();
            }
            let sunward = self.lighting.sun_dir * 4.5;
            'march: for (group, [_, memo]) in cells.iter_mut().enumerate() {
                let steps = STEPS - 4 * group;
                let mut toward_sun = None;
                for (lane, d) in on_ray[group].into_iter().enumerate().take(steps) {
                    if d > 0.002 {
                        let d_sun = toward_sun.get_or_insert_with(|| {
                            let p = point(group);
                            let p = [0, 1, 2].map(|axis| p[axis] + sunward[axis]);
                            density(p, memo).to_array()
                        })[lane];
                        let beer = exp(-d_sun * 2.4);
                        let warm_lit = self.lighting.sun_color * (0.55 * beer * phase);
                        let cool_shadow = Vec3::new(0.11, 0.16, 0.34) * (1.0 - beer * 0.6);
                        let attenuation = exp(-d * dt * 0.18);
                        let scatter = (warm_lit + cool_shadow) * (1.0 - attenuation);
                        light_acc += trans * scatter;
                        trans *= attenuation;
                        if trans < 0.04 {
                            break 'march;
                        }
                    }
                }
            }
        });
        (light_acc, trans)
    }
}

impl Scene for SunsetPoleCloudsScene {
    fn name(&self) -> &'static str {
        "sunset_pole_clouds"
    }

    fn description(&self) -> &'static str {
        "Weathered utility pole with wind-swaying wires and sunset volumetric clouds"
    }

    fn camera(&self, time_sec: f32) -> Camera {
        self.orbit.camera_at(time_sec)
    }

    fn prepare_frame(&self, cfg: RenderConfig) -> std::io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(self.frame(cfg.time_sec())))
    }

    fn trace_primary(&self, ray: &Ray, time_sec: f32) -> Option<Hit> {
        self.frame(time_sec).trace_primary(ray)
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> Vec3 {
        self.shade_pair(ray, hit, time_sec).0
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> f32 {
        self.shade_pair(ray, hit, time_sec).1
    }

    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> (Vec3, f32) {
        // A direct query for the sky needs no wire geometry.
        if hit.is_none() {
            return self.shade_sky(ray, time_sec);
        }
        self.frame(time_sec).shade_pair(ray, hit)
    }

    /// Only the wires move. Clouds are not surfaces and have no motion here.
    fn position_at(&self, hit: &Hit, from: f32, to: f32) -> Option<Vec3> {
        match hit.surface_id {
            SURF_POLE | SURF_STEEL | SURF_INSULATOR | SURF_TRANSFORMER => Some(hit.position),
            SURF_WIRE => Some(swayed(
                hit.position,
                self.wire_sway(from),
                self.wire_sway(to),
            )),
            _ => None,
        }
    }
}

impl PoleFrame<'_> {
    /// False only if the ray passes every shape at more than [REACH], so that
    /// [sphere_trace] could not hit. This settles most of the sky without a march.
    fn may_hit(&self, ray: &Ray, near: f32, far: f32) -> bool {
        // Far outside the scene roundoff could exceed the margin. Written so that an
        // invalid sway fails too.
        let valid = self.geometry.sway.abs() <= MAX_SWAY;
        if !valid || ray.origin.abs().max_element() > 64.0 {
            return true;
        }
        // Keep the inverse finite. This moves the ray by less than 1e-7 m.
        let least = Vec3::splat(1e-9);
        let dir = Vec3::select(ray.dir.abs().cmpgt(least), ray.dir, least);
        let line = Sightline {
            origin: ray.origin,
            dir,
            inverse: dir.recip(),
            near,
            far,
        };
        self.scene.boxes.iter().any(|b| b.crossed(&line))
            || self.geometry.courses.iter().any(|c| c.crossed(&line))
    }
}

impl SceneFrame for PoleFrame<'_> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        let (t_near, t_far) = self.scene.bounds.intersect(ray, 0.05, TRACE_END)?;
        if !self.may_hit(ray, t_near, t_far) {
            return None;
        }
        // A ray grazing a pole can take more than 120 short steps. Early exit keeps
        // the larger budget free for all other rays.
        sphere_trace(ray, t_near, t_far, 256, TRACE_EPSILON, |p| {
            self.geometry.eval_sdf(p)
        })
    }

    // The same shadow visibility and cloud transmittance drive both shaders.
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        let lighting = &self.scene.lighting;
        if let Some(h) = hit {
            let mat = match h.surface_id {
                SURF_POLE => weathered_concrete(h.position),
                SURF_STEEL => weathered_steel(h.position),
                SURF_INSULATOR => Material {
                    albedo: Vec3::new(0.76, 0.74, 0.69),
                    roughness: 0.22,
                    metallic: 0.0,
                    specular: 0.07,
                },
                SURF_TRANSFORMER => Material {
                    albedo: Vec3::new(0.32, 0.35, 0.37),
                    roughness: 0.56,
                    metallic: 0.25,
                    specular: 0.05,
                },
                _ => Material::matte(Vec3::new(0.08, 0.08, 0.09), 0.75),
            };
            let shadow = soft_shadow(
                h.position + h.normal * 0.015,
                lighting.sun_dir,
                0.03,
                5.0,
                10.0,
                20,
                |p| self.geometry.eval_sdf(p),
            );
            let col = lighting.shade_beauty(&mat, h.normal, -ray.dir, shadow, 1.0);
            let beauty = lighting.apply_aerial_perspective(col, ray.dir, h.t);
            let clay = lighting.shade_clay(h.normal, -ray.dir, shadow, 1.0);
            (beauty, clay)
        } else {
            self.scene.shade_sky(ray, self.time_sec)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::hash2;
    use crate::sdf::estimate_normal;

    // Every shape of v0.1.0 without bounds, as the reference for culling.
    fn unculled(p: Vec3, sway: f32) -> SdfSample {
        // Tapered concrete pole (y = 0..10.2 m)
        let mut res = SdfSample::new(sd_tapered_cylinder_y(p, 0.18, 0.115, 10.2), SURF_POLE);

        // The two far ends of each span also need a support when visible in the orbit.
        let remote = Vec3::new(p.x, p.y, p.z.abs() - SPAN);
        res = res.union(SdfSample::new(
            sd_tapered_cylinder_y(remote, 0.16, 0.11, 8.6),
            SURF_POLE,
        ));

        // Two steel crossarms + diagonal braces
        for arm_y in [8.95f32, 7.85f32] {
            let end_arm = remote - Vec3::Y * (arm_y - END_DROP);
            let bar = sd_box(end_arm + Vec3::Y * 0.16, Vec3::new(1.10, 0.045, 0.05));
            let pin = sd_cylinder_y(
                Vec3::new(end_arm.x.abs() - 0.95, end_arm.y + 0.06, end_arm.z),
                0.055,
                0.08,
            );
            res = res
                .union(SdfSample::new(bar, SURF_STEEL))
                .union(SdfSample::new(pin, SURF_INSULATOR));
            let d_arm = sd_box(
                p - Vec3::new(0.0, arm_y, 0.14),
                Vec3::new(1.15, 0.045, 0.045),
            );
            res = res.union(SdfSample::new(d_arm, SURF_STEEL));

            // Diagonal struts
            let b_l = sd_capsule(
                p,
                Vec3::new(-0.62, arm_y - 0.02, 0.14),
                Vec3::new(-0.08, arm_y - 0.58, 0.04),
                0.018,
            );
            let b_r = sd_capsule(
                p,
                Vec3::new(0.62, arm_y - 0.02, 0.14),
                Vec3::new(0.08, arm_y - 0.58, 0.04),
                0.018,
            );
            res = res.union(SdfSample::new(b_l.min(b_r), SURF_STEEL));

            // Ceramic pin insulators with ribbed skirts
            for ix in [-0.95f32, -0.38, 0.38, 0.95] {
                let ip = p - Vec3::new(ix, arm_y + 0.12, 0.14);
                let core = sd_cylinder_y(ip, 0.042, 0.08);
                let skirt = sd_torus_y(ip - Vec3::new(0.0, 0.02, 0.0), 0.052, 0.016);
                res = res.union(SdfSample::new(core.min(skirt), SURF_INSULATOR));
            }
        }

        // Cylindrical pole-mounted transformer with mounting bracket
        let tp = p - Vec3::new(-0.36, 6.55, 0.02);
        let body = sd_cylinder_y(tp, 0.24, 0.42);
        let cap = sd_cylinder_y(tp - Vec3::new(0.0, 0.43, 0.0), 0.26, 0.03);
        let bracket = sd_box(
            p - Vec3::new(-0.16, 6.55, 0.02),
            Vec3::new(0.16, 0.08, 0.08),
        );
        res = res.union(SdfSample::new(body.min(cap), SURF_TRANSFORMER));
        res = res.union(SdfSample::new(bracket, SURF_STEEL));

        // Piecewise linear wires attached to insulators
        for &(arm_y, ix) in &[
            (8.95f32, -0.95f32),
            (8.95, 0.95),
            (7.85, -0.95),
            (7.85, 0.95),
        ] {
            let anchor = Vec3::new(ix, arm_y + 0.18, 0.14);
            let far_pos = Vec3::new(ix, arm_y - END_DROP, SPAN);
            let far_neg = Vec3::new(ix, arm_y - END_DROP, -SPAN);
            let mid_pos = Vec3::new(ix + sway, arm_y - 0.62, SPAN * 0.5);
            let mid_neg = Vec3::new(ix - sway * 0.85, arm_y - 0.62, -SPAN * 0.5);

            let w1 = sd_capsule(p, anchor, mid_pos, 0.011);
            let w2 = sd_capsule(p, mid_pos, far_pos, 0.011);
            let w3 = sd_capsule(p, anchor, mid_neg, 0.011);
            let w4 = sd_capsule(p, mid_neg, far_neg, 0.011);
            res = res.union(SdfSample::new(w1.min(w2).min(w3).min(w4), SURF_WIRE));
        }

        res
    }

    #[test]
    fn points_of_a_wire_move_with_its_sway() {
        let (from, to) = (-0.07f32, 0.05);
        for (ix, arm_y) in WIRE_ANCHORS {
            for z in [-12.0, -6.9, -3.0, 2.0, 4.0, 6.9, 11.0] {
                let anchor = Vec3::new(ix, arm_y, 0.0);
                // A point beside the axis, by the formula of the culling bounds.
                let at = |sway| anchor + wire_offset(z, sway).extend(z);
                let beside = Vec3::new(0.6, 0.8, 0.0) * WIRE_RADIUS;
                let moved = swayed(at(from) + beside, from, to);
                let error = moved.distance(at(to) + beside);
                assert!(error < 2e-4, "{ix} {arm_y} {z}: {error}");
                // The point does move, so the check is not of a still wire.
                assert!(at(from).distance(at(to)) > 0.01);
            }
        }
    }

    // Centers and half-extents of the near arms, far arms, transformer and scene.
    const REGIONS: [(Vec3, Vec3); 6] = [
        (Vec3::new(0.0, 8.75, 0.115), Vec3::new(1.3, 0.6, 0.3)),
        (Vec3::new(0.0, 7.65, 0.115), Vec3::new(1.3, 0.6, 0.3)),
        (Vec3::new(0.0, 7.75, SPAN), Vec3::new(1.3, 0.3, 0.2)),
        (Vec3::new(0.0, 6.65, -SPAN), Vec3::new(1.3, 0.3, 0.2)),
        (Vec3::new(-0.31, 6.57, 0.02), Vec3::new(0.5, 0.6, 0.4)),
        (Vec3::new(0.0, 5.7, 0.0), Vec3::new(9.0, 5.7, 14.0)),
    ];

    #[test]
    fn culling_preserves_distance_bits_and_materials_around_every_shape() {
        let mut seen = [0; 6];
        let poses = [-MAX_SWAY, 0.0, MAX_SWAY].map(PoleGeometry::new);
        let mut check = |p: Vec3, pose: &PoleGeometry| {
            let sway = pose.sway;
            let expected = unculled(p, sway);
            let actual = pose.eval_sdf(p);
            assert_eq!(actual.surface_id, expected.surface_id, "{p}, sway {sway}");
            assert_eq!(
                actual.dist.to_bits(),
                expected.dist.to_bits(),
                "{p}, sway {sway}"
            );
            seen[usize::from(expected.surface_id)] += 1;
        };
        for (center, half) in REGIONS {
            for i in 0..12_000 {
                let u = Vec3::new(hash2(i, 0), hash2(i, 1), hash2(i, 2)) * 2.0 - Vec3::ONE;
                check(center + half * u, &poses[i as usize % poses.len()]);
            }
        }
        assert!(seen[1..].iter().all(|&n| n > 200), "{seen:?}");
    }

    #[test]
    fn pin_and_wire_bounds_never_exceed_exact_distances() {
        assert!(PoleGeometry::new(f32::NAN)
            .eval_sdf(Vec3::ZERO)
            .dist
            .is_nan());
        // Include the core caps, skirt, wire attachments, midpoints and far ends.
        for x in [-1.175, -0.95, -0.38, 0.0, 0.38, 0.95, 1.175] {
            for y in [-0.08, 0.0, 0.02, 0.08, 1.0] {
                for z in [0.0, 0.042, 0.052, 0.068, 4.0] {
                    let row = Vec3::new(x, y, z);
                    assert!(pin_row_bound(row) <= pin_row_distance(row), "{row}");
                }
            }
            for (i, (ix, arm_y)) in WIRE_ANCHORS.into_iter().enumerate() {
                for y in [
                    0.0,
                    arm_y - END_DROP,
                    arm_y - 0.62,
                    arm_y + ANCHOR_RISE,
                    11.4,
                ] {
                    for z in [-SPAN, -0.5 * SPAN, 0.14, 0.5 * SPAN, SPAN] {
                        let p = Vec3::new(x, y, z);
                        for sway in [-0.225, 0.0, 0.225] {
                            let bound = wire_bounds(p, sway)[i];
                            assert!(bound <= wire(ix, arm_y, sway).distance(p), "{p} at {sway}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wire_bound_is_conservative_and_tight_throughout_the_scene() {
        for i in 0..60_000 {
            let u = Vec3::new(hash2(i, 0), hash2(i, 1), hash2(i, 2)) * 2.0 - Vec3::ONE;
            // Half of the points lie close to one wire.
            let p = if i % 2 == 0 {
                Vec3::new(9.0, 5.7, 14.0) * u + Vec3::Y * 5.7
            } else {
                Vec3::new(0.3, 0.8, 14.0) * u + Vec3::new(0.95, 8.4, 0.0)
            };
            let sway = MAX_SWAY * (2.0 * hash2(i, 3) - 1.0);
            let exact = wire(0.95, 8.95, sway).distance(p);
            let bound = wire_bounds(p, sway)[3];
            assert!(bound <= exact, "{p} at {sway}: {bound} exceeds {exact}");
            // A loose bound would only cost time. Depths past the ends may be loose.
            if p.z.abs() < SPAN {
                assert!(exact - bound < 0.02 * exact + 0.002, "{p} at {sway}");
            }
        }
        let mut scene = SunsetPoleCloudsScene::new();
        let up = Ray::new(Vec3::new(5.0, 1.0, 5.0), Vec3::Y);
        let mut frame = scene.frame(0.0);
        assert!(!frame.may_hit(&up, 0.05, 10.0));
        for sway in [MAX_SWAY * 1.01, f32::INFINITY, f32::NAN] {
            assert_eq!(wire_bounds(Vec3::ZERO, sway), [f32::NEG_INFINITY; 4]);
            frame.geometry = PoleGeometry::new(sway);
            assert!(frame.may_hit(&up, 0.05, 10.0), "sway {sway}");
        }
        // The scene itself never exceeds the limit.
        scene.wind.gust_amplitude = 1e6;
        assert!((0..900).all(|i| scene.wire_sway(i as f32 / 30.0).abs() <= MAX_SWAY));
    }

    #[test]
    fn grazing_rays_leave_no_holes() {
        let scene = SunsetPoleCloudsScene::new();
        // A 96-step budget ran out on these rays although their neighbours hit.
        for (frame, x, y) in [(0, 189, 255), (30, 153, 252), (570, 434, 254)] {
            let time = frame as f32 / 30.0;
            let ray = scene.camera(time).ray(x, y, 640, 360, (0.5, 0.5));
            assert!(
                scene.trace_primary(&ray, time).is_some(),
                "hole in frame {frame} at {x},{y}"
            );
        }

        // The march hits anything this close. No ray through such a point may be ruled
        // out, whether it runs along the surface or along an axis.
        let tolerance = TRACE_EPSILON * (1.0 + 0.015 * TRACE_END);
        let mut grazed = [0; 6];
        for (i, (center, half)) in (0..24_000).zip(REGIONS.into_iter().cycle()) {
            let r = |k| 2.0 * hash2(i, k) - 1.0;
            let mut frame = scene.frame(0.0);
            frame.geometry = PoleGeometry::new(MAX_SWAY * r(0));
            let sdf = |p| frame.geometry.eval_sdf(p);
            let mut p = center + half * Vec3::new(r(1), r(2), r(3));
            let mut normal = Vec3::Y;
            for _ in 0..6 {
                normal = estimate_normal(p, 1e-4, &sdf);
                p -= normal * (sdf(p).dist - 0.95 * tolerance);
            }
            let dir = match i % 7 {
                0 => Vec3::AXES[i as usize % 3] * r(4).signum(),
                _ => normal.cross(Vec3::new(r(4), r(5), r(6))).normalize(),
            };
            let t = 20.0 * hash2(i, 7);
            let ray = Ray::new(p - dir * t, dir);
            let sample = sdf(ray.at(t));
            match scene.bounds.intersect(&ray, 0.05, TRACE_END) {
                Some((near, far)) if near <= t && t <= far && sample.dist < tolerance => {
                    assert!(frame.may_hit(&ray, near, far), "{ray:?} grazes {sample:?}");
                    grazed[usize::from(sample.surface_id)] += 1;
                }
                _ => {}
            }
        }
        assert!(grazed[1..].iter().all(|&n| n > 200), "{grazed:?}");

        // Rays that are ruled out never hit. They include most of the sky.
        for time in [0.0, 5.0, 14.0] {
            let (camera, frame) = (scene.camera(time), scene.frame(time));
            let sdf = |p| frame.geometry.eval_sdf(p);
            let (mut inside, mut skipped) = (0, 0);
            for i in 0..96 * 54 {
                let ray = camera.ray(i % 96, i / 96, 96, 54, (0.5, 0.5));
                let Some((near, far)) = scene.bounds.intersect(&ray, 0.05, TRACE_END) else {
                    continue;
                };
                inside += 1;
                if !frame.may_hit(&ray, near, far) {
                    skipped += 1;
                    let hit = sphere_trace(&ray, near, far, 256, TRACE_EPSILON, sdf);
                    assert!(hit.is_none(), "{ray:?} at {time} s");
                }
            }
            assert!(skipped * 5 > inside * 4, "{skipped} of {inside}");
        }
    }

    #[test]
    fn grouped_cloud_steps_match_a_march_of_single_steps() {
        let mut scene = SunsetPoleCloudsScene::new();
        let march = |scene: &SunsetPoleCloudsScene, ray: &Ray, time: f32| {
            let (clouds, lighting) = (&scene.clouds, &scene.lighting);
            let density = |p| clouds.density(p, &scene.wind, time);
            let reach = |altitude: f32| (altitude - ray.origin.y) / ray.dir.y;
            let start = reach(clouds.base_altitude).max(2.0);
            let end = reach(clouds.top_altitude).min(240.0);
            let (mut light, mut trans) = (Vec3::ZERO, 1.0);
            if ray.dir.y <= 0.02 || end <= start {
                return (light, trans);
            }
            let dt = (end - start) / 14.0;
            let sun_dot = ray.dir.dot(lighting.sun_dir).clamp(-1.0, 1.0);
            let phase = lerp(0.55, 1.75, smoothstep(-0.3, 0.95, sun_dot));
            for i in 0..14 {
                let p = ray.at(start + (i as f32 + 0.5) * dt);
                let d = density(p);
                if d > 0.002 && trans >= 0.04 {
                    let beer = exp(-density(p + lighting.sun_dir * 4.5) * 2.4);
                    let lit = lighting.sun_color * (0.55 * beer * phase);
                    let shadow = Vec3::new(0.11, 0.16, 0.34) * (1.0 - beer * 0.6);
                    let attenuation = exp(-d * dt * 0.18);
                    light += trans * ((lit + shadow) * (1.0 - attenuation));
                    trans *= attenuation;
                }
            }
            (light, trans)
        };
        let bits = |(light, trans): (Vec3, f32)| light.extend(trans).to_array().map(f32::to_bits);
        let (mut hazy, mut opaque) = (0, 0);
        // Only the last clouds are thick enough to end a march early.
        for (time, density_scale) in [(0.0, 0.32), (14.0, 0.32), (5.0, 4.0)] {
            scene.clouds.density_scale = density_scale;
            let camera = scene.camera(time);
            for i in 0..64 * 36 {
                let ray = camera.ray(i % 64, i / 64, 64, 36, (0.5, 0.5));
                let clouds = scene.march_clouds(&ray, time);
                let expected = march(&scene, &ray, time);
                assert_eq!(bits(clouds), bits(expected), "{ray:?} at {time} s");
                hazy += usize::from(clouds.1 < 1.0);
                opaque += usize::from(clouds.1 < 0.04);
            }
        }
        assert!(hazy > 1000 && opaque > 200, "{hazy} hazy, {opaque} opaque");
    }

    #[test]
    fn all_wire_ends_contact_insulators_even_in_high_wind() {
        for sway in [-0.2, 0.2] {
            let geometry = PoleGeometry::new(sway);
            for y in [7.85, 8.95] {
                for x in [-0.95, 0.95] {
                    for z in [-SPAN, SPAN] {
                        let end = Vec3::new(x, y - END_DROP, z);
                        let sample = geometry.eval_sdf(end);
                        assert!(sample.dist < 0.0);
                        assert_eq!(sample.surface_id, SURF_INSULATOR);
                    }
                    let start = Vec3::new(x, y + 0.18, 0.14);
                    assert_eq!(geometry.eval_sdf(start).surface_id, SURF_INSULATOR);
                }
            }
        }
    }
}
