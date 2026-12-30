//! Falling snow, the cover it leaves and its shading through the public interface.

use rayon::ThreadPoolBuilder;
use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::Camera;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::material::LightingRig;
use symplect3d::math::portable::{cos, sin};
use symplect3d::math::{Aabb, Ray};
use symplect3d::qa::QaReport;
use symplect3d::render::{render_dual, RenderConfig, Scene};
use symplect3d::sdf::Hit;
use symplect3d::snow::{
    SnowCover, SnowFrame, SnowLayer, SnowPoint, SnowSurface, Snowfall, SnowfallConfig, Snowpack,
    Sparkle,
};
use symplect3d::subsurface::TranslucentPoint;

const EYE: Vec3 = Vec3::new(0.0, 1.6, 0.0);

fn near_and_middle() -> Snowfall {
    let layers = SnowLayer::depth_layers(EYE, Vec3::NEG_Z);
    Snowfall::new(SnowfallConfig::botan_yuki(7), &layers[..2]).unwrap()
}

/// A small box full of large flakes, so that many rays meet one.
fn dense() -> SnowFrame {
    let layer = SnowLayer {
        region: Aabb::new(Vec3::splat(-0.5), Vec3::splat(0.5)),
        count: 400,
        diameter: [0.03, 0.08],
    };
    let snowfall = Snowfall::new(SnowfallConfig::botan_yuki(11), &[layer]).unwrap();
    snowfall.frame(2.5).unwrap()
}

/// Points spread evenly over the unit cube.
fn spread(i: u32) -> Vec3 {
    let part = |ratio: f64| (f64::from(i) * ratio).fract() as f32;
    Vec3::new(
        part(0.819_172_513_4),
        part(0.671_043_606_7),
        part(0.549_700_477_9),
    )
}

/// Unit vectors spread evenly over the sphere, with the same bits on every platform because
/// a fixed checksum depends on them.
fn direction(i: u32) -> Vec3 {
    let p = spread(i);
    let y = 2.0 * p.x - 1.0;
    let angle = p.y * std::f32::consts::TAU;
    let r = (1.0 - y * y).max(0.0).sqrt();
    Vec3::new(r * cos(angle), y, r * sin(angle))
}

/// Rays from around the unit box through points inside it.
fn rays() -> impl Iterator<Item = Ray> {
    (0..3_000).map(|i| {
        let origin = direction(i) * 1.5;
        let inside = spread(i + 7_000) - Vec3::splat(0.5);
        Ray::new(origin, inside - origin)
    })
}

fn push(bytes: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        bytes.extend(value.to_bits().to_le_bytes());
    }
}

/// Every bit that a frame shows: flakes, their balls and what rays meet.
fn frame_bytes(frame: &SnowFrame) -> Vec<u8> {
    let mut bytes = Vec::new();
    for flake in frame.flakes() {
        push(&mut bytes, &flake.position.to_array());
        push(&mut bytes, &flake.velocity.to_array());
        push(&mut bytes, &[flake.diameter]);
        bytes.extend(flake.layer.to_le_bytes());
        for (center, radius) in frame.lobes(flake) {
            push(&mut bytes, &center.to_array());
            push(&mut bytes, &[radius]);
        }
    }
    for i in 0..2_000 {
        let toward = spread(i) - Vec3::new(0.5, 0.5, 0.0);
        let ray = Ray::new(EYE, Vec3::new(toward.x, toward.y, -1.0));
        if let Some(hit) = frame.hit(&ray, 20.0) {
            push(&mut bytes, &hit.normal.to_array());
            push(&mut bytes, &[hit.t, hit.curvature]);
            bytes.extend(hit.flake.to_le_bytes());
        }
    }
    bytes
}

/// A fixed checksum, so that every platform in the checks gives the same bits.
#[test]
fn the_flakes_have_the_same_bits_at_any_thread_count_and_everywhere() {
    for threads in [1, 2, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let bytes = pool.install(|| {
            let mut bytes = Vec::new();
            for time in [0.0, 12.345, 86_400.0] {
                bytes.extend(frame_bytes(&near_and_middle().frame(time).unwrap()));
            }
            let cover = near_and_middle().cover();
            push(&mut bytes, &cover.toward_sky.to_array());
            push(&mut bytes, &[cover.landing, cover.mass, cover.grain]);
            let snow = SnowSurface::new(&Snowpack::WET, Sparkle::default()).unwrap();
            for i in 0..2_000 {
                let (position, normal) = (spread(i) * 3.0, direction(i));
                let footprint = spread(i).x * 0.01;
                let point = SnowPoint {
                    position,
                    normal,
                    curvature: 20.0 * spread(i).y,
                    thickness: 0.02,
                    shadow: 1.0,
                    ao: 1.0,
                    footprint,
                };
                let color = snow.shade(&rig(), direction(i + 9), &point);
                assert!(color.is_finite(), "{i}");
                push(&mut bytes, &color.to_array());
                push(
                    &mut bytes,
                    &[
                        snow.sparkle.glint(position, direction(i + 5), footprint),
                        cover.mask(position, normal, 0.8, 300.0),
                        cover.depth(normal, 0.8, 300.0),
                    ],
                );
            }
            bytes
        });
        assert_eq!(
            crc32fast::hash(&bytes),
            0xfcab_8e15,
            "{threads} threads: {:#010x}",
            crc32fast::hash(&bytes)
        );
    }
}

#[test]
fn frames_do_not_depend_on_their_order_but_on_the_seed() {
    let snowfall = near_and_middle();
    let first = frame_bytes(&snowfall.frame(3.0).unwrap());
    snowfall.frame(900.0).unwrap();
    snowfall.frame(-4.0).unwrap();
    assert!(first == frame_bytes(&snowfall.frame(3.0).unwrap()));
    // The upper half of the seed counts too.
    for seed in [8, 7 + (1 << 32)] {
        let layers = SnowLayer::depth_layers(EYE, Vec3::NEG_Z);
        let other = Snowfall::new(SnowfallConfig::botan_yuki(seed), &layers[..2]).unwrap();
        assert!(first != frame_bytes(&other.frame(3.0).unwrap()));
    }
}

#[test]
fn flakes_move_with_their_velocity_and_stay_in_their_box() {
    let layers = SnowLayer::depth_layers(EYE, Vec3::NEG_Z);
    let snowfall = near_and_middle();
    const STEP: f64 = 0.01;
    let mut checked = 0;
    for time in [0.0, 7.3, -31.0, 4_000.0] {
        let [before, now, after] =
            [time - STEP, time, time + STEP].map(|t| snowfall.frame(t).unwrap());
        for (i, flake) in now.flakes().iter().enumerate() {
            let layer = &layers[flake.layer as usize];
            let Aabb { min, max } = layer.region;
            assert!(flake.position.cmpge(min).all() && flake.position.cmple(max).all());
            assert!((layer.diameter[0]..=layer.diameter[1]).contains(&flake.diameter));

            let moved = after.flakes()[i].position - before.flakes()[i].position;
            // Some came back at the top or at the other side in between.
            if moved.length() < 0.5 {
                let found = moved / (2.0 * STEP as f32);
                assert!(
                    (found - flake.velocity).length() < 5e-3,
                    "{found} {}",
                    flake.velocity
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 4 * 5_160 * 9 / 10, "{checked}");
}

#[test]
fn drag_carries_the_weight_of_a_flake() {
    let config = SnowfallConfig::botan_yuki(7);
    let frame = near_and_middle().frame(1.0).unwrap();
    // Drag on an area against the mass over it.
    let load = |speed: f32| 0.5 * 1.29 * 1.3 * speed * speed / 9.81;
    let loads: Vec<_> = frame.flakes().iter().map(|f| load(-f.velocity.y)).collect();
    let (low, high) = loads
        .iter()
        .fold((f32::MAX, 0.0_f32), |(a, b), &l| (a.min(l), b.max(l)));
    assert!((low - config.load[0]).abs() < 1e-3, "{low}");
    assert!((high - config.load[1]).abs() < 1e-3, "{high}");
}

#[test]
fn the_near_layer_has_few_large_flakes_and_the_far_one_many_small_ones() {
    for forward in [Vec3::new(3.0, -9.0, 4.0), Vec3::Y, Vec3::ZERO] {
        let layers = SnowLayer::depth_layers(EYE, forward);
        for pair in layers.windows(2) {
            assert!(pair[0].count < pair[1].count);
            assert!(pair[0].diameter[1] > pair[1].diameter[1]);
        }
        assert!(Snowfall::new(SnowfallConfig::botan_yuki(1), &layers).is_ok());
    }
    let near = SnowLayer::depth_layers(EYE, Vec3::new(3.0, -9.0, 4.0))[0].region;
    let ahead = (near.min + near.max) * 0.5 - EYE;
    assert!((ahead - Vec3::new(1.2, 0.0, 1.6)).length() < 1e-5);
}

/// Distance to the nearest ball by trying them all, in f64.
#[allow(clippy::disallowed_methods)]
fn nearest(frame: &SnowFrame, ray: &Ray) -> Option<(f64, usize)> {
    let mut best: Option<(f64, usize)> = None;
    for (i, flake) in frame.flakes().iter().enumerate() {
        for (center, radius) in frame.lobes(flake) {
            let to = (center - ray.origin).as_dvec3();
            let dir = ray.dir.as_dvec3().normalize();
            let along = to.dot(dir);
            let gap = (to - dir * along).length_squared();
            let half = f64::from(radius).powi(2) - gap;
            if half > 0.0 {
                let t = along - half.sqrt();
                if t > 0.0 && best.is_none_or(|(b, _)| t < b) {
                    best = Some((t, i));
                }
            }
        }
    }
    best
}

#[test]
fn rays_meet_the_nearest_ball_of_all_flakes() {
    let frame = dense();
    let (mut met, mut missed) = (0, 0);
    for ray in rays() {
        let expected = nearest(&frame, &ray);
        let hit = frame.hit(&ray, 10.0);
        assert_eq!(frame.blocks(&ray, 10.0), hit.is_some());
        let (Some(hit), Some((t, flake))) = (hit, expected) else {
            // Rounding decides about a ray that only grazes a ball.
            missed += u32::from(hit.is_none() && expected.is_none());
            continue;
        };
        if (f64::from(hit.t) - t).abs() > 1e-4 {
            continue;
        }
        met += 1;
        assert_eq!(hit.flake as usize, flake);
        // The normal and the curvature belong to a ball that has the point on its surface.
        let point = ray.at(hit.t);
        let on_ball = frame.lobes(&frame.flakes()[flake]).iter().any(|&(c, r)| {
            (point - c - hit.normal * r).length() < 2e-5 && (hit.curvature * r - 1.0).abs() < 1e-5
        });
        assert!(on_ball && hit.normal.dot(ray.dir) <= 1e-3);
        assert!(frame.hit(&ray, hit.t * 0.999).is_none());
        assert!(!frame.blocks(&ray, hit.t * 0.999));
    }
    assert!(met > 500 && missed > 500, "{met} {missed}");
    assert!(met + missed >= 2_997, "{met} {missed}");
}

#[test]
fn a_flake_is_a_connected_cluster_in_its_ball() {
    let frame = dense();
    for flake in frame.flakes() {
        let balls = frame.lobes(flake);
        let radius = 0.5 * flake.diameter;
        let reach = balls
            .iter()
            .map(|&(c, r)| (c - flake.position).length() + r)
            .fold(0.0, f32::max);
        assert!((reach / radius - 1.0).abs() < 1e-4, "{reach} {radius}");

        let mut joined = vec![0];
        let mut next = 0;
        while let Some(&i) = joined.get(next) {
            let (c, r) = balls[i];
            for (j, &(other, s)) in balls.iter().enumerate() {
                if !joined.contains(&j) && (other - c).length() < r + s {
                    joined.push(j);
                }
            }
            next += 1;
        }
        assert_eq!(joined.len(), balls.len());
    }
}

/// Counts what falls through the floor of a box and compares it with the cover.
#[test]
fn the_cover_gets_the_flakes_that_reach_the_ground() {
    let layers = [
        SnowLayer {
            region: Aabb::new(Vec3::ZERO, Vec3::new(4.0, 2.0, 3.0)),
            count: 3_000,
            diameter: [0.01, 0.03],
        },
        SnowLayer {
            region: Aabb::new(Vec3::splat(-1.0), Vec3::new(3.0, 5.0, 2.0)),
            count: 2_000,
            diameter: [0.005, 0.02],
        },
    ];
    let snowfall = Snowfall::new(SnowfallConfig::botan_yuki(3), &layers).unwrap();
    const STEP: f64 = 0.25;
    const STEPS: u32 = 240;
    let (mut area, mut mass, mut size, mut landed) = (0.0, 0.0, 0.0, 0.0);
    let mut before = snowfall.frame(0.0).unwrap();
    for step in 1..=STEPS {
        let now = snowfall.frame(f64::from(step) * STEP).unwrap();
        for (old, new) in before.flakes().iter().zip(now.flakes()) {
            if new.position.y > old.position.y {
                let box_ =
                    layers[new.layer as usize].region.max - layers[new.layer as usize].region.min;
                let ground = f64::from(box_.x * box_.z);
                let d = f64::from(new.diameter);
                let shown = std::f64::consts::PI * 0.25 * d * d / ground;
                let speed = f64::from(new.velocity.y);
                area += shown;
                mass += shown * 0.5 * 1.29 * 1.3 * speed * speed / 9.81;
                size += d / ground;
                landed += 1.0 / ground;
            }
        }
        before = now;
    }
    let seconds = STEP * f64::from(STEPS);
    let cover = snowfall.cover();
    for (found, expected) in [
        (f64::from(cover.landing), area / seconds),
        (f64::from(cover.mass), mass / seconds),
        (f64::from(cover.grain), size / landed),
    ] {
        assert!((found / expected - 1.0).abs() < 0.02, "{found} {expected}");
    }
}

fn cover() -> SnowCover {
    near_and_middle().cover()
}

#[test]
#[allow(clippy::disallowed_methods)]
fn snow_settles_on_what_faces_up() {
    let cover = SnowCover {
        toward_sky: Vec3::Y,
        ..cover()
    };
    // Random landing leaves exp(-a) free, and the depth is the mass over the density.
    for seconds in [1.0, 60.0, 600.0] {
        let free = (-f64::from(cover.landing) * f64::from(seconds)).exp();
        let found = f64::from(cover.covered(Vec3::Y, 1.0, seconds));
        assert!((found - (1.0 - free)).abs() < 1e-5, "{found} {free}");
        let depth = cover.depth(Vec3::Y, 1.0, seconds);
        assert!((depth / (cover.mass * seconds / cover.density) - 1.0).abs() < 1e-6);
    }
    // Without wind, the snow on a slope that holds all of it is as thick as on level ground
    // when measured vertically. The depth is measured along the normal, so it is less.
    for normal in [Vec3::new(0.6, 0.8, 0.0), Vec3::new(0.0, 0.96, -0.28)] {
        let level = cover.depth(Vec3::Y, 1.0, 600.0);
        let slope = cover.depth(normal, 1.0, 600.0);
        assert!((slope / normal.y / level - 1.0).abs() < 1e-6, "{normal}");
    }
    // From a level leaf to a wall and to the underside.
    let tilted = |degrees: f32| {
        let (s, c) = degrees.to_radians().sin_cos();
        let normal = Vec3::new(s, c, 0.0);
        let p = Vec3::new(0.3, 1.0, 0.2);
        [
            cover.covered(normal, 1.0, 300.0),
            cover.depth(normal, 1.0, 300.0),
            cover.mask(p, normal, 1.0, 1e9),
        ]
    };
    let mut last = tilted(0.0);
    assert_eq!(last[2], 1.0);
    for degrees in 1..=180 {
        let now = tilted(degrees as f32);
        assert!(now[0] <= last[0] && now[1] <= last[1], "{degrees}");
        if degrees >= 75 {
            assert_eq!(now, [0.0; 3], "{degrees}");
        }
        last = now;
    }
    // In a storm, a slope that leans away from the snow stays free.
    let storm = SnowCover {
        toward_sky: Vec3::new(0.95, 0.31, 0.0).normalize(),
        ..cover
    };
    let lee = Vec3::new(-0.6, 0.8, 0.0);
    assert_eq!(storm.covered(lee, 1.0, 1e4), 0.0);
    assert!(storm.covered(-lee * Vec3::new(1.0, -1.0, 1.0), 1.0, 1e4) > 0.9);
    // Wind brings more to the side that it blows on.
    let windy = self::cover();
    let against = Vec3::new(windy.toward_sky.x, 1.5, windy.toward_sky.z).normalize();
    let behind = against * Vec3::new(-1.0, 1.0, -1.0);
    assert!(windy.covered(against, 1.0, 100.0) > windy.covered(behind, 1.0, 100.0));
}

#[test]
fn the_mask_grows_in_clumps_to_the_covered_share() {
    let cover = cover();
    let points: Vec<_> = (0..20_000)
        .map(|i| spread(i) * Vec3::new(2.0, (i % 2) as f32, 2.0))
        .collect();
    let mut last = vec![0.0; points.len()];
    for seconds in [0.0, 20.0, 100.0, 300.0, 900.0, 4_000.0] {
        let share = cover.covered(Vec3::Y, 1.0, seconds);
        let mask: Vec<_> = points
            .iter()
            .map(|&p| cover.mask(p, Vec3::Y, 1.0, seconds))
            .collect();
        assert!(mask.iter().zip(&last).all(|(new, old)| new >= old));
        assert!(mask.iter().all(|m| (0.0..=1.0).contains(m)));
        let mean = mask.iter().sum::<f32>() / mask.len() as f32;
        assert!((mean - share).abs() < 0.055, "{seconds} s: {mean} {share}");
        if (0.3..0.7).contains(&share) {
            // Snow lies or it does not. Few points are in between.
            let soft = mask.iter().filter(|m| (0.05..0.95).contains(*m)).count();
            assert!(soft < mask.len() / 2, "{soft}");
        }
        last = mask;
    }
    assert!(last.iter().all(|&m| m > 0.99));
}

#[test]
fn odd_input_leaves_a_surface_free_or_covers_it() {
    let cover = cover();
    let p = Vec3::new(0.1, 0.0, 0.4);
    let all = |exposure: f32, seconds: f32| {
        [
            cover.covered(Vec3::Y, exposure, seconds),
            cover.mask(p, Vec3::Y, exposure, seconds),
            cover.depth(Vec3::Y, exposure, seconds),
        ]
    };
    for (exposure, seconds) in [
        (0.0, 60.0),
        (0.0, f32::INFINITY),
        (-1.0, 60.0),
        (f32::NAN, 60.0),
        (1.0, 0.0),
        (1.0, -5.0),
        (1.0, f32::NAN),
    ] {
        assert_eq!(all(exposure, seconds), [0.0; 3], "{exposure} {seconds}");
    }
    assert_eq!(all(1.0, f32::INFINITY)[..2], [1.0; 2]);
    assert_eq!(all(9.0, 60.0), all(1.0, 60.0));
    let empty = Snowfall::new(
        SnowfallConfig::botan_yuki(1),
        &[SnowLayer {
            count: 0,
            ..SnowLayer::depth_layers(EYE, Vec3::X)[0]
        }],
    )
    .unwrap();
    assert_eq!(empty.cover().covered(Vec3::Y, 1.0, 1e6), 0.0);
    let frame = empty.frame(1.0).unwrap();
    assert!(frame.flakes().is_empty() && frame.hit(&Ray::new(EYE, Vec3::X), 100.0).is_none());
}

#[test]
fn settings_outside_their_range_are_rejected() {
    let good = SnowfallConfig::botan_yuki(1);
    let layer = SnowLayer::depth_layers(EYE, Vec3::X)[0];
    let nan = f32::NAN;
    for config in [
        SnowfallConfig {
            wind: Vec2::new(nan, 0.0),
            ..good
        },
        SnowfallConfig {
            wind: Vec2::new(0.0, 51.0),
            ..good
        },
        SnowfallConfig { eddy: -0.1, ..good },
        SnowfallConfig { eddy: nan, ..good },
        SnowfallConfig {
            flutter: 10.1,
            ..good
        },
        SnowfallConfig {
            load: [0.0, 0.1],
            ..good
        },
        SnowfallConfig {
            load: [0.3, 0.2],
            ..good
        },
        SnowfallConfig {
            load: [0.1, nan],
            ..good
        },
    ] {
        let error = Snowfall::new(config, &[layer]).unwrap_err();
        assert!(error.contains("settings"), "{config:?}: {error}");
    }
    assert!(Snowfall::new(good, &[]).unwrap_err().contains("one layer"));
    let region = |min: Vec3, max: Vec3| SnowLayer {
        region: Aabb { min, max },
        ..layer
    };
    let sized = |diameter| SnowLayer { diameter, ..layer };
    for bad in [
        region(Vec3::ONE, Vec3::ZERO),
        region(Vec3::ZERO, Vec3::new(1.0, 0.0, 1.0)),
        region(Vec3::new(nan, 0.0, 0.0), Vec3::ONE),
        region(Vec3::new(0.0, nan, 0.0), Vec3::ONE),
        region(Vec3::ZERO, Vec3::new(1.0, 1.0, f32::INFINITY)),
        region(Vec3::splat(-2e5), Vec3::ONE),
        sized([0.0, 0.01]),
        sized([0.02, 0.01]),
        sized([0.01, 0.3]),
        sized([nan, 0.01]),
        sized([0.01, nan]),
    ] {
        let error = Snowfall::new(good, &[layer, bad]).unwrap_err();
        assert!(error.contains("finite boxes"), "{bad:?}: {error}");
    }
    let crowd = SnowLayer {
        count: 1 << 22,
        ..layer
    };
    assert!(Snowfall::new(good, &[layer, crowd])
        .unwrap_err()
        .contains("2^22"));
    let snowfall = Snowfall::new(good, &[layer]).unwrap();
    for time in [f64::NAN, f64::INFINITY, -1.1e7] {
        let error = snowfall.frame(time).unwrap_err();
        assert!(error.contains("time"), "{time}: {error}");
    }
    for time in [-1e7, 1e7] {
        assert!(snowfall.frame(time).is_ok(), "{time}");
    }
    for pack in [
        Snowpack {
            density: 5.0,
            ..Snowpack::WET
        },
        Snowpack {
            grain_radius: 0.0,
            ..Snowpack::WET
        },
        Snowpack {
            water: 0.3,
            ..Snowpack::WET
        },
        Snowpack {
            density: f64::NAN,
            ..Snowpack::WET
        },
    ] {
        assert!(pack.subsurface().is_err(), "{pack:?}");
        assert!(SnowSurface::new(&pack, Sparkle::default()).is_err());
    }
    // Each value alone is allowed, but ice and water share one volume.
    let filled = |density: f64, water: f64| {
        let pack = Snowpack {
            density,
            water,
            ..Snowpack::WET
        };
        pack.subsurface().map(|_| ())
    };
    for (density, water) in [(900.0, 0.2), (900.0, 0.02), (735.0, 0.2)] {
        let error = filled(density, water).unwrap_err();
        assert!(error.contains("volume"), "{density} {water}: {error}");
    }
    for (density, water) in [(900.0, 0.0), (900.0, 0.018), (733.0, 0.2)] {
        assert_eq!(filled(density, water), Ok(()), "{density} {water}");
    }
}

#[test]
fn snow_is_white_and_coarse_grains_make_it_bluer() {
    let albedo = |pack: Snowpack| pack.subsurface().unwrap().albedo();
    let mut last = Vec3::ONE;
    for grain_radius in [5e-5, 2e-4, 8e-4, 3e-3] {
        let now = albedo(Snowpack {
            grain_radius,
            ..Snowpack::FRESH
        });
        assert!(now.cmplt(last).all(), "{now}");
        assert!(now.z > now.y && now.y > now.x);
        last = now;
    }
    let (wet, fresh) = (albedo(Snowpack::WET), albedo(Snowpack::FRESH));
    assert!(fresh.x > 0.9 && wet.x > 0.8 && wet.cmplt(fresh).all());
    // Water in the pores absorbs as well.
    let soaked = albedo(Snowpack {
        water: 0.15,
        ..Snowpack::WET
    });
    assert!(soaked.x < wet.x);
}

#[test]
#[allow(clippy::disallowed_methods)]
fn glints_keep_the_mean_light_at_any_distance() {
    let sparkle = Sparkle::default();
    let half = Vec3::new(0.2, 0.9, -0.3).normalize();
    let glints = |footprint: f32| -> Vec<f32> {
        (0..400_000)
            .map(|i| sparkle.glint(spread(i) * 2.0, half, footprint))
            .collect()
    };
    let mut frequent = 0;
    for footprint in [0.0, 1e-3, 3e-3, 6e-3] {
        let values = glints(footprint);
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
        assert!((mean - 1.0).abs() < 0.1, "{footprint}: {mean}");
        assert!(values.iter().all(|&v| v >= 0.0));
        let lit = values.iter().filter(|&&v| v > 0.0).count();
        assert!(lit >= frequent, "{footprint}: {lit}");
        frequent = lit;
    }
    // Close up, few crystals shine, and far brighter than the mean.
    let near = glints(0.0);
    let lit = near.iter().filter(|&&v| v > 0.0).count() as f64 / near.len() as f64;
    let share = 1.0 - f64::from(sparkle.spread).cos();
    assert!((lit / share - 1.0).abs() < 0.1, "{lit} {share}");
    assert!(near.iter().fold(0.0, |a: f32, &b| a.max(b)) > 100.0);
    // Far away there is nothing left to flicker.
    assert!(glints(1.0).iter().all(|&v| v == 1.0));
}

#[test]
fn glints_change_smoothly_with_the_distance() {
    let sparkle = Sparkle::default();
    let half = Vec3::Y;
    for i in 0..20_000 {
        let p = spread(i);
        // At the sizes where one grid takes over from another.
        for size in [1e-3_f32, 2e-3, 4e-3, 8e-3, 16e-3] {
            let [below, above] = [0.9999, 1.0001].map(|f| sparkle.glint(p, half, size * f));
            assert!((below - above).abs() < 0.2, "{size}: {below} {above}");
        }
    }
    // Values outside their range count as the nearest valid ones.
    for (odd, valid) in [
        (
            Sparkle {
                spread: -1.0,
                ..sparkle
            },
            Sparkle {
                spread: 1e-3,
                ..sparkle
            },
        ),
        (
            Sparkle {
                spread: 9.0,
                ..sparkle
            },
            Sparkle {
                spread: 1.0,
                ..sparkle
            },
        ),
    ] {
        for i in 0..500 {
            assert_eq!(
                odd.glint(spread(i), half, 0.0),
                valid.glint(spread(i), half, 0.0)
            );
        }
    }
    let nan = sparkle.glint(Vec3::ONE, half, f32::NAN);
    assert_eq!(nan, sparkle.glint(Vec3::ONE, half, 0.0));
}

fn rig() -> LightingRig {
    LightingRig {
        sun_dir: Vec3::new(-0.4, 0.6, 0.5).normalize(),
        sun_color: Vec3::new(3.0, 2.8, 2.5),
        sky_zenith: Vec3::new(0.3, 0.4, 0.6),
        sky_horizon: Vec3::new(0.6, 0.65, 0.7),
        ground_bounce: Vec3::splat(0.3),
        fog_density: 0.0,
    }
}

#[test]
fn glints_need_the_sun_and_average_to_the_plain_highlight() {
    let snow = SnowSurface::new(&Snowpack::WET, Sparkle::default()).unwrap();
    let view = Vec3::new(0.3, 0.5, -0.6).normalize();
    let color = |snow: &SnowSurface, i: u32, footprint: f32, shadow: f32| {
        let point = SnowPoint {
            position: spread(i) * 2.0,
            normal: Vec3::Y,
            curvature: 0.0,
            thickness: f32::INFINITY,
            shadow,
            ao: 1.0,
            footprint,
        };
        snow.shade(&rig(), view, &point)
    };
    const POINTS: u32 = 200_000;
    let mean = |footprint: f32| {
        (0..POINTS)
            .map(|i| color(&snow, i, footprint, 1.0).as_dvec3())
            .sum::<symplect3d::glam::DVec3>()
            / f64::from(POINTS)
    };
    // From afar only the smooth surface is left, bit for bit.
    let smooth = snow.body().shade(
        &rig(),
        view,
        &TranslucentPoint {
            normal: Vec3::Y,
            curvature: 0.0,
            thickness: f32::INFINITY,
            roughness: 1.0,
            specular: 0.018,
            shadow: 1.0,
            ao: 1.0,
        },
    );
    assert_eq!(color(&snow, 0, 1.0, 1.0), smooth);
    let plain = smooth.as_dvec3();
    let close = mean(0.0);
    // The highlight is a small part of the light, so 0.2 % of the whole is a strict bound.
    assert!(
        (close - plain).abs().max_element() < 2e-3,
        "{close} {plain}"
    );
    let brightest = (0..POINTS)
        .map(|i| color(&snow, i, 0.0, 1.0).x)
        .fold(0.0, f32::max);
    assert!(brightest > 1.5 * plain.x as f32, "{brightest}");
    // In shadow every point looks the same.
    let shaded = color(&snow, 0, 0.0, 0.0);
    assert!((1..2_000).all(|i| color(&snow, i, 0.0, 0.0) == shaded));
}

/// A garden wall, the ground and a leaf in falling snow.
struct Garden {
    frame: SnowFrame,
    cover: SnowCover,
    snow: SnowSurface,
    bare: SnowSurface,
}

impl Garden {
    fn at(time: f64) -> Self {
        let layers = SnowLayer::depth_layers(EYE, Vec3::NEG_Z);
        let snowfall = Snowfall::new(SnowfallConfig::botan_yuki(5), &layers[..2]).unwrap();
        let soil = Snowpack {
            density: 700.0,
            grain_radius: 1e-2,
            water: 0.2,
        };
        Self {
            frame: snowfall.frame(time).unwrap(),
            cover: snowfall.cover(),
            snow: SnowSurface::new(&Snowpack::WET, Sparkle::default()).unwrap(),
            bare: SnowSurface::new(&soil, Sparkle::default()).unwrap(),
        }
    }
}

impl Scene for Garden {
    fn name(&self) -> &'static str {
        "garden"
    }
    fn description(&self) -> &'static str {
        "Falling snow over a ground and a ball"
    }
    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(EYE, Vec3::new(0.0, 0.9, -4.0), Vec3::Y, 45.0)
    }
    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut add = |t: f32, normal: Vec3, surface_id: u16| {
            if t > 0.0 && best.as_ref().is_none_or(|b| t < b.t) {
                best = Some(Hit {
                    t,
                    position: ray.at(t),
                    normal,
                    surface_id,
                });
            }
        };
        if ray.dir.y < 0.0 {
            add(-ray.origin.y / ray.dir.y, Vec3::Y, 1);
        }
        let to = Vec3::new(0.0, 0.7, -4.0) - ray.origin;
        let along = to.dot(ray.dir);
        let half = 0.49 - (to.length_squared() - along * along);
        if half > 0.0 {
            let t = along - half.sqrt();
            add(t, (ray.dir * t - to) / 0.7, 2);
        }
        if let Some(flake) = self.frame.hit(ray, best.as_ref().map_or(60.0, |b| b.t)) {
            best = Some(Hit {
                t: flake.t,
                position: ray.at(flake.t),
                normal: flake.normal,
                surface_id: 3,
            });
        }
        best
    }
    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> Vec3 {
        let Some(hit) = hit else {
            return rig().sky_horizon;
        };
        let to_sun = Ray::new(hit.position + hit.normal * 1e-3, rig().sun_dir);
        let point = SnowPoint {
            position: hit.position,
            normal: hit.normal,
            curvature: 0.0,
            thickness: f32::INFINITY,
            shadow: f32::from(!self.frame.blocks(&to_sun, 20.0)),
            ao: 1.0,
            footprint: hit.t * 2e-3,
        };
        let white = self.snow.shade(&rig(), -ray.dir, &point);
        if hit.surface_id == 3 {
            return white;
        }
        let bare = self.bare.shade(&rig(), -ray.dir, &point);
        let mask = self.cover.mask(hit.position, hit.normal, 1.0, 200.0 + time);
        bare.lerp(white, mask)
    }
    fn shade_clay(&self, _: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        hit.map_or(0.9, |h| 0.4 + 0.3 * h.normal.y)
    }
}

#[test]
fn a_scene_with_snow_has_one_geometry_and_the_same_bits_on_any_threads() {
    let cfg = RenderConfig {
        width: 240,
        height: 135,
        frame: 0,
        fps: 30,
        samples: 2,
    };
    let render = |threads: usize| {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| render_dual(&Garden::at(4.0), &CpuRayonBackend, cfg))
    };
    let one = render(1);
    let qa = QaReport::evaluate("garden", 0, &one);
    assert!(qa.pass, "{}", qa.to_json());
    assert_eq!(qa.geometry_parity_mismatch_px, 0);
    assert_eq!(qa.clay_max_chroma_diff, 0);
    for surface in [1, 2, 3] {
        let seen = one.geometry.iter().filter(|g| g.surface_id == surface);
        assert!(seen.count() > 20, "{surface}");
    }
    for threads in [2, 4] {
        let other = render(threads);
        assert!(one.beauty.rgb == other.beauty.rgb && one.clay.rgb == other.clay.rgb);
        assert_eq!(one.geometry_hash, other.geometry_hash);
    }
    // The flakes of the next frame are elsewhere.
    let next = render_dual(&Garden::at(4.0 + 1.0 / 30.0), &CpuRayonBackend, cfg);
    assert_ne!(one.geometry_hash, next.geometry_hash);
}
