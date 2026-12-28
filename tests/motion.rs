use std::io::ErrorKind;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::Camera;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::Ray;
use symplect3d::motion::{try_render_motion, MotionField, Visibility};
use symplect3d::render::{try_render_dual, Region, RenderConfig, Scene};
use symplect3d::scenes::BuiltinScene;
use symplect3d::sdf::Hit;

#[path = "../examples/moving_shapes.rs"]
#[allow(dead_code)]
mod moving_shapes;

use moving_shapes::{prediction_errors, MovingShapes, FLYING_BALL, STILL};

fn config(width: u32, height: u32) -> RenderConfig {
    RenderConfig {
        width,
        height,
        frame: 0,
        fps: 30,
        samples: 1,
    }
}

fn motion_of<S: Scene>(scene: &S, cfg: RenderConfig) -> MotionField {
    try_render_motion(scene, &CpuRayonBackend::new(), cfg, None).unwrap()
}

fn shapes(height: u32) -> MovingShapes {
    MovingShapes {
        height,
        slide_px: 0.0,
    }
}

#[test]
fn predicted_positions_are_within_a_fifth_of_a_millimetre() {
    let cfg = config(320, 180);
    let scene = shapes(cfg.height);
    let motion = motion_of(&scene, cfg);
    let errors = prediction_errors(&scene, cfg, &motion);
    // Most of the picture is visible, and both a moving shape and still ones are measured.
    assert!(errors.len() > 320 * 180 / 2);
    for id in STILL.into_iter().chain([FLYING_BALL]) {
        let own: Vec<f32> = errors.iter().filter(|e| e.0 == id).map(|e| e.1).collect();
        assert!(own.len() > 100, "surface {id}");
        let close = own.iter().filter(|&&e| e <= 0.0002).count();
        assert!(
            close * 100 >= own.len() * 99,
            "surface {id}: {close}/{}",
            own.len()
        );
    }
}

/// Mean difference of one surface after bringing `next` back along the motion, over the
/// pixels whose neighbourhood shows that surface and stays visible.
fn residual(motion: &MotionField, now: &[u8], next: &[u8], id: u16) -> f64 {
    let (w, h) = (motion.width as usize, motion.height as usize);
    let (mut sum, mut count) = (0.0, 0);
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let inner = (y - 1..=y + 1).all(|v| {
                (x - 1..=x + 1).all(|u| {
                    let i = v * w + u;
                    motion.surface_id[i] == id && motion.visibility[i] == Visibility::Visible
                })
            });
            if !inner {
                continue;
            }
            let at = Vec2::new(x as f32, y as f32) + motion.flow[y * w + x];
            if at.min_element() < 0.0 || at.x > (w - 1) as f32 || at.y > (h - 1) as f32 {
                continue;
            }
            let (left, top) = (at.x.floor(), at.y.floor());
            let (fx, fy) = (at.x - left, at.y - top);
            let (left, top) = (left as usize, top as usize);
            let (right, bottom) = ((left + 1).min(w - 1), (top + 1).min(h - 1));
            for c in 0..3 {
                let p = |u: usize, v: usize| f32::from(next[(v * w + u) * 3 + c]);
                let upper = p(left, top) * (1.0 - fx) + p(right, top) * fx;
                let lower = p(left, bottom) * (1.0 - fx) + p(right, bottom) * fx;
                let value = upper * (1.0 - fy) + lower * fy;
                sum += f64::from((value - f32::from(now[(y * w + x) * 3 + c])).abs());
                count += 1;
            }
        }
    }
    assert!(count > 300, "surface {id}");
    sum / f64::from(count)
}

#[test]
fn a_pattern_sliding_three_pixels_at_least_doubles_the_difference() {
    let cfg = RenderConfig {
        samples: 4,
        ..config(320, 180)
    };
    let next = RenderConfig { frame: 1, ..cfg };
    let scene = shapes(cfg.height);
    let slid = MovingShapes {
        slide_px: 3.0,
        ..scene
    };
    let backend = CpuRayonBackend::new();
    let now = try_render_dual(&scene, &backend, cfg).unwrap().beauty;
    let correct = try_render_dual(&scene, &backend, next).unwrap().beauty;
    let wrong = try_render_dual(&slid, &backend, next).unwrap().beauty;
    let motion = motion_of(&scene, cfg);
    for id in STILL {
        let before = residual(&motion, &now.rgb, &correct.rgb, id);
        let after = residual(&motion, &now.rgb, &wrong.rgb, id);
        assert!(after >= 2.0 * before, "surface {id}: {before} then {after}");
    }
}

fn bits(field: &MotionField) -> Vec<(u32, u32, Visibility, u16)> {
    (0..field.flow.len())
        .map(|i| {
            let flow = field.flow[i];
            (
                flow.x.to_bits(),
                flow.y.to_bits(),
                field.visibility[i],
                field.surface_id[i],
            )
        })
        .collect()
}

#[test]
fn motion_does_not_depend_on_the_thread_count() {
    let cfg = config(160, 90);
    let with = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| bits(&motion_of(&shapes(cfg.height), cfg)))
    };
    assert_eq!(with(1), with(3));
}

#[test]
fn a_region_is_a_crop_of_the_frame() {
    let cfg = config(160, 90);
    let scene = shapes(cfg.height);
    let region = Region {
        x: 30,
        y: 20,
        width: 100,
        height: 50,
    };
    let full = bits(&motion_of(&scene, cfg));
    let part = try_render_motion(&scene, &CpuRayonBackend::new(), cfg, Some(region)).unwrap();
    assert_eq!((part.width, part.height), (100, 50));
    let expected: Vec<_> = (20..70)
        .flat_map(|y| full[y * 160 + 30..y * 160 + 130].to_vec())
        .collect();
    assert_eq!(bits(&part), expected);
}

/// Seen at 64x48 with a vertical field of view of 90 degrees, a wall 4 m away and a plate
/// 2 m away that moves 12 pixels to the right. Both have surface ID 1, so only the distance
/// tells them apart. Rows 0..8 are sky, 8..16 cannot tell their motion, 16..24 go behind the
/// camera, and the surface of rows 40..48 changes its ID.
struct Plate;

const DEPTHS: [f32; 2] = [2.0, 4.0];

impl Plate {
    /// Column and row of a ray, continuous, pixel centres at halves.
    fn screen(&self, ray: &Ray) -> Vec2 {
        let camera = self.camera(0.0);
        let ahead = ray.dir.dot(camera.forward);
        Vec2::new(
            32.0 + 24.0 * ray.dir.dot(camera.right) / ahead,
            24.0 - 24.0 * ray.dir.dot(camera.up) / ahead,
        )
    }
}

impl Scene for Plate {
    fn name(&self) -> &'static str {
        "plate"
    }

    fn description(&self) -> &'static str {
        "A plate before a wall"
    }

    fn camera(&self, _time: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 90.0)
    }

    fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
        let at = self.screen(ray);
        let moved = if time > 0.0 { 12.0 } else { 0.0 };
        let plate = at.y >= 24.0 && at.y < 40.0 && at.x >= 40.0 + moved && at.x < 56.0 + moved;
        let depth = DEPTHS[usize::from(!plate)];
        let surface_id = match at.y {
            y if y < 8.0 => return None,
            y if y < 16.0 => 3,
            y if y < 24.0 => 4,
            y if y >= 40.0 && time > 0.0 => 5,
            _ => 1,
        };
        let t = depth / ray.dir.dot(self.camera(time).forward);
        Some(Hit {
            t,
            position: ray.at(t),
            normal: Vec3::NEG_Z,
            surface_id,
        })
    }

    fn shade_beauty(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> Vec3 {
        Vec3::ZERO
    }

    fn shade_clay(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> f32 {
        0.0
    }

    fn position_at(&self, hit: &Hit, from: f32, _to: f32) -> Option<Vec3> {
        let camera = self.camera(from);
        match hit.surface_id {
            3 => None,
            4 => Some(-camera.forward),
            // 12 pixels at 2 m are 1 m.
            _ if hit.position.dot(camera.forward) < 3.0 => Some(hit.position + camera.right),
            _ => Some(hit.position),
        }
    }
}

#[test]
fn visibility_and_flow_follow_the_geometry() {
    let motion = motion_of(&Plate, config(64, 48));
    let unknown = Vec2::splat(1e10);
    for y in 0..48 {
        for x in 0..64 {
            let plate = (24..40).contains(&y) && (40..56).contains(&x);
            let covered = (24..40).contains(&y) && (56..64).contains(&x);
            let (id, visibility, flow) = match y {
                0..=7 => (0, Visibility::Unknown, unknown),
                8..=15 => (3, Visibility::Unknown, unknown),
                16..=23 => (4, Visibility::Outside, unknown),
                40.. => (1, Visibility::Hidden, Vec2::ZERO),
                _ if plate && x < 52 => (1, Visibility::Visible, Vec2::new(12.0, 0.0)),
                _ if plate => (1, Visibility::Outside, Vec2::new(12.0, 0.0)),
                _ if covered => (1, Visibility::Hidden, Vec2::ZERO),
                _ => (1, Visibility::Visible, Vec2::ZERO),
            };
            let i = y * 64 + x;
            let found = (motion.surface_id[i], motion.visibility[i]);
            assert_eq!(found, (id, visibility), "pixel {x},{y}");
            let error = (motion.flow[i] - flow).abs().max_element();
            assert!(error < 1e-3, "pixel {x},{y}: {}", motion.flow[i]);
        }
    }
}

#[test]
fn files_hold_the_values_of_the_field() {
    let motion = motion_of(&Plate, config(64, 48));
    let dir = std::env::temp_dir().join(format!("symplect3d-motion-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (flo, mask, ids) = (dir.join("a.flo"), dir.join("mask.png"), dir.join("ids.png"));
    motion.save_flo(&flo).unwrap();
    motion.save_visibility_png(&mask).unwrap();
    motion.save_surface_id_png(&ids).unwrap();

    let mut expected = b"PIEH".to_vec();
    expected.extend([64, 0, 0, 0, 48, 0, 0, 0]);
    for flow in &motion.flow {
        expected.extend(flow.x.to_le_bytes());
        expected.extend(flow.y.to_le_bytes());
    }
    assert_eq!(std::fs::read(&flo).unwrap(), expected);
    let read = |path| {
        let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut reader = png::Decoder::new(file).read_info().unwrap();
        let mut bytes = vec![0; reader.output_buffer_size()];
        reader.next_frame(&mut bytes).unwrap();
        bytes
    };
    let values: Vec<u8> = motion.visibility.iter().map(|&v| v as u8).collect();
    assert_eq!(read(&mask), values);
    assert!([0, 64, 128, 255].iter().all(|v| values.contains(v)));
    let values: Vec<u8> = motion
        .surface_id
        .iter()
        .flat_map(|id| id.to_be_bytes())
        .collect();
    assert_eq!(read(&ids), values);

    let mut broken = motion.clone();
    broken.width += 1;
    assert_eq!(
        broken.save_flo(&flo).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// [Plate] with a broken position.
struct Broken;

impl Scene for Broken {
    fn name(&self) -> &'static str {
        "broken"
    }

    fn description(&self) -> &'static str {
        "Not a number"
    }

    fn camera(&self, time: f32) -> Camera {
        Plate.camera(time)
    }

    fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
        Plate.trace_primary(ray, time)
    }

    fn shade_beauty(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> Vec3 {
        Vec3::ZERO
    }

    fn shade_clay(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> f32 {
        0.0
    }

    fn position_at(&self, _hit: &Hit, _from: f32, _to: f32) -> Option<Vec3> {
        Some(Vec3::NAN)
    }
}

#[test]
fn invalid_input_is_an_error() {
    let backend = CpuRayonBackend::new();
    let kind = |cfg, region| {
        try_render_motion(&Plate, &backend, cfg, region)
            .unwrap_err()
            .kind()
    };
    let cfg = config(64, 48);
    for bad in [
        RenderConfig { width: 0, ..cfg },
        RenderConfig {
            frame: u32::MAX,
            ..cfg
        },
    ] {
        assert_eq!(kind(bad, None), ErrorKind::InvalidInput);
    }
    let outside = Region {
        x: 60,
        y: 0,
        width: 8,
        height: 8,
    };
    assert_eq!(kind(cfg, Some(outside)), ErrorKind::InvalidInput);
    let error = try_render_motion(&Broken, &backend, cfg, None).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    // A scene without positions leaves every motion unknown.
    struct Unaware;
    impl Scene for Unaware {
        fn name(&self) -> &'static str {
            "unaware"
        }
        fn description(&self) -> &'static str {
            "No positions"
        }
        fn camera(&self, time: f32) -> Camera {
            Plate.camera(time)
        }
        fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
            Plate.trace_primary(ray, time)
        }
        fn shade_beauty(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> Vec3 {
            Vec3::ZERO
        }
        fn shade_clay(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> f32 {
            0.0
        }
    }
    let motion = motion_of(&Unaware, cfg);
    assert!(motion.visibility.iter().all(|&v| v == Visibility::Unknown));
}

/// Built-in surfaces with fixed points stay where they are, except the swaying wires, and
/// water has no position.
#[test]
fn built_in_surfaces_report_their_positions() {
    for (builtin, frame, still, moving, without) in [
        (
            BuiltinScene::SunsetPoleClouds,
            30,
            vec![1, 2, 3, 4],
            Some(5),
            None,
        ),
        (
            BuiltinScene::SnowShoreMacro,
            30,
            vec![10, 11, 12],
            None,
            Some(13),
        ),
    ] {
        let scene = builtin.build();
        let cfg = RenderConfig {
            frame,
            ..config(160, 90)
        };
        let (from, to) = (cfg.time_sec(), cfg.time_sec() + 0.5);
        let camera = scene.camera(from);
        let prepared = scene.prepare_frame(cfg).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for y in 0..90 {
            for x in 0..160 {
                let ray = camera.ray(x, y, 160, 90, (0.5, 0.5));
                let Some(hit) = prepared.trace_primary(&ray) else {
                    continue;
                };
                let position = scene.position_at(&hit, from, to);
                if still.contains(&hit.surface_id) {
                    assert_eq!(position, Some(hit.position));
                } else if moving == Some(hit.surface_id) {
                    assert!(position.unwrap().distance(hit.position) < 0.2);
                } else {
                    assert_eq!(without, Some(hit.surface_id));
                    assert_eq!(position, None);
                }
                seen.insert(hit.surface_id);
            }
        }
        assert!(seen.len() >= 3, "{seen:?}");
        assert!(moving
            .into_iter()
            .chain(without)
            .all(|id| seen.contains(&id)));
    }
}
