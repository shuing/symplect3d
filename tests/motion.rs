use std::io::ErrorKind;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::Camera;
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::Ray;
use symplect3d::motion::{
    try_render_motion, try_render_motion_with, MotionField, MotionOptions, MotionOutput, Validity,
    Visibility,
};
use symplect3d::render::{try_render_dual, BackgroundTarget, Region, RenderConfig, Scene};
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

fn motion_of<S: Scene + ?Sized>(scene: &S, cfg: RenderConfig) -> MotionField {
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

    fn position_at(&self, hit: &Hit, from: f32, to: f32) -> Option<Vec3> {
        let camera = self.camera(from);
        let step = camera.right * (to - from).signum();
        match hit.surface_id {
            3 => None,
            4 => Some(-camera.forward),
            // 12 pixels at 2 m are 1 m.
            _ if hit.position.dot(camera.forward) < 3.0 => Some(hit.position + step),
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
    // The error names the frame that the broken position belongs to.
    struct BrokenBefore;
    impl Scene for BrokenBefore {
        fn name(&self) -> &'static str {
            "broken before"
        }
        fn description(&self) -> &'static str {
            "Not a number in the past"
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
        fn position_at(&self, hit: &Hit, from: f32, to: f32) -> Option<Vec3> {
            Some(if to < from { Vec3::NAN } else { hit.position })
        }
    }
    let backward = MotionOptions {
        backward: true,
        ..Default::default()
    };
    let later = RenderConfig { frame: 1, ..cfg };
    let error = try_render_motion_with(&BrokenBefore, &backend, later, None, backward).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("previous frame"), "{error}");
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

const ALL: MotionOptions = MotionOptions {
    background: true,
    backward: true,
    validity: true,
};

fn output_of<S: Scene + ?Sized>(
    scene: &S,
    cfg: RenderConfig,
    region: Option<Region>,
    options: MotionOptions,
) -> MotionOutput {
    try_render_motion_with(scene, &CpuRayonBackend::new(), cfg, region, options).unwrap()
}

#[test]
fn backward_motion_goes_to_the_previous_frame() {
    let cfg = RenderConfig {
        frame: 1,
        ..config(64, 48)
    };
    let options = MotionOptions {
        backward: true,
        ..Default::default()
    };
    let output = output_of(&Plate, cfg, None, options);
    assert!(output.forward_validity.is_none() && output.backward_validity.is_none());
    assert_eq!(bits(&output.forward), bits(&motion_of(&Plate, cfg)));
    let motion = output.backward.unwrap();
    // The plate is now 12 pixels further right than in the previous frame.
    for y in 24..40 {
        for x in 0..64 {
            let (visibility, flow) = match x {
                40..=51 => (Visibility::Hidden, 0.0),
                52.. => (Visibility::Visible, -12.0),
                _ => (Visibility::Visible, 0.0),
            };
            let i = y * 64 + x;
            assert_eq!(motion.visibility[i], visibility, "pixel {x},{y}");
            assert!((motion.flow[i] - Vec2::new(flow, 0.0)).abs().max_element() < 1e-3);
        }
    }

    // Frame 0 has no previous one.
    let first = output_of(&Plate, config(64, 48), None, ALL);
    let back = first.backward.unwrap();
    assert!(back.visibility.iter().all(|&v| v == Visibility::Unknown));
    assert!(back.flow.iter().all(|&f| f == Vec2::splat(1e10)));
    assert_eq!(back.surface_id, first.forward.surface_id);
    let mask = first.backward_validity.unwrap();
    assert!(mask.values.iter().all(|&v| v == Validity::Unknown));
}

/// The validity of one row through the plate, its outline and the wall behind it.
fn plate_row(x: usize) -> Validity {
    match x {
        // The last pixel before the plate and the first one on it.
        39 | 40 => Validity::Boundary,
        52..=55 => Validity::Outside,
        56.. => Validity::Hidden,
        _ => Validity::Valid,
    }
}

#[test]
fn validity_leaves_out_edges_and_hidden_pixels() {
    let output = output_of(&Plate, config(64, 48), None, ALL);
    let mask = output.forward_validity.unwrap();
    assert_eq!((mask.width, mask.height), (64, 48));
    for x in 0..64 {
        assert_eq!(mask.values[32 * 64 + x], plate_row(x), "pixel {x},32");
    }
    // Above row 24 lies another surface, so all of that row is an edge.
    let top = &mask.values[24 * 64..24 * 64 + 39];
    assert!(top.iter().all(|&v| v == Validity::Boundary));
    // Below row 39 the surface changes in the next frame only, so just the target of a
    // pixel of that row is at an edge.
    let bottom = &mask.values[39 * 64..39 * 64 + 39];
    assert!(bottom.iter().all(|&v| v == Validity::Boundary));
    for (i, &value) in mask.values.iter().enumerate() {
        let expected = match output.forward.visibility[i] {
            Visibility::Unknown => Validity::Unknown,
            Visibility::Outside => Validity::Outside,
            Visibility::Hidden => Validity::Hidden,
            // A still pixel of the first column keeps a rounding error of its projection. If
            // it points left, a read uses a column outside the picture.
            Visibility::Visible if i % 64 == 0 && output.forward.flow[i].x < 0.0 => {
                Validity::Outside
            }
            Visibility::Visible => {
                assert!(matches!(value, Validity::Boundary | Validity::Valid));
                continue;
            }
        };
        assert_eq!(value, expected, "pixel {i}");
    }
}

#[test]
fn a_region_sees_the_edges_just_outside_it() {
    // Column 39 is an edge only because of column 40, which the region leaves out.
    let region = Region {
        x: 30,
        y: 32,
        width: 10,
        height: 4,
    };
    let output = output_of(&Plate, config(64, 48), Some(region), ALL);
    let mask = output.forward_validity.unwrap();
    for (i, &value) in mask.values.iter().enumerate() {
        assert_eq!(value, plate_row(30 + i % 10), "pixel {i}");
    }
    // A target outside the region cannot be read, though the frame shows it.
    let region = Region {
        x: 40,
        y: 32,
        width: 8,
        height: 4,
    };
    let output = output_of(&Plate, config(64, 48), Some(region), ALL);
    assert_eq!(output.forward.visibility[1], Visibility::Visible);
    assert_eq!(
        output.forward_validity.unwrap().values[1],
        Validity::Outside
    );
}

#[test]
fn tiles_find_the_same_edges_as_the_whole_frame() {
    let cfg = config(160, 90);
    let scene = shapes(cfg.height);
    let full = output_of(&scene, cfg, None, ALL).forward_validity.unwrap();
    let mut edges_on_borders = 0;
    for top in (0..90).step_by(15) {
        for left in (0..160).step_by(16) {
            let region = Region {
                x: left,
                y: top,
                width: 16,
                height: 15,
            };
            let part = output_of(&scene, cfg, Some(region), ALL);
            for (i, &value) in part.forward_validity.unwrap().values.iter().enumerate() {
                let (x, y) = (i % 16, i / 16);
                let whole = full.values[(top as usize + y) * 160 + left as usize + x];
                // A tile cannot read targets outside itself.
                if value == Validity::Outside {
                    continue;
                }
                assert_eq!(value, whole, "pixel {x},{y} of the tile at {left},{top}");
                let border = x == 0 || x == 15 || y == 0 || y == 14;
                edges_on_borders += usize::from(border && value == Validity::Boundary);
            }
        }
    }
    assert!(edges_on_borders > 50, "{edges_on_borders}");
}

/// Sum and number of the differences between frame 0 and frame 1 brought back along the
/// motion, over the pixels with one validity.
fn warp_error(output: &MotionOutput, now: &[u8], next: &[u8], wanted: Validity) -> (f64, usize) {
    let motion = &output.forward;
    let (w, h) = (motion.width as usize, motion.height as usize);
    let values = &output.forward_validity.as_ref().unwrap().values;
    let (mut sum, mut count) = (0.0, 0);
    for (i, _) in values.iter().enumerate().filter(|(_, &v)| v == wanted) {
        let at = Vec2::new((i % w) as f32, (i / w) as f32) + motion.flow[i];
        let at = at.max(Vec2::ZERO);
        let (left, top) = (at.x.floor(), at.y.floor());
        let (fx, fy) = (at.x - left, at.y - top);
        let (left, top) = (left as usize, top as usize);
        let (right, bottom) = ((left + 1).min(w - 1), (top + 1).min(h - 1));
        for c in 0..3 {
            let p = |u: usize, v: usize| f32::from(next[(v * w + u) * 3 + c]);
            let upper = p(left, top) * (1.0 - fx) + p(right, top) * fx;
            let lower = p(left, bottom) * (1.0 - fx) + p(right, bottom) * fx;
            let value = upper * (1.0 - fy) + lower * fy;
            sum += f64::from((value - f32::from(now[i * 3 + c])).abs());
            count += 1;
        }
    }
    (sum / f64::from(count as u32), count / 3)
}

#[test]
fn warp_errors_gather_at_boundaries_and_hidden_pixels() {
    let cfg = RenderConfig {
        samples: 4,
        ..config(320, 180)
    };
    let scene = shapes(cfg.height);
    let backend = CpuRayonBackend::new();
    let now = try_render_dual(&scene, &backend, cfg).unwrap().beauty;
    let next = RenderConfig { frame: 1, ..cfg };
    let next = try_render_dual(&scene, &backend, next).unwrap().beauty;
    let output = output_of(&scene, cfg, None, ALL);
    let [valid, boundary, hidden] = [Validity::Valid, Validity::Boundary, Validity::Hidden]
        .map(|v| warp_error(&output, &now.rgb, &next.rgb, v));
    assert!(valid.1 > 320 * 180 / 2 && boundary.1 > 100 && hidden.1 > 0);
    assert!(boundary.0 > 3.0 * valid.0, "{valid:?} {boundary:?}");
    assert!(hidden.0 > 3.0 * valid.0, "{valid:?} {hidden:?}");
}

fn same(a: &MotionOutput, b: &MotionOutput) {
    assert_eq!(bits(&a.forward), bits(&b.forward));
    assert_eq!(a.backward.as_ref().map(bits), b.backward.as_ref().map(bits));
    for (a, b) in [
        (&a.forward_validity, &b.forward_validity),
        (&a.backward_validity, &b.backward_validity),
    ] {
        assert_eq!(a.as_ref().map(|m| &m.values), b.as_ref().map(|m| &m.values));
    }
}

#[test]
fn options_do_not_depend_on_the_thread_count() {
    for builtin in [BuiltinScene::SunsetPoleClouds, BuiltinScene::SnowShoreMacro] {
        let scene = builtin.build();
        let cfg = RenderConfig {
            frame: 30,
            ..config(96, 54)
        };
        let with = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| output_of(scene.as_ref(), cfg, None, ALL))
        };
        same(&with(1), &with(3));
    }
}

/// Each built-in scene leaves much of the picture without motion, and none with
/// [MotionOptions::background], which changes no pixel that had motion already.
#[test]
fn background_motion_covers_sky_clouds_and_water() {
    for builtin in [BuiltinScene::SunsetPoleClouds, BuiltinScene::SnowShoreMacro] {
        let scene = builtin.build();
        let cfg = RenderConfig {
            frame: 30,
            ..config(160, 90)
        };
        let plain = motion_of(scene.as_ref(), cfg);
        let options = MotionOptions {
            background: true,
            ..Default::default()
        };
        let full = output_of(scene.as_ref(), cfg, None, options).forward;
        let unknown = |field: &MotionField| {
            let found = field.visibility.iter();
            found.filter(|&&v| v == Visibility::Unknown).count()
        };
        assert!(unknown(&plain) * 5 > 160 * 90 * 2, "{}", scene.name());
        assert_eq!(unknown(&full), 0, "{}", scene.name());
        let (plain, full) = (bits(&plain), bits(&full));
        for (i, (before, after)) in plain.iter().zip(&full).enumerate() {
            if before.2 != Visibility::Unknown {
                assert_eq!(before, after, "{} pixel {i}", scene.name());
            }
        }
    }
}

/// A camera that moves 0.5 m to the right each frame, before nothing but a background:
/// a direction on the left half of the picture and a point 4 m ahead on the right.
struct Passing;

impl Scene for Passing {
    fn name(&self) -> &'static str {
        "passing"
    }

    fn description(&self) -> &'static str {
        "A moving camera"
    }

    fn camera(&self, time: f32) -> Camera {
        let camera = Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, 90.0);
        Camera {
            position: camera.right * (time * 15.0),
            ..camera
        }
    }

    fn trace_primary(&self, _ray: &Ray, _time: f32) -> Option<Hit> {
        None
    }

    fn shade_beauty(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> Vec3 {
        Vec3::ZERO
    }

    fn shade_clay(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> f32 {
        0.0
    }

    fn background_position_at(
        &self,
        ray: &Ray,
        _hit: Option<&Hit>,
        from: f32,
        _to: f32,
    ) -> Option<BackgroundTarget> {
        let camera = self.camera(from);
        Some(if ray.dir.dot(camera.right) < 0.0 {
            BackgroundTarget::Direction(ray.dir)
        } else {
            BackgroundTarget::Point(ray.at(4.0 / ray.dir.dot(camera.forward)))
        })
    }
}

#[test]
fn a_direction_has_no_parallax_but_a_point_has() {
    let options = MotionOptions {
        background: true,
        ..Default::default()
    };
    let motion = output_of(&Passing, config(64, 48), None, options).forward;
    for y in 0..48 {
        // 0.5 m at 4 m are 3 pixels.
        for (x, flow, visibility) in [
            (10, 0.0, Visibility::Visible),
            (50, -3.0, Visibility::Visible),
        ] {
            let i = y * 64 + x;
            assert!((motion.flow[i] - Vec2::new(flow, 0.0)).abs().max_element() < 1e-3);
            assert_eq!(motion.visibility[i], visibility);
        }
    }
    // Without the option, nothing is known.
    let plain = motion_of(&Passing, config(64, 48));
    assert!(plain.visibility.iter().all(|&v| v == Visibility::Unknown));
}

/// A wall across the view of a camera at the origin that looks along +Z, for the
/// counterexamples of a review.
struct Wall {
    width: u32,
    height: u32,
    vfov: f32,
    /// Depth of the wall at time 0 and after it. None shows the sky.
    depth: [Option<f32>; 2],
    /// After time 0, the columns before this one show surface 2 and the others surface 1.
    patch: u32,
    /// The points that this column shows move to where the camera shows them at this X.
    aim: Option<(u32, f32)>,
    /// The background target of every pixel is the direction of its ray times this. The
    /// scene then has no surface positions.
    direction: Option<f32>,
}

impl Wall {
    fn output(&self) -> MotionOutput {
        output_of(self, config(self.width, self.height), None, ALL)
    }

    fn seen_x(&self, point: Vec3) -> f32 {
        let camera = self.camera(0.0);
        camera.project(point, self.width, self.height).unwrap().x
    }
}

impl Scene for Wall {
    fn name(&self) -> &'static str {
        "wall"
    }

    fn description(&self) -> &'static str {
        "A wall across the view"
    }

    fn camera(&self, _time: f32) -> Camera {
        Camera::look_at(Vec3::ZERO, Vec3::Z, Vec3::Y, self.vfov)
    }

    fn trace_primary(&self, ray: &Ray, time: f32) -> Option<Hit> {
        let later = time > 0.0;
        let depth = self.depth[usize::from(later)]?;
        let along = ray.dir.dot(self.camera(time).forward);
        if along <= 0.0 {
            return None;
        }
        let t = depth / along;
        let position = ray.at(t);
        let patch = later && (self.seen_x(position) as u32) < self.patch;
        Some(Hit {
            t,
            position,
            normal: Vec3::NEG_Z,
            surface_id: if patch { 2 } else { 1 },
        })
    }

    fn shade_beauty(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> Vec3 {
        Vec3::ZERO
    }

    fn shade_clay(&self, _ray: &Ray, _hit: Option<&Hit>, _time: f32) -> f32 {
        0.0
    }

    fn position_at(&self, hit: &Hit, _from: f32, _to: f32) -> Option<Vec3> {
        if self.direction.is_some() {
            return None;
        }
        let from = hit.position;
        let Some((column, target)) = self.aim else {
            return Some(from);
        };
        if self.seen_x(from) as u32 != column {
            return Some(from);
        }
        // Bisect along world X, which moves the picture X in one direction only.
        let at = |x: f32| Vec3::new(x, from.y, from.z);
        let (mut low, mut high) = (-2.0 * from.z, 2.0 * from.z);
        let rising = self.seen_x(at(high)) > self.seen_x(at(low));
        for _ in 0..100 {
            let middle = 0.5 * (low + high);
            let seen = self.seen_x(at(middle));
            if seen == target {
                return Some(at(middle));
            }
            if (seen < target) == rising {
                low = middle;
            } else {
                high = middle;
            }
        }
        panic!("no point projects to {target}");
    }

    fn background_position_at(
        &self,
        ray: &Ray,
        _hit: Option<&Hit>,
        _from: f32,
        _to: f32,
    ) -> Option<BackgroundTarget> {
        self.direction
            .map(|scale| BackgroundTarget::Direction(ray.dir * scale))
    }
}

#[test]
fn a_read_just_left_of_the_first_column_is_outside() {
    let scene = Wall {
        width: 64,
        height: 64,
        vfov: 90.0,
        depth: [Some(1.0); 2],
        patch: 0,
        aim: Some((0, 0.5 - 1.0 / 2048.0)),
        direction: None,
    };
    let output = scene.output();
    let mask = output.forward_validity.unwrap();
    let at = 32 * 64;
    assert_eq!(output.forward.flow[at].x, -1.0 / 2048.0);
    assert_eq!(output.forward.visibility[at], Visibility::Visible);
    assert_eq!(mask.values[at], Validity::Outside);
    assert_eq!(mask.values[at + 1], Validity::Valid);
}

#[test]
fn a_read_next_to_an_edge_far_to_the_right_uses_both_pixels() {
    // The target of column 32000 lies 1/512 before the center of column 32767, so a read
    // uses column 32766, which lies at the edge of the patch. In f32 the target is only one
    // step from that center.
    let target = 32767.0 - 1.0 / 512.0_f32;
    let scene = Wall {
        width: 32768,
        height: 3,
        vfov: 0.0105,
        depth: [Some(1.0); 2],
        patch: 32766,
        aim: Some((32000, target + 0.5)),
        direction: None,
    };
    let output = scene.output();
    let mask = output.forward_validity.unwrap();
    let at = 32768 + 32000;
    assert_eq!(output.forward.flow[at].x, target - 32000.0);
    assert_eq!(output.forward.visibility[at], Visibility::Visible);
    assert_eq!(mask.values[at], Validity::Boundary);
}

#[test]
fn a_direction_of_any_length_meets_what_is_in_front_of_it() {
    for scale in [1.0, 1e20, 1e38, 1e-30] {
        let sky = Wall {
            width: 64,
            height: 48,
            vfov: 90.0,
            depth: [None, None],
            patch: 0,
            aim: None,
            direction: Some(scale),
        };
        let wall_later = Wall {
            depth: [None, Some(4.0)],
            ..sky
        };
        for (scene, expected) in [(sky, Visibility::Visible), (wall_later, Visibility::Hidden)] {
            let motion = scene.output().forward;
            for (flow, &visibility) in motion.flow.iter().zip(&motion.visibility) {
                assert_eq!(visibility, expected, "{scale}");
                assert!(flow.length() < 1e-2, "{scale} {flow}");
            }
        }
    }
}

#[test]
fn a_nearer_surface_hides_a_direction_even_with_the_same_id() {
    let scene = Wall {
        width: 64,
        height: 48,
        vfov: 90.0,
        depth: [Some(5.0), Some(4.0)],
        patch: 0,
        aim: None,
        direction: Some(1.0),
    };
    let motion = scene.output().forward;
    assert!(motion.surface_id.iter().all(|&id| id == 1));
    assert!(motion.visibility.iter().all(|&v| v == Visibility::Hidden));
}
