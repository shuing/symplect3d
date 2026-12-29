//! The cloth solver must return the same bits for any backend, thread count and run.
use symplect3d::backend::{BackendCapabilities, ComputeBackend, CpuRayonBackend};
use symplect3d::cloth::{Cloth, ClothStep, Fabric};
use symplect3d::field::WindField;
use symplect3d::glam::{DVec3, Vec2, Vec3};
use symplect3d::math::portable::{cos, sin};
use symplect3d::sdf::{sd_sphere, SdfSample};

/// Implements only the required methods and inherits the serial kernel dispatch.
struct Serial;

impl ComputeBackend for Serial {
    fn capabilities(&self) -> BackendCapabilities {
        CpuRayonBackend.capabilities()
    }
    fn par_rows<T: Send, F: Fn(u32) -> T + Sync + Send>(&self, height: u32, row: F) -> Vec<T> {
        (0..height).map(row).collect()
    }
}

/// Drapes a pinned, warped sheet over a ball in the wind. The sheet starts slightly inside
/// the ball, so contact and friction act from the first substep.
fn drape(
    backend: &impl ComputeBackend,
    [columns, rows]: [usize; 2],
    step: ClothStep,
    air: impl Fn(Vec3) -> Vec3 + Send + Sync,
) -> Cloth {
    let place = |uv: Vec2| Vec3::new(uv.x - 0.5, 0.285 + 0.05 * uv.x * uv.y, uv.y - 0.5);
    let mut cloth = Cloth::new(columns, rows, Vec2::ONE, Fabric::COTTON.wet(0.5), place).unwrap();
    cloth.pin(0, 0);
    cloth.pin(columns / 2, rows - 1);
    let ball = |p: Vec3| SdfSample::new(sd_sphere(p, 0.3), 1);
    cloth.step_with(backend, step, air, ball).unwrap();
    cloth
}

fn bits(cloth: &Cloth) -> Vec<u32> {
    [&cloth.positions, &cloth.velocities]
        .into_iter()
        .flat_map(|v| [&v.x, &v.y, &v.z])
        .flatten()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn large_cloth_matches_bit_for_bit_across_backends_and_thread_counts() {
    // Large enough for the workers, with partial blocks along both axes.
    let grid = [259, 254];
    let step = ClothStep {
        dt: 1.0 / 240.0,
        substeps: 2,
        ..ClothStep::default()
    };
    // The serial reference recomputes the lattice corners for each vertex.
    let wind = WindField {
        base_velocity: Vec3::new(4.0, -1.0, 0.0),
        gust_amplitude: 0.8,
        gust_frequency_hz: 0.5,
        turbulence_scale: 1.5,
    };
    let expected = bits(&drape(&Serial, grid, step, |p| wind.sample(p, 0.25)));
    assert_eq!(expected.len(), 259 * 254 * 6);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let actual =
            pool.install(|| bits(&drape(&CpuRayonBackend, grid, step, wind.at_time(0.25))));
        assert!(actual == expected, "{threads} threads");
    }
}

#[test]
fn cloth_bits_never_change() {
    // An intended change of the solver may update this value. Say so in the changelog.
    // Avoid platform-specific trigonometry in the golden hash.
    let gust = |p: Vec3| Vec3::new(4.0 + 9.0 * p.z, -1.0, 6.0 * p.x);
    let cloth = drape(&CpuRayonBackend, [21, 18], ClothStep::default(), gust);
    assert_eq!(cloth.state_hash(), 0x3286_3ad9_7d14_5f7f);
}

#[test]
fn a_saved_cloth_resumes_from_its_public_fields() {
    let new = || {
        let place = |uv: Vec2| Vec3::new(uv.x - 0.25, 0.33 + 0.05 * uv.x * uv.y, uv.y - 0.25);
        let mut cloth = Cloth::new(9, 11, Vec2::splat(0.5), Fabric::COTTON, place).unwrap();
        cloth.pin(0, 0);
        cloth.pin(8, 0);
        cloth
    };
    let run = |cloth: &mut Cloth, frames: u32| {
        let step = ClothStep {
            substeps: 4,
            ..ClothStep::default()
        };
        let ball = |p: Vec3| SdfSample::new(sd_sphere(p, 0.3), 1);
        for _ in 0..frames {
            let wind = |_: Vec3| Vec3::new(2.0, 0.0, 1.0);
            cloth.step_with(&CpuRayonBackend, step, wind, ball).unwrap();
        }
    };
    let mut running = new();
    // A moving pin, so that its velocity is part of what must come back.
    let pinned = running.index(8, 0);
    running.velocities.set(pinned, Vec3::new(-0.01, 0.0, 0.0));
    run(&mut running, 30);
    // Pin first, because pinning stops a vertex.
    let mut loaded = new();
    loaded.positions = running.positions.clone();
    loaded.velocities = running.velocities.clone();
    assert_eq!(loaded.state_hash(), running.state_hash());
    run(&mut running, 300);
    // The running one uses the global pool; the loaded one a single thread.
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| run(&mut loaded, 300));
    assert_eq!(loaded.state_hash(), running.state_hash());
}

/// Cardinal cubic B-spline and its derivative, in double precision.
fn kernel(x: f64) -> (f64, f64) {
    let (a, sign) = (x.abs(), x.signum());
    if a < 1.0 {
        (
            2.0 / 3.0 - a * a + a * a * a / 2.0,
            sign * (1.5 * a * a - 2.0 * a),
        )
    } else if a < 2.0 {
        let r = 2.0 - a;
        (r * r * r / 6.0, -sign * r * r / 2.0)
    } else {
        (0.0, 0.0)
    }
}

/// Position and both derivatives at grid coordinates (u, v), summed over every vertex and
/// the mirrored points beyond the border.
fn spline(cloth: &Cloth, u: f64, v: f64) -> (DVec3, DVec3, DVec3) {
    let (columns, rows) = (cloth.columns() as i64, cloth.rows() as i64);
    let vertex = |c: i64, r: i64| {
        let p = cloth.positions.get(cloth.index(c as usize, r as usize));
        p.as_dvec3()
    };
    let mirrored = |i: i64, n: i64, at: &dyn Fn(i64) -> DVec3| {
        if i < 0 {
            at(0) * 2.0 - at(1)
        } else if i >= n {
            at(n - 1) * 2.0 - at(n - 2)
        } else {
            at(i)
        }
    };
    let (mut p, mut du, mut dv) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
    for r in -1..=rows {
        for c in -1..=columns {
            let ((a, da), (b, db)) = (kernel(u - c as f64), kernel(v - r as f64));
            if a * b == 0.0 && da * b == 0.0 && a * db == 0.0 {
                continue;
            }
            let q = mirrored(r, rows, &|r| mirrored(c, columns, &|c| vertex(c, r)));
            p += q * (a * b);
            du += q * (da * b);
            dv += q * (a * db);
        }
    }
    (p, du, dv)
}

fn crumpled(columns: usize, rows: usize) -> Cloth {
    let place = |uv: Vec2| {
        Vec3::new(
            uv.x + 0.02 * sin(uv.y * 23.0),
            0.5 + 0.05 * sin(uv.x * 31.0) * cos(uv.y * 17.0),
            uv.y,
        )
    };
    let size = Vec2::new(0.4, 0.3);
    Cloth::new(columns, rows, size, Fabric::SILK, place).unwrap()
}

#[test]
fn the_refined_mesh_is_the_uniform_cubic_b_spline_of_the_vertices() {
    for (columns, rows) in [(2, 2), (2, 7), (9, 2), (3, 3), (12, 9)] {
        let mut cloth = crumpled(columns, rows);
        cloth.pin(0, 0);
        cloth.pin(columns - 1, rows - 1);
        for factor in [1, 2, 3, 4, 7] {
            let mesh = cloth.refined_mesh(factor).unwrap();
            let (fc, fr) = ((columns - 1) * factor + 1, (rows - 1) * factor + 1);
            assert_eq!((mesh.columns, mesh.rows), (fc, fr));
            assert_eq!(
                (mesh.positions.len(), mesh.normals.len()),
                (fc * fr, fc * fr)
            );
            assert_eq!(mesh.triangles.len(), 2 * (fc - 1) * (fr - 1));
            for (i, (p, n)) in mesh.positions.iter().zip(&mesh.normals).enumerate() {
                let u = (i % fc) as f64 / factor as f64;
                let v = (i / fc) as f64 / factor as f64;
                let (exact, du, dv) = spline(&cloth, u, v);
                assert!(p.as_dvec3().distance(exact) < 3e-7, "{p} {exact}");
                let normal = dv.cross(du).normalize();
                assert!(n.as_dvec3().distance(normal) < 2e-5, "{n} {normal}");
            }
            for t in &mesh.triangles {
                let [a, b, c] = t.map(|i| mesh.positions[i as usize]);
                let face = (b - a).cross(c - a);
                assert!(face.dot(mesh.normals[t[0] as usize]) > 0.0);
            }
            // The border is mirrored, so the corners stay, pinned or not.
            for (column, row) in [
                (0, 0),
                (columns - 1, 0),
                (0, rows - 1),
                (columns - 1, rows - 1),
            ] {
                let fine = mesh.positions[row * factor * fc + column * factor];
                let corner = cloth.positions.get(cloth.index(column, row));
                assert!(fine.distance(corner) < 1e-7);
            }
        }
    }
}

#[test]
fn flat_and_evenly_stretched_sheets_stay_flat_and_even() {
    // A tilted plane, stretched to 1.5 along the columns and sheared.
    let along = Vec3::new(0.9, 0.0, 1.2);
    let down = Vec3::new(0.3, -0.8, 0.0);
    let place = |uv: Vec2| Vec3::new(0.1, 0.7, -0.2) + along * uv.x + down * uv.y;
    let cloth = Cloth::new(8, 6, Vec2::new(0.35, 0.25), Fabric::LINEN, place).unwrap();
    let mesh = cloth.refined_mesh(5).unwrap();
    let normal = down.cross(along).normalize();
    for (i, (p, n)) in mesh.positions.iter().zip(&mesh.normals).enumerate() {
        let uv = Vec2::new(
            (i % mesh.columns) as f32 / (mesh.columns - 1) as f32 * 0.35,
            (i / mesh.columns) as f32 / (mesh.rows - 1) as f32 * 0.25,
        );
        assert!(p.distance(place(uv)) < 3e-7, "{p} {}", place(uv));
        assert!(n.distance(normal) < 2e-5);
    }
}

#[test]
fn a_narrow_fold_becomes_an_even_ridge_without_beads() {
    // A ridge one cell wide across the grid diagonal, where interpolating splines bead.
    let size = Vec2::splat(12.0);
    let place = |uv: Vec2| {
        let on = uv.x.round() == uv.y.round();
        Vec3::new(uv.x, f32::from(u8::from(on)), uv.y)
    };
    let cloth = Cloth::new(13, 13, size, Fabric::SILK, place).unwrap();
    let mesh = cloth.refined_mesh(8).unwrap();
    let crest: Vec<_> = (3 * 8..=9 * 8)
        .map(|k| mesh.positions[k * mesh.columns + k].y)
        .collect();
    let high = crest.iter().copied().fold(0.0, f32::max);
    let low = crest.iter().copied().fold(1.0, f32::min);
    // At a vertex the B-spline gives 18/36, half way between two 1060/2304. A spline
    // through the points swings from 1 down to 0.64.
    assert!(
        (high - 0.5).abs() < 1e-5 && (low - 1060.0 / 2304.0).abs() < 1e-5,
        "{low} {high}"
    );
    // A step is not overshot.
    let step = |uv: Vec2| Vec3::new(uv.x, if uv.x > 5.5 { 1.0 } else { 0.0 }, uv.y);
    let cloth = Cloth::new(13, 13, size, Fabric::SILK, step).unwrap();
    let mesh = cloth.refined_mesh(8).unwrap();
    for row in mesh.positions.chunks_exact(mesh.columns) {
        assert!(row.windows(2).all(|p| p[1].y >= p[0].y - 1e-6));
        assert!(row.iter().all(|p| p.y > -1e-6 && p.y < 1.0 + 1e-6));
    }
}

#[test]
fn refining_leaves_the_state_alone_and_rejects_bad_input() {
    let mut cloth = crumpled(9, 7);
    cloth.pin(4, 3);
    let state = cloth.state_hash();
    let mesh = cloth.refined_mesh(4).unwrap();
    assert_eq!(cloth.state_hash(), state);
    // A pinned vertex inside the sheet is smoothed like any other.
    let pinned = cloth.positions.get(cloth.index(4, 3));
    let (expected, ..) = spline(&cloth, 4.0, 3.0);
    let fine = mesh.positions[3 * 4 * mesh.columns + 4 * 4];
    assert!(fine.as_dvec3().distance(expected) < 3e-7);
    assert!(fine.distance(pinned) > 1e-4);
    for factor in [0, 100_000, usize::MAX] {
        assert!(cloth.refined_mesh(factor).is_err(), "{factor}");
    }
    cloth.positions.x[5] = f32::NAN;
    assert!(cloth.refined_mesh(2).is_err());
    // The mirrored point beyond the border overflows.
    cloth.positions.x[0] = f32::MAX;
    cloth.positions.x[1] = -f32::MAX;
    assert!(cloth.refined_mesh(2).is_err());
    cloth.positions.x.pop();
    assert!(cloth.refined_mesh(2).is_err());
    // All vertices in one point give zero normals instead of NaN.
    let point = Cloth::new(3, 3, Vec2::ONE, Fabric::SILK, |_| Vec3::ONE).unwrap();
    let mesh = point.refined_mesh(3).unwrap();
    assert!(mesh.normals.iter().all(|&n| n == Vec3::ZERO));
    assert!(mesh.positions.iter().all(|p| p.distance(Vec3::ONE) < 1e-6));
}

/// The warp direction of the reference spline, at right angles to its normal.
fn warp(cloth: &Cloth, u: f64, v: f64) -> DVec3 {
    let (_, du, dv) = spline(cloth, u, v);
    let normal = dv.cross(du).normalize();
    dv.reject_from_normalized(normal).normalize()
}

#[test]
fn the_weave_spans_the_sheet_and_follows_the_warp() {
    for (columns, rows) in [(2, 2), (2, 7), (9, 2), (12, 9)] {
        let cloth = crumpled(columns, rows);
        for factor in [1, 2, 4, 8] {
            let plain = cloth.refined_mesh(factor).unwrap();
            let (mesh, weave) = cloth.refined_mesh_with_weave(factor).unwrap();
            assert_eq!((mesh.columns, mesh.rows), (plain.columns, plain.rows));
            assert_eq!(mesh.triangles, plain.triangles);
            let bits = |v: &[Vec3]| -> Vec<u32> {
                v.iter()
                    .flat_map(|v| v.to_array().map(f32::to_bits))
                    .collect()
            };
            assert_eq!(bits(&mesh.positions), bits(&plain.positions));
            assert_eq!(bits(&mesh.normals), bits(&plain.normals));
            let (fc, fr) = (mesh.columns, mesh.rows);
            assert_eq!((weave.uvs.len(), weave.tangents.len()), (fc * fr, fc * fr));
            for (i, (uv, t)) in weave.uvs.iter().zip(&weave.tangents).enumerate() {
                let (column, row) = (i % fc, i / fc);
                let expected = Vec2::new(
                    column as f32 / (fc - 1) as f32,
                    row as f32 / (fr - 1) as f32,
                );
                assert_eq!(*uv, expected);
                assert!((t.length() - 1.0).abs() < 1e-5, "{t}");
                assert!(t.dot(mesh.normals[i]).abs() < 1e-5, "{t}");
                let step = factor as f64;
                let exact = warp(&cloth, column as f64 / step, row as f64 / step);
                assert!(t.as_dvec3().distance(exact) < 2e-5, "{t} {exact}");
            }
            assert_eq!(
                (weave.uvs[0], weave.uvs[fc * fr - 1]),
                (Vec2::ZERO, Vec2::ONE)
            );
        }
    }
}

#[test]
fn the_warp_runs_down_the_rows_of_a_sheared_sheet() {
    let along = Vec3::new(0.9, 0.0, 1.2);
    let down = Vec3::new(0.3, -0.8, 0.0);
    let place = |uv: Vec2| along * uv.x + down * uv.y;
    let cloth = Cloth::new(8, 6, Vec2::new(0.35, 0.25), Fabric::LINEN, place).unwrap();
    let (mesh, weave) = cloth.refined_mesh_with_weave(5).unwrap();
    for (n, t) in mesh.normals.iter().zip(&weave.tangents) {
        assert!(t.distance(down.normalize()) < 2e-5, "{t}");
        // Across the warp towards larger u, not along the sheared weft.
        let across = along.reject_from_normalized(down.normalize()).normalize();
        assert!(n.cross(*t).distance(across) < 3e-5);
    }
}

#[test]
fn collapsed_sheets_have_no_warp_or_a_unit_one() {
    // All in one point, and all on one line along the columns or the rows.
    let places: [fn(Vec2) -> Vec3; 3] = [
        |_| Vec3::ONE,
        |uv| Vec3::X * (uv.x + uv.y),
        |uv| Vec3::Z * uv.y,
    ];
    for place in places {
        let cloth = Cloth::new(5, 4, Vec2::ONE, Fabric::SILK, place).unwrap();
        let (mesh, weave) = cloth.refined_mesh_with_weave(3).unwrap();
        assert!(mesh.normals.iter().all(|&n| n == Vec3::ZERO));
        assert!(weave.tangents.iter().all(|&t| t == Vec3::ZERO));
    }
    // Nearly on a slanted line, where rounding decides the normal.
    for bend in [0.0, 1e-7, 1e-6, 1e-4] {
        let place =
            |uv: Vec2| Vec3::new(0.3, 0.5, 0.7) * (uv.x + 1.3 * uv.y) + Vec3::X * bend * uv.y;
        let cloth = Cloth::new(9, 7, Vec2::ONE, Fabric::SILK, place).unwrap();
        let (mesh, weave) = cloth.refined_mesh_with_weave(4).unwrap();
        for (n, t) in mesh.normals.iter().zip(&weave.tangents) {
            if *t != Vec3::ZERO {
                assert!((t.length() - 1.0).abs() < 1e-5, "{bend}: {t}");
                assert!(t.dot(*n).abs() < 1e-5, "{bend}: {t} {n}");
            }
            assert!(*n != Vec3::ZERO || *t == Vec3::ZERO);
        }
    }
}

#[test]
fn the_warp_stays_at_right_angles_to_a_normal_made_of_rounding_error() {
    // Four vertices on one line, found by a search. One projection of `down` leaves a
    // cosine of 1.5e-5 to the normal here.
    let points = [
        [0, 0, 0],
        [0xbaff_0d5c, 0x3ec0_0351, 0x3ec2_8afc],
        [0xbb83_897c, 0x3f46_0d5a, 0x3f48_a963],
        [0xbc4d_d41f, 0x401a_f4a0, 0x401c_ff4c],
    ]
    .map(|bits: [u32; 3]| Vec3::from_array(bits.map(f32::from_bits)));
    let place = |uv: Vec2| points[uv.y as usize * 2 + uv.x as usize];
    let cloth = Cloth::new(2, 2, Vec2::ONE, Fabric::SILK, place).unwrap();
    let (mesh, weave) = cloth.refined_mesh_with_weave(1).unwrap();
    assert!(mesh.normals.iter().any(|&n| n != Vec3::ZERO));
    for (n, t) in mesh.normals.iter().zip(&weave.tangents) {
        if *t != Vec3::ZERO {
            assert!((t.length() - 1.0).abs() < 1e-5, "{t}");
            assert!(t.dot(*n).abs() < 1e-5, "{t} {n}");
        }
    }
}

#[test]
fn a_weave_is_refused_where_the_mesh_is() {
    let mut cloth = crumpled(9, 7);
    for factor in [0, 100_000, usize::MAX] {
        assert!(cloth.refined_mesh_with_weave(factor).is_err(), "{factor}");
    }
    cloth.positions.x[5] = f32::NAN;
    assert!(cloth.refined_mesh_with_weave(2).is_err());
}
