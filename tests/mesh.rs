// Expected values come from the maths library of the host, not from the one under test.
#![allow(clippy::disallowed_methods)]

use std::collections::BTreeSet;
use std::f32::consts::{PI, TAU};
use std::io::ErrorKind;

use symplect3d::backend::CpuRayonBackend;
use symplect3d::camera::Camera;
use symplect3d::cloth::{Cloth, ClothStep, Fabric};
use symplect3d::glam::{Vec2, Vec3};
use symplect3d::math::Ray;
use symplect3d::mesh::{
    wave_mesh, wave_mesh_with, EdgeReport, MeshHit, TriangleMesh, WaveGrid, WaveMesh, MAX_SPRAY,
    MAX_WAVE_CELLS,
};
use symplect3d::qa::QaReport;
use symplect3d::render::{render_dual, RenderConfig, Scene};
use symplect3d::sdf::{sd_sphere, Hit, SdfSample};
use symplect3d::sea::{Sea, SeaTile, WaveBand};

/// A sphere of `rings` rings and `segments` segments around the origin, with one vertex
/// per pole, outward triangles and the exact normals.
fn sphere(radius: f32, rings: usize, segments: usize) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
    let mut normals = vec![Vec3::Y];
    for ring in 1..rings {
        let polar = PI * ring as f32 / rings as f32;
        for segment in 0..segments {
            let turn = TAU * segment as f32 / segments as f32;
            normals.push(Vec3::new(
                polar.sin() * turn.cos(),
                polar.cos(),
                -polar.sin() * turn.sin(),
            ));
        }
    }
    normals.push(Vec3::NEG_Y);
    let positions = normals.iter().map(|&n| n * radius).collect();
    let at = |ring: usize, segment: usize| (1 + (ring - 1) * segments + segment % segments) as u32;
    let south = normals.len() as u32 - 1;
    let mut triangles = Vec::new();
    for segment in 0..segments {
        triangles.push([0, at(1, segment), at(1, segment + 1)]);
        for ring in 1..rings - 1 {
            let (a, b) = (at(ring, segment), at(ring, segment + 1));
            let (c, d) = (at(ring + 1, segment), at(ring + 1, segment + 1));
            triangles.push([a, c, b]);
            triangles.push([b, c, d]);
        }
        triangles.push([at(rings - 1, segment), south, at(rings - 1, segment + 1)]);
    }
    (positions, normals, triangles)
}

fn smooth_sphere(radius: f32, rings: usize, segments: usize) -> TriangleMesh {
    let (positions, normals, triangles) = sphere(radius, rings, segments);
    TriangleMesh::new(positions, triangles, 1)
        .unwrap()
        .with_normals(normals)
        .unwrap()
}

/// A flat sheet of `n` by `n` cells in the xz plane from 0 to 1, facing up.
fn sheet(n: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut positions = Vec::new();
    for row in 0..=n {
        for column in 0..=n {
            positions.push(Vec3::new(column as f32, 0.0, row as f32) / n as f32);
        }
    }
    let mut triangles = Vec::new();
    for row in 1..=n {
        for column in 1..=n {
            let d = row * (n + 1) + column;
            let [a, b, c] = [d - n - 2, d - n - 1, d - 1];
            triangles.push([a, c, b]);
            triangles.push([b, c, d]);
        }
    }
    (positions, triangles)
}

fn invalid_input<T: std::fmt::Debug>(result: std::io::Result<T>) -> String {
    let error = result.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    error.to_string()
}

#[test]
fn bad_meshes_are_rejected() {
    let good = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    let new = |positions: &[Vec3], triangle: [u32; 3]| {
        TriangleMesh::new(positions.to_vec(), vec![triangle], 0)
    };
    assert!(new(&good, [0, 1, 2]).is_ok());
    invalid_input(new(&good, [0, 1, 3]));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2e18] {
        let mut positions = good.clone();
        positions[2].y = bad;
        invalid_input(new(&positions, [0, 1, 2]));
        // Also a vertex that no triangle uses.
        let mut positions = good.clone();
        positions.push(Vec3::splat(bad));
        invalid_input(new(&positions, [0, 1, 2]));
    }
    // A repeated index, two corners at one point and three on one line.
    invalid_input(new(&good, [0, 1, 1]));
    invalid_input(new(&[Vec3::ZERO, Vec3::X, Vec3::X], [0, 1, 2]));
    invalid_input(new(&[Vec3::ZERO, Vec3::X, Vec3::X * 3.0], [0, 1, 2]));
    let diagonal = Vec3::new(0.1, 0.2, 0.3);
    invalid_input(new(&[diagonal, diagonal * 2.0, diagonal * 4.0], [0, 1, 2]));
    // Small and large triangles have an area.
    assert!(new(&[Vec3::ZERO, Vec3::X * 1e-20, Vec3::Y * 1e-20], [0, 1, 2]).is_ok());
    assert!(new(&[Vec3::ZERO, Vec3::X * 1e18, Vec3::Y * 1e18], [0, 1, 2]).is_ok());

    let mesh = new(&good, [0, 1, 2]).unwrap();
    invalid_input(mesh.clone().with_normals(vec![Vec3::Z; 2]));
    invalid_input(mesh.clone().with_normals(vec![Vec3::NAN; 3]));
    invalid_input(mesh.clone().with_tangents(vec![Vec3::Z; 4]));
    invalid_input(mesh.clone().with_uvs(vec![Vec2::NAN; 3]));
    invalid_input(mesh.clone().with_shadow_offset_limit(-1.0));
    invalid_input(mesh.clone().with_shadow_offset_limit(f32::NAN));
}

#[test]
fn a_hit_keeps_the_triangle_normal_apart_from_the_shading_normal() {
    let positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    let ray = Ray::new(Vec3::new(0.25, 0.5, 2.0), Vec3::NEG_Z);
    let flat = TriangleMesh::new(positions.clone(), vec![[0, 1, 2]], 7).unwrap();
    let hit = flat.intersect(&ray, 10.0).unwrap();
    assert_eq!(hit.geometric_normal, Vec3::Z);
    assert_eq!(hit.shading_normal, Vec3::Z);
    assert_eq!((hit.uv, hit.tangent), (None, None));
    assert_eq!((hit.triangle_id, hit.bary), (0, Vec2::new(0.25, 0.5)));
    assert_eq!((hit.hit.t, hit.hit.surface_id), (2.0, 7));
    assert!(flat.intersect(&ray, 2.0).is_none());

    let smooth = flat
        .clone()
        .with_normals(vec![Vec3::Z * 3.0, Vec3::new(1.0, 0.0, 1.0), Vec3::Z])
        .unwrap()
        .with_uvs(vec![Vec2::ZERO, Vec2::X, Vec2::Y])
        .unwrap()
        .with_tangents(vec![Vec3::X; 3])
        .unwrap();
    let hit = smooth.intersect(&ray, 10.0).unwrap();
    assert_eq!(hit.geometric_normal, Vec3::Z);
    let lean = Vec3::new(1.0, 0.0, 1.0).normalize();
    let expected = (Vec3::Z * 0.75 + lean * 0.25).normalize();
    assert!(hit.shading_normal.distance(expected) < 1e-6);
    assert_eq!(hit.hit.normal, hit.shading_normal);
    assert_eq!(hit.uv, Some(Vec2::new(0.25, 0.5)));
    let tangent = hit.tangent.unwrap();
    assert!((tangent.length() - 1.0).abs() < 1e-6);
    assert!(tangent.dot(hit.shading_normal).abs() < 1e-6);
    assert!(tangent.x > 0.9);

    // Normals and tangents that cancel give no direction of their own.
    let cancel = flat
        .with_normals(vec![Vec3::ZERO; 3])
        .unwrap()
        .with_tangents(vec![Vec3::ZERO; 3])
        .unwrap();
    let hit = cancel.intersect(&ray, 10.0).unwrap();
    assert_eq!((hit.shading_normal, hit.tangent), (Vec3::Z, None));
}

#[test]
fn equal_distances_go_to_the_first_triangle() {
    let (positions, triangles) = sheet(4);
    // Every triangle twice, so that each hit has a tie.
    let twice: Vec<_> = triangles.iter().chain(&triangles).copied().collect();
    let mesh = TriangleMesh::new(positions.clone(), twice, 0).unwrap();
    for &[a, b, c] in &triangles {
        let [a, b, c] = [a, b, c].map(|i| positions[i as usize]);
        for point in [(a + b + c) / 3.0, (a + b) * 0.5, a] {
            let ray = Ray::new(point + Vec3::Y, Vec3::NEG_Y);
            let hit = mesh.intersect(&ray, 10.0).unwrap();
            let first = triangles
                .iter()
                .position(|t| {
                    let [a, b, c] = t.map(|i| positions[i as usize]);
                    symplect3d::bvh::ray_triangle(&ray, 10.0, a, b, c).is_some()
                })
                .unwrap();
            assert_eq!(hit.triangle_id as usize, first, "{point}");
        }
    }
}

/// Rays from `eye` towards every vertex, edge midpoint and face centre of the mesh that
/// pass the surface without a hit.
fn leaks(mesh: &TriangleMesh, eye: impl Fn(Vec3) -> Vec3) -> usize {
    let p = mesh.positions();
    let mut targets = p.to_vec();
    for &[a, b, c] in mesh.triangles() {
        let [a, b, c] = [a, b, c].map(|i| p[i as usize]);
        targets.extend([
            (a + b) * 0.5,
            (b + c) * 0.5,
            (c + a) * 0.5,
            (a + b + c) / 3.0,
        ]);
    }
    targets
        .into_iter()
        .filter(|&target| {
            let from = eye(target);
            !mesh.occluded(&Ray::new(from, target - from), f32::INFINITY)
        })
        .count()
}

#[test]
fn no_ray_leaves_a_closed_mesh_between_two_triangles() {
    let mesh = smooth_sphere(0.7, 24, 40);
    mesh.check_closed().unwrap();
    assert!(mesh.signed_volume() > 0.0);
    let volume = 4.0 / 3.0 * f64::from(PI) * 0.7f64.powi(3);
    assert!((mesh.signed_volume() / volume - 1.0).abs() < 0.03);
    for inside in [Vec3::ZERO, Vec3::new(0.11, -0.23, 0.31)] {
        assert_eq!(leaks(&mesh, |_| inside), 0);
    }
}

#[test]
fn the_edge_report_counts_what_keeps_a_mesh_open() {
    let (positions, triangles) = sheet(3);
    let mesh = TriangleMesh::new(positions.clone(), triangles.clone(), 0).unwrap();
    let report = |boundary, non_manifold, misoriented| EdgeReport {
        boundary,
        non_manifold,
        misoriented,
    };
    assert_eq!(mesh.edges(), report(12, 0, 0));
    assert!(invalid_input(mesh.check_closed()).contains("boundary"));

    let (positions, mut triangles, _) = {
        let (p, n, t) = sphere(1.0, 6, 8);
        (p, t, n)
    };
    let closed = TriangleMesh::new(positions.clone(), triangles.clone(), 0).unwrap();
    assert_eq!(closed.edges(), report(0, 0, 0));
    triangles[5].swap(0, 1);
    let flipped = TriangleMesh::new(positions.clone(), triangles.clone(), 0).unwrap();
    assert_eq!(flipped.edges(), report(0, 0, 3));
    assert!(invalid_input(flipped.check_closed()).contains("opposite"));
    triangles.push(triangles[0]);
    let extra = TriangleMesh::new(positions, triangles, 0).unwrap();
    assert_eq!(extra.edges().non_manifold, 3);
    assert!(invalid_input(extra.check_closed()).contains("more than two"));

    // A seam with vertices of its own at the same positions is closed, also with -0.0.
    let (positions, _, triangles) = sphere(1.0, 6, 8);
    let mut split = Vec::new();
    let mut corners = Vec::new();
    for (t, triangle) in triangles.iter().enumerate() {
        for &i in triangle {
            let mut p = positions[i as usize];
            if t % 2 == 0 && p.x == 0.0 {
                p.x = -p.x;
            }
            split.push(p);
        }
        corners.push([0, 1, 2].map(|c| (3 * t + c) as u32));
    }
    let soup = TriangleMesh::new(split, corners, 0).unwrap();
    assert_eq!(soup.edges(), report(0, 0, 0));
}

#[test]
fn a_thin_shell_is_closed_and_faces_out() {
    let (positions, triangles) = sheet(5);
    let count = triangles.len();
    let sheet = TriangleMesh::new(positions.clone(), triangles, 4)
        .unwrap()
        .with_smooth_normals()
        .with_uvs(positions.iter().map(|p| Vec2::new(p.x, p.z)).collect())
        .unwrap()
        .with_tangents(vec![Vec3::Z; positions.len()])
        .unwrap();
    let shell = sheet.thin_shell(0.02).unwrap();
    shell.check_closed().unwrap();
    assert_eq!(shell.triangles().len(), 2 * count + 2 * 4 * 5);
    // The volume of a flat shell is its area times its thickness, and positive only if
    // every face looks out.
    assert!((shell.signed_volume() - 0.02).abs() < 1e-8);
    assert_eq!(shell.uvs().len(), shell.positions().len());
    assert_eq!(shell.tangents().len(), shell.positions().len());

    let top = shell
        .intersect(&Ray::new(Vec3::new(0.3, 1.0, 0.45), Vec3::NEG_Y), 10.0)
        .unwrap();
    assert_eq!(top.shading_normal, Vec3::Y);
    assert!((top.hit.position.y - 0.01).abs() < 1e-6);
    let below = shell
        .intersect(&Ray::new(Vec3::new(0.3, -1.0, 0.45), Vec3::Y), 10.0)
        .unwrap();
    assert_eq!(below.shading_normal, Vec3::NEG_Y);
    assert_eq!(below.triangle_id, top.triangle_id + count as u32);

    // In the plane of the sheet the rim is there to be seen, the open sheet is not.
    for (from, way, out) in [
        (Vec3::new(-1.0, 0.004, 0.37), Vec3::X, Vec3::NEG_X),
        (Vec3::new(2.0, -0.004, 0.37), Vec3::NEG_X, Vec3::X),
        (Vec3::new(0.37, 0.004, -1.0), Vec3::Z, Vec3::NEG_Z),
        (Vec3::new(0.37, -0.004, 2.0), Vec3::NEG_Z, Vec3::Z),
    ] {
        let ray = Ray::new(from, way);
        assert!(sheet.intersect(&ray, 10.0).is_none());
        let rim = shell.intersect(&ray, 10.0).unwrap();
        assert!(rim.hit.t > 0.99 && rim.hit.t < 1.01);
        assert_eq!((rim.geometric_normal, rim.shading_normal), (out, out));
    }

    invalid_input(sheet.thin_shell(0.0));
    invalid_input(sheet.thin_shell(-0.1));
    invalid_input(sheet.thin_shell(f32::NAN));
    invalid_input(sheet.thin_shell(f32::INFINITY));
    // Too thin to move a vertex at this distance, so the rim has no area.
    let far = positions.iter().map(|&p| p + Vec3::splat(100.0)).collect();
    let far = TriangleMesh::new(far, sheet.triangles().to_vec(), 0).unwrap();
    invalid_input(far.thin_shell(1e-9));
    // The same triangle on both sides of a fold, so that the normals at its corners
    // cancel.
    let both = vec![Vec3::ZERO, Vec3::X, Vec3::Z];
    let both = TriangleMesh::new(both, vec![[0, 1, 2], [0, 2, 1]], 0).unwrap();
    assert!(invalid_input(both.thin_shell(0.1)).contains("cancel"));
    // Two triangles that disagree.
    let fold = vec![Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::new(1.0, 0.0, 1.0)];
    let twisted = TriangleMesh::new(fold, vec![[0, 2, 1], [1, 3, 2]], 0).unwrap();
    invalid_input(twisted.thin_shell(0.1));
}

/// Silk that fell onto a ball and folded.
fn draped_silk() -> Cloth {
    let place = |uv: Vec2| Vec3::new(uv.x - 0.25, 0.32, uv.y - 0.25);
    let mut silk = Cloth::new(21, 21, Vec2::splat(0.5), Fabric::SILK, place).unwrap();
    let ball = |p: Vec3| SdfSample::new(sd_sphere(p, 0.3), 1);
    for _ in 0..12 {
        silk.step_with(
            &CpuRayonBackend::new(),
            ClothStep::default(),
            |_| Vec3::ZERO,
            ball,
        )
        .unwrap();
    }
    silk
}

#[test]
fn a_shell_of_draped_cloth_has_no_gap() {
    let silk = draped_silk();
    let (mesh, weave) = silk.refined_mesh_with_weave(2).unwrap();
    let sheet = TriangleMesh::from_cloth(&mesh, &weave, 2).unwrap();
    assert_eq!(sheet.uvs(), &weave.uvs[..]);
    assert!(sheet.edges().boundary > 0);
    let thickness = silk.fabric().thickness;
    let shell = sheet.thin_shell(thickness).unwrap();
    shell.check_closed().unwrap();
    assert!(shell.signed_volume() > 0.0);
    // Through every point of the sheet, from above, below and the sides.
    for eye in [
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(0.3, -3.0, 0.2),
        Vec3::new(2.5, 1.0, 0.4),
        Vec3::new(-0.3, 0.4, -2.5),
    ] {
        let mut targets = sheet.positions().to_vec();
        for &[a, b, c] in sheet.triangles() {
            let [a, b, c] = [a, b, c].map(|i| sheet.positions()[i as usize]);
            targets.extend([(a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5]);
        }
        // The border of the sheet may lie on the silhouette, where a shell is allowed
        // to pass by. Aim inward.
        let boundary: BTreeSet<_> = border(&sheet).into_iter().collect();
        let missed = targets
            .iter()
            .filter(|p| !boundary.contains(&p.to_array().map(f32::to_bits)))
            .filter(|&&p| !shell.occluded(&Ray::new(eye, p - eye), f32::INFINITY))
            .count();
        assert_eq!(missed, 0, "from {eye}");
    }
    // From inside the shell, half way between its faces, no ray gets out. Without the
    // rim, the rays along the sheet would.
    let ways: Vec<Vec3> = (0..27)
        .filter(|&i| i != 13)
        .map(|i| Vec3::new((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0)
        .collect();
    let mut escaped = 0;
    for &[a, b, c] in sheet.triangles() {
        let [a, b, c] = [a, b, c].map(|i| sheet.positions()[i as usize]);
        let inside = (a + b + c) / 3.0;
        let along = [a - inside, b - inside, c - inside];
        for &way in ways.iter().chain(&along) {
            escaped += usize::from(!shell.occluded(&Ray::new(inside, way), f32::INFINITY));
        }
    }
    assert_eq!(escaped, 0);
}

/// Bits of the vertices and edge midpoints on the border of an open sheet.
fn border(sheet: &TriangleMesh) -> Vec<[u32; 3]> {
    let mut edges = Vec::new();
    for t in sheet.triangles() {
        for side in 0..3 {
            let (a, b) = (t[side], t[(side + 1) % 3]);
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    let p = sheet.positions();
    let mut points = Vec::new();
    for (i, &(a, b)) in edges.iter().enumerate() {
        if (i == 0 || edges[i - 1] != (a, b)) && edges.get(i + 1) != Some(&(a, b)) {
            let (a, b) = (p[a as usize], p[b as usize]);
            points.extend([a, b, (a + b) * 0.5].map(|p| p.to_array().map(f32::to_bits)));
        }
    }
    points
}

/// Lambert shade with the mesh's own shadow of what a camera along -Z sees at `xy`.
fn lit(mesh: &TriangleMesh, xy: Vec2, light: Vec3, shadow: impl Fn(&MeshHit) -> bool) -> f32 {
    let ray = Ray::new(xy.extend(3.0), Vec3::NEG_Z);
    let hit = mesh.intersect(&ray, 10.0).unwrap();
    let facing = hit.shading_normal.dot(light).max(0.0);
    let shade = if facing > 0.0 && shadow(&hit) {
        0.0
    } else {
        facing
    };
    // The smooth sphere in the direction of the point.
    let truth = hit.hit.position.normalize().dot(light).max(0.0);
    (shade - truth).abs()
}

/// The largest difference to the smooth sphere over its visible disk, and the number of
/// samples that differ by more than 0.05.
fn terminator_error(
    mesh: &TriangleMesh,
    light: Vec3,
    shadow: impl Fn(&MeshHit) -> bool,
) -> (f32, usize) {
    let n = 160;
    let (mut worst, mut bad) = (0.0f32, 0);
    for row in 0..n {
        for column in 0..n {
            let xy = (Vec2::new(column as f32, row as f32) + 0.5) / n as f32 * 2.0 - 1.0;
            if xy.length() < 0.95 {
                let error = lit(mesh, xy, light, &shadow);
                worst = worst.max(error);
                bad += usize::from(error > 0.05);
            }
        }
    }
    (worst, bad)
}

#[test]
fn a_coarse_sphere_has_a_smooth_shadow_terminator() {
    let mesh = smooth_sphere(1.0, 16, 16);
    let reference = smooth_sphere(1.0, 256, 256);
    // Low suns across the view, so the terminator crosses the visible disk.
    for light in [
        Vec3::new(1.0, 0.07, 0.19),
        Vec3::new(1.0, 0.3, 0.05),
        Vec3::new(-0.4, 1.0, 0.1),
        Vec3::new(-0.7, -0.6, -0.2),
    ] {
        let light = light.normalize();
        // Starting off the flat triangle only, the facets shadow themselves.
        let (naive, naive_bad) = terminator_error(&mesh, light, |hit| {
            let start = hit.hit.position + hit.geometric_normal * 1e-5;
            mesh.occluded(&Ray::new(start, light), f32::INFINITY)
        });
        assert!(
            naive > 0.1 && naive_bad > 20,
            "{light}: {naive} {naive_bad}"
        );
        let (fixed, bad) =
            terminator_error(&mesh, light, |hit| mesh.shadowed(hit, light, f32::INFINITY));
        assert!(fixed < 0.05 && bad == 0, "{light}: {fixed} {bad}");
        // The same limit holds for a fine mesh.
        let (fine, _) = terminator_error(&reference, light, |hit| {
            reference.shadowed(hit, light, f32::INFINITY)
        });
        assert!(fine < 0.05, "{light}: {fine}");
    }
}

#[test]
fn a_shadow_origin_does_not_jump_over_a_second_layer() {
    // An octahedron shaded as a ball, so its face centres move far out.
    let mut positions = vec![
        Vec3::X,
        Vec3::Y,
        Vec3::Z,
        Vec3::NEG_X,
        Vec3::NEG_Y,
        Vec3::NEG_Z,
    ];
    let mut normals = positions.clone();
    let mut triangles = vec![[0, 1, 2]];
    let ray = Ray::new(Vec3::splat(3.0), Vec3::splat(-1.0));
    let light = Vec3::ONE.normalize();
    let open = TriangleMesh::new(positions.clone(), triangles.clone(), 0)
        .unwrap()
        .with_normals(normals.clone())
        .unwrap();
    let hit = open.intersect(&ray, 10.0).unwrap();
    let start = open.shadow_origin(&hit, light);
    assert!(start.length() > 0.9 && !open.shadowed(&hit, light, 10.0));
    let limited = open.clone().with_shadow_offset_limit(0.1).unwrap();
    let moved = limited.shadow_origin(&hit, light) - hit.hit.position;
    assert!(moved.length() > 0.09 && moved.length() < 0.101);
    // No move at all but off the triangle with a limit of zero.
    let still = open.clone().with_shadow_offset_limit(0.0).unwrap();
    assert!(still.shadow_origin(&hit, light).distance(hit.hit.position) < 1e-4);

    // A small patch above the face centre, below where the point would go.
    let centre = light * 0.7;
    let (u, v) = (
        Vec3::new(1.0, -1.0, 0.0).normalize(),
        Vec3::new(1.0, 1.0, -2.0).normalize(),
    );
    positions.extend([centre + u * 0.1, centre + v * 0.1, centre - (u + v) * 0.1]);
    normals.extend([Vec3::ZERO; 3]);
    triangles.push([6, 7, 8]);
    let covered = TriangleMesh::new(positions, triangles, 0)
        .unwrap()
        .with_normals(normals)
        .unwrap();
    let ray = Ray::new(Vec3::splat(1.0 / 3.0) + light * 0.01, -light);
    let hit = covered.intersect(&ray, 10.0).unwrap();
    assert_eq!(hit.triangle_id, 0);
    let start = covered.shadow_origin(&hit, light);
    assert!(start.dot(light) < 0.7);
    assert!(covered.shadowed(&hit, light, 10.0));
}

#[test]
fn a_shadow_ray_leaves_on_the_side_of_the_light() {
    let (positions, triangles) = sheet(2);
    let mesh = TriangleMesh::new(positions, triangles, 0)
        .unwrap()
        .with_smooth_normals();
    let ray = Ray::new(Vec3::new(0.3, 1.0, 0.3), Vec3::NEG_Y);
    let hit = mesh.intersect(&ray, 10.0).unwrap();
    for (light, up) in [
        (Vec3::new(0.3, 1.0, 0.0), true),
        (Vec3::new(0.3, -1.0, 0.0), false),
        // Grazing.
        (Vec3::new(1.0, 1e-4, 0.0), true),
    ] {
        let light = light.normalize();
        assert_eq!(mesh.shadow_origin(&hit, light).y > 0.0, up);
        assert!(!mesh.shadowed(&hit, light, f32::INFINITY), "{light}");
    }
}

fn band(wavelength: f32, rms: f32) -> WaveBand {
    WaveBand {
        wavelength,
        rms,
        width: 0.15,
        direction: Vec2::X,
        spread: 60.0,
    }
}

fn sea(rms: f32) -> Sea {
    let tile = SeaTile {
        texels: 128,
        edge: 61.0,
    };
    Sea::new(&[tile], &[band(8.0, rms)], f32::INFINITY, 11).unwrap()
}

fn grid(choppiness: f32, size: f32, cells: usize) -> WaveGrid {
    WaveGrid {
        origin: Vec2::new(3.0, -7.0),
        size: Vec2::splat(size),
        cells: [cells, cells],
        choppiness,
        fold_jacobian: 0.3,
        max_spray: 1000,
        surface_id: 5,
    }
}

#[test]
fn a_choppy_frame_keeps_the_height_and_adds_the_shift_and_its_derivatives() {
    let sea = sea(0.2);
    let plain = sea.at_time(2.5).unwrap();
    let choppy = sea.choppy_at_time(2.5).unwrap();
    assert_eq!(choppy.surface().max_height(), plain.max_height());
    let step = 1.0 / 64.0;
    let mut largest = 0.0f32;
    for i in 0..60 {
        let p = Vec2::new(i as f32 * 1.37, i as f32 * -0.91 + 2.0);
        let s = choppy.sample(p);
        assert_eq!(s.height.to_bits(), plain.height(p).to_bits());
        assert_eq!(s.slope, plain.slope(p));
        let (x, z) = (Vec2::X * step, Vec2::Y * step);
        let dx = (choppy.sample(p + x).shift - choppy.sample(p - x).shift) / (2.0 * step);
        let dz = (choppy.sample(p + z).shift - choppy.sample(p - z).shift) / (2.0 * step);
        assert!(dx.distance(s.shift_dx) < 0.01, "{p}: {dx} {}", s.shift_dx);
        assert!(dz.distance(s.shift_dz) < 0.01, "{p}: {dz} {}", s.shift_dz);
        // The shift is the gradient of a potential.
        assert!((s.shift_dz.x - s.shift_dx.y).abs() < 1e-3);
        largest = largest.max(s.shift.length());
    }
    assert!(largest > 0.1, "{largest}");
    let bad = choppy.sample(Vec2::new(f32::NAN, 0.0));
    assert!(bad.height.is_nan() && bad.shift == Vec2::ZERO);
    assert!(sea.choppy_at_time(f32::NAN).is_err());
}

#[test]
fn a_wave_moves_water_towards_its_crest() {
    // A shift by -A sin(kx) under a height of A cos(kx) has its derivative -k times it.
    let choppy = sea(0.2).choppy_at_time(1.0).unwrap();
    let (mut product, mut heights) = (0.0, 0.0);
    for i in 0..2000 {
        let p = Vec2::new(i as f32 * 0.61, i as f32 * 0.17);
        let s = choppy.sample(p);
        product += s.height * s.shift_dx.x;
        heights += s.height * s.height;
    }
    let k = TAU / 8.0;
    let ratio = product / heights;
    assert!((ratio / -k - 1.0).abs() < 0.15, "{ratio} {k}");
}

#[test]
fn without_choppiness_a_wave_mesh_is_the_height_field() {
    let choppy = sea(0.2).choppy_at_time(0.5).unwrap();
    let waves = wave_mesh(&choppy, grid(0.0, 10.0, 40)).unwrap();
    assert!(waves.jacobians.iter().all(|&j| j == 1.0));
    assert_eq!((waves.folding, waves.spray.len()), (0, 0));
    for (i, &p) in waves.mesh.positions().iter().enumerate() {
        let uv = waves.mesh.uvs()[i];
        let rest = Vec2::new(3.0, -7.0) + Vec2::splat(10.0) * uv;
        assert_eq!((p.x, p.z), (rest.x, rest.y));
        assert_eq!(p.y.to_bits(), choppy.surface().height(rest).to_bits());
        assert!(waves.mesh.normals()[i].y > 0.0);
    }
    assert_eq!(waves.mesh.triangles().len(), 2 * 40 * 40);
    let hit = waves
        .mesh
        .intersect(&Ray::new(Vec3::new(8.0, 9.0, -2.0), Vec3::NEG_Y), 20.0)
        .unwrap();
    assert!(hit.geometric_normal.y > 0.0 && hit.hit.surface_id == 5);
    assert!(hit.tangent.unwrap().x > 0.9);
}

#[test]
fn the_jacobian_is_that_of_the_moved_grid() {
    let choppy = sea(0.3).choppy_at_time(4.0).unwrap();
    let cells = 800;
    let waves = wave_mesh(&choppy, grid(0.9, 20.0, cells)).unwrap();
    let p = waves.mesh.positions();
    let cell = 20.0 / cells as f32;
    for row in (1..cells).step_by(37) {
        for column in (1..cells).step_by(41) {
            let at = |c: usize, r: usize| p[r * (cells + 1) + c];
            let x = (at(column + 1, row) - at(column - 1, row)) / (2.0 * cell);
            let z = (at(column, row + 1) - at(column, row - 1)) / (2.0 * cell);
            let measured = x.x * z.z - x.z * z.x;
            let given = waves.jacobians[row * (cells + 1) + column];
            assert!((measured - given).abs() < 0.02, "{measured} {given}");
        }
    }
}

/// Mean curvature of the profile along x at its highest and lowest points.
fn curvatures(waves: &WaveMesh, cells: usize, level: f32) -> (f32, f32) {
    let p = waves.mesh.positions();
    let (mut crest, mut trough) = ((0.0, 0), (0.0, 0));
    for row in p.chunks(cells + 1) {
        for w in row.windows(3) {
            let [a, b, c] = [w[0], w[1], w[2]];
            let (first, second) = ((b.y - a.y) / (b.x - a.x), (c.y - b.y) / (c.x - b.x));
            let curvature = (2.0 * (second - first) / (c.x - a.x)).abs();
            if b.y > a.y && b.y >= c.y && b.y > level {
                crest = (crest.0 + curvature, crest.1 + 1);
            }
            if b.y < a.y && b.y <= c.y && b.y < -level {
                trough = (trough.0 + curvature, trough.1 + 1);
            }
        }
    }
    assert!(crest.1 > 100 && trough.1 > 100);
    (crest.0 / crest.1 as f32, trough.0 / trough.1 as f32)
}

#[test]
fn choppy_crests_are_sharper_than_troughs() {
    let rms = 0.25;
    let choppy = sea(rms).choppy_at_time(3.0).unwrap();
    let cells = 500;
    let flat = wave_mesh(&choppy, grid(0.0, 40.0, cells)).unwrap();
    let (crest, trough) = curvatures(&flat, cells, rms);
    assert!((crest / trough - 1.0).abs() < 0.15, "{crest} {trough}");
    let sharp = wave_mesh(&choppy, grid(0.8, 40.0, cells)).unwrap();
    let (crest, trough) = curvatures(&sharp, cells, rms);
    assert!(crest > 1.5 * trough, "{crest} {trough}");
}

#[test]
fn small_jacobians_lie_on_the_crests() {
    let rms = 0.7;
    let choppy = sea(rms).choppy_at_time(3.0).unwrap();
    let waves = wave_mesh(&choppy, grid(0.8, 40.0, 400)).unwrap();
    let low: Vec<_> = waves
        .mesh
        .positions()
        .iter()
        .zip(&waves.jacobians)
        .filter(|(_, &j)| j < 0.3)
        .map(|(p, _)| p.y)
        .collect();
    assert!(low.len() > 100, "{}", low.len());
    let mean = low.iter().sum::<f32>() / low.len() as f32;
    let above = low.iter().filter(|&&y| y > 0.0).count();
    assert!(mean > rms, "{mean}");
    assert!(above * 100 > low.len() * 99, "{above} of {}", low.len());

    assert_eq!(waves.folding, low.len());
    assert_eq!(waves.spray.len(), 1000.min(low.len()));
    assert!(waves
        .spray
        .windows(2)
        .all(|s| s[0].jacobian <= s[1].jacobian));
    let smallest = waves.jacobians.iter().copied().fold(f32::MAX, f32::min);
    assert_eq!(waves.spray[0].jacobian, smallest);
    let few = wave_mesh(
        &choppy,
        WaveGrid {
            max_spray: 3,
            ..grid(0.8, 40.0, 400)
        },
    )
    .unwrap();
    assert_eq!(few.spray.len(), 3);
    assert_eq!(few.folding, waves.folding);
}

#[test]
fn folded_water_stays_finite() {
    let choppy = sea(1.2).choppy_at_time(1.0).unwrap();
    for choppiness in [1.0, 2.5, 4.0] {
        let waves = wave_mesh(&choppy, grid(choppiness, 24.0, 240)).unwrap();
        assert!(waves.jacobians.iter().any(|&j| j < 0.0), "{choppiness}");
        assert!(waves.mesh.positions().iter().all(|p| p.is_finite()));
        assert!(waves.mesh.normals().iter().all(|n| n.is_finite()));
        // Water that leans over shows its underside.
        assert!(waves.mesh.normals().iter().any(|n| n.y < 0.0));
        for i in 0..400 {
            let from = Vec3::new(4.0 + (i % 20) as f32, 20.0, -6.0 + (i / 20) as f32);
            if let Some(hit) = waves.mesh.intersect(&Ray::new(from, Vec3::NEG_Y), 100.0) {
                assert!(hit.shading_normal.is_finite() && hit.geometric_normal.is_finite());
                let light = Vec3::new(1.0, 0.1, 0.0).normalize();
                assert!(waves.mesh.shadow_origin(&hit, light).is_finite());
            }
        }
    }
    // Water without a wave.
    let still = sea(0.0).choppy_at_time(1.0).unwrap();
    let waves = wave_mesh(&still, grid(4.0, 5.0, 10)).unwrap();
    assert!(waves.jacobians.iter().all(|&j| j == 1.0));
    assert!(waves.mesh.positions().iter().all(|p| p.y == 0.0));
    assert!(waves.mesh.normals().iter().all(|&n| n == Vec3::Y));
}

#[test]
fn grazing_rays_find_no_hole_in_the_waves() {
    let choppy = sea(0.25).choppy_at_time(3.0).unwrap();
    let waves = wave_mesh(&choppy, grid(0.8, 80.0, 800)).unwrap();
    let height = choppy.surface().max_height();
    let slope = 2.0f32.to_radians().tan();
    // The ray drops from above all crests to below all troughs inside the region.
    let run = 2.0 * (height + 0.01) / slope;
    assert!(run < 70.0, "{height}");
    let mut hits = 0;
    for i in 0..4000 {
        let across = -3.0 + (i % 400) as f32 * 0.18;
        let start = 6.0 + (i / 400) as f32 * (70.0 - run) / 10.0;
        let ray = Ray::new(
            Vec3::new(start, height + 0.01, across),
            Vec3::new(1.0, -slope, 0.0),
        );
        hits += usize::from(waves.mesh.intersect(&ray, 2.0 * run).is_some());
    }
    assert_eq!(hits, 4000);
}

#[test]
fn wave_meshes_have_limits() {
    let choppy = sea(0.2).choppy_at_time(0.0).unwrap();
    let base = grid(0.8, 10.0, 8);
    assert!(wave_mesh(&choppy, base).is_ok());
    assert!(wave_mesh(
        &choppy,
        WaveGrid {
            max_spray: MAX_SPRAY,
            ..base
        }
    )
    .is_ok());
    for cells in [
        [0, 8],
        [8, 0],
        [MAX_WAVE_CELLS + 1, 1],
        [1 << 12, 1 << 11],
        [usize::MAX, usize::MAX],
    ] {
        invalid_input(wave_mesh(&choppy, WaveGrid { cells, ..base }));
    }
    for choppiness in [-0.1, 4.1, f32::NAN, f32::INFINITY] {
        invalid_input(wave_mesh(&choppy, WaveGrid { choppiness, ..base }));
    }
    for size in [Vec2::ZERO, Vec2::new(-1.0, 1.0), Vec2::new(1.0, f32::NAN)] {
        invalid_input(wave_mesh(&choppy, WaveGrid { size, ..base }));
    }
    for origin in [Vec2::new(f32::NAN, 0.0), Vec2::new(0.0, 2e6)] {
        invalid_input(wave_mesh(&choppy, WaveGrid { origin, ..base }));
    }
    invalid_input(wave_mesh(
        &choppy,
        WaveGrid {
            fold_jacobian: f32::NAN,
            ..base
        },
    ));
    invalid_input(wave_mesh(
        &choppy,
        WaveGrid {
            max_spray: MAX_SPRAY + 1,
            ..base
        },
    ));
}

/// Everything that the mesh code computes, as bits.
fn fingerprint() -> Vec<u32> {
    let backend = CpuRayonBackend::new();
    let choppy = sea(0.6).choppy_at_time_with(&backend, 2.0).unwrap();
    // More vertices than one run of the tree build.
    let waves = wave_mesh_with(&backend, &choppy, grid(1.2, 30.0, 200)).unwrap();
    let mut bits = Vec::new();
    let mut vectors = |list: &[Vec3]| {
        bits.extend(list.iter().flat_map(|v| v.to_array().map(f32::to_bits)));
    };
    vectors(waves.mesh.positions());
    vectors(waves.mesh.normals());
    vectors(waves.mesh.tangents());
    bits.extend(waves.jacobians.iter().map(|j| j.to_bits()));
    bits.extend(waves.spray.iter().map(|s| s.jacobian.to_bits()));

    let (mesh, weave) = draped_silk().refined_mesh_with_weave(3).unwrap();
    let shell = TriangleMesh::from_cloth(&mesh, &weave, 2)
        .unwrap()
        .thin_shell(3e-4)
        .unwrap();
    bits.extend(shell.triangles().iter().flatten());
    bits.extend(
        shell
            .positions()
            .iter()
            .flat_map(|v| v.to_array().map(f32::to_bits)),
    );
    let light = Vec3::new(1.0, 0.4, 0.2).normalize();
    for (mesh, centre, reach) in [
        (&waves.mesh, Vec3::new(18.0, 0.0, 8.0), 14.0),
        (&shell, Vec3::ZERO, 0.3),
    ] {
        for i in 0..900 {
            let target = centre
                + Vec3::new((i % 30) as f32 - 14.5, 0.0, (i / 30) as f32 - 14.5) * reach / 15.0;
            let eye = centre + Vec3::new(0.1, reach, reach * 0.5);
            let Some(hit) = mesh.intersect(&Ray::new(eye, target - eye), f32::INFINITY) else {
                bits.push(u32::MAX);
                continue;
            };
            let start = mesh.shadow_origin(&hit, light);
            bits.extend([hit.hit.t.to_bits(), hit.triangle_id]);
            bits.extend(hit.shading_normal.to_array().map(f32::to_bits));
            bits.extend(start.to_array().map(f32::to_bits));
            bits.push(u32::from(mesh.shadowed(&hit, light, f32::INFINITY)));
        }
    }
    bits
}

#[test]
fn every_thread_count_gives_the_same_bits() {
    let results: Vec<_> = [1, 4, 11]
        .map(|threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(fingerprint)
        })
        .into();
    assert!(results[0].len() > 100_000);
    assert!(results[0] == results[1] && results[0] == results[2]);
}

struct MeshScene(TriangleMesh);

impl Scene for MeshScene {
    fn name(&self) -> &'static str {
        "mesh_test"
    }

    fn description(&self) -> &'static str {
        "a coarse ball and its own shadow"
    }

    fn camera(&self, _: f32) -> Camera {
        Camera::look_at(Vec3::new(0.0, 0.6, 3.0), Vec3::ZERO, Vec3::Y, 45.0)
    }

    fn trace_primary(&self, ray: &Ray, _: f32) -> Option<Hit> {
        self.0.intersect(ray, 100.0).map(|hit| hit.hit)
    }

    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time: f32) -> Vec3 {
        Vec3::new(0.9, 0.6, 0.3) * self.shade_clay(ray, hit, time)
    }

    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, _: f32) -> f32 {
        let light = Vec3::new(1.0, 0.5, 0.2).normalize();
        match hit.and_then(|_| self.0.intersect(ray, 100.0)) {
            None => 0.2,
            Some(hit) if self.0.shadowed(&hit, light, f32::INFINITY) => 0.05,
            Some(hit) => 0.05 + 0.8 * hit.shading_normal.dot(light).max(0.0),
        }
    }
}

#[test]
fn beauty_and_clay_see_the_same_mesh() {
    let scene = MeshScene(smooth_sphere(1.0, 16, 16));
    let cfg = RenderConfig {
        width: 160,
        height: 90,
        frame: 0,
        fps: 30,
        samples: 2,
    };
    let out = render_dual(&scene, &CpuRayonBackend::new(), cfg);
    let qa = QaReport::evaluate(scene.name(), 0, &out);
    assert!(qa.pass, "{}", qa.to_json());
    assert_eq!(qa.geometry_parity_mismatch_px, 0);
    assert_eq!(qa.clay_max_chroma_diff, 0);
    let again = render_dual(&scene, &CpuRayonBackend::new(), cfg);
    assert_eq!(out.geometry_hash, again.geometry_hash);
    assert_eq!(out.beauty.rgb, again.beauty.rgb);
}

#[test]
fn a_shadow_ray_does_not_start_beyond_a_layer_closer_than_the_lift() {
    let corners = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut positions = corners.to_vec();
    positions.extend(corners.map(|p| p + Vec3::Z * 1e-6));
    let plain = TriangleMesh::new(positions, vec![[0, 1, 2], [3, 4, 5]], 0).unwrap();
    let smooth = plain.clone().with_normals(vec![Vec3::Z; 6]).unwrap();
    // From below, so the hit is on the lower triangle and the other one hides the light.
    let ray = Ray::new(Vec3::new(0.25, 0.25, -1.0), Vec3::Z);
    for mesh in [plain, smooth] {
        let hit = mesh.intersect(&ray, 10.0).unwrap();
        assert_eq!(hit.triangle_id, 0);
        for light in [Vec3::Z, Vec3::new(0.1, 0.1, 1.0).normalize()] {
            let start = mesh.shadow_origin(&hit, light);
            assert!(start.z > 0.0 && start.z < 1e-6, "{start}");
            assert!(mesh.shadowed(&hit, light, f32::INFINITY), "{light}");
        }
    }
}

#[test]
fn a_thin_shell_refuses_sheets_that_it_cannot_close() {
    // Two triangles that touch in one point only. Their rims share the edge through it.
    let positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::NEG_X, Vec3::NEG_Y];
    let sheet = TriangleMesh::new(positions, vec![[0, 1, 2], [0, 3, 4]], 0).unwrap();
    invalid_input(sheet.thin_shell(0.1));

    // Two parallel sheets as far apart as the shell is thick, so that their sides meet.
    let corners = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut positions = corners.to_vec();
    positions.extend(corners.map(|p| p + Vec3::Z * 0.5));
    let sheet = TriangleMesh::new(positions, vec![[0, 1, 2], [3, 4, 5]], 0).unwrap();
    invalid_input(sheet.thin_shell(0.5));
    sheet.thin_shell(0.1).unwrap().check_closed().unwrap();
}

#[test]
fn a_needle_of_still_water_keeps_both_triangles() {
    let water = WaveGrid {
        origin: Vec2::ZERO,
        size: Vec2::new(1e-8, 1.0),
        ..grid(0.0, 1.0, 1)
    };
    let still = sea(0.0).choppy_at_time(0.0).unwrap();
    let wave = wave_mesh(&still, water).unwrap();
    assert_eq!(wave.mesh.triangles().len(), 2);
    for (x, z) in [(0.2e-8, 0.3), (0.8e-8, 0.7)] {
        let ray = Ray::new(Vec3::new(x, 1.0, z), Vec3::NEG_Y);
        assert!(wave.mesh.intersect(&ray, 10.0).is_some(), "{x} {z}");
    }
}

#[test]
fn a_needle_is_a_triangle_and_a_line_is_not() {
    let needle = vec![
        Vec3::ZERO,
        Vec3::X * 1e-8,
        Vec3::Z,
        Vec3::new(1e-8, 0.0, 1.0),
    ];
    // The second triangle has its narrow angle at the first corner.
    TriangleMesh::new(needle, vec![[0, 2, 1], [1, 2, 3]], 0).unwrap();
    let line = vec![Vec3::ZERO, Vec3::X * 1e-8, Vec3::X];
    for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
        let flat = TriangleMesh::new(line.clone(), vec![order], 0);
        invalid_input(flat);
    }
}

#[test]
fn a_second_side_of_a_sliver_is_not_another_layer() {
    // Found with random triangles: the rounding of the hit point alone lifted it far enough
    // below the thin triangle that a second side of it looked like a layer above.
    let v = |bits: [u32; 3]| Vec3::from_array(bits.map(f32::from_bits));
    let corners = vec![
        v([0x3a6b_612a, 0xb9dc_26b9, 0x3a2f_e5a6]),
        v([0xba01_7161, 0x3942_cb75, 0xba50_4bf8]),
        v([0xba07_16cd, 0x3959_cf7e, 0xba55_e479]),
    ];
    let from = v([0x3ad1_2a02, 0xba2a_b8d1, 0xb789_a270]);
    let to = v([0x3a0d_daee, 0xb98a_2814, 0x399a_e048]);
    let light = v([0x3f40_64a3, 0x3ea8_f825, 0x3f12_3ae4]);
    let ray = Ray::new(from, to - from);
    let origin = |triangles: Vec<[u32; 3]>| {
        let mesh = TriangleMesh::new(corners.clone(), triangles, 0).unwrap();
        let hit = mesh.intersect(&ray, f32::INFINITY).unwrap();
        assert_eq!(hit.triangle_id, 0);
        mesh.shadow_origin(&hit, light)
    };
    let alone = origin(vec![[0, 1, 2]]);
    assert_eq!(origin(vec![[0, 1, 2], [1, 0, 2], [2, 1, 0]]), alone);
}
