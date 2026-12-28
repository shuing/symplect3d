//! Exact screen motion from one frame to the next, computed from the scene instead of
//! estimated from the pictures.
//!
//! The ray through the centre of each pixel is traced as in a render with 1 sample per pixel.
//! [Scene::position_at] moves its hit to the time of the next frame, and the camera of that
//! frame projects it. A second ray from that camera tells whether the point is still visible.
//!
//! The motion is that of surface points. Shadows, highlights, fog, clouds and dither move on
//! their own, and motion blur does not change the result, which belongs to the time of the
//! frame. A camera that jumps between the two frames still gives correct motion.

use std::io::{self, ErrorKind, Write};
use std::path::Path;

use glam::{Vec2, Vec3};

use crate::backend::ComputeBackend;
use crate::math::Ray;
use crate::output::replace_file;
use crate::render::{Region, RenderConfig, RenderOptions, SampleId, Scene, SceneFrame};
use crate::sdf::Hit;

/// Both components of the flow of a pixel without one, the unknown value of `.flo` files.
/// Readers of that format treat magnitudes above 1e9 as unknown.
const UNKNOWN: f32 = 1e10;
const UNKNOWN_ABOVE: f32 = 1e9;

/// Largest difference along the ray between the predicted point and the surface that the next
/// frame shows: this many metres plus [TOLERANCE_PER_M] of the distance. Sphere tracing in the
/// built-in scenes stops less than 4 mm from a surface, which is further along a grazing ray,
/// so a much smaller limit would call visible points hidden. Parts with the same ID that are
/// closer than this behind one another are not told apart.
const TOLERANCE_M: f32 = 0.005;
const TOLERANCE_PER_M: f32 = 0.002;

const BATCH: usize = 64;

/// What the next frame shows of the point of a pixel. The number of a variant is its grey
/// value in [MotionField::save_visibility_png].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Visibility {
    /// The ray hit nothing, or the scene cannot tell where the point goes.
    Unknown = 0,
    /// The point leaves the picture or is no longer in front of the camera.
    Outside = 64,
    /// Something else is in front of it, or its surface is gone.
    Hidden = 128,
    /// The next frame shows it.
    Visible = 255,
}

/// Motion of every pixel of a frame or region, row by row.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MotionField {
    pub width: u32,
    pub height: u32,
    /// Position in the next frame minus the centre of the pixel, in pixels, X to the right
    /// and Y down. Both are 1e10 if the point has no position in the next frame. Points that
    /// are hidden or outside the picture in front of the camera keep their motion.
    pub flow: Vec<Vec2>,
    pub visibility: Vec<Visibility>,
    /// ID of the surface at the centre of each pixel, 0 for a miss. This can differ from
    /// [crate::render::PixelGeometry], which holds the first sample.
    pub surface_id: Vec<u16>,
}

impl MotionField {
    fn validate(&self) -> io::Result<()> {
        let pixels = u64::from(self.width) * u64::from(self.height);
        let lengths = [
            self.flow.len(),
            self.visibility.len(),
            self.surface_id.len(),
        ];
        if pixels == 0 || lengths.iter().any(|&n| n as u64 != pixels) {
            return Err(invalid("motion buffers do not match the dimensions"));
        }
        Ok(())
    }

    /// Writes [Self::flow] as a Middlebury `.flo` file, which OpenCV reads with
    /// `readOpticalFlow`. The file replaces `path` as in
    /// [crate::render::ImageBuffer::save_png].
    pub fn save_flo<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        self.validate()?;
        replace_file(path.as_ref(), |writer| {
            writer.write_all(b"PIEH")?;
            // Both fit: [RenderConfig::validate] limits each side to 32768.
            writer.write_all(&self.width.to_le_bytes())?;
            writer.write_all(&self.height.to_le_bytes())?;
            for flow in &self.flow {
                writer.write_all(&flow.x.to_le_bytes())?;
                writer.write_all(&flow.y.to_le_bytes())?;
            }
            Ok(())
        })
    }

    /// Writes [Self::visibility] as an 8-bit grey PNG with the values of [Visibility].
    pub fn save_visibility_png<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        self.validate()?;
        let bytes: Vec<u8> = self.visibility.iter().map(|&v| v as u8).collect();
        self.save_grey(path.as_ref(), png::BitDepth::Eight, &bytes)
    }

    /// Writes [Self::surface_id] as a 16-bit grey PNG.
    pub fn save_surface_id_png<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        self.validate()?;
        let bytes: Vec<u8> = self
            .surface_id
            .iter()
            .flat_map(|id| id.to_be_bytes())
            .collect();
        self.save_grey(path.as_ref(), png::BitDepth::Sixteen, &bytes)
    }

    fn save_grey(&self, path: &Path, depth: png::BitDepth, bytes: &[u8]) -> io::Result<()> {
        replace_file(path, |writer| {
            let mut encoder = png::Encoder::new(writer, self.width, self.height);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(depth);
            let mut png_writer = encoder.write_header().map_err(io::Error::other)?;
            png_writer
                .write_image_data(bytes)
                .map_err(io::Error::other)?;
            png_writer.finish().map_err(io::Error::other)
        })
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

fn bad_scene(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

/// Motion from frame `cfg.frame` to the next one, for the whole frame or for `region` of it.
/// [RenderConfig::samples] is checked but does not change the result, which has the same bits
/// at any thread count. A pixel with a known motion needs a second primary ray.
///
/// Returns [ErrorKind::InvalidInput] for an invalid configuration or region, or if there is
/// no next frame number, and [ErrorKind::InvalidData] if the scene returns values that are
/// not finite.
pub fn try_render_motion<S: Scene + ?Sized, B: ComputeBackend + ?Sized>(
    scene: &S,
    backend: &B,
    cfg: RenderConfig,
    region: Option<Region>,
) -> io::Result<MotionField> {
    RenderOptions {
        region,
        ..Default::default()
    }
    .validate(&cfg)?;
    let next = RenderConfig {
        frame: cfg
            .frame
            .checked_add(1)
            .ok_or_else(|| invalid("the last u32 frame has no next frame"))?,
        ..cfg
    };
    let region = region.unwrap_or(Region {
        x: 0,
        y: 0,
        width: cfg.width,
        height: cfg.height,
    });
    let pass = Pass {
        scene,
        cfg,
        next,
        now: scene.prepare_frame(cfg)?,
        then: scene.prepare_frame(next)?,
    };
    let w = region.width as usize;
    let pixels = w * region.height as usize;
    let mut field = MotionField {
        width: region.width,
        height: region.height,
        flow: vec![Vec2::splat(UNKNOWN); pixels],
        visibility: vec![Visibility::Unknown; pixels],
        surface_id: vec![0; pixels],
    };
    let mut rows: Vec<_> = field
        .flow
        .chunks_exact_mut(w)
        .zip(field.visibility.chunks_exact_mut(w))
        .zip(field.surface_id.chunks_exact_mut(w))
        .collect();
    backend.try_for_each_mut(&mut rows, |y, ((flow, visibility), surface_id)| {
        let py = region.y + y as u32;
        for start in (0..w).step_by(BATCH) {
            let end = w.min(start + BATCH);
            pass.trace(
                region.x + start as u32,
                py,
                Row {
                    flow: &mut flow[start..end],
                    visibility: &mut visibility[start..end],
                    surface_id: &mut surface_id[start..end],
                },
            )?;
        }
        Ok::<_, io::Error>(())
    })?;
    Ok(field)
}

/// The two frames of a motion pass.
struct Pass<'a, S: ?Sized> {
    scene: &'a S,
    cfg: RenderConfig,
    next: RenderConfig,
    now: Box<dyn SceneFrame + 'a>,
    then: Box<dyn SceneFrame + 'a>,
}

/// Consecutive pixels of one row.
struct Row<'a> {
    flow: &'a mut [Vec2],
    visibility: &'a mut [Visibility],
    surface_id: &'a mut [u16],
}

/// A point that the next frame may show.
struct Query {
    pixel: usize,
    surface_id: u16,
    distance: f32,
}

fn check(hit: &Hit) -> io::Result<()> {
    if !hit.t.is_finite() || hit.t < 0.0 || !hit.position.is_finite() || !hit.normal.is_finite() {
        return Err(bad_scene("invalid primary hit"));
    }
    Ok(())
}

impl<S: Scene + ?Sized> Pass<'_, S> {
    fn trace(&self, x: u32, y: u32, row: Row) -> io::Result<()> {
        let RenderConfig { width, height, .. } = self.cfg;
        let (from, to) = (self.cfg.time_sec(), self.next.time_sec());
        let camera = self.scene.camera(from);
        let next_camera = self.scene.camera(to);
        let ids: Vec<_> = (x..x + row.flow.len() as u32)
            .map(|x| SampleId { x, y, sample: 0 })
            .collect();
        let rays: Vec<_> = ids
            .iter()
            .map(|id| camera.ray(id.x, y, width, height, (0.5, 0.5)))
            .collect();
        if !rays.iter().all(Ray::is_finite) {
            return Err(bad_scene("non-finite camera ray"));
        }
        let mut hits = vec![None; rays.len()];
        self.now.trace_samples(&rays, &ids, &mut hits);

        let mut queries = Vec::new();
        let mut back = Vec::new();
        for (pixel, hit) in hits.iter().enumerate() {
            let Some(hit) = hit else { continue };
            check(hit)?;
            row.surface_id[pixel] = hit.surface_id;
            let Some(point) = self.scene.position_at(hit, from, to) else {
                continue;
            };
            if !point.is_finite() {
                return Err(bad_scene("non-finite position in the next frame"));
            }
            row.visibility[pixel] = Visibility::Outside;
            let Some(seen) = next_camera.project(point, width, height) else {
                continue;
            };
            let flow = seen.truncate() - Vec2::new(ids[pixel].x as f32 + 0.5, y as f32 + 0.5);
            if flow.abs().max_element() >= UNKNOWN_ABOVE {
                continue;
            }
            row.flow[pixel] = flow;
            let inside = seen.x >= 0.0 && seen.y >= 0.0;
            if !(inside && seen.x < width as f32 && seen.y < height as f32) {
                continue;
            }
            let way: Vec3 = point - next_camera.position;
            let distance = way.length();
            let ray = Ray {
                origin: next_camera.position,
                dir: way / distance,
            };
            if !ray.is_finite() {
                return Err(bad_scene("non-finite camera ray"));
            }
            row.visibility[pixel] = Visibility::Hidden;
            queries.push(Query {
                pixel,
                surface_id: hit.surface_id,
                distance,
            });
            back.push(ray);
        }

        let mut seen = vec![None; back.len()];
        self.then.trace_batch(&back, &mut seen);
        for (query, hit) in queries.iter().zip(&seen) {
            let Some(hit) = hit else { continue };
            check(hit)?;
            let tolerance = TOLERANCE_M + TOLERANCE_PER_M * query.distance;
            if hit.surface_id == query.surface_id && (hit.t - query.distance).abs() <= tolerance {
                row.visibility[query.pixel] = Visibility::Visible;
            }
        }
        Ok(())
    }
}
