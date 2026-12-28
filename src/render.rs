//! Dual-pass Beauty & Clay renderer guaranteeing exact 0 px geometry parity
//! and 0 chroma offset neutral grey Clay, with 1-frame hard-cut timeline support.

use std::io::{self, ErrorKind, Write};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use glam::{DVec3, Vec3};

use crate::backend::{try_for_each_in_order, ComputeBackend};
use crate::camera::Camera;
use crate::color::{BlockQuantizer, Lanes, BLOCK};
use crate::math::Ray;
use crate::output::replace_file;
use crate::sdf::Hit;

/// Which pass(es) to output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPass {
    Beauty,
    Clay,
    Both,
    Split,
    /// One image per frame selected by a [TimelineSchedule].
    Timeline,
}

/// 1-frame hard-cut Beauty <=> Clay schedule (e.g. Clay windows at [240..390) and [630..750)).
#[derive(Debug, Clone)]
pub struct TimelineSchedule {
    pub fps: u32,
    pub total_frames: u32,
    /// Inclusive-start, exclusive-end frame ranges rendered as Clay.
    pub clay_windows: Vec<(u32, u32)>,
}

impl TimelineSchedule {
    pub fn default_30s() -> Self {
        Self::for_fps(30).expect("30 fps fits the 30-second schedule")
    }

    /// A 30-second sequence with Clay from 8 to 13 and 21 to 25 seconds.
    /// Window ends are exclusive, including when rendering a subsequence.
    pub fn for_fps(fps: u32) -> Option<Self> {
        if fps == 0 {
            return None;
        }
        Some(Self {
            fps,
            total_frames: fps.checked_mul(30)?,
            clay_windows: vec![(8 * fps, 13 * fps), (21 * fps, 25 * fps)],
        })
    }

    /// Returns true if frame is a Clay frame, false for Beauty.
    /// Transitions occur cleanly in 1 frame (hard cut, zero cross-fade).
    #[inline]
    pub fn is_clay_frame(&self, frame: u32) -> bool {
        self.clay_windows
            .iter()
            .any(|&(start, end)| frame >= start && frame < end)
    }

    /// Frame timestamp in seconds.
    #[inline]
    pub fn time_sec(&self, frame: u32) -> f32 {
        frame as f32 / self.fps.max(1) as f32
    }
}

/// First sample of each pixel, shared identically by Beauty and Clay.
/// Misses use zero for both fields. Other samples contribute to RGB only.
#[derive(Debug, Clone, Copy, Default)]
pub struct PixelGeometry {
    pub surface_id: u16,
    pub depth: f32,
}

/// Rendered 8-bit RGB image buffer.
#[derive(Debug, Clone)]
pub struct ImageBuffer {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB8 bytes (len == width * height * 3).
    pub rgb: Vec<u8>,
}

impl ImageBuffer {
    /// Allocates a black image. Use [Self::try_new] for untrusted dimensions.
    pub fn new(width: u32, height: u32) -> Self {
        Self::try_new(width, height).expect("invalid RGB image size")
    }

    pub fn try_new(width: u32, height: u32) -> io::Result<Self> {
        let pixels = pixel_count(width, height)?;
        Ok(Self {
            width,
            height,
            rgb: vec![0; pixels * 3],
        })
    }

    pub(crate) fn validate(&self) -> io::Result<()> {
        if self.rgb.len() != pixel_count(self.width, self.height)? * 3 {
            return Err(invalid("RGB length does not match the image dimensions"));
        }
        Ok(())
    }

    /// Writes the RGB8 buffer as a lossless PNG file.
    ///
    /// A new or regular file appears at `path` only when it is complete. Links, devices, files
    /// with several hard links or with another owner or group, and files beside which no
    /// temporary file can be created are written in place, so a failure can leave a partial
    /// file. A replaced file keeps its permission bits, but not its access control list or
    /// extended attributes. If the rename fails, the error names the `.symplect3d-*.tmp` file
    /// that may hold the new contents.
    pub fn save_png<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        self.validate()?;
        // Streamed rather than through encode_png, which would hold a second compressed copy.
        replace_file(path.as_ref(), |writer| self.write_png(writer))
    }

    /// Compresses the image into the bytes that [Self::save_png] writes, without touching the
    /// file system. Several images can be compressed at the same time and then written in a
    /// chosen order. The result holds the whole PNG in memory.
    pub fn encode_png(&self) -> io::Result<EncodedPng> {
        self.validate()?;
        let mut bytes = Vec::new();
        self.write_png(&mut bytes)?;
        Ok(EncodedPng { bytes })
    }

    /// The buffer must be valid.
    fn write_png(&self, writer: impl Write) -> io::Result<()> {
        let mut encoder = png::Encoder::new(writer, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut png_writer = encoder.write_header().map_err(io::Error::other)?;
        png_writer
            .write_image_data(&self.rgb)
            .map_err(io::Error::other)?;
        png_writer.finish().map_err(io::Error::other)
    }
}

/// A compressed PNG in memory, made by [ImageBuffer::encode_png].
#[derive(Debug, Clone)]
pub struct EncodedPng {
    bytes: Vec<u8>,
}

impl EncodedPng {
    /// Writes the PNG with the guarantees and exceptions of [ImageBuffer::save_png].
    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        replace_file(path.as_ref(), |writer| writer.write_all(&self.bytes))
    }
}

/// Paired Beauty + Clay render output with shared exact geometry buffer and hash.
#[derive(Debug, Clone)]
pub struct DualRenderOutput {
    pub beauty: ImageBuffer,
    pub clay: ImageBuffer,
    pub geometry: Vec<PixelGeometry>,
    pub geometry_hash: u64,
}

/// What [try_render_layers] renders: the pair and the images that [RenderOptions] asks for.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RenderLayers {
    /// The output of [try_render_with] without the extra images.
    pub pair: DualRenderOutput,
    /// Clay of what lies behind transparent first surfaces, asked for with
    /// [RenderOptions::clay_behind]. Every sample without a value of
    /// [SceneFrame::shade_clay_behind] counts with its normal Clay. `None` if it was not
    /// asked for, or if no sample of the rendered region returned a value. The image would
    /// then have the bytes of [DualRenderOutput::clay].
    pub clay_behind: Option<ImageBuffer>,
}

/// Rendering configuration.
#[derive(Debug, Clone, Copy)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub frame: u32,
    pub fps: u32,
    pub samples: u32,
}

/// Limit of the precision of f32 sample indices.
const MAX_SAMPLES: u32 = 1 << 24;

/// Part of a frame in pixels, counted from the upper left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Optional parts of a render. The default renders the whole frame at one moment.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct RenderOptions {
    /// Render only this part of the frame. The buffers and [DualRenderOutput::geometry_hash]
    /// are those of the region. Each pixel has the bits that it has in the whole frame.
    /// [RenderConfig::width] and [RenderConfig::height] still describe the whole frame and
    /// must be within its size limits.
    pub region: Option<Region>,
    /// Motion blur. The shutter stays open for `1 / part` of the frame interval, from the
    /// time of the frame on. 1 is a shutter of 360 degrees and 2 one of 180 degrees.
    ///
    /// Every sample of a pixel sees its own moment. With `k = samples * part`, the renderer
    /// calls [Scene::prepare_frame] once per sample `s`, with frame `frame * k + s` at
    /// `fps * k` frames per second, and traces and shades that sample with the result.
    /// Sample 0 gets the [RenderConfig] of the render itself, so 1 sample per pixel gives
    /// the picture without blur, and [DualRenderOutput::geometry_hash] is that of the
    /// picture without blur at any sample count. Both numbers must fit `u32`.
    ///
    /// Limits:
    /// - A moving shape shows as up to `samples` sharp copies, not as a continuous smear.
    ///   The copies separate when the shape moves further than about `samples` times its
    ///   size during the exposure.
    /// - All `samples` prepared frames exist at once, so the time and the memory of
    ///   preparation grow with the sample count.
    /// - A scene that uses [RenderConfig::frame] as an index into stored states gets other
    ///   numbers here. It has to take its moment from [RenderConfig::time_sec].
    /// - The camera stands still at the time of the frame.
    /// - The moments have the precision of [RenderConfig::time_sec], an `f32`.
    pub shutter: Option<NonZeroU32>,
    /// Also render [RenderLayers::clay_behind]. Only [try_render_layers] can return it, so
    /// [try_render_with] returns [ErrorKind::InvalidInput] if this is set.
    pub clay_behind: bool,
}

impl RenderOptions {
    /// Sets [Self::region].
    pub fn region(mut self, region: Region) -> Self {
        self.region = Some(region);
        self
    }

    /// Sets [Self::shutter].
    pub fn shutter(mut self, part: NonZeroU32) -> Self {
        self.shutter = Some(part);
        self
    }

    /// Sets [Self::clay_behind].
    pub fn clay_behind(mut self) -> Self {
        self.clay_behind = true;
        self
    }

    /// Checks `cfg` and the options that depend on it, without a scene. [try_render_layers]
    /// does the same before it does anything else.
    pub fn validate(&self, cfg: &RenderConfig) -> io::Result<()> {
        cfg.validate()?;
        if let Some(r) = self.region {
            let fits = |start: u32, size: u32, full: u32| {
                size > 0 && start.checked_add(size).is_some_and(|end| end <= full)
            };
            if !fits(r.x, r.width, cfg.width) || !fits(r.y, r.height, cfg.height) {
                return Err(invalid("region is empty or reaches beyond the frame"));
            }
        }
        if let Some(part) = self.shutter {
            // The largest frame number and rate that the moments of the samples need.
            let fits = cfg.samples.checked_mul(part.get()).is_some_and(|k| {
                let last = cfg.frame.checked_mul(k);
                let last = last.and_then(|first| first.checked_add(cfg.samples - 1));
                last.is_some() && cfg.fps.checked_mul(k).is_some()
            });
            if !fits {
                return Err(invalid(
                    "frame or fps times samples and shutter part exceeds u32",
                ));
            }
        }
        Ok(())
    }
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, msg)
}

fn pixel_count(width: u32, height: u32) -> io::Result<usize> {
    if width == 0 || height == 0 {
        return Err(invalid("width and height must be positive"));
    }
    // Bound memory before allocating the two RGB buffers and the shared hit buffer.
    let pixels = u64::from(width) * u64::from(height);
    if width > 32_768 || height > 32_768 || pixels > 8192 * 8192 {
        return Err(invalid("image exceeds 32768 per side or 67108864 pixels"));
    }
    Ok(pixels as usize)
}

impl RenderConfig {
    /// Checks dimensions, timing and the precision limit for f32 sample indices.
    pub fn validate(&self) -> io::Result<()> {
        pixel_count(self.width, self.height)?;
        if self.fps == 0 {
            return Err(invalid("fps must be positive"));
        }
        if !(1..=MAX_SAMPLES).contains(&self.samples) {
            return Err(invalid("samples must be between 1 and 16777216"));
        }
        Ok(())
    }

    pub fn time_sec(&self) -> f32 {
        self.frame as f32 / self.fps.max(1) as f32
    }
}

/// One camera sample of a render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleId {
    /// Column of the pixel in the full frame of [RenderConfig::width] pixels.
    pub x: u32,
    /// Row of the pixel in the full frame of [RenderConfig::height] pixels.
    pub y: u32,
    /// Number of the sample in its pixel, from 0 to `samples - 1`. See [sample_offset].
    pub sample: u32,
}

/// Geometry and shading at a single instant, shared by all rows of a render.
/// A frame can borrow its [Scene] and own computed state such as displaced vertices.
/// The results must not depend on the order of the rays or on how they are batched.
///
/// The renderer calls [Self::trace_samples] and [Self::shade_sample], which by default drop
/// the [SampleId] and call [Self::trace_batch] and [Self::shade_pair].
///
/// The current renderer shades the samples of a pixel one after another, in the order of
/// [SampleId::sample], on one thread. It may trace them in separate batches. A frame may use
/// this to cache work, for example in a thread local keyed by the pixel, but its results
/// must be the same without it.
pub trait SceneFrame: Sync {
    /// Intersect one primary ray.
    fn trace_primary(&self, ray: &Ray) -> Option<Hit>;

    /// Intersect consecutive samples of a row and write the hit of `rays[i]` to `hits[i]`.
    /// The default [Self::trace_samples] passes every sample here once, in slices of equal
    /// length with `hits` full of misses. Override it to share work between neighboring rays.
    fn trace_batch(&self, rays: &[Ray], hits: &mut [Option<Hit>]) {
        for (ray, hit) in rays.iter().zip(hits) {
            *hit = self.trace_primary(ray);
        }
    }

    /// Like [Self::trace_batch], with `ids[i]` naming the sample of `rays[i]`. The renderer
    /// calls this once for every sample, with three slices of equal length and `hits` full
    /// of misses.
    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
        let _ = ids;
        self.trace_batch(rays, hits);
    }

    /// Shade the same hit or miss for Beauty and Clay.
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32);

    /// Like [Self::shade_pair], with the sample that the ray belongs to. The renderer calls
    /// this once for every sample.
    fn shade_sample(&self, ray: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        let _ = id;
        self.shade_pair(ray, hit)
    }

    /// Clay of what lies behind a transparent first surface, as linear luminance like the
    /// Clay of [Self::shade_pair]. Return `None` where the first surface is opaque.
    ///
    /// The renderer calls this only with [RenderOptions::clay_behind], once for every sample
    /// with a hit, right after [Self::shade_sample] of that sample on the same thread. It
    /// does not trace again: a frame follows its own ray beyond `hit`. The value changes
    /// [RenderLayers::clay_behind] only, not the pair, the geometry or its hash. A value
    /// that is not finite stops the render.
    fn shade_clay_behind(&self, ray: &Ray, hit: &Hit, id: SampleId) -> Option<f32> {
        let _ = (ray, hit, id);
        None
    }
}

struct DirectFrame<'a, S: ?Sized> {
    scene: &'a S,
    time_sec: f32,
}

impl<S: Scene + ?Sized> SceneFrame for DirectFrame<'_, S> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        self.scene.trace_primary(ray, self.time_sec)
    }

    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        self.scene.shade_pair(ray, hit, self.time_sec)
    }
}

/// One prepared frame per sample, each at its own moment of the exposure.
struct Exposure<'a> {
    moments: Vec<Box<dyn SceneFrame + 'a>>,
}

impl<'a> Exposure<'a> {
    /// Prepares the moments of [RenderOptions::shutter] after `first`, the frame of sample 0.
    fn prepare<S: Scene + ?Sized>(
        scene: &'a S,
        cfg: RenderConfig,
        part: NonZeroU32,
        first: Box<dyn SceneFrame + 'a>,
    ) -> io::Result<Self> {
        // [RenderOptions::validate] has checked that these numbers fit.
        let k = cfg.samples * part.get();
        let mut moments = vec![first];
        for s in 1..cfg.samples {
            moments.push(scene.prepare_frame(RenderConfig {
                frame: cfg.frame * k + s,
                fps: cfg.fps * k,
                ..cfg
            })?);
        }
        Ok(Self { moments })
    }
}

impl SceneFrame for Exposure<'_> {
    fn trace_primary(&self, ray: &Ray) -> Option<Hit> {
        self.moments[0].trace_primary(ray)
    }

    fn trace_samples(&self, rays: &[Ray], ids: &[SampleId], hits: &mut [Option<Hit>]) {
        let step = self.moments.len();
        let (mut own_rays, mut own_ids, mut own_hits) = (Vec::new(), Vec::new(), Vec::new());
        // The renderer passes consecutive samples, so every `step`-th ray belongs to the
        // same moment. Each moment can still share work between those rays.
        for first in 0..rays.len().min(step) {
            own_rays.clear();
            own_rays.extend(rays[first..].iter().step_by(step));
            own_ids.clear();
            own_ids.extend(ids[first..].iter().step_by(step));
            own_hits.clear();
            own_hits.resize(own_rays.len(), None);
            let moment = &self.moments[ids[first].sample as usize];
            moment.trace_samples(&own_rays, &own_ids, &mut own_hits);
            for (hit, own) in hits[first..].iter_mut().step_by(step).zip(&own_hits) {
                *hit = *own;
            }
        }
    }

    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>) -> (Vec3, f32) {
        self.moments[0].shade_pair(ray, hit)
    }

    fn shade_sample(&self, ray: &Ray, hit: Option<&Hit>, id: SampleId) -> (Vec3, f32) {
        self.moments[id.sample as usize].shade_sample(ray, hit, id)
    }

    fn shade_clay_behind(&self, ray: &Ray, hit: &Hit, id: SampleId) -> Option<f32> {
        self.moments[id.sample as usize].shade_clay_behind(ray, hit, id)
    }
}

/// Trait implemented by every procedural 3D scene in symplect3d.
///
/// The split between `trace_primary` and `shade_pair` enforces
/// the **0 px geometry parity** invariant by construction: both passes consume
/// the exact same `Option<Hit>` from a single primary ray evaluation.
pub trait Scene: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn camera(&self, time_sec: f32) -> Camera;

    /// Called once by [try_render_dual] after validation, before dispatching rows, and once
    /// per sample with [RenderOptions::shutter].
    /// Override to compute state shared by primary rays and shading. The default
    /// calls [Self::trace_primary] and [Self::shade_pair] at [RenderConfig::time_sec].
    /// Each render owns its frame, so the same scene can render several times
    /// concurrently. Errors stop the render before tracing any rays.
    fn prepare_frame(&self, cfg: RenderConfig) -> io::Result<Box<dyn SceneFrame + '_>> {
        Ok(Box::new(DirectFrame {
            scene: self,
            time_sec: cfg.time_sec(),
        }))
    }

    /// Evaluates primary geometry intersection for a ray at time_sec.
    fn trace_primary(&self, ray: &Ray, time_sec: f32) -> Option<Hit>;

    /// Shades linear Beauty RGB given the primary ray and its exact geometry hit.
    fn shade_beauty(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> Vec3;

    /// Shades scalar neutral Clay luminance given the primary ray and its exact geometry hit.
    fn shade_clay(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> f32;

    /// Shade the same sample twice. Override to share expensive work such as shadows.
    fn shade_pair(&self, ray: &Ray, hit: Option<&Hit>, time_sec: f32) -> (Vec3, f32) {
        (
            self.shade_beauty(ray, hit, time_sec),
            self.shade_clay(ray, hit, time_sec),
        )
    }

    /// Position at the time `to` of the surface point that `hit` shows at the time `from`,
    /// in world coordinates and seconds. [crate::motion::try_render_motion] uses it.
    ///
    /// `None` means that the scene cannot tell, for example for foam or ripples on water,
    /// which have no fixed surface point. A scene that cuts to other content between the
    /// two times returns `None` too. The default always does. The result must depend only
    /// on the arguments and on the scene, and a result that is not finite is an error.
    fn position_at(&self, hit: &Hit, from: f32, to: f32) -> Option<Vec3> {
        let _ = (hit, from, to);
        None
    }
}

/// Position inside its pixel of camera sample `sample` of `samples`, in pixels from the upper
/// left corner, each in `[0, 1)`. These are the offsets that [try_render_dual] passes to
/// [Camera::ray]: the center for 1 sample, a 2×2 grid for 4 and a base-2/base-3 Halton
/// sequence for all other counts.
///
/// Returns `None` if `samples` is not between 1 and 16777216, the range of
/// [RenderConfig::validate], or if `sample` is not below `samples`.
pub fn sample_offset(sample: u32, samples: u32) -> Option<(f32, f32)> {
    (samples <= MAX_SAMPLES && sample < samples).then(|| subpixel(sample, samples))
}

/// [sample_offset] for numbers known to be in range.
fn subpixel(s: u32, spp: u32) -> (f32, f32) {
    match spp {
        1 => (0.5, 0.5),
        4 => (0.25 + 0.5 * (s % 2) as f32, 0.25 + 0.5 * (s / 2) as f32),
        _ => {
            let mut n = s + 1;
            let x = n.reverse_bits() as f32 / 4_294_967_296.0;
            let mut y = 0.0_f64;
            let mut weight = 1.0 / 3.0;
            while n > 0 {
                y += f64::from(n % 3) * weight;
                weight /= 3.0;
                n /= 3;
            }
            (x, (y as f32).min(1.0 - f32::EPSILON / 2.0))
        }
    }
}

/// Renders both passes with identical primary hits. Panics on invalid input or
/// non-finite scene output. Use [try_render_dual] to handle these errors.
pub fn render_dual<S: Scene + ?Sized, B: ComputeBackend + ?Sized>(
    scene: &S,
    backend: &B,
    cfg: RenderConfig,
) -> DualRenderOutput {
    try_render_dual(scene, backend, cfg).expect("dual render failed")
}

/// Consecutive samples of a row to trace before shading them. Neighbors can share more
/// work in longer batches, but rays and hits should stay in the first-level cache.
const BATCH: usize = 64;

/// Validates the configuration and renders directly into disjoint output rows.
/// Each primary ray is traced exactly once, including misses and multisampling.
pub fn try_render_dual<S: Scene + ?Sized, B: ComputeBackend + ?Sized>(
    scene: &S,
    backend: &B,
    cfg: RenderConfig,
) -> io::Result<DualRenderOutput> {
    try_render_with(scene, backend, cfg, RenderOptions::default())
}

/// Like [try_render_dual], with [RenderOptions]. Invalid options, and those that only
/// [try_render_layers] can serve, return [ErrorKind::InvalidInput] before the scene is called.
pub fn try_render_with<S: Scene + ?Sized, B: ComputeBackend + ?Sized>(
    scene: &S,
    backend: &B,
    cfg: RenderConfig,
    options: RenderOptions,
) -> io::Result<DualRenderOutput> {
    if options.clay_behind {
        return Err(invalid("clay_behind needs try_render_layers"));
    }
    Ok(try_render_layers(scene, backend, cfg, options)?.pair)
}

/// Like [try_render_with], and also returns the images that [RenderOptions] asks for. Each
/// primary ray is still traced once. Invalid options return [ErrorKind::InvalidInput]
/// before the scene is called.
pub fn try_render_layers<S: Scene + ?Sized, B: ComputeBackend + ?Sized>(
    scene: &S,
    backend: &B,
    cfg: RenderConfig,
    options: RenderOptions,
) -> io::Result<RenderLayers> {
    options.validate(&cfg)?;
    let region = options.region.unwrap_or(Region {
        x: 0,
        y: 0,
        width: cfg.width,
        height: cfg.height,
    });
    let mut frame = scene.prepare_frame(cfg)?;
    if let Some(part) = options.shutter.filter(|_| cfg.samples > 1) {
        frame = Box::new(Exposure::prepare(scene, cfg, part, frame)?);
    }
    let cam = scene.camera(cfg.time_sec());
    let offsets: Vec<_> = (0..cfg.samples).map(|s| subpixel(s, cfg.samples)).collect();
    let inv_spp = 1.0 / f64::from(cfg.samples);
    let w = region.width as usize;
    let mut beauty = ImageBuffer::try_new(region.width, region.height)?;
    let mut clay = ImageBuffer::try_new(region.width, region.height)?;
    let mut geometry = vec![PixelGeometry::default(); w * region.height as usize];
    let mut behind = match options.clay_behind {
        true => Some(ImageBuffer::try_new(region.width, region.height)?),
        false => None,
    };
    // Whether any sample returned a value of its own.
    let any_behind = AtomicBool::new(false);
    let mut behind_rows = behind.as_mut().map(|b| b.rgb.chunks_exact_mut(w * 3));
    let hasher = RowHasher::new(region.height as usize);

    let mut rows: Vec<_> = beauty
        .rgb
        .chunks_exact_mut(w * 3)
        .zip(clay.rgb.chunks_exact_mut(w * 3))
        .zip(geometry.chunks_exact_mut(w))
        .map(|rows| (rows, behind_rows.as_mut().and_then(Iterator::next)))
        .collect();
    try_for_each_in_order(backend, &mut rows, |y, (rows, behind_row)| {
        let ((beauty_row, clay_row), geo_row) = rows;
        // Rays, ids and dither use the pixel numbers of the whole frame.
        let py = region.y + y as u32;
        let mut samples = (region.x..region.x + region.width)
            .flat_map(|px| (0..).zip(&offsets).map(move |(s, &o)| (px, s, o)));
        let mut rays = Vec::with_capacity(BATCH);
        let mut ids = Vec::with_capacity(BATCH);
        let mut hits = [None; BATCH];
        let mut next = 0;
        for (start, geo_block) in (0..).step_by(BLOCK).zip(geo_row.chunks_mut(BLOCK)) {
            let mut beauty = [[0.0; BLOCK]; 3];
            let mut clay: Lanes = [0.0; BLOCK];
            let mut behind: Lanes = [0.0; BLOCK];
            for (i, geo) in geo_block.iter_mut().enumerate() {
                // A long run of bright, finite f32 samples must not overflow the average.
                let mut beauty_acc = DVec3::ZERO;
                let mut clay_acc = 0.0f64;
                let mut behind_acc = 0.0f64;
                for s in 0..offsets.len() {
                    if next == rays.len() {
                        rays.clear();
                        ids.clear();
                        for (px, sample, offset) in samples.by_ref().take(BATCH) {
                            rays.push(cam.ray(px, py, cfg.width, cfg.height, offset));
                            ids.push(SampleId {
                                x: px,
                                y: py,
                                sample,
                            });
                        }
                        if !rays.iter().all(Ray::is_finite) {
                            return Err(io::Error::new(
                                ErrorKind::InvalidData,
                                "non-finite camera ray",
                            ));
                        }
                        hits.fill(None);
                        frame.trace_samples(&rays, &ids, &mut hits[..rays.len()]);
                        next = 0;
                    }
                    let (ray, id, hit) = (rays[next], ids[next], hits[next]);
                    next += 1;
                    if let Some(h) = hit {
                        if !h.t.is_finite()
                            || h.t < 0.0
                            || !h.position.is_finite()
                            || !h.normal.is_finite()
                        {
                            return Err(io::Error::new(
                                ErrorKind::InvalidData,
                                "invalid primary hit",
                            ));
                        }
                        if s == 0 {
                            *geo = PixelGeometry {
                                surface_id: h.surface_id,
                                depth: h.t,
                            };
                        }
                    }
                    let (rgb, luma) = frame.shade_sample(&ray, hit.as_ref(), id);
                    beauty_acc += rgb.as_dvec3();
                    clay_acc += f64::from(luma);
                    if behind_row.is_some() {
                        let own = hit.and_then(|h| frame.shade_clay_behind(&ray, &h, id));
                        if own.is_some() {
                            any_behind.store(true, Ordering::Relaxed);
                        }
                        behind_acc += f64::from(own.unwrap_or(luma));
                    }
                }
                if !beauty_acc.is_finite() || !clay_acc.is_finite() || !behind_acc.is_finite() {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        "non-finite shading result",
                    ));
                }
                let rgb = (beauty_acc * inv_spp).as_vec3();
                [beauty[0][i], beauty[1][i], beauty[2][i]] = rgb.to_array();
                clay[i] = (clay_acc * inv_spp) as f32;
                behind[i] = (behind_acc * inv_spp) as f32;
            }
            let bytes = start * 3..(start + geo_block.len()) * 3;
            let quantizer = BlockQuantizer::new(region.x + start as u32, py, cfg.frame);
            quantizer.beauty(&beauty, &mut beauty_row[bytes.clone()]);
            quantizer.clay(&clay, &mut clay_row[bytes.clone()]);
            if let Some(row) = behind_row {
                quantizer.clay(&behind, &mut row[bytes]);
            }
        }
        let finished: &mut [_] = std::mem::take(geo_row);
        hasher.finish(y, finished);
        Ok(())
    })?;
    let geometry_hash = hasher.into_hash();
    Ok(RenderLayers {
        pair: DualRenderOutput {
            beauty,
            clay,
            geometry,
            geometry_hash,
        },
        clay_behind: behind.filter(|_| any_behind.into_inner()),
    })
}

/// Left half Beauty, right half Clay. Panics on invalid images or a size mismatch.
pub fn compose_split(beauty: &ImageBuffer, clay: &ImageBuffer) -> ImageBuffer {
    try_compose_split(beauty, clay).expect("incompatible split images")
}

/// Checked split composition. Omit the two-pixel divider on images narrower than four pixels.
pub fn try_compose_split(beauty: &ImageBuffer, clay: &ImageBuffer) -> io::Result<ImageBuffer> {
    beauty.validate()?;
    clay.validate()?;
    if (beauty.width, beauty.height) != (clay.width, clay.height) {
        return Err(invalid("split images have different dimensions"));
    }
    let mut out = beauty.clone();
    let stride = beauty.width as usize * 3;
    let mid = (beauty.width / 2) as usize * 3;
    for (row, right) in out
        .rgb
        .chunks_exact_mut(stride)
        .zip(clay.rgb.chunks_exact(stride))
    {
        row[mid..].copy_from_slice(&right[mid..]);
        if beauty.width >= 4 {
            row[mid - 3..mid + 3].fill(220);
        }
    }
    Ok(out)
}

/// Hashes finished rows in image order while later rows still render. Each byte needs the
/// hash of all bytes before it, so the rows cannot be hashed independently.
struct RowHasher<'a> {
    finished: Vec<OnceLock<&'a [PixelGeometry]>>,
    /// The first row that is not hashed yet, and the hash of the rows before it.
    state: Mutex<(usize, u64)>,
}

impl<'a> RowHasher<'a> {
    fn new(rows: usize) -> Self {
        Self {
            finished: (0..rows).map(|_| OnceLock::new()).collect(),
            state: Mutex::new((0, FNV_OFFSET)),
        }
    }

    /// Adds a finished row and hashes the rows that are ready, unless another worker does.
    fn finish(&self, y: usize, row: &'a [PixelGeometry]) {
        let _ = self.finished[y].set(row);
        if let Ok(mut state) = self.state.try_lock() {
            self.advance(&mut state);
        }
    }

    fn advance(&self, (next, hash): &mut (usize, u64)) {
        while let Some(row) = self.finished.get(*next).and_then(OnceLock::get) {
            *hash = extend_hash(*hash, row);
            *next += 1;
        }
    }

    /// Hashes the rows that no worker got to.
    fn into_hash(self) -> u64 {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.advance(&mut state);
        state.1
    }
}

const FNV_OFFSET: u64 = 0xcbf29ce484222325;

/// Deterministic 64-bit FNV-1a hash over the shared primary geometry buffer.
pub fn hash_geometry(geo: &[PixelGeometry]) -> u64 {
    extend_hash(FNV_OFFSET, geo)
}

fn extend_hash(mut h: u64, geo: &[PixelGeometry]) -> u64 {
    // A zero byte only multiplies the hash, so a byte and the zeros after it need one
    // multiplication by a power of the prime.
    const PRIME: u64 = 0x100000001b3;
    const PRIME_2: u64 = PRIME.wrapping_pow(2);
    const PRIME_6: u64 = PRIME.wrapping_pow(6);
    let mut add = |byte: u8, factor: u64| h = (h ^ u64::from(byte)).wrapping_mul(factor);
    for g in geo {
        // Quantize depth to 0.1 mm for deterministic hash
        let q = (g.depth * 10_000.0).round() as u32;
        match (g.surface_id.to_le_bytes(), q.to_le_bytes()) {
            // Background.
            ([0, 0], [0, 0, 0, 0]) => add(0, PRIME_6),
            // A surface with an ID below 256 within 1.6 km.
            ([id, 0], [a, b, c, 0]) => {
                add(id, PRIME_2);
                add(a, PRIME);
                add(b, PRIME);
                add(c, PRIME_2);
            }
            (id, depth) => {
                for byte in id.into_iter().chain(depth) {
                    add(byte, PRIME);
                }
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_offsets_stay_inside_the_pixel_and_do_not_repeat() {
        use std::collections::HashSet;
        assert_eq!(sample_offset(0, 1), Some((0.5, 0.5)));
        for spp in [2, 3, 4, 5, 7, 13, 64, 1025] {
            let mut offsets = HashSet::new();
            for i in 0..spp {
                let (x, y) = sample_offset(i, spp).unwrap();
                assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y));
                assert!(offsets.insert((x.to_bits(), y.to_bits())));
                assert_eq!(sample_offset(i, spp), Some((x, y)));
            }
        }
        let (x, y) = sample_offset((1 << 24) - 1, 1 << 24).unwrap();
        assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y));
        for (i, spp) in [
            (0, 0),
            (1, 1),
            (4, 4),
            (u32::MAX, u32::MAX),
            (0, (1 << 24) + 1),
        ] {
            assert_eq!(sample_offset(i, spp), None, "{i} of {spp}");
        }
    }

    #[test]
    fn split_preserves_both_sides_with_odd_and_small_widths() {
        for width in 1..=7 {
            let mut b = ImageBuffer::new(width, 2);
            b.rgb.fill(47);
            let mut c = ImageBuffer::new(width, 2);
            c.rgb.fill(82);
            let split = try_compose_split(&b, &c).unwrap();
            for (i, pixel) in split.rgb.chunks_exact(3).enumerate() {
                let x = i as u32 % width;
                let mid = width / 2;
                let value = if width >= 4 && (x == mid || x + 1 == mid) {
                    220
                } else if x < mid {
                    47
                } else {
                    82
                };
                assert_eq!(pixel, [value; 3]);
            }
            c.height = 1;
            assert!(try_compose_split(&b, &c).is_err());
        }
    }

    #[test]
    fn geometry_hash_tracks_identity_and_quantized_depth() {
        let hash = |surface_id, depth| hash_geometry(&[PixelGeometry { surface_id, depth }]);
        assert_eq!(hash(3, 1.0), hash(3, 1.00001));
        assert_ne!(hash(3, 1.0), hash(3, 1.0001));
        assert_ne!(hash(3, 1.0), hash(2, 1.0));

        // The shortcuts for zero bytes keep the plain FNV-1a hash of every byte.
        let plain = |geometry: &[PixelGeometry]| {
            let bytes = geometry.iter().flat_map(|g| {
                let [a, b] = g.surface_id.to_le_bytes();
                let [c, d, e, f] = ((g.depth * 10_000.0).round() as u32).to_le_bytes();
                [a, b, c, d, e, f]
            });
            bytes.fold(0xcbf29ce484222325, |h: u64, byte| {
                (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            })
        };
        let mut geometry = Vec::new();
        for surface_id in [0, 1, 255, 256, 0xff00, u16::MAX] {
            // These depths have zeros in every byte and on both sides of 2^24 steps.
            for depth in [0.0, 1e-4, 0.0256, 6.5536, 1677.7, 1677.8, 3e5, f32::NAN] {
                let pixel = PixelGeometry { surface_id, depth };
                assert_eq!(hash_geometry(&[pixel]), plain(&[pixel]), "{pixel:?}");
                geometry.push(pixel);
            }
        }
        assert_eq!(hash_geometry(&geometry), plain(&geometry));
        assert_eq!(hash_geometry(&[]), plain(&[]));
    }

    #[test]
    fn rows_may_finish_in_any_order_and_while_another_worker_hashes() {
        let geometry: Vec<_> = (0..40)
            .map(|i| PixelGeometry {
                surface_id: i,
                depth: f32::from(i) * 0.37,
            })
            .collect();
        let rows: Vec<_> = geometry.chunks(10).collect();
        let orders = (0..256).map(|n| [n % 4, n / 4 % 4, n / 16 % 4, n / 64]);
        for order in orders.filter(|order| (0..4).all(|y| order.contains(&y))) {
            for busy_from in 0..=4 {
                let hasher = RowHasher::new(4);
                let mut lock = None;
                for (i, &y) in order.iter().enumerate() {
                    if i == busy_from {
                        lock = Some(hasher.state.lock().unwrap());
                    }
                    hasher.finish(y, rows[y]);
                }
                drop(lock);
                let case = format!("{order:?}, busy from {busy_from}");
                assert_eq!(hasher.into_hash(), hash_geometry(&geometry), "{case}");
            }
        }
    }

    #[test]
    fn timeline_scales_windows_and_rejects_invalid_rates() {
        assert!(TimelineSchedule::for_fps(0).is_none());
        assert!(TimelineSchedule::for_fps(u32::MAX).is_none());
        for fps in [1, 24, 30, 60] {
            let schedule = TimelineSchedule::for_fps(fps).unwrap();
            assert_eq!(schedule.total_frames, fps * 30);
            for frame in 0..schedule.total_frames {
                assert_eq!(
                    schedule.is_clay_frame(frame),
                    matches!(frame / fps, 8..=12 | 21..=24)
                );
            }
            assert_eq!(schedule.time_sec(8 * fps), 8.0);
        }
    }

    #[test]
    fn hard_cut_schedule_switches_in_exactly_one_frame() {
        let sched = TimelineSchedule::default_30s();
        assert!(!sched.is_clay_frame(239));
        assert!(sched.is_clay_frame(240));
        assert!(sched.is_clay_frame(389));
        assert!(!sched.is_clay_frame(390));
        assert!(!sched.is_clay_frame(629));
        assert!(sched.is_clay_frame(630));
        assert!(sched.is_clay_frame(749));
        assert!(!sched.is_clay_frame(750));
    }
}
