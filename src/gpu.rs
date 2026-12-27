//! Vendor-neutral GPU compute through `wgpu` and WGSL (cargo feature `wgpu`).
//!
//! GPU kernels return the bits of their CPU counterparts. WGSL lets a driver flush
//! subnormals, fuse a product with a sum and choose the rounding direction, so `f32`
//! results differ between GPUs. Its `u32` operations have exactly one result. The
//! [EXACT] module builds IEEE 754 arithmetic from them, and [NOISE] and the particle
//! kernel use nothing else. This costs tens of integer operations per `f32` operation.
//!
//! [Gpu::open] picks a hardware GPU and compares its noise with the CPU before any use.
//! Without a suitable GPU it returns an error, so the caller can stay on the CPU:
//!
//! ```no_run
//! use symplect3d::{field::{ParticleField, WindField}, glam::Vec3, gpu::{Gpu, GpuError}};
//!
//! # fn demo(snow: &mut ParticleField, wind: &WindField) -> Result<(), GpuError> {
//! let (gravity, drag, dt) = (Vec3::NEG_Y * 9.81, 0.8, 1.0 / 30.0);
//! let times = [0.0, 1.0 / 30.0, 2.0 / 30.0];
//! if let Ok(gpu) = Gpu::open() {
//!     // Propagate rejected steps. Retrying invalid data with ParticleField::step can panic.
//!     gpu.step_particles(snow, wind, gravity, drag, dt, &times)?;
//! } else {
//!     for t in times {
//!         snow.step(wind, gravity, drag, dt, t);
//!     }
//! }
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::sync::{mpsc, Arc, Mutex, OnceLock, PoisonError};

use glam::Vec3;
use pollster::block_on;

use crate::field::{ParticleField, WindField};
use crate::math::{fbm3, hash3};

/// WGSL module with exactly rounded `f32` arithmetic on raw bits: `add`, `sub`, `mul`,
/// `div`, `square_root`, `neg`, `from_u32` and the vector forms `add3`, `sub3`, `mul3` and `scale3`.
/// `from_u32(n, scale)` rounds `n * 2^scale` once for any `u32` and `i32` scale.
/// A NaN result is always `0x7fc00000`.
pub const EXACT: &str = include_str!("gpu/exact.wgsl");

/// WGSL module with the bits of [value_noise3](crate::math::value_noise3) and
/// [fbm3]. Requires [EXACT].
pub const NOISE: &str = include_str!("gpu/noise.wgsl");

const FRAME: &str = include_str!("gpu/frame.wgsl");
const PARTICLES: &str = include_str!("gpu/particles.wgsl");
const PARTICLE_WORDS: usize = 6;
const STEP_WORDS: usize = 13;
const FBM3: &str = "fn kernel(item: u32) {
    data[3u * item] = fbm3(load3(3u * item), param(0u));
}";

/// Items per workgroup in `frame.wgsl` and the portable limit on groups per dimension.
const GROUP: u32 = 64;
const ROW: u32 = 65_535;

fn dispatch_size(items: u32) -> [u32; 2] {
    let groups = items.div_ceil(GROUP);
    // A power-of-two row count divides the full 2^32 item space. Padding the
    // last column can never wrap a shader index back onto an earlier item.
    let rows = groups.div_ceil(ROW).next_power_of_two();
    [groups.div_ceil(rows), rows]
}

/// Check the packed length before allocating a host copy. A binding is at most
/// u32::MAX bytes, so its item count also fits the shader's u32 index.
fn item_count(limits: &wgpu::Limits, count: usize, words: usize) -> Result<u32, GpuError> {
    let bytes = limits
        .max_buffer_size
        .min(u64::from(limits.max_storage_buffer_binding_size))
        .min(isize::MAX as u64);
    if count > bytes as usize / 4 / words {
        return Err(GpuError::Input(
            "the data exceeds the GPU storage binding limit",
        ));
    }
    Ok(count as u32)
}

/// Each pass binds one aligned block, addressed by a u32 dynamic byte offset.
fn pass_stride(limits: &wgpu::Limits, passes: usize, params: usize) -> Result<usize, GpuError> {
    let alignment = (limits.min_storage_buffer_offset_alignment as usize / 4).max(1);
    let max_bytes = limits
        .max_buffer_size
        .min(u64::from(u32::MAX))
        .min(isize::MAX as u64);
    let error = GpuError::Input("the pass parameters exceed the GPU buffer limit");
    let Some(stride) = params
        .checked_add(2)
        .and_then(|n| n.checked_next_multiple_of(alignment))
    else {
        return Err(error);
    };
    if stride > limits.max_storage_buffer_binding_size as usize / 4
        || passes > max_bytes as usize / 4 / stride
    {
        return Err(error);
    }
    Ok(stride)
}

/// Why a GPU could not be used. The input of the failed call is unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuError {
    /// No suitable adapter exists. [Gpu::open] ignores software adapters.
    NoAdapter,
    /// The adapter does not reproduce the bits of the CPU.
    Inexact(String),
    /// The WGSL source of a kernel is invalid.
    Kernel(String),
    /// The driver rejected a call, ran out of memory or lost the device.
    Device(String),
    /// The arguments are invalid or exceed the limits of the device.
    Input(&'static str),
    /// The kernel rejected this item. If several fail, this is the lowest item of the
    /// first failing pass on every run and device.
    Rejected { pass: usize, item: u32 },
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no suitable GPU adapter"),
            Self::Inexact(name) => write!(f, "{name} does not reproduce the CPU results"),
            Self::Kernel(e) => write!(f, "invalid kernel: {e}"),
            Self::Device(e) => write!(f, "GPU error: {e}"),
            Self::Input(e) => write!(f, "{e}"),
            Self::Rejected { pass, item } => {
                write!(f, "the kernel rejected item {item} in pass {pass}")
            }
        }
    }
}

impl std::error::Error for GpuError {}

/// A graphics adapter and the API that reaches it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    /// `vulkan`, `metal`, `dx12` or `gl`.
    pub api: &'static str,
    /// Runs on the CPU, for example lavapipe or WARP. Useful for tests, not for speed.
    pub software: bool,
}

impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let kind = if self.software {
            "software"
        } else {
            "hardware"
        };
        write!(f, "{} ({}, {kind})", self.name, self.api)
    }
}

/// A compiled WGSL kernel. Reuse it on the [Gpu] that compiled it.
#[derive(Debug)]
pub struct Kernel {
    device: Arc<wgpu::Device>,
    pipeline: wgpu::ComputePipeline,
}

/// An open GPU that passed the bit check.
#[derive(Debug)]
pub struct Gpu {
    info: GpuInfo,
    device: Arc<wgpu::Device>,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    /// Error scopes belong to the device, so only one thread may use them at a time.
    scope: Mutex<()>,
    fbm3: OnceLock<Kernel>,
    particles: OnceLock<Kernel>,
}

/// Lists compute-capable adapters, the preferred one first. The environment variable
/// `WGPU_BACKEND` (`vulkan`, `metal`, `dx12` or `gl`) restricts the search.
fn adapters() -> Vec<(GpuInfo, wgpu::Adapter)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let mut found: Vec<_> = instance
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .filter(|adapter| {
            let flags = adapter.get_downlevel_capabilities().flags;
            flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        })
        .map(|adapter| (adapter.get_info(), adapter))
        .collect();
    found.sort_by_key(|(info, _)| {
        let kind = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        (kind, info.backend == wgpu::Backend::Gl)
    });
    found
        .into_iter()
        .map(|(info, adapter)| {
            let info = GpuInfo {
                software: info.device_type == wgpu::DeviceType::Cpu,
                api: info.backend.to_str(),
                name: info.name,
            };
            (info, adapter)
        })
        .collect()
}

impl Gpu {
    /// Lists the adapters that can run compute kernels, the preferred one first.
    pub fn list() -> Vec<GpuInfo> {
        adapters().into_iter().map(|(info, _)| info).collect()
    }

    /// Opens the first hardware GPU that reproduces the bits of the CPU. This compiles a
    /// kernel for the check, so open the GPU once and keep it.
    pub fn open() -> Result<Self, GpuError> {
        Self::open_where(|info| !info.software)
    }

    /// Opens the first accepted adapter that reproduces the bits of the CPU. Accept
    /// software adapters to test kernels on a machine without a GPU.
    pub fn open_where(mut accept: impl FnMut(&GpuInfo) -> bool) -> Result<Self, GpuError> {
        let mut result = Err(GpuError::NoAdapter);
        for (info, adapter) in adapters() {
            if accept(&info) {
                result = Self::connect(info, &adapter);
                if result.is_ok() {
                    break;
                }
            }
        }
        result
    }

    fn connect(info: GpuInfo, adapter: &wgpu::Adapter) -> Result<Self, GpuError> {
        let available = adapter.limits();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("symplect3d"),
            required_limits: wgpu::Limits {
                max_buffer_size: available.max_buffer_size,
                max_storage_buffer_binding_size: available.max_storage_buffer_binding_size,
                ..wgpu::Limits::downlevel_defaults()
            },
            ..Default::default()
        }))
        .map_err(|e| GpuError::Device(e.to_string()))?;
        let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[entry(0, true), entry(1, false), entry(2, false)],
        });
        let gpu = Self {
            info,
            device: Arc::new(device),
            queue,
            layout,
            scope: Mutex::new(()),
            fbm3: OnceLock::new(),
            particles: OnceLock::new(),
        };
        gpu.check_bits()?;
        Ok(gpu)
    }

    /// Compares noise with the CPU at points from the origin out to saturated cells.
    fn check_bits(&self) -> Result<(), GpuError> {
        let points: Vec<Vec3> = (0..1024)
            .map(|i| {
                let direction = Vec3::from_array([0, 1, 2].map(|k| hash3(i, k, 7) - 0.5));
                direction * 2.0_f32.powi(i % 48 - 12)
            })
            .collect();
        let values = self.fbm3(&points, 5)?;
        let exact = points
            .iter()
            .zip(values)
            .all(|(p, value)| value.to_bits() == fbm3(*p, 5).to_bits());
        if exact {
            Ok(())
        } else {
            Err(GpuError::Inexact(self.info.to_string()))
        }
    }

    /// The adapter in use.
    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Runs GPU calls and turns the errors they raise into a result.
    fn checked<T>(
        &self,
        validation: fn(String) -> GpuError,
        run: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let _guard = self.scope.lock().unwrap_or_else(PoisonError::into_inner);
        let filters = [
            wgpu::ErrorFilter::Internal,
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Validation,
        ];
        for filter in filters {
            self.device.push_error_scope(filter);
        }
        let result = run();
        // Close every scope before deciding, or later calls would report to this one.
        let raised = filters.map(|_| block_on(self.device.pop_error_scope()));
        // Prefer a device failure over any subsequent validation error it caused.
        match raised.into_iter().rev().flatten().next() {
            Some(e @ wgpu::Error::Validation { .. }) => Err(validation(e.to_string())),
            Some(e) => Err(GpuError::Device(e.to_string())),
            None => result,
        }
    }

    /// Compiles a kernel from WGSL modules such as [EXACT] and [NOISE]. One of them must
    /// define `fn kernel(item: u32)`. It can use these names:
    ///
    /// - `data`, the `array<u32>` passed to [Self::launch], with `load3` and `store3`
    /// - `param(k)` and `param3(k)`, the parameter words of the current pass
    /// - `fail(item)`, which rejects the launch
    ///
    /// Items run in no fixed order. For reproducible output an item may write only
    /// words of `data` that no other item reads or writes.
    ///
    /// ```no_run
    /// use symplect3d::gpu::{Gpu, EXACT};
    ///
    /// let gpu = Gpu::open()?;
    /// let double = "fn kernel(item: u32) { data[item] = add(data[item], data[item]); }";
    /// let kernel = gpu.kernel(&[EXACT, double])?;
    /// let bits = gpu.launch(&kernel, 2, &[[]], &[1.5_f32.to_bits(), 0.1_f32.to_bits()])?;
    /// assert_eq!(bits, [3.0_f32.to_bits(), 0.2_f32.to_bits()]);
    /// # Ok::<(), symplect3d::gpu::GpuError>(())
    /// ```
    pub fn kernel(&self, modules: &[&str]) -> Result<Kernel, GpuError> {
        let source = [&[FRAME], modules].concat().join("\n");
        self.checked(GpuError::Kernel, || {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let layout = self
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: &[&self.layout],
                    push_constant_ranges: &[],
                });
            let pipeline = wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            };
            Ok(Kernel {
                device: Arc::clone(&self.device),
                pipeline: self.device.create_compute_pipeline(&pipeline),
            })
        })
    }

    /// Runs a kernel for the items `0..items` and returns the changed copy of `data`.
    /// `passes` holds the parameters of each pass. Each pass sees the data that the
    /// pass before it left, so simulation steps need no transfer in between.
    /// Use the [Gpu] that compiled `kernel`. Zero items or passes leave `data` unchanged.
    /// Otherwise provide at least one data word and keep all accesses in bounds.
    pub fn launch<P: AsRef<[u32]>>(
        &self,
        kernel: &Kernel,
        items: u32,
        passes: &[P],
        data: &[u32],
    ) -> Result<Vec<u32>, GpuError> {
        // Pipeline IDs can coincide across wgpu instances, even on the same adapter.
        if !Arc::ptr_eq(&self.device, &kernel.device) {
            return Err(GpuError::Input("the kernel belongs to another GPU device"));
        }
        if items == 0 || passes.is_empty() {
            return Ok(data.to_vec());
        }
        if data.is_empty() {
            return Err(GpuError::Input("a nonempty launch needs a data buffer"));
        }
        let limits = self.device.limits();
        item_count(&limits, data.len(), 1)?;
        // One failure word per pass. Check before iterating even for zero-sized P.
        let count = item_count(&limits, passes.len(), 1)?;
        let size = dispatch_size(items);

        // Every pass has its own aligned block: pass, item count, then the parameters.
        let words = passes.iter().map(|p| p.as_ref().len()).max().unwrap_or(0);
        let stride = pass_stride(&limits, passes.len(), words)?;
        let mut params = vec![0; stride * passes.len()];
        for (pass, (block, values)) in params.chunks_exact_mut(stride).zip(passes).enumerate() {
            let values = values.as_ref();
            block[0] = pass as u32;
            block[1] = items;
            block[2..]
                .get_mut(..values.len())
                .ok_or(GpuError::Input("pass parameters changed size"))?
                .copy_from_slice(values);
        }

        self.checked(GpuError::Device, || {
            let params = self.upload(&params)?;
            let data = self.upload(data)?;
            let failures = self.upload(&vec![u32::MAX; passes.len()])?;
            let block = (stride * 4) as u32;
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: wgpu::BufferSize::new(u64::from(block)),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: failures.as_entire_binding(),
                    },
                ],
            });
            for pass in 0..count {
                // Submit each pass alone, because systems reset a GPU that works on
                // one submission for more than a few seconds.
                let mut encoder = self.device.create_command_encoder(&Default::default());
                let mut compute = encoder.begin_compute_pass(&Default::default());
                compute.set_pipeline(&kernel.pipeline);
                compute.set_bind_group(0, &bindings, &[pass * block]);
                compute.dispatch_workgroups(size[0], size[1], 1);
                drop(compute);
                self.queue.submit([encoder.finish()]);
            }
            let failures = self.download(&failures)?;
            if let Some(pass) = failures.iter().position(|&item| item != u32::MAX) {
                return Err(GpuError::Rejected {
                    pass,
                    item: failures[pass],
                });
            }
            self.download(&data)
        })
    }

    fn upload(&self, words: &[u32]) -> Result<wgpu::Buffer, GpuError> {
        // Mapping a new buffer would panic if the device is out of memory.
        let size = size_of_val(words) as u64;
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        });
        // Write directly into staging memory instead of building a second host copy.
        let mut bytes = self
            .queue
            .write_buffer_with(&buffer, 0, wgpu::BufferSize::new(size).unwrap())
            .ok_or_else(|| GpuError::Device("could not stage GPU upload".into()))?;
        for (dst, word) in bytes.chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        drop(bytes);
        Ok(buffer)
    }

    fn download(&self, buffer: &wgpu::Buffer) -> Result<Vec<u32>, GpuError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        let (sender, receiver) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| GpuError::Device(e.to_string()))?;
        match receiver.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(GpuError::Device(e.to_string())),
            Err(e) => return Err(GpuError::Device(e.to_string())),
        }
        let view = staging.slice(..).get_mapped_range();
        let words = view.chunks_exact(4);
        Ok(words
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    /// Returns a built-in kernel and compiles it on first use.
    fn cached<'a>(
        &self,
        cell: &'a OnceLock<Kernel>,
        modules: &[&str],
    ) -> Result<&'a Kernel, GpuError> {
        if let Some(kernel) = cell.get() {
            return Ok(kernel);
        }
        let kernel = self.kernel(modules)?;
        Ok(cell.get_or_init(|| kernel))
    }

    /// Evaluates [fbm3] at many points with the same bits.
    pub fn fbm3(&self, points: &[Vec3], octaves: u32) -> Result<Vec<f32>, GpuError> {
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let items = item_count(&self.device.limits(), points.len(), 3)?;
        let kernel = self.cached(&self.fbm3, &[EXACT, NOISE, FBM3])?;
        let data: Vec<u32> = points
            .iter()
            .flat_map(|p| p.to_array().map(f32::to_bits))
            .collect();
        let result = self.launch(kernel, items, &[[octaves]], &data)?;
        Ok(result
            .iter()
            .step_by(3)
            .map(|&bits| f32::from_bits(bits))
            .collect())
    }

    /// Checks the buffer sizes for [Self::step_particles] before allocating the field
    /// or time array. Passing this check does not guarantee that memory is available.
    pub fn check_particle_batch(&self, particles: usize, steps: usize) -> Result<(), GpuError> {
        if particles != 0 && steps != 0 {
            let limits = self.device.limits();
            item_count(&limits, particles, PARTICLE_WORDS)?;
            item_count(&limits, steps, 1)?;
            pass_stride(&limits, steps, STEP_WORDS)?;
        }
        Ok(())
    }

    /// Advances particles like one [ParticleField::step] per entry of `times`, with the
    /// same bits. The particles stay on the GPU between the steps, so pass many times
    /// at once. If any step fails, the particles keep the state they had before the call.
    pub fn step_particles(
        &self,
        particles: &mut ParticleField,
        wind: &WindField,
        gravity: Vec3,
        drag: f32,
        dt: f32,
        times: &[f32],
    ) -> Result<(), GpuError> {
        particles.check_step(dt).map_err(GpuError::Input)?;
        if dt == 0.0 || times.is_empty() || particles.is_empty() {
            return Ok(());
        }
        self.check_particle_batch(particles.len(), times.len())?;
        let kernel = self.cached(&self.particles, &[EXACT, NOISE, PARTICLES])?;
        let passes: Vec<[u32; STEP_WORDS]> = times
            .iter()
            .map(|&t| {
                let air = wind.frozen(t);
                let [ux, uy, uz] = air.velocity.to_array();
                let [ox, oy, oz] = air.offset.to_array();
                let [gx, gy, gz] = gravity.to_array();
                [
                    ux,
                    uy,
                    uz,
                    ox,
                    oy,
                    oz,
                    air.scale,
                    air.turbulence,
                    gx,
                    gy,
                    gz,
                    drag,
                    dt,
                ]
                .map(f32::to_bits)
            })
            .collect();
        let state: Vec<u32> = (0..particles.len())
            .flat_map(|i| {
                let [x, y, z] = particles.positions.get(i).to_array();
                let [u, v, w] = particles.velocities.get(i).to_array();
                [x, y, z, u, v, w].map(f32::to_bits)
            })
            .collect();
        let state = self.launch(kernel, particles.len() as u32, &passes, &state)?;
        for (i, words) in state.chunks_exact(PARTICLE_WORDS).enumerate() {
            let vector =
                |at: usize| Vec3::from_array([0, 1, 2].map(|k| f32::from_bits(words[at + k])));
            particles.positions.set(i, vector(0));
            particles.velocities.set(i, vector(3));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_padding_never_wraps_the_shader_item_index() {
        let row = ROW * GROUP;
        for items in [
            1,
            63,
            64,
            65,
            row - 1,
            row,
            row + 1,
            row * 1024,
            row * 1024 + 1,
            u32::MAX,
        ] {
            let [x, y] = dispatch_size(items);
            assert!((1..=ROW).contains(&x) && (1..=ROW).contains(&y));
            let slots = u64::from(x) * u64::from(y) * u64::from(GROUP);
            assert!(slots >= u64::from(items) && slots <= 1 << 32);
            assert!(slots - u64::from(items) < u64::from(y * GROUP));
        }
    }

    #[test]
    fn packed_data_and_aligned_passes_fit_before_allocation() {
        let limits = wgpu::Limits {
            max_buffer_size: 1024,
            max_storage_buffer_binding_size: 512,
            min_storage_buffer_offset_alignment: 256,
            ..wgpu::Limits::downlevel_defaults()
        };
        assert_eq!(item_count(&limits, 21, 6), Ok(21));
        assert!(item_count(&limits, 22, 6).is_err());
        assert!(item_count(&limits, usize::MAX, 3).is_err());
        // Two header words precede the parameters in every block.
        assert_eq!(pass_stride(&limits, 4, 62), Ok(64));
        assert_eq!(pass_stride(&limits, 2, 63), Ok(128));
        for (passes, words) in [(3, 63), (1, 127), (usize::MAX, 0), (1, usize::MAX)] {
            assert!(matches!(
                pass_stride(&limits, passes, words),
                Err(GpuError::Input(_))
            ));
        }
    }
}
