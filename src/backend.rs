//! Compute backend abstraction for symplect3d.
//!
//! symplect3d is strictly CUDA-independent. The [ComputeBackend] trait dispatches Rust
//! kernels on the host, and [CpuRayonBackend] runs them on every CPU core with Rayon and
//! SoA/SIMD-friendly layouts. A GPU cannot run Rust closures. The `gpu` module (cargo
//! feature `wgpu`) therefore has its own launch interface for WGSL kernels.

use rayon::prelude::*;

/// Compute backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Portable multi-core CPU execution via Rayon.
    CpuRayon,
    /// Vendor-neutral GPU compute via wgpu/WGSL (Metal / Vulkan / DX12). No
    /// [ComputeBackend] uses it yet. The `gpu` module offers the first kernels.
    WgpuPlanned,
}

/// Runtime capabilities of a compute backend.
#[derive(Debug, Clone)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub name: &'static str,
    pub worker_threads: usize,
    pub cuda_required: bool,
    pub deterministic: bool,
}

/// Abstraction over tile/row-parallel rendering and physics-kernel dispatch.
pub trait ComputeBackend: Send + Sync {
    /// Returns static and runtime capabilities for this backend.
    fn capabilities(&self) -> BackendCapabilities;

    /// Executes row_fn(y) across 0..height in parallel and collects results in row order.
    fn par_rows<T, F>(&self, height: u32, row_fn: F) -> Vec<T>
    where
        T: Send,
        F: Fn(u32) -> T + Sync + Send;

    /// Runs a fallible kernel on disjoint items, e.g. borrowed rows of output buffers.
    /// The default is serial. The index always refers to the original item order.
    /// If several items fail, implementations must return the error with the lowest
    /// index, so that a failure is as reproducible as the output. Later items may or
    /// may not have run by then.
    fn try_for_each_mut<T, E, F>(&self, items: &mut [T], kernel: F) -> Result<(), E>
    where
        T: Send,
        E: Send,
        F: Fn(usize, &mut T) -> Result<(), E> + Sync + Send,
    {
        items
            .iter_mut()
            .enumerate()
            .try_for_each(|(i, item)| kernel(i, item))
    }
}

/// Portable multi-core CPU compute backend powered by Rayon.
#[derive(Debug, Clone, Default)]
pub struct CpuRayonBackend;

impl CpuRayonBackend {
    pub fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuRayonBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: BackendKind::CpuRayon,
            name: "CPU (Rust + Rayon, zero-CUDA)",
            worker_threads: rayon::current_num_threads(),
            cuda_required: false,
            deterministic: true,
        }
    }

    fn par_rows<T, F>(&self, height: u32, row_fn: F) -> Vec<T>
    where
        T: Send,
        F: Fn(u32) -> T + Sync + Send,
    {
        (0..height).into_par_iter().map(row_fn).collect()
    }

    fn try_for_each_mut<T, E, F>(&self, items: &mut [T], kernel: F) -> Result<(), E>
    where
        T: Send,
        E: Send,
        F: Fn(usize, &mut T) -> Result<(), E> + Sync + Send,
    {
        // try_for_each would return whichever error a worker happened to reach first.
        items
            .par_iter_mut()
            .enumerate()
            .find_map_first(|(i, item)| kernel(i, item).err())
            .map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_backend_is_cuda_free_and_ordered() {
        let backend = CpuRayonBackend::new();
        let caps = backend.capabilities();
        assert_eq!(caps.kind, BackendKind::CpuRayon);
        assert!(!caps.cuda_required);
        assert!(caps.worker_threads >= 1);

        let rows = backend.par_rows(16, |y| y * 3 + 1);
        assert_eq!(rows.len(), 16);
        for (i, v) in rows.iter().enumerate() {
            assert_eq!(*v, (i as u32) * 3 + 1);
        }
    }
    #[test]
    fn the_first_failing_item_decides_the_error_at_any_thread_count() {
        for threads in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for _ in 0..50 {
                let mut items = [0_u32; 512];
                let result = pool.install(|| {
                    CpuRayonBackend.try_for_each_mut(&mut items, |i, item| {
                        *item = 1;
                        // Hold back the first worker until later items have failed.
                        if i == 0 {
                            std::thread::sleep(std::time::Duration::from_micros(200));
                        }
                        if i >= 37 {
                            Err(i)
                        } else {
                            Ok(())
                        }
                    })
                });
                assert_eq!(result, Err(37), "{threads} threads");
                assert!(items[..=37].iter().all(|&ran| ran == 1));
            }
        }
    }
}
