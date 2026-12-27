//! Compute backend abstraction for symplect3d.
//!
//! symplect3d is strictly CUDA-independent. v0.1.0 ships with [CpuRayonBackend]
//! (portable multi-core CPU with Rayon + SoA/SIMD-friendly layouts), while the
//! [ComputeBackend] trait dispatches Rust kernels on the host. A future
//! wgpu backend will need equivalent WGSL kernels and device buffers.

use rayon::prelude::*;

/// Supported and planned compute backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Portable multi-core CPU execution via Rayon (available in v0.1.0).
    CpuRayon,
    /// Vendor-neutral GPU compute via wgpu/WGSL (Metal / Vulkan / DX12 — planned for v0.2.0+).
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
        items
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(i, item)| kernel(i, item))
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
}
