# GPU Verification Setup (macOS Metal & Google Colab Headless Vulkan)

**English** · [日本語](gpu-verification.ja.md) · [简体中文](gpu-verification.zh-CN.md)

This guide explains how to prepare and run vendor-neutral GPU verification for `symplect3d` (`--features wgpu`, zero CUDA) on local macOS (Metal) machines and on NVIDIA GPUs in Google Colab (headless Vulkan).

## CPU Ground Truth vs. GPU Accelerator QA

`symplect3d` separates bit-exact CPU ground truth from optional GPU acceleration:

| Role | Build / Backend | Guarantees & Scope |
| --- | --- | --- |
| **CPU Ground Truth** | Default build (`CpuRayonBackend`, `math::portable`) | Zero CUDA and no graphics driver required. Bit-exact across thread counts and platforms. Authoritative for rendering (`Beauty`/`Clay` parity: `pass: true`, `geometry_parity_mismatch_px == 0`, `clay_max_chroma_diff == 0`), audio, and release gates. |
| **GPU Accelerator** | `--features wgpu` (`src/gpu.rs`, WGSL via Metal / Vulkan / DX12 / GLES) | Must reproduce CPU bits identically via `gpu::NATIVE` (hardware `f32` with doubt tracking and exact retry) or `gpu::EXACT` (integer-emulated IEEE 754). |

### Current `main` (v0.4.0) vs. Upcoming v0.5.0

- **Verified on current `main` (v0.4.0)**: `symplect3d info`, `symplect3d info --json`, `tests/gpu.rs` (13 driver-backed integration tests), `src/gpu.rs` unit tests (`gpu::tests`), and `examples/gpu_particles.rs`.
- **Pending v0.5.0 integration**: Upcoming `--gpu` CLI rendering flags are **not yet on `main`** (pending integration with the v0.5.0 `wgpu` branch). On `main`, `symplect3d render` always executes on the CPU.

## 1. Quick Environment Check (`scripts/check_gpu_env.py`)

Before building, inspect your local OS, GPU hardware, and graphics APIs using the standard-library diagnostic script (Python 3.10+, no third-party packages):

```bash
python3 scripts/check_gpu_env.py
python3 scripts/check_gpu_env.py --json --require-hardware
```

What it checks:

- **macOS**: `system_profiler SPDisplaysDataType` (JSON with text fallback) for Apple Silicon / Metal support, plus optional `vulkaninfo`.
- **Linux**: `nvidia-smi`, `vulkaninfo --summary`, and visible Vulkan ICD manifests (`/usr/share/vulkan/icd.d`, `/etc/vulkan/icd.d`, `VK_DRIVER_FILES`, `VK_ICD_FILENAMES`).
- **Windows**: PowerShell `Get-CimInstance Win32_VideoController` with graceful `dxdiag` fallback (never fails hard if a tool is missing).
- **Software fallback warning**: Explicitly warns (and exits 1 with `--require-hardware`) if only software rasterizers (`llvmpipe`, `lavapipe`, `SwiftShader`, `Microsoft Basic Render Driver` / `WARP`) are found, or if `nvidia-smi` detects hardware NVIDIA GPUs while `vulkaninfo` falls back to CPU emulation.

You can also inspect a compiled binary directly:

```bash
python3 scripts/check_gpu_env.py --binary target/release/symplect3d
```

## 2. Local Development on macOS (Apple Silicon / Metal)

Apple Silicon Macs run `wgpu` natively on Metal without extra drivers.

```bash
# 1. Confirm hardware Metal detection
python3 scripts/check_gpu_env.py --require-hardware

# 2. Confirm symplect3d sees the hardware Metal adapter
cargo run --release --locked --features wgpu -- info

# 3. Run the 13 driver-backed GPU bit-exactness integration tests + 3 unit tests
SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test --locked --features wgpu --test gpu
cargo test --locked --features wgpu --lib gpu::tests

# 4. Run CPU vs. GPU particle bit-exactness and timing check
WGPU_BACKEND=metal cargo run --release --locked --features wgpu --example gpu_particles -- 100000 30
```

Apple Silicon Metal drivers fuse multiply-adds and reorder bare WGSL `f32` expressions; `tests/gpu.rs` and `examples/gpu_particles.rs` verify that `gpu::NATIVE` and `gpu::EXACT` still match the CPU state bit for bit (for example, `20000 20` produces state hash `bc81b0a03c94d436` across CPU, native `f32`, and integer-only GPU paths).

## 3. NVIDIA Verification on Google Colab (Headless Vulkan)

Open [`examples/colab/symplect3d_gpu_verify.ipynb`](../examples/colab/symplect3d_gpu_verify.ipynb) in Google Colab with a GPU runtime (**Runtime → Change runtime type → GPU**).

It is designed for both **Google AI Pro (200 CU: T4 / L4 / A100 / G4)** and **free T4** sessions:

1. **Cell 1 — GPU, OS & Driver Check**: Runs `nvidia-smi`, logs GPU model/driver/VRAM and OS metadata, and displays Compute Unit (CU) tips (validate on T4 or L4 first before spending CU on A100/G4).
2. **Cell 2 — Headless Vulkan Loader Setup**: Installs `libvulkan1` and `vulkan-tools`, handles Ubuntu vs. NVIDIA 570/580+ Vulkan loader/ICD mismatches cleanly (pinning `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` to `nvidia_icd.json` or generating an ICD pointing to the resolved `libGLX_nvidia.so.0`), and **explicitly asserts a real NVIDIA hardware Vulkan device** (rejecting `llvmpipe`, `lavapipe`, and `SwiftShader`).
3. **Cell 3 — Build & Verification**: Installs Rust `stable`, clones `tuzuminami/symplect3d` at a configurable `GIT_REF` (`main` or a v0.5.0 GPU branch), builds `--release --locked --features wgpu`, verifies `symplect3d info`, runs `SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND=vulkan cargo test --locked --features wgpu` (`tests/gpu.rs` + `gpu::tests` by default, or the full suite), runs `examples/gpu_particles.rs`, and checks whether upcoming v0.5.0 `--gpu` CLI flags exist on the chosen ref.
4. **Cell 4 — Report Generation & Persistence**: Emits `/content/symplect3d_gpu_report.json` and `/content/symplect3d_gpu_report.md`, with an optional toggle to copy reports to Google Drive (or download locally) before `/content` resets.
5. **Cell 5 — Runtime Disconnect**: Reminds you to disconnect immediately (**Runtime → Disconnect and delete runtime**, or toggle `DISCONNECT_RUNTIME_NOW = True`) to avoid draining Compute Units while idle.

### Software Fallback Testing (Linux without a GPU)

For driverless kernel tests on a CPU-only Linux host, Mesa's `lavapipe` (`mesa-vulkan-drivers`) can be used deliberately by passing `any` to `gpu_particles`:

```bash
WGPU_BACKEND=vulkan LP_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  cargo run --release --locked --features wgpu --example gpu_particles -- 20000 20 any
```

Never report software-fallback runs as hardware NVIDIA or speed evidence.

## 4. Recording Evidence

Follow [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md):

- Separate measured results, estimates, and unverified platforms.
- Record the exact commit SHA, Rust version, OS/driver version, adapter name, backend (`metal` / `vulkan` / `dx12`), commands, and bit-exact state hashes.
- Keep generated evidence under ignored `out/` and omit local home-directory paths before sharing.
