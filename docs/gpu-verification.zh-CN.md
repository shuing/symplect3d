# GPU 验证环境指南（macOS Metal 与 Google Colab 无头 Vulkan）

[English](gpu-verification.md) · [日本語](gpu-verification.ja.md) · **简体中文**

本指南介绍如何为 `symplect3d` 的无 CUDA、厂商中立 GPU 计算功能（`--features wgpu`）配置并运行本地 macOS（Metal）开发环境以及 Google Colab（无头 Vulkan / NVIDIA GPU）验证流程。

## CPU 基准真值（Ground Truth）与 GPU 加速器的 QA 分离

`symplect3d` 将逐位确定的 CPU 基准真值与可选 GPU 加速明确分开：

| 角色 | 构建 / 后端 | 保证与范围 |
| --- | --- | --- |
| **CPU Ground Truth** | 默认构建（`CpuRayonBackend`, `math::portable`） | 无需 CUDA，也无需图形驱动。跨线程数与跨平台逐位一致。负责渲染（Beauty/Clay 一致性：`pass: true`、`geometry_parity_mismatch_px == 0`、`clay_max_chroma_diff == 0`）、音频与发布门禁的权威基线。 |
| **GPU 加速器** | `--features wgpu`（`src/gpu.rs`，基于 Metal / Vulkan / DX12 / GLES 的 WGSL） | 通过 `gpu::NATIVE`（带可疑结果检测与精确重试的原生 `f32`）或 `gpu::EXACT`（纯 `u32` 整数模拟 IEEE 754）保证输出与 CPU 逐位一致。 |

### 当前 `main`（v0.4.0）与即将到来的 v0.5.0

- **当前 `main`（v0.4.0）已验证可用的命令**：`symplect3d info`、`symplect3d info --json`、`tests/gpu.rs`（13 项依赖真实驱动的集成测试）、`src/gpu.rs` 单元测试（`gpu::tests`）以及 `examples/gpu_particles.rs`。
- **待集成的 v0.5.0 功能**：即将推出的 `--gpu` CLI 渲染参数 **尚未合入 `main`**（等待与 v0.5.0 `wgpu` 分支集成）。在当前 `main` 上，`symplect3d render` 始终运行在 CPU 上。

## 1. 跨平台环境诊断（`scripts/check_gpu_env.py`）

构建前可使用仅依赖 Python 3.10+ 标准库的脚本检查本机操作系统、GPU 硬件与图形 API 状态：

```bash
python3 scripts/check_gpu_env.py
python3 scripts/check_gpu_env.py --json --require-hardware
```

脚本检查内容包括：

- **macOS**：调用 `system_profiler SPDisplaysDataType`（优先 JSON，失败时回退文本）检测 Apple Silicon / Metal 支持，并按需检查 `vulkaninfo`。
- **Linux**：检查 `nvidia-smi`、`vulkaninfo --summary` 以及可见的 Vulkan ICD 清单（`/usr/share/vulkan/icd.d`、`/etc/vulkan/icd.d`、`VK_DRIVER_FILES`、`VK_ICD_FILENAMES`）。
- **Windows**：通过 PowerShell `Get-CimInstance Win32_VideoController` 查询显卡，并在不可用时优雅回退到 `dxdiag`（工具缺失不会硬失败）。
- **软件回退告警**：若仅检测到软件光栅化器（`llvmpipe`、`lavapipe`、`SwiftShader`、`Microsoft Basic Render Driver` / `WARP`），或 `nvidia-smi` 检测到 NVIDIA 硬件但 `vulkaninfo` 回退到 CPU 模拟，会给出明确告警（配合 `--require-hardware` 返回退出码 1）。

也可以直接查询已编译好的二进制文件：

```bash
python3 scripts/check_gpu_env.py --binary target/release/symplect3d
```

## 2. macOS（Apple Silicon / Metal）本地开发

Apple Silicon Mac 无需额外驱动即可直接通过 Metal 运行 `wgpu` 计算内核：

```bash
# 1. 确认检测到硬件 Metal GPU
python3 scripts/check_gpu_env.py --require-hardware

# 2. 确认 symplect3d 识别到硬件 Metal 适配器
cargo run --release --locked --features wgpu -- info

# 3. 运行 13 项 GPU 逐位一致集成测试与 3 项单元测试
SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test --locked --features wgpu --test gpu
cargo test --locked --features wgpu --lib gpu::tests

# 4. 运行 CPU 与 GPU 粒子逐位核对及耗时测量
WGPU_BACKEND=metal cargo run --release --locked --features wgpu --example gpu_particles -- 100000 30
```

Apple Silicon 的 Metal 驱动会对普通 WGSL `f32` 表达式执行融合乘加（FMA）与重排；`tests/gpu.rs` 和 `examples/gpu_particles.rs` 验证 `gpu::NATIVE` 与 `gpu::EXACT` 仍能与 CPU 逐位一致（例如 `20000 20` 在 CPU、原生 `f32` 与仅整数运算路径上均产生状态哈希 `bc81b0a03c94d436`）。

## 3. Google Colab（无头 Vulkan）NVIDIA GPU 验证

在 Google Colab 中打开 [`examples/colab/symplect3d_gpu_verify.ipynb`](../examples/colab/symplect3d_gpu_verify.ipynb)，并切换到 GPU 运行时（**代码执行程序 → 更改运行时类型 → GPU**）。

该笔记本同时面向 **Google AI Pro（200 CU：T4 / L4 / A100 / G4）** 与 **免费 T4** 用户设计：

1. **Cell 1 — GPU、系统与驱动检查**：运行 `nvidia-smi`，记录 GPU 型号、驱动版本、显存与系统信息，并提示节省算力单元（CU）的做法（优先用 T4 或 L4 验证，确认通过后再按需切换到 A100/G4）。
2. **Cell 2 — 无头 Vulkan 加载器配置**：安装 `libvulkan1` 与 `vulkan-tools`，妥善处理 Ubuntu 与 NVIDIA 570/580+ 常见的 Vulkan 加载器/ICD 不匹配问题（通过 `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` 锁定 `nvidia_icd.json`，或在必要时生成指向实际 `libGLX_nvidia.so.0` 的 ICD 文件），并 **明确断言 `vulkaninfo --summary` 识别到真实 NVIDIA 硬件 Vulkan 设备**（显式拒绝 `llvmpipe`、`lavapipe`、`SwiftShader` 软件回退）。
3. **Cell 3 — 安装 Rust、克隆仓库、构建与验证**：安装 Rust `stable`，按可配置的 `GIT_REF`（`main` 或后续 v0.5.0 GPU 分支）克隆 `tuzuminami/symplect3d`，使用 `--release --locked --features wgpu` 构建，验证 `symplect3d info`，执行 `SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND=vulkan cargo test --locked --features wgpu`（默认运行 `tests/gpu.rs` + `gpu::tests` 以节省 CU，可切换为全量套件），运行 `examples/gpu_particles.rs`，并自动检测该分支是否已包含 v0.5.0 `--gpu` CLI 参数。
4. **Cell 4 — 生成结构化报告并可选保存到 Google Drive**：生成 `/content/symplect3d_gpu_report.json` 与 `/content/symplect3d_gpu_report.md`，提供一键复制到 Google Drive 或下载到本地的选项，防止 `/content` 重置导致结果丢失。
5. **Cell 5 — 断开运行时提醒**：提示用户在保存报告后立即断开运行时（**代码执行程序 → 断开连接并删除运行时**，或勾选 `DISCONNECT_RUNTIME_NOW = True`），避免空闲消耗 CU。

### 无 GPU Linux 主机上的软件回退测试

在无 GPU 的 Linux 环境下如需验证内核逻辑，可安装 `mesa-vulkan-drivers`（lavapipe）并在 `gpu_particles` 中显式传入 `any`：

```bash
WGPU_BACKEND=vulkan LP_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  cargo run --release --locked --features wgpu --example gpu_particles -- 20000 20 any
```

软件回退结果仅用于逻辑验证，不可作为 NVIDIA 硬件验证或性能证据。

## 4. 记录验证证据

请遵循 [AGENTS.md](../AGENTS.md) 与 [CONTRIBUTING.md](../CONTRIBUTING.md)：

- 明确区分实测数据、估算值与尚未验证的环境。
- 记录精确的提交 SHA、Rust 版本、系统与驱动版本、适配器名称、后端（`metal` / `vulkan` / `dx12`）、运行命令及逐位一致的状态哈希。
- 将生成的证据保存在被 Git 忽略的 `out/` 目录中，分享前确认不含本机主目录路径。
