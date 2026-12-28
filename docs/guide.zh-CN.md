[English](guide.md) | [日本語](guide.ja.md) | 简体中文 | [返回入门页](../README.zh-CN.md)

# symplect3d 详细指南 (v0.1.3)

> **symplect3d** 是一套独立于 CUDA 的 Rust 库和命令行工具，用于构建程序化 3D 场景、同步渲染 Beauty 与 Clay，并合成自然环境音。

本指南是[入门 README](../README.zh-CN.md) 的延续，内容包括实测环境、全部命令、数学公式及其对应代码、架构与不变量，以及与 AI 智能体协作的流程。

## 目录

- [1. 概述与设计理念](#1-概述与设计理念)
- [2. 前置环境与已验证运行环境](#2-前置环境与已验证运行环境)
  <br>[已验证环境 · 2026-12-28 JST](#已验证环境--2026-12-28-jst) · [在 macOS · Apple Silicon 上的验证 · 2026-12-28 JST](#在-macos--apple-silicon-上的验证--2026-12-28-jst) · [冒烟渲染 · 640×360 · 2 个 Rayon 线程](#冒烟渲染--640360--2-个-rayon-线程)
- [3. 安装与快速开始](#3-安装与快速开始)
  <br>[构建并查看内置场景](#构建并查看内置场景) · [分七个阶段绘制一张画面](#分七个阶段绘制一张画面) · [渲染两个场景并导出 QA JSON](#渲染两个场景并导出-qa-json) · [用 OpenCV 检查两组图像](#用-opencv-检查两组图像) · [性能测试与可复现性检查](#性能测试与可复现性检查) · [预览单帧硬切](#预览单帧硬切) · [布料模拟](#布料模拟) · [线绳模拟](#线绳模拟) · [皮肤着色](#皮肤着色) · [皮肤上流淌的液体](#皮肤上流淌的液体) · [台风中的飞叶](#台风中的飞叶) · [模拟惊鹿并听取敲击声](#模拟惊鹿并听取敲击声) · [在 GPU 上运行内核](#在-gpu-上运行内核) · [合成自然环境音并编码预览视频](#合成自然环境音并编码预览视频) · [CLI 命令参考](#cli-命令参考) · [Rust 库调用示例](#rust-库调用示例)
- [4. 数学公式与代码的对应关系](#4-数学公式与代码的对应关系)
  <br>[4.1 一张画面的七个阶段](#41-一张画面的七个阶段) · [4.2 距离场与球体追踪](#42-距离场与球体追踪) · [4.3 平滑并集](#43-平滑并集) · [4.4 软阴影](#44-软阴影) · [4.5 噪声与云](#45-噪声与云) · [4.6 波的叠加](#46-波的叠加) · [4.7 积分方法与名称](#47-积分方法与名称) · [4.8 布料与线绳](#48-布料与线绳) · [4.9 次表面散射](#49-次表面散射) · [4.10 惊鹿](#410-惊鹿) · [4.11 色调曲线](#411-色调曲线) · [4.12 抖动](#412-抖动)
- [5. 架构与核心不变量（AI 智能体契约）](#5-架构与核心不变量ai-智能体契约)
  <br>[水流、运动与声音的耦合](#水流运动与声音的耦合) · [模块地图](#模块地图) · [核心不变量](#核心不变量)
- [6. AI 工作流与多智能体编排经验](#6-ai-工作流与多智能体编排经验)
  <br>[6.1 分层多智能体编排](#61-分层多智能体编排) · [6.2 结合 OpenCV 进行视觉评审](#62-结合-opencv-进行视觉评审) · [6.3 分阶段质检与迭代](#63-分阶段质检与迭代)
- [7. 路线图](#7-路线图)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

## 1. 概述与设计理念

设计灵感来自 **NVIDIA Warp**。可在 Rust 中组合物理场、有符号距离函数（SDF）和粒子计算内核。CPU 后端采用 Rayon 和按分量分开存储的数组（`Vec3SoA`），无需 GPU、CUDA、外部网格、照片纹理、实拍视频或音频采样。

每个采样点只做一次主光线求交，两个通道共享命中或未命中的结果，几何偏差为 **0 px**。Clay 的三个通道由同一个亮度值生成，确保 **R == G == B**。CLI 和 JSON 报告便于人工复核和 AI 智能体自动检查。

一帧画面的完整流程：

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/pipeline-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/pipeline-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/pipeline-dark.svg">
  <img src="images/plates/pipeline-light.svg" width="100%" alt="从场景（Scene）到场（Fields）再到一次求交（One hit），随后分为 Beauty 与 Clay，在质检（QA）处汇合，最后输出影像（Film）。每一站都标有源文件名。">
</picture></p>

## 2. 前置环境与已验证运行环境

构建库和 CLI 需要 Rust 与 Cargo **1.85 或更高版本**（Edition 2021）。可选工具包括用于诊断的 Python **3.10 或更高版本**、OpenCV 和 NumPy，以及用于视频的 FFmpeg（含 libx265）和 FFprobe。

### 已验证环境 · 2026-12-28 JST

| 项目 | 本机实测结果 |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie) · `Linux 6.12.115+ x86_64` |
| CPU / RAM | Intel(R) Xeon(R) Processor · 8 vCPUs · 15 GiB RAM · 0 B swap |
| Rust / Cargo | `rustc 1.85.1` / `cargo 1.85.1` |
| FFmpeg / FFprobe | `ffmpeg 7.1.6` / `ffprobe 7.1.6` |
| Python / OpenCV / NumPy | `Python 3.13.5` / `OpenCV 5.1.0` (`opencv-python-headless 5.1.0.95`) / `NumPy 2.5.5` |
| `CARGO_BUILD_JOBS=2 cargo test` | **189 passed, 0 failed** · 137 项库测试 + 31 项集成测试 + 1 项示例测试 + 20 项文档测试 · 编译警告 0 项 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py` | **11 passed, 0 failed** |
| `cargo test --features wgpu --test gpu` | **11 passed, 0 failed** · 在 lavapipe 和 llvmpipe 上运行，未测试真实 GPU |
| 风声 · `sunset_pole_clouds` · 3.00 s | `16.0 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

### 在 macOS · Apple Silicon 上的验证 · 2026-12-28 JST

各项检查在 `508a33c` 上运行，耗时在其父提交 `b95e091` 上测量，两者的渲染结果逐字节相同。完整记录见 [issue #8](https://github.com/tuzuminami/symplect3d/issues/8)，包括不同线程数和分辨率下的耗时，以及供比对的校验和。

| 项目 | 这台 Mac 的实测结果 |
| --- | --- |
| OS / Kernel | macOS 27.2.1 · `Darwin 27.2.0 arm64` |
| CPU / GPU / RAM | Apple M3 Pro · 5 个性能核心 + 6 个能效核心 · 14 核 GPU · 18 GB RAM |
| Rust / Cargo | `1.99.1`，并用 `1.85.1` 再次运行了各项检查 |
| Python / OpenCV / NumPy | `Python 3.10.11` / `OpenCV 5.1.0` / `NumPy 2.2.6` |
| `cargo test` | **145 passed, 0 failed** · 103 项库测试 + 26 项集成测试 + 16 项文档测试 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | 使用 Rust 1.85.1 **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py` | **11 passed, 0 failed** |
| `cargo test --features wgpu --test gpu` | **8 passed, 0 failed** · 通过 Metal 在 Apple M3 Pro 的 GPU 上运行 |
| 风声 · `sunset_pole_clouds` · 3.00 s | `11.1 ms` · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |
| 冒烟渲染 · `sunset_pole_clouds` | 渲染耗时 `179.6 ms` · CPU 时间 `360.0 ms` |
| 冒烟渲染 · `snow_shore_macro` | 渲染耗时 `431.7 ms` · CPU 时间 `860.0 ms` |

冒烟渲染的设置与下一节相同。下一节表中的各项 QA 数值在这台 Mac 上全部相同，包括两个场景的 `geometry_hash`。四个 PNG 文件与 Linux 上生成的文件逐字节一致。测量期间，这台 Mac 上还有其他任务在运行。

此后的改动让两个场景都变快了。在 v0.1.2 的基础上，海岸场景改为每次同时追踪四条光线，云的密度改为每次同时计算四步。同样的冒烟渲染中，`sunset_pole_clouds` 的渲染耗时为 `67.0 ms`、CPU 时间为 `120.0 ms`，`snow_shore_macro` 的渲染耗时为 `153.1 ms`、CPU 时间为 `270.0 ms`（2 个线程，10 次的中位数，期间有其他任务运行）。

Windows（x86-64）仅在 GitHub Actions 上运行过自动测试。尚未在 Linux ARM64 或 Intel Mac 上验证。

在任一平台运行 `cargo test --lib portable`，即可检查正弦、指数和幂函数返回的比特是否与本机相同。

### 冒烟渲染 · 640×360 · 2 个 Rayon 线程

使用发布构建，设置 `--pass both --frame 0 --frames 1 --fps 30 --samples 1` 和 `RAYON_NUM_THREADS=2`，取每个场景 10 次渲染耗时的中位数。`scripts/bench.py` 将当前构建与 v0.1.0 交替运行。渲染耗时包括光线追踪、着色和几何哈希计算。CPU 时间是整个进程中所有线程使用的 CPU 时间之和，包括 QA 和 PNG 写入。共享主机的负载会影响耗时。

在本机将 Rayon 线程数分别设为 1、2、4，每种设置各渲染 5 次。两个场景每次生成的两张 PNG 和 QA JSON 均与 v0.1.0（`4810ba3`）逐字节一致。

| 指标 | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| 渲染耗时 | `288.4 ms` | `550.1 ms` |
| 同次测量的 v0.1.0 渲染耗时 | `614.9 ms` | `1469.7 ms` |
| CPU 时间 | `580.0 ms` | `1100.0 ms` |
| 同次测量的 v0.1.0 CPU 时间 | `1230.0 ms` | `2940.0 ms` |
| `total_pixels` | `230,400` | `230,400` |
| `geometry_parity_mismatch_px` | `0 px` | `0 px` |
| `clay_max_chroma_diff` | `0` | `0` |
| `clay_non_neutral_px` | `0` | `0` |
| `clay_pct_neutral` | `100.0%` | `100.0%` |
| `clay_edge_overlap_ratio` | `0.9608` | `0.7868` |
| `sobel_gradient_correlation` | `0.905393` | `0.490933` |
| `beauty_mean_luma` | `202.609` | `172.217` |
| `clay_mean_luma` | `124.997` | `137.001` |
| `beauty_clipped_white_pct` | `0.0000%` | `0.7622%` |
| `geometry_hash` | `d3ae9c45d33a497d` | `a1bea83164558379` |
| `engine_matches_images` | `true` | `true` |
| Rust + OpenCV | **PASS** | **PASS** |

合并 #10 和 #11 后，在同一台 Linux x86_64 主机上用 `scripts/bench.py` 与 `b4250b9` 的 `main` 进行了比较（交替渲染各 10 次的中位数，期间有其他任务运行）。`sunset_pole_clouds` 的渲染耗时在 1 个线程时从 `749.2 ms` 降至 `252.1 ms`，2 个线程时从 `377.8 ms` 降至 `128.1 ms`，4 个线程时从 `192.1 ms` 降至 `68.2 ms`；CPU 时间从 `760.0 ms` 降至 `260.0 ms`。`snow_shore_macro` 与 `b4250b9` 的差距在约 1% 以内。两个场景的所有 PNG 和 QA JSON 均与 `b4250b9` 逐字节一致，160×90 时间轴的全部 900 帧也一致，3 秒的 WAV 文件同样一致。

## 3. 安装与快速开始

### 构建并查看内置场景

```bash
git clone https://github.com/tuzuminami/symplect3d.git
cd symplect3d
export RAYON_NUM_THREADS=2
CARGO_BUILD_JOBS=2 cargo test
CARGO_BUILD_JOBS=2 cargo build --release
./target/release/symplect3d info
./target/release/symplect3d list-scenes
```

### 分七个阶段绘制一张画面

这条命令绘制立在水中的石环，从距离场一直到完成图，并输出 QA 报告。除 Rust 外无需其他工具。参数依次为宽度、高度、每像素采样数和输出目录。

```bash
cargo run --release --example render_stages -- 1280 720 4 out/render_stages
```

以上数值即默认值。输出为 `1_distance.png` 至 `7_beauty.png` 七个文件，各自的含义见 [4.1 节](#41-一张画面的七个阶段)。

### 渲染两个场景并导出 QA JSON

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene sunset_pole_clouds --pass both \
  --width 640 --height 360 --frame 0 --frames 1 --fps 30 --samples 1 \
  --out ./out/pole --qa-json ./out/pole/qa.json

RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene snow_shore_macro --pass both \
  --width 640 --height 360 --frame 0 --frames 1 --fps 30 --samples 1 \
  --out ./out/shore --qa-json ./out/shore/qa.json
```

### 用 OpenCV 检查两组图像

请在 Python 虚拟环境中运行。若已安装所需软件包，可跳过首行。

```bash
python3 -m pip install opencv-python-headless numpy
python3 -m unittest scripts/test_qa_diagnostics.py

python3 scripts/qa_diagnostics.py \
  --beauty ./out/pole/beauty_0000.png \
  --clay ./out/pole/clay_0000.png \
  --qa-json ./out/pole/qa.json \
  --diag-out ./out/pole/diag &&
python3 scripts/qa_diagnostics.py \
  --beauty ./out/shore/beauty_0000.png \
  --clay ./out/shore/clay_0000.png \
  --qa-json ./out/shore/qa.json \
  --diag-out ./out/shore/diag
```

输入需为分辨率相同的两张 RGB8 图像。指定 `--qa-json` 时，脚本会比对分辨率与两张图像解码后 RGB 数据的 CRC32，报告与图片不匹配时判定失败。省略报告时，`pass` 只检查 Clay 是否为中性灰，几何字段为 `null`。退出码 `0` 表示通过，`1` 表示 QA 失败，`2` 表示输入或读写错误。旧报告若缺少两个 CRC32 字段，请重新生成。

Canny 重合率表示距 Beauty 边缘 1 px 以内的 Clay 边缘比例。Sobel 值为梯度幅值的皮尔逊相关系数。两项均受着色影响，无定义时返回 `null`。平均亮度按 Rec.709 权重计算编码后的像素值，纯白溢出率统计三个通道均不低于 250 的像素。色调曲线不会使三个通道同时达到 255，而从 250 起高光细节已经丢失。

| `--diag-out` | 诊断图说明 |
| --- | --- |
| `diag_edge_overlay.png` | 绿色为 Clay，红色为 Beauty，黄色为边缘完全重合 |
| `diag_clay_chroma_heatmap.png` | 通道差放大 32 倍，中性灰显示为黑色 |
| `diag_split_beauty_clay.png` | 左侧 Beauty，右侧 Clay，按原尺寸对比 |

### 性能测试与可复现性检查

```bash
python3 scripts/bench.py --threads 1 2 4 --runs 5
python3 scripts/bench.py --baseline ../older/target/release/symplect3d --json ./out/bench.json
```

脚本渲染两个场景，并在所有运行次数和线程数之间比较两张 PNG 与 QA JSON 的 SHA-256。指定 `--baseline` 时会交替运行两个构建，并检查两者的输出是否一致。脚本会输出渲染耗时的中位数和最小值，以及在共享主机上波动较小的 CPU 时间。`--json` 需要指定文件名。退出码 `0` 表示输出全部一致，`1` 表示输出不一致、渲染失败或报告写入失败，`2` 表示参数无效。

在本机上，使用 `RUSTFLAGS="-C target-cpu=native"` 的构建与默认构建输出的文件完全一致。在 640×360 分辨率下使用 2 个线程，交替运行两种构建各 5 次，海岸场景的 CPU 时间中位数减少了 10.5%，电线杆场景减少了 8.2%。分发二进制文件时建议使用可移植的默认构建。

### 预览单帧硬切

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass timeline --width 160 --height 90 \
  --frame 239 --frames 2 --fps 30 --samples 7 \
  --out ./out/cut --qa-json ./out/cut/qa.json
```

`--pass timeline` 每帧输出一张 PNG。在 30 fps 下，`timeline_0239.png` 是 Beauty，`timeline_0240.png` 是 Clay。30 秒预设根据 `--fps` 调整帧号，在 `[8, 13)` 秒和 `[21, 25)` 秒使用 Clay。30 fps 时，第 240–389 帧和第 630–749 帧为 Clay，0–899 帧中的其余帧为 Beauty。超出预设范围的请求会被拒绝。

多帧渲染时，示例中的 `--qa-json ./out/cut/qa.json` 会生成 `qa_0239.json` 和 `qa_0240.json`。每份报告都描述内部计算的两个通道。若要为 OpenCV 保存两张 PNG，请使用 `--pass both`。

### 布料模拟

```bash
RAYON_NUM_THREADS=2 cargo run --release --example cloth_drape -- 64 60 ./out/cloth
```

示例让丝绸、亚麻、羊毛和湿棉布的方巾在阵风中落到球上，共模拟 60 帧，输出每帧耗时的中位数和最小值以及状态哈希，并为每种布料写出一个 OBJ 网格。改变线程数时哈希必须保持不变。参数依次为每边顶点数、帧数和可选的输出目录。内置场景目前还不会渲染布料。

在这台共享主机上，64×64 顶点的布料每帧耗时中位数为 3.3～3.5 ms（16 个子步，包含风场噪声计算）。达到 65,536 个顶点的布料会使用 Rayon 工作线程。在 8 个 vCPU、平均负载约为 20 时，256×256 顶点的耗时中位数在单线程下为 54～79 ms，在 4 线程下为 33～148 ms，最快的一帧分别为 46 ms 和 26 ms。每个子步有三个短暂的并行阶段，都要等待最慢的线程，因此在繁忙的机器上请用单线程计算大块布料。

### 线绳模拟

```bash
RAYON_NUM_THREADS=2 cargo run --release --example thread_curtain -- 200 45 ./out/threads 960 540 4
```

示例把羊毛、丝绸、棉、尼龙线和头发挂在横杆上，让风把它们吹向一个球。在同样的风中，头发比毛线飘得远得多。程序输出每种纤维每帧耗时的中位数和最小值以及状态哈希，改变线程数时哈希必须保持不变。指定输出目录后，还会把最后一帧渲染为 Beauty 和 Clay，写出 QA JSON，如果有任何一种纤维不可见则报错退出。比一个像素更细的纤维按一个像素的宽度绘制。参数依次为线的总数、帧数、可选的输出目录、宽度、高度和每像素采样数。内置场景目前还没有使用线绳。

在这台共享主机上，2,000 根各有 49 个顶点的线推进一帧，耗时中位数在单线程下为 43～49 ms，2 线程为 26～43 ms，4 线程为 12～34 ms（16 个子步，包含风场噪声计算，每种纤维和线程数各运行 3 次）。最快的一帧分别为 42、21 和 11 ms。1、2、4 线程的状态哈希、PNG 和 QA JSON 完全一致。

### 皮肤着色

```bash
RAYON_NUM_THREADS=2 cargo run --release --example skin_fingers -- 960 540 4 ./out/skin
```

示例从侧面照亮四根手指，并渲染 Beauty 和 Clay。浅色、泛红、中等和深色皮肤的颜色完全由黑色素和血液含量决定。红光会越过明暗交界线，并透过指间的薄蹼。参数依次为宽度、高度、每像素采样数和可选的输出目录，目录中会保存两张 PNG 和 QA JSON。程序会输出 QA 报告。两张空白图像也能达到 0 px 一致，因此画面中没有皮肤时程序会以失败退出。内置场景目前还没有使用皮肤。

在这台共享主机上，每种皮肤的查找表计算约需 5 ms。以 640×360、每像素 1 个采样渲染一帧，在主机繁忙时运行 5 次，中位数为单线程 442 ms、2 线程 206 ms、4 线程 126 ms，最快分别为 225 ms、114 ms 和 71 ms。各线程数生成的 PNG 逐字节一致。

### 皮肤上流淌的液体

```bash
RAYON_NUM_THREADS=2 cargo run --release --example shower_film -- 30 960 540 4 ./out/film
```

示例用两股细流把等量的水、黏液和洗发水浇到三条凹凸不平、向后倾斜 20 度的皮肤上。1 秒后，水已铺成薄膜并大部分流走，黏液和洗发水仍以厚厚的一团缓慢下滑。程序会输出每种液体每帧耗时的中位数和最短值、剩余体积，以及原始状态的哈希，哈希不得随线程数变化。最后一帧会渲染为 Beauty 和 Clay 并输出 QA 报告，如果画面中缺少任何一条皮肤则以失败退出。参数依次为帧数、宽度、高度、每像素采样数和可选的输出目录，目录中会保存两张 PNG 和 QA JSON。内置场景目前还没有使用液膜。

在这台共享主机上（8 个 vCPU，平均负载约为 15），72×144 个网格推进一帧的中位数，水在单线程下为 38 ms、2 线程为 28 ms、4 线程为 24 ms，两种稠液体依次为 159–169 ms、100–116 ms 和 91–93 ms（各 24 帧）。最快的一帧在单线程下为水 30 ms、稠液体 87 ms，4 线程下为 16 ms 和 48 ms。网格为 0.5 mm 时，水每帧约需 230 个子步，稠液体约需 700 个。1、2、4 线程的状态哈希、PNG 和 QA JSON 完全一致。

### 台风中的飞叶

```bash
RAYON_NUM_THREADS=2 cargo run --release --example typhoon_leaves -- 600 30 ./out/leaves 960 540 4
```

示例让枫叶、樟树叶和竹叶在 18 m/s 并伴有强阵风的风中飞过一根柱子。程序会输出每种叶子每帧耗时的中位数和最短值，以及原始状态的哈希，哈希不得随线程数变化。指定输出目录后，还会把最后一帧渲染为 Beauty 和 Clay，保存 QA JSON，如果画面中没有叶子则以失败退出。参数依次为叶子总数、帧数、可选的输出目录、宽度、高度和每像素采样数。内置场景目前还没有使用叶子。

在这台共享主机上，10,000 片叶子推进一帧，无论线程数多少都消耗约 27 ms 的 CPU 时间（64 个子步，包含风场噪声计算）。默认的 16 个子步约为 9 ms。最快的一帧在单线程下为 12.7 ms，2 线程为 12.3 ms，4 线程为 3.5 ms。其他任务使 8 个 vCPU 的平均负载保持在 11 左右，因此每种线程数各 9 次运行的中位数波动很大，单线程为 21～35 ms，2 线程为 24～36 ms，4 线程为 7～25 ms。各线程数的状态哈希、PNG 和 QA JSON 完全一致。

### 模拟惊鹿并听取敲击声

```bash
RAYON_NUM_THREADS=2 cargo run --release --example shishi_odoshi -- 20 640 360 1 ./out/garden
```

水以每秒 0.1 L 的流量注入竹筒。竹筒绕支点倾斜，将水倒入石盆，随后回摆并敲击石头。参数依次为整秒数、宽度、高度、每像素采样数和可选的输出目录。首次碰撞需要至少 7 秒，要听到回摆的敲击声请指定至少 8 秒。示例渲染出水流量最大的时刻，写入 `beauty.png`、`clay.png`、`qa.json` 和 `knock.wav`。如果没有发生碰撞、画面中缺少某种材质或 QA 未通过，程序会报错。

运行上述命令得到的状态哈希为 `e96d8358d1f493f5`，单声道采样哈希为 `b30837ca51bfc773`。使用 1、2、4 个线程时，四个文件均逐字节一致。在这台主机上，每种线程数各运行三次，耗时中位数为模拟 20 秒运动 22.4–22.5 ms，合成音频并计算哈希 14.2–14.6 ms，渲染按线程数依次为 1544.3、791.9、392.1 ms。

### 在 GPU 上运行内核

```bash
cargo run --release --features wgpu -- info
RAYON_NUM_THREADS=2 cargo run --release --features wgpu --example gpu_particles -- 100000 30
```

启用 cargo 特性 `wgpu` 后，可通过 Vulkan、Metal、DirectX 12 或 OpenGL ES 进行 GPU 计算。该特性默认关闭，因此普通构建依然小巧，也不需要图形驱动。示例先在 CPU 上推进阵风中的雪花，再在 GPU 上把同样的计算做两遍：第一遍使用原生 `f32`，第二遍只用整数运算。它会输出每次运行的每步耗时和原始状态哈希，只要有一位不同就会失败。参数依次为粒子数和步数。图像仍在 CPU 上渲染。

如果没有 GPU，可以安装软件驱动（Debian 或 Ubuntu 上为 `mesa-vulkan-drivers`），并将第三个参数设为 `any`。运行以下命令可复现单线程 Vulkan 测试。

```bash
WGPU_BACKEND=vulkan LP_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  cargo run --release --features wgpu --example gpu_particles -- 20000 20 any
```

将 20,000 个粒子推进 20 步后，CPU 和 Mesa 25.0.7 的两种软件驱动在 1、2、4 个线程下，无论采用哪种运算方式，都得到相同的状态哈希 `bc81b0a03c94d436`。示例逐位比较位置和速度，包括零的符号位。单线程下，Rust 每步实际耗时的中位数为 3.43 ms（10 次）。两种驱动的耗时如下（各 5 次，含数据传输）：

| 驱动 | 原生 `f32` | 仅整数运算 |
| --- | --- | --- |
| lavapipe (Vulkan) | 3.79 ms | 13.43 ms |
| llvmpipe (OpenGL) | 3.51 ms | 13.53 ms |

两种驱动均在 CPU 上运行，本身都不会融合或重排运算。Apple M3 Pro 的 GPU 通过 Metal 运行时，这两种情况都会发生：直接用 WGSL 运算符编写的 `a * b + c` 在 50,000 组输入中有 8,703 组与 CPU 不同，且每次都等于融合乘加的结果。改用 `gpu::NATIVE` 的运算后，所有结果都与 CPU 一致。该示例在两种运算方式下也都与 CPU 逐位一致，每步耗时如下（含数据传输，10 次的中位数 / 最小值，期间有其他任务在运行）：

| 粒子数 × 步数 | CPU | 原生 `f32` | 仅整数运算 |
| --- | --- | --- | --- |
| 20,000 × 20 | 2.37 / 1.41 ms（1 个线程） | 0.27 / 0.26 ms | 0.42 / 0.41 ms |
| 100,000 × 30 | 4.90 / 3.55 ms（2 个线程） | 0.47 / 0.45 ms | 1.25 / 1.25 ms |
| 1,000,000 × 30 | 21.42 / 17.07 ms（11 个线程） | 3.76 / 3.71 ms | 11.40 / 11.37 ms |

其他厂商的 GPU 尚未验证。

`ParticleField::step` 每步只计算一次随时间变化的阵风分量，供所有粒子共享。将 20,000 个粒子推进 40 步时，与逐粒子计算相比，1、2、4 个线程下的 CPU 时间中位数降低了 7.5%～8.9%（每种线程数交替运行两个版本，各 7 次）。实际耗时随主机负载波动。

### 合成自然环境音并编码预览视频

音频命令复现上表的风声。可选的视频示例渲染 90 帧，生成 3 秒的 HEVC 预览。若要输出 4K，请在渲染时使用 `--width 3840 --height 2160`。`-vf` 一行会转换为 BT.709 并写入标记，省略后高清和 4K 播放器会出现偏色。

```bash
./target/release/symplect3d audio --scene sunset_pole_clouds \
  --duration 3.0 --out ./out/pole_wind.wav
```

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass beauty --width 320 --height 180 \
  --frame 0 --frames 90 --fps 30 --samples 1 --out ./out/clip

ffmpeg -n -threads 2 -filter_threads 2 -framerate 30 -i ./out/clip/beauty_%04d.png -i ./out/pole_wind.wav \
  -vf "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709" \
  -c:v libx265 -x265-params pools=2:frame-threads=1 \
  -crf 18 -pix_fmt yuv420p10le -tag:v hvc1 \
  -c:a aac -b:a 192k -movflags +faststart ./out/preview.mp4
```

### CLI 命令参考

| 命令 | 选项 | 输出 |
| --- | --- | --- |
| `info` | — | 版本、后端、线程数和 CUDA 需求；启用特性 `wgpu` 时还会列出 GPU 适配器 |
| `list-scenes` | — | 场景名称和描述 |
| `render` | `--scene`, `--pass`, `--width`, `--height`, `--frame`, `--frames`, `--fps`, `--samples`, `--out`, `--qa-json` | PNG 序列与可选的 QA 报告 |
| `audio` | `--scene`, `--duration`, `--out` | 48 kHz / 24-bit / stereo WAV |

- `--scene` 可选 `sunset_pole_clouds`（`pole`，默认）或 `snow_shore_macro`（`shore`）。`--pass` 可选 `beauty`、`clay`、`both`（默认）、`split` 或 `timeline`。
- 宽、高、帧数、帧率与采样数必须为正整数。单边上限为 32,768 px，单帧最多 67,108,864 个像素，每像素最多 16,777,216 次采样。帧号从 0 开始，必须在 `u32` 范围内。
- `--duration` 必须为有限正数，四舍五入后至少有一个立体声采样帧，并符合 32 位 RIFF 的容量限制。用 `--help` 查看默认值，用 `--version` 查看版本。
- 退出码 `0` 表示成功，`1` 表示渲染、QA 或读写失败，`2` 表示参数无效。即使 `| head` 等命令提前关闭标准输出，渲染也会继续完成。
- PNG、报告与 WAV 只有在写入完成后才会以指定的文件名出现。运行失败或中断时不会留下不完整的文件，原有文件也会保留。如果写好的文件无法重命名为目标名称，运行会失败，错误信息中会给出保存新内容的隐藏文件 `.symplect3d-*.tmp` 的名称。强制结束进程也可能留下这类文件。请在确认没有任务正在使用该目录后再删除，并且不要用这种名称作为输出文件名。如果 `render` 的两个输出通过符号链接（在 Linux 和 macOS 上还包括硬链接）指向同一个文件，或者无法检查某个输出位置，程序会停止。
- 替换已有文件时会保留权限位，但不会保留访问控制列表（ACL）和扩展属性。在 Linux 上，原本通过 ACL 只共享给某个用户的私有文件，替换后整个用户组都能读取。请改用目录的默认 ACL 设置这类限制，新文件会继承它。链接、设备、有多个硬链接的文件、所有者或用户组与新建文件不同的文件，以及无法在旁边创建新文件的文件（例如位于只读目录中），都会直接写入，因此中断时可能留下不完整的内容。

### Rust 库调用示例

```bash
cargo add --git https://github.com/tuzuminami/symplect3d
```

Cargo 会忽略依赖包的 release 配置。要达到上述速度，请在自己工作区的 `[profile.release]` 中设置 `codegen-units = 1` 和 `lto = "fat"`。输出不受这些设置影响。

```rust,no_run
use symplect3d::backend::CpuRayonBackend;
use symplect3d::qa::QaReport;
use symplect3d::render::{try_render_dual, RenderConfig};
use symplect3d::scenes::SunsetPoleCloudsScene;

fn main() -> std::io::Result<()> {
    let scene = SunsetPoleCloudsScene::new();
    let cfg = RenderConfig { width: 640, height: 360, frame: 0, fps: 30, samples: 1 };
    let pair = try_render_dual(&scene, &CpuRayonBackend::new(), cfg)?;
    let qa = QaReport::evaluate("sunset_pole_clouds", cfg.frame, &pair);
    assert!(qa.pass && qa.geometry_parity_mismatch_px == 0 && qa.clay_max_chroma_diff == 0);

    std::fs::create_dir_all("out/example")?;
    pair.beauty.save_png("out/example/beauty.png")?;
    pair.clay.save_png("out/example/clay.png")?;
    qa.save_json("out/example/qa.json")
}
```

实现 `render::Scene` 即可绘制自定义几何体，向 `ParticleField::step_with` 传入闭包即可运行自定义受力内核。本 crate 重新导出了向量类型库 `glam`。

## 4. 数学公式与代码的对应关系

每一部分都按“图 → 一句话说明 → 公式 → 对应代码”的顺序排列。跳过公式也能读懂。函数名链接指向 v0.1.3 的对应行，旁边的文件名链接指向当前文件。

图中的曲线、等值线和网格都来自公开 API 的实际输出。运行 `python3 docs/figures/build.py` 会执行 [`examples/figure_data.rs`](../examples/figure_data.rs) 并重新绘制。绘图规范见 [`docs/figures/STYLE.md`](figures/STYLE.md)（英文）。

### 4.1 一张画面的七个阶段

运行 `cargo run --release --example render_stages` 即可绘制全部七张。场景是立在水中的石环，代码见 [`examples/render_stages.rs`](../examples/render_stages.rs)。

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;阶&#8288;段&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 画面内容 | 计算函数 |
|---|---|---|
| <img src="images/stage-distance.jpg" width="260" alt="石环剖面周围的等距线"> | **1 距离。** 石环的剖面。每个点都知道离最近的表面有多远。 | `op_smooth_union`、`fbm3` |
| <img src="images/stage-steps.jpg" width="260" alt="步数较多的轮廓呈亮色的石环"> | **2 步数。** 每条光线询问距离的次数。擦过边缘的光线次数最多。 | `sphere_trace` |
| <img src="images/stage-depth.jpg" width="260" alt="近处明亮、远处较暗的深度图"> | **3 深度。** 光线击中表面前走过的长度。 | `Hit::t` |
| <img src="images/stage-normal.jpg" width="260" alt="用颜色表示表面朝向的图"> | **4 法线。** 用颜色表示表面的朝向。 | `estimate_normal` |
| <img src="images/stage-clay.jpg" width="260" alt="像灰色黏土模型的石环"> | **5 Clay。** 在同一次求交结果上只打灰色的光。 | `Scene::shade_clay`、`clay_to_u8` |
| <img src="images/stage-light.jpg" width="260" alt="高光部分过曝的彩色石环"> | **6 光照。** 材质、太阳、天空与阴影，过亮处直接截断为白色。 | `Scene::shade_beauty`、`soft_shadow` |
| <img src="images/stage-beauty.jpg" width="260" alt="高光柔和的完成图"> | **7 Beauty。** 同样的光照经过色调曲线和抖动后的完成图。 | `tonemap_agx`、`triangular_dither` |

第 5 与第 7 阶段由同一次调用得到。每个采样点只追踪一次光线，并把同一个命中结果交给两种着色。

[`try_render_dual`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/render.rs#L291-L393), [`save_png`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/render.rs#L111-L123) · [`src/render.rs`](../src/render.rs)

### 4.2 距离场与球体追踪

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/march-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/march-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/march-dark.svg">
  <img src="images/plates/march-light.svg" width="100%" alt="从侧面看同一只眼睛发出的两条光线。沿光线排列的圆表示可以安全前进的距离。一条光线逐步缩短步长并击中岩石，另一条从横杆下方穿过，没有击中任何物体。">
</picture></p>

光线先询问离最近的表面还有多远，然后放心地前进这段距离。如此反复，直到距离接近零。

```math
\begin{aligned}
t_{i+1} &= t_i + \max\left(d_i,\ \tfrac{1}{2}\tau_i\right) \\
\tau_i &= \varepsilon\,(1 + 0.015\,t_i) \\
\text{hit when}\quad d_i &\lt \tau_i
\end{aligned}
```

$`d_i`$：第 $`i`$ 步的距离。$`t_i`$：已经走过的长度。$`\varepsilon`$：容差。远处的一个像素会覆盖更大的表面，因此容差随 $`t_i`$ 增大。

法线是距离增长最快的方向。只需在四面体的四个顶点上取样即可求得。

```math
\mathbf n = \frac{\mathbf g}{\lVert \mathbf g \rVert}, \qquad \mathbf g = \sum_{j=1}^{4} \mathbf k_j\, d(\mathbf p + \eta\,\mathbf k_j)
```

$`\mathbf k_j`$：四个顶点 $`(1,-1,-1)`$、$`(-1,-1,1)`$、$`(-1,1,-1)`$、$`(1,1,1)`$。$`\eta`$：偏移量，不小于容差 $`\tau_i`$。

[`sphere_trace`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L363-L403), [`estimate_normal`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L506-L511) · [`src/sdf.rs`](../src/sdf.rs)

### 4.3 平滑并集

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/union-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/union-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/union-dark.svg">
  <img src="images/plates/union-light.svg" width="100%" alt="用三种 k 值连接两个圆。k 为 0 时两圆分开，0.5 时出现细颈，1.0 时融为一体。虚线是原来的圆。">
</picture></p>

两个形状像水滴一样融合。$`k`$ 决定它们相距多远时开始相互影响。

```math
\begin{aligned}
h &= \frac{1}{2} + \frac{d_2 - d_1}{2k} \qquad (|d_2 - d_1| \lt k) \\
d &= (1-h)\,d_2 + h\,d_1 - k\,h\,(1-h)
\end{aligned}
```

$`d_1, d_2`$：到两个形状的距离。在 $`|d_2-d_1| \lt k`$ 的范围之外，直接取较小的一个。两个距离相等处，表面会向外鼓起 $`k/4`$。

[`op_smooth_union`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L337-L353) · [`src/sdf.rs`](../src/sdf.rs)

### 4.4 软阴影

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/shadow-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/shadow-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/shadow-dark.svg">
  <img src="images/plates/shadow-light.svg" width="100%" alt="斜光下的球与地面阴影。k = 4 时边缘宽而柔和，离球越远越模糊；k = 12 时变窄；k = 64 时几乎是硬边。下方曲线表示到达地面的光量。">
</picture></p>

射向太阳的光线会记住途中离障碍物最近时有多近。勉强擦过的地方就成为半影。

```math
\begin{aligned}
s &= \min\left(1,\ \min_i \frac{k\,h_i}{t_i}\right) \\
t_{i+1} &= t_i + \mathrm{clamp}(h_i,\ \Delta_{\min},\ 0.3\,t_{\max})
\end{aligned}
```

$`h_i`$：在长度 $`t_i`$ 处到场景的距离。$`k`$：阴影的锐度。$`\Delta_{\min}=\min(t_{\max}/250,\,0.02)`$。距离小于 $`\min(t_{\max}/50000,\,10^{-4})`$ 时视为被遮挡，返回 0。

[`soft_shadow`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L615-L651) · [`src/sdf.rs`](../src/sdf.rs)

### 4.5 噪声与云

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/clouds-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/clouds-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/clouds-dark.svg">
  <img src="images/plates/clouds-light.svg" width="100%" alt="从噪声到云的四个步骤：原始噪声、在云层上下边缘淡出、只保留超过阈值的部分、再用更细的噪声侵蚀边缘。">
</picture></p>

云就是去掉稀薄部分的噪声。粗糙的噪声构成主体，高度分布形成平坦的底部和圆润的顶部，更细的噪声侵蚀边缘。

```math
\begin{aligned}
F_n(\mathbf p) &= \frac{\sum_{i=0}^{n-1} 2^{-i}\, N(\mathbf p_i)}{\sum_{i=0}^{n-1} 2^{-i}} \\
\mathbf p_{i+1} &= 2.03\,\mathbf p_i + (13.7,\,-7.3,\,5.1)
\end{aligned}
```

$`N`$：把格点上 0 到 1 的随机数平滑连接得到的值（`value_noise3`）。每增加一层，细节约细一倍，强度减半。

```math
\begin{aligned}
P(h) &= S(0,\,0.18,\,h)\,\bigl(1 - S(0.62,\,1,\,h)\bigr) \\
\mathbf q &= 0.018\,(\mathbf p - 0.65\,t\,\mathbf w) \\
b &= F_4(\mathbf q)\,P(h) - (1 - c) \\
r &= b - 0.18\,\bigl(1 - F_2(2.7\,\mathbf q + (0,\,0.03\,t,\,0))\bigr) \\
\rho &= \mathrm{clamp}(\sigma r,\ 0,\ 1.5)
\end{aligned}
```

$`h`$：在云层中的高度（0 到 1）。$`S`$：`smoothstep`。$`c`$：云量（`coverage`）。$`\mathbf w`$：风。$`\sigma`$：`density_scale`。$`\rho`$：密度。这里没有用噪声扭曲坐标（域扭曲）。

[`value_noise3`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/math.rs#L249-L264), [`fbm`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/math.rs#L269-L291), [`shift_octave3`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/math.rs#L314-L319) · [`src/math.rs`](../src/math.rs)<br>[`CloudField::density_from`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L332-L365) · [`src/field.rs`](../src/field.rs)

### 4.6 波的叠加

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/waves-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/waves-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/waves-dark.svg">
  <img src="images/plates/waves-light.svg" width="100%" alt="长涌浪、斜向交叉的短涌浪和细小波纹相加，形成一个水面。泡沫出现在波峰附近。">
</picture></p>

水面是三项之和：一道长涌浪、一道与之斜向交叉的短涌浪，以及形成细波纹的噪声。它不是流体计算，因此无法表现破碎的浪。

```math
\begin{aligned}
\frac{y}{A} = {} & 0.65 \sin(k\,\mathbf d\cdot\mathbf x + \varphi) \\
& + 0.25 \sin(1.65\,k\,\mathbf d'\cdot\mathbf x + 1.25\,\varphi) \\
& + 0.35\left(F_3(1.4\,\mathbf x - 0.6\,t\,\mathbf d) - \tfrac{1}{2}\right)
\end{aligned}
```

$`A`$：振幅。$`k=2\pi/\lambda`$：波数。$`\varphi = k\,s\,t`$：以速度 $`s`$ 前进的相位。$`\mathbf d`$：传播方向。$`\mathbf d'`$：将其旋转约 31° 后的方向。$`F_3`$：三层的 2D 噪声 `fbm2`。泡沫出现在主涌浪较高且另一个噪声也较高的地方。

[`WaveField::at_time`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L131-L155), [`WaveFrame::swell`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L195-L197), [`WaveFrame::ripple`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L219-L224), [`WaveFrame::foam`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L228-L232) · [`src/field.rs`](../src/field.rs)

### 4.7 积分方法与名称

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/phase-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/phase-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/phase-dark.svg">
  <img src="images/plates/phase-light.svg" width="100%" alt="以位置和速度为坐标绘制的振动物体。显式欧拉法向外螺旋扩散，60 步后能量约增至 10 倍。本引擎的半隐式方法保持在闭合轨道上，能量只有小幅波动。">
</picture></p>

模拟以很小的时间步前进。先更新速度，再用新速度移动，摆动的重物就会一直摆动下去。如果用旧速度移动，每一步都会增加能量。

```math
\begin{aligned}
\mathbf v_{n+1} &= \mathbf v_n + \mathbf a(\mathbf p_n, \mathbf v_n)\,\Delta t \\
\mathbf p_{n+1} &= \mathbf p_n + \mathbf v_{n+1}\,\Delta t
\end{aligned}
```

$`\mathbf p, \mathbf v`$：位置与速度。$`\mathbf a`$：加速度。$`\Delta t`$：时间步长。

当力只取决于位置时，这种更新在位置与动量的平面上保持面积不变。具有这种性质的映射称为“辛（symplectic）”映射，symplect3d 这个名称也与该词相呼应。图中是单位弹簧在 $`\Delta t = 0.2`$ 时的结果：$`p^2 + v^2 - \Delta t\,p\,v`$ 保持不变，能量始终在初始值的 0.91 至 1.11 倍之间。显式欧拉法仅用于对比，本 crate 并未使用。

以上结论适用于把无阻力的力传给 `step_with` 的情形。`ParticleField::step` 包含与速度有关的风阻，因此能量会按预期减少。布料和线绳使用下一节介绍的另一种方法。

[`ParticleField::step_with`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L438-L480), [`ParticleField::step`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L415-L421) · [`src/field.rs`](../src/field.rs)

### 4.8 布料与线绳

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/cloth-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/cloth-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/cloth-dark.svg">
  <img src="images/plates/cloth-light.svg" width="100%" alt="一块亚麻布落在球上的三个瞬间：展平、沿球面弯折、形成褶皱垂下。">
</picture></p>

布料是一张由不愿改变长度的纱线织成的网。每一小步先让网下落，再把每根纱线整体拉回原来的长度。

```math
\begin{aligned}
& \bigl((1+\gamma)\,J W J^{\mathsf T} + \tilde\alpha\bigr)\,\lambda \\
& \qquad = -\bigl(C + \gamma\,J\,(\mathbf x - \mathbf x_{\text{old}})\bigr) \\
& \Delta\mathbf x = W J^{\mathsf T} \lambda, \qquad \tilde\alpha = \frac{\alpha}{\Delta t^2}
\end{aligned}
```

$`C`$：每一段超出原长的量。$`J`$：$`C`$ 对位置的导数。$`W`$：质量的倒数。$`\alpha`$：柔度，即刚度的倒数。$`\gamma`$：阻尼。$`\lambda`$：张力。

这种方法称为 XPBD（扩展的基于位置的动力学）。沿一根纱线，矩阵是三对角的，来回各扫一次即可直接求解。随后速度取 $`(\mathbf x - \mathbf x_{\text{old}})/\Delta t`$。图中是 41 × 41 个顶点的 `Fabric::LINEN` 在第 5、13、45 帧的状态。

[`newton`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/yarn.rs#L224-L318), [`finish`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/yarn.rs#L393-L449) · [`src/yarn.rs`](../src/yarn.rs)<br>[`Cloth::step_with`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/cloth.rs#L332-L455), [`springs`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/cloth.rs#L571-L605) · [`src/cloth.rs`](../src/cloth.rs)

### 4.9 次表面散射

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/skin-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/skin-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/skin-dark.svg">
  <img src="images/plates/skin-light.svg" width="100%" alt="三种肤色在侧光下的平面与手指对比。在手指上，偏红的光会越过明暗交界线。曲线显示红光传播得最远。">
</picture></p>

光进入皮肤后会四处游走，再从别处射出。红光传播得最远，所以手指上的明暗交界处会泛红。

```math
\begin{aligned}
E(\cos\theta,\,\kappa) &= \sum_{l} c_l\, R\!\left(\kappa\sqrt{l(l+1)}\right) P_l(\cos\theta) \\
\max(0, x) &= \sum_{l} c_l\, P_l(x)
\end{aligned}
```

$`\theta`$：法线与光线的夹角。$`\kappa`$：平均曲率。$`P_l`$：勒让德多项式。$`R(k)`$：当光的强度以空间频率 $`k`$ 变化时，平坦的多层介质返回的比例。求和计算到 $`l=128`$，其余各项按相同的衰减处理。

在每一层中，光按以下速率衰减：

```math
q = \sqrt{3\,\mu_a\,(\mu_a + \mu_s') + k^2}
```

$`\mu_a`$：吸收系数。$`\mu_s'`$：约化散射系数。图中针对预设 `Skin::LIGHT`、`MEDIUM` 和 `DARK`，比较平面与半径 8 mm 的手指。

[`Subsurface::new`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/subsurface.rs#L178-L262), [`Subsurface::diffuse`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/subsurface.rs#L274-L284), [`exitance`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/subsurface.rs#L57-L90) · [`src/subsurface.rs`](../src/subsurface.rs)

### 4.10 惊鹿

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/shishi-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/shishi-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/shishi-dark.svg">
  <img src="images/plates/shishi-light.svg" width="100%" alt="竹筒注满水、倾倒、回落并敲击石头。下方是 28 秒内的倾角变化和每次敲击的声音，均来自同一次模拟。">
</picture></p>

水在竹筒口一侧积聚，重量占优时竹筒便会倾倒。水流出后竹筒变轻，回落并敲击石头。回落的速度决定声音的大小和明亮程度。

```math
\begin{aligned}
I\,\dot\omega = {} & g\,\bigl(M\cos\theta - \rho\,(X\cos\theta - Y\sin\theta)\bigr) \\
& - \text{losses} \\
\dot V = {} & Q_{\text{in}} - \tfrac{1}{2} A \sqrt{g h}
\end{aligned}
```

$`\theta, \omega`$：倾角及其变化速度。$`I`$：竹筒与水的转动惯量。$`M`$：竹筒质量相对支点的一次矩。$`X, Y`$：水的体积 $`V`$ 的一次矩。$`\rho`$：水的密度。$`A`$：筒口边缘以上的开口截面积。$`h`$：水面高出筒口边缘的高度。损失包括水带走的动量和支点的干摩擦。时间推进采用中点法。

```math
\begin{aligned}
\delta &= \left(\frac{5\,m v^2}{4K}\right)^{2/5}, \qquad T = 2.943\,\frac{\delta}{v} \\
s(t) &= m v\,(1+e) \sum_i g_i\, e^{-6.908\,t/T_i} \sin(2\pi f_i t)
\end{aligned}
```

$`m, v`$：接触点的有效质量与速度。$`K`$：赫兹接触的刚度。$`\delta`$：压痕深度。$`T`$：接触时间。$`e`$：恢复系数。$`f_i, T_i, g_i`$：各共振的频率、衰减 60 dB 所需的时间和强度。$`s`$ 的公式适用于极短的敲击。接触时间较长时，力会分布在 $`T`$ 内，高频共振随之减弱。

图中仅在 `Tube::BAMBOO` 的筒口抬起时以每秒 0.1 L 注水。水量约 0.54 L 时倾倒，约每 7.2 秒敲击一次。

[`rates`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L710-L740), [`midpoint`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L743-L759), [`spill`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L696-L705), [`Strike::blow`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L227-L237), [`Tube::modes`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L126-L155) · [`src/shishi_odoshi.rs`](../src/shishi_odoshi.rs)<br>[`ring`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/audio.rs#L274-L356) · [`src/audio.rs`](../src/audio.rs)

### 4.11 色调曲线

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/tone-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/tone-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/tone-dark.svg">
  <img src="images/plates/tone-light.svg" width="100%" alt="像素值随亮度变化的曲线。直接截断会突然到达白色，色调曲线则平滑接近。橙色光逐渐变亮时，截断后变成平板的黄色，而色调曲线使其自然过渡到白色。">
</picture></p>

屏幕的白色有上限，夕阳却没有。曲线不会把强光直接截断，而是让它平缓地接近白色，颜色也随之变淡。

```math
\begin{aligned}
y &= \frac{x\,(2.51\,x + 0.03)}{x\,(2.43\,x + 0.59) + 0.14} \\
e &= \max(u - 0.94,\ 0) \\
z &= \min(u,\,0.94) + \frac{0.06\,e}{e + 0.06}
\end{aligned}
```

$`x`$：经过轻微混合三个通道的矩阵后的线性颜色。$`u`$：对 $`y`$ 应用第二个矩阵、抵消大部分混合后的值。$`z`$：sRGB 编码前的值。正是这种混合让鲜艳的光也能趋向白色。这条曲线受 AgX 启发，与其他软件中的 AgX 变换并不相同。无论光有多强，抖动前的像素值都会停在 255 中的约 252。

Clay 对单一亮度 $`L`$ 使用更简单的曲线：

```math
\text{Clay} = \frac{L}{1 + L}
```

[`tonemap_agx`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L11-L33), [`clay_to_u8`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L79-L86) · [`src/color.rs`](../src/color.rs)

### 4.12 抖动

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/dither-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/dither-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/dither-dark.svg">
  <img src="images/plates/dither-light.svg" width="100%" alt="平滑渐变直接舍入为三级灰色会出现明显台阶。舍入前加入噪声后，每列的平均值会贴近原来的渐变。噪声在 −1 到 1 级之间呈三角形分布。">
</picture></p>

屏幕每个通道有 256 级，平滑的天空可能会显出级与级之间的条纹。舍入前加入少量噪声，条纹就会变成细小的颗粒。

```math
\begin{aligned}
v &= \mathrm{round}\bigl(255\,s + u_1 - u_2\bigr) \\
p(x) &= 1 - |x| \quad (|x| \le 1)
\end{aligned}
```

$`s`$：编码后 0 到 1 的值。$`u_1, u_2`$：由像素和帧号生成的两个相互独立的 0 到 1 均匀随机数。$`p`$：两者之差的分布，呈三角形。三个通道加入相同的噪声，因此灰色仍是灰色，Clay 保持 `R == G == B`。

[`triangular_dither`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L58-L64), [`clay_to_u8`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L79-L86) · [`src/color.rs`](../src/color.rs)

## 5. 架构与核心不变量（AI 智能体契约）

`ComputeBackend::try_for_each_mut` 在互不重叠的图像行或粒子数据块上调度 CPU 内核。如果有多项失败，无论线程数是多少，都会返回索引最小的错误。`ParticleField::step_with` 接受自定义加速度函数，先更新速度再更新位置。任何更新出现非有限值时都会保留原状态。这些闭包只在 CPU 上运行。GPU 内核用 WGSL 编写，并通过 `gpu::Gpu` 启动。

重写 `Scene::prepare_frame` 后，每次渲染在配置验证通过后只构建一次 `render::SceneFrame`。将 `cfg.time_sec()` 对应的状态保存在帧中，即可并发渲染同一场景的不同时间点。默认实现调用原有的场景方法。电线杆场景用 `sdf::CapsuleBatch` 同时计算四段半径相同的电线的距离。海岸场景通过 `WaveField::at_time` 预先计算涌浪方向和相位偏移，在查询波高和泡沫时复用。重写 `SceneFrame::trace_batch` 可一并追踪相邻光线。海岸场景用它以向量运算每次同时追踪四条光线。

使用 `sdf::SdfSample::union_bounded` 时，如果距离下界大于或等于当前距离，就会跳过开销较大的场求值。计算下界时要考虑运动和程序化位移。如果下界可能超过实际距离，请使用 `union`。

沿光线计算低频二维噪声时，在 `trace_primary` 中为每条光线创建一个 `math::Fbm2Memo`。结果与 `fbm2` 逐位一致。它最多同时计算四个倍频，并在离开当前晶格单元之前复用已计算的角点值。如果大多数步进都会切换单元，直接使用 `fbm2` 更快。

`cloth::Cloth` 模拟一块由 `cloth::Fabric` 制成的矩形布料。预设 `SILK`、`LINEN`、`COTTON` 和 `WOOL` 使用有代表性的 SI 单位数值，与网格分辨率无关，`Fabric::wet` 可以打湿任何面料。`Cloth::step_with` 以闭包形式接收风速和碰撞体，因此可以直接传入 `WindField::sample` 和任意场景 SDF。每个子步用直接解法沿整根纱线求解拉伸和弯曲，剪切只做一次高斯-赛德尔迭代。求解器以固定的 8 根纱线为一块，并且只使用精确舍入的运算，因此线程数不会改变任何一位结果。计算失败时保留原状态。布料不处理自碰撞，碰撞体在一个步长内视为静止。强风中请增大 `substeps`，否则纱线会拉伸过度。在平均 5 m/s 的阵风中，一块 41×41 顶点、边长 1 m 的布在默认的 16 个子步下最多拉伸 32%，64 个子步下最多拉伸 14%。

`strand::Strands` 模拟由同一种 `strand::Fiber` 构成的线、头发和金属丝。预设 `HAIR`、`SILK`、`COTTON`、`WOOL` 和 `NYLON` 使用有代表性的 SI 单位数值，`Fiber::solid` 可根据直径、密度和杨氏模量得出实心圆形细丝的参数。各根线的长度可以不同，但顶点数相同。`Strands::step_with` 以闭包形式接收风速和碰撞体，并用与布料相同的直接解法求解拉伸和弯曲。线段在一个子步内可能转过很大角度，因此拉伸求解会反复进行，直到每段的长度或张力误差都在 1% 以内。暴风中残留的误差由最后的几何修正加以限制。长 0.7 m、49 个顶点的线在 16 个子步下，在平均 5 m/s 和 30 m/s 的阵风中最多拉伸 2.1%。被 5 m/s 的风吹到球上时，个别线段会短暂拉伸至多 12%，64 个子步时为 3%。空气作用力按圆柱的阻力计算，阻力系数随雷诺数变化。求解器以固定的 8 根线为一组，并且只使用精确舍入的运算，因此线程数不会改变任何一位结果。计算失败时保留原状态。只有顶点会与碰撞体接触，因此线段要比所缠绕的曲面短得多。线绳不处理扭转、静止时的卷曲和相互碰撞。

绘制线绳时，将 `Strands::segments` 传给 `sdf::CapsuleTree`。它能在数千个半径相同的胶囊体中找到最近的一个，返回的距离与逐一检查全部胶囊体的结果逐位相同。如果其他表面更近，`CapsuleTree::distance_below` 会跳过树的大部分。

`subsurface::Subsurface` 用于半透明物体，替代 `LightingRig::shade_beauty` 中的漫反射项。每种材质只需创建一次，不要逐像素创建。`subsurface::Skin` 根据黑色素、血液、血氧饱和度和表皮厚度生成各层，并提供预设 `LIGHT`、`MEDIUM` 和 `DARK`。`Subsurface::new` 也接受以 SI 单位描述的任意 `Layer` 组合，例如蜡。它按空间频率求解扩散方程并保存两张查找表，因此 `Subsurface::shade` 只需查表。场景长度必须以米为单位。法线和平均曲率用 `sdf::normal_and_curvature` 计算，厚度用 `sdf::path_inside` 沿内法线方向计算。不要把物体自身的阴影计入 `shadow`，否则会截断越过明暗交界线的光。与穿过相同各层的随机游走相比，平坦的浅色皮肤偏亮 4–9%。球体受光面在半径 10 mm 时误差不超过 5%，半径 4 mm 时红色偏暗 9–22%。

`film::Film` 用一种 `film::Liquid` 的薄层覆盖一块划分为正方形网格的平面。预设 `WATER`、`SALIVA`、`MUCUS` 和 `SHAMPOO` 使用有代表性的 SI 单位数值，`Liquid::simple` 用于创建黏度不随剪切变化的液体。这块平面有自己的坐标系，X 向右，Y 沿表面向上，Z 垂直表面向外，因此只需改变重力方向，它就可以是墙面、地面或天花板。`Film::set_relief` 添加平缓的起伏，`Film::pour` 一次性加入液体，传给 `Film::step_with` 的闭包返回每秒落下的液体厚度。边缘默认是挡墙，只有在 `Drains` 中打开的边才会排水。求解器对速度沿膜厚取平均，并计入重力、表面张力、惯性和壁面阻力。测试表明，与理论值相比，Nusselt 和 Ellis 降膜的误差在 0.1% 以内，Jeffreys 排液在 1% 以内，液体沿干壁下流的前沿（Huppert）在 3% 以内，波纹变平的速率在 1% 以内。子步数由求解器自动选择，体积在舍入误差范围内守恒。存在表面张力时，子步数与每米网格数的平方以及最大厚度的平方根成正比，因此较厚的液体请使用 1 mm 或更大的网格。求解器只使用精确舍入的运算，因此线程数不会改变任何一位结果。计算失败时保留原状态。液体会润湿整个表面，因此不会聚成水珠、滴落或拉丝。

绘制液膜时，把 `Film::sample` 的厚度加到下方表面的高度上。它返回平面上任意位置经平滑插值的厚度及其斜率。

`leaf::Leaves` 模拟由同一种 `leaf::Leaf` 组成的一群叶子，每片叶子都是具有六个自由度的椭圆形刚性薄板。预设 `MAPLE`、`GINKGO`、`CAMPHOR` 和 `BAMBOO` 使用有代表性的 SI 单位数值。`Leaves::step_with` 与布料一样，以闭包形式接收风速和碰撞体。叶子位置分散，因此请传入 `WindField::sample`，不要使用 `at_time`。空气作用力采用 Andersen、Pesavento 和 Wang（2005）的准定常模型，并扩展到三维，包含椭圆盘的附加质量。轻的圆盘会左右飘摆，重的圆盘会翻滚下落。与在水中实测的三种铝板相比，横向平均速度相差在 20% 以内，下沉速度和转速相差在两倍以内。默认每帧 16 个子步适合约 10 m/s 以内的风。在暴风中请使用 64 个子步，否则轻的叶子翻滚得太慢。求解器以固定的每组八片叶子为单位计算，只使用精确舍入的运算，因此线程数不会改变任何一位。步进失败时状态保持不变。不模拟叶片弯曲、涡脱落和叶子之间的碰撞。`Leaves::to_blade` 把世界坐标转换到叶片坐标系，可以在其中用 `sdf::sd_leaf_y` 或其他 SDF 赋予叶子形状。

`gpu::Gpu` 用于运行 WGSL 内核，需要启用 cargo 特性 `wgpu`。`Gpu::open` 选择硬件 GPU，并在使用前将 1,024 个点的噪声与 CPU 结果核对。如果没有符合条件的 GPU，它会返回错误，调用方可以改用 CPU 得到相同的位。`Gpu::step_particles` 与 `ParticleField::step` 逐位一致。粒子在各步之间保留在 GPU 上，因此应一次传入多个时刻。`Gpu::fbm3` 可批量计算大量点的噪声。

对于大批量计算，请先用 `Gpu::check_particle_batch(particles, steps)` 检查设备的大小限制，再分配粒子和时间数组。若某一步被拒绝，请在重试前检查输入。CPU 的 `ParticleField::step` 遇到无效更新会触发 panic。

用 `Gpu::kernel` 编译自定义 WGSL 模块，然后在**同一个 `Gpu` 实例**上调用 `Gpu::launch`。当元素数和轮数都大于零时，至少传入一个数据字，并确保所有读写都在数组范围内。每个元素只能写入其他元素既不读取也不写入的字。如果内核拒绝了某些元素，错误会给出首个失败轮次中编号最小的元素，输入保持不变。

如果内核的结果需要逐位一致，请勿直接书写 `f32` 运算。WGSL 允许驱动自行决定是否将次正规数清零、是否融合乘法与加法，以及向哪个方向舍入。请改为在内核中加入以下两个模块之一。两者提供相同的函数，并且都返回与 CPU 相同的位：

- `gpu::EXACT` 只用 `u32` 运算实现 IEEE 754 的加减乘除和平方根，而 `u32` 运算在任何 GPU 上都只有一个结果。代价是每次 `f32` 运算需要几十次整数运算。
- `gpu::NATIVE` 用原生 `f32` 做加法、减法和乘法，因此更快。它对编译器隐藏每个运算结果，使驱动无法融合或重排运算，并标记结果可能因次正规数清零或溢出而改变的元素。这些元素会在同一轮中用 `gpu::EXACT` 重新计算。

使用 `gpu::NATIVE` 的内核必须在最后一次运算之后、首次写入或调用 `fail` 之前加入 `if retry(item) { return; }`。缺少这一行的内核一旦出现可疑结果就会被拒绝。`Gpu::open` 会用 12,688 对操作数核对设备与 CPU 的舍入结果。只要有一对不同，`Gpu::native` 就返回 false，并由 `gpu::EXACT` 代替该模块。比较速度时，可以用 `Gpu::set_native(false)` 切换到同样的状态。

`gpu::NOISE` 可与任一模块搭配。`Gpu::fbm3` 和 `Gpu::step_particles` 使用 `gpu::NATIVE`。WGSL 文件按相同顺序重复 `math::fbm3`、`WindField` 和 `ParticleField::step` 的运算，修改时两边必须同步。

### 水流、运动与声音的耦合

用 `shishi_odoshi::ShishiOdoshi::new(Tube::BAMBOO)` 初始化。传给 `step_with` 的闭包在每个子步接收一次时间（秒）和倾角（弧度）。请返回进入筒口的流量（m³/s），水流偏离筒口时返回 0。`TubeStep::default()` 用 32 个子步推进 1/30 秒。求解器假设水面水平，忽略入射水流的动量。`Tube::tipping_volume` 假设支点没有摩擦。实际有摩擦时，竹筒会晚一些开始倾倒。步进失败时保留原状态。

绘制时使用 `angle()`、`water_level()` 和 `outflow()`。`poured()` 返回累计流出的水量。用 `Strike::blow` 转换 `strikes()` 中的每次碰撞，与 `Tube::modes()` 一起传给 `audio::ring`。将返回的 48 kHz 单声道采样分配到左右声道，再用 `audio::save_wav` 保存。共振模型包括竹筒壁和空筒内的空气，阻尼采用估计值。运动求解与音频合成各使用一个 CPU 线程。

### 模块地图

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/modules-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/modules-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/modules-dark.svg">
  <img src="images/plates/modules-light.svg" width="100%" alt="模块关系矩阵，行使用列。分为基础、形状、运动、声音和画面五组，几乎所有的点都位于本组左侧。">
</picture></p>

行使用列。横向阅读一行，即可看出该模块依赖哪些模块。

| 模块 | 职责 |
|---|---|
| `src/main.rs` | CLI 命令、输入校验与输出文件命名 |
| `src/backend.rs` | `ComputeBackend` Trait 与 `CpuRayonBackend`（CPU） |
| `src/math.rs` | `Ray`、`Aabb`、确定性 PCG 哈希、2D/3D 噪声与 fBM、`Vec3SoA` |
| `src/math/portable.rs` | 在所有平台上返回相同比特的 `sin`、`cos`、`tan`、`exp` 和 `powf` |
| `src/camera.rs` | 物理针孔 `Camera` 与平滑 `OrbitTrajectory` 轨道轨迹 |
| `src/sdf.rs` | 可组合 SDF 图元、胶囊体树、平滑布尔运算、球体追踪、四面体法线、曲率、厚度、软阴影 |
| `src/field.rs` | 借鉴 Warp 设计的物理场 `WindField`、`WaveField`、`CloudField`、SoA `ParticleField` |
| `src/cloth.rs` | 面料预设 `Fabric` 与 XPBD 求解器 `Cloth`（固定点、风阻、SDF 接触与摩擦） |
| `src/strand.rs` | 纤维预设 `Fiber` 与线绳和头发的求解器 `Strands`（固定点、风阻、SDF 接触与摩擦） |
| `src/yarn.rs` | 每次求解 8 根纱线拉伸和弯曲的私有求解器，由布料和线绳共用 |
| `src/leaf.rs` | 叶片预设 `Leaf` 与风中薄板的刚体求解器 `Leaves`（SDF 接触与摩擦） |
| `src/shishi_odoshi.rs` | 形状预设 `Tube` 与求解器 `ShishiOdoshi`，模拟竹筒蓄水、倾倒、排空并敲击石头的过程（水量平衡、绕支点的运动、碰撞与共振） |
| `src/film.rs` | 液体预设 `Liquid` 与薄层求解器 `Film`，用于在墙面、地面和天花板上流动、排液和变平的液膜 |
| `src/subsurface.rs` | 皮肤色素 `Skin`、多层扩散求解器 `Subsurface` 与半透明物体着色 |
| `src/gpu.rs` | 特性 `wgpu`：带逐位核对的 GPU 选择 `Gpu`、内核 `Kernel` 的运行、批量噪声和粒子更新 |
| `src/gpu/*.wgsl` | 基于 `u32` 或原生 `f32` 的精确运算、噪声、粒子更新，以及每个内核共用的框架 |
| `src/material.rs` | PBR 着色、程序化风化材质（混凝土、锈蚀钢、雪、湿沙）、`LightingRig` 与大气透视 |
| `src/color.rs` | 线性 Rec.709 → sRGB 色彩管线、类 AgX 电影色调映射、零色偏 Clay 量化与三角抖动 |
| `src/render.rs` | 锁步双通道 `try_render_dual` / `render_dual`、`TimelineSchedule`（1 帧 Beauty⇔Clay 硬切）、PNG 与分屏输出 |
| `src/audio.rs` | 自然环境音合成、敲击声模态合成与 48 kHz 24-bit 立体声 WAV 输出 |
| `src/qa.rs` | Rust 原生对齐/色偏/亮度校验器与 JSON 报告导出 |
| `src/output.rs` | 非公开模块，在写入完成后将 PNG、报告与 WAV 重命名为指定的文件名 |
| `src/scenes/` | 可直接运行的内置场景（`sunset_pole_clouds`、`snow_shore_macro`） |
| `examples/cloth_drape.rs` | 让四种布料落到球上，输出耗时与状态哈希，并写出 OBJ 网格 |
| `examples/thread_curtain.rs` | 把五种纤维吹向一个球，输出耗时与状态哈希，并渲染为 Beauty 和 Clay |
| `examples/typhoon_leaves.rs` | 让三种叶子飞过柱子，输出耗时与状态哈希，并渲染为 Beauty 和 Clay |
| `examples/shishi_odoshi.rs` | 向竹筒注水直到它倾倒并敲击石头，输出敲击、耗时与哈希，并用同一次模拟的结果合成敲击声写成 WAV，把竹筒倒水的画面渲染为 Beauty 和 Clay |
| `examples/skin_fingers.rs` | 在侧光下将四根不同肤色的手指渲染为 Beauty 和 Clay |
| `examples/shower_film.rs` | 把水、黏液和洗发水浇到皮肤上，输出耗时与状态哈希，并渲染为 Beauty 和 Clay |
| `examples/gpu_particles.rs` | 分别在 CPU 和 GPU 上推进粒子，输出耗时与状态哈希，结果不同则失败 |
| `examples/render_stages.rs` | 把同一个场景分七个阶段绘制，从距离场到 Beauty |
| `examples/figure_data.rs` | 用公开 API 计算插图所需的曲线、等值线和网格，并写成 JSON |
| `scripts/qa_diagnostics.py` | OpenCV（`cv2`）定量质检与诊断图生成工具 |
| `scripts/bench.py` | 渲染性能测试，并逐字节检查不同运行次数、线程数和构建之间的可复现性 |
| `docs/figures/build.py` | 重新绘制 README 和本指南的图版与七个阶段的画面 |
| `tests/`, `scripts/test_*.py` | Rust 集成测试、OpenCV 与性能测试脚本的回归测试 |

### 核心不变量

1. **C1 · 几何**　每个采样点只求交一次。`SceneFrame::trace_batch` 接收同一行中连续的采样点，默认对每个采样点调用 `SceneFrame::trace_primary`。求交结果由 `SceneFrame::shade_pair` 共享。单次采样使用像素中心，4 次采样使用 2×2 网格，其余采样数使用以 2 和 3 为底的确定性 Halton 序列。
2. **C2 · Clay**　`clay_to_u8` 在抖动和量化后写入 `[v, v, v]`，确保每个像素都满足 `R == G == B`。
3. **C3 · 时间轴**　`TimelineSchedule::is_clay_frame` 每帧选择一个完整通道，切换时不混合。
4. **C4 · 高光**　`tonemap_agx` 在 sRGB 编码前平滑压缩高光，`triangular_dither` 减少渐变色带。
5. **C5 · 音频**　通过两遍确定性计算对 48 kHz 24-bit 立体声 PCM 进行归一化。CLI 使用恒定内存逐步生成环境音。`audio::ring` 返回完整的单声道缓冲区。RMS 目标为 `-17.0 dBFS`，峰值上限为 `-3.0 dBFS`。峰值上限优先，因此内置的 30 秒音频 RMS 约为 `-20 dBFS`。
6. **C6 · 可移植的比特。** 正弦、指数和幂函数一律使用 `math::portable`，不要使用 `f32` 和 `f64` 的方法。这些方法会调用 C 数学库，其舍入因系统和处理器而异。仅就 glibc 2.41 而言，在支持 FMA 的处理器上，`sinf`、`cosf` 和 `expf` 就有共 36 个输入返回不同的比特。`cargo clippy` 会拒绝测试以外的此类调用，也会拒绝 glam 中调用同一数学库或在 ARM64 上舍入不同的方法，例如 `Quat::from_rotation_z` 和 `Quat::normalize`。对于 `0.0` 和 `-0.0`，`f32::min` 和 `f32::max` 可能返回其中任意一个。分别强制返回其中一种的两个测试构建通过了全部测试，图像和声音也完全一致。

## 6. AI 工作流与多智能体编排经验

### 6.1 分层多智能体编排

由上层编排器（如 Grok Bot、Muse、Dot、Antigravity 或 MuseWonder）管理创意要求、输出路径、CPU 预算和验收标准。为 Codex 和 Claude Code 等编码智能体分配范围明确的实现与交叉评审任务。要求各方返回命令、帧号、报告和图像，便于其他评审者复现。

### 6.2 结合 OpenCV 进行视觉评审

向 Claude Opus 5.6 等多模态评审模型提供原始图像对、三张诊断图，以及电线连接处和水岸交界处的原尺寸裁剪图。若两个通道同时漏掉交点，几何偏差仍会是 0 px，但画面中可能出现露出天空的缝隙。遇到共同缺陷时请检查命中缓冲区。动态画面还可借助额外的深度图或光流定位闪烁。

### 6.3 分阶段质检与迭代

- 在开始 900 帧 4K 渲染前，先以 640×360 或 960×540 检查第 0、270、450、780 帧以及每次切换前后的画面。
- 在共享主机上设置 `CARGO_BUILD_JOBS=2` 与 `RAYON_NUM_THREADS=2`。每个任务使用独立输出目录，Linux 上可用 `flock` 串行执行高负载渲染。
- 在相同设置下对比 `geometry_hash`。它只记录每个像素首次采样的表面 ID 和深度，在这两个场景中深度按 0.1 mm 取整。哈希一致只能验证这部分数据。
- 运行 `cargo test --test render serial_and_rayon`，将 1、2、4 个 Rayon 线程的渲染和粒子更新结果与串行结果对比，检查两个通道的 RGB 缓冲区、表面 ID、取整前的深度以及粒子的位置和速度是否逐位一致。布料、线绳、皮肤、叶子、液膜和惊鹿分别用 `cargo test --test cloth`、`cargo test --test strand`、`cargo test --test subsurface`、`cargo test --test leaf`、`cargo test --test film` 和 `cargo test --test shishi_odoshi` 做同样的检查。
- 运行 `cargo test --features wgpu --test gpu`，在本机的每个适配器上检查 GPU 内核与 CPU 的结果是否逐位一致。没有适配器时会跳过这些测试；设置 `SYMPLECT3D_REQUIRE_GPU=1` 后则会失败。
- 收到 `NEEDS_FIX` 时，定位具体帧，补充回归测试并重新渲染。检查报告与原尺寸裁剪图后再标记 `PASS`。

## 7. 路线图

- **v0.1.0** 提供 CPU 渲染器、物理场、两个场景、音频、时间轴 CLI、OpenCV 诊断和三语文档。
- **v0.2.0** 专注于提升 CPU 性能和逐位可复现性（[#1](https://github.com/tuzuminami/symplect3d/issues/1)）。
- **后续版本** 计划加入布料渲染与水气球（[#2](https://github.com/tuzuminami/symplect3d/issues/2)），皮肤、黏液与液膜（[#3](https://github.com/tuzuminami/symplect3d/issues/3)），带联动声音的惊鹿以及内置场景中的叶子（[#4](https://github.com/tuzuminami/symplect3d/issues/4)），以及基于 `wgpu`/WGSL 的更多 GPU 内核和 GPU 渲染（[#5](https://github.com/tuzuminami/symplect3d/issues/5)）。流体网格、刚体接触求解器和场景图序列化仍在计划之中。布料、线绳和叶子的求解器、皮肤着色、液膜、带声音的惊鹿模拟以及首批 GPU 内核已可在 `main` 分支使用。

## 参与贡献

欢迎任何人提交 Issue 和 Pull Request，也欢迎借助 AI 完成的贡献。提交前需要运行的检查见 [CONTRIBUTING.md](../CONTRIBUTING.md)。

## 许可证

MIT License — 详见 [LICENSE](../LICENSE)。
