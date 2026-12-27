[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

# symplect3d (v0.1.0)

> **Mathematics as Truth. Motion as Art.**
> **symplect3d** 是一套独立于 CUDA 的 Rust 库和命令行工具，用于构建程序化 3D 场景、同步渲染 Beauty 与 Clay，并合成自然环境音。

## 1. 概述与设计理念

设计灵感来自 **NVIDIA Warp**。可在 Rust 中组合物理场、有符号距离函数（SDF）和粒子计算内核。CPU 后端采用 Rayon 和按分量分开存储的数组（`Vec3SoA`），无需 GPU、CUDA、外部网格、照片纹理、实拍视频或音频采样。

每个采样点只做一次主光线求交，两个通道共享命中或未命中的结果，几何偏差为 **0 px**。Clay 的三个通道由同一个亮度值生成，确保 **R == G == B**。CLI 和 JSON 报告便于人工复核和 AI 智能体自动检查。

## 2. 前置环境与已验证运行环境

构建库和 CLI 需要 Rust 与 Cargo **1.85 或更高版本**（Edition 2021）。可选工具包括用于诊断的 Python **3.10 或更高版本**、OpenCV 和 NumPy，以及用于视频的 FFmpeg（含 libx265）和 FFprobe。

### 已验证环境 · 2026-12-27 JST

| 项目 | 本机实测结果 |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie) · `Linux 6.12.115+ x86_64` |
| CPU / RAM | Intel(R) Xeon(R) Processor · 8 vCPUs · 15 GiB RAM · 0 B swap |
| Rust / Cargo | `rustc 1.85.1` / `cargo 1.85.1` |
| FFmpeg / FFprobe | `ffmpeg 7.1.6` / `ffprobe 7.1.6` |
| Python / OpenCV / NumPy | `Python 3.13.5` / `OpenCV 5.1.0` (`opencv-python-headless 5.1.0.95`) / `NumPy 2.5.5` |
| `CARGO_BUILD_JOBS=2 cargo test` | **51 passed, 0 failed** · 35 项库测试 + 12 项集成测试 + 4 项文档测试 · 0 编译警告 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py` | **7 passed, 0 failed** |
| 风声 · `sunset_pole_clouds` · 3.00 s | `15.8 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

本次实测平台为 Linux x86_64。尚未在 Linux ARM64、macOS 或 Windows 上验证。

### 冒烟渲染 · 640×360 · 2 个 Rayon 线程

使用发布构建，设置 `--pass both --frame 0 --frames 1 --fps 30 --samples 1` 和 `RAYON_NUM_THREADS=2`，每个场景各测一次。CLI 计时包括渲染与几何哈希计算，随后再进行 QA 和 PNG 写入。共享 CPU 的负载会影响耗时。

| 指标 | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| 渲染耗时 | `725.3 ms` | `1803.9 ms` |
| `total_pixels` | `230,400` | `230,400` |
| `geometry_parity_mismatch_px` | `0 px` | `0 px` |
| `clay_max_chroma_diff` | `0` | `0` |
| `clay_non_neutral_px` | `0` | `0` |
| `clay_pct_neutral` | `100.0%` | `100.0%` |
| `clay_edge_overlap_ratio` | `0.9608` | `0.7868` |
| `sobel_gradient_correlation` | `0.905393` | `0.490933` |
| `beauty_mean_luma` | `202.609` | `172.217` |
| `clay_mean_luma` | `124.997` | `137.001` |
| `beauty_clipped_white_pct` | `0.0000%` | `0.0000%` |
| `geometry_hash` | `d3ae9c45d33a497d` | `a1bea83164558379` |
| `engine_matches_images` | `true` | `true` |
| Rust + OpenCV | **PASS** | **PASS** |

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

Canny 重合率表示距 Beauty 边缘 1 px 以内的 Clay 边缘比例。Sobel 值为梯度幅值的皮尔逊相关系数。两项均受着色影响，无定义时返回 `null`。平均亮度按 Rec.709 权重计算编码后的像素值，纯白溢出率统计三个通道均为 255 的像素。

| `--diag-out` | 诊断图说明 |
| --- | --- |
| `diag_edge_overlay.png` | 绿色为 Clay，红色为 Beauty，黄色为边缘完全重合 |
| `diag_clay_chroma_heatmap.png` | 通道差放大 32 倍，中性灰显示为黑色 |
| `diag_split_beauty_clay.png` | 左侧 Beauty，右侧 Clay，按原尺寸对比 |

### 预览单帧硬切

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass timeline --width 160 --height 90 \
  --frame 239 --frames 2 --fps 30 --samples 7 \
  --out ./out/cut --qa-json ./out/cut/qa.json
```

`--pass timeline` 每帧输出一张 PNG。在 30 fps 下，`timeline_0239.png` 是 Beauty，`timeline_0240.png` 是 Clay。30 秒预设根据 `--fps` 调整帧号，在 `[8, 13)` 秒和 `[21, 25)` 秒使用 Clay。30 fps 时，第 240–389 帧和第 630–749 帧为 Clay，0–899 帧中的其余帧为 Beauty。超出预设范围的请求会被拒绝。

多帧渲染时，示例中的 `--qa-json ./out/cut/qa.json` 会生成 `qa_0239.json` 和 `qa_0240.json`。每份报告都描述内部计算的两个通道。若要为 OpenCV 保存两张 PNG，请使用 `--pass both`。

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
| `info` | — | 版本、后端、线程数和 CUDA 需求 |
| `list-scenes` | — | 场景名称和描述 |
| `render` | `--scene`, `--pass`, `--width`, `--height`, `--frame`, `--frames`, `--fps`, `--samples`, `--out`, `--qa-json` | PNG 序列与可选的 QA 报告 |
| `audio` | `--scene`, `--duration`, `--out` | 48 kHz / 24-bit / stereo WAV |

- `--scene` 可选 `sunset_pole_clouds`（`pole`，默认）或 `snow_shore_macro`（`shore`）。`--pass` 可选 `beauty`、`clay`、`both`（默认）、`split` 或 `timeline`。
- 宽、高、帧数、帧率与采样数必须为正整数。单边上限为 32,768 px，单帧最多 67,108,864 个像素，每像素最多 16,777,216 次采样。帧号从 0 开始，必须在 `u32` 范围内。
- `--duration` 必须为有限正数，四舍五入后至少有一个立体声采样帧，并符合 32 位 RIFF 的容量限制。用 `--help` 查看默认值，用 `--version` 查看版本。
- 退出码 `0` 表示成功，`1` 表示渲染、QA 或读写失败，`2` 表示参数无效。即使 `| head` 等命令提前关闭标准输出，渲染也会继续完成。

### Rust 库调用示例

```bash
cargo add --git https://github.com/tuzuminami/symplect3d
```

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

## 4. 架构与核心不变量（AI 智能体契约）

`ComputeBackend::try_for_each_mut` 在互不重叠的图像行或粒子数据块上调度 CPU 内核。`ParticleField::step_with` 接受自定义加速度函数，先更新速度再更新位置。任何更新出现非有限值时都会保留原状态。GPU 实现还需要设备缓冲区和 WGSL 内核。

### 模块地图

| 模块 | 职责 |
|---|---|
| `src/main.rs` | CLI 命令、输入校验与输出文件命名 |
| `src/backend.rs` | `ComputeBackend` Trait 与 `CpuRayonBackend`（CPU） |
| `src/math.rs` | `Ray`、`Aabb`、确定性 PCG 哈希、2D/3D 噪声与 fBM、`Vec3SoA` |
| `src/camera.rs` | 物理针孔 `Camera` 与平滑 `OrbitTrajectory` 轨道轨迹 |
| `src/sdf.rs` | 可组合 SDF 图元、平滑布尔运算、球体追踪、四面体法线、软阴影 |
| `src/field.rs` | 借鉴 Warp 设计的物理场 `WindField`、`WaveField`、`CloudField`、SoA `ParticleField` |
| `src/material.rs` | PBR 着色、程序化风化材质（混凝土、锈蚀钢、雪、湿沙）、`LightingRig` 与大气透视 |
| `src/color.rs` | 线性 Rec.709 → sRGB 色彩管线、类 AgX 电影色调映射、零色偏 Clay 量化与三角抖动 |
| `src/render.rs` | 锁步双通道 `try_render_dual` / `render_dual`、`TimelineSchedule`（1 帧 Beauty⇔Clay 硬切）、PNG 与分屏输出 |
| `src/audio.rs` | 48 kHz 24-bit 立体声自然 ASMR 音频合成器与 WAV 写入器 |
| `src/qa.rs` | Rust 原生对齐/色偏/亮度校验器与 JSON 报告导出 |
| `src/scenes/` | 可直接运行的内置场景（`sunset_pole_clouds`、`snow_shore_macro`） |
| `scripts/qa_diagnostics.py` | OpenCV（`cv2`）定量质检与诊断图生成工具 |
| `tests/`, `scripts/test_qa_diagnostics.py` | Rust 集成测试与 OpenCV 回归测试 |

### 核心不变量

1. **C1 · 几何**　每个采样点只调用一次 `Scene::trace_primary`，由 `Scene::shade_pair` 共享求交结果。单次采样使用像素中心，4 次采样使用 2×2 网格，其余采样数使用以 2 和 3 为底的确定性 Halton 序列。
2. **C2 · Clay**　`clay_to_u8` 在抖动和量化后写入 `[v, v, v]`，确保每个像素都满足 `R == G == B`。
3. **C3 · 时间轴**　`TimelineSchedule::is_clay_frame` 每帧选择一个完整通道，切换时不混合。
4. **C4 · 高光**　`tonemap_agx` 在 sRGB 编码前平滑压缩高光，`triangular_dither` 减少渐变色带。
5. **C5 · 音频**　通过两遍确定性计算，以恒定内存对 48 kHz 24-bit 立体声 PCM 进行归一化。RMS 目标为 `-17.0 dBFS`，峰值上限为 `-3.0 dBFS`。峰值上限优先，因此内置的 30 秒音频 RMS 约为 `-20 dBFS`。

## 5. AI 工作流与多智能体编排经验

### 5.1 分层多智能体编排

由上层编排器（如 Grok Bot、Muse、Dot、Antigravity 或 MuseWonder）管理创意要求、输出路径、CPU 预算和验收标准。为 Codex 和 Claude Code 等编码智能体分配范围明确的实现与交叉评审任务。要求各方返回命令、帧号、报告和图像，便于其他评审者复现。

### 5.2 结合 OpenCV 进行视觉评审

向 Claude Opus 5.6 等多模态评审模型提供原始图像对、三张诊断图，以及电线连接处和水岸交界处的原尺寸裁剪图。若两个通道同时漏掉交点，几何偏差仍会是 0 px，但画面中可能出现露出天空的缝隙。遇到共同缺陷时请检查命中缓冲区。动态画面还可借助额外的深度图或光流定位闪烁。

### 5.3 分阶段质检与迭代

- 在开始 900 帧 4K 渲染前，先以 640×360 或 960×540 检查第 0、270、450、780 帧以及每次切换前后的画面。
- 在共享主机上设置 `CARGO_BUILD_JOBS=2` 与 `RAYON_NUM_THREADS=2`。每个任务使用独立输出目录，Linux 上可用 `flock` 串行执行高负载渲染。
- 在相同设置下对比 `geometry_hash`。它只记录每个像素首次采样的表面 ID 和深度，在这两个场景中深度按 0.1 mm 取整。哈希一致只能验证这部分数据。
- 收到 `NEEDS_FIX` 时，定位具体帧，补充回归测试并重新渲染。检查报告与原尺寸裁剪图后再标记 `PASS`。

## 6. 路线图

- **v0.1.0** 提供 CPU 渲染器、物理场、两个场景、音频、时间轴 CLI、OpenCV 诊断和三语文档。
- **v0.2.0** 计划通过跨厂商的 `wgpu`/WGSL 计算后端支持 Metal、Vulkan 和 DirectX 12。
- **v0.3.0 及之后** 计划加入流体网格、布料与线缆动力学、刚体接触求解器和场景图序列化。

## 参与贡献

欢迎任何人提交 Issue 和 Pull Request，也欢迎借助 AI 完成的贡献。提交前需要运行的检查见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

MIT License — 详见 [LICENSE](LICENSE)。
