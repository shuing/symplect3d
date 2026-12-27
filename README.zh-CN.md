[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

# symplect3d (v0.1.0)

> **Mathematics as Truth. Motion as Art.**
> **symplect3d** 是一套独立于 CUDA 的 Rust 库和命令行工具，用于构建程序化 3D 场景、同步渲染 Beauty 与 Clay，并合成自然环境音。

## 1. 概述与设计理念

设计灵感来自 **NVIDIA Warp**。可在 Rust 中组合物理场、有符号距离函数（SDF）和粒子计算内核。CPU 后端采用 Rayon 和按分量分开存储的数组（`Vec3SoA`），无需 GPU、CUDA、外部网格、照片纹理、实拍视频或音频采样。

每个采样点只做一次主光线求交，两个通道共享命中或未命中的结果，几何偏差为 **0 px**。Clay 的三个通道由同一个亮度值生成，确保 **R == G == B**。CLI 和 JSON 报告便于人工复核和 AI 智能体自动检查。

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
| `CARGO_BUILD_JOBS=2 cargo test` | **106 passed, 0 failed** · 76 项库测试 + 19 项集成测试 + 11 项文档测试 · 0 编译警告 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py` | **11 passed, 0 failed** |
| 风声 · `sunset_pole_clouds` · 3.00 s | `16.0 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

本次实测平台为 Linux x86_64。尚未在 Linux ARM64、macOS 或 Windows 上验证。

### 冒烟渲染 · 640×360 · 2 个 Rayon 线程

使用发布构建，设置 `--pass both --frame 0 --frames 1 --fps 30 --samples 1` 和 `RAYON_NUM_THREADS=2`，取每个场景 10 次渲染耗时的中位数。`scripts/bench.py` 将当前构建与 v0.1.0 交替运行。CLI 计时包括渲染与几何哈希计算，随后再进行 QA 和 PNG 写入。共享 CPU 的负载会影响耗时。

在本机将 Rayon 线程数分别设为 1、2、4，每种设置各渲染 3 次。两个场景每次生成的两张 PNG 和 QA JSON 均与 v0.1.0（`4810ba3`）逐字节一致。

| 指标 | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| 渲染耗时 | `577.3 ms` | `1060.7 ms` |
| 同次测量的 v0.1.0 渲染耗时 | `731.2 ms` | `1850.0 ms` |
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

### 性能测试与可复现性检查

```bash
python3 scripts/bench.py --threads 1 2 4 --runs 5
python3 scripts/bench.py --baseline ../older/target/release/symplect3d --json ./out/bench.json
```

脚本渲染两个场景，并在所有运行次数和线程数之间比较两张 PNG 与 QA JSON 的 SHA-256。指定 `--baseline` 时会交替运行两个构建，并检查两者的输出是否一致。脚本会输出渲染耗时的中位数和最小值，以及在共享主机上波动较小的 CPU 时间。退出码 `0` 表示输出全部一致，`1` 表示不一致或渲染失败，`2` 表示参数无效。

在本机上，使用 `RUSTFLAGS="-C target-cpu=native"` 的构建输出了完全相同的文件，CPU 时间只减少 3%–5%，因此通常使用可移植的默认构建即可。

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

### 皮肤着色

```bash
RAYON_NUM_THREADS=2 cargo run --release --example skin_fingers -- 960 540 4 ./out/skin
```

示例从侧面照亮四根手指，并渲染 Beauty 和 Clay。浅色、泛红、中等和深色皮肤的颜色完全由黑色素和血液含量决定。红光会越过明暗交界线，并透过指间的薄蹼。参数依次为宽度、高度、每像素采样数和可选的输出目录，目录中会保存两张 PNG 和 QA JSON。程序会输出 QA 报告。两张空白图像也能达到 0 px 一致，因此画面中没有皮肤时程序会以失败退出。内置场景目前还没有使用皮肤。

在这台共享主机上，每种皮肤的查找表计算约需 5 ms。以 640×360、每像素 1 个采样渲染一帧，在主机繁忙时运行 5 次，中位数为单线程 442 ms、2 线程 206 ms、4 线程 126 ms，最快分别为 225 ms、114 ms 和 71 ms。各线程数生成的 PNG 逐字节一致。

### 台风中的飞叶

```bash
RAYON_NUM_THREADS=2 cargo run --release --example typhoon_leaves -- 600 30 ./out/leaves 960 540 4
```

示例让枫叶、樟树叶和竹叶在 18 m/s 并伴有强阵风的风中飞过一根柱子。程序会输出每种叶子每帧耗时的中位数和最短值，以及原始状态的哈希，哈希不得随线程数变化。指定输出目录后，还会把最后一帧渲染为 Beauty 和 Clay，保存 QA JSON，如果画面中没有叶子则以失败退出。参数依次为叶子总数、帧数、可选的输出目录、宽度、高度和每像素采样数。内置场景目前还没有使用叶子。

在这台共享主机上，10,000 片叶子推进一帧，无论线程数多少都消耗约 27 ms 的 CPU 时间（64 个子步，包含风场噪声计算）。默认的 16 个子步约为 9 ms。最快的一帧在单线程下为 12.7 ms，2 线程为 12.3 ms，4 线程为 3.5 ms。其他任务使 8 个 vCPU 的平均负载保持在 11 左右，因此每种线程数各 9 次运行的中位数波动很大，单线程为 21～35 ms，2 线程为 24～36 ms，4 线程为 7～25 ms。各线程数的状态哈希、PNG 和 QA JSON 完全一致。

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

`ComputeBackend::try_for_each_mut` 在互不重叠的图像行或粒子数据块上调度 CPU 内核。如果有多项失败，无论线程数是多少，都会返回索引最小的错误。`ParticleField::step_with` 接受自定义加速度函数，先更新速度再更新位置。任何更新出现非有限值时都会保留原状态。GPU 实现还需要设备缓冲区和 WGSL 内核。

使用 `sdf::SdfSample::union_bounded` 时，如果距离下界大于或等于当前距离，就会跳过开销较大的场求值。计算下界时要考虑运动和程序化位移。如果下界可能超过实际距离，请使用 `union`。

沿光线计算低频二维噪声时，在 `trace_primary` 中为每条光线创建一个 `math::Fbm2Memo`。结果与 `fbm2` 逐位一致，在离开当前晶格单元之前会复用已计算的角点值。如果大多数步进都会切换单元，直接使用 `fbm2` 更快。

`cloth::Cloth` 模拟一块由 `cloth::Fabric` 制成的矩形布料。预设 `SILK`、`LINEN`、`COTTON` 和 `WOOL` 使用有代表性的 SI 单位数值，与网格分辨率无关，`Fabric::wet` 可以打湿任何面料。`Cloth::step_with` 以闭包形式接收风速和碰撞体，因此可以直接传入 `WindField::sample` 和任意场景 SDF。每个子步用直接解法沿整根纱线求解拉伸和弯曲，剪切只做一次高斯-赛德尔迭代。求解器以固定的 8 根纱线为一块，并且只使用精确舍入的运算，因此线程数不会改变任何一位结果。计算失败时保留原状态。布料不处理自碰撞，碰撞体在一个步长内视为静止。

`subsurface::Subsurface` 用于半透明物体，替代 `LightingRig::shade_beauty` 中的漫反射项。每种材质只需创建一次，不要逐像素创建。`subsurface::Skin` 根据黑色素、血液、血氧饱和度和表皮厚度生成各层，并提供预设 `LIGHT`、`MEDIUM` 和 `DARK`。`Subsurface::new` 也接受以 SI 单位描述的任意 `Layer` 组合，例如蜡。它按空间频率求解扩散方程并保存两张查找表，因此 `Subsurface::shade` 只需查表。场景长度必须以米为单位。法线和平均曲率用 `sdf::normal_and_curvature` 计算，厚度用 `sdf::path_inside` 沿内法线方向计算。不要把物体自身的阴影计入 `shadow`，否则会截断越过明暗交界线的光。与穿过相同各层的随机游走相比，平坦的浅色皮肤偏亮 4–9%。球体受光面在半径 10 mm 时误差不超过 5%，半径 4 mm 时红色偏暗 9–22%。

`leaf::Leaves` 模拟由同一种 `leaf::Leaf` 组成的一群叶子，每片叶子都是具有六个自由度的椭圆形刚性薄板。预设 `MAPLE`、`GINKGO`、`CAMPHOR` 和 `BAMBOO` 使用有代表性的 SI 单位数值。`Leaves::step_with` 与布料一样，以闭包形式接收风速和碰撞体。叶子位置分散，因此请传入 `WindField::sample`，不要使用 `at_time`。空气作用力采用 Andersen、Pesavento 和 Wang（2005）的准定常模型，并扩展到三维，包含椭圆盘的附加质量。轻的圆盘会左右飘摆，重的圆盘会翻滚下落。与在水中实测的三种铝板相比，横向平均速度相差在 20% 以内，下沉速度和转速相差在两倍以内。默认每帧 16 个子步适合约 10 m/s 以内的风。在暴风中请使用 64 个子步，否则轻的叶子翻滚得太慢。求解器以固定的每组八片叶子为单位计算，只使用精确舍入的运算，因此线程数不会改变任何一位。步进失败时状态保持不变。不模拟叶片弯曲、涡脱落和叶子之间的碰撞。`Leaves::to_blade` 把世界坐标转换到叶片坐标系，可以在其中用 `sdf::sd_leaf_y` 或其他 SDF 赋予叶子形状。

### 模块地图

| 模块 | 职责 |
|---|---|
| `src/main.rs` | CLI 命令、输入校验与输出文件命名 |
| `src/backend.rs` | `ComputeBackend` Trait 与 `CpuRayonBackend`（CPU） |
| `src/math.rs` | `Ray`、`Aabb`、确定性 PCG 哈希、2D/3D 噪声与 fBM、`Vec3SoA` |
| `src/camera.rs` | 物理针孔 `Camera` 与平滑 `OrbitTrajectory` 轨道轨迹 |
| `src/sdf.rs` | 可组合 SDF 图元、平滑布尔运算、球体追踪、四面体法线、曲率、厚度、软阴影 |
| `src/field.rs` | 借鉴 Warp 设计的物理场 `WindField`、`WaveField`、`CloudField`、SoA `ParticleField` |
| `src/cloth.rs` | 面料预设 `Fabric` 与 XPBD 求解器 `Cloth`（固定点、风阻、SDF 接触与摩擦） |
| `src/leaf.rs` | 叶片预设 `Leaf` 与风中薄板的刚体求解器 `Leaves`（SDF 接触与摩擦） |
| `src/subsurface.rs` | 皮肤色素 `Skin`、多层扩散求解器 `Subsurface` 与半透明物体着色 |
| `src/material.rs` | PBR 着色、程序化风化材质（混凝土、锈蚀钢、雪、湿沙）、`LightingRig` 与大气透视 |
| `src/color.rs` | 线性 Rec.709 → sRGB 色彩管线、类 AgX 电影色调映射、零色偏 Clay 量化与三角抖动 |
| `src/render.rs` | 锁步双通道 `try_render_dual` / `render_dual`、`TimelineSchedule`（1 帧 Beauty⇔Clay 硬切）、PNG 与分屏输出 |
| `src/audio.rs` | 48 kHz 24-bit 立体声自然 ASMR 音频合成器与 WAV 写入器 |
| `src/qa.rs` | Rust 原生对齐/色偏/亮度校验器与 JSON 报告导出 |
| `src/scenes/` | 可直接运行的内置场景（`sunset_pole_clouds`、`snow_shore_macro`） |
| `examples/cloth_drape.rs` | 让四种布料落到球上，输出耗时与状态哈希，并写出 OBJ 网格 |
| `examples/typhoon_leaves.rs` | 让三种叶子飞过柱子，输出耗时与状态哈希，并渲染为 Beauty 和 Clay |
| `examples/skin_fingers.rs` | 在侧光下将四根不同肤色的手指渲染为 Beauty 和 Clay |
| `scripts/qa_diagnostics.py` | OpenCV（`cv2`）定量质检与诊断图生成工具 |
| `scripts/bench.py` | 渲染性能测试，并逐字节检查不同运行次数、线程数和构建之间的可复现性 |
| `tests/`, `scripts/test_*.py` | Rust 集成测试、OpenCV 与性能测试脚本的回归测试 |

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
- 运行 `cargo test --test render serial_and_rayon`，将 1、2、4 个 Rayon 线程的渲染和粒子更新结果与串行结果对比，检查两个通道的 RGB 缓冲区、表面 ID、取整前的深度以及粒子的位置和速度是否逐位一致。布料、皮肤和叶子分别用 `cargo test --test cloth`、`cargo test --test subsurface` 和 `cargo test --test leaf` 做同样的检查。
- 收到 `NEEDS_FIX` 时，定位具体帧，补充回归测试并重新渲染。检查报告与原尺寸裁剪图后再标记 `PASS`。

## 6. 路线图

- **v0.1.0** 提供 CPU 渲染器、物理场、两个场景、音频、时间轴 CLI、OpenCV 诊断和三语文档。
- **v0.2.0** 专注于提升 CPU 性能和逐位可复现性（[#1](https://github.com/tuzuminami/symplect3d/issues/1)）。
- **后续版本** 计划加入布料渲染、线绳与水气球（[#2](https://github.com/tuzuminami/symplect3d/issues/2)），皮肤、黏液与液膜（[#3](https://github.com/tuzuminami/symplect3d/issues/3)），带联动声音的惊鹿以及内置场景中的叶子（[#4](https://github.com/tuzuminami/symplect3d/issues/4)），以及支持 Metal、Vulkan 和 DirectX 12 的跨厂商 `wgpu`/WGSL 计算后端（[#5](https://github.com/tuzuminami/symplect3d/issues/5)）。流体网格、刚体接触求解器和场景图序列化仍在计划之中。布料和叶子的求解器以及皮肤着色已可在 `main` 分支使用。

## 参与贡献

欢迎任何人提交 Issue 和 Pull Request，也欢迎借助 AI 完成的贡献。提交前需要运行的检查见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

MIT License — 详见 [LICENSE](LICENSE)。
