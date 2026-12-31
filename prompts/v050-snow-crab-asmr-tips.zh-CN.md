[English](v050-snow-crab-asmr-tips.md) | [日本語](v050-snow-crab-asmr-tips.ja.md) | 简体中文 | [示例一览](README.zh-CN.md)

# 两部 v0.5.0 4K ASMR 影片：制作流程与提示词

本页整理了使用 `symplect3d` v0.5.0 组件制作的两部 15 秒影片：画面构成、所用 API、实测数据，以及可直接粘贴给编码智能体的提示词。

1. [飘着牡丹雪的日本街角](#影片-1飘着牡丹雪的日本街角)：以电线杆为中心横向移动的镜头与冬日环境音
2. [地中海石灰岩海岸与螃蟹](#影片-2地中海石灰岩海岸与螃蟹)：被翠绿色海浪淹没的螃蟹与海边环境音

## 适用范围

- **两部影片及其场景源码不在本仓库中。** 提示词是用您自己的编码智能体制作同类影片的起点，并不能复现原片。
- **数据来自每部影片各一次的制作记录。** 换用其他机器、设置或场景，数值会不同。
- **渲染使用的是发布前的开发版本**（提交 `1c5a40973d5d602a5cce142e68ab66f70ca21c91`）。之后用 `a708e913ad8d91d133a63654468eb0aa78a96d7d`（引擎源码与 `v0.5.0` 标签一致）重新渲染了少数几帧，结果一致。并未重新渲染全部帧。
- **声音仅做过数值检查。** 根据制作时的记录，没有人试听，也没有人从头到尾连续观看过影片。

## 共同结构

3840×2160，24 fps，360 帧（15.0 秒）。

| 时间 | 帧 | 内容 |
| --- | --- | --- |
| 0–5 秒 | 0–119 | Beauty |
| 5–6 秒 | 120–143 | 从 Beauty 到 Clay 的斜向擦除 |
| 6–10 秒 | 144–239 | Clay |
| 10–11 秒 | 240–263 | 从 Clay 到 Beauty 的斜向擦除 |
| 11–15 秒 | 264–359 | Beauty |

## 影片 1：飘着牡丹雪的日本街角

### 画面构成

- **主体**：混凝土电线杆，带黑色线缆护套、金属箍、黄黑竖条纹反光带、虚构的标识牌（`通学路` 上学路、`スクールゾーン` 学校区域、`徐行` 慢行、`交通安全`）和编号牌（`冬12`、`雪050`）
- **植物**：常绿灌木、结红色果实的灌木、叶子转黄的秋树
- **背景**：积雪的人行道，以及带竖长窗和黑框方窗的混凝土墙，窗中映出冬树
- **雪**：牡丹雪（大片絮状雪花），分为虚化的前景、中景和远景
- **镜头**：以电线杆为中心平滑横移，呈现视差

### 所用 API

| 用途 | API |
| --- | --- |
| 降雪与积雪 | `snow::Snowfall`（`SnowfallConfig::botan_yuki`、`SnowLayer`）、`snow::SnowCover`、`snow::SnowSurface` |
| 环境音 | `audio::synthesize_asmr`（`AsmrAmbience::WinterSnow`），导出时降低 6 dB |
| 检查 | `qa::QaReport` |

几何、颜色、质感、标识牌文字和声音全部由 Rust 代码生成，未使用任何外部素材。参考照片仅用于观察构图与氛围，影片和源码中均不包含。真实的标识与编号已替换为虚构内容。编码使用 FFmpeg。

### 实测数据

| 项目 | 数值 |
| --- | --- |
| 三角形 | 25,182,297 |
| 渲染设置 | CPU，自适应采样（每像素 4 至 12 次）、降噪、快门 1/3 帧 |
| 环境 | Apple M3 Pro，`RAYON_NUM_THREADS=5` |
| 渲染时间 | 平均每帧 37.3 秒，356 帧约 3 小时 41 分（与另一项渲染共享 CPU；其余 4 帧沿用检查用静帧） |
| 擦除段 `QaReport`（UHD） | 48/48 通过，`geometry_parity_mismatch_px = 0`，`clay_max_chroma_diff = 0` |
| 声音 | −26.0 LUFS，真峰值 −8.7 dBTP，无削波、无静音段 |

### 提示词

```text
请在 symplect3d 仓库之外创建独立的 Rust crate，依赖
symplect3d = { git = "https://github.com/tuzuminami/symplect3d", tag = "v0.5.0" }
制作一部 15 秒、3840×2160、24 fps（360 帧）的“飘着牡丹雪的日本街角”影片。

画面：
- 主体是混凝土电线杆，带黑色线缆护套、金属箍、黄黑竖条纹反光带、
  虚构标识牌（通学路、スクールゾーン、徐行、交通安全）和虚构编号牌（冬12、雪050）。
- 常绿灌木、红果灌木、黄叶秋树、积雪的人行道，以及带黑框窗、窗中映出冬树的混凝土墙。
- 以电线杆为中心平滑横移的镜头。

技术：
- 将 snow::Snowfall 分为前景（大光斑虚化）、中景、远景三层，
  用 snow::SnowCover 和 snow::SnowSurface 表现积雪。
  雪花不参与碰撞，树枝和杆子上的积雪请用自己的几何体制作。
- 用 audio::synthesize_asmr（AsmrAmbience::WinterSnow）合成声音，必要时降低音量。
- 几何、颜色、文字和声音全部由代码生成。不使用外部网格、照片、贴图、字体或录音。
  如果我提供参考照片，只能观看，不得嵌入、描摹或随附发布。
  真实的店名、电话号码、电杆编号一律换成虚构内容。

时间结构：
- 0–5 秒 Beauty，5–6 秒斜向擦除，6–10 秒 Clay，10–11 秒斜向擦除，11–15 秒 Beauty。

工作方式：
1. 先输出 1080p 联系表（12 帧）和 4K 静帧（Beauty、擦除、Clay 各至少一张），
   自己打开图片检查轮廓、接地、积雪质感和标识文字。
2. 修改后重新生成同样的图片并检查。同一问题修三次仍未解决时，停止并报告。
3. 正式渲染要支持断点续渲。开始前估算耗时和所需磁盘空间。
4. 确认全部 48 个擦除帧的 QaReport 为 pass=true、geometry_parity_mismatch_px=0、
   clay_max_chroma_diff=0。
5. 编码后完整解码检查，测量声音的 LUFS、真峰值和静音段。
6. 将实测结果、目视结果和未确认项（如试听）分开报告。
```

## 影片 2：地中海石灰岩海岸与螃蟹

### 画面构成

- 阳光下的石灰岩海岸上，带关节的程序化螃蟹抵住岩石
- 半透明的翠绿色海浪从画面左后方涌来将它淹没；退去后，湿润的蟹壳和石灰岩显得更暗、更有光泽
- 15 秒内来三次浪：第一次用 Beauty、第二次用 Clay、第三次用 Beauty 呈现

### 所用 API

| 用途 | API |
| --- | --- |
| 水色与吸收 | `refraction::ClearMedium::mediterranean_emerald` |
| 岩石与湿表面 | `material::limestone_material`、`Material::wetted` |
| 泡沫与水底光斑 | `shore::Whitewater`、`caustics` |
| 声音 | `audio::synthesize_asmr`（`AsmrAmbience::RockyShore`），蟹爪敲击声用 `audio::ring` |
| 画面与检查 | `camera::Lens`、`ToneMapper::AgxPunchy`、`qa::QaReport` |

基于浅水方程的海浪高度场、泡沫平流、飞沫弹道、螃蟹的造型与动作均由场景代码实现。声音跟随海浪计算结果：螃蟹在水下时压低高频，浪退后加入滴水声，蟹爪敲击声与腿部动作共用同一时间表。

源码约 4,000 行 Rust，未使用外部网格、贴图、HDRI 或音源。参考图片带有图库网站水印，因此只用于观察配色和身体比例，未嵌入也未描摹。自行制作时，请选择可以确认使用条件的参考资料。

### 实测数据

| 项目 | 数值 |
| --- | --- |
| 渲染设置 | CPU，每像素最多 6 次采样 × 快门内 4 个时刻 |
| 环境 | Apple M3 Pro，`RAYON_NUM_THREADS=5` |
| 渲染时间 | 成片 360 帧约 4 小时 52 分（含重渲帧约 5 小时 26 分；机器上同时运行其他任务） |
| 擦除段 `QaReport`（UHD） | 48/48 通过，`geometry_parity_mismatch_px = 0`，`clay_max_chroma_diff = 0` |
| 声音 | −17.6 LUFS，真峰值 −4.5 dBFS，无削波、无静音段 |

### 画面取舍与遇到的问题

- **水的吸收加强到 4.2 倍**，以便在这一尺度下呈现翠绿色。这是画面处理，并非物理还原。
- **请确认尺度。** 蟹壳宽设为 1.0、重力设为 9.81，若当作壳宽约 5 cm 的螃蟹观看，相当于约 4.5 倍慢动作。
- **Clay 中的水略带通透感**，以便看清被淹没螃蟹的形状。
- **正式渲染中途改代码会导致帧版本混杂。** 修正 Clay 中的水滴后，重新渲染了第 120–263 帧，但此前已渲染的 61 个 Beauty 帧仍为旧版本。因此当前源码无法完全复现这 61 帧（第 24 帧约 829 万像素中有 1,582 个像素不同）。中途修改后，请全部重渲，或记录哪些帧是旧版本。
- **浅水方程沿水深取平均**，无法表现翻卷的卷浪。

### 提示词

```text
请在 symplect3d 仓库之外创建独立的 Rust crate，依赖
symplect3d = { git = "https://github.com/tuzuminami/symplect3d", tag = "v0.5.0" }
制作一部 15 秒、3840×2160、24 fps（360 帧）的“地中海石灰岩海岸上被海浪冲刷的螃蟹”影片。

画面：
- 夏日阳光下的石灰岩海岸。带关节的螃蟹抓住岩石，压低身体、撑住腿脚。
- 半透明的翠绿色海浪从左后方来三次并将其淹没，退去后蟹壳和岩石湿润、颜色变深、有光泽。
  第一次用 Beauty、第二次用 Clay、第三次用 Beauty 呈现。

技术：
- 水用 refraction::ClearMedium::mediterranean_emerald，岩石用 material::limestone_material，
  湿润效果用 Material::wetted，泡沫用 shore::Whitewater，水底光斑用 caustics。
- 海浪高度场、泡沫平流、飞沫弹道、螃蟹造型与动作在场景代码中实现。
- 声音以 audio::synthesize_asmr（AsmrAmbience::RockyShore）为底，叠加跟随浪的水深和流速的声层。
  水下压低高频，浪退后加入滴水声。蟹爪敲击声用 audio::ring 制作，并与画面共用腿部动作时间表。
- 用 Lens 做浅景深，使用 ToneMapper::AgxPunchy。
- 几何、颜色和声音全部由代码生成。不使用外部网格、照片、贴图、HDRI 或录音。
  不使用、也不随附带水印的图库图片。

时间结构：
- 0–5 秒 Beauty，5–6 秒斜向擦除，6–10 秒 Clay，10–11 秒斜向擦除，11–15 秒 Beauty。

工作方式：
1. 先用粗水面网格调整海浪运动，再输出 1080p 联系表和 4K 静帧（Beauty、擦除、Clay），
   自己打开检查浪形、螃蟹的支撑接触和湿润效果。
2. 同一问题修三次仍未解决时，停止并报告。
3. 正式渲染要支持断点续渲，开始前估算耗时和磁盘空间。中途改代码时，记录重渲了哪些帧。
4. 确认全部 48 个擦除帧的 QaReport 为 pass=true、geometry_parity_mismatch_px=0、
   clay_max_chroma_diff=0。
5. 编码后完整解码检查，测量声音的 LUFS、真峰值和静音段。
6. 将实测结果、目视结果和未确认项（如试听）分开报告。
```

## 共同的制作技巧

### 4K 正式渲染前先看、先改

先制作 1080p 联系表和关键时刻的 4K 静帧。这两部影片的正式渲染各需约 4 到 5 小时，事后才发现形体或光照错误代价很大。修改后请重新生成检查用图片。影片 1 在修正树枝积雪后，没有重新生成联系表。

### GPU 预览与渲染证明面向内置场景

这两部影片是自定义场景，均用 CPU 渲染。`render --gpu` 和 `render --proof` 针对两个内置场景，适合快速检查引擎和运行环境。

```bash
# GPU 预览（输出字节与 CPU 不一致）
cargo run --release --locked --features wgpu -- render --gpu --scene shore --width 1920 --height 1080 --samples 4 --out out/preview --qa-json out/preview/qa.json

# 记录并验证可复现的输出（仅 CPU，不能与 --gpu 同用）
cargo run --release --locked -- render --scene shore --proof --out out/proof
cargo run --release --locked -- verify out/proof/proof.json
```

[v0.5.0 发布说明](https://github.com/tuzuminami/symplect3d/releases/tag/v0.5.0)记录的最大 GPU 速度比如下，均为内置雪景海岸场景、4 次采样。

| 环境 | 分辨率 | 速度比 | 条件 |
| --- | --- | --- | --- |
| Google Colab，Tesla T4，Vulkan | 1920×1080 | 约 24 倍 | 对比对象为 Colab 的 CPU 2 线程 |
| Apple M3 Pro，Metal | 3840×2160 | 约 4 倍 | 对比对象为 CPU 11 线程。为评审修改前的测量值，未重新测量 |

速度比随场景和分辨率变化很大，小尺寸画面上 GPU 可能更慢。详见 [GPU 验证指南](../docs/gpu-verification.zh-CN.md)。

### 尽早确定版权与标识处理

- 不把带水印的图库图片或使用条件不明的图片放进仓库或影片。
- 真实的店名、电话号码、电杆编号等一律换成虚构内容。
- 在 `credits.txt` 中记录参考资料及其用法。
- 使用外部素材时，请遵循[制作技巧第 6 节](../docs/craft-tips.zh-CN.md#6-安全使用外部素材)。

## 相关页面

- [图像生成与编码智能体结合的技巧](ai-image-prompt-workflow.zh-CN.md)
- [画面制作技巧：先形体，后表面](../docs/craft-tips.zh-CN.md)
- [着装柔体 4K 制作技巧](dressed-softbody-tips.zh-CN.md)
