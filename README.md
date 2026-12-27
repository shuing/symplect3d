[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

# symplect3d (v0.1.0)

> **Mathematics as Truth. Motion as Art.**
> **symplect3d** is a CUDA-independent Rust library and CLI for procedural 3D scenes, paired Beauty and Clay renders, and synthesized natural ambience.

## 1. Overview & Philosophy

The design takes inspiration from **NVIDIA Warp**. Combine fields, signed distance functions (SDFs) and particle kernels in Rust. The CPU backend uses Rayon and structure-of-arrays (`Vec3SoA`) storage. It requires no GPU, CUDA, external meshes, photo textures, footage or sound samples.

Each primary ray yields one shared hit or miss per sample. Both passes use that result, so their geometry agrees at **0 px**. Clay is encoded from one luminance value, which guarantees **R == G == B**. The CLI and JSON checks support both human review and automated AI workflows.

## 2. Prerequisites & Verified Environments

Rust and Cargo **1.85+** (Edition 2021) build the library and CLI. Optional tools include Python **3.10+** with OpenCV and NumPy for diagnostics, plus FFmpeg with libx265 and FFprobe for video.

### Verified environment · 2026-12-27 JST

| Item | Measured on this host |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie) · `Linux 6.12.115+ x86_64` |
| CPU / RAM | Intel(R) Xeon(R) Processor · 8 vCPUs · 15 GiB RAM · 0 B swap |
| Rust / Cargo | `rustc 1.85.1` / `cargo 1.85.1` |
| FFmpeg / FFprobe | `ffmpeg 7.1.6` / `ffprobe 7.1.6` |
| Python / OpenCV / NumPy | `Python 3.13.5` / `OpenCV 5.1.0` (`opencv-python-headless 5.1.0.95`) / `NumPy 2.5.5` |
| `CARGO_BUILD_JOBS=2 cargo test` | **51 passed, 0 failed** · 35 library + 12 integration + 4 documentation · 0 compiler warnings |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py` | **7 passed, 0 failed** |
| Wind audio · `sunset_pole_clouds` · 3.00 s | `15.8 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

Only Linux x86_64 was verified for this release. Linux ARM64, macOS and Windows remain untested here.

### Smoke renders · 640×360 · 2 Rayon threads

Each time below comes from a single release render using `--pass both --frame 0 --frames 1 --fps 30 --samples 1` and `RAYON_NUM_THREADS=2`. CLI times cover rendering and the geometry hash. QA and PNG writes follow the timer. Shared CPU load affects timings.

| Metric | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| Render time | `725.3 ms` | `1803.9 ms` |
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

## 3. Installation & Quick Start

### Build and inspect the scenes

```bash
git clone https://github.com/tuzuminami/symplect3d.git
cd symplect3d
export RAYON_NUM_THREADS=2
CARGO_BUILD_JOBS=2 cargo test
CARGO_BUILD_JOBS=2 cargo build --release
./target/release/symplect3d info
./target/release/symplect3d list-scenes
```

### Render both scenes and export QA JSON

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

### Check both pairs with OpenCV

Run in a Python virtual environment. Skip the installation line if both packages are available.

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

The script expects two RGB8 images of the same size. With `--qa-json`, it checks the dimensions and CRC32 of each decoded RGB buffer against the Rust report. A stale pair fails. Without a report, `pass` covers Clay neutrality only and geometry fields are `null`. Exit codes are `0` for pass, `1` for failed QA and `2` for input or I/O errors. Regenerate older reports that lack the two CRC32 fields.

The Canny ratio counts Clay edges within one pixel of a Beauty edge. The Sobel value is the Pearson correlation of gradient magnitudes. Both depend on shading. Undefined values are `null`. Mean luma uses Rec.709 weights on the encoded bytes, and clipped white counts pixels with all channels at 255.

| `--diag-out` | How to read the map |
| --- | --- |
| `diag_edge_overlay.png` | Green for Clay, red for Beauty, yellow for exact edge overlap |
| `diag_clay_chroma_heatmap.png` | Channel spread ×32, black where neutral |
| `diag_split_beauty_clay.png` | Beauty on the left, Clay on the right at original scale |

### Preview a one-frame cut

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass timeline --width 160 --height 90 \
  --frame 239 --frames 2 --fps 30 --samples 7 \
  --out ./out/cut --qa-json ./out/cut/qa.json
```

`--pass timeline` writes one PNG per frame. At 30 fps, `timeline_0239.png` is Beauty and `timeline_0240.png` is Clay. The 30-second preset uses Clay during `[8, 13)` and `[21, 25)` seconds, scaled by `--fps`. At 30 fps that means frames 240–389 and 630–749. All other frames in 0–899 are Beauty. Requests outside the preset are rejected.

With several frames, each report name gains its frame number. Here `--qa-json ./out/cut/qa.json` creates `qa_0239.json` and `qa_0240.json`. Each report describes the underlying pair. Use `--pass both` to save both PNGs for OpenCV.

### Synthesize natural ambience and encode a preview

The audio command reproduces the wind sample above. The optional video example renders 90 frames for a three-second HEVC preview. For 4K, render at `--width 3840 --height 2160`. The `-vf` line converts to BT.709 and tags the stream. Without it, HD and 4K players shift the colors.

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

### CLI reference

| Command | Options | Output |
| --- | --- | --- |
| `info` | — | Version, backend, worker count and CUDA status |
| `list-scenes` | — | Scene names and descriptions |
| `render` | `--scene`, `--pass`, `--width`, `--height`, `--frame`, `--frames`, `--fps`, `--samples`, `--out`, `--qa-json` | PNG frames and optional reports |
| `audio` | `--scene`, `--duration`, `--out` | 48 kHz / 24-bit / stereo WAV |

- `--scene` accepts `sunset_pole_clouds` (`pole`, default) and `snow_shore_macro` (`shore`). `--pass` accepts `beauty`, `clay`, `both` (default), `split` and `timeline`.
- Dimensions, frame count, fps and samples must be positive integers. Limits are 32,768 per side, 67,108,864 pixels per frame and 16,777,216 samples per pixel. Frame indices start at 0 and must fit `u32`.
- `--duration` must be positive and finite, round to at least one stereo sample frame and fit a 32-bit RIFF file. Use `--help` for defaults or `--version` for the release number.
- Exit codes are `0` for success, `1` for a rendering, QA or I/O failure and `2` for invalid arguments. Closing stdout early, for example with `| head`, does not stop a render.

### Rust library usage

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

Implement `render::Scene` to draw your own geometry, or pass a closure to `ParticleField::step_with` to run a custom force kernel. The crate re-exports `glam` for vector types.

## 4. Architecture & Core Invariants (AI Agent Contract)

`ComputeBackend::try_for_each_mut` dispatches host kernels over disjoint image rows or blocks of particle data. `ParticleField::step_with` accepts a custom acceleration function, updates velocity before position and preserves the previous state if any update is non-finite. A GPU implementation will need device buffers and WGSL kernels.

### Module Map

| Module | Responsibility |
|---|---|
| `src/main.rs` | CLI commands, input validation and output naming |
| `src/backend.rs` | `ComputeBackend` trait & `CpuRayonBackend` (CPU) |
| `src/math.rs` | `Ray`, `Aabb`, deterministic PCG hash, 2D/3D noise/fBM, `Vec3SoA` |
| `src/camera.rs` | Physically based `Camera` and smooth `OrbitTrajectory` |
| `src/sdf.rs` | Composable SDF primitives, smooth booleans, sphere tracing, tetrahedral normals, soft shadows |
| `src/field.rs` | Warp-inspired physical fields including `WindField`, `WaveField`, `CloudField`, SoA `ParticleField` |
| `src/material.rs` | PBR shading, procedural weathering (concrete, steel/rust, snow, wet sand), `LightingRig`, aerial perspective |
| `src/color.rs` | Linear Rec.709 → sRGB pipeline, AgX-inspired filmic tonemap, 0-chroma Clay quantizer, triangular dither |
| `src/render.rs` | Lockstep `try_render_dual` / `render_dual`, `TimelineSchedule` (1-frame Beauty⇔Clay hard cuts), PNG & split output |
| `src/audio.rs` | 48 kHz 24-bit stereo procedural natural ASMR synthesizer & WAV writer |
| `src/qa.rs` | Rust-native parity/chroma/luminance verifier & JSON report exporter |
| `src/scenes/` | Runnable example scenes (`sunset_pole_clouds`, `snow_shore_macro`) |
| `scripts/qa_diagnostics.py` | OpenCV (`cv2`) quantitative QA & diagnostic map generator |
| `tests/`, `scripts/test_qa_diagnostics.py` | Rust integration tests and OpenCV regression tests |

### Core invariants

1. **C1 · Geometry.** Call `Scene::trace_primary` once per sample. `Scene::shade_pair` shares the hit or miss. One sample uses the pixel center, four use a 2×2 grid, and all other counts use deterministic Halton offsets in bases 2 and 3.
2. **C2 · Clay.** `clay_to_u8` writes `[v, v, v]` after quantization and dithering. Every pixel must satisfy `R == G == B`.
3. **C3 · Timeline.** `TimelineSchedule::is_clay_frame` selects one complete pass on each frame with no blending.
4. **C4 · Highlights.** `tonemap_agx` applies a soft shoulder before sRGB encoding. `triangular_dither` reduces banding in gradients.
5. **C5 · Audio.** Two deterministic passes normalize 48 kHz 24-bit stereo PCM in constant memory. Target RMS is `-17.0 dBFS` with a peak ceiling of `-3.0 dBFS`. The ceiling takes priority, so the built-in 30-second clips measure about `-20 dBFS` RMS.

## 5. AI Workflow & Orchestration Tips

### 5.1 Hierarchical multi-agent orchestration

Give the orchestrator (for example, Grok Bot, Muse, Dot, Antigravity or MuseWonder) the creative brief, output paths, CPU budget and review criteria. Assign bounded implementation and cross-review tasks to coding agents such as Codex and Claude Code. Have each return the command, frame number, report and images so another reviewer can reproduce the result.

### 5.2 Visual review with OpenCV

Give a multimodal reviewer such as Claude Opus 5.6 the original pair, all three maps and full-resolution crops of the wire anchors and shoreline. A shared miss can leave a sky gap in both passes while geometry parity still reads 0 px. Inspect the hit buffer when both images show the same defect. For moving scenes, additional depth maps or optical flow can help isolate a flicker.

### 5.3 Milestone QA and iteration

- Inspect frames 0, 270, 450 and 780 at 640×360 or 960×540, plus both sides of each cut, before committing to 900 frames at 4K.
- On shared hosts use `CARGO_BUILD_JOBS=2` and `RAYON_NUM_THREADS=2`. Give jobs separate output directories and serialize heavy renders with `flock` on Linux.
- Compare `geometry_hash` under identical settings. It tracks only the first sample’s surface ID and depth rounded to 0.1 mm in these scenes. A match is a regression check with limited coverage.
- When a review returns `NEEDS_FIX`, isolate the affected frame, add a regression test and rerender. Check the report and a 1:1 crop before marking `PASS`.

## 6. Roadmap

- **v0.1.0** ships the CPU renderer, physical fields, two scenes, audio, timeline CLI, OpenCV diagnostics and documentation in three languages.
- **v0.2.0** is planned to add vendor-neutral `wgpu`/WGSL compute for Metal, Vulkan and DirectX 12.
- **v0.3.0+** is planned to add fluid grids, cloth and cable dynamics, rigid-body contact solvers and scene graph serialization.

## Contributing

Issues and pull requests are welcome from everyone, including AI-assisted ones. See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run first.

## License

MIT License — see [LICENSE](LICENSE).
