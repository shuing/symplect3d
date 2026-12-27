[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

# symplect3d (v0.1.0)

> **Mathematics as Truth. Motion as Art.**
> **symplect3d** is a CUDA-independent Rust library and CLI for procedural 3D scenes, paired Beauty and Clay renders, and synthesized natural ambience.

## 1. Overview & Philosophy

The design takes inspiration from **NVIDIA Warp**. Combine fields, signed distance functions (SDFs) and particle kernels in Rust. The CPU backend uses Rayon and structure-of-arrays (`Vec3SoA`) storage. It requires no GPU, CUDA, external meshes, photo textures, footage or sound samples.

Each primary ray yields one shared hit or miss per sample. Both passes use that result, so their geometry agrees at **0 px**. Clay is encoded from one luminance value, which guarantees **R == G == B**. The CLI and JSON checks support both human review and automated AI workflows.

## 2. Prerequisites & Verified Environments

Rust and Cargo **1.85+** (Edition 2021) build the library and CLI. Optional tools include Python **3.10+** with OpenCV and NumPy for diagnostics, plus FFmpeg with libx265 and FFprobe for video.

### Verified environment · 2026-12-28 JST

| Item | Measured on this host |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie) · `Linux 6.12.115+ x86_64` |
| CPU / RAM | Intel(R) Xeon(R) Processor · 8 vCPUs · 15 GiB RAM · 0 B swap |
| Rust / Cargo | `rustc 1.85.1` / `cargo 1.85.1` |
| FFmpeg / FFprobe | `ffmpeg 7.1.6` / `ffprobe 7.1.6` |
| Python / OpenCV / NumPy | `Python 3.13.5` / `OpenCV 5.1.0` (`opencv-python-headless 5.1.0.95`) / `NumPy 2.5.5` |
| `CARGO_BUILD_JOBS=2 cargo test` | **106 passed, 0 failed** · 76 library + 19 integration + 11 documentation · 0 compiler warnings |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py` | **11 passed, 0 failed** |
| Wind audio · `sunset_pole_clouds` · 3.00 s | `16.0 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

Only Linux x86_64 was verified for this release. Linux ARM64, macOS and Windows remain untested here.

### Smoke renders · 640×360 · 2 Rayon threads

Times are medians of 10 release renders using `--pass both --frame 0 --frames 1 --fps 30 --samples 1` and `RAYON_NUM_THREADS=2`. `scripts/bench.py` alternated this build with v0.1.0. CLI times cover rendering and the geometry hash. QA and PNG writes follow the timer. Shared CPU load affects timings.

In three runs at each of 1, 2 and 4 Rayon threads, both PNGs and the QA JSON for each scene matched v0.1.0 (`4810ba3`) byte for byte on this host.

| Metric | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| Render time | `577.3 ms` | `1060.7 ms` |
| Render time of v0.1.0 in the same session | `731.2 ms` | `1850.0 ms` |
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

### Benchmark and check reproducibility

```bash
python3 scripts/bench.py --threads 1 2 4 --runs 5
python3 scripts/bench.py --baseline ../older/target/release/symplect3d --json ./out/bench.json
```

The script renders both scenes and compares the SHA-256 of both PNGs and the QA JSON across every run and thread count. With `--baseline` it alternates two builds, which must also match each other. It prints median and minimum render times plus CPU time, which varies least on a shared host. Exit codes are `0` for identical output, `1` for a mismatch or failed render and `2` for invalid arguments.

On this host a build with `RUSTFLAGS="-C target-cpu=native"` wrote the same files and used only 3–5% less CPU time, so the portable default is usually enough.

### Preview a one-frame cut

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass timeline --width 160 --height 90 \
  --frame 239 --frames 2 --fps 30 --samples 7 \
  --out ./out/cut --qa-json ./out/cut/qa.json
```

`--pass timeline` writes one PNG per frame. At 30 fps, `timeline_0239.png` is Beauty and `timeline_0240.png` is Clay. The 30-second preset uses Clay during `[8, 13)` and `[21, 25)` seconds, scaled by `--fps`. At 30 fps that means frames 240–389 and 630–749. All other frames in 0–899 are Beauty. Requests outside the preset are rejected.

With several frames, each report name gains its frame number. Here `--qa-json ./out/cut/qa.json` creates `qa_0239.json` and `qa_0240.json`. Each report describes the underlying pair. Use `--pass both` to save both PNGs for OpenCV.

### Simulate cloth

```bash
RAYON_NUM_THREADS=2 cargo run --release --example cloth_drape -- 64 60 ./out/cloth
```

The example drops squares of silk, linen, wool and wet cotton onto a ball in gusty wind for 60 frames. It prints the median and fastest time per frame and a hash of the raw state, then writes one OBJ mesh per fabric. The hash must not depend on the thread count. The arguments are vertices per side, frames and an optional output directory. The built-in scenes do not render cloth yet.

On this shared host the median time per frame of a 64×64 sheet was 3.3–3.5 ms with 16 substeps, wind noise included. Sheets of 65,536 vertices or more use the Rayon workers. At 256×256 the medians were 54–79 ms on one thread and 33–148 ms on four, with a load average near 20 on 8 vCPUs. The fastest frames took 46 ms and 26 ms. Three short phases per substep wait for the slowest worker, so run large sheets with one thread on a busy machine.

### Shade skin

```bash
RAYON_NUM_THREADS=2 cargo run --release --example skin_fingers -- 960 540 4 ./out/skin
```

The example lights four fingers from the side and renders Beauty and Clay. The colors of the light, blushing, medium and dark skin follow from melanin and blood alone. Red light leaks past the terminator and glows through the thin webs between the fingers. The arguments are width, height, samples per pixel and an optional directory for both PNGs and the QA JSON. The program prints the QA report and fails if no skin is visible, because two empty images also agree at 0 px. The built-in scenes do not use skin yet.

On this shared host, solving the tables took about 5 ms per skin. A 640×360 frame at one sample took a median of 442 ms on one thread, 206 ms on two and 126 ms on four under load (5 runs each). The fastest runs took 225, 114 and 71 ms. The PNGs matched byte for byte.

### Blow leaves through a typhoon

```bash
RAYON_NUM_THREADS=2 cargo run --release --example typhoon_leaves -- 600 30 ./out/leaves 960 540 4
```

The example blows maple, camphor and bamboo leaves past a post in an 18 m/s wind with strong gusts. It prints the median and fastest time per frame for each kind and a hash of the raw state, which must not depend on the thread count. With a directory it also renders the last frame as Beauty and Clay, writes the QA JSON and fails if no leaf is visible. The arguments are the total number of leaves, frames, an optional output directory, width, height and samples per pixel. The built-in scenes do not use leaves yet.

On this shared host, one frame for 10,000 leaves took about 27 ms of CPU time at every thread count, with 64 substeps and wind noise included. The default of 16 substeps took about 9 ms. The fastest frames took 12.7 ms on one thread, 12.3 ms on two and 3.5 ms on four. Other jobs kept the load average near 11 on 8 vCPUs, so the medians of nine runs per thread count varied widely, from 21–35 ms on one thread, 24–36 ms on two and 7–25 ms on four. State hashes, PNGs and QA JSON matched at every thread count.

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

`ComputeBackend::try_for_each_mut` dispatches host kernels over disjoint image rows or blocks of particle data. If several items fail, it returns the error with the lowest index at any thread count. `ParticleField::step_with` accepts a custom acceleration function, updates velocity before position and preserves the previous state if any update is non-finite. A GPU implementation will need device buffers and WGSL kernels.

Use `sdf::SdfSample::union_bounded` to skip an expensive field when its lower bound is at least the current distance. Include motion and procedural displacement in the bound. If the bound can overestimate the distance, use `union`.

For low-frequency 2D noise along a ray, create one `math::Fbm2Memo` per ray inside `trace_primary`. It returns the bits of `fbm2` and reuses the hashed lattice corners until a step leaves the cell. If most steps change cell, plain `fbm2` is faster.

`cloth::Cloth` simulates a rectangular sheet of a `cloth::Fabric`. The presets `SILK`, `LINEN`, `COTTON` and `WOOL` hold representative SI values that do not depend on the grid, and `Fabric::wet` soaks any fabric. `Cloth::step_with` takes the air velocity and the collider as closures, so `WindField::sample` and any scene SDF fit directly. Each substep solves stretch and bending along whole yarns with direct solvers and shear with one Gauss–Seidel sweep. The solver works on fixed blocks of eight yarns and uses only exactly rounded operations, so the thread count cannot change a bit. A failed step leaves the state unchanged. The cloth does not collide with itself, and colliders count as static within a step.

`subsurface::Subsurface` replaces the diffuse term of `LightingRig::shade_beauty` for translucent bodies. Build it once per material, not per pixel. `subsurface::Skin` derives its layers from melanin, blood, oxygenation and epidermis thickness, with the presets `LIGHT`, `MEDIUM` and `DARK`. `Subsurface::new` accepts any other stack of `Layer`s in SI units, such as wax. It solves the diffusion equation per spatial frequency and stores two tables, so `Subsurface::shade` needs only lookups. Scene lengths must be in meters. Take the normal and mean curvature from `sdf::normal_and_curvature`, and the thickness from `sdf::path_inside` along the inward normal. Leave the body's own shadow out of `shadow`, because it would cut off the light behind the terminator. Compared with a random walk through the same layers, flat light skin came out 4–9% too bright. The lit side of a ball agreed within 5% at a radius of 10 mm. At 4 mm red was 9–22% too dark.

`leaf::Leaves` simulates a swarm of one `leaf::Leaf` species, each leaf a rigid elliptical plate with six degrees of freedom. The presets `MAPLE`, `GINKGO`, `CAMPHOR` and `BAMBOO` hold representative SI values. `Leaves::step_with` takes the air velocity and the collider as closures, like the cloth. Leaves are scattered, so pass `WindField::sample` rather than `at_time`. The air follows the quasi-steady model of Andersen, Pesavento and Wang (2005), extended to three dimensions with the added mass of an elliptical disc. Light discs flutter and heavy ones tumble. Against three aluminium plates measured in water, the mean speed across agreed within 20%, and the sinking speed and spin within a factor of two. The default of 16 substeps per frame suits winds up to about 10 m/s. Use 64 in a storm, or light leaves tumble too slowly. The solver works on fixed groups of eight leaves and uses only exactly rounded operations, so the thread count cannot change a bit. A failed step leaves the state unchanged. Leaves do not bend, shed vortices or collide with each other. `Leaves::to_blade` maps a world position into the frame of a leaf, where `sdf::sd_leaf_y` or any other SDF can give it a shape.

### Module Map

| Module | Responsibility |
|---|---|
| `src/main.rs` | CLI commands, input validation and output naming |
| `src/backend.rs` | `ComputeBackend` trait & `CpuRayonBackend` (CPU) |
| `src/math.rs` | `Ray`, `Aabb`, deterministic PCG hash, 2D/3D noise/fBM, `Vec3SoA` |
| `src/camera.rs` | Physically based `Camera` and smooth `OrbitTrajectory` |
| `src/sdf.rs` | Composable SDF primitives, smooth booleans, sphere tracing, tetrahedral normals, curvature, thickness, soft shadows |
| `src/field.rs` | Warp-inspired physical fields including `WindField`, `WaveField`, `CloudField`, SoA `ParticleField` |
| `src/cloth.rs` | `Fabric` presets and the XPBD `Cloth` solver with pins, wind drag, SDF contact and friction |
| `src/leaf.rs` | `Leaf` presets and the rigid-body solver `Leaves` for thin plates in wind, with SDF contact and friction |
| `src/subsurface.rs` | `Skin` pigments, the layered diffusion solver `Subsurface` and shading of translucent bodies |
| `src/material.rs` | PBR shading, procedural weathering (concrete, steel/rust, snow, wet sand), `LightingRig`, aerial perspective |
| `src/color.rs` | Linear Rec.709 → sRGB pipeline, AgX-inspired filmic tonemap, 0-chroma Clay quantizer, triangular dither |
| `src/render.rs` | Lockstep `try_render_dual` / `render_dual`, `TimelineSchedule` (1-frame Beauty⇔Clay hard cuts), PNG & split output |
| `src/audio.rs` | 48 kHz 24-bit stereo procedural natural ASMR synthesizer & WAV writer |
| `src/qa.rs` | Rust-native parity/chroma/luminance verifier & JSON report exporter |
| `src/scenes/` | Runnable example scenes (`sunset_pole_clouds`, `snow_shore_macro`) |
| `examples/cloth_drape.rs` | Drops four fabrics onto a ball, prints timings and state hashes, and writes OBJ meshes |
| `examples/typhoon_leaves.rs` | Blows three kinds of leaves past a post, prints timings and state hashes, and renders Beauty and Clay |
| `examples/skin_fingers.rs` | Renders four fingers of different skin in side light as Beauty and Clay |
| `scripts/qa_diagnostics.py` | OpenCV (`cv2`) quantitative QA & diagnostic map generator |
| `scripts/bench.py` | Render benchmark and byte-for-byte reproducibility check across runs, thread counts and builds |
| `tests/`, `scripts/test_*.py` | Rust integration tests, OpenCV and benchmark regression tests |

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
- Run `cargo test --test render serial_and_rayon` to compare renders and particle steps using 1, 2 and 4 Rayon workers against a serial reference. The tests check both RGB buffers, surface IDs and the raw bits of depth, particle position and velocity. `cargo test --test cloth`, `cargo test --test subsurface` and `cargo test --test leaf` do the same for cloth, skin and leaves.
- When a review returns `NEEDS_FIX`, isolate the affected frame, add a regression test and rerender. Check the report and a 1:1 crop before marking `PASS`.

## 6. Roadmap

- **v0.1.0** ships the CPU renderer, physical fields, two scenes, audio, timeline CLI, OpenCV diagnostics and documentation in three languages.
- **v0.2.0** focuses on CPU speed and bit-exact reproducibility ([#1](https://github.com/tuzuminami/symplect3d/issues/1)).
- **Later releases** are planned to add rendered cloth, threads and water balloons ([#2](https://github.com/tuzuminami/symplect3d/issues/2)), skin, mucus and fluid films ([#3](https://github.com/tuzuminami/symplect3d/issues/3)), a shishi-odoshi with coupled sound and leaves in the built-in scenes ([#4](https://github.com/tuzuminami/symplect3d/issues/4)), and vendor-neutral `wgpu`/WGSL compute for Metal, Vulkan and DirectX 12 ([#5](https://github.com/tuzuminami/symplect3d/issues/5)). Fluid grids, rigid-body contact solvers and scene graph serialization remain planned. The cloth and leaf solvers and skin shading are already available on `main`.

## Contributing

Issues and pull requests are welcome from everyone, including AI-assisted ones. See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run first.

## License

MIT License — see [LICENSE](LICENSE).
