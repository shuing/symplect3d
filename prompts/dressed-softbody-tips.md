# Dressed soft-body 4K production tips & prompt guide

English | [日本語](dressed-softbody-tips.ja.md) | [简体中文](dressed-softbody-tips.zh-CN.md) | [All prompts](README.md)

Practical lessons and copy-paste prompt templates distilled from two 4K dressed torso-costume production studies built on `symplect3d` (`v0.4.0`, commit `d6926b8c758e1ee9fa47b8cc2127227f3465ac3b`).

## Scope & disclaimer

- **Clothed adult fictional avatar / dress-form study only.** Every tip and prompt below targets a neck-to-hip adult fictional dress form wearing layered clothing (an off-shoulder gathered blouse, puffed sleeves, underbust corset, and shoulder straps).
- **Artistic CGI simulation only.** Nothing in this guide or in `symplect3d` represents real human measurements, anatomical or medical accuracy, or garment support/performance evaluation.
- **Opt-in `adult-motion` feature (default OFF).** `symplect3d` keeps its built-in pure-Rust `NatuPy` port (`400_bra` only) behind the optional Cargo feature `adult-motion` and requires explicit `adult: true` confirmation at runtime.
- **No external reference images bundled.** Turnaround reference images used during silhouette fitting are never embedded, rendered, or committed to this repository. All geometry, fabric weaves, shading, and motion in the studies below were generated 100% procedurally in pure Rust inside separate scene crates whose source is not bundled in `symplect3d`.

---

## Tip 1: Split into two stages (Sculpture/Lighting/Cloth first → Secondary Motion second)

Trying to solve silhouette sculpting, studio lighting, multi-layer cloth draping, and secondary soft-body dynamics in one prompt usually causes regressions: a cloth fix alters the silhouette, or a motion tweak breaks lighting and contact geometry. Splitting the work into two clean stages kept both sides verifiable:

1. **Stage 1 — Full-torso sculpture, studio lighting, and layered cloth:**
   - Build the neck-to-hip dress-form silhouette, angled sunlit window light with plaster-wall bounce, `subsurface::Skin` subsurface scattering, layered garment patterns (off-shoulder gathered white blouse, puffed sleeves, charcoal underbust corset, shoulder straps), and `cloth::LayeredClothWorld` (3 moving cloth sheets—bodice plus left and right sleeves—with the corset and straps included as body-attached contact layers).
   - Keep 100% pure-Rust procedural geometry and scale-preserving procedural weaves (no external meshes, photos, or textures).
   - Measured Stage 1 baseline:
     - **0 body penetrations** and **0 inter-layer intersections** across all 360 frames on both simulation cloth and refined render meshes.
     - Turnaround silhouette overlap (GrabCut foreground IoU at front-facing frame 32; approximate due to segmentation error): **0.904** front, **0.940** side, **0.940** back (neck-to-hip), and **0.913 / 0.948 / 0.949** on the corset torso (`0.90–0.95` across views).
     - 48/48 UHD Beauty/Clay diagonal-wipe frames passing `QaReport`.
2. **Stage 2 — Layer pure-Rust `NatuPy` secondary motion on top:**
   - Leave the Stage 1 crate and master untouched and create a separate Stage 2 crate that adds pure-Rust `NatuPy` (MIT, `Copyright (c) 2026 るー (@ru__ru__ru__ru)`) secondary motion on top of the verified rig, driving `LayeredClothWorld` via per-frame deforming body collider meshes and pin targets (one-way body-to-cloth coupling).

### Practical multi-model note

Different AI models enforce different content policies: in practice, some models decline video briefs involving bust secondary motion even when the subject is explicitly clothed, adult, and fictional. Separating Stage 1 and Stage 2 addresses this cleanly and transparently without changing the creative brief:

- Run **Stage 1** (full-torso costume sculpture, studio lighting, `subsurface::Skin`, and `LayeredClothWorld` drape) with your preferred geometry and look-development model.
- Run **Stage 2** (`NatuPy` physics integration, amplitude calibration, and close-up framing) with a model whose usage policy permits clothed adult artistic physics simulation.
- For Stage 2, splitting responsibilities into three roles worked well in practice: an **implementation lead** (motion preset selection, Rust solver adaptation, cloth coupling), a **verification & camera engineer** (independent numerical parity against pinned Python `NatuPy`, close-up camera, encoding/QA pipeline), and an **independent visual reviewer** who inspects rendered contact sheets and 4K stills blind.

---

## Tip 2: Calibrate physics amplitude & drive (Real measured lessons)

### Why `400_bra` + gentle motion looked almost static

`symplect3d`'s built-in `adult-motion` feature ships the `400_bra` preset (400 mL with bra support). In an earlier gentle-drive trial with `400_bra`, thorax-relative N3 vertical travel measured only **3.34–3.39 mm** peak-to-peak. While numerically active in CSV logs, ~3.4 mm of residual travel under a gathered blouse is barely readable at full-torso 4K framing.

### Switching to `859.93_none` + `52 mm` / `2.000 Hz` vertical drive

In the external Stage 2 scene crate, adapting the pure-Rust `NatuPy` solver to the upstream **`859.93_none`** preset made secondary inertia unmistakable while keeping all cloth contacts clean:

- **Model & coefficients:** Pinned `mino-minomushi/NatuPy` commit `dfc65a6cee27d32ca167632c95808764f6039b1a`, case `859.93_none` (`softness = 1.0`, artistic `damping = 0.6`, `adult = true`; note that `859.93_none` is a dynamical coefficient preset, not a measurement of the sculpted mesh volume). Converted into **13,222 `binary64` (`f64`) coefficients** (5-DOF state, 12 supports, 19 readout points, 196-component history).
- **Numerical parity:** Max absolute difference on thorax-relative N3 vertical displacement versus pinned official Python `NatuPy` was **`< 0.000000950 mm`** (implementation parity check only, not real-body accuracy). All production physics ran in pure Rust; official Python `NatuPy` was used solely for offline numerical verification.
- **Thorax drive:** **`52 mm`** peak-to-peak vertical sine (`y(t) = 26 sin(4πt) mm`) at **`2.000 Hz`**, stepped at 120 Hz (`specific_force = g - a(t)`, `omega = alpha = arm = 0`) after a 9-second warm-up, then coupled one-way into `LayeredClothWorld` (32 rest + 36 warm-up + 360 film frames, 6 substeps/frame).

### Measured 360-frame motion (24 fps)

Lag is the 2 Hz fundamental phase delay relative to the thorax drive; `r` is the simultaneous Pearson correlation with thorax displacement.

| Series | Min (mm) | Max (mm) | Peak-to-peak (mm) | Lag (ms) | Lag (frames) | `r` vs thorax |
|---|---:|---:|---:|---:|---:|---:|
| Thorax vertical drive | −26.00 | +26.00 | **52.00** | 0.00 | 0.00 | 1.000 |
| N3 thorax-relative | −8.67 | +31.27 | **39.94** | **62.14** | **~1.49** | **0.554** |
| N3 including thorax | −34.67 | +46.28 | **80.95** | 21.19 | ~0.51 | 0.924 |
| Render patch (8-vertex mean, relative) | 468.11 | 507.79 | **39.68** | 62.13 | ~1.49 | 0.554 |
| Blouse front weighted (`Z > 140 mm`, relative) | 464.58 | 512.51 | **47.93** | 65.80 | ~1.58 | 0.528 |
| Blouse front weighted (including thorax) | 438.58 | 525.51 | **86.93** | 25.16 | ~0.60 | 0.900 |

- In the first 12 frames (`f0–11`), the thorax peaks at `f3`, thorax-relative N3 peaks at `f5` (+2 frames / 83.33 ms), and all series hit their trough at `f9` (non-sinusoidal asymmetry explains why extrema lag differs slightly from fundamental lag).
- Even at **39.94 mm** N3 relative travel and **47.93 mm** blouse-front relative travel (**86.93 mm** including thorax), `LayeredClothWorld` maintained **0 body penetrations** and **0 inter-layer intersections** across all 360 frames on both simulation and render meshes.

---

## Tip 3: Bake once, shoot multiple framings (`work/bake.bin` reuse)

Layered cloth with a deforming body is by far the longest step: baking 32 rest + 36 warm-up + 360 film frames in Stage 2 took **4,299 s (~71.7 min)** on 7 threads, whereas each 360-frame 4K render took only **~11 minutes**.

Always serialize the baked cloth cache to `work/bake.bin` and record its SHA-256 digest in every render's QA summary (`qa/summary.json`, `qa/closeup-summary.json`). Reusing the exact same `work/bake.bin` lets you render multiple framings, lighting tweaks, and camera angles with **zero re-bake time** and identical underlying physics:

| Master | Vertical FOV | Center height | Camera distance | Measured framing | 4K render time | MP4 size / bitrate |
|---|---:|---:|---:|---|---:|---:|
| Full-torso wide shot | **880 mm** | 366 mm | 3,200 mm | Full neck-to-hip torso | 639 s (~10.7 min) | 33.2 MB (~17.7 Mbps) |
| ~70% bust close-up | **330 mm** | 497 mm | 3,200 mm | **69.6–70.0%** frame height (gather top to corset top across 8 1080p frames) | 687 s (~11.5 min) | 69.1 MB (~36.9 Mbps) |

- Both Stage 2 masters verified the exact same `work/bake.bin` SHA-256 (`9e234b5b9972d1638d3485964d438547f6965c3724eebdbae20de583a9d54ca5`).
- Adjust procedural weave filtering for perspective projection and pixel footprint in the close-up camera so fabric threads stay crisp without aliasing, and run a byte-exact regression test confirming that adding the close-up mode does not alter the wide-shot frames (`f0` and `f5` matched byte-for-byte at 1080p).

---

## Tip 4: Visual QA, Beauty/Clay wipe & BT.709 UHD mastering checklist

Never launch a 360-frame 4K render directly from numeric CSV logs alone. Walk through this checklist in order:

1. **Pre-master motion & 4K still inspection:**
   - Render 1080p motion-phase contact sheets covering peak, mid, trough, and rebound (`f0–11` wide, a thorax-subtracted diagnostic relative sheet to isolate secondary bounce, and close-up frames `f0, 3, 5, 8, 9, 11, 24, 36`).
   - Render and visually inspect 4K UHD stills at key frames (for example `f5` peak bounce, `f132` Beauty→Clay wipe midpoint, `f201` Clay rear/turnaround view, `f252` Clay→Beauty wipe midpoint) in **every** framing before launching the 360-frame pass.
   - Verify wipe-seam silhouette continuity, visible rear straps/pleats in Clay, and check deep dark vertical creases during peak motion (`f4–6`) to confirm no background tear appears.
2. **Standard 15-second Beauty/Clay wipe timeline (24 fps, 360 frames):**
   - `f0–119` (0–5 s): Beauty
   - `f120–143` (5–6 s): diagonal wipe Beauty → Clay
   - `f144–239` (6–10 s): Clay (including side/back turnaround)
   - `f240–263` (10–11 s): diagonal wipe Clay → Beauty
   - `f264–359` (11–15 s): Beauty
3. **Strict 48/48 UHD wipe `QaReport` verification:**
   - Check all 48 wipe frames (`f120–143` and `f240–263`) for every master and require **`pass = true`**, **`geometry_parity_mismatch_px = 0`**, and **`clay_max_chroma_diff = 0`**.
4. **Honest reporting of refined same-sheet self-intersections:**
   - Separate three distinct checks in your report: (a) simulation-cloth penetration / layer / self-intersection counts, (b) refined render-mesh body & inter-layer intersection counts, and (c) refined render-mesh **same-sheet** self-intersection counts after subdivision and procedural gather folds.
   - In both studies, simulation cloth had **0 self-intersections** and refined meshes had **0 body penetrations and 0 inter-layer intersections** on all 360 frames, yet refined meshes still had same-sheet fold overlaps (Stage 1: sleeve cuff folds median 625, max 1,011 pairs/frame; Stage 2: median 99, max 753 pairs/frame, with ~85% of sleeve pairs tucked near cuffs, 0 in the bodice front-center target zone, and 0 doubly-visible pairs in a 1080p wide-shot single-sample check). Always report these numbers candidly rather than collapsing them into "zero intersections."
5. **UHD H.264 / BT.709 encoding, full decode & cleanup:**
   - Encode `3840×2160`, `24 fps`, `360 frames` (`15.000 s`), H.264 `High@5.1`, `yuv420p`, silent single video stream.
   - Tag BT.709 explicitly (`-colorspace bt709 -color_trc bt709 -color_primaries bt709 -color_range tv`) and set `-movflags +faststart` (confirm `moov` precedes `mdat`).
   - Run a full-stream decode check (`ffmpeg -v error -xerror -i <master.mp4> -f null -`), verify `ffprobe` stream metadata and MP4 SHA-256 against the QA JSON, and extract a 12-frame contact sheet directly from the finished MP4 for final visual inspection.
   - Once verified, remove intermediate 4K PNG frames and Rust `target/` build artifacts while keeping `work/bake.bin`, `qa/` logs, and contact sheets.

---

## Copy-paste prompt templates

Copy either block into an AI coding agent with access to a `symplect3d` checkout. Edit measurements, garment colors, camera framing, or time budgets as needed.

### Prompt A — Stage 1: Full-torso costume sculpture, studio lighting, `subsurface::Skin`, `LayeredClothWorld`, 4K Beauty/Clay wipe

```text
Build a standalone Rust crate (outside the symplect3d repository, depending on symplect3d
by path) that produces a 15-second, silent, 3840x2160, 24 fps (360-frame) 4K CGI study
of a clothed adult fictional neck-to-hip dress form wearing a layered costume.

Scope & rules:
- Artistic CGI costume and cloth simulation only; no human-body measurements, medical
  or anatomical claims, or garment performance claims.
- Do not modify tracked files in symplect3d. Keep [profile.release] with
  codegen-units = 1 and lto = "fat".
- Generate 100% of geometry, costume patterns, and scale-preserving fabric weaves
  procedurally in pure Rust. Do not bundle, embed, or render any external meshes,
  photos, textures, or reference images. (If I provide a local turnaround image for
  silhouette fitting only, never copy or embed it into the output or repository.)

Scene, shading & cloth:
- Sculpt an adult fictional neck-to-hip dress form in real millimetres.
- Dress it in a layered garment: an off-shoulder gathered white blouse with puffed
  sleeves, a dark charcoal underbust corset, and fitted shoulder straps.
- Shade skin with symplect3d::subsurface::Skin. Light the studio with angled window
  daylight and warm plaster-wall bounce so subtle cloth folds and skin translucency read.
- Simulate the blouse bodice and both puffed sleeves in cloth::LayeredClothWorld with
  the corset and straps included as body-attached contact layers.
- Rotate the form 360 degrees over 360 frames with gentle vertical motion.
- Save the deterministic cloth bake to work/bake.bin so appearance and camera changes
  can re-render without re-baking.

Timeline & QA:
- 0-5 s (f0-119): Beauty
- 5-6 s (f120-143): diagonal wipe Beauty -> Clay
- 6-10 s (f144-239): Clay
- 10-11 s (f240-263): diagonal wipe Clay -> Beauty
- 11-15 s (f264-359): Beauty
- Before launching the 360-frame 4K render, inspect 1080p preview frames and 4K Beauty,
  Clay, and wipe stills visually and fix silhouette, lighting, or contact defects.
- Verify across all 360 frames: 0 body penetrations and 0 inter-layer intersections on
  both simulation cloth and refined render meshes. Separately measure and honestly
  report any refined same-sheet self-intersections (for example inside hidden cuff folds).
- Verify 48/48 UHD wipe frames with QaReport: pass=true, geometry_parity_mismatch_px=0,
  and clay_max_chroma_diff=0.
- Encode H.264 High@5.1, yuv420p, 3840x2160, 24 fps, explicit BT.709 color tags
  (color_space/transfer/primaries=bt709, range=tv), +faststart (moov before mdat),
  and verify full decode with `ffmpeg -v error -xerror -i <mp4> -f null -`.
- Extract a 12-frame contact sheet from the finished MP4, inspect it, clean up
  intermediate PNGs and target/ while keeping work/bake.bin and qa/ logs, and write a
  report separating measured results, known limitations, and unverified items.
```

### Prompt B — Stage 2: Pure-Rust `NatuPy` secondary motion + bake-once wide & ~70% close-up 4K masters

```text
Clone/extend the verified Stage 1 torso-costume crate in a new standalone directory
(leave the Stage 1 crate and master untouched) to add pure-Rust NatuPy secondary motion
and render both a full-torso wide 4K master and a ~70% bust close-up 4K master from one
shared physics bake.

Scope & rules:
- Clothed adult fictional dress-form artistic simulation only (adult: true). No human
  measurements, medical claims, or garment performance claims.
- Do not modify tracked files in symplect3d. Keep all production physics 100% pure Rust.
- Include the upstream MIT license notice for mino-minomushi/NatuPy (Copyright (c) 2026
  るー @ru__ru__ru__ru) in credits and LICENSES/.

Secondary motion & cloth coupling:
- Adapt symplect3d's pure-Rust NatuPy implementation inside this external crate to the
  pinned upstream 859.93_none coefficient table (softness=1.0, artistic damping=0.6,
  adult=true; 13,222 binary64 coefficients). Note clearly in the report that 859.93_none
  selects dynamical coefficients and is not a volume measurement of the sculpted mesh.
- Verify offline numerical parity against pinned official Python NatuPy and require max
  absolute difference < 1e-6 mm on thorax-relative N3 vertical displacement. Use Python
  only for verification; production simulation must run purely in Rust.
- Drive the thorax vertically with 52 mm peak-to-peak at 2.000 Hz (y(t) = 26 sin(4*pi*t)
  mm), stepping specific force g - a(t) at 120 Hz after a 9-second warm-up.
- Couple the deforming body collider and pin targets one-way into LayeredClothWorld
  (rest + warm-up + 360 film frames, 6 substeps/frame). Require 0 body penetrations and
  0 inter-layer intersections across all 360 frames on both simulation and render meshes.
- Measure and report min/max/peak-to-peak (mm), 2 Hz fundamental phase lag (ms and
  frames), and Pearson r vs thorax for: thorax drive, N3 relative, N3 with thorax,
  render patch, and blouse front weighted height.

Bake-once multi-framing & QA:
- Save the deterministic 360-frame cloth cache to work/bake.bin, compute its SHA-256,
  and reuse the exact same work/bake.bin (zero re-bake) to render TWO 3840x2160, 24 fps,
  15.000 s masters:
  1. Wide full-torso master (vertical FOV 880 mm, center height 366 mm, distance 3200 mm).
  2. Close-up master (vertical FOV 330 mm, center height 497 mm, distance 3200 mm),
     measuring ~70% frame height from blouse gather top to corset top, with
     perspective-aware weave filtering. Confirm wide-shot frames stay byte-identical
     before and after adding close-up mode.
- Before rendering 360 frames, inspect 1080p motion-phase sheets (f0-11 wide,
  thorax-subtracted relative diagnostic sheet, and close-up phase frames) plus 4K UHD
  stills at key Beauty, wipe, and Clay frames (e.g. f5, f132, f201, f252) in both framings.
- Keep the 5 s Beauty / 1 s wipe / 4 s Clay / 1 s wipe / 4 s Beauty timeline on both
  masters. Require 48/48 UHD wipe frames passing QaReport (pass=true,
  geometry_parity_mismatch_px=0, clay_max_chroma_diff=0) on both masters.
- Separately measure and honestly report refined same-sheet self-intersections (location
  and visibility) without conflating them with inter-layer intersections.
- Encode both masters as H.264 High@5.1, yuv420p, explicit BT.709 tags, +faststart,
  verify full decode (`ffmpeg -v error -xerror -i <mp4> -f null -`), extract 12-frame
  contact sheets from both MP4s, delete intermediate PNGs and target/ while keeping
  work/bake.bin and qa/ logs, and summarize all measurements and limitations in REPORT.md.
```

---

## Credits & notices

- **NatuPy (`mino-minomushi/NatuPy`)** — MIT License, `Copyright (c) 2026 るー (@ru__ru__ru__ru)`, pinned commit `dfc65a6cee27d32ca167632c95808764f6039b1a`. See [`LICENSES/NatuPy-MIT.txt`](../LICENSES/NatuPy-MIT.txt) and [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). `symplect3d` bundles only the `400_bra` Rust port behind the opt-in `adult-motion` feature; `859.93_none` belongs in external scene crates together with the upstream MIT notice.
- **Neural Deformable Optimizer (NeDO)** — Apache-2.0 (`zhojyu/nedo`, `arXiv:2612.31513v2`). Design inspiration only for interleaved penetration truncation in `cloth::LayeredClothWorld`; no code, weights, or data from NeDO are bundled.
- **AI workflow disclosure** — The measured Stage 1 and Stage 2 studies summarized in this guide were produced with AI coding and review agents: Stage 1 sculpture, layered cloth, lighting, and visual checks were performed by Claude Opus, with encoding/QA scripts and notices handled by Claude Sonnet subagents; Stage 2 built on the Stage 1 sculpture using separate AI roles for motion/Rust physics/cloth coupling, independent Python numerical parity and close-up/delivery engineering, and independent visual inspection. Human review of the finished videos was still pending when those study reports were recorded.
