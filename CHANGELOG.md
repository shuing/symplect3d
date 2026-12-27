# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `cloth::Cloth` simulates woven sheets with extended position-based dynamics (XPBD). `cloth::Fabric` has presets for silk, linen, cotton and wool in SI units, and `Fabric::wet` soaks any of them. Air velocity and colliders are closures, so wind fields and scene SDFs fit directly. Vertices can be pinned or moved.
- The cloth solver handles stretch and bending along whole yarns with direct solvers. Tests compare hanging stretch, cantilever sag, sliding friction and free fall with theory, and compare the raw bits between a serial backend and 1, 2 and 4 Rayon workers.
- `examples/cloth_drape.rs` drops four fabrics onto a ball, prints timings and state hashes, and writes OBJ meshes.
- `subsurface::Subsurface` shades translucent bodies. It solves light diffusion through any stack of layers once and then needs only table lookups. Curvature softens the terminator, and thin parts let light through. `subsurface::Skin` builds light, medium, dark or blushing skin from melanin and blood.
- Tests compare the solver with closed forms, energy conservation and a random walk through the same skin. They also compare the raw bits of shaded skin between a serial backend and 1, 2 and 4 Rayon workers.
- `sdf::normal_and_curvature` and `sdf::path_inside` measure the mean curvature and the thickness of any SDF.
- `examples/skin_fingers.rs` renders four fingers of different skin as Beauty and Clay.
- `leaf::Leaves` simulates swarms of leaves as rigid plates with six degrees of freedom that flutter, tumble, fly and land. `leaf::Leaf` has presets for maple, ginkgo, camphor and bamboo in SI units. The air follows the quasi-steady model of Andersen, Pesavento and Wang (2005), extended to three dimensions. Air velocity and colliders are closures, as for cloth.
- Tests compare the added mass with closed forms, terminal speed, sliding friction and free flight with theory, and mean speeds with three plates measured in water. They check that light discs flutter and heavy ones tumble, that steady wind never adds energy to the motion relative to it, and that the raw bits match between a serial backend and 1, 2 and 4 Rayon workers.
- `sdf::sd_leaf_y` is the distance to a thin leaf with two pointed ends.
- `examples/typhoon_leaves.rs` blows three kinds of leaves past a post, prints timings and state hashes, and renders Beauty and Clay.
- `SdfSample::union_bounded` accepts a conservative distance bound and a closure for an expensive field. Equal distances keep the first surface.
- `math::Fbm2Memo` returns the bits of `fbm2` and reuses hashed lattice corners between nearby points, such as the steps of one ray.
- `scripts/bench.py` times both scenes and fails if any PNG or QA report differs between runs, thread counts or two builds.
- A fixed noise checksum and references without culling guard the output bits of v0.1.0.
- Regression tests compare serial execution with 1, 2 and 4 Rayon workers. They cover both RGB buffers, surface IDs, unrounded depth bits and the raw state of particles after 40 turbulent steps.

### Changed

- Both built-in scenes skip distance evaluations that cannot affect the nearest surface. The shoreline defers rock, wave and ripple evaluations. The pole scene skips distant wires, crossarms and the transformer.
- Cloud density skips noise that cannot raise it above zero, and noise no longer calls the C library for `floor` on x86-64. Rendered output is unchanged from v0.1.0.
- `op_smooth_union` skips the blend where the surfaces are too far apart for it, which saves about 5% of the CPU time of `snow_shore_macro`. Finite results are unchanged, and a NaN input now always gives NaN.
- The README roadmap follows the GitHub milestones. v0.2.0 covers CPU speed and reproducibility, and `wgpu` compute moves to a later release.

### Fixed

- `CpuRayonBackend` could return a different error on each run if several items failed. It now returns the one with the lowest index, like the serial default.
- `CloudField::density` filled clear air when `density_scale` was infinite.
- `op_smooth_union` returned NaN next to a field at an infinite distance, so rays missed the whole scene.

## [0.1.0] - 2026-12-27

### Added

- Initial Rust library and CLI with a CUDA-independent CPU backend. Rayon dispatches kernels over disjoint image rows and structure-of-arrays particle blocks.
- Pinhole and orbit cameras, bounding boxes, deterministic procedural noise, signed distance functions, sphere tracing, tetrahedral normals and soft shadows.
- Composable wind, wave and cloud fields inspired by NVIDIA Warp. `ParticleField::step_with` accepts a custom acceleration kernel and preserves state if an update fails.
- Two built-in scenes, `sunset_pole_clouds` and `snow_shore_macro`, with procedural materials, atmospheric lighting, AgX-inspired highlight roll-off and triangular dithering.
- Lockstep Beauty and Clay shading with one primary trace per sample, shared geometry, neutral RGB8 Clay, split comparisons and PNG output.
- `info`, `list-scenes`, `render` and `audio` commands. The 30-second `--pass timeline` preset cuts to Clay during seconds `[8, 13)` and `[21, 25)` at the selected frame rate.
- Constant-memory wind and surf synthesis to 48 kHz 24-bit stereo PCM WAV, targeting -17 dBFS RMS with a -3 dBFS peak ceiling.
- Rust QA reports with geometry hashes, RGB checksums, chroma and exposure metrics. OpenCV diagnostics measure Sobel correlation and Canny overlap and generate three comparison maps.
- English, Japanese and Simplified Chinese documentation with reproducible CLI examples, measured results and AI workflow guidance, plus a contribution guide. `cargo test` compiles the library example in every README.

### Fixed during pre-release review

- Repeated subpixel offsets beyond four samples. Non-grid sample counts now use a deterministic Halton sequence.
- Invalid CLI inputs, overflowing frame ranges, non-finite render results, oversized RIFF files and unreported PNG finalization errors.
- Sky gaps behind grazing shoreline rays, unsupported wire ends, parallel ray intersections on box faces and hard clipping of bright reflections.
- JSON escaping, multi-frame QA reports overwriting one another, inconsistent luminance weights and false parity claims for missing or mismatched reports.
- Skewed camera bases when the up vector was parallel to an off-axis view direction.
- `sd_tapered_cylinder_y` overestimating the distance to steep walls, which let rays pass through them.
- One-pixel sky holes on the far pole in `sunset_pole_clouds`, caused by an exhausted step budget.
- Stereo noise that repeated from one channel to the other after 10.4 seconds.
- A panic that stopped multi-frame renders when a reader such as `head` closed stdout. `--help` now also works after other options.
- An OpenCV test file that could not be run by path, and a video recipe that shifted colors in HD and 4K players.
