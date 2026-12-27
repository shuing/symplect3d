# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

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
- English, Japanese and Simplified Chinese documentation with reproducible CLI examples, measured results and AI workflow guidance.

### Fixed during pre-release review

- Repeated subpixel offsets beyond four samples. Non-grid sample counts now use a deterministic Halton sequence.
- Invalid CLI inputs, overflowing frame ranges, non-finite render results, oversized RIFF files and unreported PNG finalization errors.
- Sky gaps behind grazing shoreline rays, unsupported wire ends, parallel ray intersections on box faces and hard clipping of bright reflections.
- JSON escaping, multi-frame QA reports overwriting one another, inconsistent luminance weights and false parity claims for missing or mismatched reports.
