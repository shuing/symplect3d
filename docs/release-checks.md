# Release checks

This page lists what is checked before a release, how to repeat each check and what is still open. It follows [#16](https://github.com/tuzuminami/symplect3d/issues/16), and relates to the baseline of [#1](https://github.com/tuzuminami/symplect3d/issues/1), releases in [#5](https://github.com/tuzuminami/symplect3d/issues/5) and cross-platform comparisons in [#8](https://github.com/tuzuminami/symplect3d/issues/8). Report a vulnerability privately as described in [SECURITY.md](../SECURITY.md), not in an issue or a release record.

## Run the local checks

Compare with the previous release tag, which anyone can fetch and build. Start from a clean working tree.

```bash
cargo build --release --locked
git worktree add ../baseline vX.Y.Z   # the previous release
cargo build --release --locked --manifest-path ../baseline/Cargo.toml --target-dir ../baseline/target
python3 scripts/release_check.py --binary target/release/symplect3d --out out/release-check \
  --baseline ../baseline/target/release/symplect3d --full
```

The script needs Python 3.10+, `git`, `cargo` and `rustc`, and only the standard library. It writes `record.json` and `record.md` with the commit of the checkout, the lockfile, toolchain, target, processor, commands, measured values and verdicts. Exit code 0 means that every required check passed, 1 that one failed or did not run, and 2 that the arguments are invalid. A check that did not run is listed with its reason and is never a pass. A budget that fails does not change the exit code, so read the record and explain it in the release notes. The script cannot prove that a binary was built from the recorded commit, which is why the commands above build it first. An old build that is passed by mistake still gets a record.

## Requirements

These already hold for the project. A failure blocks the release.

| ID | Condition | Command | Expected | Where |
| --- | --- | --- | --- | --- |
| Q01 | Both scenes: QA pass, 0 px parity mismatch, Clay chroma 0, four one-frame cuts | `symplect3d render --pass both` and `--pass timeline` | exit 0, values as stated | `release_check.py`; `tests/cli.rs` in CI covers the cuts of one scene |
| R02 | Same bytes at 1, 2 and all threads | `symplect3d render` with `RAYON_NUM_THREADS` | one SHA-256 per file and scene | `release_check.py` |
| R05 | Same WAV bytes on every run, 3 s and 30 s, both scenes | `symplect3d audio` | one SHA-256 per case | `release_check.py` |
| C01 | Default dependencies need no CUDA and no GPU driver | `cargo tree --locked` | no CUDA or wgpu package | `release_check.py` |
| U01 | Help, version and scene list | `symplect3d --help`, `--version`, `list-scenes` | exit 0, version of `Cargo.toml` | `release_check.py`, CI |
| U02 | Invalid arguments | for example `symplect3d render --width 0` | exit 2, a reason, no files | `release_check.py`, CI |
| U03, L01 | Unwritable destinations | for example `--out` naming a file | exit 1, no success line or new QA report | `release_check.py`, CI |
| M01 | Tests, including the image bits of `tests/scenes.rs` | `cargo test --locked` | exit 0 | CI on Linux (Rust 1.85.0 and stable) and Windows; on macOS after merges and daily |
| M02 | Format, lint and rustdoc | `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps`, the last two also with `--features wgpu` | exit 0 | CI on Linux |
| M01 | Python tests | `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py scripts/test_farm.py scripts/test_pgo.py scripts/test_release_check.py scripts/test_review_sheet.py scripts/test_provenance.py scripts/test_compare_artifacts.py` | exit 0 | CI on Linux |

## Budgets

These are proposed limits for discussion, not requirements.

| ID | Budget | Command | Limit | Where |
| --- | --- | --- | --- | --- |
| P02 | Peak resident memory of a 3840×2160 Beauty and Clay pair, 1 sample | `release_check.py --full` | below 2,000,000,000 bytes per process | `release_check.py` on Linux and macOS |
| P03 | Median CPU time against the previous release | `release_check.py --baseline`, which runs `scripts/bench.py` | ratio at most 1.10 in every case | `release_check.py` |

Record CPU medians, peak resident memory and file hashes. Elapsed time depends on the machine and its load, so never use it to pass or fail a release. P03 also records whether the output matches the baseline. A difference is not a failure, because a release may change output on purpose. Check that `CHANGELOG.md` says so. The record also lists the six output files of one run (R04), to compare across systems.

## Compare CPU artifacts across hosts

Use a clean checkout and the same Rust version, features and build settings
on native Linux x86_64 and macOS aarch64. Linux aarch64 can join as a third
run. Keep each run in a fresh directory. Save the original files separately
from the local release check, which discards its temporary outputs.

Review one input definition and copy it byte for byte to both hosts. This
small example covers one file. For release evidence list every expected
Beauty, Clay, QA, WAV, state and raw geometry file and include the render
and build settings in `settings`.

```json
{
  "settings": {"width": 640, "height": 360, "spp": 1},
  "artifacts": [
    {"case": "snow_shore_macro", "tick": 0, "threads": 1, "repeat": 1,
     "kind": "beauty", "path": "snow/beauty_0000.png"}
  ]
}
```

Each key combines `case`, `tick`, `threads`, `repeat` and `kind`. Use public
identifiers and nonnegative integers. Paths are relative to the run directory
and stay out of the manifest. Repeat `--feature NAME` for each enabled Cargo
feature. Run the first command on each host, then collect both manifests
and run the second command.

```bash
python3 scripts/compare_artifacts.py --emit out/run --input-set out/inputs.json
python3 scripts/compare_artifacts.py --compare out/linux/artifacts.json out/macos/artifacts.json \
  --input-set out/inputs.json
```

Emission hashes each file and creates `artifacts.json` once. Comparison
checks the recorded CPU architecture against the OS, Rust host and target
(`CARGO_BUILD_TARGET` or the Rust host). Exit codes are 0 for success,
1 for missing or inconsistent evidence and 2 for usage or schema errors.
Without `--input-set`, comparison cannot detect a case missing from every
manifest. Verify the build job and binary provenance separately. A match
alone does not establish that the binaries came from the recorded checkout.

## Manual checks

CI does not run these. Add each command, tool version and result under "Manual checks" in the release notes, next to the contents of `record.md`, or write "not run" and why.

| ID | Check | Command | Expected |
| --- | --- | --- | --- |
| C02 | GPU kernels match the CPU (CI only compiles them) | `SYMPLECT3D_REQUIRE_GPU=1 cargo test --locked --features wgpu` | exit 0 |
| Q02 | Independent image check with OpenCV, and look at the images | the smoke renders in [CONTRIBUTING.md](../CONTRIBUTING.md#smoke-renders) | `"pass": true` |
| S01 | Known vulnerabilities in dependencies | `cargo audit` | exit 0, or each finding explained |
| C04 | Public API against the previous release | `cargo semver-checks --baseline-rev vX.Y.Z` | exit 0 for a patch release |
| S04 | Secrets in the history | `gitleaks git .` | no finding, which is not a proof of absence |

## Open items

Keep a row until new evidence changes it. Status on 2026-12-29:

| ID | Item | Status |
| --- | --- | --- |
| M03 | Checks run on pull requests, but `main` does not require them to pass | not met |
| S02 | Automatic monitoring of dependency advisories (Dependabot alerts are off) | not met |
| R04 | All six output files compared between Linux and macOS for the current code | not measured |
| S01 | `cargo audit` 0.23.0: no vulnerability; `paste` 1.0.15, used only through `wgpu`, is unmaintained (RUSTSEC-2024-0436) | met, with one warning |
| C04 | `cargo semver-checks` against v0.2.0 (the tool was not installed) | not measured |
| S04 | `gitleaks git .` 8.30.1 | met, no finding |
