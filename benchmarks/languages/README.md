# Kernels in other languages

Would parts of symplect3d run faster in C++ or ISPC? This package computes five hot loops of the engine, the kernels, in Rust, C++ and ISPC. It checks that all of them return the same bits, and times them.

**On an Apple M3 Pro, a whole scene would gain about 2% at most.** With the same steps in each language, the fastest C++ takes between 1% fewer and 2% more processor cycles per kernel than the fastest Rust, and the fastest ISPC between 6% fewer and 3% more. Put into the engine, the fastest versions save 26% to 32% of the cycles of the shore, and the three languages stay within 0.6 percentage points of each other. In the clouds of the pole, C++ and ISPC take 1% to 2% fewer cycles than Rust with one thread and less than 1% fewer with eleven.

That is too little for a compiler that every build would need, so the engine stays in Rust. What counts is how much of the work stays in vector lanes, and Rust can keep it there as well. Processors with x86-64 have not been timed yet.

The package is a Cargo workspace of its own. The builds, tests and CI of the repository neither use nor need it.

## Run it

```bash
cd benchmarks/languages
cargo run --release -- check
cargo run --release -- bench 10 out.jsonl
cargo run --release -- calls 10
```

On the machine below, `bench 10` takes one minute and `calls 10` less than two.

`Cargo.lock` pins the dependencies to the versions that the engine uses. It also records the version of the engine itself, so `--locked` would fail after each release.

| Command | What it does |
| --- | --- |
| `check` | Compares every version with the public functions of the engine, bit for bit. Before each run the results are filled with a marker, so one that is missing or one too many counts as a difference |
| `bench [ROUNDS] [FILE]` | Times all versions in turn in one thread and writes each measurement to `FILE` as a line of JSON |
| `calls [ROUNDS]` | Times an empty function in each language, marches in calls of different length, and the conversion of rays and hits |

Exit codes are `0` for success, `1` if a version that should match differs and `2` for invalid arguments.

The build script looks for `clang++` in `PATH`, in Homebrew's LLVM and in `/usr/bin`, and for `ispc` in `PATH`. To use others, set `LANGUAGES_CXX` to a list like `PATH` and `ISPC` to a program. What is missing is left out. Without clang and ispc, the Rust versions remain.

If your Rust comes from Homebrew, look at `brew install --dry-run ispc` first. Installing ispc can upgrade the LLVM that this Rust is linked to.

Cycles and instructions come from macOS. The cycles are those that all instructions would take on the performance cores, so a moment on another core does not distort them. Other systems show elapsed time only. On x86-64 the build script adds versions for AVX2 and AVX-512, which run if the processor has them, and Rust uses what `RUSTFLAGS="-C target-feature=+avx2"` allows. These versions compile, but nobody has run them yet.

## What is compared

| Kernel | Work of one item | Items | Items per call |
| --- | --- | ---: | ---: |
| `noise-near` | Ripples of the shore, `fbm2` in three octaves, at points 1 cm apart | 65,536 | 512 |
| `noise-far` | The same at points in no order | 65,536 | 512 |
| `march` | One primary ray of the shore, frame 0 at 640×360: distance, position, normal and surface | 230,400 | 64 |
| `particles` | One step of a particle in turbulent wind, three times `fbm3` in two octaves | 4,096 | 256 |
| `density` | Density of the clouds above the pole, `fbm3` in four and two octaves | 681,056 | 1,024 |

| Version | Source | Lanes |
| --- | --- | --- |
| Engine | `src/engine.rs` | Four lanes in `glam::Vec4`, single points in `noise-far` and `particles` |
| Rust loops, C++ loops | `src/loops.rs`, `cpp/loops.cpp` | Loops over single points without branches, left to the compiler |
| Rust arrays | `src/wide.rs`, `src/lanes.rs` | Arrays of four, once or in pairs. Safe code, left to the compiler |
| Rust NEON | `src/wide.rs`, `src/lanes.rs` | `std::arch`, one register or a pair |
| C++ arrays | `cpp/lanes.cpp` | Arrays of eight, left to the compiler |
| C++ vectors | `cpp/lanes.cpp` | Vector types of clang, four or eight lanes |
| ISPC | `ispc/kernels.ispc` | Four or eight program instances |

Engine is symplect3d at commit `145e664`. The batched noise of `noise-near` and `density` is a copy of private code. The other kernels call public functions of the engine that you check out. Since [#104](https://github.com/tuzuminami/symplect3d/pull/104) `march` takes 1,426 cycles per ray there (measured at `9dbadd5`), not the 3,476 in the tables below.

Rust arrays, Rust NEON, C++ arrays, C++ vectors and ISPC take the same steps, so differences between them come from the languages and their compilers. The distance between Engine and Rust NEON is what wider code could gain without another language.

All versions compute in `f32`, in the order of the engine, with the polynomials of `math::portable`. None may fuse a product with a sum, because that rounds once instead of twice. rustc never does so on its own. Clang and ISPC do, unless `-ffp-contract=off` and `--opt=disable-fma` forbid it. The versions marked "fused" show what that is worth. `check` leaves them out of its verdict.

## Results

Apple M3 Pro, one thread, macOS 27.2.1, rustc 1.99.1, ISPC 1.32.0, engine at `145e664`. We built the package three times with its functions in another order (`RUSTFLAGS="-C metadata=…"`) and ran `bench 10` with each. The tables show the median of the three medians. Between the builds a version differs by 1.5% or less, except for `Rust arrays x4` in `particles` (3.4%) and `Rust NEON x4` in `march` (2.3%).

Cycles per item, and the difference from the engine:

| Version | `noise-near` | `noise-far` | `march` | `particles` | `density` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engine | 8.5 | 66.1 | 3,476 | 267.8 | 39.2 |
| Rust loops | 15.2 (+78%) | 15.2 (−77%) | – | 157.3 (−41%) | – |
| Rust arrays x4 | 12.0 (+40%) | 16.8 (−75%) | 4,223 (+21%) | 75.3 (−72%) | 40.4 (+3%) |
| Rust arrays x8 | 9.8 (+15%) | 16.3 (−75%) | 2,587 (−26%) | 71.5 (−73%) | 65.4 (+67%) |
| Rust NEON x4 | 7.9 (−8%) | 15.5 (−77%) | 3,208 (−8%) | 67.8 (−75%) | 34.9 (−11%) |
| Rust NEON x8 | 8.6 (+1%) | 15.7 (−76%) | 2,328 (−33%) | 64.5 (−76%) | 45.8 (+17%) |
| C++ loops (Apple clang 21.0.0) | 16.2 (+90%) | 16.2 (−75%) | – | 177.4 (−34%) | – |
| C++ arrays x8 (Apple clang 21.0.0) | 9.9 (+16%) | 19.6 (−70%) | 2,655 (−24%) | 79.7 (−70%) | 62.1 (+58%) |
| C++ vectors x4 (Apple clang 21.0.0) | 8.0 (−6%) | 16.8 (−75%) | 3,175 (−9%) | 77.7 (−71%) | 36.9 (−6%) |
| C++ vectors x8 (Apple clang 21.0.0) | 8.4 (−2%) | 16.7 (−75%) | 2,425 (−30%) | 75.2 (−72%) | 44.5 (+13%) |
| C++ loops (Homebrew clang 23.1.4) | 15.2 (+78%) | 15.2 (−77%) | – | 160.3 (−40%) | – |
| C++ arrays x8 (Homebrew clang 23.1.4) | 9.2 (+8%) | 18.0 (−73%) | 2,596 (−25%) | 75.8 (−72%) | 46.6 (+19%) |
| C++ vectors x4 (Homebrew clang 23.1.4) | 7.8 (−8%) | 15.6 (−76%) | 3,093 (−11%) | 69.9 (−74%) | 34.5 (−12%) |
| C++ vectors x8 (Homebrew clang 23.1.4) | 8.4 (−2%) | 15.8 (−76%) | 2,347 (−33%) | 66.0 (−75%) | 43.4 (+11%) |
| ISPC neon-i32x4 | 7.5 (−12%) | 16.1 (−76%) | 3,132 (−10%) | 68.8 (−74%) | 32.8 (−16%) |
| ISPC neon-i32x8 | 8.4 (−2%) | 15.6 (−76%) | 2,315 (−33%) | 63.9 (−76%) | 42.3 (+8%) |

The fastest version in each language, and its difference from the fastest one in Rust:

| Kernel | Engine | Rust | C++ | ISPC |
| --- | ---: | ---: | ---: | ---: |
| `noise-near` | 8.5 | 7.9, NEON x4 | 7.8 (−1%), vectors x4, Homebrew clang 23.1.4 | 7.5 (−5%), neon-i32x4 |
| `noise-far` | 66.1 | 15.2, loops | 15.2 (0%), loops, Homebrew clang 23.1.4 | 15.6 (+3%), neon-i32x8 |
| `march` | 3,476 | 2,328, NEON x8 | 2,347 (+1%), vectors x8, Homebrew clang 23.1.4 | 2,315 (−1%), neon-i32x8 |
| `particles` | 267.8 | 64.5, NEON x8 | 66.0 (+2%), vectors x8, Homebrew clang 23.1.4 | 63.9 (−1%), neon-i32x8 |
| `density` | 39.2 | 34.9, NEON x4 | 34.5 (−1%), vectors x4, Homebrew clang 23.1.4 | 32.8 (−6%), neon-i32x4 |

Instructions per item:

| Version | `noise-near` | `noise-far` | `march` | `particles` | `density` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Engine | 40.8 | 314.1 | 13,965 | 1,162 | 151.7 |
| Rust loops | 62.5 | 62.5 | – | 824.9 | – |
| Rust arrays x4 | 60.4 | 73.9 | 16,928 | 330.5 | 166.9 |
| Rust arrays x8 | 51.5 | 71.5 | 9,837 | 321.4 | 284.2 |
| Rust NEON x4 | 37.3 | 64.2 | 10,568 | 298.0 | 123.1 |
| Rust NEON x8 | 42.6 | 69.1 | 9,553 | 296.0 | 190.0 |
| C++ loops (Apple clang 21.0.0) | 65.5 | 65.5 | – | 811.1 | – |
| C++ arrays x8 (Apple clang 21.0.0) | 47.3 | 78.1 | 9,804 | 379.5 | 286.6 |
| C++ vectors x4 (Apple clang 21.0.0) | 38.6 | 69.0 | 10,141 | 310.1 | 125.8 |
| C++ vectors x8 (Apple clang 21.0.0) | 42.3 | 69.4 | 9,318 | 324.0 | 178.2 |
| C++ loops (Homebrew clang 23.1.4) | 62.5 | 62.5 | – | 823.1 | – |
| C++ arrays x8 (Homebrew clang 23.1.4) | 45.1 | 72.3 | 9,547 | 369.7 | 188.8 |
| C++ vectors x4 (Homebrew clang 23.1.4) | 38.4 | 65.3 | 9,722 | 290.8 | 124.1 |
| C++ vectors x8 (Homebrew clang 23.1.4) | 41.6 | 65.7 | 8,967 | 298.6 | 173.0 |
| ISPC neon-i32x4 | 37.4 | 68.2 | 9,273 | 286.2 | 128.1 |
| ISPC neon-i32x8 | 40.9 | 65.5 | 8,769 | 285.7 | 181.6 |

### Bits

`check` compares 31,825,128 results with the engine: the inputs of the benchmark, calls of 1 to 17 items, inputs with infinities, NaN, the largest numbers and rays without a length, and three more frames of the shore. All versions that do not fuse have the bits of the engine.

With fused products and sums, eight lanes take 6% to 12% fewer cycles, but many results change:

| Kernel | C++ vectors x8, cycles | Results that change | Largest change | ISPC neon-i32x8, cycles | Results that change | Largest change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `noise-near` | −12% | 15.18% | 1.8e−7 | −12% | 15.18% | 1.8e−7 |
| `noise-far` | −7% | 56.63% | 2.4e−6 | −6% | 56.64% | 2.4e−6 |
| `march` | −10% | 72.14% | 5.3e−3 | −9% | 72.20% | 5.3e−3 |
| `particles` | −9% | 36.34% | 2.4e−7 | −7% | 36.34% | 2.4e−7 |
| `density` | −9% | 25.07% | 5.0e−7 | −9% | 25.10% | 5.0e−7 |

The largest change is that of a single number. In `march` this is a length in meters or a part of the normal. Every ray still hits the same surface.

### Calls

A call costs about two cycles, no matter which language it goes to:

| Cycles per call | No call | Rust, not inlined | C++ | ISPC |
| --- | ---: | ---: | ---: | ---: |
| An empty function | 1.03 | 3.02 | 3.02 | 3.02 |

Marching in calls of 8 rays instead of all 230,400 at once costs at most 1.6%. To turn the rays and hits of the engine into arrays and back takes 6 cycles per ray, and the march itself more than 2,300.

### In the engine

We put the kernels into copies of the engine at `145e664` and rendered the two built-in scenes. Every file kept its bytes.

The ray march is about 80% of the work of the shore. Medians of the CPU time over 12 alternating runs, and of the difference in cycles:

| March of the shore | 640×360, 1 thread | Cycles | 480×270, frame 420, 3 samples, 1 thread | Cycles | 1920×1080, 11 threads | Cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine at `145e664` | 258 ms |  | 440 ms |  | 3,200 ms |  |
| The engine again, functions in another order | 258 ms | −0.05% | 441 ms | +0.02% | 3,202 ms | −0.21% |
| Rust NEON x8 | 189 ms | −26.88% | 302 ms | −31.27% | 2,321 ms | −25.89% |
| Rust arrays x8, no `unsafe` | 205 ms | −20.77% | 330 ms | −24.97% | 2,490 ms | −19.98% |
| C++ vectors, Homebrew clang 23.1.4 | 190 ms | −26.55% | 304 ms | −30.98% | 2,290 ms | −25.75% |
| C++ vectors, Apple clang 21.0.0 | 193 ms | −25.38% | 310 ms | −29.66% | 2,327 ms | −24.68% |
| ISPC `neon-i32x8` | 188 ms | −27.01% | 302 ms | −31.51% | 2,281 ms | −26.31% |
| ISPC `neon-i32x4` | 239 ms | −7.64% | 393 ms | −10.66% | 2,834 ms | −5.69% |
| For comparison: the engine since #104, Rust without `unsafe` | 138 ms | −46.75% | 214 ms | −51.27% | 1,743 ms | −44.78% |

Rust NEON, Homebrew's clang and ISPC with eight lanes end up at the same speed. The last row does less work instead: since [#104](https://github.com/tuzuminami/symplect3d/pull/104), the engine reads its noise from tables and leaves out rays that cannot hit anything.

The clouds are about 40% of the work of the pole. Medians of 20 runs with one thread and 12 with eleven:

| Clouds of the pole | 640×360, 1 thread | Cycles | 480×270, frame 420, 3 samples, 1 thread | Cycles | 1920×1080, 11 threads | Cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Engine at `145e664` | 117 ms |  | 166 ms |  | 1,468 ms |  |
| The engine again, functions in another order | 117 ms | +0.06% | 167 ms | +0.03% | 1,468 ms | +0.00% |
| Rust NEON x4 | 113 ms | −3.21% | 160 ms | −3.66% | 1,418 ms | −3.25% |
| Rust NEON x4, inlined | 113 ms | −3.15% | 160 ms | −4.02% | 1,424 ms | −3.06% |
| C++ vectors x4, Homebrew clang 23.1.4 | 112 ms | −4.17% | 158 ms | −5.42% | 1,415 ms | −3.66% |
| ISPC `neon-i32x4` | 112 ms | −4.27% | 157 ms | −5.73% | 1,418 ms | −3.44% |

The engine asks for the density of 16 or 4 points at a time, not 1,024 as `bench` does, so the start of the function counts. Our first version in Rust took slices of any length. In each call it worked out their common length and stored its constants on the stack. It was 1.5% to 1.8% slower than the one in the table, which takes arrays of a fixed length.

## Why

- **Engine and wide Rust.** The engine computes the boulders, the swell and the surface of a hit one ray at a time, and the wind one particle at a time. The wide versions keep them in lanes: a ray takes 9,553 instructions instead of 13,965. `noise-near` and `density` already use four lanes in the engine, so little is left there.
- **Rust, C++ and ISPC.** As long as four points stay in their cells of the noise, `noise-near` takes 114 instructions for them in Rust, 119 in C++ and 117 in ISPC, and 88 of these are the same arithmetic. rustc, Homebrew's clang and ispc even load the same LLVM library here. What differs is the choice of registers, the order of instructions and which loops are unrolled. Apple's clang has an LLVM of its own. With vector types it needs up to 14% more cycles than Homebrew's.
- **ISPC with four lanes** is 5% to 6% ahead in `noise-near` and `density`, but not with fewer instructions. Its machine code for `density` has 83 instructions that store a vector on the stack, against 331 in Rust and 313 in C++. We assume that this is the reason. Unrolling the loop over the octaves in ISPC, or keeping it in Rust and C++, did not help.
- **Four lanes or eight.** A register of an M3 holds four lanes, so eight lanes are pairs of registers. Pairs help the ray march. Each step depends on the one before it, and the processor can work on one half while the other waits. They hurt in the clouds, because one of eight points leaves its cell of the noise more often than one of four, and then all eight are hashed again.
- **Arrays.** LLVM does not turn every loop over an array into one vector instruction. In `noise-near`, the version with arrays of four moves single lanes and needs 208 instructions where NEON needs 114.
- **Loops** over single points do not remember the cells of the last point. They lose where points are close together and win slightly where they are not.

How a kernel is written matters more than its language. Differences of 8% to 20% that we first saw between the languages went away after these changes:

| Change | Cycles |
| --- | --- |
| Rust: incomplete groups of points outside of the loop, `#[cold]` for entering a new cell | `noise-near` −9% with NEON x4 |
| C++: no `cold` there, because clang then optimizes the function for size | `march` −20% to −22%, `noise-near` −18% to −21% |
| ISPC: one comparison with the first lane instead of `reduce_equal` twice | `march` −3% to −4% |
| ISPC: the minimum of all lanes instead of `all`, only for eight lanes on NEON | `march` −7%, but slower with four lanes |
| ISPC: `foreach` over the groups of points | `density` −12% to −14% |
| All three: both octaves of a gust written out | `particles` −3% to −20%, but +6% with eight lanes and Apple's clang |

## Limits

- These numbers come from one computer. The versions for x86-64 compile but have not been run. AVX2 and AVX-512 have registers for 8 and 16 lanes, and ISPC builds for several instruction sets at once. We would look at this again if a scene took at least 2% fewer cycles there than with Rust of the same width.
- All versions take the same steps. We did not look for an algorithm that suits one of the languages better.
- ISPC can also start threads (`launch`) and target GPUs from Intel. We tried neither.
