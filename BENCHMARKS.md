# Reproducing the measurements

Use Blood 0.0.22 and Python 3. Run [the verification suite](check-work.sh) before timing. The Rust comparator uses Cargo, Rust 1.101.0 and the checked-in benchmark lockfile. Rust and NumPy are development tools, never dependencies of the Blood package.

## One-dimensional transforms

```sh
python3 scripts/bench.py --json timings.json
python3 scripts/bench.py --rounds 12 --points 4194304 --sizes 480 997 4096 44100 48000
```

The harness builds a clean consumer with full link-time optimization and the native [Rust comparator](bench/rust/src/lib.rs) with target CPU features, thin LTO, one code generation unit, RealFFT 3.5.1 and RustFFT 6.4.1. To include an earlier f64 power-of-two package, pass its source directory with `--baseline`. On Linux a fixed CPU affinity can reduce scheduling noise. Run several fresh processes and retain all observations.

One iteration performs a forward transform, reads a changing bin, performs a normalized inverse, then perturbs one input sample. The plans, buffers and scratch space are ready before timing begins. Rust normalizes in a separate pass using its standard RealFFT API. The result measures the complete normalized pair under these conventions. It does not isolate the cost of a single direction or measure planning latency.

The benchmark rotates implementation order and discards two warm-up batches. Each JSON entry records precision, size, pair count, round index, then elapsed nanoseconds per pair and a checksum by implementation. The aggregate checksum catches gross errors only. The [reference suite](scripts/reference.py) compares individual bins against NumPy using random data, impulses and independently generated spectra.

### Development snapshot

The 24 December 2026 tests used Blood 0.0.22, Clang 23.1.8, Rust 1.101.0 with LLVM 23.1.8, Python 3.15.3 and NumPy 2.5.5. The Intel Core Ultra 9 275HX ran Arch Linux with the benchmark pinned to logical CPU 4. The Apple M4 Pro Mac mini ran macOS 27.2.1 with the macOS 27.2 SDK and default scheduling. Both hosts were shared. The original power-of-two f64 implementation at commit `260aaf9` was included as a third implementation where applicable.

Each host ran three fresh processes with eight measured batches per size and precision per process at the default point budget. Times shown are medians across 24 batches in microseconds per normalized pair. A tie means Blood elapsed time was within 3% of Rust. This descriptive margin is independent of statistical uncertainty. Small leads can change across runs.

| Host | Precision | Blood wins | Ties | Rust wins |
|---|---|---:|---:|---:|
| Intel 275HX | f32 | 13 | 0 | 8 |
| Intel 275HX | f64 | 13 | 2 | 6 |
| Apple M4 Pro | f32 | 17 | 1 | 3 |
| Apple M4 Pro | f64 | 19 | 0 | 2 |

| Host | Real points | rfft f32 | RealFFT f32 | rfft f64 | RealFFT f64 |
|---|---:|---:|---:|---:|---:|
| Intel 275HX | 480 | 1.211 | 0.520 | 1.272 | 0.830 |
| Intel 275HX | 997 | 12.775 | 6.887 | 13.749 | 13.391 |
| Intel 275HX | 4,093 | 55.178 | 58.718 | 67.690 | 90.442 |
| Intel 275HX | 4,096 | 4.640 | 5.171 | 6.204 | 7.862 |
| Intel 275HX | 44,100 | 221.456 | 105.267 | 260.123 | 140.211 |
| Intel 275HX | 48,000 | 182.603 | 90.388 | 228.502 | 152.605 |
| Intel 275HX | 65,537 | 800.719 | 559.117 | 1184.599 | 1270.619 |
| Apple M4 Pro | 480 | 1.233 | 0.953 | 1.444 | 1.219 |
| Apple M4 Pro | 997 | 12.382 | 12.580 | 18.135 | 24.090 |
| Apple M4 Pro | 4,093 | 58.221 | 64.303 | 90.593 | 118.711 |
| Apple M4 Pro | 4,096 | 4.300 | 7.055 | 7.882 | 10.580 |
| Apple M4 Pro | 44,100 | 226.060 | 298.883 | 281.523 | 376.610 |
| Apple M4 Pro | 48,000 | 191.698 | 305.648 | 253.849 | 417.936 |
| Apple M4 Pro | 65,537 | 797.525 | 1461.817 | 1291.087 | 2115.053 |

The power-of-two path uses packet operations and dedicated kernels. General lengths can instead pay for scalar butterflies, permutation and extra passes over scratch buffers. Prime lengths may run a padded convolution. The paired measurements include all these effects and normalization. They do not isolate a language, a compiler optimization or a specific bottleneck.

## Parallel grids

```sh
python3 scripts/grid_bench.py
```

This benchmark runs five rounds per worker limit and checks that checksums agree. Times are median milliseconds for one double-precision forward transform with a warmed plan. Worker counts are upper bounds. The grid benchmark uses default scheduling on both machines.

| Host | Real grid | Serial | Two workers | Eight workers |
|---|---:|---:|---:|---:|
| Intel 275HX | 256 × 256 | 0.097 | 0.164 | 0.083 |
| Intel 275HX | 1,000 × 1,000 | 5.083 | 5.605 | 1.782 |
| Intel 275HX | 1,024 × 1,024 | 3.643 | 3.906 | 1.843 |
| Intel 275HX | 128 × 128 × 128 | 9.610 | 13.352 | 6.019 |
| Apple M4 Pro | 256 × 256 | 0.112 | 0.110 | 0.112 |
| Apple M4 Pro | 1,000 × 1,000 | 3.552 | 2.088 | 0.675 |
| Apple M4 Pro | 1,024 × 1,024 | 2.264 | 1.696 | 0.662 |
| Apple M4 Pro | 128 × 128 × 128 | 7.107 | 4.562 | 1.788 |

Scheduling and copying can outweigh the savings at low worker counts. Measure the actual shape and target hardware before choosing a plan. These grid comparisons cover rfft only.
