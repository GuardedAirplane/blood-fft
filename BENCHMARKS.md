# Reproducing the measurements

Use Blood 0.0.22 and Python 3. Run [the verification suite](check-work.sh) before timing. The Rust comparator uses Cargo, stable Rust and the checked-in benchmark lockfile. Rust and NumPy are development tools, never dependencies of the Blood package.

## One-dimensional transforms

```sh
python3 scripts/bench.py --json timings.json
python3 scripts/bench.py --rounds 12 --points 4194304 --sizes 480 997 4096 44100 48000
```

The harness builds a clean consumer with full link-time optimization and the native [Rust comparator](bench/rust/src/lib.rs) with target CPU features, thin LTO, one code generation unit, RealFFT 3.5.1 and RustFFT 6.4.1. To include an earlier f64 power-of-two package, pass its source directory with `--baseline`. On Linux a fixed CPU affinity can reduce scheduling noise. Run several fresh processes and retain all observations.

One iteration performs a forward transform, reads a changing bin, performs a normalized inverse, then perturbs one input sample. The plans, buffers and scratch space are ready before timing begins. Rust normalizes in a separate pass using its standard RealFFT API. The result measures the complete normalized pair under these conventions. It does not isolate the cost of a single direction or measure planning latency.

The benchmark rotates implementation order and discards two warm-up batches. Each JSON entry records precision, size, pair count, round index, then elapsed nanoseconds per pair and a checksum by implementation. The aggregate checksum catches gross errors only. The [reference suite](scripts/reference.py) compares individual bins against NumPy using random data, impulses and independently generated spectra.

### Development snapshot

An Intel Core Ultra 9 275HX on Arch Linux ran three fresh processes pinned to CPU 4, eight measured batches per process per case, with the default point budget. Rust was 1.100.1. Each number below is a median of 24 samples in microseconds per normalized pair. The host was shared.

| Real points | rfft f32 | RealFFT f32 | rfft f64 | RealFFT f64 |
|---:|---:|---:|---:|---:|
| 480 | 1.208 | 0.536 | 1.287 | 0.843 |
| 997 | 12.726 | 6.837 | 14.684 | 13.305 |
| 4,093 | 55.752 | 59.110 | 73.690 | 84.809 |
| 4,096 | 4.508 | 5.003 | 6.342 | 7.966 |
| 44,100 | 222.969 | 112.292 | 263.961 | 145.017 |
| 48,000 | 185.280 | 88.772 | 230.001 | 152.130 |
| 65,537 | 798.224 | 560.778 | 1,196.205 | 1,231.672 |

Using a descriptive 3% tie margin, rfft won 13 of 21 single-precision comparisons and 12 of 21 double-precision comparisons. Two double-precision results fell within the tie margin. Mixed-radix lengths, including 480, 1,536, 1,920, 44,100 and 48,000, remain important optimization targets. These results do not establish universal performance superiority. The baseline was the original f64 implementation at commit `260aaf9`.

## Parallel grids

```sh
python3 scripts/grid_bench.py
```

This benchmark runs five rounds per worker limit with the same input and compares checksums. Times are median milliseconds for one double-precision forward transform with a warmed plan. The worker count is a limit, and the task runtime may schedule fewer workers.

| Host | Real grid | Serial | Two workers | Eight workers |
|---|---:|---:|---:|---:|
| Intel 275HX | 256 × 256 | 0.102 | 0.146 | 0.078 |
| Intel 275HX | 1,024 × 1,024 | 2.461 | 3.226 | 1.350 |
| Intel 275HX | 128 × 128 × 128 | 8.139 | 11.006 | 5.908 |
| Apple M4 Pro | 256 × 256 | 0.114 | 0.117 | 0.110 |
| Apple M4 Pro | 1,024 × 1,024 | 2.269 | 1.937 | 0.731 |
| Apple M4 Pro | 128 × 128 × 128 | 7.180 | 4.836 | 1.977 |

Scheduling and copying can outweigh the savings at low worker counts. Measure the actual shape and target hardware before choosing a plan. The Apple measurements compare serial and parallel rfft only.
