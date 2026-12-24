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

On 24 December 2026, rfft used less time than RealFFT by more than 3% in all 84 original comparisons. That covers 21 lengths in each precision on each host. Another 17 lengths added 65 wins and three ties. The same benchmark and Rust wrapper were used throughout tuning. These are development measurements on shared hosts. Both sets informed optimization, so neither is a blind test.

The tests used Blood 0.0.22, Clang 23.1.8, Rust 1.101.0 with LLVM 23.1.8, Python 3.15.3 and NumPy 2.5.5. The Intel Core Ultra 9 275HX ran Arch Linux with the one-dimensional benchmark pinned to logical CPU 4. The Apple M4 Pro Mac mini ran macOS 27.2.1 with the macOS 27.2 SDK and default scheduling.

For each implementation we pool the measured batches for a given host, size and precision, take the median time per pair, then compare those two medians. A tie means the Blood time is within 3% of Rust's. This margin describes a practical difference. It gives no statistical confidence guarantee.

| Host | Precision | Original wins | Original ties | Extra wins | Extra ties | Rust wins across both |
|---|---|---:|---:|---:|---:|---:|
| Intel 275HX | f32 | 21 | 0 | 15 | 2 | 0 |
| Intel 275HX | f64 | 21 | 0 | 16 | 1 | 0 |
| Apple M4 Pro | f32 | 21 | 0 | 17 | 0 | 0 |
| Apple M4 Pro | f64 | 21 | 0 | 17 | 0 | 0 |

The original suite ran five fresh processes with eight measured batches each. All 420 per-process median comparisons also favored Blood. The extra suite ran three fresh processes with six measured batches each. The following commands reproduce the suites from the repository root. Use a fresh directory for each host.

```bash
out=$(mktemp -d)
mkdir "$out/base"
git archive 260aaf9 | tar -x -C "$out/base"
runner=(python3 scripts/bench.py)
if [[ $(uname -s) == Linux ]]; then
    runner=(taskset -c 4 python3 scripts/bench.py)
fi
for i in 1 2 3 4 5; do
    "${runner[@]}" --baseline "$out/base" --rounds 8 --json "$out/main-$i.json"
done
for i in 1 2 3; do
    "${runner[@]}" --rounds 6 --json "$out/extra-$i.json" \
        --sizes 96 175 257 448 509 1120 1152 1440 2000 3072 3528 4410 8191 22050 88200 131072 524288
done
```

The baseline adds the original f64 power-of-two implementation as a third participant where applicable. Selected original measurements follow in microseconds per normalized pair. Lower is faster.

| Host | Real points | rfft f32 | RealFFT f32 | rfft f64 | RealFFT f64 |
|---|---:|---:|---:|---:|---:|
| Intel 275HX | 64 | 0.053 | 0.071 | 0.066 | 0.091 |
| Intel 275HX | 480 | 0.453 | 0.518 | 0.569 | 0.836 |
| Intel 275HX | 997 | 4.734 | 6.909 | 5.997 | 14.603 |
| Intel 275HX | 1,000 | 1.079 | 1.901 | 1.331 | 2.352 |
| Intel 275HX | 1,536 | 1.514 | 1.672 | 1.946 | 2.673 |
| Intel 275HX | 1,920 | 2.021 | 2.297 | 2.659 | 3.477 |
| Intel 275HX | 4,093 | 22.512 | 57.761 | 29.413 | 89.379 |
| Intel 275HX | 4,096 | 4.390 | 5.006 | 6.158 | 7.944 |
| Intel 275HX | 44,100 | 89.853 | 102.956 | 123.855 | 134.510 |
| Intel 275HX | 48,000 | 71.578 | 84.398 | 107.237 | 146.200 |
| Intel 275HX | 65,537 | 330.840 | 541.323 | 455.424 | 1,175.442 |
| Intel 275HX | 262,144 | 456.806 | 512.934 | 911.196 | 951.160 |
| Apple M4 Pro | 64 | 0.058 | 0.071 | 0.085 | 0.092 |
| Apple M4 Pro | 480 | 0.455 | 0.938 | 0.775 | 1.201 |
| Apple M4 Pro | 997 | 4.841 | 12.571 | 8.016 | 24.179 |
| Apple M4 Pro | 1,000 | 1.070 | 4.654 | 1.883 | 5.693 |
| Apple M4 Pro | 1,536 | 1.527 | 2.452 | 2.681 | 3.489 |
| Apple M4 Pro | 1,920 | 2.016 | 4.867 | 3.584 | 6.934 |
| Apple M4 Pro | 4,093 | 23.042 | 63.934 | 39.607 | 118.769 |
| Apple M4 Pro | 4,096 | 4.298 | 6.999 | 8.092 | 10.667 |
| Apple M4 Pro | 44,100 | 88.592 | 296.060 | 173.020 | 375.197 |
| Apple M4 Pro | 48,000 | 76.818 | 304.749 | 140.973 | 414.905 |
| Apple M4 Pro | 65,537 | 309.144 | 1,457.175 | 555.978 | 2,099.403 |
| Apple M4 Pro | 262,144 | 459.615 | 700.062 | 868.526 | 1,186.620 |

The smallest original lead was 4.2% less time for 262,144 points in f64 on Intel. The mixed-radix implementation keeps values in SIMD lanes between stages, and the prime path folds both components into one real convolution. These changes reduce data movement and arithmetic for different classes of lengths. The measurements include the cost of normalization in both libraries. They cannot attribute the difference to language features alone.

### Close results

All three ties were on Intel. Ratios here are Blood time divided by Rust time, so values below one favor Blood. Results in the last column use a separate longer run and leave the original classification unchanged.

| Real points | Precision | rfft µs | RealFFT µs | Three process ratios | Longer run ratio |
|---:|---|---:|---:|---|---:|
| 448 | f32 | 0.447 | 0.455 | 0.983, 0.981, 0.981 | 0.962 |
| 3,528 | f32 | 4.729 | 4.738 | 1.002, 1.020, 0.997 | 0.999 |
| 524,288 | f64 | 2,355.102 | 2,425.935 | 0.931, 1.035, 1.033 | 0.976 |

Across the ten repeat measurements, seven favored Blood by more than 3% and three were within the tie margin. The 448-point f32 case moved into the win column. The 3,528-point f64 case moved the other way, from 11.9% less time to 1.8% less. At 524,288 points in f64, individual process ratios ranged from 0.939 to 1.038. The variation makes a reliable lead difficult to establish there.

On Intel, use seven fresh processes and a higher point budget to reproduce the follow-up. The harness still caps a batch at 4,096 pairs.

```bash
for i in 1 2 3 4 5 6 7; do
    "${runner[@]}" --rounds 8 --points 8388608 --sizes 448 3528 22050 262144 524288 --json "$out/recheck-$i.json"
done
```

## Parallel grids

```sh
python3 scripts/grid_bench.py
```

This benchmark runs five rounds per worker limit and checks that checksums agree. Times are median milliseconds for one double-precision forward transform with a warmed plan. Worker counts are upper bounds. The grid benchmark uses default scheduling on both machines.

| Host | Real grid | Serial | Two workers | Eight workers |
|---|---:|---:|---:|---:|
| Intel 275HX | 256 × 256 | 0.094 | 0.147 | 0.077 |
| Intel 275HX | 1,000 × 1,000 | 2.862 | 3.614 | 1.321 |
| Intel 275HX | 1,024 × 1,024 | 2.463 | 3.069 | 1.142 |
| Intel 275HX | 128 × 128 × 128 | 7.640 | 10.192 | 4.552 |
| Apple M4 Pro | 256 × 256 | 0.119 | 0.110 | 0.113 |
| Apple M4 Pro | 1,000 × 1,000 | 2.901 | 1.748 | 0.598 |
| Apple M4 Pro | 1,024 × 1,024 | 2.373 | 1.768 | 0.670 |
| Apple M4 Pro | 128 × 128 × 128 | 7.228 | 4.818 | 1.799 |

Scheduling and copying can outweigh the savings at low worker counts. Measure the actual shape and target hardware before choosing a plan. These grid comparisons cover rfft only.
