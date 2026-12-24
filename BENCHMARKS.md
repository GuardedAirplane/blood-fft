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

On 24 December 2026, rfft took more than 3% less time than RealFFT in all 152 comparisons. This covers 21 original and 17 additional lengths in two precisions on two hosts. The same benchmark and Rust wrapper were used throughout tuning. These are development measurements on shared hosts. Both sets informed optimization, so neither is a blind test.

The tests used Blood 0.0.22, Clang 23.1.8, Rust 1.101.0 with LLVM 23.1.8, Python 3.15.3 and NumPy 2.5.5. The Intel Core Ultra 9 275HX ran Arch Linux with the one-dimensional benchmark pinned to logical CPU 4. The Apple M4 Pro Mac mini ran macOS 27.2.1 with the macOS 27.2 SDK and default scheduling.

For each implementation we pool the measured batches for a given host, size and precision, take the median time per pair, then compare those two medians. A tie means the Blood time is within 3% of Rust's. This margin describes a practical difference. It gives no statistical confidence guarantee.

| Host | Precision | Original wins | Original ties | Extra wins | Extra ties | Rust wins across both |
|---|---|---:|---:|---:|---:|---:|
| Intel 275HX | f32 | 21 | 0 | 17 | 0 | 0 |
| Intel 275HX | f64 | 21 | 0 | 17 | 0 | 0 |
| Apple M4 Pro | f32 | 21 | 0 | 17 | 0 | 0 |
| Apple M4 Pro | f64 | 21 | 0 | 17 | 0 | 0 |

The original suite ran five fresh processes with eight measured batches each. The extra suite ran three fresh processes with six measured batches each. Across both suites, all 624 per-process median comparisons also cleared the 3% margin. The following commands reproduce the suites from the repository root. Use a fresh directory for each host.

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
| Intel 275HX | 64 | 0.053 | 0.072 | 0.066 | 0.080 |
| Intel 275HX | 480 | 0.441 | 0.508 | 0.580 | 0.859 |
| Intel 275HX | 997 | 4.915 | 6.841 | 5.810 | 14.539 |
| Intel 275HX | 1,000 | 0.961 | 1.903 | 1.344 | 2.442 |
| Intel 275HX | 1,536 | 1.549 | 1.705 | 1.950 | 2.800 |
| Intel 275HX | 1,920 | 1.954 | 2.326 | 2.666 | 3.550 |
| Intel 275HX | 4,093 | 23.003 | 57.554 | 29.552 | 87.610 |
| Intel 275HX | 4,096 | 4.459 | 4.929 | 5.916 | 7.211 |
| Intel 275HX | 44,100 | 80.687 | 105.626 | 127.042 | 135.326 |
| Intel 275HX | 48,000 | 65.695 | 84.310 | 107.479 | 148.465 |
| Intel 275HX | 65,537 | 334.687 | 546.943 | 456.589 | 1,192.264 |
| Intel 275HX | 262,144 | 471.084 | 521.448 | 835.630 | 960.328 |
| Apple M4 Pro | 64 | 0.058 | 0.072 | 0.085 | 0.092 |
| Apple M4 Pro | 480 | 0.463 | 0.960 | 0.779 | 1.216 |
| Apple M4 Pro | 997 | 4.891 | 12.795 | 8.048 | 24.426 |
| Apple M4 Pro | 1,000 | 1.084 | 4.743 | 1.876 | 5.830 |
| Apple M4 Pro | 1,536 | 1.544 | 2.485 | 2.664 | 3.486 |
| Apple M4 Pro | 1,920 | 2.049 | 4.960 | 3.562 | 6.948 |
| Apple M4 Pro | 4,093 | 23.405 | 65.433 | 39.784 | 118.875 |
| Apple M4 Pro | 4,096 | 4.322 | 7.092 | 8.168 | 10.672 |
| Apple M4 Pro | 44,100 | 90.303 | 301.142 | 175.258 | 377.525 |
| Apple M4 Pro | 48,000 | 78.600 | 311.013 | 141.101 | 418.734 |
| Apple M4 Pro | 65,537 | 317.387 | 1,530.689 | 567.242 | 2,176.035 |
| Apple M4 Pro | 262,144 | 463.599 | 706.016 | 868.750 | 1,193.854 |

The closest pooled result was 96 points in f32 on Intel, where Blood used 4.9% less time. Timing differences include the cost of normalization, the choice of algorithms and the layouts of the two libraries. They cannot be attributed to the language alone.

### Testing the previous ties

In commit `5181a3c`, three Intel comparisons fell within the 3% tie margin. In the new extra suite, the elapsed time reductions relative to Rust were 17.5% at 448 points in f32, 15.9% at 3,528 points in f32 and 19.0% at 524,288 points in f64.

A second experiment ran the prior Blood code, current Blood code and Rust in each of seven fresh processes on the same Intel core. Each process shuffled the five cases and all six execution orders, discarded two warm-ups and measured each order twice. We used the same [timed functions](scripts/bench.py) with an 8,388,608-point budget, capped at 4,096 pairs per batch. This gives 84 measured batches per case. The extra two cases check the other precision at 3,528 points and a nearby mixed-radix size. This experiment is separate from the 152-comparison suite.

| Points | Type | Prior µs | Current µs | Rust µs | Time saved vs Rust | Range across seven processes |
|---:|---|---:|---:|---:|---:|---:|
| 448 | f32 | 0.459 | 0.408 | 0.478 | 14.7% | 12.4–16.0% |
| 3,528 | f32 | 4.902 | 3.921 | 4.754 | 17.5% | 15.9–18.8% |
| 524,288 | f64 | 2,400.176 | 1,990.687 | 2,564.525 | 22.4% | 18.0–29.3% |
| 3,528 | f64 | 6.322 | 6.433 | 7.053 | 8.8% | 7.1–22.8% |
| 1,152 | f32 | 1.175 | 1.151 | 1.253 | 8.1% | 5.7–12.2% |

All three previous ties cleared the margin in all seven processes. The new code used 11.2%, 20.0% and 17.1% less time than the old Blood code in those cases. The f64 control at 3,528 points took 1.8% more time than the prior implementation.

The f32 radix-seven butterfly processes both halves of a packet in eight lanes when the coefficient is real. Large power-of-two real transforms on Linux visit the opening permutation in tiles. Their forward transform writes the final butterfly directly into the spectrum. The earlier sequential traversal and separate real split remain faster on the M4 Pro. Blood 0.0.22 exposes a compile-time OS test without additional host grants, so the selection is by target OS. For Linux on other architectures, measure before assuming a gain.

A separate M4 Pro run compared both revisions and Rust in seven processes, with the same order rotation and a 4,194,304-point budget. At 131,072 and 524,288 points the new and earlier Blood times were within 0.3% of each other in both precisions. At 8,192 points in f32 the pooled times both rounded to 9.765 µs, with variation between processes. This smaller transform uses the same algorithm in both revisions.

To reproduce the three-way comparison, continue from the earlier shell commands. Use `--large` for the Mac power-of-two checks. The script shuffles the build and execution orders using the process number as its seed. In each case take the median of all 84 times per implementation before computing percentage changes.

```bash
mkdir "$out/previous"
git archive 5181a3c | tar -x -C "$out/previous"
paired=(python3 scripts/paired.py)
if [[ $(uname -s) == Linux ]]; then
    paired=(taskset -c 4 python3 scripts/paired.py)
else
    paired+=(--large)
fi
for i in 1 2 3 4 5 6 7; do
    "${paired[@]}" "$out/previous" "$out/paired-$i.json" "$i"
done
```

## Parallel grids

```sh
python3 scripts/grid_bench.py
```

This benchmark runs five rounds per worker limit and checks that checksums agree. Times are median milliseconds for one double-precision forward transform with a warmed plan. Worker counts are upper bounds. The grid benchmark uses default scheduling on both machines.

| Host | Real grid | Serial | Two workers | Eight workers |
|---|---:|---:|---:|---:|
| Intel 275HX | 256 × 256 | 0.097 | 0.127 | 0.075 |
| Intel 275HX | 1,000 × 1,000 | 3.460 | 4.058 | 1.033 |
| Intel 275HX | 1,024 × 1,024 | 2.583 | 3.103 | 1.484 |
| Intel 275HX | 128 × 128 × 128 | 8.086 | 11.082 | 5.333 |
| Apple M4 Pro | 256 × 256 | 0.119 | 0.107 | 0.114 |
| Apple M4 Pro | 1,000 × 1,000 | 2.882 | 1.780 | 0.608 |
| Apple M4 Pro | 1,024 × 1,024 | 2.327 | 1.714 | 0.688 |
| Apple M4 Pro | 128 × 128 × 128 | 7.669 | 5.298 | 2.010 |

Scheduling and copying can outweigh the savings at low worker counts. Measure the actual shape and target hardware before choosing a plan. These grid comparisons cover rfft only.
