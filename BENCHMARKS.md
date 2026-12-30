# Reproducing the measurements

Start with [v0.4.3 on Blood 0.0.25](docs/blood-025.md). See the [v0.4.2 row and batch results](docs/row-performance.md) and [v0.4.1 CPU measurements](docs/roofline.md), both on Blood 0.0.23. The [earlier comparisons](docs/performance-041.md) and [regression checks](#v041-regression-checks) use Blood 0.0.22. See [CPU and WebAssembly results](docs/portability-results.md) for v0.2.0. For version 0.1.0 see [planner measurements](docs/planning.md). For the earlier multi-library suite, see [native comparisons and graphs](docs/comparisons.md) and the [build and measurement guide](bench/suite/README.md). The 38 historical lengths below were used during tuning and do not predict the broader results.

Use Blood 0.0.28 and Python 3. Run [the verification suite](check-work.sh) before timing. The Rust comparator uses Cargo, Rust 1.101.0 and the checked-in benchmark lockfile. Rust and NumPy are development tools, never dependencies of the Blood package.

## One-dimensional transforms

```sh
python3 scripts/bench.py --json timings.json
python3 scripts/bench.py --rounds 12 --points 4194304 --sizes 480 997 4096 44100 48000
```

The harness builds a clean consumer with full link-time optimization and the native [Rust comparator](bench/rust/src/lib.rs) with target CPU features, thin LTO, one code generation unit, RealFFT 3.5.1 and RustFFT 6.4.1. To include an earlier f64 power-of-two package, pass its source directory with `--baseline`. On Linux a fixed CPU affinity can reduce scheduling noise. Run several fresh processes and retain all observations.

One iteration performs a forward transform, reads a changing bin, performs a normalized inverse, then perturbs one input sample. The plans, buffers and scratch space are ready before timing begins. Rust normalizes in a separate pass using its standard RealFFT API. The result measures the complete normalized pair under these conventions. It does not isolate the cost of a single direction or measure planning latency.

The benchmark rotates implementation order and discards two warm-up batches. Each JSON entry records precision, size, pair count, round index, then elapsed nanoseconds per pair and a checksum by implementation. New runs use the JSON key `fft`. The pre-rename results use `rfft`. The consumer harness reads the old package in its original namespace, including the f64-only fixture and both full revisions. The aggregate checksum catches gross errors only. The [reference suite](scripts/reference.py) compares individual bins against NumPy using random data, impulses and independently generated spectra.

### Historical development snapshot at `82aa65a`

On 24 December 2026, the original `rfft` package took more than 3% less time than RealFFT in all 152 comparisons. This covers 21 original and 17 additional lengths in two precisions on two hosts. The same benchmark and Rust wrapper were used throughout tuning. These are development measurements on shared hosts. Both sets informed optimization, so neither is a blind test.

The tests used Blood 0.0.22, Clang 23.1.8, Rust 1.101.0 with LLVM 23.1.8, Python 3.15.3 and NumPy 2.5.5. The Intel Core Ultra 9 275HX ran Arch Linux with the one-dimensional benchmark pinned to logical CPU 4. The Apple M4 Pro Mac mini ran macOS 27.2.1 with the macOS 27.2 SDK and default scheduling.

For each implementation we pool the measured batches for a given host, size and precision, take the median time per pair, then compare those two medians. A tie means the Blood time is within 3% of Rust's. This margin describes a practical difference. It gives no statistical confidence guarantee.

| Host | Precision | Original wins | Original ties | Extra wins | Extra ties | Rust wins across both |
|---|---|---:|---:|---:|---:|---:|
| Intel 275HX | f32 | 21 | 0 | 17 | 0 | 0 |
| Intel 275HX | f64 | 21 | 0 | 17 | 0 | 0 |
| Apple M4 Pro | f32 | 21 | 0 | 17 | 0 | 0 |
| Apple M4 Pro | f64 | 21 | 0 | 17 | 0 | 0 |

The original suite ran five fresh processes with eight measured batches each. The extra suite ran three fresh processes with six measured batches each. Across both suites, all 624 per-process median comparisons also cleared the 3% margin. The following commands run the same suites against the checkout in use. To reproduce the historical code, run them at `82aa65a`. Use a fresh directory for each host.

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

Scheduling and copying can outweigh the savings at low worker counts. Measure the actual shape and target hardware before choosing a plan. These historical grid comparisons cover the original `rfft` package at `82aa65a` only.

## Package migration checks

The comparison here uses `82aa65a` as the baseline. The 152-case result above belongs to that revision. These targeted checks cover the close cases, the large Linux traversal and the sequential Apple path after changing the package boundary. The FFT kernels and Rust implementation are shared with the preceding measurements. Hardware, tools and CPU policy match the historical snapshot.

Run the following in Bash. The harness copies the source of each revision into an isolated workspace, retaining its original package name. Use a disk-backed temporary directory for the builds.

```bash
out=$(mktemp -d)
mkdir "$out/before"
git archive 82aa65a | tar -x -C "$out/before"
run=(python3 scripts/paired.py)
if [[ $(uname -s) == Linux ]]; then
    run=(taskset -c 4 python3 scripts/paired.py)
fi
for i in 1 2 3; do
    "${run[@]}" "$out/before" "$out/close-$i.json" "$i"
    "${run[@]}" "$out/before" "$out/large-$i.json" "$i" --large
done
python3 scripts/grid_bench.py --source "$out/before"
python3 scripts/grid_bench.py
```

Each entry compares pooled median time per normalized pair, in microseconds. Each process ran the six possible orders twice after warm-up. We used three processes per set, with three additional Intel `--large` processes (seeds 4–6) to investigate variation. The 524,288-point f64 results below use the large set. The two sets have different pair counts.

| Host | Precision | Points | Before | fft | RealFFT |
|---|---|---:|---:|---:|---:|
| Intel | f32 | 448 | 0.40 | 0.41 | 0.49 |
| Intel | f32 | 3,528 | 3.87 | 3.94 | 4.64 |
| Intel | f32 | 131,072 | 228.03 | 229.55 | 248.92 |
| Intel | f64 | 131,072 | 347.59 | 358.32 | 439.04 |
| Intel | f32 | 524,288 | 1,114.20 | 1,127.99 | 1,233.50 |
| Intel | f64 | 524,288 | 2,090.26 | 2,076.90 | 2,793.64 |
| M4 Pro | f32 | 448 | 0.42 | 0.42 | 0.86 |
| M4 Pro | f32 | 3,528 | 4.36 | 4.30 | 12.37 |
| M4 Pro | f32 | 131,072 | 217.91 | 217.37 | 359.01 |
| M4 Pro | f64 | 131,072 | 406.79 | 407.21 | 649.94 |
| M4 Pro | f32 | 524,288 | 943.25 | 943.23 | 1,770.05 |
| M4 Pro | f64 | 524,288 | 1,795.28 | 1,800.54 | 2,881.03 |

All ten comparisons in each host's two sets retained a greater than 3% advantage over RealFFT. The largest pooled slowdown relative to the old package was 3.1% at Intel f64 131,072. Per-process changes there ranged from −0.1% to +4.6%. Taking the median of the 72 within-round ratios instead gave +1.2%. The M4 Pro pooled changes were within 1.6%. These small samples cannot exclude smaller regressions or establish Linux performance on other CPUs.

Grid latency was more sensitive to scheduling. Separate Intel runs initially showed up to 44% slower serial times. We rechecked the four grids above with both libraries loaded together, alternating execution order, two warm-ups and ten pairs in each of three processes. With CPUs 0–7 and eight pool threads, median paired changes across 2, 4 and 8 workers ranged from −13.4% to +2.8%. The serial 1,000² case was 6.2% slower in that run. With the serial tests pinned to CPU 4 in five processes, the changes were +0.3% at 1,000² and −1.1% at 1,024². These differences did not reproduce consistently under fixed affinity. On the M4 Pro, the medians of the original grid harness stayed within 3% on the slower side across worker counts and shapes. Scheduling noise limits the precision of these comparisons.

## Release executables

[The size harness](scripts/footprint.py) builds independent Blood programs without FFI, checks an impulse's quarter-frequency bin and normalized inverse, and runs every stripped executable. It uses a 1,024-sample row or four rows of that length and a two-worker limit for the parallel grid. The numbers include the entry point, runtime and safety checks. They exclude data files, Python and Rust. WebAssembly targets WASI preview 1 under Node and runs on one thread, even with the parallel adapter.

```bash
# Continue with the extracted baseline above.
python3 scripts/footprint.py --before "$out/before" --out "$out/apps" --wasm --symbols
python3 scripts/footprint.py --before "$out/before" --opt z --wasm
```

Omit `--wasm` for native only. Linux and WASM measurements require `llvm-strip` on the PATH in addition to the tools in the CI script. The historical sizes below used Blood 0.0.22, Clang 23.1.8, `--release --opt 3`, full native LTO and thin WASM LTO. Linux and WASM use `llvm-strip --strip-all` (23.1.5). macOS uses `strip -x` followed by ad hoc signing. Sizes below are bytes on disk. A dash means the older package did not offer this plan.

| Consumer | Linux before | Linux fft | macOS before | macOS fft | WASM before | WASM fft |
|---|---:|---:|---:|---:|---:|---:|
| f32 Plan | 183,968 | 172,128 | 183,536 | 183,520 | 125,905 | 128,710 |
| f64 Plan | 176,544 | 187,936 | 199,936 | 199,936 | 153,830 | 155,480 |
| f64 NdPlan | 205,792 | 233,760 | 216,368 | 232,800 | 188,545 | 188,398 |
| f64 ParallelPlan | 565,224 | 544,616 | 464,400 | 447,968 | 317,199 | 315,735 |
| f32 PowerOfTwoPlan | — | 97,824 | — | 134,224 | — | 24,491 |
| f64 PowerOfTwoPlan | — | 98,592 | — | 134,224 | — | 29,199 |

The serial package requires no capabilities. Blood checks all functions of a fetched package before linking. Leaving task calls in the same package and simply dropping the scheduler grant failed in a clean serial Git consumer. Only the separate `fft.parallel` dependency needs that grant.

For inspection, `--symbols` builds additional, unmeasured copies. Inspect `nm "$out/apps/after-f32-Plan/app.symbols"` and `strings "$out/apps/after-f32-Plan/app.wasm.symbols"`. The 1-D probes had no named opposite-precision transforms, grid stages or task adapter. Native binaries still contained Blood runtime helpers such as `std.rt.pool_env_run_linux`. Missing symbols alone cannot rule out inlining. The general plans retained mixed-radix and prime code even at this constant input length. The narrower plan calls the same packed kernels directly and left out those engines.

The largest savings come from choosing `PowerOfTwoPlan`. With general plans, Linux f64 grew by 11,392 bytes for one row and 27,968 bytes for the grid. The macOS f64 grid grew by 16,432 bytes. WASM one-row programs grew by 2,805 bytes for f32 and 1,650 bytes for f64. The Linux grid symbol builds show different inlining and separate planning routines after LTO. For size-sensitive builds, `--opt z` took the new Linux f32/f64 power-of-two programs to 70,112/70,496 bytes and the WASM equivalents to 20,798/23,931 bytes. The timing results above use the speed settings. Measure again with the actual entry point, CPU and compiler.

## v0.3.0 regression checks

[GPU measurements](bench/gpu/README.md) cover the new optional OpenCL package. The CPU comparison table in the README retains the v0.2.0 measurements. No CPU transform kernel or scheduling rule changed. The package versions and saved-choice marker changed.

We compared v0.3.0 to v0.2.0 using the [native planner probe](bench/suite/README.md) on the same Intel Core Ultra 9 275HX and Apple M4 Pro. A new sample of 128 lengths excluded all ten previous draws. Both machines used the same committed draw. Five shuffled processes per panel checked forward, independent inverse and pair accuracy in both precisions. No planning choices were tuned on this sample.

The table gives the median over lengths of the paired median warm Instant time ratio, current ÷ prior. Brackets show the range of per-process medians. Rows used a single worker. A separate diagnostic used 16 grid shapes with up to four workers. The preselected row regression limit was 1.05× on each host and precision. The grid check had an accuracy requirement only. The worst peak-relative or relative L2 errors were below 1.1 × 10⁻⁶ for f32 and 5.2 × 10⁻¹⁵ for f64.

| Host | Rows f32 | Rows f64 | Grids f32 | Grids f64 |
|---|---:|---:|---:|---:|
| Intel | 0.99991 [0.99927–1.00126] | 1.00002 [0.99940–1.00005] | 1.01748 [0.96121–1.07325] | 1.01008 [0.99635–1.12605] |
| Apple | 0.99927 [0.99728–1.00120] | 0.99948 [0.99777–1.00171] | 1.00450 [0.99402–1.00977] | 0.99709 [0.98777–0.99986] |

Stripped 1024-point `PowerOfTwoPlan` clients had identical sizes on both versions. Intel Linux f32/f64 used 97,888/98,592 bytes, Apple arm64 used 134,224 bytes each and WASI used 24,584/29,278 bytes. The isolated clients import only the core. To repeat, extract v0.2.0 and run `python3 scripts/footprint.py --planner --before /path/to/v0.2.0`, adding `--wasm` on Linux. Blood 0.0.22 was used throughout with Clang 23.1.8. A separate Blood 0.0.23 Linux workspace check and release test run passed.

Two additional stripped f32 clients used the same native optimization settings (O3, full LTO). A 1024-point STFT with a rectangular window, hop 512, synthesis and drain used 209,760 bytes on Linux and 216,448 on Apple. A 1024-point, two-row GPU forward/inverse client including transfers and automatic CPU fallback used 227,104 and 234,768 bytes respectively. Only the GPU executable linked OpenCL. Sizes exclude shared libraries and driver caches.

## v0.4.0 regression checks

The [specialist measurements](docs/advanced-results.md) cover end-to-end MPI and file transforms and nonuniform error. The existing CPU and GPU peer tables retain their original version labels. The CPU kernels and scheduling rules are unchanged. The cache marker now selects v0.4.0 records.

We repeated the [v0.3.0 procedure](#v030-regression-checks) against that release with 128 new lengths, excluding all eleven previous draws. Both hosts used identical committed inputs, five shuffled processes per panel, single-worker rows and 16 four-worker grid diagnostics. The median of paired medians had to be ≤1.05 for each row panel. Grid timing was descriptive. The worst relative peak or L2 error across all forward, independent inverse and round-trip checks was below 1.33e−6 (f32) and 6.87e−15 (f64).

| Host | Rows f32 | Rows f64 | Grids f32 | Grids f64 |
|---|---:|---:|---:|---:|
| Intel | 1.00020 [0.99984–1.00076] | 0.99990 [0.99881–1.00062] | 1.01147 [0.95737–1.03176] | 0.98934 [0.98315–1.00399] |
| Apple | 0.99918 [0.99834–1.00063] | 0.99970 [0.99855–1.00123] | 0.99212 [0.98356–1.00516] | 0.99949 [0.99694–1.00341] |

Ratios are current ÷ prior warm Instant time. Brackets span process medians. Stripped, speed-optimized 1024-point clients stayed the same size. Repeat with `python3 scripts/footprint.py --planner --before /path/to/v0.3.0`, adding `--wasm` on Linux.

| Target | PowerOfTwoPlan f32 / f64 bytes | Plan f32 / f64 bytes |
|---|---:|---:|
| Intel Linux | 97,888 / 98,592 | 180,832 / 195,936 |
| Apple arm64 | 134,224 / 134,224 | 199,952 / 199,952 |
| WASI | 24,584 / 29,278 | 168,467 / 201,900 |

The optional shared library with its runtime and all seven exports was 334,360 bytes on Linux and 317,034 bytes on Apple as built by the [native guide](docs/bindings.md). These shared library sizes are before separate stripping and exclude the Python interpreter, NumPy and MPI.

## v0.4.1 regression checks

**Historical results.** This section covers a development build with Blood 0.0.22, before the folded cyclic opening, Stockham passes and automatic host scheduling. The [0.0.23 results](docs/roofline.md) include 55 workspace tests per mode, updated code sizes and development benchmarks only. The unseen-length results below do not validate the later build.

The [performance report](docs/performance-041.md) compares v0.4.1 with [v0.4.0](https://github.com/GuardedAirplane/blood-fft/tree/v0.4.0) and external libraries. It includes setup costs, warm times, uncertainty, the full Focus breakdown, the one-dimensional Broad panel, nonuniform accuracy and GPU transfers. The new transforms change floating-point evaluation order. Rebuild planner caches for this version.

Each validation sample contained 128 lengths and was retired immediately. We chose optimizations using public benchmarks only. Earlier median warm time ratios against v0.4.0 are shown below. Samples differ between rows, so the ratios cannot measure the effect of an individual change.

| Earlier builds | Intel f32 / f64 | Apple f32 / f64 |
|---|---:|---:|
| Initial candidate | 0.996 / 0.998 | 0.969 / 0.989 |
| Reduced convolution padding | 0.874 / 0.908 | 0.856 / 0.954 |
| Revised prime and vector kernels | 0.659 / 0.720 | 0.672 / 0.794 |
| Restored blocking for large convolutions | 0.782 / 0.772 | 0.751 / 0.795 |
| Composite opening pass | 0.772 / 0.781 | 0.767 / 0.819 |
| Additional paired stages, first run | 0.669 / 0.720 | 0.685 / 0.744 |
| Additional paired stages, isolated | 0.601 / 0.661 | 0.628 / 0.666 |
| Extended Rader periods | 0.588 / 0.627 | 0.624 / 0.665 |
| Folded real rows | 0.608 / 0.677 | 0.668 / 0.714 |
| Direct row writes | 0.625 / 0.669 | 0.677 / 0.737 |
| Fused column stores | 0.652 / 0.706 | 0.682 / 0.746 |
| Pruned chirp passes | 0.633 / 0.661 | 0.639 / 0.710 |
| Paired real openings | 0.488 / 0.566 | 0.552 / 0.603 |

A fixed-point benchmark overlapped the end of the first grid diagnostic for the additional paired stages. We repeated the entire validation in isolation with the same binaries and a fresh sample.

For the 0.0.22 development snapshot (FFT source tree `4349c9b72149bd707af8f0df7546b0c6109078bf`) we froze the policy, binaries and regression criteria before choosing 128 fresh lengths across [four bands](bench/suite/README.md). We excluded all twenty-five previous draws, Broad, reference lengths, the grid, scheduling and padded-width experiments, 448 paired rows, 688 Rader cases, 83 direct wide-vector cases and 340 folded real cases. Both hosts used the same lengths with five shuffled processes. One worker ran the rows. Up to four workers ran a diagnostic on 16 grids. We checked forward, independent inverse, round trip, input preservation and finite results. The preselected serial limit was 1.05× v0.4.0 Instant time for each host and precision. Grids had an accuracy requirement only.

Ratios compare warm Instant plans. The first column of ratios reports the median of per-shape paired medians with the range of process medians in brackets. The second divides each current median by the fastest previous median for that shape before taking the median across shapes. Previous choices include the portable plan and eligible compact plan on rows or one and four workers on grids. Counts outside 0.97–1.03 are descriptive. The last column is the worst peak-relative or relative L2 error over both versions.

| Host | Case | Precision | vs previous Instant | vs best previous | Faster / slower | Worst error |
|---|---|---|---:|---:|---:|---:|
| Intel | row | f32 | 0.527 [0.522–0.550] | 0.532 | 119 / 0 | 9.1e-07 |
| Intel | row | f64 | 0.625 [0.617–0.646] | 0.628 | 116 / 1 | 8.15e-15 |
| Intel | grid | f32 | 0.539 [0.480–0.549] | 0.534 | 16 / 0 | 8.71e-07 |
| Intel | grid | f64 | 0.631 [0.575–0.650] | 0.649 | 16 / 0 | 3.3e-15 |
| Apple | row | f32 | 0.583 [0.587–0.603] | 0.588 | 123 / 0 | 9.1e-07 |
| Apple | row | f64 | 0.655 [0.646–0.661] | 0.657 | 120 / 0 | 8.31e-15 |
| Apple | grid | f32 | 0.555 [0.545–0.569] | 0.553 | 16 / 0 | 8.71e-07 |
| Apple | grid | f64 | 0.629 [0.623–0.639] | 0.627 | 16 / 0 | 3.3e-15 |

The output error limits were 2e−5 for f32 and 2e−12 for f64. For each paired test we checked the forward transform, a separately generated inverse and the round trip against NumPy. The one-worker medians passed on both hosts. Outside this panel an exact equality check compared serial and parallel forward bins and inverse samples for 141 outer lengths with uneven column splits, in both precisions. An additional f32 check compared the Avx2 planner profile to a portable serial grid on 138 shapes per host. It covered binary outer lengths from 32 to 1,024 and 23 real row lengths from 14 to 129. The inverse used independent interior bins. Both directions matched exactly. Selecting a profile on Apple tests the layout on that CPU, without executing x86 instructions.

A separate reference run passed 6,840 comparisons per configuration on both native hosts and with scalar and SIMD128 WebAssembly on Node and Bun. Linux also passed generic x86 tests with and without fused products, Bun with SIMD disabled, both guard modes and ThreadSanitizer. A separate workspace using Blood 0.0.23 passed the 53 release tests. All timings in this section used 0.0.22.

In a test-only workspace, 26 state and property tests ran with 14 additional seeded suites of 512 cases each. For the code below, Blood 0.0.22 proved 2,784 checks and kept 819 dynamic. For f32 the main profile covers `single/wide.blood` and omits generated copies such as `single/grid.blood`, `single/mixed.blood` and `single/lib.blood`. All 87 loop checks in the four f32 eight-lane split butterflies were proved. The profile excluded 27 non-closed functions and 72 of 466 definitions had no checked body. The five generic column helpers (`start_columns`, `join_strip`, `combine_strip`, `strip_passes` and `finish_columns`) are outside these totals. Their runtime checks stay enabled. Across the two f64 row loops, 18 of 20 checks were proved.

A separate run of `blood profile --prove` on the generated f32 copies of `lib.blood`, `grid.blood`, `mixed.blood`, `folded.blood`, `plan.blood` and `factor.blood` proved 2,114 checks and retained 623. It excluded 14 non-closed functions and 41 of 307 definitions had no checked body.

In both precisions the input extent contract proved all 13 checks in `load_eight`. In the real opening, passing the permutation and roots through shorter access paths lets the verifier relate slice lengths to the loop bounds. Compared with [a5473bf](https://github.com/GuardedAirplane/blood-fft/commit/a5473bf521391479a881cec5957f2c34a671cd48), the dynamic count fell from 34 to 14 in `pairs_forward` and from 31 to 11 in `pairs_inverse`. The inner `real_dot` had 32 checks proved and 3 dynamic. The reported counts cover source checks. Timing also depends on what the optimizer does with the remaining checks.

To check the generic loops separately, we copied those five helpers into a test workspace, removed the type parameter and substituted each concrete type for `T` (f64 `Quad`, f32 `Quad` and f32 `Oct`). We gave each copy a type suffix and profiled both grid files. Blood proved 129 loop checks and retained 120 across those copies. The production profile skips the generic bodies, so a drop in its dynamic count alone does not show that the compiler eliminated those checks. These checks concern program safety. The independent numerical comparisons test accuracy.

```sh
blood profile --prove fft/real/lib.blood fft/real/grid.blood fft/real/plan.blood \
  fft/real/planner.blood fft/real/single/wide.blood fft/real/mixed.blood \
  fft/real/prime.blood fft/real/complex.blood fft/real/factor.blood fft/real/folded.blood \
  fft/real/trig.blood precision/fixed.blood precision/rotation.blood precision/radix.blood special/nonuniform.blood
```

### Footprint and setup

The table gives historical stripped executable sizes in bytes on Blood 0.0.22, v0.4.0 → the pre-Stockham v0.4.1 development build, from `python3 scripts/footprint.py --planner --transforms --before "$prior"`, with `--wasm` added on Linux. The compact option keeps the smaller binary transform. General plans include additional code for odd lengths, mixed padding and inverse traversal. The parallel client uses a fixed 4 × 1,024 grid with two workers. The compiler can specialize that plan differently across builds. These clients link no specialist, OpenCL or binding dependencies. The separate [native library](docs/bindings.md) grew from 334,360 to 453,720 bytes on Linux and 317,034 to 416,090 bytes on macOS before stripping.

| Client | Intel Linux | Apple macOS | WASI |
|---|---:|---:|---:|
| `PowerOfTwoPlan` f32 | 97,888 → 98,016 | 134,224 → 134,224 | 24,584 → 19,792 |
| `PowerOfTwoPlan` f64 | 98,592 → 98,592 | 134,224 → 134,224 | 29,278 → 22,671 |
| `Plan` f32 | 180,832 → 285,536 | 199,952 → 282,080 | 168,467 → 241,116 |
| `Plan` f64 | 195,936 → 263,200 | 199,952 → 265,648 | 201,900 → 291,192 |
| `NdPlan` f64 | 219,552 → 337,824 | 232,800 → 314,944 | 213,312 → 318,504 |
| `ParallelPlan` f64 | 561,192 → 714,024 | 464,400 → 579,408 | 352,939 → 484,302 |
| `ComplexPlan` f32 | 214,816 → 316,192 | 232,800 → 298,528 | 149,047 → 225,525 |
| `ComplexPlan` f64 | 227,040 → 320,672 | 232,800 → 298,528 | 161,494 → 254,162 |
| `RealPlan` f32 | 318,752 → 439,968 | 298,544 → 380,688 | 238,216 → 325,647 |
| `RealPlan` f64 | 332,192 → 421,792 | 298,528 → 380,656 | 271,360 → 377,142 |
| `TrigPlan` f32 | 301,152 → 416,992 | 282,144 → 364,320 | 240,015 → 316,976 |
| `TrigPlan` f64 | 314,208 → 407,264 | 298,560 → 364,288 | 273,225 → 366,205 |

The compact WASI client shows why it helps to measure proof changes too. Swapping just the eight-point loader contract between 28cfb13 and a5473bf reproduced the size increase from 19,935 to 22,002 bytes for f32 and from 22,807 to 25,784 for f64. The stripped Intel sizes stayed at 98,080 and 98,656 bytes. Deriving the stride from the permutation length and checking it against the workspace keeps the proof and brings the current WASI sizes to 19,792 and 22,671 bytes.

To isolate the cost of [direct row writes](docs/performance-041.md#direct-row-writes-and-inverse-input), we compared the f64 parallel client at [643ee23](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f) with [its immediate predecessor](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a). The fixed grid grew by 65,216 bytes on Intel, 49,296 on Apple and 3,580 on WASI. The Intel build retained more of the axis planner and packet kernels alongside the new task code.

Hiding just the grid dimensions from constant propagation with `[4u64.black_box(), 1024u64.black_box()]` in the same probe gave a smaller increase. The stripped programs grew from 699,880 to 710,440 bytes on Intel and from 562,976 to 579,408 on Apple. Forcing the general axis constructor out of line reduced the fixed-grid size but saved no space on either runtime probe. We kept the default inlining policy.

The stripped Intel f64 `ComplexPlan` client grew from 290,144 bytes at 643ee23 to 320,672 bytes in this build.

We also measured an f32 client of the new grid kernel against [643ee23](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f) on Intel. In the same parallel example use `Planner.grid([256u64.black_box(), 1024u64.black_box()], 4, .Avx2)` followed by `parallel()`. The stripped client grew from 713,128 to 744,360 bytes, including the changes to real rows. The eight-column path reserves 64 bytes per point of the longest eligible outer axis in each workspace. This includes the serial fallback and up to one workspace per worker, for at most (workers + 1) × 64 KiB. A worker needs room for eight consecutive columns in one plane. For example, selecting the 64-worker, block-one option for `[1024, 126]` divides 64 columns into tiles of one. We measured the change in `std.perf.heap_bytes()` across `parallel()` on Intel with the f32 Avx2 profile. Reserving eight-column vectors only where a full strip can fit reduced cumulative requests from 8,592,808 bytes in the first implementation to 4,397,992 bytes.

The next table gives cumulative Blood heap bytes during plan construction, including temporaries. Each pair shows v0.4.0 → v0.4.1. These are neither live bytes after setup nor peak process memory. Measure the change in `std.perf.heap_bytes()` across one constructor, preparing all user inputs first. The CPU profile was Avx2 or Neon for single-precision plans. The grid used the portable default of that revision. The batch measurement includes both the planner and its initial parallel plan.

| Constructor | Intel | Apple |
|---|---:|---:|
| NUFFT 1,024 points and modes, 1e−2 | 249,241 → 191,009 | 249,241 → 191,009 |
| NUFFT 1,024 points and modes, 1e−12 | 249,241 → 371,761 | 249,241 → 371,761 |
| f32 row 31 | 2,904 → 2,832 | 2,904 → 2,832 |
| f32 row 1,024 | 10,400 → 10,504 | 10,400 → 10,400 |
| f32 row 48,000 | 492,440 → 486,336 | 492,440 → 492,432 |
| f64 grid 15 × 64 | 12,136 → 15,048 | 12,136 → 15,048 |
| f64 grid 256 × 64 | 149,312 → 178,960 | 149,312 → 178,960 |
| f32 batch 64 × 1,024, four-worker budget | 10,536 → 10,640 | 552,848 → 553,360 |

Column strips need extra tables and work packets. The v0.4.1 policy kept ordinary batches serial on this Intel profile. See [v0.4.2 batch measurements](docs/row-performance.md#four-worker-batches) for the new policy. Splitting the example batch across four workers in a development build cost over 550,000 bytes at setup for private buffers and gave inconsistent gains. NUFFT setup uses a smaller grid and more bytes per input point, so its cost depends on tolerance and the ratio of positions to modes.
