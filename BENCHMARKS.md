# Reproducing the measurements

See [CPU and WebAssembly results](docs/portability-results.md) for v0.2.0. For version 0.1.0 see [planner measurements](docs/planning.md). For the earlier multi-library suite, see [native comparisons and graphs](docs/comparisons.md) and the [build and measurement guide](bench/suite/README.md). The 38 historical lengths below were used during tuning and do not predict the broader results.

Use Blood 0.0.22 and Python 3. Run [the verification suite](check-work.sh) before timing. The Rust comparator uses Cargo, Rust 1.101.0 and the checked-in benchmark lockfile. Rust and NumPy are development tools, never dependencies of the Blood package.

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

Omit `--wasm` for native only. Linux and WASM measurements require `llvm-strip` on the PATH in addition to the tools in the CI script. The default builds use Blood 0.0.22, Clang 23.1.8, `--release --opt 3`, full native LTO and thin WASM LTO. Linux and WASM use `llvm-strip --strip-all` (23.1.5). macOS uses `strip -x` followed by ad hoc signing. Sizes below are bytes on disk. A dash means the older package did not offer this plan.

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
