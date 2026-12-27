# Real rows and batch throughput in v0.4.2

The largest gains come from doing less work on composite rows and sharing independent rows across the available workers. These changes use Blood 0.0.23 with its normal checks. The [SIMD code generation limit](roofline.md#a-code-generation-limit-in-blood-0023) still affects short binary transforms.

## What changed

- **Short rows.** Pair sample j with sample N−j once for two independent groups of four frequencies. The even-length midpoint contributes alternating signs. The inverse reads the same table and normalizes each contribution before adding it, preserving headroom for large finite spectra. Padding the table to two packets trades some extra products on partial groups for less work inside the loop. Several short primes already used a direct table and can be slower with this change.
- **Repeated and mixed factors.** For N = 143 = 13 × 11, the old opening sent four packets per column into the next stage. The real opening keeps seven frequencies per column in two packets. The eleven-way stage therefore processes 22 packets instead of 44, and the separate 143-element complex work line disappears. For f64 this reduces mutable row scratch from 5,104 to 1,408 bytes, excluding tables and stack temporaries. The inverse applies the rotations after each butterfly and walks the stages in reverse.
- **Packing.** An eleven-way real opening needs eight lanes for six independent frequencies. When N is divisible by eight, the planner can pack adjacent samples and use the odd butterfly later. This costs a final real split but all later packets are full. The planner switches when the folded layout would use over 20% more packets. For f32 with under 8 KiB of packed scratch it requires over a third more. For f64 it can also use a six- or seven-way real opening when the odd opening needs over 1/16 more packets. These thresholds are empirical.
- **Row scheduling.** On wide x86 profiles, Instant can now use four workers for batches of at least 65,536 samples in binary or smooth packet rows of 256–4,096 samples. A worker can take another tile after it finishes its first one. Only direct writers with a sufficiently narrow task pool get extra tiles. This includes the real rows in parallel grids and eligible Rader batches. The outer grid passes keep their existing partitioning. A wider pool or a row needing a private copy keeps the existing tile limit. Each tile initializes its own stack scratch. The four-worker measurements used `BLOOD_THREADS=4` on both hosts. The [guide](real-plans.md) covers the storage cost and how to select a serial plan.

Disassembly of the paired pass showed vector fused operations in both builds, including XMM f32 and YMM f64 on Intel and four-float and two-double NEON operations on Apple. The saving at 143 is in how many packets need those operations. Neither a static instruction count nor the number of checks proved gives a runtime speedup on its own.

## Measurements

Each entry is median **v0.4.2 time divided by comparison time** for a warm forward and normalized inverse. Smaller is better. Planning and caller buffer allocation are excluded. Internal allocations and task scheduling during execution are timed. The Intel Core Ultra 9 275HX used one P-core or four P-cores on Linux. The Apple M4 Pro used the default macOS scheduler. Each release used the same Instant adapter and full native LTO. The external probes used the [existing optimized builds](../bench/suite/README.md#adding-comparators) including RealFFT 3.5.1 / RustFFT 6.4.1, FFTW 3.3.11 and Intel oneMKL.

Take the median of the paired ratios per shape, then the median over matched shapes. Brackets give the range of the process medians. These two summaries aggregate in different orders, so the first number can lie outside the range. There were three fresh runs per panel, five for Batch. Each used randomized order and the same input across implementations. Parallel runtimes ran in separate processes with default wait policies. No concurrent builds from this project ran on a host during its timings. Other machine activity, frequency changes and scheduling can affect results. The 3% band is descriptive.

### Single rows

| Workload | Comparison | Lengths | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---|---:|---:|---:|---:|---:|
| Broad | v0.4.1 | 2,323 | 0.996 | 0.998 | 0.998 | 0.997 |
| Broad | RealFFT | 2,323 | 0.654 | 0.558 | 0.322 | 0.424 |
| Broad, lengths 1–31 | v0.4.1 | 31 | 0.793 | 0.825 | 0.753 | 0.858 |
| Broad, multiple paired factors | v0.4.1 | 183 | 0.588 | 0.591 | 0.634 | 0.608 |
| Broad, multiple paired factors | RealFFT | 183 | 0.529 | 0.364 | 0.508 | 0.608 |
| Paired | v0.4.1 | 448 | 0.969 | 0.908 | 0.977 | 0.869 |
| Paired | RealFFT | 448 | 0.657 | 0.611 | 0.455 | 0.563 |

The 183 lengths contain at least two prime factors from 11 through 31, counting multiplicity, and no larger primes. Process medians against v0.4.1 ranged from 0.588–0.678 / 0.591–0.646 on Intel and 0.631–0.650 / 0.570–0.675 on Apple (f32 / f64). Paired tests longer even lengths with one such factor. The panels overlap.

Across Broad, the number of lengths taking over 3% longer than RealFFT fell from 189 / 114 to 159 / 72 on Intel and from 53 / 91 to 10 / 39 on Apple. Comparing v0.4.2 directly with v0.4.1, 115 / 126 Intel lengths and 24 / 43 Apple lengths took over 3% longer. Of those, 15 / 16 and 2 / 3 were slower by that margin in all three repetitions. The aggregate gain is concentrated in the changed families.

### Four-worker batches

Batch crosses five binary row lengths from 256 to 4,096 with six total sizes from 32,768 to 1,048,576 real samples. All 25 shapes above the smallest total improved by over 3% on Intel. On Apple, splitting work more finely helped the smaller parallel batches but cost time on some larger ones. Intel oneMKL was over 3% faster on 29 of 30 shapes in f32 and 27 in f64.

| Comparison | Shapes | f32 ratio [spread] | f64 ratio [spread] |
|---|---:|---:|---:|
| Intel, v0.4.1 | 30 | 0.596 [0.423–0.674] | 0.526 [0.461–0.631] |
| Intel, v0.4.1, at least 65,536 samples | 25 | 0.551 [0.399–0.637] | 0.457 [0.444–0.587] |
| Intel, oneMKL | 30 | 1.925 [1.082–2.594] | 1.555 [1.035–2.204] |
| Apple, v0.4.1 | 30 | 0.998 [0.985–1.000] | 1.013 [0.994–1.024] |

At 65,536 samples the median throughput across five widths was 1.96 / 1.30 billion input samples per second on Intel and 2.74 / 1.65 on Apple. Each sample counts once for the entire pair. At 1,048,576 samples those figures were 2.55 / 1.34 and 4.39 / 2.37. At that largest total, Apple took 1.014× / 1.015× its previous time.

For a separate check of smooth rows, we tested lengths 480, 960, 1,440 and 3,072 with `floor(65535 / length)` rows and one more row. Five fresh process pairs used four workers and 32 transform pairs per timed interval. Just below the scheduling threshold, median time relative to v0.4.1 was 1.032 / 1.006 on Intel and 0.997 / 0.732 on Apple. At or above it the ratios were 0.640 / 0.582 and 0.631 / 0.790. Apple already scheduled parallel work on some smaller batches.

## Focus

Focus includes mixed rows, independent batches and grids. Faster counts the shapes with a median ratio below one. One of the 11 parallel shapes newly qualifies for four workers on x86. Plans that already used four workers can also split their rows into more tiles.

On Intel, several single-worker f32 rows from 960 through 4,096 took 3–7% longer than in v0.4.1. The 64 × 1,024 batch took 4.3% longer with one worker and 39.8% less time with four. The binary butterfly itself is unchanged. These measurements do not isolate a cause for the single-worker difference.

The four-worker Intel f64 batch of 16 × 997 varied substantially. An earlier build took 1.477× the v0.4.1 time in three runs and 0.931× in 15 additional process pairs. The final build measured 0.851× in Focus and 1.050× in 15 more process pairs (middle half 0.730–1.229×). In f32, the same batch measured 1.142× in Focus and 0.735× in the follow-up. We cannot conclude a consistent speed change for this batch.

### Checking the largest Intel outliers

The 512 × 512 grid with four workers took 187–297 µs per f32 pair across the three Focus runs. Its median ratio to v0.4.1 was 1.474×. We repeated the comparison with the same binaries, randomized process order and the same timing intervals. We then measured both parallel grids in 21 additional process pairs with 32 warm transform pairs per interval instead of four. Brackets here contain the middle half of the paired ratios. The worker count is the available budget. On this Intel profile Instant keeps individual rows serial, even with four workers available.

| Shape | Workers | Precision | Focus | 15 new process pairs | 21 longer runs |
|---|---:|---|---:|---:|---:|
| 512 × 512 | 4 | f32 | 1.474 | 1.0185 [0.9047–1.5844] | 0.9924 [0.7502–1.0185] |
| 512 × 512 | 4 | f64 | 1.040 | 1.0813 [1.0206–1.3594] | 1.0283 [0.8608–1.0953] |
| 32 × 64 × 128 | 4 | f32 | 0.694 | 1.0490 [0.9328–1.5038] | 0.9450 [0.8434–1.0224] |
| 32 × 64 × 128 | 4 | f64 | 1.048 | 0.8707 [0.5834–1.1181] | 1.0601 [0.9523–1.3802] |
| 1,048,576 | 4 | f64 | 1.088 | 1.0460 [0.9925–1.1323] | — |
| 1,048,576 | 1 | f32 | 1.167 | 0.9760 [0.9428–1.0488] | — |
| 256 × 256 | 1 | f64 | 1.135 | 1.0010 [0.9796–1.0195] | — |
| 32 × 64 × 128 | 1 | f64 | 1.173 | 1.0108 [0.9033–1.0492] | — |

The large f32 swings did not repeat consistently. In the longer runs the median paired time ratios for the two f64 grids were 1.0283 and 1.0601, with substantial variation. At 512 × 512 the separate median times went the other way, from 377.97 to 343.74 µs. On the M4 Pro the corresponding 15-pair medians for the two parallel grids ranged from 0.998× to 1.017× across precisions. These follow-ups do not isolate the cost of the extra tiles.

### Intel, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.1 | 32 | 1.006 [0.999–1.021] | 16 | 1.004 [0.992–1.008] | 13 |
| RealFFT | 27 | 0.675 [0.675–0.695] | 27 | 0.627 [0.608–0.637] | 27 |
| PFFFT | 19 | 0.977 [0.970–0.989] | 14 | 0.925 [0.916–0.931] | 14 |
| FFTW ESTIMATE | 32 | 0.478 [0.470–0.475] | 32 | 0.662 [0.652–0.665] | 31 |
| FFTW MEASURE | 7 | 0.724 [0.716–0.740] | 7 | 0.828 [0.825–0.830] | 6 |
| oneMKL | 32 | 1.056 [1.013–1.053] | 15 | 0.833 [0.803–0.848] | 29 |
| AOCL-FFTZ | 32 | 0.861 [0.853–0.868] | 26 | 0.670 [0.658–0.685] | 31 |
| PocketFFT | 32 | 0.307 [0.306–0.315] | 32 | 0.308 [0.309–0.312] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.1 | 11 | 1.000 [0.975–1.002] | 5 | 0.997 [0.981–1.021] | 6 |
| FFTW ESTIMATE | 11 | 0.422 [0.377–0.464] | 11 | 0.461 [0.405–0.461] | 11 |
| FFTW MEASURE | 3 | 0.636 [0.599–0.663] | 3 | 0.740 [0.375–0.794] | 3 |
| oneMKL | 11 | 1.983 [1.855–2.009] | 1 | 1.726 [1.604–2.068] | 2 |
| PocketFFT | 8 | 0.433 [0.264–0.489] | 8 | 0.391 [0.254–0.535] | 8 |

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.1 | 32 | 0.994 [0.995–0.997] | 21 | 0.999 [0.996–1.001] | 16 |
| RealFFT | 27 | 0.435 [0.430–0.438] | 27 | 0.527 [0.527–0.536] | 27 |
| PFFFT | 19 | 0.878 [0.848–0.881] | 13 | 0.868 [0.866–0.869] | 15 |
| FFTW ESTIMATE | 32 | 0.587 [0.577–0.594] | 31 | 0.771 [0.771–0.782] | 30 |
| FFTW MEASURE | 7 | 0.761 [0.754–0.779] | 7 | 0.860 [0.850–0.876] | 7 |
| PocketFFT | 32 | 0.260 [0.254–0.261] | 32 | 0.414 [0.410–0.413] | 32 |
| CMSIS-DSP | 7 | 0.988 [0.984–0.992] | 6 | 0.383 [0.377–0.384] | 7 |
| vDSP | 17 | 0.732 [0.732–0.751] | 14 | 0.520 [0.505–0.533] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.1 | 11 | 0.993 [0.942–0.998] | 8 | 0.991 [0.972–0.977] | 6 |
| FFTW ESTIMATE | 11 | 0.466 [0.460–0.495] | 10 | 0.728 [0.710–0.738] | 10 |
| FFTW MEASURE | 3 | 0.884 [0.818–0.921] | 3 | 0.948 [0.914–0.988] | 3 |
| PocketFFT | 8 | 0.503 [0.500–0.521] | 8 | 0.581 [0.572–0.678] | 8 |

## Size and checks

Stripped bytes for standalone clients built by [footprint.py](../scripts/footprint.py), before and after. Plan and PowerOfTwoPlan use a 1,024-point row. NdPlan and ParallelPlan use a 4 × 1,024 grid, with two workers requested for ParallelPlan. The general planner is a separate function so the optimizer can discard its setup code at a known binary length.

| Target | Plan f32 | Plan f64 | NdPlan f64 | ParallelPlan f64 | PowerOfTwoPlan f32 / f64, unchanged |
|---|---:|---:|---:|---:|---:|
| Intel Linux | 323,768 → 324,424 | 308,856 → 310,024 | 372,408 → 377,416 | 770,976 → 749,376 | 103,648 / 104,048 |
| Apple arm64 | 298,704 → 298,688 | 298,688 → 298,672 | 347,968 → 364,384 | 629,008 → 629,008 | 134,352 / 134,352 |
| WASI | 274,775 → 277,179 | 334,121 → 338,179 | 360,617 → 363,939 | 529,578 → 532,552 | 20,675 / 23,554 |

The largest increase was 16,416 bytes for the Apple f64 multidimensional client. The Intel f64 parallel client shrank by 21,600 bytes.

Each native host passed 57 workspace tests in release, ASan and UBSan. Independent native, scalar WASM and SIMD128 checks each covered 6,906 comparisons, including arbitrary valid inverse spectra. The benchmark panels checked forward, inverse and round trips against NumPy. Worst Blood relative peak or L2 error was below 9e−7 in f32 and 3e−15 in f64 across the panels. Both hosts used `BLOOD_THREADS=4` for the workspace checks, including the tiled f32 and f64 batch tests. Linux also passed both guard modes and TSan with that setting. The separate Linux state and property checks passed 26 tests and 14 seeded suites of 512 cases. The proof command below reported 3,745 proved and 832 checked operations. It skipped 14 non-closed functions and found no checked body for 88 of 584 definitions. These are partial results for the selected files.

Large finite inputs still need headroom. We also inverted a spectrum with every bin set to a quarter of the largest finite real value, at every length from 1 through 63. In both precisions the short kernel now recovers the impulse. At lengths 37, 41, 43, 47, 53, 59 and 61 the existing prime path still fails this stress test, as in v0.4.1. Scale the input down before transforming when intermediate sums can overflow.

## Reproduce

Run in Bash from the repository root with the [benchmark tools](../bench/suite/README.md). Build both versions with `--planner` so the baseline uses Instant too. This example includes RealFFT. Add the desired vendor flags to the current build. Run conflicting FFTW-compatible implementations separately. Pin each timed command to the same core set on Linux.

```bash
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/target"
mkdir "$work/previous"
git archive v0.4.1 | tar xf - -C "$work/previous"
(cd "$work/previous" && python3 bench/suite/build.py "$work/old" --planner)
python3 bench/suite/build.py "$work/build" --planner
cp "$work/old/blood.so" "$work/build/baseline.so"
for spec in 'broad 1 3' 'paired 1 3' 'focus 1 3' 'focus 4 3' 'batch 4 5'; do
    read -r panel workers repeats <<< "$spec"
    out="$work/$panel-$workers"
    python3 bench/suite/run.py "$work/build" "$out" --suite "$panel" --workers "$workers" --repeats "$repeats" --evict 0
    python3 bench/suite/report.py "$out"
done
blood profile --prove fft/real/{,single/}{factor,lib,mixed,plan,planner}.blood parallel/{,single/}tasks.blood
python3 scripts/footprint.py --before "$work/previous" --planner --wasm
```

Omit `--wasm` for native sizes only. Broad used the serial adapters in each host’s main build. Focus also ran AOCL-FFTZ on Intel and FFTW on Apple in separate builds. Paired used Blood and RealFFT. Batch used both Blood builds and, on Intel, oneMKL. The serial Rust adapter skips the parallel workloads.
