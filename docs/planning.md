# Planning in fft 0.1.0

This page describes v0.1.0. See [current CPU and WebAssembly planning](portability.md) for changes in v0.2.0, including parallel grids on wide x86 profiles.

Start with Instant. Keep the resulting plan as long as the shape stays fixed. Search is most useful when setup can run offline and many blocks will follow. If the same stream runs again in another process, a compatible choice file can avoid another search. It cannot eliminate table construction.

## What changes

The portable plan keeps the same real-input conventions for every candidate. For a binary row the planner compares the working set in bytes to a blocking threshold. A wide-vector profile uses a lower threshold. The portable and Neon profiles account for the different number of streams in radix-four and radix-eight openings. In the serial kernel, tiling the opening also fuses the last forward join with real-spectrum recovery. The parallel quarter kernel uses its own untiled opening and separate split.

For a smooth multiple of eight the packet engine competes with the general engine. Large primes can compare a real Rader convolution to the general path. For unsupported factors Bluestein uses a precomputed chirp. A fused implementation multiplies in the four-lane packets before scattering the first transform. An odd real row of length N needs only output indices 0 through floor(N/2). The differences of output and input indices cover 1−N through floor(N/2). A circular buffer of N + floor(N/2) complex elements is sufficient. When this fits in half the usual binary padding, the planner halves the convolution. The inverse applies the adjoint with weight two on the non-DC bins, then takes the scaled real part.

Grid candidates gather one, four or eight neighboring strided lines, stopping at each stride boundary. Large or padded axes fall back to one line if the tile would exceed 64 KiB. The requested block is a preference. Distinct candidates can execute the same code when a tile does not fit. Worker options include serial execution and bounded groups of independent rows. Quarter tasks split one large binary row across the available pool. Early trials showed that expensive prime batches warrant parallel work even when the input fits in cache. They also showed that four-way splitting of large rows can slow execution on Intel.

The short search visits at most four candidates in deterministic order. It can miss intermediate worker counts and some combinations of tiling and worker count. Exhaustive covers the planner's complete finite list, including intermediate worker counts and permitted combinations of row algorithm and tile. Both measure a preserved-input forward and normalized inverse on generated data. The search uses medians, keeping the incumbent unless a challenger improves by more than about 3%. The setup, bounds and capability requirements are in the [API guide](real-plans.md#adaptive-planning).

## Measurement scope

The [planner panel](../bench/suite/README.md#planner-panel) used Blood 0.0.22, Clang 23.1.8, Rust 1.101.0 and NumPy 2.5.5. Intel is a Core Ultra 9 275HX on Linux with logical CPUs 4, 4–5 or 4–7 and the Avx2 profile. Apple is an M4 Pro on macOS with default scheduling and the Neon profile. Measurements are from shared hosts. Three processes per case provide medians and descriptive ranges. Each entry includes both precisions unless marked otherwise. The earlier [2,323-length screen](comparisons.md) informed the policy. The following 52 serial and 26 parallel cases per budget are development measurements.

### Execution time against earlier Blood

Lower ratios favor the new plan. For each shape and precision divide its median warm pair time by the lowest median from the previous implementation at `aae5fc7` across all tested budgets up to that limit. Include its compact client where supported. This gives the previous version the benefit of hindsight, including the option to run serially. Report the median of case ratios. Counts show Instant more than 3% faster or slower. They are diagnostics, without a significance test.

| Host | Limit | Cases | Instant / best prior | Faster / slower | Measured / best prior | Exhaustive / best prior |
|---|---:|---:|---:|---:|---:|---:|
| Intel | 1 | 52 | 0.99 | 20 / 7 | 0.99 | 0.99 |
| Intel | 2 | 26 | 1.06 | 3 / 17 | 1.05 | 1.03 |
| Intel | 4 | 26 | 1.10 | 1 / 22 | 1.09 | 1.10 |
| Apple | 1 | 52 | 1.00 | 15 / 1 | 1.00 | 0.99 |
| Apple | 2 | 26 | 1.01 | 1 / 3 | 1.01 | 0.99 |
| Apple | 4 | 26 | 0.99 | 7 / 5 | 0.99 | 0.99 |

| Host | Precision | Rows | Instant / prior | Direct / prior | Narrow / old narrow | Fused / prior | Half / prior |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intel | f32 | 18 | 0.98 | 0.99 | 0.98 | 0.86 | 0.43 |
| Intel | f64 | 18 | 0.99 | 0.98 | 1.00 | 0.92 | 0.44 |
| Apple | f32 | 18 | 0.99 | 1.00 | 1.00 | 0.90 | 0.44 |
| Apple | f64 | 18 | 1.00 | 0.99 | 1.01 | 0.95 | 0.44 |

The second table covers the 18 individual rows per precision. Direct means the portable `Plan.new`. Narrow compares the six binary rows using `PowerOfTwoPlan` on both versions. Fused covers 154, 511, 1,002 and 1,633 points. Half covers 33 and 1,331 points. These small subsets illustrate the different chirp algorithms.

### Sensitivity to worker limits

A second three-process run repeated the development panel with unchanged binaries. Each cell shows the first and second medians of case ratios. The same-limit comparison uses the original general, batch or grid plan with the same worker budget. It omits the narrow client.

| Host | Limit | Instant / best prior | Instant / same-limit prior |
|---|---:|---:|---:|
| Intel | 1 | 0.99 / 0.99 | 0.98 / 0.98 |
| Intel | 2 | 1.06 / 1.05 | 0.80 / 0.95 |
| Intel | 4 | 1.10 / 1.05 | 0.97 / 0.92 |
| Apple | 1 | 1.00 / 0.99 | 0.99 / 0.99 |
| Apple | 2 | 1.01 / 1.00 | 1.00 / 1.00 |
| Apple | 4 | 0.99 / 0.99 | 0.98 / 0.97 |

The fastest old path often used a smaller pool. On Intel the new four-worker policy lagged that reference by 5–10% at the median. The tables below give first and repeat warm pair ratios for individual workloads.

On Linux the previous binary row used tiles starting at 131,072 points. The new Portable default uses a 4 or 8 MiB threshold depending on the opening radix. This costs time for both f64 row constructors at 262,144 and 524,288 points on Intel. The Avx2 profile uses 1 MiB and keeps the tiled path at those sizes. Results differ by precision. At 524,288 f32 points the portable Plan ratios were 1.06 and 0.99.

| Intel f64 points | Portable Plan / prior Plan | Portable narrow / prior narrow | Avx2 Instant / prior Plan |
|---|---:|---:|---:|
| 131,072 | 0.92 / 0.98 | 0.86 / 0.99 | 0.93 / 0.97 |
| 262,144 | 1.08 / 1.09 | 1.22 / 1.05 | 1.01 / 0.99 |
| 524,288 | 1.12 / 1.27 | 1.20 / 1.16 | 0.97 / 1.00 |
| 1,048,576 | 0.97 / 1.03 | 0.96 / 1.10 | 0.98 / 1.01 |

For grids the Avx2 Instant choice stays serial even at a four-worker limit. Compare it with the previous explicit four-worker grid on the same hardware.

| Intel grid, four-worker limit | f32 Instant / prior | f64 Instant / prior |
|---|---:|---:|
| 256×256 | 0.98 / 1.17 | 0.95 / 1.14 |
| 512×512 | 1.39 / 1.50 | 1.39 / 1.17 |
| 32×64×128 | 1.34 / 1.75 | 1.23 / 1.79 |

The 512×512 and 32×64×128 grids slowed down in both precisions in both runs. For these workloads compare the explicit parallel constructors and offline search on the target system. The two-worker f32 batch of 16 rows of 997 took 48% and 23% longer. Some cases changed direction, including that batch in f64 with four workers. Test the application's actual jobs and worker pool before adopting a policy. The remaining tables use the original run.

### Native libraries

Each cell gives the median matched Instant/peer pair ratio and the number of supported cases. These comparisons use the same requested worker limit for each side. Here the per-case ratio is the median of the three paired process ratios. RealFFT uses RustFFT, FFTW uses ESTIMATE, the last column uses oneMKL on Intel and vDSP on Apple. The [earlier study](comparisons.md) includes other vendor libraries and FFTW MEASURE.

| Host | Limit | RealFFT | FFTW | PocketFFT | PFFFT | oneMKL or vDSP |
|---|---:|---:|---:|---:|---:|---:|
| Intel | 1 | 0.83 (42) | 0.77 (52) | 0.45 (52) | 0.79 (20) | 1.14 (52) |
| Intel | 2 | — | 0.72 (26) | 0.89 (16) | — | 1.77 (26) |
| Intel | 4 | — | 0.55 (26) | 0.82 (16) | — | 2.88 (26) |
| Apple | 1 | 0.60 (42) | 0.89 (52) | 0.49 (52) | 0.92 (20) | 0.73 (20) |
| Apple | 2 | — | 0.69 (26) | 0.76 (16) | — | — |
| Apple | 4 | — | 0.60 (26) | 0.71 (16) | — | — |

### Setup and reuse

Median setup time in microseconds across individual serial rows, including fresh tables. Prior is the previous general plan. Reload validates an in-memory Measured record and materializes the chosen plan. It excludes the original search and any file access.

| Host | Precision | Prior | Direct | Instant | Measured | Exhaustive | Reload |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intel | f32 | 28.65 | 20.75 | 19.71 | 280.25 | 2322.97 | 18.75 |
| Intel | f64 | 28.58 | 18.87 | 19.21 | 335.72 | 2884.56 | 19.25 |
| Apple | f32 | 22.40 | 17.06 | 14.77 | 283.21 | 2594.10 | 14.50 |
| Apple | f64 | 27.33 | 16.90 | 16.73 | 350.31 | 3770.62 | 16.54 |

The setup table includes requests that skip search. For the repayment table, 94 of the 104 combinations per host ran trials. We verified the candidate counts with `Planner.count()`. We excluded the one-worker rows of 441, 1,024, 44,100 and 65,536 points and the 64×1,024 batch in both precisions. These ten cases have a single choice and run no trials.

Compare each mode with Instant at the same worker limit. Faster and slower count pair changes outside ±3%. For the subset with positive extra setup cost and more than 3% faster execution, the illustrative break-even count is the ceiling of added setup time divided by saved pair time. The probes did not record which candidate won. Even a search that kept Instant can show an apparent saving from noise. A loss on both setup and execution never pays back. Reload compares a new plan after an earlier search whose cost is already sunk.

| Host | Mode | Faster pairs | Slower pairs | Eligible | Median pairs to repay | Range |
|---|---:|---:|---:|---:|---:|---:|
| Intel | Measured | 17 | 11 | 17 | 382 | 92–3473 |
| Intel | Exhaustive | 23 | 25 | 23 | 592 | 179–175664 |
| Intel | Reload | 14 | 21 | 2 | 1 | 1–1 |
| Apple | Measured | 7 | 3 | 7 | 458 | 110–863 |
| Apple | Exhaustive | 11 | 2 | 11 | 3156 | 117–22478 |
| Apple | Reload | 5 | 15 | 0 | — | — |

Estimated Measured break-even was 382 pairs on Intel and 458 on Apple at the median **among eligible cases**. Just 17 of 94 Intel cases and 7 of 94 Apple cases qualified. Instant is the recommended starting point.

### Latency

Times in microseconds. First use sums the two first-call medians, with independent inverse input. The number after × is the worker limit. Ranges span the three process means for the warm pair. Tail values require at least 100 individual hot pairs pooled over the three processes. Each contributes min(101, max(5, floor(4194304 / points))) pairs. Dashes indicate insufficient samples. Here the prior column uses the original general plan at the same worker limit. The second table shows the f64 1,331-point row by planning mode.

| Host | Case | Setup | Forward + inverse on first use | Warm pair (range) | p95 / p99 | Prior pair (range) |
|---|---:|---:|---:|---:|---:|---:|
| Intel | 480 f32 ×1 | 3.55 | 0.95 | 0.43 (0.43–0.47) | 0.48 / 0.48 | 0.43 (0.43–0.43) |
| Intel | 1331 f64 ×1 | 22.20 | 12.81 | 12.55 (12.39–14.06) | 15.04 / 15.10 | 29.50 (28.43–29.55) |
| Intel | 16x997 f64 ×4 | 37.92 | 361.07 | 92.98 (70.94–118.63) | 114.39 / 147.97 | 69.39 (54.63–77.84) |
| Intel | 256x256 f32 ×4 | 24.19 | 228.67 | 187.68 (185.12–208.77) | 210.16 / 213.08 | 190.82 (183.01–305.57) |
| Intel | 524288 f64 ×1 | 1819.16 | 2535.20 | 2199.42 (2156.70–2255.66) | — | 2266.06 (2227.72–2282.87) |
| Intel | 1048576 f64 ×4 | 9633.01 | 7745.49 | 6955.17 (6894.31–7751.25) | — | 8643.20 (7993.77–12008.94) |
| Apple | 480 f32 ×1 | 1.75 | 0.54 | 0.46 (0.45–0.51) | 0.50 / 0.62 | 0.45 (0.45–0.45) |
| Apple | 1331 f64 ×1 | 20.21 | 17.71 | 17.06 (16.82–18.37) | 18.50 / 19.38 | 39.56 (39.40–40.88) |
| Apple | 16x997 f64 ×4 | 43.83 | 73.62 | 51.98 (50.47–53.18) | 60.42 / 72.92 | 51.58 (50.21–58.32) |
| Apple | 256x256 f32 ×4 | 21.62 | 154.04 | 147.30 (131.09–159.34) | 164.12 / 223.29 | 137.04 (128.92–141.79) |
| Apple | 524288 f64 ×1 | 1333.12 | 2030.58 | 1863.27 (1857.73–1934.33) | — | 1877.56 (1864.27–1901.52) |
| Apple | 1048576 f64 ×4 | 3322.88 | 3410.83 | 3305.98 (3292.02–3313.15) | — | 3391.92 (3295.67–3516.23) |

| Host | Mode | Setup (range) | Pair (range) | p95 / p99 |
|---|---:|---:|---:|---:|
| Intel | Instant | 22.20 (22.00–22.98) | 12.55 (12.39–14.06) | 15.04 / 15.10 |
| Intel | Measured | 490.32 (488.52–498.14) | 12.45 (12.35–13.35) | 13.33 / 14.06 |
| Intel | Exhaustive | 7210.55 (7132.31–7478.90) | 13.51 (12.40–13.53) | 14.83 / 15.21 |
| Intel | Reload | 22.27 (22.16–22.92) | 13.34 (12.32–13.47) | 13.46 / 14.28 |
| Apple | Instant | 20.21 (20.08–20.75) | 17.06 (16.82–18.37) | 18.50 / 19.38 |
| Apple | Measured | 650.46 (643.58–668.92) | 17.06 (16.87–18.31) | 18.46 / 18.75 |
| Apple | Exhaustive | 9929.92 (9899.17–10239.96) | 17.13 (16.81–18.31) | 18.58 / 18.92 |
| Apple | Reload | 19.83 (19.75–19.92) | 17.06 (16.80–18.29) | 18.67 / 18.92 |

### Memory and accuracy

Peak RSS in MiB for an isolated 2²⁰-point serial row, including the Python harness and NumPy references. These whole-process peaks include more than the plan. The final columns show the largest peak-relative and relative L2 errors across all current Blood planner-panel entries for forward, independent inverse and round trip. Thresholds were 2e−5 in f32 and 2e−12 in f64. All inputs were preserved.

| Host | Precision | Prior RSS | Instant RSS | Max peak error | Max L2 error |
|---|---:|---:|---:|---:|---:|
| Intel | f32 | 117.57 (117.37–117.78) | 117.91 (117.90–117.93) | 7.07e-07 | 7e-07 |
| Intel | f64 | 141.62 (141.56–141.88) | 142.17 (141.98–142.20) | 1.31e-15 | 1.12e-15 |
| Apple | f32 | 154.56 (154.31–154.72) | 154.48 (154.38–154.55) | 7.07e-07 | 7e-07 |
| Apple | f64 | 152.16 (152.09–152.27) | 152.47 (152.25–152.48) | 1.31e-15 | 1.12e-15 |

## Stripped executables

Bytes before and after, from [standalone consumers](../scripts/footprint.py) at `--opt 3` with full native LTO and thin WASI LTO. The first six programs transform 1,024 points per row. The last two transformed 1,540 points in these historical measurements, serialized and restored a choice and verified an impulse. The v0.4.1 probe uses 5,476 points to retain two candidate algorithms after the composite planner change. Each includes the entry point and runtime. Differences between rows also reflect compiler specialization and alignment.

| Consumer | Intel Linux | Apple macOS | wasm32-wasip1 |
|---|---:|---:|---:|
| f32 PowerOfTwoPlan | 97,824 → 97,888 | 134,224 → 134,224 | 24,491 → 24,584 |
| f64 PowerOfTwoPlan | 98,592 → 98,592 | 134,224 → 134,224 | 29,199 → 29,278 |
| f32 Plan | 172,128 → 181,536 | 183,520 → 199,952 | 128,710 → 169,777 |
| f64 Plan | 187,936 → 195,936 | 199,936 → 216,368 | 155,480 → 202,883 |
| f64 NdPlan | 233,760 → 244,704 | 232,800 → 249,232 | 188,398 → 213,772 |
| f64 ParallelPlan | 544,616 → 560,168 | 447,968 → 464,400 | 315,735 → 356,440 |
| f64 Planner | 252,704 | 249,280 | 213,223 |
| f64 Planner with search | 281,440 | 282,208 | 253,775 (fixed clock) |

The compact clients grew by at most 93 bytes. The largest single-row increase was 47,403 bytes for the general f64 WASI consumer. Choose the compact plan if every length is a power of two and binary size matters.

The WASI programs run in Node. Blood 0.0.22 failed to link the live clock here with an unresolved `__wasi_clock_time_get`. The WASI search probe injects `Clock.Fixed`, checks that multiple trials ran and verifies the fallback to Instant. Only the two native search programs use a live clock. Independent numerical tests passed 1,236 comparisons each on Intel, Apple, Node and Bun. These tests give no browser timing or threaded WebAssembly results.

## Unseen serial rows

A separate validator checked the precommitted draw after the policy, toolchains, hosts, binaries and acceptance rule were frozen. The draw selected 32 lengths per band with boundaries 2,049, 4,096, 16,384, 65,536 and 131,072, upper endpoints excluded. Previously issued draws, development and reference lengths were excluded. The validator reported aggregates only. The draw is retired. To replicate the experiment, [generate a new draw](../bench/suite/README.md#unseen-validation) and use an independent validator.

Each length contributed one median of five paired warm-time ratios, using Instant, the previous general plan and RealFFT at one worker. Counts refer to Instant against previous Blood. Every host and precision had to complete without mutation or numerical failures under the limits above, with median Instant/prior at most 1.05. There was no acceptance rule against RealFFT.

| Host | Precision | Instant / prior | Faster / slower by >3% | Instant / RealFFT | Worst peak / L2 |
|---|---:|---:|---:|---:|---:|
| Intel | f32 | 0.9288 | 105 / 2 | 1.4710 | 8.22e−7 / 5.85e−7 |
| Intel | f64 | 0.9468 | 87 / 0 | 1.1307 | 5.06e−15 / 1.32e−15 |
| Apple | f32 | 0.9142 | 110 / 0 | 0.7191 | 8.22e−7 / 5.85e−7 |
| Apple | f64 | 0.9727 | 42 / 0 | 0.7911 | 5.06e−15 / 1.31e−15 |

All four groups passed. Blood used less time than the previous implementation at the median. RealFFT led on Intel for this sample and Blood led on Apple. These results apply only to serial real transforms in the sampled bands. A separate same-code control on 128 known lengths gave median ratios of 0.9979–1.0002. On Intel up to 15 of those 128 cases crossed the ±3% lines even with the same code. The Apple control had none. Small differences and isolated wins or losses need independent confirmation.
