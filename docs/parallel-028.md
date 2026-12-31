# Real FFT timings on Blood 0.0.28

**Blood FFT = 1.00×. Lower is faster.** Each time covers one forward transform followed by a normalized inverse. A batch time includes every row. The tables by shape show Blood FFT’s time per pair for this checkout. The other columns show each library’s elapsed time divided by Blood FFT’s for that shape and precision. “Before” is the [merged code at `33f77f0`](https://github.com/GuardedAirplane/blood-fft/commit/33f77f0) on the same toolchain.

## Four-worker comparison

We timed this checkout with both of its worker providers. [`fft.team`](real-plans.md#keeping-workers-awake) keeps its workers awake between transforms and is the reference here. The default `fft.parallel.Pool` parks them after every round. oneMKL uses Intel OpenMP with its default waiting policy, which also keeps workers awake between calls.

| Library | Focus f32 | Focus f64 | Batch f32 | Batch f64 |
|---|---:|---:|---:|---:|
| **Blood FFT with `fft.team`** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| Blood FFT with the default pool | 1.58× | 1.63× | 1.76× | 1.60× |
| Blood FFT at `33f77f0`, default pool | 1.53× | 1.62× | 1.81× | 1.59× |
| oneMKL | 1.10× | 1.12× | 1.15× | 1.20× |

With the default pool, Blood FFT is still slower than oneMKL, which took 0.80× and 0.71× of its time on Focus and 0.67× and 0.77× on Batch in f32 and f64. The next table counts the shapes where Blood FFT was faster / slower than oneMKL by more than 3%, before rounding. We used these workloads during development and tuning.

| Suite | Blood FFT with | f32 | f64 | Shapes |
|---|---|---:|---:|---:|
| Focus | `fft.team` | 9 / 0 | 9 / 1 | 11 |
| Focus | Default pool | 2 / 9 | 2 / 9 | 11 |
| Batch | `fft.team` | 27 / 0 | 30 / 0 | 30 |
| Batch | Default pool | 0 / 30 | 2 / 27 | 30 |

The one loss with the team is the f64 32 × 64 × 128 grid. These timings start after the team has warmed up. A new team is slower for its first few milliseconds, and its waiting workers keep their cores busy. Use the pool if transforms are far apart or other threads need the cores.

## Focus

The three batches are 8 × 480, 16 × 997 and 64 × 1,024. The other entries are single rows or multidimensional grids. The worker count is an upper bound. The planner can run small workloads serially, as it does for 17 × 31.

| Shape | Team f32 | Pool f32 | Before f32 | oneMKL f32 | Team f64 | Pool f64 | Before f64 | oneMKL f64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 480 | 1.82 µs | 1.27× | 1.33× | 1.10× | 2.05 µs | 2.01× | 2.02× | 1.25× |
| 16 × 15 × 32 | 7.15 µs | 1.61× | 2.25× | 1.09× | 10.80 µs | 1.74× | 1.93× | 1.07× |
| 16 × 997 | 14.51 µs | 1.72× | 1.70× | 1.73× | 22.63 µs | 1.63× | 1.57× | 2.20× |
| 17 × 31 | 2.35 µs | 1.01× | 0.99× | 1.91× | 2.65 µs | 0.99× | 1.00× | 1.54× |
| 32 × 64 × 128 | 105.46 µs | 1.58× | 1.53× | 1.00× | 214.54 µs | 1.71× | 1.62× | 0.94× |
| 64 × 1,024 | 11.46 µs | 2.17× | 2.29× | 1.03× | 18.65 µs | 1.66× | 1.62× | 1.18× |
| 256 × 256 | 36.60 µs | 1.55× | 1.74× | 1.23× | 58.65 µs | 1.52× | 1.71× | 1.12× |
| 512 × 512 | 117.15 µs | 1.32× | 1.40× | 1.23× | 231.60 µs | 1.63× | 1.96× | 1.06× |
| 65,536 | 43.64 µs | 1.94× | 1.71× | 1.15× | 69.78 µs | 1.57× | 1.50× | 1.21× |
| 262,144 | 160.40 µs | 1.31× | 1.38× | 1.10× | 287.20 µs | 1.48× | 1.52× | 1.10× |
| 1,048,576 | 757.27 µs | 1.63× | 1.32× | 1.05× | 1,962.65 µs | 1.45× | 2.27× | 1.02× |

## Batch

Each shape is the number of independent rows × real samples per row. The [suite](../bench/suite/cases.py) crosses five row lengths from 256 through 4,096 with six total sample counts from 32,768 through 1,048,576.

| Shape | Team f32 | Pool f32 | Before f32 | oneMKL f32 | Team f64 | Pool f64 | Before f64 | oneMKL f64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 4,096 | 7.10 µs | 2.73× | 2.81× | 1.18× | 13.21 µs | 1.96× | 2.10× | 1.14× |
| 16 × 2,048 | 6.25 µs | 2.81× | 2.72× | 1.11× | 10.86 µs | 2.09× | 2.17× | 1.18× |
| 16 × 4,096 | 13.26 µs | 1.98× | 2.06× | 1.18× | 24.69 µs | 1.75× | 1.60× | 1.16× |
| 32 × 1,024 | 5.92 µs | 2.96× | 3.06× | 1.07× | 9.79 µs | 2.32× | 2.33× | 1.19× |
| 32 × 2,048 | 11.57 µs | 2.11× | 2.38× | 1.13× | 20.38 µs | 1.60× | 1.66× | 1.19× |
| 32 × 4,096 | 24.91 µs | 1.80× | 1.72× | 1.21× | 49.03 µs | 1.50× | 1.50× | 1.16× |
| 64 × 512 | 6.02 µs | 2.70× | 2.78× | 1.04× | 9.13 µs | 2.50× | 2.53× | 1.17× |
| 64 × 1,024 | 11.60 µs | 2.25× | 2.48× | 1.02× | 18.84 µs | 1.76× | 1.73× | 1.19× |
| 64 × 2,048 | 22.27 µs | 1.70× | 2.02× | 1.12× | 40.79 µs | 1.47× | 1.52× | 1.19× |
| 64 × 4,096 | 48.73 µs | 1.47× | 1.39× | 1.22× | 97.57 µs | 1.32× | 1.36× | 1.14× |
| 128 × 256 | 6.75 µs | 2.53× | 2.46× | 0.99× | 9.59 µs | 2.51× | 2.48× | 1.09× |
| 128 × 512 | 10.91 µs | 2.15× | 2.21× | 1.07× | 16.47 µs | 1.92× | 1.77× | 1.26× |
| 128 × 1,024 | 22.03 µs | 1.67× | 1.66× | 1.04× | 35.49 µs | 1.55× | 1.58× | 1.21× |
| 128 × 2,048 | 42.20 µs | 1.66× | 1.60× | 1.15× | 79.54 µs | 1.37× | 1.42× | 1.20× |
| 128 × 4,096 | 95.82 µs | 1.44× | 1.43× | 1.23× | 196.80 µs | 1.35× | 1.61× | 1.14× |
| 256 × 256 | 12.00 µs | 2.15× | 2.16× | 1.02× | 17.23 µs | 2.17× | 2.13× | 1.19× |
| 256 × 512 | 19.89 µs | 1.85× | 1.71× | 1.15× | 30.39 µs | 1.68× | 1.70× | 1.31× |
| 256 × 1,024 | 41.12 µs | 1.48× | 1.66× | 1.10× | 69.03 µs | 1.60× | 1.39× | 1.21× |
| 256 × 2,048 | 82.94 µs | 1.33× | 1.53× | 1.16× | 159.94 µs | 1.58× | 1.31× | 1.25× |
| 256 × 4,096 | 202.35 µs | 1.50× | 1.56× | 1.20× | 431.96 µs | 1.13× | 1.25× | 1.17× |
| 512 × 256 | 19.82 µs | 1.90× | 1.82× | 1.15× | 31.75 µs | 1.87× | 1.81× | 1.27× |
| 512 × 512 | 35.07 µs | 1.72× | 1.80× | 1.26× | 57.63 µs | 1.61× | 2.05× | 1.36× |
| 512 × 1,024 | 80.28 µs | 1.40× | 1.92× | 1.11× | 142.41 µs | 1.30× | 1.30× | 1.24× |
| 512 × 2,048 | 167.84 µs | 1.31× | 1.55× | 1.19× | 364.94 µs | 1.12× | 1.28× | 1.24× |
| 1,024 × 256 | 36.24 µs | 1.61× | 1.96× | 1.22× | 58.50 µs | 1.98× | 2.17× | 1.34× |
| 1,024 × 512 | 67.70 µs | 1.87× | 1.55× | 1.30× | 123.38 µs | 1.93× | 1.40× | 1.35× |
| 1,024 × 1,024 | 164.40 µs | 1.46× | 1.79× | 1.12× | 321.66 µs | 1.20× | 1.14× | 1.25× |
| 2,048 × 256 | 70.05 µs | 2.04× | 1.54× | 1.25× | 130.12 µs | 1.47× | 1.50× | 1.24× |
| 2,048 × 512 | 140.03 µs | 1.70× | 1.43× | 1.31× | 300.90 µs | 1.52× | 1.15× | 1.31× |
| 4,096 × 256 | 147.07 µs | 1.57× | 1.85× | 1.30× | 328.53 µs | 1.48× | 1.26× | 1.17× |

## Worker limits

The Scheduling suite covers 24 batches per precision. It includes small cases that stay serial and larger batches that can use two or three workers. Each cell gives the median of the 24 elapsed-time ratios at the same worker limit. You can compare builds in a row. Each row uses a different Blood baseline, so the ratios do not measure scaling between worker counts.

| Workers | Team | Pool f32 | Before f32 | oneMKL f32 | Pool f64 | Before f64 | oneMKL f64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | **1.00×** | 1.83× | 1.99× | 1.18× | 1.88× | 1.92× | 1.22× |
| 3 | **1.00×** | 2.06× | 2.39× | 1.15× | 2.30× | 2.32× | 1.19× |
| 4 | **1.00×** | 2.88× | 3.18× | 1.15× | 3.01× | 3.04× | 1.19× |

Some batches in this suite remain faster with oneMKL. The counts are those where the team took over 3% longer. Most are f32 batches of 64-sample rows. With three workers, both precisions also lose on batches of eight long rows, which do not divide evenly.

| Workers | f32 | f64 | Batches |
|---:|---:|---:|---:|
| 2 | 3 | 0 | 24 |
| 3 | 5 | 2 | 24 |
| 4 | 4 | 0 | 24 |

## One-worker comparison

The Broad suite covers 2,323 individual row lengths. One-worker Focus covers 32 workloads, including the 11 in the four-worker table. Some libraries support only some of the Focus shapes. Each comparison uses the shapes supported by both libraries, and the table gives their number. PFFFT covers 37 of the Broad lengths. A dash means no measurement.

| Library | Broad f32 | Broad f64 | Focus shapes | Focus f32 | Focus f64 |
|---|---:|---:|---:|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** | 32 | **1.00×** | **1.00×** |
| Blood FFT at `33f77f0` | 1.01× | 1.00× | 32 | 1.07× | 1.00× |
| oneMKL | 1.64× | 1.92× | 32 | 1.17× | 1.19× |
| RealFFT / RustFFT | 1.64× | 1.82× | 27 | 1.78× | 1.61× |
| FFTW ESTIMATE | 2.75× | 2.53× | 32 | 2.45× | 1.56× |
| FFTW MEASURE | — | — | 7 | 1.79× | 1.20× |
| PocketFFT | 3.59× | 3.00× | 32 | 3.73× | 3.26× |
| PFFFT | 1.25× | 1.08× | 19 | 1.36× | 1.16× |
| AOCL-FFTZ | — | — | 32 | 1.44× | 1.49× |

In Focus, Blood FFT took over 3% longer than oneMKL on 2 of 32 shapes in f32 and 1 in f64. Across the Broad lengths the counts were 187 and 135 of 2,323.

| Shape | Blood f32 | Before | oneMKL | PFFFT | AOCL-FFTZ | Blood f64 | Before | oneMKL | PFFFT | AOCL-FFTZ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 480 | 2.29 µs | 1.04× | 1.32× | 1.31× | 1.13× | 4.10 µs | 1.00× | 1.19× | 0.99× | 1.18× |
| 16 × 15 × 32 | 11.37 µs | 1.42× | 1.18× | — | 0.72× | 18.69 µs | 1.15× | 1.07× | — | 0.79× |
| 16 × 997 | 50.58 µs | 0.99× | 1.83× | — | 2.59× | 81.12 µs | 1.00× | 2.21× | — | 2.62× |
| 17 × 31 | 2.39 µs | 0.99× | 1.57× | — | 2.97× | 2.64 µs | 1.00× | 1.62× | — | 3.49× |
| 32 × 64 × 128 | 341.76 µs | 1.33× | 0.99× | — | 1.19× | 802.28 µs | 1.03× | 0.95× | — | 1.24× |
| 64 × 1,024 | 37.43 µs | 1.19× | 1.12× | 1.39× | 1.52× | 65.57 µs | 1.00× | 1.16× | 1.14× | 1.62× |
| 256 × 256 | 69.36 µs | 1.24× | 1.23× | — | 1.66× | 131.17 µs | 1.03× | 1.18× | — | 1.35× |
| 512 × 512 | 366.88 µs | 1.20× | 1.13× | — | 1.69× | 792.35 µs | 1.06× | 1.07× | — | 1.41× |
| 32 | 26 ns | 1.09× | 1.41× | 1.70× | 2.13× | 37 ns | 0.97× | 1.14× | 1.44× | 1.49× |
| 96 | 80 ns | 1.09× | 1.14× | 0.97× | 4.01× | 100 ns | 1.06× | 1.18× | 1.09× | 3.27× |
| 256 | 127 ns | 1.32× | 1.17× | 1.31× | 1.37× | 202 ns | 1.00× | 1.25× | 1.16× | 1.32× |
| 441 | 410 ns | 1.00× | 2.65× | — | 1.27× | 516 ns | 0.99× | 2.19× | — | 1.24× |
| 480 | 349 ns | 1.22× | 1.06× | 1.03× | 0.86× | 503 ns | 1.00× | 1.19× | 0.89× | 1.01× |
| 512 | 247 ns | 1.42× | 1.16× | 1.43× | 1.44× | 400 ns | 1.00× | 1.27× | 1.16× | 1.40× |
| 960 | 698 ns | 1.03× | 1.16× | 1.06× | 1.26× | 1.06 µs | 1.00× | 1.31× | 0.87× | 1.55× |
| 997 | 3.02 µs | 0.98× | 1.89× | — | 2.77× | 4.89 µs | 1.00× | 2.41× | — | 2.82× |
| 1,024 | 533 ns | 1.19× | 1.08× | 1.36× | 1.44× | 923 ns | 1.00× | 1.13× | 1.05× | 1.48× |
| 1,152 | 743 ns | 1.04× | 1.28× | 1.21× | 1.40× | 1.26 µs | 1.00× | 1.33× | 0.97× | 1.60× |
| 1,536 | 972 ns | 1.04× | 1.26× | 1.23× | 1.51× | 1.74 µs | 0.99× | 1.30× | 1.05× | 1.63× |
| 1,920 | 1.29 µs | 1.04× | 1.27× | 1.28× | 1.42× | 2.27 µs | 1.00× | 1.28× | 1.06× | 1.31× |
| 2,048 | 1.13 µs | 1.21× | 1.08× | 1.46× | 1.54× | 2.28 µs | 0.99× | 1.03× | 1.17× | 1.38× |
| 3,528 | 3.55 µs | 1.15× | 0.92× | — | 1.15× | 6.13 µs | 1.00× | 1.05× | — | 1.14× |
| 4,093 | 20.41 µs | 1.00× | 1.49× | — | 2.50× | 26.91 µs | 1.03× | 2.05× | — | 3.31× |
| 4,096 | 2.84 µs | 1.04× | 1.06× | 1.31× | 1.33× | 5.27 µs | 0.99× | 1.04× | 2.03× | 1.52× |
| 8,192 | 6.60 µs | 1.03× | 1.03× | 2.36× | 1.38× | 12.39 µs | 0.99× | 1.15× | 2.23× | 1.67× |
| 11,025 | 15.10 µs | 0.98× | 3.17× | — | 1.29× | 21.75 µs | 1.00× | 2.36× | — | 1.50× |
| 44,100 | 71.14 µs | 0.99× | 1.02× | — | 1.08× | 101.05 µs | 1.00× | 1.19× | — | 1.26× |
| 48,000 | 51.87 µs | 1.01× | 1.21× | 2.21× | 1.43× | 101.58 µs | 1.00× | 1.23× | 1.87× | 1.20× |
| 65,536 | 70.19 µs | 1.31× | 1.02× | 2.68× | 1.25× | 136.18 µs | 0.99× | 1.05× | 2.38× | 1.59× |
| 65,537 | 330.96 µs | 1.00× | 5.63× | — | 3.76× | 485.21 µs | 0.98× | 8.14× | — | 5.50× |
| 262,144 | 425.27 µs | 1.20× | 0.95× | 2.22× | 1.56× | 863.90 µs | 0.99× | 1.17× | 2.54× | 1.82× |
| 1,048,576 | 2,764.83 µs | 1.20× | 1.11× | 2.27× | 1.50× | 5,736.32 µs | 1.05× | 1.10× | 2.03× | 1.45× |

## Program size and memory

The new kernels make programs larger. These are stripped bytes for [standalone clients](../scripts/footprint.py) at `--opt 3`, at `33f77f0` → in this checkout. Plan and PowerOfTwoPlan use a 1,024-point row. NdPlan and ParallelPlan use a 4 × 1,024 grid.

| Client | Intel Linux f32 | Intel Linux f64 | WebAssembly f32 | WebAssembly f64 |
|---|---:|---:|---:|---:|
| PowerOfTwoPlan | 128,104 → 128,712 | 145,320 → 145,320 | 44,420 → 45,352 | 57,172 → 57,172 |
| Plan | 358,712 → 401,048 | 321,752 → 321,752 | 250,918 → 252,621 | 310,491 → 310,629 |
| NdPlan | 632,616 → 780,360 | 400,008 → 433,736 | 302,728 → 365,090 | 353,264 → 408,133 |
| ParallelPlan | 1,373,136 → 1,684,496 | 1,139,072 → 1,329,856 | 503,922 → 524,193 | 557,447 → 608,341 |

On x86, plans for f32 power-of-two rows of at least 65,536 samples use about 10% more memory for their extra tables. At 65,536 samples a plan takes 711 KiB instead of 647 KiB.

## Independent row filters

This separate four-worker test uses the default pool. We have not repeated it since `33f77f0`. It includes a spectral edit. It multiplies each row’s DC bin by 0.75 and reconstructs the signal. [`process_rows`](real-plans.md#editing-independent-spectra-in-one-pass) keeps each spectrum on the same task until the inverse finishes. The separate Blood calls materialize the whole batch and edit the bins in a serial loop. Both paths produced identical samples. The standard comparisons above require the full spectrum and exclude this edit.

| Blood API | Median f32 | Median f64 | 64 × 1,024 f32 | 64 × 1,024 f64 |
|---|---:|---:|---:|---:|
| **`process_rows`** | **1.00×** | **1.00×** | 20.37 µs | 27.36 µs |
| Separate batch calls | 1.22× | 1.14× | 26.23 µs | 31.98 µs |

We ran the [filter benchmark](../bench/suite/README.md#independent-row-filters) in five processes on cores 4–7. The first two columns take the median paired ratio for each shape across processes, then the median across 27 shapes. The last two columns give the median elapsed time for one complete batch of the indicated shape.

## Filtering ready windows

This test also uses the default pool and has not been repeated since `33f77f0`. The [stream benchmark](../bench/suite/README.md#independent-streams) uses distinct data in every frame. Each path multiplies DC by 0.75 and writes the reconstructed samples. **StreamPlan = 1.00×.** The flat batch uses one call to `process_rows` over all rows. The per-frame version calls it once per frame across the streams. All three paths receive ready buffers in their preferred order.

| Frames per stream | StreamPlan | Flat f32 | Per frame f32 | Flat f64 | Per frame f64 |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.00×** | 0.99× | 1.00× | 0.99× | 0.99× |
| 4 | **1.00×** | 1.01× | 2.54× | 0.99× | 2.10× |
| 16 | **1.00×** | 1.02× | 3.42× | 1.00× | 2.23× |

We used four workers on cores 4–7. Each case measured 108 windows per run. We took the median paired ratio across windows, the median of three runs per shape, then the median across four shapes. The largest benefit comes from scheduling a whole ready window at once. A stream plan keeps each stream together even when the regular flat split would divide it between tasks.

For 8 streams with 16 frames of 1,024 samples each, the following times cover the entire window. The loaded test ran a competing CPU-bound process on core 7. Each reported percentile is the median of three runs. These timings exclude any wait to accumulate frames.

| Conditions | Precision | StreamPlan median | StreamPlan p95 | Flat median | Per frame median |
|---|---|---:|---:|---:|---:|
| Idle | f32 | 47.45 µs | 52.90 µs | 49.95 µs | 97.55 µs |
| Idle | f64 | 71.18 µs | 77.96 µs | 71.55 µs | 120.10 µs |
| Loaded | f32 | 68.35 µs | 85.52 µs | 70.74 µs | 129.56 µs |
| Loaded | f64 | 98.36 µs | 107.67 µs | 99.09 µs | 181.70 µs |

## Reproduction

We used a Core Ultra 9 275HX running Linux, Intel oneMKL 2026.0 with Intel OpenMP, Blood 0.0.28 with Instant planning, O3 and full LTO, and NumPy 2.5.5 for validation. Runs with four workers were pinned to four performance cores (4–7) and runs with one worker to a single performance core. The machine was also running other work, which could use the same cores. Both Blood builds used the normal safety checks. The [benchmark harness](../bench/suite/README.md) checks unchanged inputs, the forward result, an independent inverse and the round trip. Planning, first use and cache eviction are excluded from the warm timings.

Use [the suite build instructions](../bench/suite/README.md#adding-comparators) with `--team` and `--mkl /opt/intel/oneapi/mkl/2026.0`, plus the flags for any other library. Build this checkout and `33f77f0` separately with `--planner` so both use Instant. `--team` adds the `fft.team` backend and only applies to this checkout. Copy the old build’s `blood.so` into the new build directory as `baseline.so`. The `--baseline` build option on its own selects the direct API for the old code. With `probes` pointing at the new build directory and `out` at a fresh output directory, run the following from the repository root.

```sh
for suite in focus batch
do
    taskset -c 4-7 python3 bench/suite/run.py "$probes" "$out/$suite" \
        --suite "$suite" --workers 4 --repeats 9 --evict 0 --scale 40
    python3 bench/suite/report.py "$out/$suite" --against team
done
for workers in 2 3 4
do
    taskset -c "4-$((3+workers))" python3 bench/suite/run.py "$probes" "$out/limit$workers" \
        --suite scheduling --workers "$workers" --repeats 5 --evict 0 --scale 40
done
for suite in focus broad
do
    taskset -c 4 python3 bench/suite/run.py "$probes" "$out/$suite-1" \
        --suite "$suite" --workers 1 --repeats 5 --evict 0
    python3 bench/suite/report.py "$out/$suite-1"
done
```

We ran Broad with three repeats. The tables for one and four workers were measured at `9a8479e`. The next code change, in `3111a96`, only affects two and three awake workers, so we repeated those two rows of the worker limits there. AOCL-FFTZ and FFTW export the same symbols, so AOCL-FFTZ had its own build and its own Focus run.

`--scale 40` multiplies the number of calls in every bulk interval by 40 for every library. Each four-worker repeat starts a new process per library, and worker threads need a few milliseconds to spread out over the cores. Without the longer intervals, small workloads mostly measured that start-up and changed with the load on the machine. With them, each interval covers many milliseconds of steady work.

Each four-worker repeat runs the libraries in separate processes in shuffled order. For each shape we took the median of the paired library time divided by Blood time. Because the repeat count is odd, this equals `1 / ratio` in `cost.csv`. The absolute times are medians of the measured pair times and may not divide to the displayed ratios. The summary takes the median of the per-shape ratios, so a large transform gets the same weight as a small one.
