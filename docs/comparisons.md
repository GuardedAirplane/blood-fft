# Native real FFT measurements

**Factorization matters.** In a sweep of 2,323 lengths, Blood's median normalized pair beat RealFFT on powers of two, packed mixed factors and primes ≥37 on both machines. The largest group went the other way on Intel. The median f32 pair there took 2.15 times as long as RealFFT. Investigate that group, including the cost of padding. The 38 [historical lengths](../BENCHMARKS.md) do not represent the full sweep.

**Grids and batches diverged.** On each machine, FFTW ESTIMATE beat Blood on all ten serial grid cases. Blood beat FFTW on all six serial batches. The [worker comparisons](#worker-budgets) show how those results changed with parallelism.

These are development results for the unchanged FFT implementation at `5f56e4a`. The [build and measurement guide](../bench/suite/README.md) reproduces the suite, raw JSONL files, CSV and plots. The validation draw was kept separate and later used for the [0.1.0 planner](planning.md).

## Serial sweep

For each case we divide Blood time by the other library's time in the same process and take the median across three fresh processes. The table gives the median of those ratios within each group relative to RealFFT. Below 1 favors Blood. The dense sweep through 2,048 points gives small inputs more weight than a uniform or application-specific sample would.

| Current path | Lengths | Intel f32 | Intel f64 | M4 Pro f32 | M4 Pro f64 |
|---|---:|---:|---:|---:|---:|
| Power of two ≥2 | 19 | 0.82 | 0.73 | 0.61 | 0.67 |
| Packed 2/3/5/7 factors | 72 | 0.80 | 0.75 | 0.39 | 0.52 |
| Prime ≥37 | 330 | 0.80 | 0.57 | 0.34 | 0.39 |
| Remaining lengths | 1,902 | 2.15 | 1.55 | 0.94 | 1.07 |

The graphs count matched lengths per peer, using ±3% as a practical margin. PFFFT and vDSP cover small subsets, so their bars cannot rank them against unrestricted libraries. The FFTW sweep uses ESTIMATE. On Intel f32, 380 comparisons favored Blood over RealFFT, 54 fell within the margin and 1,889 favored RealFFT. On Apple f32 the counts were 1,400, 83 and 840.

![Counts by peer and precision on the Intel Core Ultra 9 275HX](pairs-intel.svg)

![Counts by peer and precision on the Apple M4 Pro](pairs-apple.svg)

Separate runs avoid mixing FFTW-compatible libraries. The following counts again use only matched cases. The final column counts lengths rejected on numerical error, separately from unsupported sizes.

| Machine | Peer | Precision | Blood faster | Within 3% | Peer faster | Rejected |
|---|---|---|---:|---:|---:|---:|
| Intel | AOCL-FFTZ | f32 | 387 | 58 | 1,878 | 0 |
| Intel | AOCL-FFTZ | f64 | 595 | 118 | 1,610 | 0 |
| Intel | AOCL-FFTW | f32 | 1,253 | 68 | 1,002 | 0 |
| Intel | AOCL-FFTW | f64 | 1,257 | 76 | 990 | 0 |
| Apple | ArmPL | f32 | 262 | 32 | 1,484 | 545 |
| Apple | ArmPL | f64 | 509 | 50 | 1,731 | 33 |
| Apple | CMSIS-DSP | f32 | 2 | 0 | 6 | 0 |
| Apple | CMSIS-DSP | f64 | 8 | 0 | 0 | 0 |

CMSIS-DSP on Intel served only as a wiring check for eight lengths per precision. Both AMD libraries ran on Intel. Their timings give no evidence of speed on Zen. Repeat on AMD hardware, on a separate Arm server and on an embedded target before making claims about those machines.

## Planning, execution and reuse

The focused serial example below uses f64, 1,024 points. All times are **microseconds**. Setup covers both directions. First F and I are the first independent calls on a new plan. Warm F is unscaled and I includes normalization. Pair is a separately timed forward followed by inverse. The brackets give the full range of three process averages. P99 pools 303 individual warm pairs. Pressure is the median of six pairs after separate 96 MiB sweeps. Throughput counts millions of real input points per second per pair.

| Machine and peer | Setup | First F / I | Warm F / I | Pair [min, max] | P99 | Pressure | Mpoints/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intel Blood | 6.291 | 2.461 / 1.766 | 0.612 / 0.698 | 1.316 [1.231, 1.321] | 1.354 | 3.958 | 778 |
| Intel RealFFT | 23.587 | 2.425 / 1.817 | 0.818 / 0.854 | 1.959 [1.856, 2.170] | 1.894 | 5.232 | 523 |
| Intel FFTW estimate | 807.364 | 4.522 / 4.819 | 0.612 / 0.833 | 1.577 [1.460, 1.608] | 1.594 | 6.140 | 649 |
| Intel FFTW measure | 194,063.475 | 2.602 / 2.157 | 0.540 / 0.656 | 1.314 [1.167, 1.402] | 1.492 | 8.094 | 779 |
| Intel oneMKL | 25.379 | 3.043 / 2.997 | 0.511 / 0.571 | 1.106 [1.045, 1.112] | 1.171 | 5.978 | 926 |
| Intel PFFFT | 6.984 | 2.056 / 1.419 | 0.473 / 0.509 | 0.967 [0.935, 1.545] | 1.069 | 3.832 | 1,059 |
| Intel PocketFFT | 1.251 | 9.668 / 3.880 | 1.440 / 1.459 | 2.927 [2.882, 3.005] | 3.192 | 7.131 | 350 |
| Apple Blood | 5.166 | 2.000 / 1.333 | 0.756 / 0.892 | 1.641 [1.579, 1.657] | 2.084 | 3.104 | 624 |
| Apple RealFFT | 15.333 | 2.250 / 1.375 | 1.146 / 1.205 | 2.376 [2.363, 2.386] | 2.542 | 5.021 | 431 |
| Apple FFTW estimate | 601.833 | 3.916 / 4.000 | 0.786 / 0.986 | 1.764 [1.732, 1.793] | 1.875 | 4.625 | 581 |
| Apple FFTW measure | 18,934.875 | 1.042 / 1.209 | 0.658 / 0.817 | 1.530 [1.490, 1.536] | 1.584 | 4.688 | 669 |
| Apple Accelerate vDSP | 15.084 | 2.083 / 1.250 | 1.054 / 1.103 | 2.176 [2.164, 2.184] | 2.833 | 4.896 | 471 |
| Apple PFFFT | 3.500 | 1.541 / 1.417 | 0.620 / 0.767 | 1.414 [1.405, 1.420] | 1.500 | 2.979 | 724 |
| Apple PocketFFT | 0.708 | 8.042 / 3.333 | 1.633 / 1.716 | 3.357 [3.342, 3.660] | 3.708 | 6.104 | 305 |

Bulk intervals and individual calls are separate samples. Load can affect them differently, so the P99 of individual calls can fall below the median bulk time per pair, as it did for Intel RealFFT.

For a rough planning budget, divide extra setup time by the warm saving per pair when positive. With unrounded medians, FFTW MEASURE versus ESTIMATE broke even at approximately 733 thousand pairs on Intel and 78 thousand on Apple at 1,024 points. At 65,536 points those estimates fell to 14 thousand and 6.6 thousand. This simple model ignores first-call differences, eviction and noise. PocketFFT can defer setup into execution. Do not compare its setup column alone.

## Worker budgets

The table shows median Blood/peer pair time ratios for one, two and four workers. Below 1 favors Blood. Each cell combines both precisions for five grid shapes or three batches, giving ten grid cases and six batch cases. ArmPL has five accepted batch cases per budget. At two and four workers, each backend ran in an isolated process with its default waiting policy. We shuffled the backend order between repeats and paired times by repeat.

| Machine and peer | Grid 1 | Grid 2 | Grid 4 | Batch 1 | Batch 2 | Batch 4 |
|---|---:|---:|---:|---:|---:|---:|
| Intel FFTW estimate | 1.97 | 2.60 | 1.62 | 0.53 | 0.77 | 0.50 |
| Intel oneMKL | 2.51 | 5.01 | 7.04 | 1.01 | 2.81 | 4.12 |
| Intel PocketFFT | 1.70 | 1.37 | 0.92 | 0.44 | 0.49 | 0.32 |
| Intel AOCL-FFTZ | 1.48 | 1.88 | 1.53 | 0.84 | 1.07 | 0.64 |
| Intel AOCL-FFTW | 1.84 | 2.34 | 1.59 | 0.62 | 0.89 | 0.47 |
| Apple FFTW estimate | 1.73 | 1.52 | 1.70 | 0.80 | 0.33 | 0.54 |
| Apple PocketFFT | 1.31 | 1.08 | 1.39 | 0.63 | 0.60 | 0.72 |
| Apple ArmPL | 1.85 | 1.39 | 1.54 | 0.57 | 0.41 | 0.57 |

The 16 × 997 batch took 0.14–0.27 times FFTW ESTIMATE's serial time across hosts and precisions. On Intel, oneMKL beat Blood by the 3% margin in all 22 two-worker cases and 21 of 22 four-worker cases, including the six large single-row cases. Its four-worker f64 pair at 2²⁰ points took 2.53 ms against Blood's 8.93 ms.

The next table gives median Blood f64 pair times in microseconds for each complete workload in the primary runs. The large single row uses the four-quarter path for parallel budgets.

| Workload | Intel 1 | Intel 2 | Intel 4 | Apple 1 | Apple 2 | Apple 4 |
|---|---:|---:|---:|---:|---:|---:|
| Batch 64 × 1,024 | 80.6 | 120.6 | 86.0 | 110.2 | 72.5 | 64.9 |
| 256 × 256 | 245.6 | 369.4 | 271.4 | 274.5 | 213.3 | 197.8 |
| 32 × 64 × 128 | 1,788.4 | 3,044.3 | 2,638.0 | 1,537.2 | 1,062.3 | 727.4 |
| 1,048,576 | 5,906.3 | 11,858.7 | 8,929.9 | 4,736.0 | 3,859.2 | 3,186.2 |

Extra workers consistently slowed Blood's 2²⁰-point f64 row on Intel. Across all three runs on this host, process averages were 5.32–6.80 ms at one worker, 7.96–13.76 ms at two and 7.96–11.54 ms at four.

The 3-D grid was sensitive to scheduling. Across the primary and supplementary runs the full ranges of Blood process averages at one, two and four workers were 1,642–2,114, 1,581–3,653 and 1,656–3,025 µs on Intel (nine processes per budget). Apple saw 1,475–1,666, 1,034–1,086 and 645–809 µs (six processes per budget). Some peer cases also varied widely. For example, the four-worker oneMKL f32 512 × 512 grid ranged from 159 to 5,111 µs. Remeasure noisy cases on quiet cores before using them to set worker thresholds.

## Accuracy, memory and limits

Blood's worst peak-relative error over the sweep and focused panels was 8.84e−7 in f32 and 3.43e−15 in f64. The [accuracy checks](../bench/suite/run.py) require both peak-relative and relative L2 errors below 2e−5 and 2e−12 respectively. ArmPL 26.07 through the FFTW API exceeded these limits on some lengths. For the 997-point f32 forward, direct summation at bin 420 agreed with NumPy to 1.71e−16 of the peak, while the adapter result differed by 8.58e−5. At 4,093 the peak difference reached 3.92e−4. The f32 16 × 997 batch also failed at all three budgets. This identifies a result of this configuration, without attributing the cause to a specific kernel. Rejected results stay in the raw files and are excluded from the cost tables.

Passing the rejection threshold still leaves large differences in accuracy. For each accepted f64 length, take the maximum of peak-relative and relative L2 errors across all three operations and all repeats. The table shows the worst such error and the count above a tighter diagnostic threshold of 1e−14 in the serial sweep.

| Backend | Intel worst | Intel >1e−14 / accepted | Apple worst | Apple >1e−14 / accepted |
|---|---:|---:|---:|---:|
| Blood | 3.43e−15 | 0 / 2,323 | 3.43e−15 | 0 / 2,323 |
| RealFFT | 2.92e−15 | 0 / 2,323 | 3.96e−15 | 0 / 2,323 |
| FFTW estimate | 1.54e−15 | 0 / 2,323 | 1.25e−15 | 0 / 2,323 |
| oneMKL | 1.28e−15 | 0 / 2,323 | — | — |
| Accelerate vDSP | — | — | 8.73e−16 | 0 / 35 |
| PFFFT | 7.63e−16 | 0 / 37 | 6.67e−16 | 0 / 37 |
| PocketFFT | 1.68e−15 | 0 / 2,323 | 1.57e−15 | 0 / 2,323 |
| AOCL-FFTZ | 1.73e−12 | 80 / 2,323 | — | — |
| AOCL-FFTW | 1.33e−15 | 0 / 2,323 | — | — |
| ArmPL | — | — | 1.98e−12 | 765 / 2,290 |
| CMSIS-DSP | 4.20e−16 | 0 / 8 | 3.94e−16 | 0 / 8 |

Of the cases above 1e−14, AOCL-FFTZ was faster by the table’s margin on 77 lengths and ArmPL on 358. Check the error columns alongside time when setting an accuracy budget for a new plan.

For a 2²⁰ f64 row, median whole-process peak RSS was 141 MiB for Blood, 144 for RealFFT and 137 for FFTW on Intel. Apple measured 152, 164 and 153 MiB respectively. These figures include NumPy, input copies and reference validation. The stripped narrow Blood clients still measured 97,824 / 98,592 bytes (f32 / f64) on Linux, 134,224 each on macOS and 24,491 / 29,199 on WASI. No reliable unprivileged energy counter was available.

The runs used Blood 0.0.22, Rust 1.101.0, RealFFT 3.5.1 with RustFFT 6.4.1, Clang 23.1.8, Python 3.15.3 and NumPy 2.5.5. See the [external versions and flags](../bench/suite/README.md#adding-comparators). The Intel Core Ultra 9 275HX ran Linux 7.3.6 on logical CPU 4, 4–5 or 4–7. The Apple M4 Pro ran macOS 27.2.1 with default scheduling. Both hosts were shared. No frequencies were locked, and the process ranges do not establish statistical significance. Results apply to this preserved-input contract and these specific builds.
