# Blood FFT v0.4.1 performance

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **49% / 44%** on the Intel Core Ultra 9 275HX and **42% / 41%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.76× / 0.65× the time on Intel and 0.38× / 0.48× the time on Apple. On Intel, 425 f32 lengths still took over 3% longer than RealFFT. See the [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. For a small prime or a prime with a suitable period, the [opening pass](../fft/real/factor.blood) runs four columns together. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
- [Folded real rows](#folded-real-rows) keep one copy of each conjugate pair through the transform. This reduces the work on many smooth lengths that cannot use complete groups of four complex samples.
- Smooth outer axes process four adjacent columns in each vector. This also works for an incomplete final group. When there are enough independent planes, each task processes whole planes in place on eligible axes through 128. Dense complex rows feed the packet workspace directly from the input and apply inverse scaling during the store.
- For short packed real inverses the butterflies can run in reverse stage order and write through the final permutation, avoiding a full extra pass. The existing traversal keeps better locality as the data grow. On wide-vector profiles the f32 path also processes eight complex samples per packet for eligible factorizations.
- With four workers available on Intel, Instant chose serial execution for eight of the 11 Focus shapes in both precisions. Only the 16 × 997 batch and the 512 × 512 and 32 × 64 × 128 grids used tasks. The 64 × 1,024 f32 batch took 50.5 µs with one worker and 50.9 µs with four available, or 3.89× oneMKL time at that budget. The planner leaves parallelism unused here. Other limits include the serial opening and closing passes for an explicitly split binary row and the second dispatch needed to copy private tiles for rows outside the [direct-write path](#direct-row-writes-and-inverse-input). For repeated use, measure both serial and parallel choices with the intended pool.

The [complex and real-to-real panel](#complex-and-real-to-real-transforms) includes the type IV transforms and the [integer panel](#fixed-point-transforms) measures the cost of rounding and saturation.

The implementation draws on strategies used by [RustFFT](https://docs.rs/crate/rustfft/6.4.1/source/src/avx/avx_planner.rs) for factoring and prime lengths, [PFFFT](https://github.com/marton78/pffft/blob/v1.3.2/src/pffft_priv_impl.h) and [CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP/tree/v1.18.0/Ne10) for SIMD layout, and [PocketFFT](https://github.com/mreineck/pocketfft/blob/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d/pocketfft_hdronly.h) and [AOCL-FFTZ](https://github.com/amd/aocl-fftz/tree/6.0.0) for traversal and batching. Blood implements its own kernels. These libraries are optional benchmarks only.

## CPU comparison

Ratios are **Blood time divided by comparison time**. Lower is better. Each observation times a real forward transform and normalized inverse on reused buffers. Compute the median paired ratio over three runs per shape, then the median over matched shapes. Brackets show the range of the three process medians across shapes. Changing the order of medians can put the reported ratio outside that range. The **Faster** count is the number of shape medians below 1, including small changes within measurement noise. These are descriptive results on shared machines. See [regression checks and footprint](../BENCHMARKS.md#v041-regression-checks) for separate validation on unseen lengths.

The [Focus suite](../bench/suite/README.md) uses 24 individual lengths, three batches and five grids at one worker. At four workers it keeps the three largest binary rows, all batches and all grids. Rows have one real axis. Grids shorten the last axis. FFTW MEASURE runs on a predefined subset. A dash in the detailed tables indicates an unsupported or unmeasured case. No peer accuracy rejection occurred. Blood's worst peak-relative or relative L2 error across the Focus forward, independent inverse and round-trip checks was below 6.42e−7 in f32 and 3.08e−15 in f64.

The two hosts were an Intel Core Ultra 9 275HX on Linux (Avx2, logical CPU 4 or CPUs 4–7) and an Apple M4 Pro on macOS (Neon, default scheduling). Both used Blood 0.0.22 with safety checks, Clang 23.1.8, O3 and full native LTO. References used Python 3.15.3 and NumPy 2.5.5. The probes used Rust 1.101.0, RealFFT 3.5.1, RustFFT 6.4.1, PFFFT 1.3.2 and PocketFFT revision `2b80f5e8`. Other comparisons used FFTW 3.3.11, oneMKL 2026.0, AOCL-FFTZ 6.0.0 with AVX256, Accelerate vDSP and CMSIS-DSP 1.18.0 with NEON and inverse scaling for f32. CMSIS used its f64 path for double precision.

To reproduce, build each revision with `bench/suite/build.py --planner` and copy the [v0.4.0](https://github.com/GuardedAirplane/blood-fft/tree/v0.4.0) probe as `baseline.so`. Use `--suite focus --evict 0 --repeats 3` with `--workers 1` and `--workers 4`. Serial adapters are interleaved in a shared process. Parallel adapters run in separate processes with matched repeat indices. Run Apple FFTW and AOCL-FFTZ separately as in the [build guide](../bench/suite/README.md). See [individual CPU results](#cpu-results-by-shape) and the [separate validation and footprint checks](../BENCHMARKS.md#v041-regression-checks).

### Intel, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.834 [0.822–0.843] | 30 | 0.884 [0.876–0.889] | 30 |
| RealFFT | 27 | 0.681 [0.677–0.701] | 27 | 0.639 [0.622–0.640] | 27 |
| PFFFT | 19 | 0.946 [0.928–0.974] | 12 | 0.937 [0.886–0.944] | 12 |
| FFTW ESTIMATE | 32 | 0.473 [0.462–0.479] | 32 | 0.677 [0.671–0.708] | 30 |
| FFTW MEASURE | 7 | 0.713 [0.708–0.717] | 7 | 0.843 [0.818–0.854] | 7 |
| oneMKL | 32 | 1.047 [0.983–1.047] | 15 | 0.856 [0.842–0.870] | 27 |
| AOCL-FFTZ | 32 | 0.839 [0.832–0.841] | 26 | 0.695 [0.676–0.700] | 31 |
| PocketFFT | 32 | 0.299 [0.296–0.303] | 31 | 0.323 [0.311–0.326] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.756 [0.690–0.780] | 9 | 0.839 [0.837–0.892] | 9 |
| FFTW ESTIMATE | 11 | 0.477 [0.343–0.477] | 11 | 0.570 [0.467–0.688] | 10 |
| FFTW MEASURE | 3 | 0.586 [0.478–0.648] | 3 | 0.516 [0.443–0.772] | 3 |
| oneMKL | 11 | 2.621 [2.275–2.587] | 1 | 2.377 [2.002–2.377] | 1 |
| PocketFFT | 8 | 0.464 [0.406–0.489] | 8 | 0.485 [0.306–0.666] | 7 |

Timings can vary substantially across processes. On the [previous revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a), oneMKL took 154–11,421 µs for the f32 512 × 512 pair in three processes. The ratio for that grid changed from 0.186× to 5.176× when we repeated the comparison with the same binaries in 11 new processes. Across all 11 shapes, the longer run gave 2.240× and 2.414× in f32 and f64. That repeat used the same Focus settings and isolated processes for Blood, oneMKL and the Rust probe. The tables here use the current build and three processes per library.

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.914 [0.906–0.919] | 30 | 0.910 [0.910–0.917] | 29 |
| RealFFT | 27 | 0.427 [0.425–0.434] | 27 | 0.553 [0.553–0.554] | 27 |
| PFFFT | 19 | 1.039 [1.007–1.054] | 9 | 0.970 [0.966–0.982] | 12 |
| FFTW ESTIMATE | 32 | 0.651 [0.644–0.653] | 31 | 0.852 [0.838–0.852] | 30 |
| FFTW MEASURE | 7 | 0.842 [0.816–0.849] | 7 | 0.911 [0.911–0.933] | 6 |
| PocketFFT | 32 | 0.275 [0.273–0.276] | 32 | 0.428 [0.427–0.430] | 32 |
| CMSIS-DSP | 7 | 1.142 [1.134–1.142] | 0 | 0.446 [0.446–0.459] | 7 |
| vDSP | 17 | 0.798 [0.795–0.804] | 11 | 0.504 [0.504–0.515] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.919 [0.819–0.919] | 10 | 0.766 [0.729–0.840] | 10 |
| FFTW ESTIMATE | 11 | 0.530 [0.454–0.530] | 10 | 0.734 [0.663–0.827] | 9 |
| FFTW MEASURE | 3 | 0.784 [0.690–0.892] | 3 | 0.980 [0.835–1.036] | 2 |
| PocketFFT | 8 | 0.569 [0.491–0.566] | 8 | 0.599 [0.580–0.655] | 8 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.507 [0.507–0.512] | 2202 / 19 | 0.560 [0.554–0.566] | 2137 / 21 |
| Intel | RealFFT | 2323 / 2323 | 0.761 [0.745–0.771] | 1769 / 425 | 0.652 [0.645–0.662] | 2060 / 205 |
| Intel | oneMKL | 2323 / 2323 | 0.771 [0.764–0.774] | 1618 / 601 | 0.609 [0.582–0.618] | 1928 / 341 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.484 [0.483–0.486] | 2200 / 80 | 0.496 [0.493–0.498] | 2096 / 176 |
| Intel | PFFFT | 37 / 37 | 0.954 [0.943–0.965] | 20 / 12 | 0.994 [0.943–1.011] | 17 / 15 |
| Intel | PocketFFT | 2323 / 2323 | 0.334 [0.334–0.337] | 2111 / 184 | 0.371 [0.370–0.376] | 2050 / 232 |
| Apple | v0.4.0 | 2323 / 2323 | 0.577 [0.572–0.576] | 2256 / 6 | 0.589 [0.585–0.588] | 2221 / 12 |
| Apple | RealFFT | 2323 / 2323 | 0.378 [0.376–0.379] | 2170 / 123 | 0.484 [0.485–0.487] | 2133 / 159 |
| Apple | PFFFT | 37 / 37 | 1.032 [1.019–1.032] | 14 / 19 | 0.971 [0.959–0.967] | 18 / 8 |
| Apple | CMSIS-DSP | 8 / 8 | 1.149 [1.149–1.175] | 1 / 7 | 0.444 [0.444–0.455] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.750 [0.733–0.764] | 28 / 8 | 0.504 [0.498–0.509] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.343 [0.340–0.344] | 2182 / 86 | 0.503 [0.501–0.502] | 1930 / 358 |


**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.430× the v0.4.0 time, 0.824× RealFFT time and 0.969× oneMKL time. The opening pass isolates difficult factors that previously required padding the entire row. On the 772 odd composites with such factors, Blood used 0.484× its previous time. On the 330 primes of length 37 and above, it took 0.621× RealFFT time. For the 20 powers of two it took 1.129× oneMKL time. A different mixture of lengths can change the ranking.

### One more factor in a Rader convolution

A prime factor p can still use a cyclic convolution when p − 1 has one additional odd prime factor r between 11 and 31 after removing factors through seven. The same r-point butterfly finishes the decimation-in-frequency pass and starts the decimation-in-time pass. Neither position needs extra twiddle factors. This avoids padding the entire axis. The paired butterfly costs more per point as r grows, and a partial vector costs as much as a full one.

The default planner keeps the shorter rectangular chirp for odd real inputs in this case. For a full complex axis or the packed half of an even row, it uses the new butterfly when `(16 + r) × ceil(g / 4) ≤ 12g`, where g counts columns. This empirical estimate charges for surrounding stages and for computing all four lanes. For example, three columns can justify radix 11, while radix 23 needs more active lanes.

The rule changed 117 Broad lengths. This table records the [Rader revision](https://github.com/GuardedAirplane/blood-fft/commit/0f5797b0b7cdc0f782e1544c540fdf842869af28), before the folded real transform. It includes counts strictly faster than each peer. The first column of ratios shows the median [range of seed medians] from an interleaved comparison against the [previous planner](https://github.com/GuardedAirplane/blood-fft/commit/365c28516acc34f3b36c1d125737a1f490a022e1). Every selected length improved by over 3% against that planner in both precisions on each host. These are development measurements.

| Host | Precision | vs previous planner | vs RealFFT (faster) | vs oneMKL (faster) |
|---|---|---:|---:|---:|
| Intel | f32 | 0.717 [0.711–0.718] | 0.679 (114/117) | 0.788 (98/117) |
| Intel | f64 | 0.563 [0.562–0.566] | 0.545 (117/117) | 0.480 (117/117) |
| Apple | f32 | 0.634 [0.621–0.636] | 0.313 (117/117) | — |
| Apple | f64 | 0.631 [0.628–0.632] | 0.440 (117/117) | — |

For the paired comparison, run one worker on the same cores as Broad. Select even lengths where n/2 has the decomposition above, p is prime from 37 through 1,024, and g ≥ 2 factors entirely into primes through 31. Use the [suite driver](../bench/suite/run.py) with three input seeds 71339–71341, shuffled case and implementation order, no eviction or latency samples and `clamp(32768 ÷ n, 2, 2048)` calls. Take the median of within-seed time ratios for each length, then the median across lengths.

### Folded real rows

The first butterfly on real input has conjugate symmetry. For a radix r of 7, 6, 5 or 3, its independent frequencies fit in a single four-lane packet. Later passes only combine frequencies with the same residue modulo r. The forward transform fills the missing bins from mirrored packets at the end. The inverse loads the same pairs, traverses the stages in reverse and writes the time samples directly. This saves a full complex row and the separate real split.

We compared the [previous revision](https://github.com/GuardedAirplane/blood-fft/commit/0f5797b0b7cdc0f782e1544c540fdf842869af28) with the [folded revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a) on all 340 [eligible lengths](../bench/suite/cases.py) below 131,072. The first two result columns give the paired time ratio [range of seed medians] and counts outside 0.97–1.03. The last two columns use the 109 lengths also in Broad. Each shows Blood time divided by peer time before and after this change, with the new count strictly faster in parentheses. These are public development measurements.

| Host | Precision | vs previous, 340 lengths | Faster / slower | vs RealFFT | vs oneMKL |
|---|---|---:|---:|---:|---:|
| Intel | f32 | 0.509 [0.501–0.516] | 309 / 4 | 1.080 → 0.556 (106/109) | 1.433 → 0.917 (79/109) |
| Intel | f64 | 0.479 [0.478–0.490] | 340 / 0 | 1.074 → 0.548 (108/109) | 1.592 → 0.789 (100/109) |
| Apple | f32 | 0.498 [0.495–0.504] | 331 / 0 | 0.565 → 0.316 (106/109) | — |
| Apple | f64 | 0.685 [0.682–0.688] | 324 / 1 | 0.605 → 0.406 (103/109) | — |

All 130 odd lengths improved by more than 3% on each host and precision. Median improvements were smaller on the 210 even lengths. Four Intel f32 lengths and one Apple f64 length regressed by more than 3%. The four Intel regressions involved long even multiples of seven. The largest regression was 5.8% on Apple at length 18. The worst peak-relative or relative L2 error across both builds was below 4.2e−7 in f32 and 1.5e−15 in f64.

Use `folded_rows()` in the [suite](../bench/suite/) with one worker, the Broad CPU settings and input seeds 71339–71343. Within one process per host, shuffle lengths, precisions and build order for each seed. Time `clamp(98304 ÷ n, 2, 4096)` warm pairs per observation with no eviction or latency samples. Take the median of the five time ratios per length, then the median across lengths. Peer ratios come from each revision’s three-process Broad run.

## Do the gains extend to other shapes?

The table compares v0.4.1 with v0.4.0 across complete families of applicable sizes. It also includes a neighborhood of the earlier 512-point crossover. A smooth length here has only factors 2, 3, 5 and 7. Each cell gives the median of per-shape time ratios and the count of cases **over 3% faster / over 3% slower**. Values within 3% are uncounted. This is a diagnostic, separate from the unseen-length validation.

| Family | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| Odd, non-smooth through 31 | 7 | 0.175 (7/0) | 0.154 (7/0) | 0.155 (7/0) | 0.165 (7/0) |
| Same outer lengths with even rows | 7 | 0.426 (7/0) | 0.391 (7/0) | 0.340 (7/0) | 0.353 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.585 (7/0) | 0.620 (7/0) | 0.545 (7/0) | 0.701 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.537 (126/0) | 0.619 (126/0) | 0.541 (126/0) | 0.712 (126/0) |
| All direct eight-lane lengths | 83 | 0.793 (83/0) | 0.922 (50/0) | 0.919 (65/0) | 0.939 (53/0) |
| 481–544 excluding 512 | 63 | 0.524 (61/0) | 0.554 (61/0) | 0.560 (61/0) | 0.610 (61/0) |
| Long batches, four workers | 14 | 0.798 (13/0) | 0.908 (11/1) | 0.954 (8/3) | 0.942 (11/0) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.532–0.540 and 0.615–0.628 on Intel and from 0.536–0.555 and 0.695–0.716 on Apple, f32 then f64. Intel f32 batch medians spanned 0.780–0.812. Parallel measurements varied more than serial measurements.

### Direct row writes and inverse input

A parallel row used to write a private tile and then schedule a copy to its destination. The standard adapter now hands each task an exclusive output slice when the row uses at most 128 four-lane packets or 64 eight-lane packets. Each task reuses a local array across its rows. This takes up to 4 KiB of packet storage for f32 and 8 KiB for f64. Larger rows and non-packet engines keep the private tile. The plan retains its allocated workspaces so other schedulers can still use them.

The first outer inverse reads directly from the caller’s spectrum. Later axes reuse staging in place. Singleton outer dimensions alone still need a copy before endpoint projection. The same rule applies to serial and parallel grids.

This experiment compares the new build to the [folded revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a). Both used Instant with a budget of four workers. Each ratio is the median of the per-shape ratios, with the range of seven seed medians in brackets. Counts show results more than 3% faster or slower. The five single rows provide a control for timing variation.

On Intel the nine batches also serve as controls. Eight ran serially, and the 16 × 997 batch used private tiles for Rader. Three of the ten grids in f32 and four in f64 used direct row writes. On Apple three batches and seven grids used direct writes in each precision. Serial grids can also benefit from reading the inverse spectrum directly.

| Host | Family | Shapes | f32 ratio [spread] | Faster / slower | f64 ratio [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | Grids | 10 | 0.963 [0.942–0.995] | 6 / 1 | 0.972 [0.930–0.995] | 5 / 2 |
| Intel | Batches | 9 | 0.994 [0.991–1.002] | 0 / 0 | 1.003 [0.990–1.012] | 0 / 0 |
| Intel | Single rows | 5 | 1.025 [0.993–1.040] | 0 / 1 | 1.016 [0.966–1.093] | 0 / 1 |
| Apple | Grids | 10 | 0.803 [0.752–0.842] | 9 / 0 | 0.806 [0.791–0.861] | 10 / 0 |
| Apple | Batches | 9 | 0.980 [0.903–1.001] | 3 / 0 | 1.008 [0.881–1.011] | 3 / 0 |
| Apple | Single rows | 5 | 1.002 [0.990–1.008] | 0 / 0 | 0.994 [0.987–1.008] | 0 / 0 |

On Intel the 32 × 64 × 128 grid took 0.655× / 0.790× the previous time in f32 / f64, but 64 × 1,024 took 1.073× / 1.040×. Both widths of that smaller grid ran serially. The four-worker results remain sensitive to scheduling.

To repeat, use the Focus CPUs and builds with the suite’s `inputs` and `measure` functions. In one process per host load both revisions, shuffle shapes and precisions, and randomize revision order per case using seeds 83104–83110. Use clamp(524288 ÷ real points, 3, 4096) pairs without latency or eviction samples. Run powers of two from 65,536 through 1,048,576 and the Focus batches and grids. Include batches of 64 × 256, 64 × 480, 32 × 2,048, 16 × 4,096, 128 × 1,024 and 128 × 512. Add grids of 128 × 128, 128 × 512, 64 × 1,024, 32 × 32 × 128 and 16 × 32 × 512.

### Large convolution locality

Both builds in this locality experiment predate the new composite opening pass. In the development build labeled **Always reverse**, the second transform used reverse stage order at all 12 lengths. This saved a copy, but the final permuted stores and full-buffer passes were expensive once the data grew. Four-lane convolutions of at least 2,048 packets now retain the forward traversal. That preserves the recursive quarter blocking used in v0.4.0 for large binary transforms. The cutoff helped on Apple. Intel medians stayed close to v0.4.0, with some losses at individual lengths. The table compares both builds against v0.4.0 on the same public lengths. A value above 1 means a slowdown. Each cell gives the median of the per-length medians of three paired runs. The range in brackets spans the individual length medians.

| Host | Precision | Always reverse | With cutoff |
|---|---|---:|---:|
| Intel | f32 | 1.009 [0.918–1.185] | 1.014 [0.943–1.122] |
| Intel | f64 | 1.006 [0.892–1.200] | 0.983 [0.830–1.169] |
| Apple | f32 | 1.192 [1.150–1.278] | 0.951 [0.932–0.986] |
| Apple | f64 | 1.208 [0.929–1.241] | 0.969 [0.914–1.000] |

The 12 lengths were 65537, 262139, 262138, 524287, 262142, 1048573, 524286, 2097143, 1048574, 163835, 327675, 655355. Use one worker, the same probes and inputs as Focus, input seed 645, shuffled order with seed 46464, no cache eviction and max(2, floor(1048576 / length)) pairs per interval. These cases have binary convolution widths. Broad also covers large mixed-radix widths. All three builds passed the numerical checks in this experiment.

## Complex and real-to-real transforms

DCT-IV and DST-IV previously padded an input of length n to a real transform of length 2n. For even n, a pair of opposite samples now supplies each input of a complex transform of length n/2. For odd n, a signed permutation reduces the work to a real transform of length n. DCT-IV and DST-IV beat PocketFFT at every tested length on both CPUs in both precisions.

Use the [row driver](../bench/suite/README.md#transform-rows) with seeds 0–4. The seven public lengths are 32, 480, 997, 1,024, 4,093, 16,384 and 44,100. These are separate from the [older, differently sampled panel](transform-results.md). Use one worker and sum independently timed warm forward and inverse calls. Each cell gives the median of seven paired medians, the range of the five process medians and the number of lengths where Blood took less time in parentheses. FFTW used ESTIMATE. The Apple FFTW 3.3.11 build enabled NEON. Each host passed 6,828 direction and normalization checks across the three libraries. Worst peak-relative or relative L2 error was below 9.6e−7 in f32 and 1.91e−14 in f64.

| Host | Row | f32 / FFTW | f32 / PocketFFT | f64 / FFTW | f64 / PocketFFT |
|---|---|---:|---:|---:|---:|
| Intel | Complex | 0.894 [0.817–0.954] (5) | 0.322 [0.283–0.344] (7) | 0.677 [0.677–0.742] (5) | 0.455 [0.441–0.464] (7) |
| Intel | Real | 0.56 [0.519–0.56] (7) | 0.252 [0.233–0.274] (7) | 0.712 [0.551–0.719] (7) | 0.286 [0.272–0.295] (7) |
| Intel | DCT-I | 0.609 [0.568–0.637] (6) | 0.797 [0.716–0.845] (7) | 0.481 [0.461–0.502] (6) | 0.623 [0.61–0.63] (6) |
| Intel | DCT-II | 0.352 [0.349–0.356] (6) | 0.54 [0.487–0.541] (7) | 0.436 [0.349–0.468] (6) | 0.497 [0.443–0.519] (7) |
| Intel | DCT-III | 0.356 [0.343–0.379] (6) | 0.533 [0.505–0.538] (7) | 0.406 [0.392–0.452] (6) | 0.497 [0.462–0.515] (7) |
| Intel | DCT-IV | 0.415 [0.415–0.425] (7) | 0.425 [0.416–0.437] (7) | 0.465 [0.462–0.47] (6) | 0.533 [0.513–0.539] (7) |
| Intel | DST-I | 0.471 [0.463–0.486] (7) | 0.516 [0.505–0.565] (7) | 0.43 [0.416–0.443] (6) | 0.616 [0.595–0.631] (7) |
| Intel | DST-II | 0.364 [0.347–0.367] (7) | 0.501 [0.486–0.508] (7) | 0.428 [0.422–0.442] (7) | 0.455 [0.414–0.466] (7) |
| Intel | DST-III | 0.362 [0.355–0.375] (7) | 0.508 [0.489–0.525] (7) | 0.443 [0.349–0.446] (7) | 0.477 [0.438–0.484] (7) |
| Intel | DST-IV | 0.415 [0.412–0.423] (6) | 0.407 [0.398–0.42] (7) | 0.477 [0.47–0.496] (7) | 0.497 [0.496–0.517] (7) |
| Intel | Hartley | 0.322 [0.307–0.325] (6) | 0.4 [0.373–0.41] (7) | 0.426 [0.408–0.459] (6) | 0.403 [0.393–0.411] (7) |
| Apple | Complex | 0.991 [0.961–1.002] (5) | 0.332 [0.328–0.372] (7) | 0.978 [0.955–1.018] (4) | 0.539 [0.536–0.569] (7) |
| Apple | Real | 0.71 [0.701–0.717] (7) | 0.258 [0.244–0.258] (7) | 0.854 [0.813–0.891] (7) | 0.352 [0.304–0.365] (7) |
| Apple | DCT-I | 0.441 [0.424–0.451] (7) | 0.608 [0.461–0.622] (7) | 0.448 [0.432–0.456] (7) | 0.619 [0.614–0.633] (6) |
| Apple | DCT-II | 0.522 [0.464–0.526] (6) | 0.367 [0.366–0.41] (7) | 0.692 [0.662–0.714] (6) | 0.47 [0.459–0.481] (7) |
| Apple | DCT-III | 0.524 [0.513–0.545] (6) | 0.368 [0.354–0.39] (7) | 0.682 [0.558–0.711] (6) | 0.479 [0.456–0.487] (7) |
| Apple | DCT-IV | 0.565 [0.563–0.58] (6) | 0.532 [0.453–0.542] (7) | 0.784 [0.779–0.82] (6) | 0.576 [0.526–0.615] (7) |
| Apple | DST-I | 0.284 [0.276–0.302] (6) | 0.445 [0.42–0.512] (7) | 0.403 [0.392–0.465] (6) | 0.551 [0.544–0.57] (7) |
| Apple | DST-II | 0.512 [0.502–0.54] (6) | 0.351 [0.347–0.398] (7) | 0.72 [0.671–0.731] (6) | 0.519 [0.499–0.561] (7) |
| Apple | DST-III | 0.525 [0.488–0.528] (6) | 0.348 [0.344–0.367] (7) | 0.72 [0.719–0.737] (6) | 0.487 [0.474–0.518] (7) |
| Apple | DST-IV | 0.572 [0.559–0.689] (6) | 0.49 [0.449–0.486] (7) | 0.783 [0.747–0.788] (6) | 0.54 [0.458–0.557] (7) |
| Apple | Hartley | 0.52 [0.516–0.529] (6) | 0.334 [0.323–0.344] (7) | 0.726 [0.723–0.738] (6) | 0.451 [0.449–0.483] (7) |

## Fixed-point transforms

These measurements use the same fixed-point kernels as [the preceding revision](https://github.com/GuardedAirplane/blood-fft/commit/365c28516acc34f3b36c1d125737a1f490a022e1). The first two stages use rounded averages and quarter turns, retaining the intermediate rounding and saturation. Native plans [split Q31 coefficients](precision.md#fixed-point) to preserve exact rounding in binary64 lanes. The plans also check whether a tile has enough headroom to omit saturation. The timing inputs have this headroom. Full-scale inputs can take longer. Q31 shares the exact residual between both outputs and rounds each independently. The native path now uses packed stages for tiles of up to 4,096 points. At 4,096 points, the probe recorded 163,728 bytes of cumulative heap allocation during planning, up from 32,776 for v0.4.0 on each host. This includes temporary roots. The vector workspace uses up to 64 KiB of stack.

A separate stripped Q31 client built a 4,096-point plan and checked a forward and inverse impulse at offset one. With the [footprint flags](../scripts/footprint.py), its size rose from 90,976 to 101,152 bytes on Intel Linux, 117,744 to 134,224 on macOS and 13,175 to 14,542 on WASI. These clients use the optional precision package. The compiler can discard the packed stages on WebAssembly.

At 1,024 points the Q15 / Q31 pair times were 0.213× / 0.190× those of v0.4.0 on Intel and 0.342× / 0.458× on Apple. Blood was faster than CMSIS-DSP at all four Intel Q15 lengths and the two largest Intel Q31 lengths. CMSIS-DSP won both shorter Intel Q31 comparisons and all eight Apple comparisons. Its integer arithmetic has different rounding behavior. At 1,024 points the largest relative L2 errors on these inputs were 0.00142 and 2.14e−8 for Blood and 0.00401 and 8.33e−8 for CMSIS-DSP across the two hosts. A separate comparison against the v0.4.0 fixed-point code reproduced every output bit in 350 cases per format on each host, including extreme inputs and lengths from 2 to 16,384.

Use the [precision build](precision-results.md#procedure) and [CMSIS-DSP adapter](../bench/precision/peers.sh) with one worker. This panel runs all three implementations in one process per host. For each direction, use NumPy’s `default_rng([n, inverse, seed])` with inverse 0 or 1 and seeds 0–4. Draw 2n integers from −64 through 64 and divide by 128 for identical, exactly representable interleaved inputs. Shuffle the three implementations for each seed and direction. After one warm call, time `max(4, 131072 // n)` calls with input preservation, excluding setup and conversion. Sum the forward and independent inverse means per seed. Times are median µs with the Blood minimum and maximum in brackets. Ratios divide the medians. Both directions include 1/n. The v0.4.0 column uses the unchanged v0.4.0 fixed-point kernels in the development workspace. A smaller time ratio favors Blood.

| Host | Format | Points | v0.4.0 µs | v0.4.1 µs [range] | CMSIS-DSP µs | vs v0.4.0 | vs CMSIS-DSP |
|---|---|---:|---:|---:|---:|---:|---:|
| Intel | Q15 | 32 | 0.608 | 0.205 [0.202–0.233] | 0.253 | 0.338 | 0.814 |
| Intel | Q15 | 256 | 7.234 | 1.915 [1.775–2.249] | 2.613 | 0.265 | 0.733 |
| Intel | Q15 | 1024 | 35.263 | 7.508 [7.221–7.824] | 13.069 | 0.213 | 0.574 |
| Intel | Q15 | 4096 | 175.859 | 33.581 [32.897–126.976] | 67.66 | 0.191 | 0.496 |
| Intel | Q31 | 32 | 0.847 | 0.23 [0.219–0.248] | 0.147 | 0.272 | 1.571 |
| Intel | Q31 | 256 | 10.456 | 2.281 [2.119–3.602] | 2.254 | 0.218 | 1.012 |
| Intel | Q31 | 1024 | 50.478 | 9.588 [8.726–10.489] | 10.965 | 0.19 | 0.874 |
| Intel | Q31 | 4096 | 248.138 | 48.275 [44.867–49.525] | 57.806 | 0.195 | 0.835 |
| Apple | Q15 | 32 | 0.472 | 0.249 [0.248–0.253] | 0.029 | 0.527 | 8.704 |
| Apple | Q15 | 256 | 5.946 | 2.379 [2.32–2.412] | 0.4 | 0.4 | 5.941 |
| Apple | Q15 | 1024 | 29.619 | 10.133 [10.063–10.308] | 1.969 | 0.342 | 5.147 |
| Apple | Q15 | 4096 | 140.411 | 47.061 [46.349–47.319] | 9.75 | 0.335 | 4.827 |
| Apple | Q31 | 32 | 0.415 | 0.252 [0.245–0.258] | 0.034 | 0.606 | 7.412 |
| Apple | Q31 | 256 | 5.125 | 2.552 [2.448–2.594] | 0.451 | 0.498 | 5.656 |
| Apple | Q31 | 1024 | 25.203 | 11.551 [11.475–11.618] | 2.32 | 0.458 | 4.978 |
| Apple | Q31 | 4096 | 119.566 | 56.712 [56.395–57.535] | 11.156 | 0.474 | 5.083 |

## Nonuniform transforms

The [Gaussian plan](special.md#error-bound) uses one FFT at all supported tolerances. It stores a short stencil per point. At 1,024 f64 complex inputs and outputs and tolerance 1e−12 on Apple, type 1 fell from 117.1 µs in the [v0.4.0 measurements](advanced-results.md#warm-specialist-plans) to **17.1 µs**. Type 2 fell from 151.0 to **14.4 µs**. Both now beat a precomputed dense complex matrix at this size. The direct reference needs 16 MiB for the matrix. The [setup measurements](../BENCHMARKS.md#footprint-and-setup) show the extra cost of storing weights at tighter tolerances. No other NUFFT or Zoom FFT library was timed.

| Transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 1e−2 | 6.5 [6.2–6.6] | 372.7 [369.1–417.1] | 8.9 [8.6–9.2] | 85.5 [82.4–90.6] |
| Type 1, 1e−12 | 11.9 [11.1–12.1] | 380.2 [366.1–429.2] | 17.1 [16.8–17.5] | 85.1 [82.5–90.8] |
| Type 2, 1e−2 | 6.0 [5.9–6.3] | 378.2 [359.0–400.9] | 7.9 [7.8–8.2] | 96.3 [84.2–100.3] |
| Type 2, 1e−12 | 12.2 [11.8–12.7] | 385.2 [352.9–453.3] | 14.4 [13.9–14.6] | 89.9 [84.8–118.7] |
| Zoom [−0.125, 0.125) | 7.1 [7.0–7.9] | 377.4 [362.8–389.8] | 10.0 [9.9–10.1] | 89.6 [85.2–93.3] |

These are medians [minimum–maximum] of five process means, 100 calls after warm-up, using the [previous protocol](advanced-results.md#warm-specialist-plans). Timing covers reused Blood plans without setup or foreign calls and NumPy complex128 `matmul` including Python dispatch. No Blood heap allocations occurred during the timed loops. The C and Python convenience calls build a plan on every call.

For accuracy, [direct sums](../scripts/bindings.py) cover both types, odd and even numbers of modes, repeated coordinates and endpoints. The separate impulse is half a grid cell from zero with 8,192 modes. The table shows the maximum absolute error divided by the input 1-norm across both hosts.

| Tolerance | Direct sums | Half-cell impulse |
|---:|---:|---:|
| 1e−2 | 4.42e−5 | 6.28e−4 |
| 1e−4 | 4.24e−7 | 6.19e−6 |
| 1e−8 | 3.60e−11 | 6.26e−10 |
| 1e−12 | 4.94e−15 | 6.28e−14 |

## GPU batches

These timings use the same OpenCL code as the current candidate. The optional GPU probe runs separately from the CPU plans. The OpenCL kernel keeps 16 points in registers per work item and uses local memory between Stockham stages. Coalesced loads and fewer synchronizations help the large batches. On the NVIDIA GPU, the resident time for 64 rows of length 4,096 fell from 13.68 to 8.58 µs. cuFFT took 8.34 µs. At 256 points, a single row still pays launch and synchronization costs. The small Intel and Apple cases regressed against the previous release.

| Device | Against | Resident | With transfers |
|---|---|---:|---:|
| NVIDIA RTX 5090 Laptop | v0.4.0 | 0.766 | 0.982 |
| NVIDIA RTX 5090 Laptop | cuFFT 12.5.0.14 | 1.044 | 1.017 |
| NVIDIA RTX 5090 Laptop | VkFFT 1.3.4 | 1.033 | 0.998 |
| Intel Graphics | v0.4.0 | 0.851 | 0.956 |
| Intel Graphics | VkFFT 1.3.4 | 0.904 | 0.967 |
| Apple M4 Pro | v0.4.0 | 0.894 | 0.945 |
| Apple M4 Pro | VkFFT 1.3.4 | 1.029 | 1.017 |

Each ratio is the median of four matched shape ratios for in-place complex f32 forward transforms. Follow the [GPU probe and measurement protocol](../bench/gpu/README.md#measurement-protocol). We used the same three devices and drivers as in that report. The only subsequent OpenCL change clears the released program handle before retrying a rejected build. No AMD device was available. The Apple backend uses deprecated OpenCL. Timings cover the native backend from C. The Blood wrapper, inverse and filtering are excluded. Separate seven-row tests at all twelve supported lengths checked both directions, one and sixteen pairs and filtering against NumPy complex128. Worst relative L2 error was below 3.07e−6. We also forced rejection of the new kernel at setup in a test build and repeated the checks on all three GPUs.

Times are **µs except Open in ms**. Brackets span five fresh processes with shuffled order. Each takes one setup sample, warms up five times and times 31 calls. Resident includes host enqueue and completion. Total covers upload through completed download. Medians of components need not sum to the median total. Device event intervals come from separate profiling runs. Apple event times were implausibly small and are omitted. Small differences with overlapping ranges do not establish a reliable lead.

### NVIDIA RTX 5090 Laptop

| Backend | N × rows | Open (ms) | Upload | Enqueue | Wait | Resident | Download | Total | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood | 256 × 1 | 104.1 [98.52–116.1] | 5.17 | 2.13 | 4.14 | 6.27 [6.06–6.59] | 5.60 | 16.79 [16.37–17.54] | 3.58 [3.30–3.87] |
| v0.4.0 | 256 × 1 | 107.4 [106.1–114.7] | 5.13 | 2.17 | 4.42 | 6.62 [6.58–6.66] | 5.64 | 17.40 [17.32–17.46] | 4.51 [4.10–4.61] |
| VkFFT | 256 × 1 | 108.0 [101.4–119.6] | 5.17 | 1.97 | 4.09 | 6.14 [5.99–6.27] | 5.63 | 16.93 [16.55–17.13] | 3.78 [3.68–3.78] |
| cuFFT | 256 × 1 | 103.5 [93.75–113.1] | 4.59 | 1.33 | 4.49 | 5.86 [5.82–6.04] | 4.97 | 15.47 [15.35–15.88] | 3.17 [2.08–3.55] |
| Blood | 256 × 1024 | 105.0 [102.8–111.7] | 134.1 | 3.11 | 5.06 | 8.09 [8.05–8.30] | 208.6 | 349.4 [327.3–372.1] | 5.60 [4.86–5.89] |
| v0.4.0 | 256 × 1024 | 110.4 [99.45–119.7] | 137.9 | 3.14 | 6.99 | 10.16 [10.09–10.28] | 207.1 | 356.1 [341.0–369.0] | 7.04 [6.75–7.90] |
| VkFFT | 256 × 1024 | 104.3 [101.9–114.6] | 134.2 | 2.96 | 4.79 | 7.74 [7.68–8.12] | 203.4 | 348.3 [333.6–353.8] | 4.54 [4.42–4.74] |
| cuFFT | 256 × 1024 | 100.4 [97.06–104.9] | 135.4 | 2.33 | 5.67 | 8.03 [7.85–8.21] | 208.2 | 349.0 [345.4–456.5] | 5.82 [5.76–5.95] |
| Blood | 1024 × 256 | 106.3 [104.3–119.2] | 118.4 | 2.92 | 5.52 | 8.52 [8.23–8.80] | 203.7 | 332.2 [326.7–364.0] | 6.11 [5.95–6.34] |
| v0.4.0 | 1024 × 256 | 115.1 [104.9–118.7] | 119.7 | 3.04 | 8.50 | 11.57 [11.44–11.70] | 204.7 | 338.4 [330.5–347.8] | 8.48 [8.22–8.61] |
| VkFFT | 1024 × 256 | 104.8 [99.13–119.8] | 118.1 | 2.78 | 5.24 | 8.04 [8.03–8.16] | 200.7 | 328.1 [321.6–349.2] | 5.89 [5.66–6.05] |
| cuFFT | 1024 × 256 | 97.19 [92.75–117.7] | 114.4 | 2.12 | 5.93 | 8.04 [7.96–8.41] | 202.0 | 325.8 [318.0–340.8] | 5.98 [5.86–6.05] |
| Blood | 4096 × 64 | 113.2 [99.02–131.2] | 101.9 | 2.71 | 5.83 | 8.58 [8.45–9.01] | 202.4 | 313.0 [307.1–337.3] | 6.18 [6.05–6.24] |
| v0.4.0 | 4096 × 64 | 102.0 [98.21–124.7] | 100.7 | 2.83 | 10.81 | 13.68 [13.50–13.90] | 204.5 | 317.9 [312.5–330.5] | 10.46 [10.37–11.07] |
| VkFFT | 4096 × 64 | 106.7 [104.2–114.7] | 102.1 | 2.58 | 6.02 | 8.60 [8.46–8.91] | 205.2 | 317.1 [306.5–336.4] | 6.24 [6.11–6.27] |
| cuFFT | 4096 × 64 | 99.29 [98.27–117.4] | 101.6 | 1.91 | 6.43 | 8.34 [8.28–8.85] | 200.3 | 308.6 [308.0–331.1] | 6.05 [5.92–6.05] |

### Intel Graphics

| Backend | N × rows | Open (ms) | Upload | Enqueue | Wait | Resident | Download | Total | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood | 256 × 1 | 26.39 [21.55–27.24] | 89.92 | 7.14 | 70.39 | 77.22 [76.81–78.16] | 97.47 | 263.1 [255.9–268.1] | 16.25 [15.73–16.88] |
| v0.4.0 | 256 × 1 | 25.16 [24.05–26.32] | 85.85 | 7.71 | 66.35 | 73.87 [73.37–78.27] | 96.44 | 253.5 [250.1–272.2] | 12.92 [11.35–13.02] |
| VkFFT | 256 × 1 | 27.05 [23.00–31.05] | 82.55 | 7.52 | 65.99 | 73.01 [65.51–73.52] | 96.41 | 252.8 [248.7–270.9] | 11.77 [10.52–12.92] |
| Blood | 256 × 1024 | 29.11 [24.76–35.58] | 209.2 | 7.17 | 135.3 | 143.8 [128.2–145.1] | 195.4 | 549.9 [535.9–558.7] | 55.94 [55.42–56.15] |
| v0.4.0 | 256 × 1024 | 29.28 [25.17–29.57] | 208.7 | 7.93 | 155.4 | 163.8 [163.2–170.8] | 196.3 | 567.0 [564.9–591.8] | 77.39 [76.88–77.60] |
| VkFFT | 256 × 1024 | 29.91 [26.53–31.83] | 208.6 | 8.22 | 150.3 | 157.6 [154.9–163.6] | 199.6 | 565.5 [560.6–591.1] | 69.69 [68.75–70.21] |
| Blood | 1024 × 256 | 29.84 [24.08–30.26] | 204.9 | 7.88 | 143.3 | 151.4 [147.1–158.8] | 197.0 | 558.3 [552.6–576.6] | 63.96 [63.12–64.69] |
| v0.4.0 | 1024 × 256 | 29.56 [24.63–29.99] | 210.3 | 7.98 | 181.8 | 190.0 [185.5–193.0] | 199.5 | 599.3 [595.4–612.5] | 92.60 [92.29–92.81] |
| VkFFT | 1024 × 256 | 30.04 [27.70–38.28] | 210.0 | 8.14 | 160.7 | 169.2 [167.3–312.6] | 203.1 | 580.3 [570.4–929.4] | 79.69 [78.64–85.73] |
| Blood | 4096 × 64 | 29.22 [24.52–33.76] | 212.9 | 8.20 | 178.2 | 186.1 [182.6–207.1] | 203.9 | 602.9 [596.3–641.4] | 83.75 [83.02–90.52] |
| v0.4.0 | 4096 × 64 | 29.74 [24.85–33.21] | 209.1 | 8.20 | 217.9 | 226.1 [222.8–257.6] | 198.8 | 640.2 [629.3–706.1] | 123.9 [123.8–145.4] |
| VkFFT | 4096 × 64 | 28.05 [25.09–29.79] | 209.2 | 8.15 | 218.1 | 226.1 [221.3–246.5] | 200.6 | 641.3 [625.3–694.8] | 126.9 [126.8–132.3] |

### Apple M4 Pro

| Backend | N × rows | Open (ms) | Upload | Enqueue | Wait | Resident | Download | Total | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood | 256 × 1 | 21.17 [20.62–21.66] | 118.0 | 1.00 | 145.0 | 147.0 [137.0–149.0] | 125.0 | 388.0 [376.0–407.0] | — |
| v0.4.0 | 256 × 1 | 20.86 [19.91–21.47] | 129.0 | 1.00 | 143.0 | 144.0 [128.0–146.0] | 132.0 | 407.0 [365.0–411.0] | — |
| VkFFT | 256 × 1 | 21.31 [20.95–21.65] | 117.0 | 1.00 | 141.0 | 143.0 [142.0–146.0] | 125.0 | 385.0 [384.0–409.0] | — |
| Blood | 256 × 1024 | 20.80 [20.45–110.9] | 213.0 | 1.00 | 192.0 | 193.0 [166.0–199.0] | 210.0 | 617.0 [533.0–642.0] | — |
| v0.4.0 | 256 × 1024 | 20.87 [19.78–21.05] | 215.0 | 1.00 | 198.0 | 200.0 [199.0–203.0] | 212.0 | 631.0 [622.0–651.0] | — |
| VkFFT | 256 × 1024 | 21.78 [21.27–21.92] | 213.0 | 1.00 | 179.0 | 180.0 [161.0–183.0] | 210.0 | 606.0 [533.0–614.0] | — |
| Blood | 1024 × 256 | 21.36 [20.54–107.8] | 194.0 | 1.00 | 169.0 | 170.0 [166.0–198.0] | 194.0 | 550.0 [519.0–632.0] | — |
| v0.4.0 | 1024 × 256 | 20.97 [20.35–21.41] | 212.0 | 1.00 | 212.0 | 213.0 [171.0–216.0] | 211.0 | 638.0 [540.0–660.0] | — |
| VkFFT | 1024 × 256 | 21.57 [21.02–27.35] | 181.0 | 1.00 | 164.0 | 165.0 [149.0–204.0] | 180.0 | 516.0 [493.0–675.0] | — |
| Blood | 4096 × 64 | 21.09 [20.47–115.1] | 220.0 | 1.00 | 203.0 | 204.0 [163.0–219.0] | 213.0 | 638.0 [531.0–686.0] | — |
| v0.4.0 | 4096 × 64 | 20.71 [20.28–21.10] | 217.0 | 1.00 | 246.0 | 248.0 [244.0–252.0] | 215.0 | 681.0 [673.0–701.0] | — |
| VkFFT | 4096 × 64 | 21.51 [21.30–22.42] | 211.0 | 1.00 | 199.0 | 201.0 [195.0–207.0] | 207.0 | 628.0 [595.0–640.0] | — |

## CPU results by shape

Plan and pair columns give the v0.4.1 median construction time and warm normalized pair time in **µs**. Brackets span the three process pair means. All other columns are per-shape median time ratios. AOCL-FFTZ and Apple FFTW each ran separately with the same Blood binary. Their ratios use the paired Blood times from those runs. Batches contain independent rows. Other multidimensional shapes are full transforms. Some four-worker measurements have wide ranges.

### Intel f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.34 | 0.030 [0.029–0.032] | 0.984 | 0.601 | 0.654 | 0.526 | — | 0.769 | 0.508 | 0.129 |
| 96 | 5.67 | 0.091 [0.086–0.092] | 0.934 | 0.891 | 1.052 | 0.372 | — | 0.881 | 0.259 | 0.220 |
| 256 | 5.89 | 0.199 [0.186–0.204] | 0.844 | 0.738 | 1.102 | 0.493 | — | 1.232 | 1.082 | 0.244 |
| 441 | 8.71 | 0.410 [0.407–0.414] | 0.398 | 0.419 | — | 0.241 | — | 0.352 | 0.733 | 0.241 |
| 480 | 8.66 | 0.434 [0.429–0.454] | 0.981 | 0.832 | 1.139 | 0.571 | 0.819 | 1.111 | 1.331 | 0.298 |
| 512 | 7.52 | 0.400 [0.384–0.416] | 0.820 | 0.749 | 1.062 | 0.470 | — | 1.297 | 1.090 | 0.280 |
| 960 | 10.69 | 0.800 [0.747–0.802] | 0.813 | 0.653 | 1.009 | 0.455 | — | 0.922 | 0.828 | 0.298 |
| 997 | 25.14 | 4.771 [4.770–5.005] | 0.929 | 0.677 | — | 0.129 | 0.147 | 0.770 | 0.537 | 0.230 |
| 1024 | 11.71 | 0.804 [0.755–0.815] | 0.765 | 0.703 | 1.013 | 0.474 | 0.696 | 1.307 | 0.993 | 0.285 |
| 1152 | 12.73 | 0.982 [0.938–0.984] | 0.788 | 0.706 | 0.989 | 0.574 | — | 0.940 | 0.833 | 0.286 |
| 1536 | 14.75 | 1.284 [1.243–1.289] | 0.845 | 0.703 | 0.974 | 0.427 | — | 0.934 | 0.782 | 0.297 |
| 1920 | 16.45 | 1.619 [1.584–1.747] | 0.829 | 0.672 | 0.946 | 0.441 | — | 0.913 | 0.848 | 0.302 |
| 2048 | 18.61 | 1.670 [1.572–1.700] | 0.762 | 0.648 | 0.923 | 0.472 | — | 1.262 | 0.890 | 0.305 |
| 3528 | 29.64 | 3.904 [3.855–3.979] | 0.947 | 0.788 | — | 0.474 | — | 1.164 | 0.932 | 0.341 |
| 4093 | 72.94 | 23.537 [22.464–23.889] | 0.976 | 0.352 | — | 0.146 | — | 0.651 | 0.419 | 0.132 |
| 4096 | 30.54 | 3.387 [3.383–3.599] | 0.742 | 0.660 | 0.867 | 0.480 | 0.695 | 1.087 | 0.843 | 0.301 |
| 8192 | 52.00 | 7.692 [7.467–7.898] | 0.771 | 0.694 | 0.486 | 0.463 | — | 1.125 | 0.839 | 0.243 |
| 11025 | 57.10 | 15.596 [15.082–15.606] | 0.394 | 0.365 | — | 0.215 | — | 0.296 | 0.707 | 0.302 |
| 44100 | 130.13 | 77.873 [73.419–78.819] | 0.939 | 0.667 | — | 0.566 | — | 0.954 | 0.859 | 0.298 |
| 48000 | 308.16 | 57.727 [56.303–58.443] | 0.839 | 0.653 | 0.476 | 0.443 | — | 0.867 | 0.711 | 0.318 |
| 65536 | 229.43 | 97.449 [96.149–98.408] | 0.974 | 0.838 | 0.491 | 0.512 | 0.749 | 1.248 | 0.871 | 0.292 |
| 65537 | 782.03 | 353.241 [330.764–363.996] | 0.955 | 0.580 | — | 0.143 | — | 0.173 | 0.237 | 0.179 |
| 262144 | 878.70 | 528.680 [507.435–574.423] | 1.007 | 0.854 | 0.508 | 0.559 | — | 1.116 | 0.715 | 0.327 |
| 1048576 | 3827.82 | 3221.603 [3192.918–4827.806] | 1.123 | 0.813 | 0.499 | 0.574 | — | 1.026 | 0.838 | 0.405 |
| 17 × 31 | 9.11 | 2.613 [2.594–2.677] | 0.263 | — | — | 0.901 | — | 0.657 | 0.336 | 0.768 |
| 256 × 256 | 20.63 | 110.005 [107.897–112.743] | 0.561 | — | — | 0.647 | 0.818 | 1.067 | 0.926 | 0.869 |
| 512 × 512 | 41.10 | 604.505 [597.806–622.928] | 0.658 | — | — | 0.755 | — | 1.188 | 0.816 | 0.852 |
| Batch 8 × 480 | 9.32 | 3.547 [3.473–3.619] | 0.979 | 0.788 | 1.120 | 0.449 | 0.713 | 1.136 | 1.282 | 0.853 |
| Batch 16 × 997 | 28.27 | 83.405 [77.530–83.747] | 0.955 | 0.681 | — | 0.131 | — | 0.812 | 0.550 | 0.499 |
| Batch 64 × 1024 | 13.36 | 50.498 [47.715–52.065] | 0.751 | 0.634 | 0.925 | 0.424 | — | 1.158 | 0.858 | 0.379 |
| 16 × 15 × 32 | 14.24 | 18.475 [17.449–18.996] | 0.292 | — | — | 0.994 | — | 1.301 | 1.892 | 0.833 |
| 32 × 64 × 128 | 37.40 | 682.122 [608.653–689.259] | 0.452 | — | — | 0.833 | — | 1.609 | 1.253 | 1.014 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.94 | 0.040 [0.039–0.040] | 0.995 | 0.710 | 0.670 | 0.805 | — | 0.860 | 0.665 | 0.165 |
| 96 | 7.66 | 0.108 [0.103–0.109] | 0.884 | 0.645 | 0.944 | 0.516 | — | 0.858 | 0.301 | 0.229 |
| 256 | 6.11 | 0.260 [0.251–0.277] | 0.876 | 0.748 | 1.115 | 0.606 | — | 1.000 | 0.987 | 0.292 |
| 441 | 8.30 | 0.555 [0.553–0.556] | 0.363 | 0.346 | — | 0.311 | — | 0.465 | 0.759 | 0.263 |
| 480 | 9.16 | 0.532 [0.509–0.557] | 0.925 | 0.630 | 1.122 | 0.745 | 0.933 | 0.842 | 0.990 | 0.338 |
| 512 | 6.97 | 0.560 [0.548–0.561] | 0.910 | 0.749 | 1.103 | 0.705 | — | 0.978 | 0.903 | 0.321 |
| 960 | 9.56 | 1.100 [1.073–1.162] | 0.851 | 0.582 | 1.124 | 0.596 | — | 0.770 | 0.619 | 0.352 |
| 997 | 29.05 | 5.556 [5.484–5.732] | 0.880 | 0.367 | — | 0.140 | 0.153 | 0.461 | 0.393 | 0.202 |
| 1024 | 8.64 | 1.134 [1.083–1.141] | 0.876 | 0.639 | 1.099 | 0.751 | 0.843 | 0.997 | 0.802 | 0.325 |
| 1152 | 12.16 | 1.368 [1.319–1.408] | 0.883 | 0.644 | 1.062 | 0.711 | — | 0.749 | 0.624 | 0.314 |
| 1536 | 12.51 | 1.812 [1.736–1.863] | 0.868 | 0.596 | 0.913 | 0.805 | — | 0.754 | 0.622 | 0.324 |
| 1920 | 14.81 | 2.481 [2.303–2.517] | 0.891 | 0.621 | 0.937 | 0.679 | — | 0.773 | 0.780 | 0.353 |
| 2048 | 11.54 | 2.522 [2.396–3.156] | 0.902 | 0.619 | 0.886 | 0.790 | — | 0.988 | 0.730 | 0.326 |
| 3528 | 28.17 | 6.533 [6.221–6.578] | 0.983 | 0.813 | — | 0.823 | — | 0.924 | 0.864 | 0.337 |
| 4093 | 77.20 | 33.342 [32.371–34.547] | 0.973 | 0.358 | — | 0.187 | — | 0.522 | 0.365 | 0.194 |
| 4096 | 18.21 | 5.755 [5.648–5.805] | 0.905 | 0.685 | 0.499 | 0.792 | 0.878 | 0.951 | 0.701 | 0.262 |
| 8192 | 31.38 | 13.998 [13.172–14.300] | 0.993 | 0.714 | 0.428 | 0.569 | — | 0.910 | 0.604 | 0.259 |
| 11025 | 65.10 | 23.962 [23.310–24.386] | 0.355 | 0.347 | — | 0.314 | — | 0.427 | 0.654 | 0.267 |
| 44100 | 135.93 | 106.161 [103.936–112.807] | 0.812 | 0.726 | — | 0.706 | — | 0.831 | 0.812 | 0.282 |
| 48000 | 229.80 | 109.131 [106.786–112.473] | 1.022 | 0.685 | 0.536 | 0.680 | — | 0.854 | 0.834 | 0.355 |
| 65536 | 243.64 | 148.982 [146.538–151.473] | 0.959 | 0.624 | 0.419 | 0.544 | 0.800 | 0.887 | 0.608 | 0.279 |
| 65537 | 893.84 | 485.155 [456.524–494.596] | 0.918 | 0.328 | — | 0.119 | — | 0.100 | 0.144 | 0.113 |
| 262144 | 947.96 | 964.511 [844.760–1425.988] | 0.887 | 0.673 | 0.412 | 0.412 | — | 0.680 | 0.527 | 0.301 |
| 1048576 | 3906.22 | 6777.929 [6676.042–9556.576] | 1.092 | 0.809 | 0.526 | 0.574 | — | 1.010 | 0.723 | 0.451 |
| 17 × 31 | 8.19 | 2.727 [2.631–2.731] | 0.229 | — | — | 0.650 | — | 0.581 | 0.271 | 0.504 |
| 256 × 256 | 32.41 | 172.289 [158.379–173.291] | 0.694 | — | — | 0.781 | 0.987 | 0.905 | 0.844 | 0.851 |
| 512 × 512 | 64.62 | 1078.676 [975.119–1081.924] | 0.849 | — | — | 0.902 | — | 1.075 | 0.689 | 0.722 |
| Batch 8 × 480 | 8.92 | 4.323 [4.177–4.670] | 0.858 | 0.596 | 1.019 | 0.676 | 0.818 | 0.819 | 0.864 | 0.697 |
| Batch 16 × 997 | 28.44 | 96.532 [93.003–98.534] | 0.900 | 0.389 | — | 0.150 | — | 0.475 | 0.428 | 0.294 |
| Batch 64 × 1024 | 11.68 | 74.468 [71.426–79.224] | 0.883 | 0.653 | 0.981 | 0.651 | — | 0.921 | 0.661 | 0.341 |
| 16 × 15 × 32 | 13.47 | 24.708 [23.696–24.777] | 0.353 | — | — | 1.440 | — | 1.157 | 1.548 | 0.720 |
| 32 × 64 × 128 | 63.70 | 983.590 [960.237–1069.030] | 0.524 | — | — | 1.105 | — | 1.160 | 0.794 | 0.893 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 244.40 | 95.047 [93.569–101.422] | 0.990 | 0.379 | 0.586 | 1.852 | — |
| 262144 | 977.27 | 481.342 [469.502–510.057] | 0.976 | 0.477 | — | 2.663 | — |
| 1048576 | 6913.70 | 3463.226 [3274.109–3586.729] | 1.085 | 0.633 | — | 2.918 | — |
| 17 × 31 | 9.65 | 2.535 [2.482–2.691] | 0.265 | 0.056 | — | 0.527 | 0.076 |
| 256 × 256 | 28.62 | 112.369 [110.671–118.810] | 0.573 | 0.537 | 0.605 | 2.302 | 0.502 |
| 512 × 512 | 232.63 | 425.113 [418.683–620.736] | 0.464 | 0.827 | — | 2.928 | 0.964 |
| Batch 8 × 480 | 9.65 | 3.642 [3.627–3.752] | 0.984 | 0.093 | 0.199 | 1.863 | 0.868 |
| Batch 16 × 997 | 42.11 | 66.655 [65.479–81.366] | 1.184 | 0.132 | — | 2.621 | 0.427 |
| Batch 64 × 1024 | 12.67 | 50.902 [48.644–52.582] | 0.756 | 0.539 | — | 3.890 | 0.425 |
| 16 × 15 × 32 | 21.87 | 17.995 [17.540–18.181] | 0.289 | 0.457 | — | 2.220 | 0.183 |
| 32 × 64 × 128 | 215.23 | 445.038 [373.594–515.385] | 0.249 | 0.666 | — | 4.134 | 0.661 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 262.57 | 145.720 [144.503–159.343] | 1.010 | 0.467 | 0.789 | 1.685 | — |
| 262144 | 983.68 | 940.444 [888.055–1297.569] | 0.987 | 0.654 | — | 2.804 | — |
| 1048576 | 10313.63 | 6183.949 [6053.631–8987.915] | 0.927 | 0.794 | — | 2.468 | — |
| 17 × 31 | 8.52 | 2.667 [2.610–2.674] | 0.226 | 0.115 | — | 0.608 | 0.088 |
| 256 × 256 | 43.24 | 162.239 [161.388–172.123] | 0.664 | 0.644 | 0.516 | 2.377 | 1.086 |
| 512 × 512 | 745.93 | 623.452 [607.780–1422.910] | 0.609 | 0.570 | — | 2.510 | 0.782 |
| Batch 8 × 480 | 10.03 | 4.208 [4.157–4.312] | 0.839 | 0.135 | 0.145 | 1.646 | 0.706 |
| Batch 16 × 997 | 49.33 | 77.941 [73.377–84.916] | 1.104 | 0.248 | — | 1.422 | 0.257 |
| Batch 64 × 1024 | 10.86 | 76.676 [74.362–80.938] | 0.921 | 0.671 | — | 3.053 | 0.452 |
| 16 × 15 × 32 | 18.88 | 25.089 [23.846–25.198] | 0.355 | 0.367 | — | 2.002 | 0.131 |
| 32 × 64 × 128 | 323.55 | 775.746 [659.747–1508.731] | 0.521 | 1.008 | — | 3.936 | 0.519 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.83 | 0.030 [0.029–0.030] | 1.006 | 0.789 | 0.651 | 0.697 | — | 0.094 | 1.029 | 0.643 |
| 96 | 5.29 | 0.090 [0.090–0.092] | 0.912 | 0.473 | 0.951 | 0.463 | — | 0.181 | — | 0.649 |
| 256 | 10.25 | 0.200 [0.199–0.200] | 0.845 | 0.574 | 0.995 | 0.522 | — | 0.219 | 1.102 | 1.038 |
| 441 | 8.92 | 0.485 [0.484–0.486] | 0.442 | 0.138 | — | 0.392 | — | 0.193 | — | — |
| 480 | 4.42 | 0.419 [0.418–0.421] | 0.922 | 0.421 | 1.057 | 0.672 | 0.842 | 0.254 | — | 0.697 |
| 512 | 7.50 | 0.415 [0.411–0.435] | 0.908 | 0.552 | 1.041 | 0.629 | — | 0.251 | 1.171 | 1.012 |
| 960 | 6.50 | 0.875 [0.859–0.882] | 0.915 | 0.425 | 1.121 | 0.592 | — | 0.277 | — | 0.665 |
| 997 | 21.04 | 4.716 [4.559–4.725] | 0.949 | 0.363 | — | 0.157 | 0.181 | 0.180 | — | — |
| 1024 | 11.79 | 0.864 [0.859–0.875] | 0.899 | 0.539 | 1.095 | 0.686 | 0.869 | 0.262 | 1.183 | 0.648 |
| 1152 | 14.29 | 1.056 [1.051–1.104] | 0.918 | 0.349 | 1.080 | 0.705 | — | 0.261 | — | — |
| 1536 | 13.58 | 1.398 [1.395–1.417] | 0.917 | 0.539 | 1.090 | 0.784 | — | 0.268 | — | 0.734 |
| 1920 | 19.88 | 1.863 [1.853–1.880] | 0.916 | 0.368 | 1.109 | 0.701 | — | 0.284 | — | 0.798 |
| 2048 | 11.50 | 1.878 [1.862–1.883] | 0.918 | 0.531 | 1.064 | 0.742 | — | 0.278 | 1.196 | 0.870 |
| 3528 | 24.00 | 4.231 [4.214–4.320] | 0.972 | 0.332 | — | 0.689 | — | 0.216 | — | — |
| 4093 | 64.17 | 21.171 [21.114–21.517] | 0.890 | 0.318 | — | 0.182 | — | 0.178 | — | — |
| 4096 | 17.12 | 4.003 [3.834–4.343] | 0.921 | 0.503 | 1.077 | 0.711 | 0.836 | 0.291 | 1.142 | 0.986 |
| 8192 | 25.50 | 9.041 [8.835–9.550] | 0.909 | 0.537 | 0.986 | 0.699 | — | 0.296 | — | 1.084 |
| 11025 | 48.62 | 16.491 [16.479–16.535] | 0.404 | 0.198 | — | 0.318 | — | 0.246 | — | — |
| 44100 | 94.46 | 78.596 [77.694–79.045] | 0.875 | 0.254 | — | 0.700 | — | 0.243 | — | — |
| 48000 | 150.79 | 75.335 [74.784–77.569] | 0.973 | 0.238 | 0.822 | 0.595 | — | 0.321 | — | — |
| 65536 | 169.83 | 94.008 [92.151–95.125] | 0.965 | 0.555 | 0.576 | 0.499 | 0.753 | 0.273 | — | 1.271 |
| 65537 | 530.62 | 310.006 [307.850–314.556] | 0.980 | 0.198 | — | 0.139 | — | 0.117 | — | — |
| 262144 | 664.88 | 447.354 [445.969–448.406] | 0.985 | 0.606 | 0.669 | 0.388 | — | 0.290 | — | 1.270 |
| 1048576 | 2681.00 | 2258.750 [2220.209–2661.479] | 1.022 | 0.677 | 0.790 | 0.416 | — | 0.311 | — | 1.155 |
| 17 × 31 | 7.79 | 2.304 [2.288–2.341] | 0.211 | — | — | 0.554 | — | 0.584 | — | — |
| 256 × 256 | 13.29 | 108.534 [108.044–111.422] | 0.532 | — | — | 0.606 | 0.921 | 0.689 | — | — |
| 512 × 512 | 23.67 | 471.542 [469.250–481.698] | 0.580 | — | — | 0.717 | — | 0.672 | — | — |
| Batch 8 × 480 | 6.58 | 3.387 [3.387–3.412] | 0.913 | 0.427 | 1.039 | 0.722 | 0.965 | 0.576 | — | 0.672 |
| Batch 16 × 997 | 20.75 | 75.653 [73.781–77.329] | 0.946 | 0.365 | — | 0.157 | — | 0.446 | — | — |
| Batch 64 × 1024 | 12.42 | 57.229 [56.911–58.557] | 0.900 | 0.524 | 0.990 | 0.701 | — | 0.568 | 1.110 | 0.590 |
| 16 × 15 × 32 | 12.00 | 19.341 [19.153–19.440] | 0.306 | — | — | 1.692 | — | 0.592 | — | — |
| 32 × 64 × 128 | 19.96 | 615.448 [606.656–644.344] | 0.427 | — | — | 0.987 | — | 0.752 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.67 | 0.035 [0.035–0.035] | 1.024 | 0.726 | 0.586 | 0.962 | — | 0.112 | 0.404 | 0.497 |
| 96 | 7.42 | 0.131 [0.131–0.132] | 0.920 | 0.553 | 0.870 | 0.973 | — | 0.251 | — | 0.504 |
| 256 | 6.96 | 0.346 [0.341–0.347] | 0.964 | 0.676 | 1.045 | 0.963 | — | 0.366 | 0.482 | 0.717 |
| 441 | 9.42 | 0.846 [0.846–0.858] | 0.438 | 0.206 | — | 0.699 | — | 0.333 | — | — |
| 480 | 6.04 | 0.699 [0.696–0.711] | 0.913 | 0.544 | 0.996 | 0.830 | 0.930 | 0.407 | — | 0.500 |
| 512 | 7.46 | 0.696 [0.678–0.704] | 0.905 | 0.618 | 0.971 | 0.870 | — | 0.384 | 0.444 | 0.686 |
| 960 | 10.42 | 1.552 [1.538–1.554] | 0.925 | 0.557 | 1.078 | 0.933 | — | 0.469 | — | 0.526 |
| 997 | 23.79 | 7.441 [7.341–7.486] | 0.895 | 0.302 | — | 0.241 | 0.273 | 0.243 | — | — |
| 1024 | 8.96 | 1.555 [1.536–1.599] | 0.939 | 0.651 | 1.100 | 0.898 | 0.956 | 0.444 | 0.456 | 0.700 |
| 1152 | 13.21 | 1.809 [1.782–1.819] | 0.908 | 0.431 | 1.000 | 0.821 | — | 0.424 | — | — |
| 1536 | 14.42 | 2.361 [2.336–2.361] | 0.896 | 0.632 | 1.003 | 0.888 | — | 0.432 | — | 0.441 |
| 1920 | 12.00 | 3.165 [3.162–3.214] | 0.900 | 0.435 | 1.006 | 0.831 | — | 0.467 | — | 0.475 |
| 2048 | 12.33 | 3.174 [3.144–3.876] | 0.897 | 0.562 | 0.926 | 0.855 | — | 0.441 | 0.438 | 0.695 |
| 3528 | 23.00 | 8.409 [8.407–8.424] | 0.974 | 0.508 | — | 0.986 | — | 0.393 | — | — |
| 4093 | 70.00 | 38.836 [38.617–39.186] | 0.970 | 0.317 | — | 0.304 | — | 0.234 | — | — |
| 4096 | 13.50 | 7.480 [7.410–7.499] | 0.881 | 0.632 | 1.039 | 0.872 | 0.867 | 0.499 | 0.446 | 0.727 |
| 8192 | 25.71 | 17.161 [17.078–17.501] | 0.937 | 0.626 | 0.895 | 0.868 | — | 0.433 | — | 0.808 |
| 11025 | 48.83 | 32.113 [31.961–32.203] | 0.378 | 0.260 | — | 0.605 | — | 0.375 | — | — |
| 44100 | 105.42 | 151.781 [151.667–152.321] | 0.880 | 0.397 | — | 0.942 | — | 0.361 | — | — |
| 48000 | 149.54 | 137.018 [136.260–137.480] | 0.982 | 0.320 | 0.832 | 0.771 | — | 0.462 | — | — |
| 65536 | 170.50 | 178.906 [178.779–180.924] | 0.957 | 0.606 | 0.458 | 0.587 | 0.884 | 0.415 | — | 0.478 |
| 65537 | 589.25 | 554.464 [551.536–562.094] | 1.002 | 0.251 | — | 0.146 | — | 0.189 | — | — |
| 262144 | 677.08 | 836.719 [823.729–837.646] | 0.954 | 0.658 | 0.629 | 0.482 | — | 0.415 | — | 0.444 |
| 1048576 | 2676.58 | 4101.730 [4048.438–4270.438] | 1.003 | 0.648 | 0.703 | 0.451 | — | 0.446 | — | 0.471 |
| 17 × 31 | 9.62 | 2.865 [2.720–2.940] | 0.221 | — | — | 0.536 | — | 0.446 | — | — |
| 256 × 256 | 17.25 | 181.010 [179.458–186.167] | 0.652 | — | — | 0.893 | 1.030 | 0.767 | — | — |
| 512 × 512 | 30.17 | 840.917 [840.906–876.740] | 0.724 | — | — | 0.923 | — | 0.769 | — | — |
| Batch 8 × 480 | 7.33 | 5.628 [5.620–5.663] | 0.912 | 0.546 | 0.966 | 0.845 | 0.911 | 0.626 | — | 0.503 |
| Batch 16 × 997 | 24.67 | 118.283 [118.266–120.092] | 0.904 | 0.300 | — | 0.240 | — | 0.348 | — | — |
| Batch 64 × 1024 | 7.42 | 102.065 [101.792–103.466] | 0.913 | 0.620 | 0.970 | 0.849 | — | 0.661 | 0.453 | 0.704 |
| 16 × 15 × 32 | 11.33 | 30.730 [30.521–30.930] | 0.473 | — | — | 2.155 | — | 0.609 | — | — |
| 32 × 64 × 128 | 36.50 | 955.854 [939.427–958.271] | 0.563 | — | — | 1.267 | — | 0.782 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 165.46 | 87.146 [86.948–90.424] | 1.004 | 0.530 | 0.784 | — |
| 262144 | 691.46 | 322.229 [319.125–329.833] | 0.980 | 0.467 | — | — |
| 1048576 | 2927.08 | 1496.062 [1451.896–1522.208] | 0.974 | 0.566 | — | — |
| 17 × 31 | 9.50 | 2.390 [2.370–2.392] | 0.220 | 0.112 | — | 0.091 |
| 256 × 256 | 22.46 | 73.688 [71.112–74.633] | 0.547 | 0.775 | 0.842 | 0.625 |
| 512 × 512 | 46.79 | 191.979 [188.375–192.469] | 0.444 | 0.778 | — | 0.682 |
| Batch 8 × 480 | 10.83 | 3.346 [3.344–3.379] | 0.919 | 0.115 | 0.143 | 0.581 |
| Batch 16 × 997 | 38.83 | 36.683 [36.646–37.961] | 0.934 | 0.233 | — | 0.219 |
| Batch 64 × 1024 | 21.62 | 33.216 [31.260–33.755] | 0.952 | 0.588 | — | 0.557 |
| 16 × 15 × 32 | 13.62 | 19.077 [19.066–19.225] | 0.296 | 0.464 | — | 0.246 |
| 32 × 64 × 128 | 52.96 | 224.302 [223.094–236.688] | 0.378 | 1.038 | — | 0.583 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 170.17 | 145.917 [143.805–147.917] | 1.002 | 0.832 | 1.036 | — |
| 262144 | 659.75 | 555.167 [547.562–573.708] | 0.977 | 0.726 | — | — |
| 1048576 | 3017.08 | 2852.604 [2754.125–2891.834] | 0.843 | 0.734 | — | — |
| 17 × 31 | 9.08 | 2.720 [2.700–2.787] | 0.213 | 0.095 | — | 0.068 |
| 256 × 256 | 36.75 | 100.922 [100.115–104.490] | 0.559 | 0.923 | 0.980 | 0.761 |
| 512 × 512 | 94.38 | 294.479 [293.365–317.323] | 0.543 | 1.023 | — | 0.693 |
| Batch 8 × 480 | 8.12 | 5.598 [5.583–5.627] | 0.910 | 0.193 | 0.264 | 0.619 |
| Batch 16 × 997 | 40.21 | 47.990 [47.540–53.760] | 0.930 | 0.330 | — | 0.240 |
| Batch 64 × 1024 | 28.67 | 45.102 [42.622–53.229] | 0.766 | 0.800 | — | 0.579 |
| 16 × 15 × 32 | 10.54 | 28.036 [27.956–28.066] | 0.422 | 0.646 | — | 0.320 |
| 32 × 64 × 128 | 83.83 | 356.979 [334.698–382.396] | 0.520 | 1.167 | — | 0.795 |
