# Blood FFT v0.4.1 performance

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **46% / 40%** on the Intel Core Ultra 9 275HX and **40% / 39%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.80× / 0.70× the time on Intel and 0.42× / 0.54× the time on Apple. On Intel, 546 f32 lengths still took over 3% longer than RealFFT. See the [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. When the remaining prime has a short direct butterfly or a smooth period, the [opening pass](../fft/real/factor.blood) runs four columns together. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
- Smooth outer axes process four adjacent columns in each vector. This also works for an incomplete final group. When there are enough independent planes, each task processes whole planes in place on eligible axes through 128. Dense complex rows feed the packet workspace directly from the input and apply inverse scaling during the store.
- For short packed real inverses the butterflies can run in reverse stage order and write through the final permutation, avoiding a full extra pass. The existing traversal keeps better locality as the data grow. On wide-vector profiles the f32 path also processes eight complex samples per packet for eligible factorizations.
- Four-worker performance still trails oneMKL on Intel. Intel Instant keeps single binary rows serial. In an explicit four-way split, a large binary row still opens and closes on one thread. A batch uses private output tiles and a second dispatch to copy results. These costs limit scaling. A worker budget is a maximum, and some plans run serially. For repeated use, measure both serial and parallel choices with the intended pool.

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
| v0.4.0 | 32 | 0.823 [0.826–0.870] | 27 | 0.889 [0.886–0.894] | 29 |
| RealFFT | 27 | 0.699 [0.689–0.707] | 26 | 0.643 [0.640–0.648] | 26 |
| PFFFT | 19 | 0.951 [0.934–0.951] | 13 | 0.922 [0.906–0.932] | 12 |
| FFTW ESTIMATE | 32 | 0.484 [0.484–0.499] | 31 | 0.682 [0.678–0.685] | 31 |
| FFTW MEASURE | 7 | 0.739 [0.709–0.744] | 7 | 0.823 [0.823–0.873] | 7 |
| oneMKL | 32 | 1.028 [1.003–1.041] | 15 | 0.899 [0.878–0.915] | 26 |
| AOCL-FFTZ | 32 | 0.856 [0.855–0.864] | 24 | 0.695 [0.677–0.738] | 27 |
| PocketFFT | 32 | 0.311 [0.308–0.312] | 31 | 0.332 [0.324–0.337] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.755 [0.582–0.789] | 9 | 0.895 [0.794–0.897] | 10 |
| FFTW ESTIMATE | 11 | 0.441 [0.408–0.493] | 10 | 0.581 [0.460–0.600] | 9 |
| FFTW MEASURE | 3 | 0.579 [0.564–0.616] | 3 | 0.637 [0.593–0.638] | 3 |
| oneMKL | 11 | 2.168 [1.870–2.305] | 1 | 2.131 [1.987–2.357] | 1 |
| PocketFFT | 8 | 0.494 [0.396–0.504] | 8 | 0.506 [0.365–0.469] | 8 |

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.913 [0.915–0.921] | 32 | 0.915 [0.908–0.922] | 32 |
| RealFFT | 27 | 0.460 [0.446–0.482] | 27 | 0.558 [0.554–0.558] | 27 |
| PFFFT | 19 | 1.029 [1.018–1.044] | 9 | 0.967 [0.962–0.971] | 13 |
| FFTW ESTIMATE | 32 | 0.681 [0.677–0.691] | 30 | 0.866 [0.858–0.868] | 27 |
| FFTW MEASURE | 7 | 0.867 [0.867–0.874] | 6 | 0.898 [0.897–0.906] | 6 |
| PocketFFT | 32 | 0.282 [0.280–0.282] | 32 | 0.440 [0.433–0.442] | 32 |
| CMSIS-DSP | 7 | 1.157 [1.137–1.176] | 1 | 0.447 [0.442–0.449] | 7 |
| vDSP | 17 | 0.790 [0.757–0.790] | 11 | 0.501 [0.501–0.522] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.912 [0.730–0.931] | 11 | 0.878 [0.735–0.880] | 11 |
| FFTW ESTIMATE | 11 | 0.485 [0.471–0.560] | 9 | 0.723 [0.723–0.750] | 8 |
| FFTW MEASURE | 3 | 0.769 [0.701–0.852] | 2 | 0.922 [0.677–1.126] | 2 |
| PocketFFT | 8 | 0.583 [0.557–0.621] | 7 | 0.677 [0.667–0.717] | 7 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.540 [0.539–0.543] | 2103 / 37 | 0.603 [0.603–0.604] | 2042 / 51 |
| Intel | RealFFT | 2323 / 2323 | 0.805 [0.802–0.805] | 1634 / 546 | 0.704 [0.694–0.706] | 1916 / 332 |
| Intel | oneMKL | 2323 / 2323 | 0.796 [0.791–0.801] | 1513 / 722 | 0.638 [0.620–0.651] | 1786 / 476 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.510 [0.508–0.513] | 2170 / 113 | 0.551 [0.545–0.554] | 2036 / 226 |
| Intel | PFFFT | 37 / 37 | 0.962 [0.933–0.962] | 20 / 10 | 0.974 [0.952–0.998] | 18 / 14 |
| Intel | PocketFFT | 2323 / 2323 | 0.358 [0.356–0.363] | 2081 / 206 | 0.408 [0.408–0.411] | 1996 / 290 |
| Apple | v0.4.0 | 2323 / 2323 | 0.599 [0.598–0.604] | 2176 / 12 | 0.614 [0.615–0.616] | 2147 / 12 |
| Apple | RealFFT | 2323 / 2323 | 0.424 [0.423–0.426] | 2145 / 146 | 0.537 [0.537–0.538] | 2127 / 167 |
| Apple | PFFFT | 37 / 37 | 1.025 [1.013–1.026] | 15 / 18 | 0.960 [0.959–0.968] | 20 / 7 |
| Apple | CMSIS-DSP | 8 / 8 | 1.143 [1.140–1.168] | 1 / 6 | 0.442 [0.426–0.441] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.743 [0.739–0.766] | 27 / 9 | 0.494 [0.492–0.506] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.374 [0.371–0.373] | 2155 / 107 | 0.537 [0.533–0.535] | 1868 / 415 |


**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.478× the v0.4.0 time, 0.880× RealFFT time and 1.031× oneMKL time. A difficult factor used to turn the entire packed row into a padded convolution. The new opening pass isolates many of those factors. On the 779 odd composites with such factors, Blood used 0.481× its previous time. On the 330 primes of length 37 and above, it took 0.616× RealFFT time. For the 20 powers of two it took 1.094× oneMKL time. A different mixture of lengths can change the ranking.

## Do the gains extend to other shapes?

The table compares v0.4.1 with v0.4.0 across complete families of applicable sizes. It also includes a neighborhood of the earlier 512-point crossover. A smooth length here has only factors 2, 3, 5 and 7. Each cell gives the median of per-shape time ratios and the count of cases **over 3% faster / over 3% slower**. Values within 3% are uncounted. This is a diagnostic, separate from the unseen-length validation.

| Family | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| Odd, non-smooth through 31 | 7 | 0.168 (7/0) | 0.157 (7/0) | 0.159 (7/0) | 0.167 (7/0) |
| Same outer lengths with even rows | 7 | 0.447 (7/0) | 0.389 (7/0) | 0.359 (7/0) | 0.348 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.603 (7/0) | 0.644 (7/0) | 0.579 (7/0) | 0.703 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.560 (126/0) | 0.641 (126/0) | 0.561 (126/0) | 0.721 (126/0) |
| All direct eight-lane lengths | 83 | 0.796 (83/0) | 0.922 (48/0) | 0.916 (62/0) | 0.943 (53/0) |
| 481–544 excluding 512 | 63 | 0.531 (55/0) | 0.607 (56/3) | 0.587 (56/0) | 0.642 (56/0) |
| Long batches, four workers | 14 | 0.785 (14/0) | 0.891 (12/0) | 0.941 (9/1) | 0.958 (10/0) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.556–0.565 and 0.637–0.646 on Intel and from 0.553–0.573 and 0.715–0.731 on Apple, f32 then f64. Intel f32 batch medians spanned 0.774–0.798. Parallel measurements varied more than serial measurements.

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

DCT-IV and DST-IV previously padded an input of length n to a real transform of length 2n. For even n, a pair of opposite samples now supplies each input of a complex transform of length n/2. For odd n, a signed permutation reduces the work to a real transform of length n. Both kinds took less time than PocketFFT at all seven lengths on both CPUs and in both precisions. The Apple f64 complex pair was close to FFTW at 0.999×, with a range of process medians spanning 1.0.

Use the [row driver](../bench/suite/README.md#transform-rows) with seeds 0–4. The seven public lengths are 32, 480, 997, 1,024, 4,093, 16,384 and 44,100. These are separate from the [older, differently sampled panel](transform-results.md). Use one worker and sum independently timed warm forward and inverse calls. Each cell gives the median of seven paired medians, the range of the five process medians and the number of lengths where Blood took less time in parentheses. FFTW used ESTIMATE. The Apple FFTW 3.3.11 build enabled NEON. Each host passed 6,828 direction and normalization checks across the three libraries. Worst peak-relative or relative L2 error was below 9.6e−7 in f32 and 1.91e−14 in f64.

| Host | Row | f32 / FFTW | f32 / PocketFFT | f64 / FFTW | f64 / PocketFFT |
|---|---|---:|---:|---:|---:|
| Intel | Complex | 0.91 [0.903–0.945] (5) | 0.324 [0.313–0.333] (7) | 0.693 [0.693–0.8] (5) | 0.475 [0.439–0.489] (7) |
| Intel | Real | 0.583 [0.558–0.584] (7) | 0.283 [0.269–0.315] (7) | 0.69 [0.648–0.751] (7) | 0.296 [0.267–0.303] (7) |
| Intel | DCT-I | 0.607 [0.58–0.632] (6) | 0.82 [0.793–0.85] (7) | 0.474 [0.467–0.481] (6) | 0.621 [0.591–0.634] (6) |
| Intel | DCT-II | 0.381 [0.374–0.409] (6) | 0.584 [0.546–0.59] (7) | 0.441 [0.405–0.448] (7) | 0.549 [0.522–0.568] (7) |
| Intel | DCT-III | 0.388 [0.379–0.401] (7) | 0.573 [0.563–0.602] (7) | 0.435 [0.419–0.489] (6) | 0.554 [0.524–0.567] (7) |
| Intel | DCT-IV | 0.416 [0.411–0.428] (7) | 0.426 [0.407–0.434] (7) | 0.487 [0.483–0.503] (7) | 0.545 [0.474–0.564] (7) |
| Intel | DST-I | 0.456 [0.442–0.48] (7) | 0.527 [0.506–0.555] (6) | 0.466 [0.449–0.496] (6) | 0.636 [0.617–0.72] (6) |
| Intel | DST-II | 0.385 [0.378–0.398] (7) | 0.55 [0.416–0.554] (7) | 0.435 [0.432–0.457] (7) | 0.542 [0.421–0.548] (7) |
| Intel | DST-III | 0.39 [0.372–0.398] (7) | 0.544 [0.51–0.558] (7) | 0.433 [0.415–0.448] (7) | 0.524 [0.499–0.537] (7) |
| Intel | DST-IV | 0.43 [0.421–0.438] (6) | 0.405 [0.404–0.417] (7) | 0.482 [0.467–0.485] (7) | 0.51 [0.504–0.524] (7) |
| Intel | Hartley | 0.335 [0.317–0.338] (6) | 0.416 [0.405–0.421] (7) | 0.428 [0.411–0.456] (6) | 0.415 [0.397–0.436] (7) |
| Apple | Complex | 0.98 [0.973–1.003] (5) | 0.337 [0.328–0.393] (7) | 0.999 [0.953–1.018] (4) | 0.584 [0.557–0.6] (7) |
| Apple | Real | 0.698 [0.688–0.707] (7) | 0.258 [0.25–0.261] (7) | 0.861 [0.851–0.864] (6) | 0.404 [0.395–0.411] (7) |
| Apple | DCT-I | 0.434 [0.426–0.448] (7) | 0.604 [0.593–0.619] (7) | 0.454 [0.45–0.46] (7) | 0.631 [0.625–0.646] (6) |
| Apple | DCT-II | 0.517 [0.514–0.523] (7) | 0.405 [0.395–0.407] (7) | 0.672 [0.663–0.675] (6) | 0.524 [0.505–0.537] (7) |
| Apple | DCT-III | 0.517 [0.513–0.518] (6) | 0.4 [0.392–0.406] (7) | 0.695 [0.687–0.703] (6) | 0.529 [0.51–0.54] (7) |
| Apple | DCT-IV | 0.594 [0.579–0.606] (6) | 0.56 [0.534–0.563] (7) | 0.763 [0.743–0.791] (6) | 0.609 [0.59–0.62] (7) |
| Apple | DST-I | 0.331 [0.33–0.334] (6) | 0.46 [0.458–0.465] (6) | 0.474 [0.467–0.496] (6) | 0.523 [0.519–0.533] (6) |
| Apple | DST-II | 0.516 [0.512–0.56] (6) | 0.375 [0.346–0.446] (7) | 0.725 [0.706–0.741] (6) | 0.545 [0.53–0.557] (7) |
| Apple | DST-III | 0.507 [0.502–0.523] (6) | 0.376 [0.368–0.383] (7) | 0.723 [0.721–0.743] (6) | 0.545 [0.491–0.571] (7) |
| Apple | DST-IV | 0.599 [0.58–0.602] (6) | 0.507 [0.49–0.51] (7) | 0.771 [0.761–0.778] (6) | 0.557 [0.51–0.561] (7) |
| Apple | Hartley | 0.514 [0.484–0.535] (6) | 0.37 [0.36–0.38] (7) | 0.732 [0.731–0.8] (6) | 0.499 [0.485–0.511] (7) |

## Fixed-point transforms

The first two stages use rounded averages and quarter turns, retaining the intermediate rounding and saturation. Native plans [split Q31 coefficients](precision.md#fixed-point) to preserve exact rounding in binary64 lanes. The plans also check whether a tile has enough headroom to omit saturation. The timing inputs have this headroom. Full-scale inputs can take longer. Q31 shares the exact residual between both outputs and rounds each independently. The native path now uses packed stages for tiles of up to 4,096 points. At 4,096 points, the probe recorded 163,728 bytes of cumulative heap allocation during planning, up from 32,776 for v0.4.0 on each host. This includes temporary roots. The vector workspace uses up to 64 KiB of stack.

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

The [Gaussian plan](special.md#error-bound) uses one FFT at all supported tolerances. It stores a short stencil per point. At 1,024 f64 complex inputs and outputs and tolerance 1e−12 on Apple, type 1 fell from 117.1 µs in the [v0.4.0 measurements](advanced-results.md#warm-specialist-plans) to 16.9 µs. Type 2 fell from 151.0 to 14.3 µs. Both now beat a precomputed dense complex matrix at this size. The direct reference needs 16 MiB for the matrix. The [setup measurements](../BENCHMARKS.md#footprint-and-setup) show the extra cost of storing weights at tighter tolerances. No other NUFFT or Zoom FFT library was timed.

| Transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 1e−2 | 6.5 [6.3–6.6] | 463.7 [439.5–539.1] | 8.8 [8.6–8.9] | 91.3 [88.0–94.3] |
| Type 1, 1e−12 | 11.7 [11.5–12.2] | 491.9 [435.1–617.5] | 16.9 [16.7–16.9] | 91.2 [87.9–94.3] |
| Type 2, 1e−2 | 5.9 [5.8–21.2] | 504.7 [455.8–642.7] | 7.8 [7.7–7.9] | 94.5 [91.5–113.9] |
| Type 2, 1e−12 | 12.1 [11.7–12.7] | 529.6 [450.1–546.6] | 14.3 [13.5–14.5] | 93.2 [91.3–116.8] |
| Zoom [−0.125, 0.125) | 7.5 [7.2–10.2] | 489.9 [435.5–555.2] | 9.8 [9.5–9.9] | 92.3 [90.9–92.9] |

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

Plan and pair columns give the v0.4.1 median construction time and warm normalized pair time in **µs**. Brackets span the three process pair means. All other columns are per-shape median time ratios. AOCL-FFTZ and Apple FFTW each ran separately with the same Blood binary. Their ratios use the paired Blood times from those runs. Batches contain independent rows. Other multidimensional shapes are full transforms. The four-worker data are particularly noisy. Some four-worker measurements have wide ranges. For example, the Intel f32 batch of 16 rows of length 997 took 56–115 µs in the three runs.

### Intel f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 7.22 | 0.030 [0.029–0.031] | 0.959 | 0.610 | 0.598 | 0.545 | — | 0.769 | 0.504 | 0.126 |
| 96 | 6.25 | 0.090 [0.087–0.093] | 0.961 | 0.933 | 1.046 | 0.377 | — | 0.939 | 0.260 | 0.227 |
| 256 | 6.41 | 0.200 [0.190–0.202] | 0.822 | 0.742 | 1.084 | 0.502 | — | 1.208 | 1.069 | 0.246 |
| 441 | 13.81 | 1.010 [1.000–1.062] | 0.999 | 1.036 | — | 0.593 | — | 0.883 | 1.877 | 0.592 |
| 480 | 8.62 | 0.451 [0.440–0.463] | 0.979 | 0.879 | 1.177 | 0.601 | 0.821 | 1.153 | 1.317 | 0.302 |
| 512 | 10.08 | 0.374 [0.373–0.423] | 0.823 | 0.748 | 1.025 | 0.492 | — | 1.250 | 1.046 | 0.260 |
| 960 | 11.08 | 0.791 [0.732–0.792] | 0.782 | 0.650 | 0.976 | 0.430 | — | 0.900 | 0.852 | 0.292 |
| 997 | 27.07 | 4.811 [4.733–4.874] | 0.930 | 0.660 | — | 0.130 | 0.147 | 0.822 | 0.564 | 0.232 |
| 1024 | 12.26 | 0.770 [0.757–0.787] | 0.732 | 0.683 | 1.026 | 0.452 | 0.681 | 1.210 | 0.966 | 0.276 |
| 1152 | 11.27 | 0.927 [0.913–0.939] | 0.785 | 0.717 | 0.965 | 0.588 | — | 0.937 | 0.906 | 0.280 |
| 1536 | 14.38 | 1.215 [1.205–1.243] | 0.791 | 0.685 | 0.942 | 0.425 | — | 0.959 | 0.786 | 0.282 |
| 1920 | 17.05 | 1.613 [1.581–1.658] | 0.808 | 0.655 | 0.934 | 0.437 | — | 0.924 | 0.853 | 0.310 |
| 2048 | 17.34 | 1.669 [1.639–1.698] | 0.764 | 0.671 | 0.951 | 0.473 | — | 1.256 | 0.885 | 0.306 |
| 3528 | 30.78 | 4.000 [3.829–4.008] | 0.995 | 0.793 | — | 0.477 | — | 1.160 | 0.910 | 0.348 |
| 4093 | 68.73 | 23.223 [22.764–23.791] | 0.948 | 0.389 | — | 0.147 | — | 0.716 | 0.441 | 0.135 |
| 4096 | 29.98 | 3.528 [3.354–3.528] | 0.756 | 0.662 | 0.890 | 0.474 | 0.710 | 1.090 | 0.841 | 0.313 |
| 8192 | 52.44 | 7.917 [7.444–8.189] | 0.793 | 0.689 | 0.468 | 0.461 | — | 1.023 | 0.832 | 0.252 |
| 11025 | 109.71 | 38.840 [38.654–40.691] | 1.001 | 0.941 | — | 0.561 | — | 0.784 | 1.855 | 0.816 |
| 44100 | 440.38 | 79.754 [77.964–85.001] | 1.013 | 0.704 | — | 0.611 | — | 1.033 | 0.965 | 0.341 |
| 48000 | 299.72 | 55.244 [54.781–58.164] | 0.815 | 0.620 | 0.471 | 0.446 | — | 0.844 | 0.692 | 0.299 |
| 65536 | 228.77 | 99.757 [96.400–101.158] | 1.037 | 0.840 | 0.498 | 0.562 | 0.771 | 1.273 | 0.869 | 0.332 |
| 65537 | 726.68 | 342.305 [334.380–351.503] | 0.962 | 0.599 | — | 0.147 | — | 0.170 | 0.257 | 0.165 |
| 262144 | 890.33 | 525.006 [514.008–535.448] | 1.056 | 0.857 | 0.546 | 0.565 | — | 1.180 | 0.783 | 0.332 |
| 1048576 | 3741.86 | 3204.066 [3162.535–3468.453] | 1.000 | 0.726 | 0.471 | 0.534 | — | 0.967 | 0.772 | 0.390 |
| 17 × 31 | 10.20 | 2.690 [2.581–2.704] | 0.268 | — | — | 0.913 | — | 0.677 | 0.346 | 0.777 |
| 256 × 256 | 19.59 | 110.267 [109.122–116.211] | 0.554 | — | — | 0.636 | 0.840 | 1.187 | 0.926 | 0.854 |
| 512 × 512 | 40.21 | 589.807 [569.389–624.208] | 0.684 | — | — | 0.709 | — | 1.345 | 0.830 | 0.798 |
| Batch 8 × 480 | 10.01 | 3.549 [3.424–3.635] | 0.992 | 0.782 | 1.109 | 0.474 | 0.739 | 1.114 | 1.287 | 0.874 |
| Batch 16 × 997 | 28.04 | 80.164 [79.620–80.511] | 0.974 | 0.699 | — | 0.133 | — | 0.814 | 0.572 | 0.508 |
| Batch 64 × 1024 | 13.59 | 49.019 [48.596–52.558] | 0.737 | 0.674 | 0.951 | 0.429 | — | 1.158 | 0.858 | 0.393 |
| 16 × 15 × 32 | 14.46 | 18.835 [18.529–19.078] | 0.299 | — | — | 1.020 | — | 1.316 | 2.098 | 0.880 |
| 32 × 64 × 128 | 33.86 | 636.905 [620.825–666.630] | 0.442 | — | — | 0.826 | — | 1.825 | 1.396 | 1.013 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.77 | 0.039 [0.039–0.040] | 0.991 | 0.706 | 0.672 | 0.777 | — | 0.841 | 0.668 | 0.160 |
| 96 | 8.04 | 0.103 [0.099–0.105] | 0.891 | 0.705 | 0.917 | 0.500 | — | 0.852 | 0.293 | 0.241 |
| 256 | 5.69 | 0.259 [0.257–0.261] | 0.877 | 0.753 | 1.024 | 0.598 | — | 0.987 | 0.953 | 0.283 |
| 441 | 10.70 | 1.480 [1.459–1.545] | 0.979 | 1.039 | — | 0.847 | — | 1.212 | 2.114 | 0.737 |
| 480 | 10.04 | 0.554 [0.512–0.560] | 0.884 | 0.631 | 1.104 | 0.721 | 0.929 | 0.838 | 1.018 | 0.337 |
| 512 | 7.42 | 0.531 [0.527–0.560] | 0.921 | 0.691 | 1.101 | 0.683 | — | 0.999 | 0.926 | 0.311 |
| 960 | 9.64 | 1.109 [1.082–1.139] | 0.883 | 0.590 | 1.094 | 0.600 | — | 0.747 | 0.663 | 0.352 |
| 997 | 31.07 | 5.525 [5.473–5.986] | 0.877 | 0.395 | — | 0.142 | 0.161 | 0.440 | 0.379 | 0.200 |
| 1024 | 8.32 | 1.058 [1.057–1.152] | 0.862 | 0.594 | 1.056 | 0.691 | 0.816 | 0.994 | 0.765 | 0.310 |
| 1152 | 12.52 | 1.378 [1.324–1.380] | 0.909 | 0.640 | 1.042 | 0.700 | — | 0.757 | 0.642 | 0.328 |
| 1536 | 11.54 | 1.738 [1.730–1.815] | 0.872 | 0.593 | 0.929 | 0.787 | — | 0.763 | 0.626 | 0.312 |
| 1920 | 14.19 | 2.372 [2.274–2.488] | 0.868 | 0.602 | 0.939 | 0.671 | — | 0.769 | 0.774 | 0.343 |
| 2048 | 11.47 | 2.394 [2.250–2.456] | 0.857 | 0.610 | 0.831 | 0.739 | — | 0.956 | 0.718 | 0.324 |
| 3528 | 30.27 | 6.536 [6.503–6.646] | 0.998 | 0.839 | — | 0.837 | — | 0.958 | 0.843 | 0.357 |
| 4093 | 76.71 | 33.228 [33.087–33.853] | 1.003 | 0.344 | — | 0.179 | — | 0.554 | 0.360 | 0.200 |
| 4096 | 18.34 | 5.267 [5.212–5.590] | 0.892 | 0.643 | 0.493 | 0.723 | 0.855 | 0.913 | 0.635 | 0.259 |
| 8192 | 33.48 | 13.332 [12.376–13.994] | 0.962 | 0.707 | 0.454 | 0.581 | — | 0.941 | 0.608 | 0.264 |
| 11025 | 130.78 | 63.569 [63.170–65.008] | 0.994 | 0.990 | — | 0.868 | — | 1.186 | 1.813 | 0.772 |
| 44100 | 439.67 | 131.703 [127.395–132.412] | 1.016 | 0.903 | — | 0.846 | — | 0.990 | 1.008 | 0.351 |
| 48000 | 238.76 | 104.718 [103.230–114.598] | 1.006 | 0.672 | 0.558 | 0.666 | — | 0.830 | 0.798 | 0.361 |
| 65536 | 254.23 | 151.982 [134.944–155.640] | 0.987 | 0.661 | 0.447 | 0.562 | 0.780 | 0.886 | 0.593 | 0.292 |
| 65537 | 856.34 | 468.714 [462.958–484.525] | 0.966 | 0.325 | — | 0.163 | — | 0.096 | 0.171 | 0.121 |
| 262144 | 886.37 | 876.373 [867.413–1158.029] | 0.972 | 0.683 | 0.422 | 0.506 | — | 0.821 | 0.557 | 0.302 |
| 1048576 | 3887.21 | 6604.478 [6440.898–8826.230] | 0.945 | 0.749 | 0.520 | 0.561 | — | 1.000 | 0.646 | 0.424 |
| 17 × 31 | 8.35 | 2.681 [2.681–2.755] | 0.231 | — | — | 0.660 | — | 0.596 | 0.275 | 0.498 |
| 256 × 256 | 29.57 | 171.235 [166.146–173.733] | 0.710 | — | — | 0.742 | 0.999 | 1.059 | 0.855 | 0.809 |
| 512 × 512 | 65.19 | 966.093 [844.768–1046.632] | 0.702 | — | — | 0.819 | — | 1.019 | 0.732 | 0.671 |
| Batch 8 × 480 | 9.92 | 4.277 [4.240–4.465] | 0.885 | 0.609 | 1.021 | 0.681 | 0.823 | 0.865 | 0.848 | 0.737 |
| Batch 16 × 997 | 28.18 | 92.409 [92.307–94.458] | 0.887 | 0.419 | — | 0.150 | — | 0.489 | 0.420 | 0.296 |
| Batch 64 × 1024 | 13.46 | 76.087 [71.105–76.404] | 0.875 | 0.616 | 0.922 | 0.676 | — | 0.932 | 0.673 | 0.341 |
| 16 × 15 × 32 | 14.44 | 25.915 [24.719–26.258] | 0.365 | — | — | 1.481 | — | 1.213 | 1.665 | 0.740 |
| 32 × 64 × 128 | 61.57 | 957.327 [881.287–1305.397] | 0.477 | — | — | 1.000 | — | 1.249 | 0.923 | 0.854 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 241.76 | 99.913 [96.811–101.676] | 1.023 | 0.441 | 0.630 | 1.853 | — |
| 262144 | 957.15 | 549.805 [533.191–582.631] | 0.891 | 0.485 | — | 1.230 | — |
| 1048576 | 6723.97 | 4216.878 [3453.764–5380.452] | 1.230 | 0.652 | — | 2.803 | — |
| 17 × 31 | 12.72 | 2.687 [2.650–2.777] | 0.267 | 0.123 | — | 0.542 | 0.051 |
| 256 × 256 | 27.19 | 113.264 [111.292–115.779] | 0.582 | 0.563 | 0.579 | 2.168 | 0.651 |
| 512 × 512 | 154.54 | 908.727 [818.798–1034.490] | 0.571 | 0.918 | — | 5.702 | 0.928 |
| Batch 8 × 480 | 10.55 | 3.497 [3.414–3.684] | 0.933 | 0.158 | 0.218 | 1.704 | 0.836 |
| Batch 16 × 997 | 35.81 | 56.358 [55.875–115.199] | 0.811 | 0.085 | — | 2.055 | 0.336 |
| Batch 64 × 1024 | 12.97 | 51.019 [49.421–52.060] | 0.755 | 0.363 | — | 3.555 | 0.322 |
| 16 × 15 × 32 | 27.58 | 18.974 [18.842–19.121] | 0.300 | 0.408 | — | 2.292 | 0.181 |
| 32 × 64 × 128 | 138.41 | 1002.327 [656.584–1022.611] | 0.412 | 1.161 | — | 6.268 | 0.810 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 256.34 | 153.526 [147.918–170.526] | 1.093 | 0.494 | 0.637 | 1.441 | — |
| 262144 | 980.94 | 927.100 [886.189–1074.463] | 0.983 | 0.366 | — | 2.672 | — |
| 1048576 | 10077.67 | 9298.467 [6035.365–9354.654] | 0.963 | 0.581 | — | 1.638 | — |
| 17 × 31 | 12.84 | 2.721 [2.698–2.724] | 0.230 | 0.174 | — | 0.624 | 0.085 |
| 256 × 256 | 45.54 | 156.918 [156.810–173.722] | 0.647 | 0.600 | 0.741 | 2.131 | 0.612 |
| 512 × 512 | 456.15 | 1865.137 [1448.241–1871.312] | 0.759 | 1.419 | — | 5.386 | 0.979 |
| Batch 8 × 480 | 9.56 | 4.418 [4.414–4.534] | 0.895 | 0.197 | 0.273 | 1.573 | 0.729 |
| Batch 16 × 997 | 46.70 | 127.398 [124.298–128.709] | 0.938 | 0.187 | — | 2.350 | 0.399 |
| Batch 64 × 1024 | 10.46 | 78.045 [77.560–79.514] | 0.896 | 0.605 | — | 3.030 | 0.339 |
| 16 × 15 × 32 | 17.97 | 25.194 [24.926–26.240] | 0.372 | 0.664 | — | 1.995 | 0.156 |
| 32 × 64 × 128 | 441.45 | 1432.821 [1210.532–1528.188] | 0.470 | 1.209 | — | 6.435 | 0.752 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.12 | 0.028 [0.028–0.028] | 0.962 | 0.762 | 0.625 | 0.668 | — | 0.095 | 0.987 | 0.637 |
| 96 | 2.96 | 0.089 [0.088–0.091] | 0.901 | 0.460 | 0.936 | 0.450 | — | 0.177 | — | 0.641 |
| 256 | 4.08 | 0.198 [0.198–0.204] | 0.890 | 0.568 | 0.993 | 0.519 | — | 0.218 | 1.157 | 1.042 |
| 441 | 10.92 | 1.085 [1.061–1.087] | 0.977 | 0.308 | — | 0.901 | — | 0.436 | — | — |
| 480 | 5.38 | 0.418 [0.418–0.420] | 0.926 | 0.419 | 1.067 | 0.678 | 0.959 | 0.253 | — | 0.706 |
| 512 | 4.00 | 0.417 [0.411–0.418] | 0.899 | 0.548 | 1.047 | 0.641 | — | 0.247 | 1.223 | 1.036 |
| 960 | 5.88 | 0.871 [0.868–0.880] | 0.912 | 0.426 | 1.122 | 0.598 | — | 0.276 | — | 0.685 |
| 997 | 17.29 | 4.705 [4.703–4.708] | 0.947 | 0.364 | — | 0.158 | 0.179 | 0.181 | — | — |
| 1024 | 7.54 | 0.852 [0.849–0.865] | 0.890 | 0.533 | 1.086 | 0.687 | 0.867 | 0.264 | 1.176 | 0.677 |
| 1152 | 7.33 | 1.049 [1.037–1.056] | 0.922 | 0.349 | 1.077 | 0.705 | — | 0.261 | — | — |
| 1536 | 12.08 | 1.404 [1.392–1.448] | 0.922 | 0.541 | 1.096 | 0.785 | — | 0.269 | — | 0.755 |
| 1920 | 12.83 | 1.857 [1.827–1.866] | 0.915 | 0.368 | 1.096 | 0.700 | — | 0.283 | — | 0.790 |
| 2048 | 13.00 | 1.862 [1.860–1.874] | 0.909 | 0.528 | 1.066 | 0.739 | — | 0.275 | 1.189 | 0.871 |
| 3528 | 22.38 | 4.242 [4.200–4.254] | 0.976 | 0.331 | — | 0.684 | — | 0.217 | — | — |
| 4093 | 59.17 | 21.278 [20.882–21.380] | 0.882 | 0.322 | — | 0.184 | — | 0.180 | — | — |
| 4096 | 15.29 | 3.981 [3.857–4.180] | 0.901 | 0.502 | 1.029 | 0.718 | 0.866 | 0.290 | 1.112 | 0.971 |
| 8192 | 24.04 | 8.890 [8.631–9.642] | 0.865 | 0.524 | 0.971 | 0.718 | — | 0.283 | — | 1.037 |
| 11025 | 80.71 | 40.158 [40.111–40.207] | 0.954 | 0.485 | — | 0.777 | — | 0.600 | — | — |
| 44100 | 321.21 | 87.705 [86.900–90.429] | 0.975 | 0.288 | — | 0.776 | — | 0.271 | — | — |
| 48000 | 149.83 | 75.190 [74.425–75.498] | 0.963 | 0.241 | 0.794 | 0.599 | — | 0.322 | — | — |
| 65536 | 168.50 | 94.370 [94.081–94.581] | 0.971 | 0.560 | 0.622 | 0.502 | 0.755 | 0.281 | — | 1.282 |
| 65537 | 511.79 | 306.708 [305.167–311.825] | 0.970 | 0.195 | — | 0.143 | — | 0.116 | — | — |
| 262144 | 662.38 | 447.729 [437.916–461.281] | 0.976 | 0.606 | 0.681 | 0.398 | — | 0.286 | — | 1.280 |
| 1048576 | 2608.08 | 2201.709 [2145.438–2207.854] | 0.986 | 0.651 | 0.756 | 0.428 | — | 0.304 | — | 1.175 |
| 17 × 31 | 6.12 | 2.401 [2.394–2.495] | 0.223 | — | — | 0.571 | — | 0.609 | — | — |
| 256 × 256 | 9.79 | 115.914 [113.776–117.406] | 0.569 | — | — | 0.653 | 1.003 | 0.728 | — | — |
| 512 × 512 | 23.17 | 479.667 [474.646–508.719] | 0.591 | — | — | 0.732 | — | 0.674 | — | — |
| Batch 8 × 480 | 5.54 | 3.362 [3.353–3.374] | 0.905 | 0.427 | 1.033 | 0.721 | 0.874 | 0.577 | — | 0.700 |
| Batch 16 × 997 | 21.38 | 74.198 [74.091–75.723] | 0.927 | 0.357 | — | 0.158 | — | 0.440 | — | — |
| Batch 64 × 1024 | 7.62 | 56.271 [55.935–56.672] | 0.897 | 0.523 | 0.982 | 0.695 | — | 0.566 | 1.104 | 0.594 |
| 16 × 15 × 32 | 8.75 | 19.755 [19.695–20.085] | 0.302 | — | — | 1.728 | — | 0.606 | — | — |
| 32 × 64 × 128 | 21.50 | 611.562 [608.365–615.885] | 0.455 | — | — | 1.008 | — | 0.746 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2.38 | 0.035 [0.035–0.036] | 0.999 | 0.717 | 0.582 | 0.967 | — | 0.111 | 0.401 | 0.501 |
| 96 | 4.33 | 0.124 [0.124–0.126] | 0.881 | 0.529 | 0.836 | 0.947 | — | 0.245 | — | 0.486 |
| 256 | 8.54 | 0.341 [0.332–0.341] | 0.949 | 0.661 | 1.021 | 0.934 | — | 0.351 | 0.472 | 0.700 |
| 441 | 8.96 | 1.897 [1.878–1.930] | 0.983 | 0.454 | — | 1.562 | — | 0.740 | — | — |
| 480 | 4.79 | 0.692 [0.692–0.692] | 0.905 | 0.535 | 0.995 | 0.829 | 0.922 | 0.405 | — | 0.496 |
| 512 | 6.12 | 0.684 [0.679–0.690] | 0.891 | 0.620 | 0.967 | 0.863 | — | 0.382 | 0.438 | 0.669 |
| 960 | 6.50 | 1.549 [1.549–1.557] | 0.937 | 0.558 | 1.078 | 0.927 | — | 0.470 | — | 0.524 |
| 997 | 18.88 | 7.367 [7.254–7.499] | 0.912 | 0.298 | — | 0.243 | 0.275 | 0.239 | — | — |
| 1024 | 7.54 | 1.531 [1.530–1.576] | 0.922 | 0.630 | 1.069 | 0.884 | 0.934 | 0.447 | 0.452 | 0.694 |
| 1152 | 9.25 | 1.774 [1.749–1.777] | 0.903 | 0.428 | 0.999 | 0.823 | — | 0.428 | — | — |
| 1536 | 15.29 | 2.363 [2.356–2.365] | 0.893 | 0.625 | 1.002 | 0.882 | — | 0.438 | — | 0.447 |
| 1920 | 11.54 | 3.156 [3.154–3.169] | 0.895 | 0.432 | 1.010 | 0.836 | — | 0.468 | — | 0.473 |
| 2048 | 8.00 | 3.129 [3.104–3.148] | 0.878 | 0.559 | 0.921 | 0.846 | — | 0.442 | 0.435 | 0.682 |
| 3528 | 22.42 | 8.482 [8.456–8.543] | 0.988 | 0.517 | — | 0.987 | — | 0.403 | — | — |
| 4093 | 74.12 | 39.500 [39.122–40.225] | 0.988 | 0.325 | — | 0.309 | — | 0.239 | — | — |
| 4096 | 13.08 | 7.499 [7.376–7.516] | 0.891 | 0.629 | 1.042 | 0.868 | 0.891 | 0.491 | 0.447 | 0.726 |
| 8192 | 24.12 | 16.940 [16.930–17.027] | 0.932 | 0.624 | 0.886 | 0.874 | — | 0.429 | — | 0.797 |
| 11025 | 84.08 | 83.003 [82.879–83.083] | 0.991 | 0.681 | — | 1.584 | — | 0.983 | — | — |
| 44100 | 314.42 | 171.221 [169.826–171.408] | 0.986 | 0.441 | — | 1.059 | — | 0.407 | — | — |
| 48000 | 146.96 | 135.615 [135.556–139.077] | 0.978 | 0.321 | 0.818 | 0.775 | — | 0.463 | — | — |
| 65536 | 165.83 | 177.695 [177.326–180.531] | 0.953 | 0.638 | 0.463 | 0.572 | 0.843 | 0.415 | — | 0.479 |
| 65537 | 581.83 | 556.836 [538.986–562.761] | 0.975 | 0.252 | — | 0.153 | — | 0.185 | — | — |
| 262144 | 659.12 | 836.771 [819.250–850.896] | 0.954 | 0.655 | 0.618 | 0.486 | — | 0.425 | — | 0.453 |
| 1048576 | 2623.79 | 4066.125 [3995.771–4244.812] | 0.983 | 0.644 | 0.686 | 0.467 | — | 0.444 | — | 0.499 |
| 17 × 31 | 5.33 | 2.870 [2.767–2.969] | 0.223 | — | — | 0.554 | — | 0.459 | — | — |
| 256 × 256 | 10.88 | 188.237 [185.737–194.112] | 0.701 | — | — | 0.924 | 1.064 | 0.800 | — | — |
| 512 × 512 | 27.75 | 858.427 [844.229–862.521] | 0.776 | — | — | 0.950 | — | 0.786 | — | — |
| Batch 8 × 480 | 6.42 | 5.556 [5.549–5.589] | 0.900 | 0.538 | 0.952 | 0.830 | 0.898 | 0.618 | — | 0.494 |
| Batch 16 × 997 | 20.42 | 117.233 [117.214–120.687] | 0.905 | 0.299 | — | 0.244 | — | 0.349 | — | — |
| Batch 64 × 1024 | 8.04 | 101.109 [100.516–102.320] | 0.918 | 0.623 | 0.971 | 0.849 | — | 0.658 | 0.456 | 0.702 |
| 16 × 15 × 32 | 11.46 | 29.578 [29.514–29.666] | 0.455 | — | — | 2.070 | — | 0.583 | — | — |
| 32 × 64 × 128 | 34.75 | 975.583 [970.948–985.729] | 0.629 | — | — | 1.294 | — | 0.794 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 163.79 | 87.742 [86.669–102.299] | 0.956 | 0.473 | 0.769 | — |
| 262144 | 665.29 | 322.802 [322.573–324.510] | 0.960 | 0.447 | — | — |
| 1048576 | 2948.29 | 1538.729 [1498.479–1551.583] | 0.989 | 0.528 | — | — |
| 17 × 31 | 8.62 | 2.406 [2.369–2.513] | 0.222 | 0.116 | — | 0.088 |
| 256 × 256 | 30.29 | 91.909 [90.555–96.453] | 0.679 | 0.984 | 1.154 | 0.818 |
| 512 × 512 | 49.42 | 301.312 [297.615–310.969] | 0.699 | 1.084 | — | 1.016 |
| Batch 8 × 480 | 5.46 | 3.350 [3.333–3.381] | 0.923 | 0.124 | 0.174 | 0.579 |
| Batch 16 × 997 | 46.33 | 38.569 [37.782–40.764] | 0.969 | 0.258 | — | 0.228 |
| Batch 64 × 1024 | 19.75 | 35.180 [32.380–41.857] | 0.912 | 0.646 | — | 0.586 |
| 16 × 15 × 32 | 13.79 | 19.535 [19.377–19.708] | 0.311 | 0.485 | — | 0.246 |
| 32 × 64 × 128 | 53.67 | 295.156 [294.834–295.188] | 0.500 | 1.255 | — | 0.832 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 167.54 | 145.378 [145.096–146.042] | 0.961 | 0.709 | 0.922 | — |
| 262144 | 656.71 | 555.635 [553.208–559.323] | 0.990 | 0.773 | — | — |
| 1048576 | 2973.38 | 2816.104 [2796.896–2855.708] | 0.878 | 0.723 | — | — |
| 17 × 31 | 7.08 | 2.835 [2.802–2.847] | 0.221 | 0.129 | — | 0.065 |
| 256 × 256 | 36.54 | 133.961 [132.961–141.333] | 0.756 | 1.045 | 1.059 | 0.967 |
| 512 × 512 | 92.83 | 415.500 [401.656–441.927] | 0.732 | 1.264 | — | 1.000 |
| Batch 8 × 480 | 8.04 | 5.532 [5.475–5.565] | 0.892 | 0.185 | 0.252 | 0.617 |
| Batch 16 × 997 | 63.04 | 50.113 [49.378–50.220] | 0.947 | 0.356 | — | 0.245 |
| Batch 64 × 1024 | 33.50 | 57.292 [56.234–62.932] | 0.999 | 0.971 | — | 0.737 |
| 16 × 15 × 32 | 12.25 | 29.262 [29.257–29.530] | 0.454 | 0.675 | — | 0.340 |
| 32 × 64 × 128 | 88.04 | 419.729 [414.219–419.927] | 0.620 | 1.538 | — | 0.909 |
