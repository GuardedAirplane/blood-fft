# Blood FFT v0.4.1 performance

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **48% / 41%** on the Intel Core Ultra 9 275HX and **41% / 40%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.78× / 0.67× the time on Intel and 0.39× / 0.50× the time on Apple. On Intel, 472 f32 lengths still took over 3% longer than RealFFT. See the [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. For a small prime or a prime with a suitable period, the [opening pass](../fft/real/factor.blood) runs four columns together. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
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
| v0.4.0 | 32 | 0.852 [0.843–0.887] | 30 | 0.915 [0.894–0.913] | 25 |
| RealFFT | 27 | 0.683 [0.686–0.705] | 27 | 0.654 [0.639–0.669] | 27 |
| PFFFT | 19 | 0.972 [0.947–0.972] | 13 | 0.915 [0.891–0.932] | 12 |
| FFTW ESTIMATE | 32 | 0.482 [0.471–0.485] | 31 | 0.702 [0.695–0.722] | 29 |
| FFTW MEASURE | 7 | 0.736 [0.684–0.736] | 7 | 0.879 [0.836–0.890] | 7 |
| oneMKL | 32 | 1.044 [1.032–1.059] | 15 | 0.902 [0.885–0.901] | 25 |
| AOCL-FFTZ | 32 | 0.849 [0.849–0.869] | 24 | 0.722 [0.713–0.740] | 29 |
| PocketFFT | 32 | 0.310 [0.308–0.319] | 32 | 0.341 [0.331–0.337] | 31 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.824 [0.780–0.855] | 8 | 0.879 [0.765–0.857] | 7 |
| FFTW ESTIMATE | 11 | 0.401 [0.329–0.401] | 10 | 0.535 [0.389–0.535] | 9 |
| FFTW MEASURE | 3 | 0.576 [0.303–0.637] | 3 | 0.625 [0.397–0.625] | 3 |
| oneMKL | 11 | 2.288 [1.519–2.288] | 2 | 2.335 [1.739–2.279] | 1 |
| PocketFFT | 8 | 0.490 [0.443–0.467] | 7 | 0.398 [0.398–0.537] | 7 |

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.916 [0.912–0.929] | 32 | 0.909 [0.910–0.914] | 30 |
| RealFFT | 27 | 0.479 [0.457–0.479] | 27 | 0.550 [0.543–0.550] | 27 |
| PFFFT | 19 | 1.040 [1.020–1.041] | 8 | 0.967 [0.966–0.979] | 13 |
| FFTW ESTIMATE | 32 | 0.677 [0.663–0.682] | 31 | 0.868 [0.861–0.871] | 27 |
| FFTW MEASURE | 7 | 0.877 [0.843–0.882] | 7 | 0.914 [0.911–0.914] | 6 |
| PocketFFT | 32 | 0.282 [0.282–0.285] | 32 | 0.438 [0.432–0.437] | 32 |
| CMSIS-DSP | 7 | 1.145 [1.133–1.201] | 1 | 0.449 [0.431–0.452] | 7 |
| vDSP | 17 | 0.794 [0.751–0.817] | 12 | 0.506 [0.501–0.511] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.901 [0.833–0.923] | 11 | 0.914 [0.880–0.916] | 8 |
| FFTW ESTIMATE | 11 | 0.496 [0.490–0.515] | 9 | 0.768 [0.727–0.788] | 7 |
| FFTW MEASURE | 3 | 0.779 [0.774–0.862] | 2 | 0.992 [0.941–1.057] | 2 |
| PocketFFT | 8 | 0.546 [0.508–0.613] | 6 | 0.709 [0.650–0.793] | 7 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.521 [0.521–0.525] | 2108 / 37 | 0.588 [0.586–0.590] | 2059 / 50 |
| Intel | RealFFT | 2323 / 2323 | 0.781 [0.764–0.788] | 1709 / 472 | 0.672 [0.662–0.677] | 1986 / 276 |
| Intel | oneMKL | 2323 / 2323 | 0.788 [0.789–0.791] | 1570 / 661 | 0.631 [0.628–0.633] | 1831 / 450 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.496 [0.495–0.496] | 2164 / 115 | 0.517 [0.513–0.520] | 2037 / 227 |
| Intel | PFFFT | 37 / 37 | 0.961 [0.934–0.969] | 20 / 10 | 0.993 [0.950–0.979] | 18 / 15 |
| Intel | PocketFFT | 2323 / 2323 | 0.353 [0.353–0.355] | 2099 / 198 | 0.396 [0.392–0.399] | 2025 / 254 |
| Apple | v0.4.0 | 2323 / 2323 | 0.590 [0.587–0.591] | 2175 / 11 | 0.601 [0.599–0.602] | 2175 / 11 |
| Apple | RealFFT | 2323 / 2323 | 0.388 [0.387–0.391] | 2144 / 144 | 0.501 [0.501–0.504] | 2125 / 170 |
| Apple | PFFFT | 37 / 37 | 1.030 [1.000–1.032] | 14 / 18 | 0.959 [0.943–0.966] | 19 / 8 |
| Apple | CMSIS-DSP | 8 / 8 | 1.173 [1.140–1.189] | 1 / 6 | 0.434 [0.423–0.433] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.740 [0.739–0.783] | 28 / 9 | 0.494 [0.494–0.503] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.367 [0.363–0.366] | 2167 / 97 | 0.518 [0.515–0.518] | 1914 / 373 |

**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.431× the v0.4.0 time, 0.816× RealFFT time and 0.969× oneMKL time. The opening pass isolates difficult factors that previously required padding the entire row. On the 779 odd composites with such factors, Blood used 0.478× its previous time. On the 330 primes of length 37 and above, it took 0.612× RealFFT time. For the 20 powers of two it took 1.111× oneMKL time. A different mixture of lengths can change the ranking.

### One more factor in a Rader convolution

A prime factor p can still use a cyclic convolution when p − 1 has one additional odd prime factor r between 11 and 31 after removing factors through seven. The same r-point butterfly finishes the decimation-in-frequency pass and starts the decimation-in-time pass. Neither position needs extra twiddle factors. This avoids padding the entire axis. The paired butterfly costs more per point as r grows, and a partial vector costs as much as a full one.

The default planner keeps the shorter rectangular chirp for odd real inputs in this case. For a full complex axis or the packed half of an even row, it uses the new butterfly when `(16 + r) × ceil(g / 4) ≤ 12g`, where g counts columns. This empirical estimate charges for surrounding stages and for computing all four lanes. For example, three columns can justify radix 11, while radix 23 needs more active lanes.

The rule changed 117 Broad lengths. The table compares the same builds as Broad against RealFFT and oneMKL, including counts strictly faster. The first column of ratios shows the median [range of seed medians] from an interleaved comparison against the [previous planner](https://github.com/GuardedAirplane/blood-fft/commit/365c28516acc34f3b36c1d125737a1f490a022e1). Every selected length improved by over 3% against that planner in both precisions on each host. These are development measurements.

| Host | Precision | vs previous planner | vs RealFFT (faster) | vs oneMKL (faster) |
|---|---|---:|---:|---:|
| Intel | f32 | 0.717 [0.711–0.718] | 0.679 (114/117) | 0.788 (98/117) |
| Intel | f64 | 0.563 [0.562–0.566] | 0.545 (117/117) | 0.480 (117/117) |
| Apple | f32 | 0.634 [0.621–0.636] | 0.313 (117/117) | — |
| Apple | f64 | 0.631 [0.628–0.632] | 0.440 (117/117) | — |

For the paired comparison, run one worker on the same cores as Broad. Select even lengths where n/2 has the decomposition above, p is prime from 37 through 1,024, and g ≥ 2 factors entirely into primes through 31. Use the [suite driver](../bench/suite/run.py) with three input seeds 71339–71341, shuffled case and implementation order, no eviction or latency samples and `clamp(32768 ÷ n, 2, 2048)` calls. Take the median of within-seed time ratios for each length, then the median across lengths.

## Do the gains extend to other shapes?

The table compares v0.4.1 with v0.4.0 across complete families of applicable sizes. It also includes a neighborhood of the earlier 512-point crossover. A smooth length here has only factors 2, 3, 5 and 7. Each cell gives the median of per-shape time ratios and the count of cases **over 3% faster / over 3% slower**. Values within 3% are uncounted. This is a diagnostic, separate from the unseen-length validation.

| Family | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| Odd, non-smooth through 31 | 7 | 0.175 (7/0) | 0.155 (7/0) | 0.162 (7/0) | 0.165 (7/0) |
| Same outer lengths with even rows | 7 | 0.447 (7/0) | 0.374 (7/0) | 0.369 (7/0) | 0.358 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.593 (7/0) | 0.637 (7/0) | 0.576 (7/0) | 0.716 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.560 (126/0) | 0.634 (126/0) | 0.557 (126/0) | 0.720 (126/0) |
| All direct eight-lane lengths | 83 | 0.793 (83/0) | 0.915 (50/1) | 0.925 (64/0) | 0.942 (56/1) |
| 481–544 excluding 512 | 63 | 0.531 (56/1) | 0.599 (56/3) | 0.585 (56/0) | 0.609 (59/0) |
| Long batches, four workers | 14 | 0.787 (14/0) | 0.893 (14/0) | 0.955 (9/1) | 0.910 (13/1) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.549–0.561 and 0.633–0.641 on Intel and from 0.545–0.571 and 0.721–0.727 on Apple, f32 then f64. Intel f32 batch medians spanned 0.777–0.806. Parallel measurements varied more than serial measurements.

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

DCT-IV and DST-IV previously padded an input of length n to a real transform of length 2n. For even n, a pair of opposite samples now supplies each input of a complex transform of length n/2. For odd n, a signed permutation reduces the work to a real transform of length n. Both type IV transforms took less time than PocketFFT at all seven lengths on both CPUs and in both precisions. Apple f64 complex pairs took 0.990× FFTW time, with a range of process medians spanning 1.0.

Use the [row driver](../bench/suite/README.md#transform-rows) with seeds 0–4. The seven public lengths are 32, 480, 997, 1,024, 4,093, 16,384 and 44,100. These are separate from the [older, differently sampled panel](transform-results.md). Use one worker and sum independently timed warm forward and inverse calls. Each cell gives the median of seven paired medians, the range of the five process medians and the number of lengths where Blood took less time in parentheses. FFTW used ESTIMATE. The Apple FFTW 3.3.11 build enabled NEON. Each host passed 6,828 direction and normalization checks across the three libraries. Worst peak-relative or relative L2 error was below 9.6e−7 in f32 and 1.91e−14 in f64.

| Host | Row | f32 / FFTW | f32 / PocketFFT | f64 / FFTW | f64 / PocketFFT |
|---|---|---:|---:|---:|---:|
| Intel | Complex | 0.963 [0.906–0.998] (4) | 0.321 [0.311–0.336] (7) | 0.708 [0.704–0.749] (4) | 0.465 [0.454–0.473] (7) |
| Intel | Real | 0.589 [0.556–0.589] (7) | 0.287 [0.275–0.297] (7) | 0.705 [0.674–0.712] (7) | 0.306 [0.299–0.327] (7) |
| Intel | DCT-I | 0.615 [0.56–0.643] (6) | 0.797 [0.775–0.873] (7) | 0.472 [0.461–0.5] (6) | 0.628 [0.572–0.637] (6) |
| Intel | DCT-II | 0.392 [0.361–0.4] (6) | 0.593 [0.578–0.612] (7) | 0.435 [0.4–0.45] (6) | 0.56 [0.495–0.587] (7) |
| Intel | DCT-III | 0.383 [0.379–0.397] (6) | 0.58 [0.549–0.592] (7) | 0.442 [0.371–0.451] (6) | 0.537 [0.484–0.573] (7) |
| Intel | DCT-IV | 0.43 [0.413–0.434] (7) | 0.424 [0.42–0.433] (7) | 0.482 [0.481–0.491] (7) | 0.538 [0.533–0.545] (7) |
| Intel | DST-I | 0.467 [0.456–0.489] (7) | 0.534 [0.513–0.539] (7) | 0.451 [0.427–0.458] (6) | 0.616 [0.595–0.632] (7) |
| Intel | DST-II | 0.392 [0.385–0.392] (7) | 0.556 [0.514–0.558] (7) | 0.433 [0.345–0.435] (7) | 0.527 [0.424–0.545] (7) |
| Intel | DST-III | 0.386 [0.383–0.395] (7) | 0.553 [0.516–0.558] (7) | 0.437 [0.39–0.438] (7) | 0.501 [0.467–0.536] (7) |
| Intel | DST-IV | 0.424 [0.417–0.448] (7) | 0.404 [0.402–0.417] (7) | 0.481 [0.459–0.495] (7) | 0.501 [0.475–0.51] (7) |
| Intel | Hartley | 0.334 [0.321–0.361] (6) | 0.416 [0.39–0.423] (7) | 0.437 [0.424–0.442] (6) | 0.422 [0.399–0.441] (7) |
| Apple | Complex | 0.98 [0.929–1.0] (5) | 0.338 [0.33–0.353] (7) | 0.99 [0.97–1.012] (4) | 0.589 [0.556–0.596] (7) |
| Apple | Real | 0.702 [0.698–0.706] (7) | 0.26 [0.251–0.267] (7) | 0.861 [0.841–0.869] (6) | 0.404 [0.385–0.411] (7) |
| Apple | DCT-I | 0.444 [0.439–0.444] (7) | 0.609 [0.601–0.634] (7) | 0.442 [0.436–0.457] (7) | 0.647 [0.62–0.655] (6) |
| Apple | DCT-II | 0.517 [0.5–0.52] (6) | 0.399 [0.391–0.404] (7) | 0.679 [0.65–0.698] (6) | 0.524 [0.515–0.549] (7) |
| Apple | DCT-III | 0.52 [0.518–0.525] (6) | 0.4 [0.396–0.403] (7) | 0.711 [0.655–0.715] (6) | 0.52 [0.509–0.534] (7) |
| Apple | DCT-IV | 0.593 [0.584–0.612] (6) | 0.565 [0.556–0.568] (7) | 0.773 [0.762–0.781] (6) | 0.596 [0.485–0.632] (7) |
| Apple | DST-I | 0.289 [0.289–0.297] (6) | 0.459 [0.457–0.471] (7) | 0.416 [0.394–0.433] (6) | 0.529 [0.524–0.543] (7) |
| Apple | DST-II | 0.518 [0.516–0.553] (6) | 0.374 [0.303–0.44] (7) | 0.719 [0.704–0.722] (6) | 0.542 [0.534–0.554] (7) |
| Apple | DST-III | 0.518 [0.511–0.521] (6) | 0.376 [0.306–0.38] (7) | 0.721 [0.682–0.73] (6) | 0.545 [0.536–0.557] (7) |
| Apple | DST-IV | 0.593 [0.583–0.628] (6) | 0.51 [0.488–0.519] (7) | 0.766 [0.711–0.808] (6) | 0.533 [0.526–0.561] (7) |
| Apple | Hartley | 0.519 [0.515–0.519] (6) | 0.373 [0.312–0.378] (7) | 0.74 [0.732–0.818] (6) | 0.492 [0.488–0.506] (7) |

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

The [Gaussian plan](special.md#error-bound) uses one FFT at all supported tolerances. It stores a short stencil per point. At 1,024 f64 complex inputs and outputs and tolerance 1e−12 on Apple, type 1 fell from 117.1 µs in the [v0.4.0 measurements](advanced-results.md#warm-specialist-plans) to **16.1 µs**. Type 2 fell from 151.0 to **13.9 µs**. Both now beat a precomputed dense complex matrix at this size. The direct reference needs 16 MiB for the matrix. The [setup measurements](../BENCHMARKS.md#footprint-and-setup) show the extra cost of storing weights at tighter tolerances. No other NUFFT or Zoom FFT library was timed.

| Transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 1e−2 | 6.6 [6.4–6.9] | 434.1 [385.3–484.2] | 8.7 [8.5–8.8] | 91.0 [89.5–95.4] |
| Type 1, 1e−12 | 12.1 [11.8–12.4] | 433.1 [375.2–519.5] | 16.1 [16.1–17.1] | 94.9 [90.7–102.6] |
| Type 2, 1e−2 | 6.2 [5.9–6.5] | 472.8 [364.0–522.5] | 7.7 [7.6–8.1] | 103.9 [87.7–120.9] |
| Type 2, 1e−12 | 12.1 [11.3–12.4] | 404.7 [360.2–443.6] | 13.9 [13.6–14.2] | 101.1 [88.3–118.7] |
| Zoom [−0.125, 0.125) | 7.7 [6.8–8.0] | 402.5 [383.3–496.4] | 10.0 [9.6–11.2] | 96.1 [91.4–101.8] |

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
| 32 | 4.22 | 0.031 [0.031–0.031] | 0.965 | 0.605 | 0.639 | 0.541 | — | 0.762 | 0.491 | 0.128 |
| 96 | 7.26 | 0.090 [0.087–0.091] | 0.920 | 0.889 | 1.043 | 0.372 | — | 0.902 | 0.262 | 0.222 |
| 256 | 6.22 | 0.200 [0.196–0.211] | 0.856 | 0.758 | 1.111 | 0.488 | — | 1.232 | 1.050 | 0.246 |
| 441 | 12.31 | 1.032 [1.021–1.043] | 0.972 | 0.998 | — | 0.587 | — | 0.880 | 1.890 | 0.587 |
| 480 | 8.99 | 0.448 [0.445–0.460] | 0.976 | 0.816 | 1.125 | 0.585 | 0.801 | 1.110 | 1.319 | 0.303 |
| 512 | 8.40 | 0.397 [0.390–0.411] | 0.803 | 0.731 | 1.057 | 0.494 | — | 1.320 | 1.065 | 0.267 |
| 960 | 10.79 | 0.795 [0.756–0.810] | 0.794 | 0.653 | 0.992 | 0.441 | — | 0.908 | 0.807 | 0.285 |
| 997 | 26.47 | 5.015 [4.753–5.034] | 0.944 | 0.660 | — | 0.128 | 0.145 | 0.852 | 0.551 | 0.228 |
| 1024 | 12.62 | 0.793 [0.791–0.799] | 0.723 | 0.683 | 1.015 | 0.468 | 0.698 | 1.264 | 0.975 | 0.287 |
| 1152 | 11.50 | 0.967 [0.944–0.979] | 0.804 | 0.718 | 0.979 | 0.591 | — | 0.925 | 0.850 | 0.282 |
| 1536 | 14.99 | 1.265 [1.251–1.294] | 0.782 | 0.683 | 0.972 | 0.431 | — | 0.941 | 0.772 | 0.287 |
| 1920 | 17.05 | 1.673 [1.624–1.908] | 0.816 | 0.660 | 0.983 | 0.462 | — | 0.971 | 0.848 | 0.313 |
| 2048 | 17.41 | 1.697 [1.553–1.712] | 0.749 | 0.635 | 0.947 | 0.469 | — | 1.264 | 0.897 | 0.304 |
| 3528 | 28.89 | 4.127 [4.102–4.128] | 0.996 | 0.816 | — | 0.469 | — | 1.166 | 0.904 | 0.349 |
| 4093 | 73.89 | 23.266 [23.184–24.831] | 0.934 | 0.370 | — | 0.149 | — | 0.675 | 0.442 | 0.134 |
| 4096 | 31.05 | 3.537 [3.526–3.596] | 0.740 | 0.649 | 0.893 | 0.470 | 0.683 | 1.099 | 0.836 | 0.309 |
| 8192 | 54.50 | 7.653 [7.546–8.008] | 0.773 | 0.678 | 0.459 | 0.458 | — | 1.075 | 0.848 | 0.241 |
| 11025 | 117.97 | 38.607 [36.997–39.917] | 0.993 | 0.932 | — | 0.541 | — | 0.767 | 1.761 | 0.750 |
| 44100 | 457.94 | 83.429 [81.901–84.208] | 1.013 | 0.700 | — | 0.609 | — | 1.014 | 0.965 | 0.333 |
| 48000 | 315.45 | 58.097 [58.025–60.861] | 0.849 | 0.643 | 0.483 | 0.464 | — | 0.878 | 0.700 | 0.311 |
| 65536 | 227.13 | 99.008 [98.632–99.811] | 0.948 | 0.712 | 0.509 | 0.522 | 0.736 | 1.249 | 0.874 | 0.312 |
| 65537 | 724.03 | 352.415 [336.642–358.870] | 0.952 | 0.562 | — | 0.140 | — | 0.157 | 0.239 | 0.168 |
| 262144 | 861.72 | 492.238 [467.113–516.464] | 0.991 | 0.810 | 0.466 | 0.508 | — | 0.994 | 0.738 | 0.304 |
| 1048576 | 3911.53 | 3935.833 [3093.894–4043.398] | 0.968 | 0.796 | 0.589 | 0.608 | — | 1.074 | 0.766 | 0.444 |
| 17 × 31 | 7.62 | 2.637 [2.626–2.644] | 0.266 | — | — | 0.897 | — | 0.643 | 0.340 | 0.766 |
| 256 × 256 | 18.00 | 113.130 [107.510–113.167] | 0.571 | — | — | 0.631 | 0.826 | 1.159 | 0.924 | 0.855 |
| 512 × 512 | 41.60 | 608.394 [594.904–637.117] | 0.671 | — | — | 0.736 | — | 1.321 | 0.939 | 0.773 |
| Batch 8 × 480 | 10.43 | 3.658 [3.658–3.675] | 1.022 | 0.800 | 1.110 | 0.476 | 0.736 | 1.096 | 1.301 | 0.861 |
| Batch 16 × 997 | 25.94 | 80.622 [76.911–81.685] | 0.969 | 0.681 | — | 0.130 | — | 0.775 | 0.558 | 0.479 |
| Batch 64 × 1024 | 13.88 | 51.816 [49.988–53.452] | 0.759 | 0.580 | 0.929 | 0.424 | — | 1.163 | 0.820 | 0.391 |
| 16 × 15 × 32 | 13.26 | 19.400 [19.252–19.671] | 0.306 | — | — | 1.027 | — | 1.302 | 1.980 | 0.870 |
| 32 × 64 × 128 | 35.40 | 626.826 [604.002–669.352] | 0.453 | — | — | 0.764 | — | 1.724 | 1.372 | 0.936 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.42 | 0.040 [0.040–0.041] | 1.013 | 0.714 | 0.682 | 0.794 | — | 0.879 | 0.670 | 0.165 |
| 96 | 8.26 | 0.112 [0.104–0.114] | 0.924 | 0.673 | 0.863 | 0.499 | — | 0.835 | 0.304 | 0.251 |
| 256 | 6.47 | 0.269 [0.266–0.273] | 0.872 | 0.740 | 1.148 | 0.610 | — | 0.988 | 0.954 | 0.294 |
| 441 | 12.69 | 1.568 [1.491–1.573] | 1.000 | 0.988 | — | 0.859 | — | 1.261 | 2.099 | 0.750 |
| 480 | 9.46 | 0.562 [0.554–0.563] | 0.927 | 0.669 | 1.144 | 0.747 | 0.928 | 0.857 | 0.991 | 0.350 |
| 512 | 7.24 | 0.539 [0.515–0.545] | 0.875 | 0.695 | 1.059 | 0.691 | — | 0.985 | 0.892 | 0.304 |
| 960 | 10.37 | 1.158 [1.156–1.167] | 0.925 | 0.622 | 1.154 | 0.611 | — | 0.761 | 0.651 | 0.367 |
| 997 | 27.34 | 5.759 [5.757–5.891] | 0.903 | 0.411 | — | 0.145 | 0.159 | 0.451 | 0.381 | 0.202 |
| 1024 | 9.95 | 1.148 [1.147–1.156] | 0.871 | 0.639 | 1.093 | 0.729 | 0.879 | 0.995 | 0.777 | 0.325 |
| 1152 | 11.97 | 1.378 [1.310–1.387] | 0.878 | 0.623 | 1.013 | 0.686 | — | 0.745 | 0.642 | 0.322 |
| 1536 | 11.86 | 1.780 [1.770–1.855] | 0.872 | 0.592 | 0.928 | 0.805 | — | 0.742 | 0.611 | 0.310 |
| 1920 | 13.63 | 2.377 [2.358–2.565] | 0.875 | 0.641 | 0.915 | 0.663 | — | 0.780 | 0.747 | 0.348 |
| 2048 | 13.04 | 2.457 [2.453–2.492] | 0.873 | 0.611 | 0.857 | 0.736 | — | 0.957 | 0.734 | 0.316 |
| 3528 | 29.27 | 6.671 [6.524–6.734] | 1.020 | 0.832 | — | 0.850 | — | 0.964 | 0.890 | 0.352 |
| 4093 | 77.41 | 33.413 [33.257–33.953] | 1.004 | 0.337 | — | 0.176 | — | 0.535 | 0.364 | 0.197 |
| 4096 | 19.57 | 5.926 [5.860–6.071] | 0.956 | 0.654 | 0.508 | 0.770 | 0.897 | 0.911 | 0.650 | 0.276 |
| 8192 | 33.74 | 13.172 [12.503–13.523] | 0.946 | 0.673 | 0.434 | 0.527 | — | 0.845 | 0.550 | 0.249 |
| 11025 | 129.33 | 65.603 [63.761–67.591] | 1.009 | 0.864 | — | 0.859 | — | 1.152 | 1.797 | 0.754 |
| 44100 | 449.59 | 130.010 [127.521–132.337] | 0.944 | 0.867 | — | 0.838 | — | 1.015 | 0.967 | 0.333 |
| 48000 | 223.74 | 116.974 [114.498–118.834] | 1.027 | 0.699 | 0.571 | 0.700 | — | 0.873 | 0.831 | 0.382 |
| 65536 | 262.43 | 147.363 [144.665–155.463] | 1.018 | 0.545 | 0.432 | 0.548 | 0.781 | 0.964 | 0.588 | 0.281 |
| 65537 | 896.81 | 490.541 [483.429–513.171] | 0.998 | 0.372 | — | 0.133 | — | 0.102 | 0.168 | 0.116 |
| 262144 | 992.01 | 1058.063 [908.695–1474.510] | 1.142 | 0.732 | 0.462 | 0.505 | — | 0.920 | 0.672 | 0.358 |
| 1048576 | 3829.24 | 7131.112 [5893.900–7190.120] | 0.798 | 0.670 | 0.460 | 0.496 | — | 0.892 | 0.711 | 0.389 |
| 17 × 31 | 7.25 | 2.684 [2.680–2.754] | 0.228 | — | — | 0.636 | — | 0.572 | 0.275 | 0.500 |
| 256 × 256 | 33.31 | 173.607 [170.156–175.589] | 0.734 | — | — | 0.759 | 0.990 | 1.005 | 0.866 | 0.824 |
| 512 × 512 | 66.38 | 1254.344 [1031.848–1292.126] | 0.868 | — | — | 1.025 | — | 1.279 | 0.798 | 0.839 |
| Batch 8 × 480 | 9.06 | 4.583 [4.427–4.621] | 0.906 | 0.616 | 1.011 | 0.705 | 0.818 | 0.854 | 0.844 | 0.736 |
| Batch 16 × 997 | 27.93 | 94.529 [93.412–96.013] | 0.934 | 0.402 | — | 0.147 | — | 0.476 | 0.417 | 0.290 |
| Batch 64 × 1024 | 11.56 | 78.903 [73.483–78.959] | 0.884 | 0.615 | 0.946 | 0.720 | — | 0.964 | 0.686 | 0.351 |
| 16 × 15 × 32 | 15.35 | 25.953 [24.429–26.054] | 0.361 | — | — | 1.482 | — | 1.196 | 1.645 | 0.732 |
| 32 × 64 × 128 | 72.00 | 1169.957 [1154.980–1225.562] | 0.529 | — | — | 1.198 | — | 1.272 | 0.823 | 1.049 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 251.69 | 101.115 [97.811–108.346] | 1.001 | 0.219 | 0.637 | 1.632 | — |
| 262144 | 973.50 | 530.635 [518.584–550.012] | 1.037 | 0.478 | — | 2.562 | — |
| 1048576 | 6618.49 | 3700.840 [2798.864–3873.311] | 1.046 | 0.501 | — | 2.345 | — |
| 17 × 31 | 9.42 | 2.683 [2.594–2.685] | 0.276 | 0.115 | — | 0.537 | 0.050 |
| 256 × 256 | 24.07 | 116.625 [115.055–118.714] | 0.603 | 0.505 | 0.576 | 2.227 | 0.681 |
| 512 × 512 | 202.17 | 841.289 [725.844–900.642] | 0.758 | 0.842 | — | 3.984 | 0.371 |
| Batch 8 × 480 | 10.90 | 3.662 [3.448–3.736] | 0.963 | 0.108 | 0.222 | 0.097 | 0.851 |
| Batch 16 × 997 | 41.14 | 102.592 [59.088–123.575] | 0.961 | 0.100 | — | 1.407 | 0.609 |
| Batch 64 × 1024 | 14.88 | 52.960 [52.929–54.498] | 0.824 | 0.401 | — | 3.620 | 0.324 |
| 16 × 15 × 32 | 29.27 | 18.969 [18.493–19.207] | 0.305 | 0.375 | — | 2.288 | 0.092 |
| 32 × 64 × 128 | 129.07 | 814.501 [785.793–1093.593] | 0.536 | 1.168 | — | 7.280 | 1.262 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 260.01 | 151.242 [147.088–151.883] | 1.065 | 0.492 | 0.625 | 1.504 | — |
| 262144 | 984.59 | 1010.464 [843.799–1084.421] | 1.100 | 0.521 | — | 2.335 | — |
| 1048576 | 10444.19 | 7818.194 [6375.716–10258.115] | 1.036 | 0.550 | — | 2.742 | — |
| 17 × 31 | 9.29 | 2.685 [2.609–2.740] | 0.226 | 0.090 | — | 0.617 | 0.082 |
| 256 × 256 | 36.44 | 174.451 [172.516–177.862] | 0.715 | 0.535 | 0.877 | 2.534 | 0.685 |
| 512 × 512 | 406.54 | 1594.535 [1411.608–1669.717] | 0.745 | 1.171 | — | 5.172 | 1.143 |
| Batch 8 × 480 | 9.94 | 4.584 [4.517–4.598] | 0.962 | 0.149 | 0.189 | 1.580 | 0.743 |
| Batch 16 × 997 | 47.92 | 131.467 [128.874–132.929] | 1.728 | 0.168 | — | 2.199 | 0.402 |
| Batch 64 × 1024 | 11.56 | 78.230 [75.850–79.985] | 0.879 | 0.555 | — | 2.952 | 0.208 |
| 16 × 15 × 32 | 29.12 | 25.406 [24.876–25.762] | 0.362 | 0.545 | — | 2.053 | 0.225 |
| 32 × 64 × 128 | 437.48 | 1343.468 [568.763–1483.295] | 0.559 | 1.249 | — | 2.574 | 0.395 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.79 | 0.028 [0.028–0.028] | 0.969 | 0.765 | 0.623 | 0.671 | — | 0.092 | 0.994 | 0.643 |
| 96 | 5.75 | 0.090 [0.088–0.093] | 0.908 | 0.479 | 0.939 | 0.438 | — | 0.183 | — | 0.632 |
| 256 | 5.96 | 0.197 [0.197–0.198] | 0.881 | 0.568 | 0.989 | 0.518 | — | 0.214 | 1.145 | 1.020 |
| 441 | 13.67 | 1.056 [1.052–1.089] | 0.994 | 0.305 | — | 0.884 | — | 0.425 | — | — |
| 480 | 5.17 | 0.419 [0.417–0.420] | 0.914 | 0.418 | 1.067 | 0.668 | 0.747 | 0.251 | — | 0.704 |
| 512 | 6.88 | 0.418 [0.416–0.418] | 0.894 | 0.545 | 1.040 | 0.638 | — | 0.248 | 1.218 | 1.034 |
| 960 | 8.38 | 0.885 [0.868–0.902] | 0.926 | 0.419 | 1.110 | 0.589 | — | 0.278 | — | 0.676 |
| 997 | 25.17 | 4.621 [4.592–4.793] | 0.908 | 0.357 | — | 0.157 | 0.179 | 0.176 | — | — |
| 1024 | 12.17 | 0.860 [0.858–0.936] | 0.877 | 0.532 | 1.097 | 0.683 | 0.878 | 0.266 | 1.177 | 0.776 |
| 1152 | 9.54 | 1.056 [1.049–1.069] | 0.915 | 0.341 | 1.091 | 0.701 | — | 0.262 | — | — |
| 1536 | 12.04 | 1.398 [1.395–1.409] | 0.918 | 0.537 | 1.090 | 0.783 | — | 0.269 | — | 0.756 |
| 1920 | 18.79 | 1.868 [1.864–1.884] | 0.923 | 0.368 | 1.086 | 0.699 | — | 0.283 | — | 0.794 |
| 2048 | 11.83 | 1.842 [1.837–1.870] | 0.893 | 0.519 | 1.056 | 0.753 | — | 0.270 | 1.186 | 0.817 |
| 3528 | 24.38 | 4.211 [4.204–4.225] | 0.971 | 0.334 | — | 0.685 | — | 0.215 | — | — |
| 4093 | 57.62 | 21.451 [21.120–21.483] | 0.905 | 0.322 | — | 0.181 | — | 0.178 | — | — |
| 4096 | 20.08 | 4.055 [4.014–4.207] | 0.940 | 0.507 | 1.067 | 0.742 | 0.877 | 0.294 | 1.128 | 0.964 |
| 8192 | 28.46 | 9.435 [8.873–9.672] | 0.851 | 0.558 | 1.030 | 0.715 | — | 0.297 | — | 0.988 |
| 11025 | 88.67 | 40.158 [40.078–40.551] | 0.971 | 0.486 | — | 0.770 | — | 0.597 | — | — |
| 44100 | 327.04 | 88.654 [87.868–88.982] | 0.986 | 0.286 | — | 0.770 | — | 0.274 | — | — |
| 48000 | 149.83 | 75.292 [74.339–75.458] | 0.959 | 0.236 | 0.820 | 0.608 | — | 0.322 | — | — |
| 65536 | 171.29 | 94.565 [93.867–95.815] | 0.990 | 0.557 | 0.605 | 0.498 | 0.745 | 0.281 | — | 1.278 |
| 65537 | 519.25 | 308.722 [305.653–310.467] | 0.955 | 0.200 | — | 0.141 | — | 0.116 | — | — |
| 262144 | 673.00 | 445.021 [440.469–456.969] | 0.962 | 0.603 | 0.687 | 0.386 | — | 0.287 | — | 1.255 |
| 1048576 | 2634.46 | 2195.104 [2194.771–2213.479] | 0.982 | 0.662 | 0.770 | 0.425 | — | 0.306 | — | 1.211 |
| 17 × 31 | 5.33 | 2.407 [2.347–2.524] | 0.220 | — | — | 0.602 | — | 0.615 | — | — |
| 256 × 256 | 13.08 | 114.727 [114.404–119.787] | 0.556 | — | — | 0.641 | 0.958 | 0.732 | — | — |
| 512 × 512 | 24.79 | 481.938 [475.844–485.469] | 0.560 | — | — | 0.726 | — | 0.676 | — | — |
| Batch 8 × 480 | 9.92 | 3.384 [3.381–3.478] | 0.922 | 0.430 | 1.041 | 0.725 | 0.907 | 0.579 | — | 0.695 |
| Batch 16 × 997 | 21.38 | 74.879 [74.044–75.729] | 0.926 | 0.359 | — | 0.159 | — | 0.440 | — | — |
| Batch 64 × 1024 | 8.04 | 56.786 [55.987–56.820] | 0.894 | 0.523 | 0.981 | 0.692 | — | 0.571 | 1.104 | 0.599 |
| 16 × 15 × 32 | 15.00 | 19.912 [19.612–19.996] | 0.313 | — | — | 1.754 | — | 0.618 | — | — |
| 32 × 64 × 128 | 23.21 | 612.958 [611.688–646.594] | 0.464 | — | — | 0.991 | — | 0.742 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 5.08 | 0.035 [0.034–0.035] | 1.004 | 0.717 | 0.580 | 0.934 | — | 0.111 | 0.397 | 0.506 |
| 96 | 7.62 | 0.127 [0.126–0.128] | 0.887 | 0.530 | 0.839 | 0.945 | — | 0.248 | — | 0.497 |
| 256 | 9.29 | 0.341 [0.336–0.342] | 0.948 | 0.659 | 1.029 | 0.943 | — | 0.360 | 0.472 | 0.708 |
| 441 | 14.29 | 1.876 [1.863–1.903] | 0.960 | 0.452 | — | 1.534 | — | 0.727 | — | — |
| 480 | 4.79 | 0.692 [0.691–0.693] | 0.902 | 0.532 | 0.989 | 0.826 | 0.911 | 0.399 | — | 0.496 |
| 512 | 8.50 | 0.683 [0.674–0.684] | 0.893 | 0.617 | 0.967 | 0.869 | — | 0.377 | 0.437 | 0.684 |
| 960 | 8.58 | 1.551 [1.436–1.556] | 0.930 | 0.550 | 1.079 | 0.925 | — | 0.465 | — | 0.526 |
| 997 | 23.50 | 7.290 [7.230–7.412] | 0.899 | 0.294 | — | 0.242 | 0.273 | 0.238 | — | — |
| 1024 | 9.92 | 1.531 [1.501–1.535] | 0.923 | 0.628 | 1.061 | 0.895 | 0.953 | 0.438 | 0.449 | 0.692 |
| 1152 | 12.38 | 1.772 [1.771–1.825] | 0.902 | 0.429 | 0.996 | 0.831 | — | 0.418 | — | — |
| 1536 | 13.62 | 2.366 [2.362–2.373] | 0.896 | 0.626 | 1.013 | 0.895 | — | 0.439 | — | 0.450 |
| 1920 | 15.08 | 3.160 [3.155–3.161] | 0.897 | 0.435 | 1.001 | 0.831 | — | 0.469 | — | 0.476 |
| 2048 | 14.79 | 3.164 [3.143–3.350] | 0.891 | 0.551 | 0.943 | 0.853 | — | 0.440 | 0.439 | 0.675 |
| 3528 | 27.08 | 8.399 [8.279–8.424] | 0.978 | 0.503 | — | 0.978 | — | 0.388 | — | — |
| 4093 | 77.54 | 39.475 [38.761–40.250] | 0.980 | 0.324 | — | 0.307 | — | 0.233 | — | — |
| 4096 | 12.67 | 7.486 [7.481–7.507] | 0.887 | 0.632 | 1.034 | 0.868 | 0.914 | 0.499 | 0.454 | 0.731 |
| 8192 | 24.75 | 17.018 [16.850–17.075] | 0.928 | 0.617 | 0.874 | 0.875 | — | 0.429 | — | 0.802 |
| 11025 | 95.46 | 83.653 [83.292–84.678] | 0.992 | 0.679 | — | 1.571 | — | 0.974 | — | — |
| 44100 | 328.54 | 171.152 [171.009–172.264] | 0.984 | 0.437 | — | 1.055 | — | 0.407 | — | — |
| 48000 | 159.08 | 137.518 [135.528–137.526] | 0.983 | 0.320 | 0.820 | 0.779 | — | 0.464 | — | — |
| 65536 | 173.33 | 181.174 [180.883–181.609] | 0.959 | 0.634 | 0.470 | 0.575 | 0.876 | 0.418 | — | 0.481 |
| 65537 | 665.25 | 558.939 [550.375–565.378] | 1.003 | 0.253 | — | 0.149 | — | 0.192 | — | — |
| 262144 | 676.08 | 831.354 [825.135–837.365] | 0.943 | 0.659 | 0.612 | 0.492 | — | 0.416 | — | 0.447 |
| 1048576 | 2649.42 | 4059.521 [4044.250–4193.479] | 0.975 | 0.649 | 0.698 | 0.470 | — | 0.440 | — | 0.506 |
| 17 × 31 | 9.79 | 2.810 [2.803–2.892] | 0.220 | — | — | 0.553 | — | 0.457 | — | — |
| 256 × 256 | 14.79 | 186.615 [184.357–191.036] | 0.682 | — | — | 0.927 | 1.043 | 0.791 | — | — |
| 512 × 512 | 30.12 | 863.823 [838.771–864.865] | 0.762 | — | — | 0.929 | — | 0.787 | — | — |
| Batch 8 × 480 | 7.67 | 5.542 [5.531–5.653] | 0.903 | 0.544 | 0.959 | 0.823 | 0.921 | 0.622 | — | 0.497 |
| Batch 16 × 997 | 32.79 | 117.794 [117.490–119.381] | 0.908 | 0.297 | — | 0.240 | — | 0.349 | — | — |
| Batch 64 × 1024 | 10.54 | 102.229 [101.305–103.638] | 0.910 | 0.614 | 0.979 | 0.853 | — | 0.659 | 0.454 | 0.697 |
| 16 × 15 × 32 | 10.58 | 29.360 [29.153–29.587] | 0.453 | — | — | 2.043 | — | 0.580 | — | — |
| 32 × 64 × 128 | 33.38 | 999.917 [973.781–1031.229] | 0.588 | — | — | 1.286 | — | 0.791 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 167.04 | 88.943 [87.776–91.125] | 0.940 | 0.496 | 0.779 | — |
| 262144 | 757.08 | 331.802 [326.177–332.854] | 0.925 | 0.420 | — | — |
| 1048576 | 3151.50 | 1501.667 [1486.271–1580.083] | 0.997 | 0.593 | — | — |
| 17 × 31 | 12.92 | 2.427 [2.424–2.487] | 0.221 | 0.110 | — | 0.089 |
| 256 × 256 | 23.04 | 94.880 [89.255–99.094] | 0.670 | 0.976 | 1.178 | 0.665 |
| 512 × 512 | 41.21 | 287.135 [278.615–400.625] | 0.609 | 1.193 | — | 1.007 |
| Batch 8 × 480 | 13.08 | 3.326 [3.310–3.356] | 0.901 | 0.130 | 0.180 | 0.560 |
| Batch 16 × 997 | 47.29 | 39.493 [38.404–43.367] | 0.987 | 0.251 | — | 0.235 |
| Batch 64 × 1024 | 22.04 | 34.516 [34.279–38.435] | 0.935 | 0.653 | — | 0.532 |
| 16 × 15 × 32 | 21.42 | 19.581 [19.325–22.562] | 0.298 | 0.459 | — | 0.246 |
| 32 × 64 × 128 | 57.79 | 412.781 [293.062–442.323] | 0.676 | 1.459 | — | 1.117 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 178.92 | 165.044 [144.706–172.865] | 1.119 | 0.797 | 0.992 | — |
| 262144 | 693.50 | 591.094 [550.229–657.427] | 0.958 | 0.768 | — | — |
| 1048576 | 3028.96 | 3332.125 [2925.250–3381.854] | 0.951 | 0.680 | — | — |
| 17 × 31 | 9.38 | 2.918 [2.877–2.954] | 0.223 | 0.132 | — | 0.064 |
| 256 × 256 | 45.67 | 138.219 [134.328–139.307] | 0.768 | 1.211 | 1.291 | 0.799 |
| 512 × 512 | 97.38 | 424.156 [408.698–464.427] | 0.714 | 1.224 | — | 0.965 |
| Batch 8 × 480 | 10.46 | 5.607 [5.499–5.695] | 0.914 | 0.182 | 0.257 | 0.620 |
| Batch 16 × 997 | 56.96 | 55.574 [52.962–82.821] | 1.010 | 0.370 | — | 0.268 |
| Batch 64 × 1024 | 31.08 | 92.596 [54.268–96.703] | 1.391 | 1.038 | — | 1.037 |
| 16 × 15 × 32 | 15.25 | 29.494 [29.431–29.561] | 0.432 | 0.683 | — | 0.278 |
| 32 × 64 × 128 | 85.08 | 458.594 [418.750–496.521] | 0.618 | 1.626 | — | 0.950 |
