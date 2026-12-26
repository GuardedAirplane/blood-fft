# Blood FFT v0.4.1 performance

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **49% / 43%** on the Intel Core Ultra 9 275HX and **43% / 42%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.77× / 0.66× the time on Intel and 0.37× / 0.48× the time on Apple. On Intel, 439 f32 lengths still took over 3% longer than RealFFT. See the [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. For a small prime or a prime with a suitable period, the [opening pass](../fft/real/factor.blood) runs four columns together. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
- [Folded real rows](#folded-real-rows) keep one copy of each conjugate pair through the transform. This reduces the work on many smooth lengths that cannot use complete groups of four complex samples.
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
| v0.4.0 | 32 | 0.849 [0.816–0.909] | 26 | 0.896 [0.881–0.894] | 27 |
| RealFFT | 27 | 0.676 [0.664–0.690] | 27 | 0.628 [0.628–0.650] | 27 |
| PFFFT | 19 | 0.966 [0.950–0.971] | 11 | 0.945 [0.897–0.939] | 13 |
| FFTW ESTIMATE | 32 | 0.491 [0.469–0.527] | 31 | 0.676 [0.639–0.692] | 29 |
| FFTW MEASURE | 7 | 0.747 [0.726–0.780] | 7 | 0.818 [0.813–0.854] | 7 |
| oneMKL | 32 | 1.024 [1.024–1.112] | 16 | 0.857 [0.831–0.863] | 27 |
| AOCL-FFTZ | 32 | 0.843 [0.823–0.859] | 26 | 0.672 [0.679–0.687] | 31 |
| PocketFFT | 32 | 0.314 [0.307–0.312] | 32 | 0.318 [0.315–0.327] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.873 [0.697–1.007] | 7 | 0.809 [0.807–0.892] | 8 |
| FFTW ESTIMATE | 11 | 0.533 [0.433–0.552] | 9 | 0.489 [0.252–0.589] | 10 |
| FFTW MEASURE | 3 | 0.580 [0.216–0.580] | 3 | 0.606 [0.161–0.764] | 3 |
| oneMKL | 11 | 1.935 [0.875–2.122] | 2 | 2.080 [1.692–2.317] | 1 |
| PocketFFT | 8 | 0.510 [0.365–0.642] | 6 | 0.311 [0.263–0.395] | 8 |

Process variation was large. For the f32 512 × 512 grid, oneMKL took 11,421, 4,857 and 154 µs per pair in the three processes. Blood took 372, 906 and 937 µs. The reported 0.186× ratio for this grid is sensitive to those slow oneMKL runs.

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.911 [0.910–0.915] | 32 | 0.904 [0.903–0.907] | 30 |
| RealFFT | 27 | 0.433 [0.433–0.435] | 27 | 0.543 [0.541–0.554] | 27 |
| PFFFT | 19 | 1.044 [1.023–1.046] | 8 | 0.967 [0.965–0.975] | 13 |
| FFTW ESTIMATE | 32 | 0.660 [0.653–0.672] | 31 | 0.843 [0.840–0.853] | 30 |
| FFTW MEASURE | 7 | 0.879 [0.872–0.925] | 7 | 0.910 [0.903–0.920] | 6 |
| PocketFFT | 32 | 0.275 [0.274–0.278] | 32 | 0.429 [0.423–0.431] | 32 |
| CMSIS-DSP | 7 | 1.129 [1.129–1.147] | 1 | 0.450 [0.437–0.450] | 7 |
| vDSP | 17 | 0.775 [0.740–0.785] | 11 | 0.516 [0.511–0.526] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.908 [0.908–0.920] | 11 | 0.853 [0.840–0.892] | 9 |
| FFTW ESTIMATE | 11 | 0.477 [0.474–0.484] | 9 | 0.746 [0.710–0.749] | 8 |
| FFTW MEASURE | 3 | 0.781 [0.745–0.815] | 2 | 0.994 [0.926–0.995] | 2 |
| PocketFFT | 8 | 0.597 [0.578–0.670] | 7 | 0.686 [0.675–0.734] | 6 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.508 [0.508–0.509] | 2191 / 18 | 0.570 [0.565–0.570] | 2128 / 38 |
| Intel | RealFFT | 2323 / 2323 | 0.766 [0.749–0.770] | 1752 / 439 | 0.655 [0.645–0.660] | 2047 / 222 |
| Intel | oneMKL | 2323 / 2323 | 0.769 [0.772–0.774] | 1616 / 592 | 0.619 [0.613–0.619] | 1928 / 339 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.484 [0.482–0.485] | 2207 / 76 | 0.498 [0.496–0.500] | 2086 / 168 |
| Intel | PFFFT | 37 / 37 | 0.962 [0.962–0.982] | 19 / 12 | 0.992 [0.985–1.035] | 18 / 16 |
| Intel | PocketFFT | 2323 / 2323 | 0.338 [0.336–0.340] | 2116 / 178 | 0.373 [0.373–0.375] | 2056 / 237 |
| Apple | v0.4.0 | 2323 / 2323 | 0.573 [0.567–0.573] | 2269 / 7 | 0.584 [0.583–0.588] | 2239 / 7 |
| Apple | RealFFT | 2323 / 2323 | 0.372 [0.374–0.377] | 2169 / 124 | 0.484 [0.483–0.488] | 2140 / 152 |
| Apple | PFFFT | 37 / 37 | 1.029 [0.994–1.032] | 15 / 18 | 0.953 [0.944–0.958] | 22 / 8 |
| Apple | CMSIS-DSP | 8 / 8 | 1.109 [1.058–1.148] | 1 / 6 | 0.436 [0.437–0.440] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.732 [0.727–0.746] | 29 / 7 | 0.496 [0.485–0.497] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.341 [0.340–0.342] | 2181 / 85 | 0.501 [0.495–0.501] | 1929 / 359 |


**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.432× the v0.4.0 time, 0.828× RealFFT time and 0.968× oneMKL time. The opening pass isolates difficult factors that previously required padding the entire row. On the 772 odd composites with such factors, Blood used 0.487× its previous time. On the 330 primes of length 37 and above, it took 0.623× RealFFT time. For the 20 powers of two it took 1.105× oneMKL time. A different mixture of lengths can change the ranking.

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

We compared the [previous revision](https://github.com/GuardedAirplane/blood-fft/commit/0f5797b0b7cdc0f782e1544c540fdf842869af28) with this build on all 340 [eligible lengths](../bench/suite/cases.py) below 131,072. The first two result columns give the paired time ratio [range of seed medians] and counts outside 0.97–1.03. The last two columns use the 109 lengths also in Broad. Each shows Blood time divided by peer time before and after this change, with the new count strictly faster in parentheses. These are public development measurements.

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
| Odd, non-smooth through 31 | 7 | 0.171 (7/0) | 0.157 (7/0) | 0.160 (7/0) | 0.166 (7/0) |
| Same outer lengths with even rows | 7 | 0.441 (7/0) | 0.390 (7/0) | 0.360 (7/0) | 0.358 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.601 (7/0) | 0.637 (7/0) | 0.566 (7/0) | 0.723 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.562 (126/0) | 0.637 (126/0) | 0.563 (126/0) | 0.718 (126/0) |
| All direct eight-lane lengths | 83 | 0.796 (83/0) | 0.924 (50/0) | 0.926 (66/0) | 0.940 (53/0) |
| 481–544 excluding 512 | 63 | 0.516 (60/0) | 0.562 (61/0) | 0.559 (62/0) | 0.608 (61/0) |
| Long batches, four workers | 14 | 0.790 (13/0) | 0.874 (12/0) | 0.966 (7/2) | 0.934 (10/0) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.551–0.566 and 0.635–0.643 on Intel and from 0.557–0.569 and 0.709–0.727 on Apple, f32 then f64. Intel f32 batch medians spanned 0.781–0.821. Parallel measurements varied more than serial measurements.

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
| Intel | Complex | 0.907 [0.881–0.965] (5) | 0.32 [0.303–0.332] (7) | 0.732 [0.696–0.741] (5) | 0.472 [0.456–0.474] (7) |
| Intel | Real | 0.553 [0.526–0.58] (7) | 0.272 [0.263–0.295] (7) | 0.719 [0.681–0.736] (7) | 0.276 [0.223–0.288] (7) |
| Intel | DCT-I | 0.617 [0.58–0.641] (6) | 0.81 [0.778–0.865] (7) | 0.479 [0.464–0.495] (6) | 0.636 [0.623–0.653] (6) |
| Intel | DCT-II | 0.355 [0.355–0.365] (6) | 0.533 [0.519–0.561] (7) | 0.435 [0.431–0.446] (7) | 0.514 [0.489–0.544] (7) |
| Intel | DCT-III | 0.362 [0.356–0.393] (6) | 0.536 [0.508–0.556] (7) | 0.449 [0.436–0.452] (6) | 0.5 [0.497–0.539] (7) |
| Intel | DCT-IV | 0.423 [0.416–0.434] (7) | 0.435 [0.415–0.442] (7) | 0.475 [0.467–0.494] (7) | 0.533 [0.529–0.538] (7) |
| Intel | DST-I | 0.475 [0.464–0.482] (7) | 0.544 [0.52–0.547] (7) | 0.448 [0.417–0.471] (6) | 0.627 [0.598–0.644] (7) |
| Intel | DST-II | 0.357 [0.355–0.37] (7) | 0.494 [0.483–0.515] (7) | 0.432 [0.419–0.454] (7) | 0.484 [0.427–0.485] (7) |
| Intel | DST-III | 0.351 [0.347–0.373] (7) | 0.5 [0.489–0.511] (7) | 0.437 [0.41–0.451] (7) | 0.461 [0.447–0.494] (7) |
| Intel | DST-IV | 0.419 [0.416–0.434] (6) | 0.41 [0.404–0.412] (7) | 0.488 [0.478–0.493] (7) | 0.515 [0.502–0.519] (7) |
| Intel | Hartley | 0.317 [0.313–0.324] (6) | 0.397 [0.389–0.408] (7) | 0.431 [0.411–0.46] (6) | 0.396 [0.39–0.41] (7) |
| Apple | Complex | 0.985 [0.964–1.001] (4) | 0.337 [0.335–0.352] (7) | 1.002 [0.983–1.008] (3) | 0.567 [0.555–0.588] (7) |
| Apple | Real | 0.699 [0.691–0.704] (7) | 0.243 [0.238–0.246] (7) | 0.851 [0.808–0.856] (7) | 0.357 [0.351–0.363] (7) |
| Apple | DCT-I | 0.433 [0.431–0.444] (7) | 0.612 [0.594–0.624] (7) | 0.456 [0.448–0.463] (7) | 0.618 [0.613–0.627] (6) |
| Apple | DCT-II | 0.513 [0.491–0.522] (6) | 0.378 [0.369–0.384] (7) | 0.682 [0.657–0.7] (6) | 0.484 [0.482–0.49] (7) |
| Apple | DCT-III | 0.52 [0.52–0.526] (6) | 0.37 [0.358–0.373] (7) | 0.698 [0.665–0.706] (6) | 0.475 [0.466–0.48] (7) |
| Apple | DCT-IV | 0.601 [0.587–0.644] (6) | 0.549 [0.537–0.561] (7) | 0.771 [0.766–0.776] (6) | 0.588 [0.583–0.6] (7) |
| Apple | DST-I | 0.284 [0.28–0.337] (6) | 0.457 [0.451–0.467] (7) | 0.393 [0.383–0.454] (6) | 0.544 [0.522–0.551] (7) |
| Apple | DST-II | 0.52 [0.483–0.524] (6) | 0.348 [0.344–0.351] (7) | 0.706 [0.666–0.728] (6) | 0.506 [0.494–0.514] (7) |
| Apple | DST-III | 0.525 [0.517–0.544] (6) | 0.345 [0.343–0.352] (7) | 0.717 [0.707–0.731] (6) | 0.499 [0.489–0.53] (7) |
| Apple | DST-IV | 0.593 [0.59–0.611] (6) | 0.516 [0.506–0.516] (7) | 0.764 [0.759–0.771] (6) | 0.547 [0.454–0.556] (7) |
| Apple | Hartley | 0.517 [0.512–0.52] (6) | 0.334 [0.297–0.363] (7) | 0.735 [0.704–0.741] (6) | 0.452 [0.448–0.465] (7) |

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

The [Gaussian plan](special.md#error-bound) uses one FFT at all supported tolerances. It stores a short stencil per point. At 1,024 f64 complex inputs and outputs and tolerance 1e−12 on Apple, type 1 fell from 117.1 µs in the [v0.4.0 measurements](advanced-results.md#warm-specialist-plans) to **16.6 µs**. Type 2 fell from 151.0 to **14.0 µs**. Both now beat a precomputed dense complex matrix at this size. The direct reference needs 16 MiB for the matrix. The [setup measurements](../BENCHMARKS.md#footprint-and-setup) show the extra cost of storing weights at tighter tolerances. No other NUFFT or Zoom FFT library was timed.

| Transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 1e−2 | 6.4 [6.1–6.7] | 418.1 [377.0–533.1] | 8.7 [8.4–8.9] | 90.6 [79.3–93.1] |
| Type 1, 1e−12 | 12.0 [11.4–14.4] | 411.8 [381.4–483.9] | 16.6 [16.2–17.1] | 91.0 [79.1–92.0] |
| Type 2, 1e−2 | 6.1 [6.1–6.3] | 460.5 [415.8–490.5] | 7.9 [7.6–8.0] | 92.5 [88.8–126.9] |
| Type 2, 1e−12 | 12.0 [11.6–13.8] | 401.9 [394.8–487.3] | 14.0 [13.9–14.3] | 91.5 [86.7–121.3] |
| Zoom [−0.125, 0.125) | 7.6 [7.2–7.9] | 446.0 [396.7–473.3] | 9.8 [9.0–10.1] | 91.2 [87.0–92.7] |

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
| 32 | 4.97 | 0.032 [0.029–0.043] | 0.973 | 0.611 | 0.655 | 0.555 | — | 0.794 | 0.487 | 0.132 |
| 96 | 5.44 | 0.092 [0.087–0.102] | 0.970 | 0.822 | 1.059 | 0.374 | — | 0.928 | 0.262 | 0.223 |
| 256 | 5.82 | 0.199 [0.185–0.218] | 0.845 | 0.733 | 1.033 | 0.485 | — | 1.222 | 1.088 | 0.235 |
| 441 | 8.73 | 0.441 [0.419–0.449] | 0.422 | 0.450 | — | 0.244 | — | 0.348 | 0.786 | 0.251 |
| 480 | 8.99 | 0.482 [0.423–0.539] | 0.998 | 0.772 | 1.167 | 0.610 | 0.836 | 1.083 | 1.311 | 0.303 |
| 512 | 8.18 | 0.421 [0.407–0.494] | 0.854 | 0.760 | 1.092 | 0.518 | — | 1.342 | 1.096 | 0.282 |
| 960 | 10.82 | 0.792 [0.741–0.917] | 0.786 | 0.642 | 1.054 | 0.434 | — | 0.883 | 0.845 | 0.284 |
| 997 | 25.59 | 5.305 [4.972–5.655] | 1.006 | 0.664 | — | 0.128 | 0.145 | 0.815 | 0.542 | 0.234 |
| 1024 | 11.98 | 0.764 [0.755–0.995] | 0.717 | 0.654 | 0.999 | 0.448 | 0.669 | 1.232 | 0.970 | 0.283 |
| 1152 | 13.29 | 1.022 [0.906–1.187] | 0.860 | 0.735 | 1.014 | 0.640 | — | 0.942 | 0.866 | 0.300 |
| 1536 | 14.91 | 1.278 [1.185–1.296] | 0.721 | 0.650 | 0.966 | 0.434 | — | 0.928 | 0.800 | 0.295 |
| 1920 | 17.23 | 1.692 [1.656–2.002] | 0.831 | 0.705 | 1.027 | 0.497 | — | 0.915 | 0.855 | 0.325 |
| 2048 | 18.48 | 1.705 [1.642–1.797] | 0.777 | 0.676 | 0.904 | 0.453 | — | 1.217 | 0.893 | 0.313 |
| 3528 | 29.48 | 4.013 [3.812–4.829] | 1.020 | 0.840 | — | 0.470 | — | 1.180 | 0.934 | 0.367 |
| 4093 | 70.87 | 23.330 [23.270–24.281] | 0.995 | 0.386 | — | 0.147 | — | 0.752 | 0.429 | 0.134 |
| 4096 | 31.70 | 3.601 [3.578–4.122] | 0.785 | 0.645 | 0.898 | 0.469 | 0.730 | 1.187 | 0.849 | 0.338 |
| 8192 | 56.67 | 8.079 [8.068–13.253] | 0.798 | 0.708 | 0.482 | 0.481 | — | 1.168 | 0.808 | 0.258 |
| 11025 | 62.72 | 16.165 [15.279–19.193] | 0.425 | 0.387 | — | 0.225 | — | 0.307 | 0.734 | 0.310 |
| 44100 | 136.48 | 76.481 [74.251–91.760] | 0.923 | 0.652 | — | 0.606 | — | 0.965 | 0.833 | 0.315 |
| 48000 | 315.35 | 60.087 [55.200–81.881] | 0.883 | 0.635 | 0.479 | 0.502 | — | 0.889 | 0.712 | 0.324 |
| 65536 | 239.57 | 102.286 [102.261–104.586] | 1.024 | 0.857 | 0.485 | 0.573 | 0.747 | 1.231 | 0.909 | 0.338 |
| 65537 | 800.18 | 367.723 [356.386–433.835] | 1.000 | 0.628 | — | 0.133 | — | 0.174 | 0.227 | 0.178 |
| 262144 | 904.83 | 488.240 [473.771–715.282] | 1.022 | 0.767 | 0.484 | 0.532 | — | 1.087 | 0.642 | 0.325 |
| 1048576 | 3885.40 | 3406.490 [2984.675–4393.985] | 1.025 | 0.716 | 0.523 | 0.587 | — | 0.893 | 0.740 | 0.410 |
| 17 × 31 | 9.11 | 2.700 [2.631–2.954] | 0.264 | — | — | 0.895 | — | 0.646 | 0.338 | 0.774 |
| 256 × 256 | 21.82 | 115.591 [115.140–139.731] | 0.613 | — | — | 0.640 | 0.877 | 1.175 | 0.963 | 0.870 |
| 512 × 512 | 44.38 | 603.486 [572.826–756.601] | 0.682 | — | — | 0.762 | — | 1.327 | 0.842 | 0.766 |
| Batch 8 × 480 | 10.86 | 3.817 [3.559–4.517] | 1.027 | 0.818 | 1.132 | 0.517 | 0.780 | 1.235 | 1.295 | 0.861 |
| Batch 16 × 997 | 27.65 | 83.631 [79.517–95.639] | 0.961 | 0.702 | — | 0.138 | — | 0.848 | 0.569 | 0.504 |
| Batch 64 × 1024 | 12.41 | 53.002 [50.063–62.498] | 0.753 | 0.590 | 0.962 | 0.458 | — | 1.143 | 0.846 | 0.403 |
| 16 × 15 × 32 | 13.39 | 19.662 [18.830–21.951] | 0.301 | — | — | 1.010 | — | 1.284 | 1.985 | 0.878 |
| 32 × 64 × 128 | 35.40 | 688.409 [616.192–695.340] | 0.461 | — | — | 0.763 | — | 1.596 | 1.333 | 0.924 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.96 | 0.041 [0.039–0.046] | 1.016 | 0.718 | 0.688 | 0.780 | — | 0.899 | 0.656 | 0.177 |
| 96 | 6.93 | 0.112 [0.103–0.133] | 0.913 | 0.716 | 0.951 | 0.525 | — | 0.856 | 0.308 | 0.246 |
| 256 | 5.80 | 0.272 [0.252–0.282] | 0.835 | 0.711 | 1.060 | 0.584 | — | 0.924 | 0.974 | 0.284 |
| 441 | 8.64 | 0.554 [0.536–0.577] | 0.358 | 0.350 | — | 0.296 | — | 0.448 | 0.753 | 0.268 |
| 480 | 10.30 | 0.555 [0.553–0.656] | 0.889 | 0.629 | 1.127 | 0.714 | 0.943 | 0.859 | 0.968 | 0.339 |
| 512 | 6.64 | 0.550 [0.510–7.366] | 0.884 | 0.699 | 1.059 | 0.692 | — | 0.990 | 0.887 | 0.308 |
| 960 | 10.83 | 1.164 [1.164–1.343] | 0.904 | 0.611 | 1.199 | 0.638 | — | 0.769 | 0.633 | 0.371 |
| 997 | 29.36 | 6.157 [5.998–6.382] | 0.947 | 0.417 | — | 0.152 | 0.162 | 0.493 | 0.398 | 0.212 |
| 1024 | 8.64 | 1.164 [1.107–1.271] | 0.870 | 0.645 | 1.054 | 0.724 | 0.818 | 1.006 | 0.767 | 0.324 |
| 1152 | 11.84 | 1.395 [1.372–1.398] | 0.879 | 0.641 | 1.061 | 0.710 | — | 0.798 | 0.636 | 0.329 |
| 1536 | 13.33 | 1.869 [1.744–2.074] | 0.905 | 0.577 | 0.923 | 0.745 | — | 0.754 | 0.619 | 0.299 |
| 1920 | 14.34 | 2.454 [2.431–2.628] | 0.878 | 0.626 | 0.945 | 0.665 | — | 0.766 | 0.752 | 0.355 |
| 2048 | 11.99 | 2.506 [2.430–2.992] | 0.836 | 0.619 | 0.840 | 0.736 | — | 0.975 | 0.761 | 0.310 |
| 3528 | 29.48 | 6.650 [6.158–7.332] | 0.970 | 0.816 | — | 0.769 | — | 0.933 | 0.883 | 0.353 |
| 4093 | 81.55 | 34.568 [32.039–37.513] | 1.003 | 0.346 | — | 0.178 | — | 0.536 | 0.359 | 0.188 |
| 4096 | 19.77 | 5.684 [5.581–6.982] | 0.962 | 0.653 | 0.510 | 0.760 | 0.875 | 0.902 | 0.653 | 0.261 |
| 8192 | 32.65 | 13.680 [13.591–14.777] | 1.008 | 0.719 | 0.454 | 0.561 | — | 0.858 | 0.543 | 0.247 |
| 11025 | 64.74 | 24.250 [23.203–28.655] | 0.359 | 0.320 | — | 0.320 | — | 0.438 | 0.622 | 0.282 |
| 44100 | 135.20 | 112.443 [103.410–113.134] | 0.756 | 0.658 | — | 0.671 | — | 0.838 | 0.773 | 0.278 |
| 48000 | 241.84 | 113.708 [107.481–119.748] | 0.950 | 0.598 | 0.522 | 0.689 | — | 0.846 | 0.810 | 0.353 |
| 65536 | 251.54 | 140.274 [132.708–152.719] | 0.931 | 0.628 | 0.397 | 0.519 | 0.793 | 0.869 | 0.583 | 0.266 |
| 65537 | 890.98 | 507.179 [480.377–560.730] | 0.988 | 0.291 | — | 0.159 | — | 0.101 | 0.149 | 0.113 |
| 262144 | 1009.23 | 1056.123 [1010.512–1225.051] | 1.156 | 0.738 | 0.436 | 0.490 | — | 0.780 | 0.531 | 0.324 |
| 1048576 | 4858.50 | 10330.488 [8308.593–10472.778] | 1.141 | 0.816 | 0.654 | 0.735 | — | 1.254 | 0.568 | 0.524 |
| 17 × 31 | 8.92 | 2.842 [2.808–3.159] | 0.233 | — | — | 0.676 | — | 0.594 | 0.278 | 0.527 |
| 256 × 256 | 36.64 | 168.114 [163.078–171.463] | 0.679 | — | — | 0.710 | 0.974 | 0.965 | 0.873 | 0.835 |
| 512 × 512 | 69.49 | 1178.677 [884.546–1714.253] | 0.682 | — | — | 1.034 | — | 1.168 | 0.749 | 0.754 |
| Batch 8 × 480 | 9.51 | 4.352 [4.296–4.446] | 0.902 | 0.574 | 0.989 | 0.655 | 0.742 | 0.850 | 0.843 | 0.697 |
| Batch 16 × 997 | 29.36 | 96.802 [95.055–119.636] | 0.940 | 0.382 | — | 0.154 | — | 0.495 | 0.435 | 0.311 |
| Batch 64 × 1024 | 11.13 | 75.328 [72.277–93.246] | 0.887 | 0.623 | 0.950 | 0.676 | — | 0.914 | 0.688 | 0.349 |
| 16 × 15 × 32 | 15.76 | 25.953 [25.584–49.572] | 0.371 | — | — | 1.476 | — | 1.267 | 1.619 | 0.744 |
| 32 × 64 × 128 | 62.13 | 989.301 [863.183–1257.764] | 0.416 | — | — | 1.020 | — | 1.252 | 0.914 | 0.868 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 299.49 | 109.257 [104.783–111.304] | 1.064 | 0.495 | 0.582 | 1.935 | — |
| 262144 | 1124.55 | 568.893 [513.245–659.656] | 1.093 | 0.554 | — | 2.726 | — |
| 1048576 | 7350.56 | 4593.443 [3393.364–4611.904] | 1.165 | 0.740 | — | 1.173 | — |
| 17 × 31 | 9.08 | 3.022 [2.713–3.049] | 0.264 | 0.117 | — | 0.508 | 0.073 |
| 256 × 256 | 26.55 | 118.862 [115.491–130.350] | 0.571 | 0.552 | 0.580 | 2.043 | 0.616 |
| 512 × 512 | 226.22 | 905.883 [372.485–937.135] | 0.957 | 1.493 | — | 0.186 | 1.299 |
| Batch 8 × 480 | 10.28 | 3.894 [3.850–4.548] | 1.053 | 0.138 | 0.216 | 1.405 | 0.903 |
| Batch 16 × 997 | 45.37 | 65.199 [57.647–113.229] | 0.873 | 0.131 | — | 2.051 | 0.404 |
| Batch 64 × 1024 | 13.69 | 51.163 [49.827–56.638] | 0.697 | 0.533 | — | 3.777 | 0.130 |
| 16 × 15 × 32 | 18.36 | 19.984 [19.592–28.163] | 0.302 | 0.477 | — | 1.566 | 0.143 |
| 32 × 64 × 128 | 204.18 | 725.108 [589.426–994.029] | 0.499 | 1.394 | — | 6.487 | 1.173 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 250.32 | 174.925 [150.212–203.375] | 1.149 | 0.489 | 0.631 | 1.586 | — |
| 262144 | 1122.51 | 1056.639 [998.633–1212.765] | 0.961 | 0.589 | — | 2.542 | — |
| 1048576 | 11053.22 | 7800.660 [7151.011–8911.647] | 0.957 | 0.658 | — | 1.700 | — |
| 17 × 31 | 10.14 | 2.971 [2.943–3.114] | 0.251 | 0.133 | — | 0.635 | 0.061 |
| 256 × 256 | 46.06 | 195.492 [173.004–200.573] | 0.694 | 0.420 | 0.606 | 2.388 | 0.661 |
| 512 × 512 | 488.44 | 1326.096 [837.123–2212.399] | 0.807 | 1.376 | — | 2.676 | 0.443 |
| Batch 8 × 480 | 9.20 | 4.372 [4.330–4.566] | 0.809 | 0.168 | 0.159 | 1.692 | 0.696 |
| Batch 16 × 997 | 54.88 | 82.469 [81.882–126.530] | 1.073 | 0.225 | — | 1.460 | 0.255 |
| Batch 64 × 1024 | 10.74 | 88.039 [86.148–103.008] | 1.071 | 0.887 | — | 3.379 | 0.322 |
| 16 × 15 × 32 | 41.94 | 28.952 [25.852–30.717] | 0.383 | 0.332 | — | 2.080 | 0.300 |
| 32 × 64 × 128 | 550.25 | 699.051 [589.576–1730.036] | 0.371 | 0.795 | — | 2.814 | 0.196 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 6.33 | 0.028 [0.027–0.031] | 0.953 | 0.755 | 0.624 | 0.669 | — | 0.092 | 0.973 | 0.633 |
| 96 | 9.04 | 0.090 [0.088–0.091] | 0.900 | 0.467 | 0.940 | 0.437 | — | 0.179 | — | 0.640 |
| 256 | 6.25 | 0.197 [0.196–0.200] | 0.877 | 0.569 | 0.984 | 0.517 | — | 0.215 | 1.129 | 1.023 |
| 441 | 9.12 | 0.483 [0.482–0.485] | 0.441 | 0.137 | — | 0.401 | — | 0.194 | — | — |
| 480 | 7.08 | 0.420 [0.417–0.421] | 0.931 | 0.429 | 1.074 | 0.684 | 0.858 | 0.258 | — | 0.701 |
| 512 | 6.96 | 0.418 [0.416–0.423] | 0.909 | 0.546 | 1.046 | 0.650 | — | 0.247 | 1.227 | 1.039 |
| 960 | 8.38 | 0.872 [0.864–0.887] | 0.911 | 0.418 | 1.123 | 0.594 | — | 0.276 | — | 0.656 |
| 997 | 20.08 | 4.681 [4.573–4.716] | 0.943 | 0.360 | — | 0.157 | 0.181 | 0.181 | — | — |
| 1024 | 8.00 | 0.862 [0.859–0.864] | 0.897 | 0.534 | 1.088 | 0.693 | 0.879 | 0.264 | 1.174 | 0.696 |
| 1152 | 10.71 | 1.055 [1.037–1.071] | 0.918 | 0.348 | 1.067 | 0.708 | — | 0.261 | — | — |
| 1536 | 14.67 | 1.385 [1.379–1.401] | 0.916 | 0.531 | 1.089 | 0.784 | — | 0.268 | — | 0.723 |
| 1920 | 14.71 | 1.856 [1.853–1.885] | 0.918 | 0.363 | 1.097 | 0.699 | — | 0.281 | — | 0.775 |
| 2048 | 13.71 | 1.866 [1.865–1.871] | 0.911 | 0.526 | 1.063 | 0.738 | — | 0.275 | 1.189 | 0.869 |
| 3528 | 23.25 | 4.285 [4.196–4.627] | 0.977 | 0.329 | — | 0.690 | — | 0.220 | — | — |
| 4093 | 61.58 | 21.244 [20.793–21.889] | 0.912 | 0.324 | — | 0.181 | — | 0.181 | — | — |
| 4096 | 22.96 | 3.893 [3.826–4.008] | 0.900 | 0.487 | 1.031 | 0.787 | 0.888 | 0.282 | 1.072 | 0.924 |
| 8192 | 28.46 | 9.831 [8.951–9.892] | 0.864 | 0.565 | 1.070 | 0.706 | — | 0.315 | — | 1.109 |
| 11025 | 44.50 | 16.299 [16.281–16.510] | 0.408 | 0.199 | — | 0.316 | — | 0.244 | — | — |
| 44100 | 95.92 | 78.897 [77.861–80.444] | 0.880 | 0.255 | — | 0.693 | — | 0.244 | — | — |
| 48000 | 149.42 | 75.228 [74.708–75.256] | 0.960 | 0.240 | 0.794 | 0.593 | — | 0.321 | — | — |
| 65536 | 166.71 | 93.760 [92.995–95.146] | 0.970 | 0.562 | 0.633 | 0.498 | 0.770 | 0.281 | — | 1.288 |
| 65537 | 512.25 | 306.783 [303.275–318.233] | 0.968 | 0.196 | — | 0.142 | — | 0.117 | — | — |
| 262144 | 668.75 | 460.469 [442.416–464.469] | 0.991 | 0.608 | 0.686 | 0.385 | — | 0.297 | — | 1.321 |
| 1048576 | 2669.12 | 2184.146 [2171.625–2205.188] | 0.980 | 0.655 | 0.764 | 0.427 | — | 0.301 | — | 1.177 |
| 17 × 31 | 10.92 | 2.444 [2.435–2.472] | 0.223 | — | — | 0.575 | — | 0.618 | — | — |
| 256 × 256 | 12.12 | 114.044 [112.935–117.203] | 0.566 | — | — | 0.633 | 0.971 | 0.731 | — | — |
| 512 × 512 | 26.75 | 493.281 [482.562–509.167] | 0.601 | — | — | 0.729 | — | 0.682 | — | — |
| Batch 8 × 480 | 5.33 | 3.402 [3.397–3.411] | 0.928 | 0.433 | 1.044 | 0.728 | 0.984 | 0.583 | — | 0.719 |
| Batch 16 × 997 | 22.75 | 75.795 [75.424–76.106] | 0.946 | 0.364 | — | 0.156 | — | 0.449 | — | — |
| Batch 64 × 1024 | 7.58 | 56.977 [56.799–57.120] | 0.897 | 0.526 | 0.982 | 0.699 | — | 0.573 | 1.103 | 0.594 |
| 16 × 15 × 32 | 14.12 | 20.948 [20.022–21.243] | 0.335 | — | — | 1.759 | — | 0.620 | — | — |
| 32 × 64 × 128 | 20.75 | 620.969 [600.760–633.656] | 0.456 | — | — | 0.991 | — | 0.749 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.88 | 0.035 [0.035–0.035] | 1.022 | 0.722 | 0.576 | 0.950 | — | 0.111 | 0.403 | 0.508 |
| 96 | 7.33 | 0.127 [0.125–0.127] | 0.883 | 0.527 | 0.840 | 0.940 | — | 0.243 | — | 0.491 |
| 256 | 11.00 | 0.342 [0.339–0.346] | 0.942 | 0.654 | 1.028 | 0.935 | — | 0.358 | 0.470 | 0.702 |
| 441 | 9.83 | 0.851 [0.844–0.853] | 0.442 | 0.203 | — | 0.697 | — | 0.331 | — | — |
| 480 | 5.50 | 0.691 [0.689–0.695] | 0.905 | 0.537 | 0.993 | 0.828 | 0.947 | 0.403 | — | 0.496 |
| 512 | 8.04 | 0.682 [0.678–0.697] | 0.899 | 0.618 | 0.968 | 0.863 | — | 0.382 | 0.435 | 0.682 |
| 960 | 8.12 | 1.555 [1.537–1.562] | 0.939 | 0.557 | 1.084 | 0.927 | — | 0.472 | — | 0.518 |
| 997 | 25.12 | 7.278 [7.239–7.450] | 0.894 | 0.295 | — | 0.245 | 0.281 | 0.241 | — | — |
| 1024 | 7.08 | 1.548 [1.520–1.577] | 0.928 | 0.637 | 1.078 | 0.889 | 0.940 | 0.450 | 0.454 | 0.699 |
| 1152 | 12.42 | 1.767 [1.755–1.781] | 0.906 | 0.427 | 0.976 | 0.822 | — | 0.425 | — | — |
| 1536 | 19.42 | 2.368 [2.358–2.369] | 0.898 | 0.630 | 1.009 | 0.883 | — | 0.439 | — | 0.441 |
| 1920 | 13.92 | 3.123 [3.121–3.158] | 0.898 | 0.433 | 1.005 | 0.826 | — | 0.469 | — | 0.470 |
| 2048 | 10.42 | 3.147 [3.136–3.152] | 0.884 | 0.543 | 0.918 | 0.841 | — | 0.434 | 0.435 | 0.675 |
| 3528 | 23.58 | 8.509 [8.489–8.532] | 0.980 | 0.515 | — | 0.982 | — | 0.397 | — | — |
| 4093 | 74.46 | 39.104 [38.568–44.160] | 0.978 | 0.322 | — | 0.306 | — | 0.237 | — | — |
| 4096 | 14.38 | 7.620 [7.475–7.732] | 0.904 | 0.633 | 1.046 | 0.861 | 0.910 | 0.505 | 0.453 | 0.748 |
| 8192 | 24.58 | 16.816 [16.786–17.634] | 0.929 | 0.618 | 0.861 | 0.873 | — | 0.430 | — | 0.805 |
| 11025 | 49.33 | 31.901 [31.036–33.886] | 0.377 | 0.258 | — | 0.600 | — | 0.374 | — | — |
| 44100 | 108.67 | 157.467 [153.630–158.538] | 0.902 | 0.402 | — | 0.944 | — | 0.372 | — | — |
| 48000 | 149.58 | 137.377 [136.978–137.512] | 0.979 | 0.324 | 0.822 | 0.779 | — | 0.478 | — | — |
| 65536 | 173.88 | 179.990 [179.805–181.062] | 0.955 | 0.636 | 0.470 | 0.575 | 0.870 | 0.417 | — | 0.480 |
| 65537 | 579.04 | 553.508 [548.783–567.286] | 0.983 | 0.251 | — | 0.151 | — | 0.189 | — | — |
| 262144 | 671.75 | 845.281 [838.250–845.750] | 0.960 | 0.668 | 0.631 | 0.487 | — | 0.428 | — | 0.451 |
| 1048576 | 2711.08 | 4351.083 [4093.416–4476.438] | 1.000 | 0.677 | 0.732 | 0.464 | — | 0.460 | — | 0.516 |
| 17 × 31 | 5.79 | 2.835 [2.804–2.866] | 0.220 | — | — | 0.558 | — | 0.462 | — | — |
| 256 × 256 | 12.71 | 187.810 [187.633–190.865] | 0.687 | — | — | 0.932 | 1.051 | 0.796 | — | — |
| 512 × 512 | 32.38 | 855.021 [851.448–867.240] | 0.748 | — | — | 0.946 | — | 0.787 | — | — |
| Batch 8 × 480 | 8.96 | 5.600 [5.593–5.668] | 0.904 | 0.545 | 0.967 | 0.839 | 0.897 | 0.620 | — | 0.498 |
| Batch 16 × 997 | 26.58 | 119.372 [117.536–120.540] | 0.890 | 0.296 | — | 0.241 | — | 0.346 | — | — |
| Batch 64 × 1024 | 17.96 | 101.422 [99.203–106.057] | 0.912 | 0.620 | 0.965 | 0.844 | — | 0.629 | 0.450 | 0.697 |
| 16 × 15 × 32 | 11.71 | 29.733 [29.454–29.754] | 0.454 | — | — | 2.060 | — | 0.572 | — | — |
| 32 × 64 × 128 | 33.92 | 970.594 [964.177–974.792] | 0.611 | — | — | 1.307 | — | 0.792 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 170.46 | 87.198 [85.979–87.763] | 0.995 | 0.476 | 0.781 | — |
| 262144 | 659.42 | 324.021 [321.365–339.750] | 0.986 | 0.467 | — | — |
| 1048576 | 2964.88 | 1518.833 [1507.667–1553.417] | 0.976 | 0.484 | — | — |
| 17 × 31 | 8.54 | 2.454 [2.430–2.464] | 0.225 | 0.119 | — | 0.093 |
| 256 × 256 | 26.00 | 92.284 [91.846–101.557] | 0.689 | 0.904 | 1.065 | 0.815 |
| 512 × 512 | 49.54 | 285.073 [276.917–287.354] | 0.627 | 1.041 | — | 1.005 |
| Batch 8 × 480 | 6.38 | 3.381 [3.343–3.386] | 0.908 | 0.122 | 0.172 | 0.578 |
| Batch 16 × 997 | 39.96 | 38.459 [37.121–48.678] | 0.986 | 0.245 | — | 0.230 |
| Batch 64 × 1024 | 20.71 | 36.943 [34.742–45.888] | 0.982 | 0.586 | — | 0.615 |
| 16 × 15 × 32 | 13.79 | 19.765 [19.643–19.849] | 0.307 | 0.477 | — | 0.251 |
| 32 × 64 × 128 | 53.46 | 307.333 [288.708–317.542] | 0.502 | 1.357 | — | 0.929 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 167.92 | 146.549 [146.539–150.393] | 1.003 | 0.746 | 0.994 | — |
| 262144 | 668.12 | 576.969 [563.396–576.979] | 1.006 | 0.772 | — | — |
| 1048576 | 3050.46 | 2816.312 [2763.834–2842.312] | 0.853 | 0.700 | — | — |
| 17 × 31 | 8.12 | 2.808 [2.798–2.862] | 0.220 | 0.133 | — | 0.066 |
| 256 × 256 | 44.71 | 150.083 [133.786–150.578] | 0.760 | 1.131 | 1.166 | 1.111 |
| 512 × 512 | 100.88 | 408.854 [408.438–437.385] | 0.751 | 1.214 | — | 1.021 |
| Batch 8 × 480 | 7.38 | 5.561 [5.525–5.565] | 0.899 | 0.188 | 0.265 | 0.620 |
| Batch 16 × 997 | 40.75 | 51.253 [51.096–58.978] | 0.971 | 0.328 | — | 0.256 |
| Batch 64 × 1024 | 36.46 | 59.445 [55.201–66.102] | 0.973 | 0.921 | — | 0.751 |
| 16 × 15 × 32 | 13.38 | 29.621 [29.141–32.245] | 0.453 | 0.678 | — | 0.339 |
| 32 × 64 × 128 | 88.58 | 424.052 [420.865–448.219] | 0.594 | 1.486 | — | 0.992 |
