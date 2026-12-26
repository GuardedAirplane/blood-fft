# Blood FFT v0.4.1 performance

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **51% / 46%** on the Intel Core Ultra 9 275HX and **47% / 43%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.75× / 0.64× the time on Intel and 0.35× / 0.47× the time on Apple. On Intel, 345 f32 lengths still took over 3% longer than RealFFT. See the [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. The opening and closing passes [skip unused halves of the line](#skipping-padding-in-chirp-convolutions) when the input and output extents allow it. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. For a small prime or a prime with a suitable period, the [opening pass](../fft/real/factor.blood) runs four columns together. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
- [Folded real rows](#folded-real-rows) keep one copy of each conjugate pair through the transform. This reduces the work on many smooth lengths that cannot use complete groups of four complex samples.
- Smooth outer axes process four adjacent columns in each vector. On wide x86 profiles, single-precision binary axes can [process eight](#wider-grid-strips-and-fused-stores). Short tails use narrower groups or single columns. When there are enough independent planes, each task processes whole planes in place on eligible axes through 128. Dense complex rows feed the packet workspace directly from the input and apply inverse scaling during the store.
- For short packed real inverses the butterflies can run in reverse stage order and write through the final permutation, avoiding a full extra pass. The existing traversal keeps better locality as the data grow. On wide-vector profiles the f32 path also processes eight complex samples per packet for eligible factorizations.
- With four workers available on Intel, Instant chose serial execution for eight of the 11 Focus shapes in both precisions. Only the 16 × 997 batch and the 512 × 512 and 32 × 64 × 128 grids used tasks. Ordinary batches stayed serial even when a row could write directly to its destination. Other limits include the serial opening and closing passes for an explicitly split binary row and the second dispatch needed to copy private tiles for rows outside the [direct-write path](#direct-row-writes-and-inverse-input). For repeated use, measure both serial and parallel choices with the intended pool.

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
| v0.4.0 | 32 | 0.822 [0.817–0.823] | 32 | 0.893 [0.892–0.897] | 30 |
| RealFFT | 27 | 0.659 [0.659–0.665] | 27 | 0.640 [0.622–0.643] | 27 |
| PFFFT | 19 | 0.947 [0.936–0.962] | 13 | 0.932 [0.928–0.932] | 12 |
| FFTW ESTIMATE | 32 | 0.472 [0.472–0.476] | 31 | 0.681 [0.680–0.684] | 31 |
| FFTW MEASURE | 7 | 0.724 [0.715–0.725] | 7 | 0.879 [0.857–0.879] | 7 |
| oneMKL | 32 | 1.062 [1.004–1.050] | 15 | 0.850 [0.836–0.852] | 28 |
| AOCL-FFTZ | 32 | 0.825 [0.824–0.827] | 26 | 0.693 [0.651–0.702] | 31 |
| PocketFFT | 32 | 0.304 [0.303–0.305] | 32 | 0.318 [0.317–0.320] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.775 [0.762–0.775] | 8 | 0.896 [0.893–0.931] | 11 |
| FFTW ESTIMATE | 11 | 0.447 [0.419–0.463] | 10 | 0.528 [0.510–0.574] | 11 |
| FFTW MEASURE | 3 | 0.552 [0.510–0.617] | 3 | 0.783 [0.713–0.805] | 3 |
| oneMKL | 11 | 2.111 [2.063–2.216] | 1 | 2.317 [1.873–2.324] | 1 |
| PocketFFT | 8 | 0.628 [0.469–0.672] | 8 | 0.495 [0.499–0.622] | 8 |

Timings can vary substantially across processes. On the [folded revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a), oneMKL took 154–11,421 µs for the f32 512 × 512 pair in three processes. The ratio for that grid changed from 0.186× to 5.176× when we repeated the comparison with the same binaries in 11 new processes. Across all 11 shapes, the longer run gave 2.240× and 2.414× in f32 and f64. That repeat used the same Focus settings and isolated processes for Blood, oneMKL and the Rust probe. The tables here use the current build and three processes per library.

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.914 [0.913–0.915] | 31 | 0.911 [0.902–0.911] | 31 |
| RealFFT | 27 | 0.425 [0.423–0.440] | 27 | 0.548 [0.548–0.549] | 27 |
| PFFFT | 19 | 1.035 [1.012–1.035] | 8 | 0.978 [0.964–0.976] | 13 |
| FFTW ESTIMATE | 32 | 0.658 [0.629–0.665] | 30 | 0.832 [0.829–0.841] | 30 |
| FFTW MEASURE | 7 | 0.841 [0.784–0.841] | 7 | 0.906 [0.901–0.926] | 7 |
| PocketFFT | 32 | 0.275 [0.273–0.277] | 32 | 0.431 [0.424–0.430] | 32 |
| CMSIS-DSP | 7 | 1.137 [1.137–1.174] | 0 | 0.441 [0.439–0.443] | 7 |
| vDSP | 17 | 0.820 [0.747–0.842] | 11 | 0.507 [0.507–0.518] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.757 [0.571–0.773] | 10 | 0.725 [0.663–0.901] | 10 |
| FFTW ESTIMATE | 11 | 0.466 [0.466–0.532] | 11 | 0.749 [0.735–0.757] | 10 |
| FFTW MEASURE | 3 | 0.809 [0.736–0.836] | 3 | 0.904 [0.894–1.006] | 2 |
| PocketFFT | 8 | 0.606 [0.547–0.607] | 8 | 0.638 [0.584–0.638] | 8 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.486 [0.487–0.489] | 2221 / 21 | 0.542 [0.539–0.541] | 2210 / 17 |
| Intel | RealFFT | 2323 / 2323 | 0.749 [0.732–0.757] | 1859 / 345 | 0.636 [0.630–0.639] | 2099 / 171 |
| Intel | oneMKL | 2323 / 2323 | 0.756 [0.746–0.769] | 1727 / 514 | 0.591 [0.583–0.603] | 2033 / 219 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.467 [0.465–0.468] | 2225 / 70 | 0.476 [0.476–0.478] | 2117 / 151 |
| Intel | PFFFT | 37 / 37 | 0.969 [0.957–0.969] | 19 / 12 | 0.987 [0.955–0.977] | 17 / 16 |
| Intel | PocketFFT | 2323 / 2323 | 0.331 [0.324–0.332] | 2124 / 170 | 0.361 [0.362–0.363] | 2063 / 214 |
| Apple | v0.4.0 | 2323 / 2323 | 0.530 [0.529–0.530] | 2270 / 10 | 0.567 [0.565–0.569] | 2259 / 11 |
| Apple | RealFFT | 2323 / 2323 | 0.354 [0.356–0.358] | 2168 / 124 | 0.472 [0.470–0.476] | 2140 / 151 |
| Apple | PFFFT | 37 / 37 | 1.006 [0.982–1.039] | 13 / 16 | 0.952 [0.920–0.959] | 20 / 7 |
| Apple | CMSIS-DSP | 8 / 8 | 1.153 [1.143–1.160] | 1 / 6 | 0.440 [0.437–0.453] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.752 [0.736–0.779] | 28 / 8 | 0.510 [0.506–0.512] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.334 [0.333–0.334] | 2205 / 64 | 0.487 [0.485–0.487] | 1940 / 350 |


**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.425× the v0.4.0 time, 0.801× RealFFT time and 0.906× oneMKL time. The opening pass isolates difficult factors that previously required padding the entire row. On the 772 odd composites with such factors, Blood used 0.466× its previous time. On the 330 primes of length 37 and above, it took 0.612× RealFFT time. For the 20 powers of two it took 1.110× oneMKL time. A different mixture of lengths can change the ranking.

### Skipping padding in chirp convolutions

Bluestein’s algorithm pads the input and uses only a prefix of the convolution output. Each opening butterfly draws one element from every fourth or eighth of the line. If the input fits in the first half, the remaining butterfly inputs are known zeros. The plan skips those loads and stops clearing the buffer at the midpoint. On the reverse traversal it can also skip the upper stores if the result fits in the lower half. The two tests are independent because a rectangular DFT and its adjoint exchange the input and output lengths. Large transforms that use a second forward traversal still write the entire convolution.

The following comparison uses every Broad length for which Instant chose `.Chirp` or `.HalfChirp`. The former transforms the packed pairs of an even real row and the latter takes only the independent frequencies of an odd row. Ratios compare warm time to the [direct-write revision](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f). Each entry shows the median of per-length paired medians, the range of the five seed medians and counts over 3% faster or slower.

| Host | Chirp | Lengths | f32 ratio [spread] | Faster / slower | f64 ratio [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | Full | 320 | 0.895 [0.892–0.896] | 320 / 0 | 0.893 [0.892–0.894] | 318 / 0 |
| Intel | Rectangular | 343 | 0.932 [0.931–0.932] | 324 / 0 | 0.931 [0.930–0.934] | 279 / 0 |
| Apple | Full | 320 | 0.880 [0.880–0.883] | 320 / 0 | 0.924 [0.922–0.925] | 312 / 0 |
| Apple | Rectangular | 343 | 0.900 [0.899–0.902] | 343 / 0 | 0.960 [0.953–0.960] | 261 / 0 |

Use the Focus builds and serial CPU settings. Load both revisions in one process and use the suite’s `inputs` and `measure` functions without latency or eviction samples. For each seed from 53202 through 53206, shuffle lengths and precisions together, randomize revision order per case and time clamp(131072 ÷ length, 3, 512) pairs. This is a development panel. The [unseen-length results](../BENCHMARKS.md#v041-regression-checks) use a separate sample.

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
| Odd, non-smooth through 31 | 7 | 0.176 (7/0) | 0.150 (7/0) | 0.152 (7/0) | 0.170 (7/0) |
| Same outer lengths with even rows | 7 | 0.446 (7/0) | 0.381 (7/0) | 0.360 (7/0) | 0.344 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.517 (7/0) | 0.623 (7/0) | 0.514 (7/0) | 0.685 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.536 (126/0) | 0.619 (126/0) | 0.543 (126/0) | 0.709 (126/0) |
| All direct eight-lane lengths | 83 | 0.797 (82/0) | 0.917 (48/0) | 0.920 (64/0) | 0.938 (54/0) |
| 481–544 excluding 512 | 63 | 0.518 (61/0) | 0.538 (62/0) | 0.514 (61/0) | 0.596 (60/0) |
| Long batches, four workers | 14 | 0.789 (13/0) | 0.904 (14/0) | 0.940 (9/2) | 0.897 (11/0) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.534–0.539 and 0.617–0.636 on Intel and from 0.526–0.539 and 0.702–0.720 on Apple, f32 then f64. Intel f32 batch medians spanned 0.778–0.806. Parallel measurements varied more than serial measurements.

### Direct row writes and inverse input

A parallel row used to write a private tile and then schedule a copy to its destination. The standard adapter now hands each task an exclusive output slice when the row uses at most 128 four-lane packets or 64 eight-lane packets. Each task reuses a local array across its rows. This takes up to 4 KiB of packet storage for f32 and 8 KiB for f64. Larger rows and non-packet engines keep the private tile. The plan retains its allocated workspaces so other schedulers can still use them.

The first outer inverse reads directly from the caller’s spectrum. Later axes reuse staging in place. Singleton outer dimensions alone still need a copy before endpoint projection. The same rule applies to serial and parallel grids.

This experiment compares the [direct-write revision](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f) to the [folded revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a). Both used Instant with a budget of four workers. Each ratio is the median of the per-shape ratios, with the range of seven seed medians in brackets. Counts show results more than 3% faster or slower. The five single rows provide a control for timing variation.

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

### Wider grid strips and fused stores

We compared the new column kernel to the [direct-write revision](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f). On binary outer axes from 32 to 1,024, groups of four or eight columns now write their final butterfly straight to the destination. This saves one write and read of the workspace per strip. On Intel the f32 kernel also carries eight columns at a time when the current row and worker tile both have room. It reuses the four-column rotations. Shorter strips, mixed axes and in-place tasks on whole planes keep the existing lane width.

Both builds used Instant. The one-worker panel includes 28 grids. The four-worker panel uses the 17 with at least 65,536 samples. The budget allows serial choices. Ratios are current ÷ previous time for warm pairs. Each cell shows the median of per-grid medians, the range of the five seed medians and counts more than 3% faster or slower. These are development measurements. Background CPU load was high on Intel, especially during the four-worker tests.

| Host | Budget | Grids | f32 ratio [spread] | Faster / slower | f64 ratio [spread] | Faster / slower |
|---|---:|---:|---:|---:|---:|---:|
| Intel | 1 | 28 | 0.880 [0.875–0.896] | 23 / 0 | 0.971 [0.964–0.977] | 12 / 3 |
| Intel | 4 | 17 | 0.877 [0.870–0.894] | 12 / 1 | 0.970 [0.959–0.998] | 8 / 2 |
| Apple | 1 | 28 | 0.960 [0.954–0.967] | 19 / 0 | 0.984 [0.972–0.989] | 8 / 1 |
| Apple | 4 | 17 | 1.006 [0.982–1.023] | 2 / 2 | 0.994 [0.965–1.004] | 3 / 3 |

Of the 17 grids with a four-worker budget on Intel, Instant chose tasks on six for f32 and 13 for f64. Those subsets took 0.887× and 0.970× the previous time, respectively. Five of six f32 grids and six of 13 f64 grids improved by more than 3%. One f32 grid and two f64 grids lost more than 3%. Apple used tasks on all 17 grids.

The largest single-worker slowdown was Intel f64 at 512 × 1,024 (1.124×). Four of the five runs exceeded 1.09×. An earlier build of the same column algorithm measured 0.948× on that grid against the same baseline. We have yet to isolate the cause of this change.

At four workers the largest Intel ratios were 1.070× for 16 × 32 × 512 in f32 and 1.041× for 8 × 256 × 64 in f64. On Apple they were 1.046× for 512 × 512 in f32 and 1.076× for 512 × 256 in f64. Each of those four-worker cases lost more than 3% in three of five seeds.

An earlier build of the same strip algorithm also showed larger four-worker losses against the same baseline. Intel f64 at 8 × 256 × 64 reached 1.375× and 384 × 512 reached 1.133×. Apple f32 at 256 × 1,024 reached 1.089×. The latter two ratios fell to 0.954× and 0.982× in the current run. The variation limits conclusions about individual parallel shapes.

To repeat the comparison, use the Focus builds in one process on CPUs 4–7 on Intel or the default scheduler on Apple. Give the pool four threads and set the planner’s worker limit separately. Shuffle cases and precisions for each seed from 85225 through 85229 and randomize build order per case. Use the suite’s `inputs` and `measure` with clamp(524288 ÷ real points, 3, 128) warm pairs and no latency or eviction samples.

Take outer lengths 32, 64, 128, 256, 512 and 1,024 crossed with row lengths 64, 256 and 1,024 up to 524,288 points. Also include 32 × 64 × 128, 32 × 32 × 128, 16 × 32 × 512, 16 × 15 × 32, 7 × 48 × 512, 9 × 27 × 320, 512 × 512, 256 × 512, 384 × 512, 8 × 256 × 64 and 11 × 32 × 127.

### When does adding workers help?

We forced either one or four workers on the [direct-write revision](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f) across 66 shapes. We held the Instant row kernel and tiling choice fixed, used block size one and a four-thread pool, and randomized the order of the two choices. These examples give median warm time with four workers divided by time with one, f32 / f64.

| Shape | Intel | Intel repeat | Apple |
|---|---:|---:|---:|
| Batch of 64 × 1,024 | 0.885 / 1.155 | 0.847 / 1.235 | 0.622 / 0.504 |
| Grid of 256 × 256 | 1.709 / 1.540 | 1.109 / 1.197 | 0.786 / 0.641 |

Both shapes contain 65,536 real samples. The grid also needs work along the outer axis. The Intel cores were busy with other work, and the size of the penalty changed on a repeat with the same binary. These results give little support for a universal cutoff based on sample count alone.

Use the Focus setup with seeds 95023–95029, or 95023–95027 for the Intel repeat. Shuffle shapes and precisions for each seed. Pause 2 ms before each `measure` call, outside the timing interval. Use clamp(1048576 ÷ real points, 3, 512) warm pairs. The first forward and independent inverse took longer with four workers on Intel for both examples in both precisions, even where the warm batch benefited.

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
| Intel | Complex | 0.887 [0.819–0.915] (5) | 0.31 [0.305–0.323] (7) | 0.685 [0.649–0.807] (5) | 0.442 [0.432–0.473] (7) |
| Intel | Real | 0.569 [0.545–0.58] (7) | 0.285 [0.266–0.307] (7) | 0.697 [0.685–0.725] (7) | 0.278 [0.266–0.291] (7) |
| Intel | DCT-I | 0.593 [0.589–0.613] (7) | 0.763 [0.737–0.831] (7) | 0.484 [0.451–0.547] (7) | 0.611 [0.555–0.627] (7) |
| Intel | DCT-II | 0.357 [0.346–0.38] (6) | 0.539 [0.513–0.557] (7) | 0.438 [0.433–0.441] (6) | 0.493 [0.482–0.511] (7) |
| Intel | DCT-III | 0.359 [0.349–0.379] (6) | 0.54 [0.53–0.553] (7) | 0.437 [0.357–0.445] (6) | 0.495 [0.483–0.511] (7) |
| Intel | DCT-IV | 0.423 [0.402–0.429] (7) | 0.43 [0.424–0.442] (7) | 0.48 [0.466–0.513] (6) | 0.574 [0.526–0.598] (7) |
| Intel | DST-I | 0.457 [0.451–0.477] (7) | 0.528 [0.522–0.54] (7) | 0.44 [0.432–0.471] (6) | 0.629 [0.594–0.638] (7) |
| Intel | DST-II | 0.358 [0.352–0.38] (7) | 0.516 [0.503–0.531] (7) | 0.445 [0.435–0.481] (7) | 0.471 [0.384–0.484] (7) |
| Intel | DST-III | 0.365 [0.361–0.391] (7) | 0.509 [0.489–0.526] (7) | 0.442 [0.395–0.446] (7) | 0.495 [0.447–0.503] (7) |
| Intel | DST-IV | 0.414 [0.414–0.421] (6) | 0.407 [0.398–0.412] (7) | 0.482 [0.478–0.491] (7) | 0.512 [0.498–0.52] (7) |
| Intel | Hartley | 0.317 [0.309–0.345] (6) | 0.407 [0.39–0.43] (7) | 0.433 [0.428–0.445] (6) | 0.402 [0.387–0.435] (7) |
| Apple | Complex | 0.914 [0.9–0.919] (5) | 0.336 [0.33–0.391] (7) | 0.985 [0.918–1.049] (4) | 0.55 [0.537–0.567] (7) |
| Apple | Real | 0.706 [0.701–0.71] (7) | 0.247 [0.232–0.252] (7) | 0.858 [0.811–0.86] (6) | 0.355 [0.339–0.366] (7) |
| Apple | DCT-I | 0.445 [0.438–0.453] (7) | 0.612 [0.562–0.63] (7) | 0.449 [0.437–0.497] (7) | 0.61 [0.594–0.631] (6) |
| Apple | DCT-II | 0.524 [0.51–0.527] (6) | 0.367 [0.363–0.386] (7) | 0.667 [0.624–0.694] (6) | 0.479 [0.474–0.502] (7) |
| Apple | DCT-III | 0.525 [0.515–0.536] (6) | 0.373 [0.345–0.39] (7) | 0.689 [0.664–0.692] (6) | 0.465 [0.414–0.484] (7) |
| Apple | DCT-IV | 0.572 [0.526–0.593] (6) | 0.55 [0.535–0.556] (7) | 0.767 [0.759–0.841] (6) | 0.615 [0.396–0.623] (7) |
| Apple | DST-I | 0.281 [0.275–0.285] (6) | 0.45 [0.441–0.472] (7) | 0.411 [0.406–0.429] (6) | 0.54 [0.525–0.573] (7) |
| Apple | DST-II | 0.517 [0.484–0.539] (6) | 0.344 [0.314–0.349] (7) | 0.705 [0.654–0.714] (6) | 0.491 [0.453–0.516] (7) |
| Apple | DST-III | 0.526 [0.524–0.546] (6) | 0.352 [0.349–0.356] (7) | 0.728 [0.688–0.739] (6) | 0.496 [0.426–0.51] (7) |
| Apple | DST-IV | 0.584 [0.558–0.611] (6) | 0.49 [0.394–0.504] (7) | 0.766 [0.751–0.851] (6) | 0.531 [0.433–0.56] (7) |
| Apple | Hartley | 0.523 [0.518–0.541] (6) | 0.334 [0.333–0.34] (7) | 0.732 [0.726–0.8] (6) | 0.45 [0.417–0.483] (7) |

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

The [Gaussian plan](special.md#error-bound) uses one FFT at all supported tolerances. It stores a short stencil per point. At 1,024 f64 complex inputs and outputs and tolerance 1e−12 on Apple, type 1 fell from 117.1 µs in the [v0.4.0 measurements](advanced-results.md#warm-specialist-plans) to **16.9 µs**. Type 2 fell from 151.0 to **14.2 µs**. Both now beat a precomputed dense complex matrix at this size. The direct reference needs 16 MiB for the matrix. The [setup measurements](../BENCHMARKS.md#footprint-and-setup) show the extra cost of storing weights at tighter tolerances. No other NUFFT or Zoom FFT library was timed.

| Transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 1e−2 | 6.5 [6.0–6.9] | 359.1 [356.3–440.3] | 8.9 [8.6–9.4] | 85.8 [82.7–102.5] |
| Type 1, 1e−12 | 11.1 [11.1–11.6] | 365.1 [354.7–369.4] | 16.9 [16.7–19.4] | 92.0 [84.3–94.6] |
| Type 2, 1e−2 | 5.9 [5.4–7.0] | 381.8 [345.5–388.3] | 7.8 [7.7–8.9] | 100.8 [92.7–107.7] |
| Type 2, 1e−12 | 11.3 [11.0–11.9] | 362.5 [355.2–379.5] | 14.2 [13.2–14.5] | 112.1 [84.8–128.4] |
| Zoom [−0.125, 0.125) | 7.3 [6.9–8.4] | 361.2 [355.8–410.8] | 9.9 [9.5–10.1] | 93.4 [91.5–104.1] |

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
| 32 | 3.67 | 0.029 [0.028–0.030] | 0.980 | 0.602 | 0.641 | 0.543 | — | 0.776 | 0.476 | 0.131 |
| 96 | 5.36 | 0.084 [0.083–0.087] | 0.957 | 0.899 | 1.083 | 0.382 | — | 0.914 | 0.267 | 0.231 |
| 256 | 5.76 | 0.182 [0.182–0.187] | 0.835 | 0.739 | 1.088 | 0.491 | — | 1.229 | 1.076 | 0.242 |
| 441 | 7.61 | 0.384 [0.377–0.391] | 0.394 | 0.432 | — | 0.236 | — | 0.353 | 0.744 | 0.240 |
| 480 | 8.62 | 0.414 [0.412–0.417] | 0.960 | 0.830 | 1.158 | 0.577 | 0.795 | 1.115 | 1.338 | 0.302 |
| 512 | 7.37 | 0.373 [0.372–0.376] | 0.837 | 0.742 | 1.059 | 0.489 | — | 1.303 | 1.091 | 0.276 |
| 960 | 10.12 | 0.726 [0.722–0.753] | 0.798 | 0.653 | 0.994 | 0.442 | — | 0.908 | 0.820 | 0.287 |
| 997 | 23.84 | 4.547 [4.527–4.598] | 0.965 | 0.641 | — | 0.127 | 0.145 | 0.801 | 0.551 | 0.226 |
| 1024 | 11.68 | 0.732 [0.731–0.735] | 0.755 | 0.694 | 1.012 | 0.471 | 0.673 | 1.271 | 0.981 | 0.290 |
| 1152 | 10.27 | 0.889 [0.888–0.889] | 0.803 | 0.723 | 0.988 | 0.594 | — | 0.933 | 0.860 | 0.287 |
| 1536 | 13.75 | 1.162 [1.157–1.175] | 0.784 | 0.677 | 0.968 | 0.430 | — | 0.932 | 0.792 | 0.294 |
| 1920 | 16.27 | 1.526 [1.518–1.548] | 0.809 | 0.659 | 0.940 | 0.449 | — | 0.928 | 0.851 | 0.311 |
| 2048 | 16.98 | 1.552 [1.541–1.571] | 0.772 | 0.646 | 0.941 | 0.473 | — | 1.257 | 0.890 | 0.306 |
| 3528 | 27.82 | 3.772 [3.764–3.822] | 0.994 | 0.805 | — | 0.478 | — | 1.161 | 0.927 | 0.354 |
| 4093 | 66.86 | 21.944 [21.896–22.142] | 0.970 | 0.379 | — | 0.147 | — | 0.729 | 0.438 | 0.131 |
| 4096 | 28.90 | 3.285 [3.216–3.300] | 0.744 | 0.648 | 0.868 | 0.471 | 0.698 | 1.106 | 0.839 | 0.314 |
| 8192 | 51.82 | 7.377 [7.005–7.390] | 0.794 | 0.636 | 0.467 | 0.470 | — | 1.097 | 0.829 | 0.241 |
| 11025 | 57.19 | 14.415 [14.370–14.441] | 0.392 | 0.364 | — | 0.218 | — | 0.300 | 0.720 | 0.306 |
| 44100 | 117.37 | 68.587 [68.183–68.813] | 0.911 | 0.628 | — | 0.551 | — | 0.936 | 0.885 | 0.302 |
| 48000 | 285.12 | 53.332 [53.195–54.596] | 0.834 | 0.619 | 0.467 | 0.456 | — | 0.846 | 0.725 | 0.300 |
| 65536 | 214.96 | 91.297 [91.243–91.301] | 0.989 | 0.804 | 0.483 | 0.526 | 0.745 | 1.285 | 0.899 | 0.323 |
| 65537 | 713.57 | 325.628 [324.683–327.511] | 0.965 | 0.579 | — | 0.143 | — | 0.177 | 0.265 | 0.170 |
| 262144 | 852.47 | 466.264 [462.336–469.594] | 0.995 | 0.790 | 0.504 | 0.537 | — | 1.172 | 0.754 | 0.354 |
| 1048576 | 3558.98 | 2965.452 [2647.066–3066.894] | 0.957 | 0.814 | 0.483 | 0.547 | — | 1.065 | 0.779 | 0.386 |
| 17 × 31 | 8.59 | 2.523 [2.495–2.531] | 0.269 | — | — | 0.916 | — | 0.676 | 0.336 | 0.794 |
| 256 × 256 | 17.61 | 92.406 [92.296–96.330] | 0.507 | — | — | 0.560 | 0.746 | 1.058 | 0.808 | 0.764 |
| 512 × 512 | 40.95 | 459.836 [456.474–462.758] | 0.585 | — | — | 0.610 | — | 1.126 | 0.740 | 0.676 |
| Batch 8 × 480 | 9.34 | 3.372 [3.344–3.373] | 0.967 | 0.801 | 1.116 | 0.466 | 0.724 | 1.102 | 1.282 | 0.863 |
| Batch 16 × 997 | 23.58 | 74.701 [74.385–75.550] | 0.957 | 0.665 | — | 0.131 | — | 0.811 | 0.561 | 0.479 |
| Batch 64 × 1024 | 12.34 | 48.469 [48.406–49.222] | 0.774 | 0.652 | 0.947 | 0.435 | — | 1.162 | 0.848 | 0.402 |
| 16 × 15 × 32 | 11.09 | 17.271 [16.818–17.483] | 0.295 | — | — | 1.007 | — | 1.277 | 1.962 | 0.837 |
| 32 × 64 × 128 | 35.67 | 506.118 [493.558–524.861] | 0.396 | — | — | 0.686 | — | 1.486 | 1.158 | 0.884 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.22 | 0.037 [0.036–0.037] | 0.993 | 0.701 | 0.692 | 0.781 | — | 0.852 | 0.649 | 0.141 |
| 96 | 6.47 | 0.099 [0.099–0.100] | 0.876 | 0.694 | 0.932 | 0.505 | — | 0.854 | 0.300 | 0.244 |
| 256 | 5.61 | 0.251 [0.251–0.252] | 0.884 | 0.753 | 1.106 | 0.607 | — | 1.002 | 0.958 | 0.289 |
| 441 | 7.45 | 0.512 [0.510–0.517] | 0.370 | 0.356 | — | 0.310 | — | 0.452 | 0.777 | 0.269 |
| 480 | 7.97 | 0.504 [0.504–0.505] | 0.894 | 0.640 | 1.125 | 0.714 | 0.920 | 0.841 | 0.977 | 0.341 |
| 512 | 6.41 | 0.504 [0.504–0.504] | 0.896 | 0.708 | 1.082 | 0.700 | — | 0.993 | 0.920 | 0.311 |
| 960 | 9.59 | 1.066 [1.054–1.098] | 0.896 | 0.612 | 1.159 | 0.602 | — | 0.764 | 0.645 | 0.361 |
| 997 | 23.62 | 5.276 [5.191–5.400] | 0.871 | 0.394 | — | 0.142 | 0.157 | 0.457 | 0.398 | 0.200 |
| 1024 | 8.55 | 1.062 [1.056–1.084] | 0.888 | 0.653 | 1.088 | 0.744 | 0.879 | 1.016 | 0.784 | 0.334 |
| 1152 | 10.08 | 1.268 [1.264–1.274] | 0.891 | 0.630 | 1.028 | 0.697 | — | 0.758 | 0.629 | 0.323 |
| 1536 | 11.40 | 1.689 [1.682–1.703] | 0.888 | 0.593 | 0.928 | 0.799 | — | 0.755 | 0.624 | 0.317 |
| 1920 | 13.67 | 2.267 [2.235–2.273] | 0.885 | 0.594 | 0.932 | 0.671 | — | 0.780 | 0.751 | 0.351 |
| 2048 | 10.31 | 2.289 [2.278–2.295] | 0.893 | 0.622 | 0.859 | 0.749 | — | 0.977 | 0.749 | 0.320 |
| 3528 | 27.06 | 6.055 [6.045–6.105] | 1.000 | 0.792 | — | 0.847 | — | 0.950 | 0.872 | 0.345 |
| 4093 | 75.95 | 31.767 [31.652–31.808] | 1.034 | 0.358 | — | 0.179 | — | 0.577 | 0.360 | 0.200 |
| 4096 | 17.24 | 5.369 [5.334–5.526] | 0.928 | 0.659 | 0.502 | 0.789 | 0.912 | 0.960 | 0.653 | 0.268 |
| 8192 | 30.61 | 12.203 [12.186–12.371] | 0.958 | 0.671 | 0.441 | 0.552 | — | 0.886 | 0.570 | 0.252 |
| 11025 | 58.20 | 21.946 [21.822–23.050] | 0.373 | 0.336 | — | 0.314 | — | 0.426 | 0.628 | 0.280 |
| 44100 | 134.78 | 101.668 [100.645–103.165] | 0.824 | 0.723 | — | 0.714 | — | 0.849 | 0.793 | 0.278 |
| 48000 | 215.24 | 100.974 [100.650–101.486] | 1.003 | 0.658 | 0.533 | 0.667 | — | 0.813 | 0.818 | 0.353 |
| 65536 | 244.86 | 134.041 [133.577–145.691] | 0.988 | 0.647 | 0.407 | 0.535 | 0.818 | 0.915 | 0.609 | 0.267 |
| 65537 | 817.84 | 451.657 [448.416–461.206] | 0.977 | 0.410 | — | 0.165 | — | 0.111 | 0.181 | 0.122 |
| 262144 | 873.03 | 836.820 [819.564–839.894] | 0.990 | 0.725 | 0.392 | 0.480 | — | 0.817 | 0.581 | 0.295 |
| 1048576 | 3796.62 | 5340.912 [5302.081–5571.494] | 0.991 | 0.709 | 0.463 | 0.476 | — | 0.870 | 0.746 | 0.375 |
| 17 × 31 | 7.96 | 2.575 [2.559–2.637] | 0.235 | — | — | 0.669 | — | 0.596 | 0.269 | 0.516 |
| 256 × 256 | 31.26 | 148.109 [146.043–167.814] | 0.669 | — | — | 0.696 | 0.920 | 0.960 | 0.809 | 0.764 |
| 512 × 512 | 60.74 | 800.958 [783.410–838.924] | 0.696 | — | — | 0.774 | — | 0.966 | 0.734 | 0.649 |
| Batch 8 × 480 | 8.67 | 4.112 [4.104–4.126] | 0.897 | 0.594 | 1.017 | 0.692 | 0.825 | 0.834 | 0.837 | 0.722 |
| Batch 16 × 997 | 26.82 | 92.184 [91.552–92.307] | 0.918 | 0.424 | — | 0.154 | — | 0.498 | 0.431 | 0.307 |
| Batch 64 × 1024 | 9.62 | 72.056 [70.263–75.401] | 0.893 | 0.636 | 0.968 | 0.697 | — | 0.937 | 0.647 | 0.358 |
| 16 × 15 × 32 | 13.29 | 23.575 [23.481–23.783] | 0.362 | — | — | 1.475 | — | 1.181 | 1.571 | 0.723 |
| 32 × 64 × 128 | 65.33 | 821.230 [809.245–859.699] | 0.472 | — | — | 0.947 | — | 1.088 | 0.785 | 0.871 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 228.13 | 91.407 [90.772–91.867] | 1.002 | 0.424 | 0.552 | 1.841 | — |
| 262144 | 904.52 | 474.808 [468.201–485.015] | 0.998 | 0.643 | — | 2.638 | — |
| 1048576 | 6426.15 | 2813.267 [2785.409–3040.722] | 1.023 | 0.707 | — | 3.267 | — |
| 17 × 31 | 7.87 | 2.482 [2.470–2.492] | 0.268 | 0.158 | — | 0.547 | 0.094 |
| 256 × 256 | 23.46 | 92.121 [91.393–93.736] | 0.505 | 0.447 | 0.656 | 2.008 | 0.668 |
| 512 × 512 | 215.34 | 328.699 [295.070–342.992] | 0.470 | 0.609 | — | 2.111 | 0.681 |
| Batch 8 × 480 | 8.13 | 3.352 [3.347–3.428] | 0.963 | 0.121 | 0.236 | 1.690 | 0.848 |
| Batch 16 × 997 | 40.98 | 60.022 [57.179–63.241] | 1.131 | 0.197 | — | 2.437 | 0.391 |
| Batch 64 × 1024 | 12.52 | 48.465 [47.924–48.779] | 0.775 | 0.540 | — | 3.887 | 0.587 |
| 16 × 15 × 32 | 16.13 | 16.997 [16.714–17.008] | 0.295 | 0.437 | — | 2.067 | 0.284 |
| 32 × 64 × 128 | 225.29 | 362.395 [349.246–390.095] | 0.351 | 1.011 | — | 3.594 | 0.759 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 240.61 | 134.335 [133.221–137.242] | 0.989 | 0.510 | 0.783 | 1.617 | — |
| 262144 | 956.88 | 840.192 [830.471–846.658] | 0.965 | 0.528 | — | 2.583 | — |
| 1048576 | 10086.48 | 5880.307 [5709.071–6718.117] | 0.991 | 0.868 | — | 2.926 | — |
| 17 × 31 | 10.05 | 2.535 [2.524–2.537] | 0.232 | 0.165 | — | 0.619 | 0.100 |
| 256 × 256 | 40.56 | 147.221 [147.035–148.359] | 0.664 | 0.651 | 0.889 | 2.317 | 0.636 |
| 512 × 512 | 544.81 | 680.702 [575.914–710.173] | 0.696 | 0.972 | — | 2.393 | 0.804 |
| Batch 8 × 480 | 7.87 | 4.132 [4.105–4.280] | 0.902 | 0.153 | 0.206 | 1.680 | 0.705 |
| Batch 16 × 997 | 43.82 | 67.956 [53.785–72.279] | 0.932 | 0.222 | — | 1.400 | 0.211 |
| Batch 64 × 1024 | 10.14 | 70.565 [70.105–72.325] | 0.896 | 0.756 | — | 3.250 | 0.343 |
| 16 × 15 × 32 | 17.11 | 23.683 [23.548–23.780] | 0.366 | 0.332 | — | 1.895 | 0.354 |
| 32 × 64 × 128 | 409.20 | 590.169 [558.372–670.865] | 0.428 | 0.553 | — | 2.897 | 0.961 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 6.00 | 0.029 [0.029–0.030] | 1.005 | 0.793 | 0.658 | 0.696 | — | 0.097 | 1.039 | 0.666 |
| 96 | 5.25 | 0.091 [0.090–0.092] | 0.907 | 0.476 | 0.943 | 0.457 | — | 0.182 | — | 0.652 |
| 256 | 3.88 | 0.198 [0.196–0.199] | 0.890 | 0.572 | 0.995 | 0.509 | — | 0.217 | 1.137 | 1.041 |
| 441 | 12.54 | 0.496 [0.479–0.497] | 0.441 | 0.138 | — | 0.403 | — | 0.194 | — | — |
| 480 | 6.58 | 0.416 [0.416–0.421] | 0.925 | 0.419 | 1.073 | 0.676 | 0.823 | 0.255 | — | 0.712 |
| 512 | 7.75 | 0.419 [0.419–0.427] | 0.922 | 0.551 | 1.053 | 0.641 | — | 0.247 | 1.226 | 1.048 |
| 960 | 9.04 | 0.873 [0.871–0.874] | 0.912 | 0.422 | 1.123 | 0.587 | — | 0.276 | — | 0.675 |
| 997 | 27.92 | 4.666 [4.617–4.821] | 0.935 | 0.358 | — | 0.156 | 0.179 | 0.178 | — | — |
| 1024 | 9.42 | 0.861 [0.856–0.893] | 0.901 | 0.535 | 1.092 | 0.682 | 0.841 | 0.263 | 1.174 | 0.820 |
| 1152 | 8.62 | 1.052 [1.036–1.053] | 0.924 | 0.348 | 1.078 | 0.703 | — | 0.261 | — | — |
| 1536 | 11.25 | 1.416 [1.382–1.419] | 0.929 | 0.546 | 1.105 | 0.790 | — | 0.270 | — | 0.747 |
| 1920 | 19.17 | 1.859 [1.852–1.862] | 0.915 | 0.365 | 1.100 | 0.700 | — | 0.281 | — | 0.782 |
| 2048 | 11.21 | 1.863 [1.846–1.875] | 0.911 | 0.528 | 1.067 | 0.732 | — | 0.274 | 1.189 | 0.866 |
| 3528 | 25.08 | 4.297 [4.167–4.330] | 0.967 | 0.326 | — | 0.705 | — | 0.218 | — | — |
| 4093 | 63.25 | 21.122 [20.918–21.400] | 0.893 | 0.319 | — | 0.177 | — | 0.178 | — | — |
| 4096 | 21.50 | 3.999 [3.958–4.045] | 0.936 | 0.514 | 1.037 | 0.746 | 0.847 | 0.294 | 1.116 | 0.948 |
| 8192 | 26.33 | 9.410 [9.319–9.424] | 0.888 | 0.555 | 1.004 | 0.715 | — | 0.306 | — | 1.113 |
| 11025 | 50.58 | 17.116 [16.743–17.214] | 0.413 | 0.205 | — | 0.318 | — | 0.246 | — | — |
| 44100 | 91.42 | 78.665 [78.203–78.913] | 0.876 | 0.257 | — | 0.694 | — | 0.243 | — | — |
| 48000 | 150.92 | 75.311 [74.946–75.675] | 0.965 | 0.237 | 0.798 | 0.599 | — | 0.319 | — | — |
| 65536 | 167.92 | 93.565 [93.404–96.604] | 0.963 | 0.556 | 0.597 | 0.505 | 0.760 | 0.279 | — | 1.310 |
| 65537 | 510.25 | 303.761 [302.242–316.633] | 0.978 | 0.193 | — | 0.136 | — | 0.115 | — | — |
| 262144 | 682.54 | 444.334 [442.438–447.500] | 0.961 | 0.608 | 0.667 | 0.380 | — | 0.291 | — | 1.194 |
| 1048576 | 2634.04 | 2171.166 [2155.750–2192.834] | 0.986 | 0.650 | 0.763 | 0.460 | — | 0.300 | — | 1.200 |
| 17 × 31 | 9.04 | 2.313 [2.281–2.350] | 0.210 | — | — | 0.550 | — | 0.582 | — | — |
| 256 × 256 | 12.88 | 102.529 [101.958–102.651] | 0.481 | — | — | 0.575 | 0.861 | 0.657 | — | — |
| 512 × 512 | 25.50 | 465.323 [464.365–478.448] | 0.555 | — | — | 0.709 | — | 0.656 | — | — |
| Batch 8 × 480 | 12.04 | 3.364 [3.326–3.552] | 0.915 | 0.425 | 1.035 | 0.738 | 0.869 | 0.574 | — | 0.708 |
| Batch 16 × 997 | 20.71 | 74.451 [73.267–77.598] | 0.935 | 0.361 | — | 0.156 | — | 0.446 | — | — |
| Batch 64 × 1024 | 10.33 | 57.870 [57.383–59.477] | 0.912 | 0.532 | 0.991 | 0.702 | — | 0.576 | 1.108 | 0.593 |
| 16 × 15 × 32 | 15.04 | 18.791 [18.653–18.824] | 0.297 | — | — | 1.900 | — | 0.574 | — | — |
| 32 × 64 × 128 | 19.58 | 571.646 [565.938–572.812] | 0.430 | — | — | 1.005 | — | 0.697 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.83 | 0.035 [0.034–0.035] | 1.015 | 0.725 | 0.585 | 0.975 | — | 0.111 | 0.405 | 0.507 |
| 96 | 8.88 | 0.131 [0.131–0.132] | 0.916 | 0.548 | 0.841 | 0.970 | — | 0.255 | — | 0.504 |
| 256 | 5.96 | 0.344 [0.343–0.348] | 0.967 | 0.673 | 1.047 | 0.959 | — | 0.368 | 0.481 | 0.720 |
| 441 | 8.46 | 0.842 [0.839–0.843] | 0.437 | 0.202 | — | 0.686 | — | 0.323 | — | — |
| 480 | 8.33 | 0.693 [0.689–0.698] | 0.898 | 0.535 | 0.987 | 0.830 | 0.949 | 0.401 | — | 0.492 |
| 512 | 6.71 | 0.686 [0.680–0.688] | 0.901 | 0.625 | 0.975 | 0.884 | — | 0.384 | 0.441 | 0.687 |
| 960 | 11.50 | 1.555 [1.538–1.556] | 0.941 | 0.552 | 1.073 | 0.930 | — | 0.471 | — | 0.529 |
| 997 | 24.17 | 7.365 [7.361–7.391] | 0.908 | 0.293 | — | 0.238 | 0.268 | 0.239 | — | — |
| 1024 | 8.00 | 1.543 [1.533–1.556] | 0.932 | 0.635 | 1.076 | 0.906 | 0.974 | 0.445 | 0.453 | 0.698 |
| 1152 | 11.25 | 1.762 [1.755–1.774] | 0.900 | 0.421 | 0.995 | 0.824 | — | 0.425 | — | — |
| 1536 | 17.17 | 2.354 [2.333–2.362] | 0.893 | 0.632 | 1.009 | 0.869 | — | 0.436 | — | 0.443 |
| 1920 | 12.25 | 3.157 [3.121–3.177] | 0.895 | 0.432 | 1.012 | 0.822 | — | 0.464 | — | 0.478 |
| 2048 | 9.17 | 3.147 [3.144–3.265] | 0.900 | 0.550 | 0.927 | 0.815 | — | 0.442 | 0.437 | 0.691 |
| 3528 | 25.21 | 8.523 [8.478–8.600] | 0.991 | 0.515 | — | 0.998 | — | 0.405 | — | — |
| 4093 | 68.33 | 38.457 [38.446–38.491] | 0.963 | 0.318 | — | 0.302 | — | 0.229 | — | — |
| 4096 | 14.88 | 7.410 [7.342–7.424] | 0.871 | 0.622 | 1.034 | 0.859 | 0.901 | 0.490 | 0.439 | 0.719 |
| 8192 | 30.75 | 16.912 [16.898–17.164] | 0.925 | 0.622 | 0.876 | 0.863 | — | 0.427 | — | 0.793 |
| 11025 | 49.33 | 31.050 [30.946–31.384] | 0.368 | 0.254 | — | 0.597 | — | 0.364 | — | — |
| 44100 | 105.88 | 150.888 [150.384–152.397] | 0.862 | 0.389 | — | 0.930 | — | 0.354 | — | — |
| 48000 | 153.42 | 137.294 [135.621–137.315] | 0.979 | 0.320 | 0.816 | 0.776 | — | 0.464 | — | — |
| 65536 | 166.29 | 177.820 [176.870–178.680] | 0.950 | 0.634 | 0.462 | 0.570 | 0.878 | 0.413 | — | 0.475 |
| 65537 | 589.25 | 533.114 [530.553–554.011] | 0.974 | 0.243 | — | 0.140 | — | 0.185 | — | — |
| 262144 | 679.17 | 848.604 [824.656–885.188] | 0.965 | 0.674 | 0.639 | 0.474 | — | 0.442 | — | 0.461 |
| 1048576 | 2670.62 | 4191.062 [4134.542–4386.396] | 0.968 | 0.661 | 0.707 | 0.454 | — | 0.454 | — | 0.481 |
| 17 × 31 | 15.88 | 2.864 [2.759–2.940] | 0.219 | — | — | 0.509 | — | 0.463 | — | — |
| 256 × 256 | 14.75 | 176.966 [174.820–180.560] | 0.653 | — | — | 0.853 | 0.992 | 0.742 | — | — |
| 512 × 512 | 35.38 | 819.333 [815.219–825.354] | 0.725 | — | — | 0.893 | — | 0.748 | — | — |
| Batch 8 × 480 | 7.96 | 5.702 [5.551–5.789] | 0.917 | 0.547 | 0.981 | 0.834 | 0.906 | 0.626 | — | 0.503 |
| Batch 16 × 997 | 24.67 | 118.586 [117.617–122.360] | 0.913 | 0.300 | — | 0.244 | — | 0.350 | — | — |
| Batch 64 × 1024 | 12.04 | 102.404 [100.664–102.854] | 0.915 | 0.622 | 0.978 | 0.822 | — | 0.659 | 0.452 | 0.701 |
| 16 × 15 × 32 | 11.83 | 27.879 [27.636–27.972] | 0.423 | — | — | 1.937 | — | 0.549 | — | — |
| 32 × 64 × 128 | 36.33 | 938.240 [925.781–961.958] | 0.584 | — | — | 1.234 | — | 0.775 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 172.25 | 95.484 [88.919–99.596] | 0.955 | 0.549 | 0.809 | — |
| 262144 | 710.29 | 325.667 [324.771–415.812] | 0.953 | 0.446 | — | — |
| 1048576 | 3087.25 | 1632.521 [1567.250–1641.021] | 1.046 | 0.465 | — | — |
| 17 × 31 | 9.75 | 2.434 [2.393–2.446] | 0.222 | 0.117 | — | 0.086 |
| 256 × 256 | 28.21 | 90.841 [87.112–103.971] | 0.580 | 0.776 | 0.942 | 0.767 |
| 512 × 512 | 48.46 | 239.781 [197.521–324.771] | 0.538 | 0.834 | — | 0.704 |
| Batch 8 × 480 | 10.25 | 3.378 [3.356–3.531] | 0.917 | 0.121 | 0.174 | 0.570 |
| Batch 16 × 997 | 43.08 | 37.930 [36.791–43.837] | 0.757 | 0.272 | — | 0.215 |
| Batch 64 × 1024 | 21.62 | 38.857 [33.018–53.516] | 0.803 | 0.580 | — | 0.642 |
| 16 × 15 × 32 | 18.17 | 18.804 [18.693–19.336] | 0.295 | 0.466 | — | 0.203 |
| 32 × 64 × 128 | 50.96 | 241.000 [228.927–275.292] | 0.384 | 0.964 | — | 0.735 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 178.17 | 146.911 [144.471–157.143] | 0.986 | 0.784 | 1.047 | — |
| 262144 | 710.50 | 607.042 [591.188–619.667] | 1.045 | 0.794 | — | — |
| 1048576 | 3405.54 | 2935.188 [2925.771–2969.271] | 0.863 | 0.749 | — | — |
| 17 × 31 | 9.00 | 2.964 [2.809–2.997] | 0.215 | 0.130 | — | 0.060 |
| 256 × 256 | 41.25 | 116.477 [104.901–117.156] | 0.587 | 0.886 | 0.904 | 0.765 |
| 512 × 512 | 104.46 | 327.031 [309.771–531.333] | 0.555 | 0.918 | — | 0.770 |
| Batch 8 × 480 | 9.83 | 5.626 [5.545–5.786] | 0.881 | 0.192 | 0.268 | 0.618 |
| Batch 16 × 997 | 50.21 | 64.250 [59.362–68.766] | 0.725 | 0.358 | — | 0.274 |
| Batch 64 × 1024 | 31.50 | 50.865 [49.464–68.565] | 0.807 | 0.735 | — | 0.658 |
| 16 × 15 × 32 | 14.46 | 28.018 [27.784–28.850] | 0.418 | 0.658 | — | 0.316 |
| 32 × 64 × 128 | 93.12 | 438.615 [349.802–484.229] | 0.603 | 1.187 | — | 0.986 |
