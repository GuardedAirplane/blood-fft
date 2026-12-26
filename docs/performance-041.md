# Blood FFT v0.4.1 performance

The comparison panels below predate automatic host scheduling and the move to Blood 0.0.23. See [processor-specific measurements](roofline.md) for the newer power-of-two experiments.

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **53% / 47%** on the Intel Core Ultra 9 275HX and **48% / 44%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.70× / 0.60× the time on Intel and 0.34× / 0.45× the time on Apple. On Intel, 238 f32 lengths still took over 3% longer than RealFFT. See the [oneMKL and RealFFT investigation](fft-costs.md), [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. The opening and closing passes [skip unused halves of the line](#skipping-padding-in-chirp-convolutions) when the input and output extents allow it. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. For a small prime or a prime with a suitable period, the [opening pass](../fft/real/factor.blood) runs four columns together. The planner [compares packet counts and column occupancy](fft-costs.md#count-the-packets-in-later-stages) before choosing the layout. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
- [Folded real rows](#folded-real-rows) keep one copy of each conjugate pair through the transform. This reduces the work on many smooth lengths that cannot use complete groups of four complex samples. The [paired opening](fft-costs.md#keep-only-the-independent-frequencies) extends the idea to lengths with one additional prime from 11 through 31.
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
| v0.4.0 | 32 | 0.819 [0.818–0.826] | 31 | 0.898 [0.895–0.897] | 28 |
| RealFFT | 27 | 0.660 [0.648–0.673] | 27 | 0.631 [0.598–0.636] | 27 |
| PFFFT | 19 | 0.942 [0.942–0.961] | 13 | 0.934 [0.930–0.935] | 12 |
| FFTW ESTIMATE | 32 | 0.471 [0.468–0.472] | 32 | 0.686 [0.678–0.694] | 31 |
| FFTW MEASURE | 7 | 0.723 [0.722–0.723] | 7 | 0.884 [0.844–0.884] | 7 |
| oneMKL | 32 | 1.028 [0.979–1.050] | 16 | 0.863 [0.848–0.871] | 28 |
| AOCL-FFTZ | 32 | 0.838 [0.825–0.846] | 26 | 0.689 [0.664–0.691] | 31 |
| PocketFFT | 32 | 0.302 [0.301–0.302] | 32 | 0.319 [0.319–0.323] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.766 [0.766–0.768] | 9 | 0.853 [0.727–0.902] | 10 |
| FFTW ESTIMATE | 11 | 0.639 [0.469–0.662] | 11 | 0.601 [0.522–0.701] | 10 |
| FFTW MEASURE | 3 | 0.661 [0.547–0.695] | 3 | 0.762 [0.713–0.762] | 3 |
| oneMKL | 11 | 2.178 [2.051–2.334] | 1 | 2.099 [2.082–2.106] | 1 |
| PocketFFT | 8 | 0.608 [0.567–0.756] | 8 | 0.406 [0.383–0.674] | 7 |

Timings can vary substantially across processes. On the [folded revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a), oneMKL took 154–11,421 µs for the f32 512 × 512 pair in three processes. The ratio for that grid changed from 0.186× to 5.176× when we repeated the comparison with the same binaries in 11 new processes. Across all 11 shapes, the longer run gave 2.240× and 2.414× in f32 and f64. That repeat used the same Focus settings and isolated processes for Blood, oneMKL and the Rust probe. The tables here use the current build and three processes per library.

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.913 [0.904–0.916] | 31 | 0.904 [0.905–0.907] | 30 |
| RealFFT | 27 | 0.438 [0.433–0.452] | 27 | 0.551 [0.545–0.555] | 27 |
| PFFFT | 19 | 1.031 [1.022–1.047] | 9 | 0.972 [0.971–0.974] | 13 |
| FFTW ESTIMATE | 32 | 0.661 [0.651–0.661] | 31 | 0.863 [0.848–0.861] | 29 |
| FFTW MEASURE | 7 | 0.861 [0.837–0.873] | 7 | 0.913 [0.903–0.927] | 7 |
| PocketFFT | 32 | 0.276 [0.272–0.276] | 32 | 0.433 [0.430–0.434] | 32 |
| CMSIS-DSP | 7 | 1.136 [1.135–1.138] | 0 | 0.448 [0.445–0.452] | 7 |
| vDSP | 17 | 0.751 [0.747–0.760] | 11 | 0.521 [0.515–0.521] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.914 [0.851–0.923] | 11 | 0.752 [0.729–0.791] | 9 |
| FFTW ESTIMATE | 11 | 0.464 [0.464–0.475] | 11 | 0.735 [0.724–0.742] | 10 |
| FFTW MEASURE | 3 | 0.775 [0.710–0.843] | 3 | 0.918 [0.895–0.918] | 3 |
| PocketFFT | 8 | 0.558 [0.530–0.567] | 8 | 0.609 [0.602–0.641] | 8 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.472 [0.470–0.472] | 2225 / 15 | 0.530 [0.530–0.533] | 2206 / 24 |
| Intel | RealFFT | 2323 / 2323 | 0.696 [0.693–0.701] | 2002 / 238 | 0.601 [0.592–0.604] | 2157 / 117 |
| Intel | oneMKL | 2323 / 2323 | 0.726 [0.723–0.729] | 1812 / 430 | 0.571 [0.569–0.573] | 2067 / 200 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.421 [0.419–0.421] | 2272 / 37 | 0.439 [0.439–0.442] | 2190 / 90 |
| Intel | PFFFT | 37 / 37 | 0.956 [0.948–0.964] | 21 / 11 | 1.003 [0.981–1.015] | 16 / 16 |
| Intel | PocketFFT | 2323 / 2323 | 0.309 [0.308–0.310] | 2190 / 103 | 0.348 [0.348–0.352] | 2142 / 156 |
| Apple | v0.4.0 | 2323 / 2323 | 0.518 [0.513–0.519] | 2269 / 9 | 0.555 [0.554–0.556] | 2265 / 9 |
| Apple | RealFFT | 2323 / 2323 | 0.340 [0.339–0.341] | 2246 / 52 | 0.450 [0.451–0.452] | 2209 / 93 |
| Apple | PFFFT | 37 / 37 | 1.037 [1.012–1.037] | 14 / 19 | 0.958 [0.955–0.968] | 20 / 8 |
| Apple | CMSIS-DSP | 8 / 8 | 1.145 [1.107–1.150] | 1 / 7 | 0.447 [0.431–0.451] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.749 [0.731–0.763] | 29 / 8 | 0.517 [0.508–0.521] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.305 [0.303–0.306] | 2259 / 46 | 0.466 [0.463–0.467] | 2040 / 252 |


One Linux process stopped partway through Broad. We discarded its partial output and repeated that seed with the same binaries and settings. Each host contributed three complete runs.

**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.411× the v0.4.0 time, 0.752× RealFFT time and 0.872× oneMKL time. Of the 238 lengths where Blood lost to RealFFT by over 3%, 168 were in this group. The same group accounted for 319 of 430 losses to oneMKL. The opening pass isolates difficult factors that previously required padding the entire row. On the 772 odd composites with such factors, Blood used 0.435× its previous time. On the 330 primes of length 37 and above, it took 0.624× RealFFT time. For the 20 powers of two it took 1.158× oneMKL time. A different mixture of lengths can change the ranking.

### Skipping padding in chirp convolutions

Bluestein’s algorithm pads the input and uses only a prefix of the convolution output. Each opening butterfly draws one element from every fourth or eighth of the line. If the input fits in the first half, the remaining butterfly inputs are known zeros. The plan skips those loads and stops clearing the buffer at the midpoint. On the reverse traversal it can also skip the upper stores if the result fits in the lower half. The two tests are independent because a rectangular DFT and its adjoint exchange the input and output lengths. Large transforms that use a second forward traversal still write the entire convolution.

The current planner selects 318 full and 340 rectangular chirps on Broad for both the f32 Avx2 and f64 Neon profiles. The [longer exact periods](fft-costs.md#use-the-exact-period-when-enough-columns-fit) changed which lengths require padding.

The following comparison at [28cfb13](https://github.com/GuardedAirplane/blood-fft/commit/28cfb136b15579955744d46ddd116be3b3a73494) uses every Broad length for which Instant chose `.Chirp` or `.HalfChirp`. The former transforms the packed pairs of an even real row and the latter takes only the independent frequencies of an odd row. Ratios compare warm time to the [direct-write revision](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f). Each entry shows the median of per-length paired medians, the range of the five seed medians and counts over 3% faster or slower.

| Host | Chirp | Lengths | f32 ratio [spread] | Faster / slower | f64 ratio [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | Full | 320 | 0.895 [0.892–0.896] | 320 / 0 | 0.893 [0.892–0.894] | 318 / 0 |
| Intel | Rectangular | 343 | 0.932 [0.931–0.932] | 324 / 0 | 0.931 [0.930–0.934] | 279 / 0 |
| Apple | Full | 320 | 0.880 [0.880–0.883] | 320 / 0 | 0.924 [0.922–0.925] | 312 / 0 |
| Apple | Rectangular | 343 | 0.900 [0.899–0.902] | 343 / 0 | 0.960 [0.953–0.960] | 261 / 0 |

Use the Focus builds and serial CPU settings. Load both revisions in one process and use the suite’s `inputs` and `measure` functions without latency or eviction samples. For each seed from 53202 through 53206, shuffle lengths and precisions together, randomize revision order per case and time clamp(131072 ÷ length, 3, 512) pairs. This is a development panel. The [unseen-length results](../BENCHMARKS.md#v041-regression-checks) use a separate sample.

### One more factor in a Rader convolution

A prime factor p can still use a cyclic convolution when p − 1 has one additional odd prime factor r between 11 and 31 after removing factors through seven. The same r-point butterfly finishes the decimation-in-frequency pass and starts the decimation-in-time pass. Neither position needs extra twiddle factors. This avoids padding the entire axis. The paired butterfly costs more per point as r grows, and a partial vector costs as much as a full one.

The default planner keeps the shorter rectangular chirp for odd real inputs in this case. For a full complex axis or the packed half of an even row, it can use the butterfly for primes through 8,192 with at least two columns (at least three above 1,024) when `(16 + r) × ceil(g / 4) ≤ 12g`, where g counts columns. This empirical estimate charges for surrounding stages and for computing all four lanes. For example, three columns can justify radix 11, while radix 23 needs more active lanes.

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
| Odd, non-smooth through 31 | 7 | 0.181 (7/0) | 0.153 (7/0) | 0.158 (7/0) | 0.165 (7/0) |
| Same outer lengths with even rows | 7 | 0.444 (7/0) | 0.380 (7/0) | 0.350 (7/0) | 0.357 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.521 (7/0) | 0.625 (7/0) | 0.511 (7/0) | 0.694 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.540 (126/0) | 0.622 (126/0) | 0.542 (126/0) | 0.712 (126/0) |
| All direct eight-lane lengths | 83 | 0.803 (83/0) | 0.917 (48/0) | 0.923 (61/0) | 0.949 (48/0) |
| 481–544 excluding 512 | 63 | 0.491 (61/0) | 0.522 (61/0) | 0.500 (61/0) | 0.598 (61/0) |
| Long batches, four workers | 14 | 0.776 (14/0) | 0.891 (14/0) | 0.948 (8/1) | 0.946 (11/1) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.537–0.542 and 0.621–0.628 on Intel and from 0.536–0.545 and 0.713–0.718 on Apple, f32 then f64. Intel f32 batch medians spanned 0.772–0.799. Parallel measurements varied more than serial measurements.

### Direct row writes and inverse input

A parallel row used to write a private tile and then schedule a copy to its destination. In the version measured here, the standard adapter gave each task an exclusive output slice when the row used at most 128 four-lane packets or 64 eight-lane packets. Each task reused a local array across its rows, up to 4 KiB in f32 or 8 KiB in f64. Larger rows and other engines kept the private tile. The [current adapter](real-plans.md#parallel-execution) supports more engines and uses up to 16 KiB in f32 or 32 KiB in f64 for local arrays.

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

We compared the column kernel at [28cfb13](https://github.com/GuardedAirplane/blood-fft/commit/28cfb136b15579955744d46ddd116be3b3a73494) to the [direct-write revision](https://github.com/GuardedAirplane/blood-fft/commit/643ee234df57f7665bb0d4ce7fc02b07bef4c22f). On binary outer axes from 32 to 1,024, groups of four or eight columns now write their final butterfly straight to the destination. This saves one write and read of the workspace per strip. On Intel the f32 kernel also carries eight columns at a time when the current row and worker tile both have room. It reuses the four-column rotations. Shorter strips, mixed axes and in-place tasks on whole planes keep the existing lane width.

Both builds used Instant. The one-worker panel includes 28 grids. The four-worker panel uses the 17 with at least 65,536 samples. The budget allows serial choices. Ratios are time at 28cfb13 divided by time at 643ee23 for warm pairs. Each cell shows the median of per-grid medians, the range of the five seed medians and counts more than 3% faster or slower. These are development measurements. Background CPU load was high on Intel, especially during the four-worker tests.

| Host | Budget | Grids | f32 ratio [spread] | Faster / slower | f64 ratio [spread] | Faster / slower |
|---|---:|---:|---:|---:|---:|---:|
| Intel | 1 | 28 | 0.880 [0.875–0.896] | 23 / 0 | 0.971 [0.964–0.977] | 12 / 3 |
| Intel | 4 | 17 | 0.877 [0.870–0.894] | 12 / 1 | 0.970 [0.959–0.998] | 8 / 2 |
| Apple | 1 | 28 | 0.960 [0.954–0.967] | 19 / 0 | 0.984 [0.972–0.989] | 8 / 1 |
| Apple | 4 | 17 | 1.006 [0.982–1.023] | 2 / 2 | 0.994 [0.965–1.004] | 3 / 3 |

Of the 17 grids with a four-worker budget on Intel, Instant chose tasks on six for f32 and 13 for f64. Those subsets took 0.887× and 0.970× the previous time, respectively. Five of six f32 grids and six of 13 f64 grids improved by more than 3%. One f32 grid and two f64 grids lost more than 3%. Apple used tasks on all 17 grids.

The largest single-worker slowdown was Intel f64 at 512 × 1,024 (1.124×). Four of the five runs exceeded 1.09×. An earlier build of the same column algorithm measured 0.948× on that grid against the same baseline. We have yet to isolate the cause of this change.

At four workers the largest Intel ratios were 1.070× for 16 × 32 × 512 in f32 and 1.041× for 8 × 256 × 64 in f64. On Apple they were 1.046× for 512 × 512 in f32 and 1.076× for 512 × 256 in f64. Each of those four-worker cases lost more than 3% in three of five seeds.

An earlier build of the same strip algorithm also showed larger four-worker losses against the same baseline. Intel f64 at 8 × 256 × 64 reached 1.375× and 384 × 512 reached 1.133×. Apple f32 at 256 × 1,024 reached 1.089×. The latter two ratios fell to 0.954× and 0.982× in the run at 28cfb13. The variation limits conclusions about individual parallel shapes.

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
| Intel | Complex | 0.94 [0.831–0.949] (5) | 0.312 [0.309–0.365] (7) | 0.67 [0.664–0.733] (4) | 0.44 [0.424–0.455] (7) |
| Intel | Real | 0.571 [0.531–0.577] (7) | 0.272 [0.258–0.287] (7) | 0.701 [0.656–0.717] (7) | 0.278 [0.275–0.298] (7) |
| Intel | DCT-I | 0.565 [0.525–0.574] (7) | 0.619 [0.587–0.632] (7) | 0.47 [0.46–0.483] (7) | 0.608 [0.588–0.615] (7) |
| Intel | DCT-II | 0.366 [0.359–0.374] (6) | 0.549 [0.533–0.587] (7) | 0.431 [0.423–0.442] (6) | 0.498 [0.471–0.506] (7) |
| Intel | DCT-III | 0.369 [0.363–0.38] (6) | 0.562 [0.538–0.577] (7) | 0.428 [0.391–0.443] (6) | 0.5 [0.48–0.504] (7) |
| Intel | DCT-IV | 0.424 [0.423–0.455] (7) | 0.438 [0.432–0.454] (7) | 0.479 [0.464–0.482] (6) | 0.525 [0.517–0.546] (7) |
| Intel | DST-I | 0.464 [0.446–0.474] (7) | 0.536 [0.526–0.538] (7) | 0.431 [0.428–0.45] (6) | 0.536 [0.484–0.577] (7) |
| Intel | DST-II | 0.366 [0.357–0.38] (7) | 0.523 [0.503–0.524] (7) | 0.427 [0.417–0.435] (7) | 0.449 [0.426–0.474] (7) |
| Intel | DST-III | 0.374 [0.363–0.383] (7) | 0.508 [0.505–0.535] (7) | 0.428 [0.384–0.446] (7) | 0.457 [0.443–0.471] (7) |
| Intel | DST-IV | 0.433 [0.415–0.443] (7) | 0.417 [0.408–0.42] (7) | 0.479 [0.471–0.49] (7) | 0.507 [0.49–0.517] (7) |
| Intel | Hartley | 0.327 [0.313–0.343] (6) | 0.411 [0.406–0.436] (7) | 0.415 [0.415–0.439] (6) | 0.41 [0.406–0.41] (7) |
| Apple | Complex | 0.904 [0.891–0.951] (5) | 0.333 [0.328–0.339] (7) | 1.002 [0.958–1.008] (3) | 0.537 [0.535–0.554] (7) |
| Apple | Real | 0.706 [0.693–0.714] (7) | 0.243 [0.203–0.247] (7) | 0.862 [0.85–0.906] (7) | 0.362 [0.357–0.371] (7) |
| Apple | DCT-I | 0.436 [0.419–0.44] (7) | 0.618 [0.594–0.619] (7) | 0.457 [0.445–0.461] (7) | 0.604 [0.595–0.624] (6) |
| Apple | DCT-II | 0.518 [0.509–0.532] (6) | 0.368 [0.362–0.372] (7) | 0.681 [0.663–0.688] (6) | 0.474 [0.469–0.492] (7) |
| Apple | DCT-III | 0.52 [0.514–0.556] (6) | 0.329 [0.293–0.37] (7) | 0.702 [0.661–0.708] (6) | 0.479 [0.468–0.487] (7) |
| Apple | DCT-IV | 0.562 [0.557–0.576] (6) | 0.537 [0.528–0.547] (7) | 0.765 [0.748–0.781] (6) | 0.617 [0.598–0.624] (7) |
| Apple | DST-I | 0.266 [0.265–0.289] (6) | 0.449 [0.446–0.466] (7) | 0.379 [0.376–0.41] (6) | 0.511 [0.501–0.526] (7) |
| Apple | DST-II | 0.53 [0.492–0.541] (6) | 0.353 [0.347–0.357] (7) | 0.725 [0.696–0.747] (6) | 0.511 [0.502–0.512] (7) |
| Apple | DST-III | 0.528 [0.521–0.53] (6) | 0.352 [0.349–0.356] (7) | 0.738 [0.727–0.745] (6) | 0.497 [0.484–0.503] (7) |
| Apple | DST-IV | 0.565 [0.564–0.57] (6) | 0.491 [0.469–0.492] (7) | 0.766 [0.764–0.779] (6) | 0.552 [0.513–0.558] (7) |
| Apple | Hartley | 0.516 [0.473–0.516] (6) | 0.334 [0.322–0.343] (7) | 0.737 [0.713–0.747] (6) | 0.447 [0.438–0.464] (7) |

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

The [Gaussian plan](special.md#error-bound) uses one FFT at all supported tolerances. It stores a short stencil per point. At 1,024 f64 complex inputs and outputs and tolerance 1e−12 on Apple, type 1 fell from 117.1 µs in the [v0.4.0 measurements](advanced-results.md#warm-specialist-plans) to **17.0 µs**. Type 2 fell from 151.0 to **14.2 µs**. Both now beat a precomputed dense complex matrix at this size. The direct reference needs 16 MiB for the matrix. The [setup measurements](../BENCHMARKS.md#footprint-and-setup) show the extra cost of storing weights at tighter tolerances. No other NUFFT or Zoom FFT library was timed.

| Transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 1e−2 | 5.8 [5.8–6.2] | 341.9 [339.5–349.0] | 8.7 [8.6–9.0] | 88.5 [85.3–92.7] |
| Type 1, 1e−12 | 10.9 [10.9–11.2] | 343.1 [341.0–345.3] | 17.0 [16.9–17.2] | 89.0 [85.0–92.2] |
| Type 2, 1e−2 | 5.6 [5.5–6.0] | 339.3 [336.4–343.8] | 7.9 [7.8–8.2] | 94.5 [84.7–113.1] |
| Type 2, 1e−12 | 11.0 [11.0–11.3] | 343.7 [340.0–345.7] | 14.2 [14.0–14.3] | 93.6 [84.7–108.1] |
| Zoom [−0.125, 0.125) | 7.0 [6.8–7.1] | 335.2 [331.7–337.7] | 9.8 [9.8–10.2] | 89.1 [88.2–95.3] |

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
| 32 | 3.98 | 0.029 [0.029–0.029] | 0.986 | 0.602 | 0.644 | 0.546 | — | 0.776 | 0.506 | 0.129 |
| 96 | 5.15 | 0.083 [0.083–0.084] | 0.943 | 0.890 | 1.085 | 0.380 | — | 0.914 | 0.263 | 0.226 |
| 256 | 4.73 | 0.184 [0.183–0.185] | 0.831 | 0.741 | 1.070 | 0.490 | — | 1.230 | 1.068 | 0.245 |
| 441 | 7.92 | 0.383 [0.380–0.397] | 0.397 | 0.398 | — | 0.235 | — | 0.352 | 0.767 | 0.246 |
| 480 | 7.85 | 0.414 [0.412–0.415] | 0.966 | 0.844 | 1.150 | 0.574 | 0.807 | 1.107 | 1.292 | 0.302 |
| 512 | 7.77 | 0.373 [0.373–0.373] | 0.838 | 0.749 | 1.060 | 0.490 | — | 1.320 | 1.096 | 0.276 |
| 960 | 9.39 | 0.723 [0.721–0.725] | 0.793 | 0.644 | 0.992 | 0.436 | — | 0.899 | 0.847 | 0.286 |
| 997 | 23.87 | 4.538 [4.532–4.724] | 0.964 | 0.631 | — | 0.127 | 0.146 | 0.790 | 0.534 | 0.227 |
| 1024 | 11.44 | 0.733 [0.732–0.735] | 0.759 | 0.694 | 1.015 | 0.468 | 0.691 | 1.273 | 0.974 | 0.289 |
| 1152 | 9.77 | 0.888 [0.888–0.894] | 0.807 | 0.724 | 0.989 | 0.597 | — | 0.934 | 0.855 | 0.286 |
| 1536 | 12.97 | 1.159 [1.159–1.164] | 0.783 | 0.676 | 0.968 | 0.429 | — | 0.943 | 0.785 | 0.296 |
| 1920 | 15.57 | 1.548 [1.524–1.548] | 0.808 | 0.660 | 0.942 | 0.456 | — | 0.939 | 0.855 | 0.315 |
| 2048 | 17.30 | 1.544 [1.542–1.589] | 0.769 | 0.638 | 0.941 | 0.469 | — | 1.265 | 0.887 | 0.308 |
| 3528 | 27.54 | 3.775 [3.744–3.848] | 1.001 | 0.813 | — | 0.475 | — | 1.164 | 0.900 | 0.348 |
| 4093 | 67.48 | 21.803 [21.571–21.992] | 0.945 | 0.372 | — | 0.147 | — | 0.712 | 0.441 | 0.131 |
| 4096 | 28.97 | 3.284 [3.275–3.301] | 0.745 | 0.649 | 0.879 | 0.474 | 0.711 | 1.106 | 0.855 | 0.313 |
| 8192 | 51.90 | 7.224 [7.032–7.322] | 0.776 | 0.640 | 0.461 | 0.455 | — | 1.070 | 0.834 | 0.238 |
| 11025 | 56.69 | 14.273 [14.251–14.359] | 0.389 | 0.354 | — | 0.216 | — | 0.299 | 0.709 | 0.301 |
| 44100 | 116.05 | 68.206 [68.187–68.748] | 0.915 | 0.640 | — | 0.553 | — | 0.938 | 0.874 | 0.301 |
| 48000 | 281.71 | 54.020 [53.067–54.339] | 0.839 | 0.621 | 0.473 | 0.461 | — | 0.850 | 0.709 | 0.300 |
| 65536 | 214.66 | 90.828 [90.323–93.064] | 0.997 | 0.802 | 0.483 | 0.529 | 0.754 | 1.271 | 0.841 | 0.317 |
| 65537 | 708.41 | 327.072 [326.934–335.065] | 0.971 | 0.584 | — | 0.149 | — | 0.183 | 0.265 | 0.174 |
| 262144 | 847.97 | 469.545 [459.758–538.759] | 0.989 | 0.801 | 0.509 | 0.550 | — | 1.186 | 0.754 | 0.357 |
| 1048576 | 3831.95 | 2712.530 [2627.504–2760.019] | 0.907 | 0.787 | 0.457 | 0.526 | — | 0.987 | 0.772 | 0.352 |
| 17 × 31 | 7.51 | 2.473 [2.463–2.491] | 0.270 | — | — | 0.921 | — | 0.660 | 0.339 | 0.786 |
| 256 × 256 | 18.53 | 92.554 [91.573–92.865] | 0.508 | — | — | 0.563 | 0.743 | 1.092 | 0.799 | 0.765 |
| 512 × 512 | 41.17 | 453.205 [452.957–458.100] | 0.584 | — | — | 0.592 | — | 1.096 | 0.753 | 0.655 |
| Batch 8 × 480 | 8.27 | 3.335 [3.329–3.341] | 0.959 | 0.795 | 1.114 | 0.466 | 0.723 | 1.100 | 1.314 | 0.857 |
| Batch 16 × 997 | 24.54 | 76.316 [74.589–77.707] | 0.980 | 0.659 | — | 0.134 | — | 0.834 | 0.560 | 0.496 |
| Batch 64 × 1024 | 13.20 | 48.075 [48.014–48.199] | 0.766 | 0.673 | 0.927 | 0.429 | — | 1.149 | 0.849 | 0.393 |
| 16 × 15 × 32 | 12.59 | 16.986 [16.825–17.206] | 0.292 | — | — | 0.989 | — | 1.282 | 1.957 | 0.841 |
| 32 × 64 × 128 | 35.51 | 492.396 [475.612–503.980] | 0.398 | — | — | 0.673 | — | 1.434 | 1.164 | 0.838 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.27 | 0.036 [0.036–0.036] | 0.986 | 0.699 | 0.682 | 0.772 | — | 0.859 | 0.670 | 0.163 |
| 96 | 6.68 | 0.101 [0.100–0.111] | 0.905 | 0.705 | 0.924 | 0.529 | — | 0.868 | 0.304 | 0.250 |
| 256 | 5.82 | 0.249 [0.249–0.253] | 0.881 | 0.751 | 1.109 | 0.606 | — | 0.998 | 0.964 | 0.284 |
| 441 | 7.58 | 0.521 [0.520–0.541] | 0.376 | 0.396 | — | 0.315 | — | 0.464 | 0.803 | 0.278 |
| 480 | 8.23 | 0.510 [0.508–0.524] | 0.907 | 0.643 | 1.130 | 0.720 | 0.941 | 0.849 | 0.996 | 0.342 |
| 512 | 6.61 | 0.503 [0.503–0.504] | 0.898 | 0.715 | 1.083 | 0.699 | — | 0.998 | 0.922 | 0.309 |
| 960 | 7.11 | 1.059 [1.056–1.071] | 0.893 | 0.623 | 1.151 | 0.617 | — | 0.762 | 0.651 | 0.363 |
| 997 | 23.96 | 5.378 [5.207–5.457] | 0.906 | 0.400 | — | 0.144 | 0.161 | 0.449 | 0.392 | 0.206 |
| 1024 | 8.76 | 1.058 [1.057–1.070] | 0.881 | 0.619 | 1.093 | 0.738 | 0.890 | 1.011 | 0.765 | 0.327 |
| 1152 | 10.02 | 1.270 [1.270–1.279] | 0.899 | 0.629 | 1.032 | 0.705 | — | 0.757 | 0.632 | 0.327 |
| 1536 | 11.67 | 1.701 [1.698–1.704] | 0.892 | 0.598 | 0.934 | 0.816 | — | 0.757 | 0.619 | 0.321 |
| 1920 | 13.17 | 2.268 [2.249–2.317] | 0.896 | 0.631 | 0.950 | 0.675 | — | 0.784 | 0.748 | 0.356 |
| 2048 | 10.40 | 2.250 [2.243–2.301] | 0.889 | 0.607 | 0.847 | 0.735 | — | 0.962 | 0.751 | 0.318 |
| 3528 | 26.32 | 6.140 [6.048–6.269] | 1.009 | 0.816 | — | 0.853 | — | 0.957 | 0.870 | 0.354 |
| 4093 | 75.36 | 31.634 [31.628–31.891] | 1.033 | 0.361 | — | 0.183 | — | 0.575 | 0.368 | 0.201 |
| 4096 | 17.97 | 5.405 [5.242–5.641] | 0.939 | 0.667 | 0.505 | 0.803 | 0.884 | 0.945 | 0.648 | 0.267 |
| 8192 | 30.57 | 12.421 [12.410–12.556] | 0.976 | 0.699 | 0.455 | 0.559 | — | 0.922 | 0.607 | 0.252 |
| 11025 | 58.73 | 21.641 [21.550–22.042] | 0.353 | 0.311 | — | 0.310 | — | 0.418 | 0.639 | 0.273 |
| 44100 | 127.49 | 101.188 [100.669–101.284] | 0.818 | 0.717 | — | 0.711 | — | 0.846 | 0.785 | 0.278 |
| 48000 | 207.91 | 102.079 [101.637–105.169] | 1.015 | 0.664 | 0.540 | 0.677 | — | 0.821 | 0.834 | 0.358 |
| 65536 | 232.59 | 135.093 [132.413–150.277] | 0.985 | 0.644 | 0.412 | 0.526 | 0.803 | 0.918 | 0.589 | 0.285 |
| 65537 | 823.98 | 465.096 [445.181–480.663] | 1.003 | 0.380 | — | 0.126 | — | 0.115 | 0.186 | 0.125 |
| 262144 | 879.15 | 838.970 [832.050–849.091] | 0.997 | 0.702 | 0.400 | 0.505 | — | 0.876 | 0.561 | 0.293 |
| 1048576 | 3770.77 | 5575.417 [5307.097–5677.717] | 0.955 | 0.696 | 0.492 | 0.496 | — | 0.878 | 0.725 | 0.373 |
| 17 × 31 | 7.76 | 2.507 [2.501–2.746] | 0.230 | — | — | 0.656 | — | 0.587 | 0.276 | 0.510 |
| 256 × 256 | 32.00 | 146.530 [144.482–147.342] | 0.654 | — | — | 0.696 | 0.912 | 0.926 | 0.815 | 0.754 |
| 512 × 512 | 61.43 | 833.098 [769.513–845.666] | 0.691 | — | — | 0.819 | — | 1.015 | 0.709 | 0.652 |
| Batch 8 × 480 | 9.23 | 4.145 [4.134–4.146] | 0.906 | 0.594 | 1.027 | 0.705 | 0.846 | 0.849 | 0.856 | 0.728 |
| Batch 16 × 997 | 26.64 | 92.072 [91.199–96.285] | 0.925 | 0.430 | — | 0.154 | — | 0.497 | 0.421 | 0.302 |
| Batch 64 × 1024 | 10.52 | 70.681 [70.287–71.878] | 0.891 | 0.620 | 0.948 | 0.697 | — | 0.924 | 0.656 | 0.353 |
| 16 × 15 × 32 | 14.71 | 23.677 [23.568–24.533] | 0.368 | — | — | 1.483 | — | 1.202 | 1.619 | 0.731 |
| 32 × 64 × 128 | 59.93 | 836.973 [762.719–873.109] | 0.476 | — | — | 0.965 | — | 1.094 | 0.795 | 0.884 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 220.89 | 90.712 [89.999–91.191] | 1.008 | 0.547 | 0.661 | 1.824 | — |
| 262144 | 907.22 | 465.523 [461.834–471.353] | 0.986 | 0.639 | — | 2.735 | — |
| 1048576 | 6327.29 | 2637.073 [2616.928–2887.302] | 0.912 | 0.718 | — | 3.132 | — |
| 17 × 31 | 9.03 | 2.469 [2.467–2.485] | 0.268 | 0.163 | — | 0.541 | 0.124 |
| 256 × 256 | 20.22 | 92.204 [91.502–92.477] | 0.503 | 0.662 | 0.962 | 1.954 | 0.688 |
| 512 × 512 | 266.74 | 334.293 [329.776–434.191] | 0.488 | 0.833 | — | 2.357 | 0.822 |
| Batch 8 × 480 | 7.22 | 3.343 [3.333–3.343] | 0.965 | 0.143 | 0.166 | 1.670 | 0.847 |
| Batch 16 × 997 | 50.55 | 54.130 [44.959–60.114] | 1.121 | 0.341 | — | 2.178 | 0.361 |
| Batch 64 × 1024 | 11.43 | 48.020 [47.997–48.072] | 0.766 | 0.791 | — | 3.892 | 0.555 |
| 16 × 15 × 32 | 15.01 | 16.948 [16.851–16.950] | 0.295 | 0.588 | — | 2.174 | 0.291 |
| 32 × 64 × 128 | 205.29 | 351.695 [233.673–358.716] | 0.354 | 0.728 | — | 3.391 | 0.661 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 235.66 | 134.385 [133.286–142.790] | 1.018 | 0.515 | 0.762 | 1.564 | — |
| 262144 | 952.84 | 840.306 [828.679–840.817] | 0.990 | 0.601 | — | 2.692 | — |
| 1048576 | 9949.47 | 5221.505 [5119.082–5383.193] | 0.916 | 0.752 | — | 2.114 | — |
| 17 × 31 | 8.05 | 2.516 [2.508–2.531] | 0.229 | 0.170 | — | 0.634 | 0.126 |
| 256 × 256 | 41.10 | 145.937 [145.260–146.361] | 0.657 | 0.701 | 0.811 | 2.308 | 1.002 |
| 512 × 512 | 704.54 | 589.031 [327.111–650.839] | 0.714 | 0.647 | — | 1.362 | 0.431 |
| Batch 8 × 480 | 8.56 | 4.123 [4.121–4.140] | 0.898 | 0.198 | 0.285 | 1.661 | 0.708 |
| Batch 16 × 997 | 43.36 | 55.154 [48.486–66.641] | 0.853 | 0.277 | — | 1.127 | 0.187 |
| Batch 64 × 1024 | 9.83 | 70.893 [70.185–73.573] | 0.896 | 1.091 | — | 3.228 | 0.382 |
| 16 × 15 × 32 | 37.09 | 23.659 [23.593–23.816] | 0.368 | 0.525 | — | 2.099 | 0.367 |
| 32 × 64 × 128 | 402.30 | 546.011 [524.062–566.987] | 0.505 | 0.976 | — | 2.776 | 0.852 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.62 | 0.030 [0.029–0.030] | 1.017 | 0.801 | 0.655 | 0.707 | — | 0.097 | 1.052 | 0.666 |
| 96 | 5.75 | 0.090 [0.089–0.090] | 0.901 | 0.476 | 0.941 | 0.452 | — | 0.179 | — | 0.647 |
| 256 | 4.00 | 0.197 [0.196–0.198] | 0.881 | 0.573 | 0.987 | 0.520 | — | 0.218 | 1.136 | 1.018 |
| 441 | 8.71 | 0.488 [0.483–0.490] | 0.438 | 0.139 | — | 0.408 | — | 0.195 | — | — |
| 480 | 5.58 | 0.426 [0.425–0.428] | 0.938 | 0.433 | 1.081 | 0.703 | 0.946 | 0.261 | — | 0.712 |
| 512 | 6.46 | 0.418 [0.413–0.418] | 0.908 | 0.546 | 1.047 | 0.634 | — | 0.246 | 1.219 | 1.037 |
| 960 | 6.38 | 0.872 [0.871–0.875] | 0.913 | 0.423 | 1.118 | 0.596 | — | 0.274 | — | 0.592 |
| 997 | 20.17 | 4.705 [4.632–4.808] | 0.933 | 0.361 | — | 0.159 | 0.182 | 0.180 | — | — |
| 1024 | 8.79 | 0.870 [0.863–0.874] | 0.901 | 0.538 | 1.099 | 0.687 | 0.860 | 0.267 | 1.179 | 0.666 |
| 1152 | 6.96 | 1.072 [1.059–1.073] | 0.935 | 0.354 | 1.088 | 0.704 | — | 0.266 | — | — |
| 1536 | 12.33 | 1.419 [1.388–1.423] | 0.924 | 0.545 | 1.102 | 0.788 | — | 0.272 | — | 0.750 |
| 1920 | 12.75 | 1.865 [1.864–1.871] | 0.917 | 0.362 | 1.101 | 0.707 | — | 0.284 | — | 0.751 |
| 2048 | 11.62 | 1.876 [1.862–1.894] | 0.914 | 0.529 | 1.071 | 0.749 | — | 0.278 | 1.191 | 0.840 |
| 3528 | 26.38 | 4.265 [4.261–4.309] | 0.976 | 0.333 | — | 0.706 | — | 0.218 | — | — |
| 4093 | 58.42 | 21.340 [21.031–21.592] | 0.905 | 0.324 | — | 0.179 | — | 0.181 | — | — |
| 4096 | 17.29 | 4.007 [3.948–4.041] | 0.926 | 0.508 | 1.031 | 0.730 | 0.861 | 0.291 | 1.109 | 0.979 |
| 8192 | 26.58 | 8.764 [8.519–9.577] | 0.854 | 0.519 | 0.950 | 0.740 | — | 0.285 | — | 1.102 |
| 11025 | 45.12 | 16.529 [16.450–16.604] | 0.397 | 0.200 | — | 0.320 | — | 0.247 | — | — |
| 44100 | 95.33 | 78.857 [78.743–81.129] | 0.876 | 0.254 | — | 0.701 | — | 0.244 | — | — |
| 48000 | 152.42 | 74.974 [74.103–75.863] | 0.966 | 0.244 | 0.805 | 0.604 | — | 0.323 | — | — |
| 65536 | 164.54 | 93.271 [93.247–93.286] | 0.968 | 0.553 | 0.608 | 0.490 | 0.734 | 0.278 | — | 1.258 |
| 65537 | 506.79 | 309.192 [306.967–312.592] | 0.974 | 0.196 | — | 0.143 | — | 0.118 | — | — |
| 262144 | 691.08 | 440.177 [438.938–453.354] | 0.963 | 0.603 | 0.653 | 0.386 | — | 0.289 | — | 1.249 |
| 1048576 | 2645.46 | 2194.875 [2177.812–2245.834] | 0.988 | 0.649 | 0.780 | 0.431 | — | 0.299 | — | 1.218 |
| 17 × 31 | 7.21 | 2.325 [2.280–2.427] | 0.213 | — | — | 0.548 | — | 0.588 | — | — |
| 256 × 256 | 8.42 | 102.576 [102.279–102.870] | 0.509 | — | — | 0.577 | 0.865 | 0.656 | — | — |
| 512 × 512 | 25.79 | 467.646 [465.781–471.604] | 0.586 | — | — | 0.706 | — | 0.655 | — | — |
| Batch 8 × 480 | 6.58 | 3.443 [3.376–3.593] | 0.930 | 0.438 | 1.059 | 0.732 | 0.888 | 0.586 | — | 0.618 |
| Batch 16 × 997 | 22.04 | 75.306 [74.622–76.016] | 0.935 | 0.365 | — | 0.156 | — | 0.449 | — | — |
| Batch 64 × 1024 | 8.25 | 56.987 [56.302–57.292] | 0.906 | 0.526 | 0.982 | 0.693 | — | 0.576 | 1.110 | 0.602 |
| 16 × 15 × 32 | 11.21 | 18.627 [18.509–18.751] | 0.296 | — | — | 1.877 | — | 0.570 | — | — |
| 32 × 64 × 128 | 22.58 | 573.615 [573.542–576.750] | 0.431 | — | — | 0.920 | — | 0.694 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.46 | 0.036 [0.035–0.036] | 1.033 | 0.734 | 0.601 | 0.979 | — | 0.115 | 0.407 | 0.521 |
| 96 | 6.33 | 0.131 [0.130–0.132] | 0.918 | 0.553 | 0.873 | 0.978 | — | 0.256 | — | 0.512 |
| 256 | 9.21 | 0.350 [0.345–0.350] | 0.974 | 0.674 | 1.054 | 0.976 | — | 0.371 | 0.484 | 0.722 |
| 441 | 8.42 | 0.859 [0.848–0.860] | 0.443 | 0.205 | — | 0.693 | — | 0.330 | — | — |
| 480 | 4.58 | 0.697 [0.687–0.700] | 0.905 | 0.539 | 0.994 | 0.826 | 0.934 | 0.402 | — | 0.496 |
| 512 | 7.83 | 0.686 [0.678–0.687] | 0.903 | 0.621 | 0.972 | 0.869 | — | 0.382 | 0.439 | 0.686 |
| 960 | 6.17 | 1.566 [1.548–1.578] | 0.941 | 0.560 | 1.089 | 0.939 | — | 0.473 | — | 0.523 |
| 997 | 23.75 | 7.488 [7.328–7.492] | 0.903 | 0.303 | — | 0.242 | 0.281 | 0.238 | — | — |
| 1024 | 7.92 | 1.571 [1.544–1.571] | 0.934 | 0.650 | 1.088 | 0.909 | 0.968 | 0.450 | 0.463 | 0.708 |
| 1152 | 14.62 | 1.773 [1.754–1.779] | 0.898 | 0.418 | 0.996 | 0.824 | — | 0.428 | — | — |
| 1536 | 13.04 | 2.361 [2.344–2.367] | 0.896 | 0.620 | 1.011 | 0.895 | — | 0.441 | — | 0.444 |
| 1920 | 12.12 | 3.164 [3.124–3.210] | 0.899 | 0.433 | 1.002 | 0.832 | — | 0.465 | — | 0.473 |
| 2048 | 8.38 | 3.127 [3.106–3.158] | 0.888 | 0.545 | 0.914 | 0.859 | — | 0.444 | 0.433 | 0.682 |
| 3528 | 26.92 | 8.610 [8.518–8.666] | 0.998 | 0.518 | — | 1.002 | — | 0.411 | — | — |
| 4093 | 63.29 | 38.805 [38.624–38.967] | 0.957 | 0.318 | — | 0.308 | — | 0.233 | — | — |
| 4096 | 14.58 | 7.524 [7.511–7.542] | 0.897 | 0.634 | 1.051 | 0.882 | 0.913 | 0.501 | 0.448 | 0.738 |
| 8192 | 23.79 | 16.745 [16.736–16.791] | 0.926 | 0.615 | 0.878 | 0.867 | — | 0.422 | — | 0.788 |
| 11025 | 42.92 | 31.865 [31.631–32.305] | 0.382 | 0.262 | — | 0.606 | — | 0.384 | — | — |
| 44100 | 100.33 | 152.775 [152.538–155.098] | 0.883 | 0.395 | — | 0.951 | — | 0.363 | — | — |
| 48000 | 147.50 | 137.431 [135.563–138.939] | 0.982 | 0.322 | 0.841 | 0.780 | — | 0.487 | — | — |
| 65536 | 171.04 | 183.839 [183.552–184.302] | 0.972 | 0.649 | 0.488 | 0.581 | 0.880 | 0.422 | — | 0.488 |
| 65537 | 577.08 | 547.689 [545.958–551.022] | 0.971 | 0.248 | — | 0.153 | — | 0.190 | — | — |
| 262144 | 667.42 | 848.281 [847.521–858.219] | 0.977 | 0.679 | 0.654 | 0.499 | — | 0.438 | — | 0.463 |
| 1048576 | 2642.79 | 4246.188 [4208.104–4278.604] | 1.001 | 0.680 | 0.726 | 0.475 | — | 0.465 | — | 0.506 |
| 17 × 31 | 5.12 | 2.873 [2.715–2.913] | 0.222 | — | — | 0.542 | — | 0.469 | — | — |
| 256 × 256 | 11.00 | 177.849 [177.573–178.456] | 0.669 | — | — | 0.874 | 0.998 | 0.749 | — | — |
| 512 × 512 | 26.75 | 819.656 [816.417–832.927] | 0.736 | — | — | 0.892 | — | 0.755 | — | — |
| Batch 8 × 480 | 5.67 | 5.664 [5.590–5.669] | 0.912 | 0.551 | 0.971 | 0.845 | 0.899 | 0.624 | — | 0.501 |
| Batch 16 × 997 | 20.71 | 117.369 [116.867–117.412] | 0.894 | 0.296 | — | 0.244 | — | 0.347 | — | — |
| Batch 64 × 1024 | 11.00 | 103.146 [103.122–103.826] | 0.928 | 0.626 | 0.982 | 0.868 | — | 0.663 | 0.456 | 0.712 |
| 16 × 15 × 32 | 9.54 | 28.768 [28.370–28.778] | 0.435 | — | — | 1.997 | — | 0.562 | — | — |
| 32 × 64 × 128 | 30.50 | 939.240 [935.760–964.719] | 0.598 | — | — | 1.247 | — | 0.765 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 169.33 | 85.786 [85.164–87.169] | 0.982 | 0.463 | 0.775 | — |
| 262144 | 684.38 | 321.438 [317.458–325.010] | 0.974 | 0.464 | — | — |
| 1048576 | 2915.71 | 1539.542 [1474.250–1541.250] | 0.992 | 0.580 | — | — |
| 17 × 31 | 7.58 | 2.335 [2.332–2.364] | 0.216 | 0.113 | — | 0.085 |
| 256 × 256 | 22.00 | 75.771 [70.552–84.841] | 0.575 | 0.699 | 0.836 | 0.672 |
| 512 × 512 | 47.21 | 195.802 [193.688–202.365] | 0.430 | 0.815 | — | 0.707 |
| Batch 8 × 480 | 6.67 | 3.388 [3.379–3.400] | 0.934 | 0.118 | 0.170 | 0.577 |
| Batch 16 × 997 | 36.46 | 37.936 [37.406–45.724] | 0.973 | 0.245 | — | 0.227 |
| Batch 64 × 1024 | 18.92 | 32.310 [30.318–33.068] | 0.914 | 0.597 | — | 0.539 |
| 16 × 15 × 32 | 16.54 | 18.451 [18.384–18.702] | 0.282 | 0.444 | — | 0.227 |
| 32 × 64 × 128 | 42.17 | 219.229 [215.198–242.844] | 0.371 | 0.894 | — | 0.649 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 167.33 | 148.823 [148.315–150.198] | 1.030 | 0.735 | 0.943 | — |
| 262144 | 676.96 | 574.198 [560.354–579.760] | 1.016 | 0.819 | — | — |
| 1048576 | 2971.58 | 2971.416 [2968.916–2976.938] | 0.916 | 0.721 | — | — |
| 17 × 31 | 7.96 | 2.759 [2.746–2.764] | 0.214 | 0.125 | — | 0.063 |
| 256 × 256 | 34.75 | 99.669 [97.878–100.891] | 0.561 | 0.899 | 0.918 | 0.710 |
| 512 × 512 | 91.21 | 303.844 [293.542–340.198] | 0.552 | 0.914 | — | 0.759 |
| Batch 8 × 480 | 8.67 | 5.601 [5.566–5.652] | 0.905 | 0.186 | 0.261 | 0.627 |
| Batch 16 × 997 | 37.75 | 49.956 [48.787–51.633] | 0.976 | 0.311 | — | 0.245 |
| Batch 64 × 1024 | 30.29 | 45.550 [45.115–50.953] | 0.752 | 0.742 | — | 0.591 |
| 16 × 15 × 32 | 10.54 | 28.425 [28.394–28.615] | 0.428 | 0.657 | — | 0.323 |
| 32 × 64 × 128 | 79.96 | 342.125 [334.531–362.677] | 0.506 | 1.173 | — | 0.703 |
