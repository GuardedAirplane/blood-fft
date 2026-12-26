# Blood FFT v0.4.1 performance

Across [2,323 lengths](#broad-one-dimensional-panel), the median reduction in warm time from v0.4.0 to v0.4.1 was **52% / 47%** on the Intel Core Ultra 9 275HX and **48% / 44%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.71× / 0.60× the time on Intel and 0.34× / 0.45× the time on Apple. On Intel, 255 f32 lengths still took over 3% longer than RealFFT. See the [oneMKL and RealFFT investigation](fft-costs.md), [shape breakdown](#cpu-results-by-shape), [GPU timings](#gpu-batches) and [nonuniform results](#nonuniform-transforms).

The [planner](real-plans.md) selects paths using factorization, working-set size, layout, worker budget and CPU capabilities.

- Real prime rows of length 37 and above use a Rader convolution. If the period is smooth and divisible by 32 the transform needs no padding. Otherwise the plan chooses a width compatible with the vector kernel that covers all lags.
- Bluestein convolution now uses the number of lags actually required by the real transform. A shorter mixed-radix convolution fits many lengths between powers of two. The opening and closing passes [skip unused halves of the line](#skipping-padding-in-chirp-convolutions) when the input and output extents allow it. For small working sets, the second FFT takes the product directly from the packet workspace. A shared permutation writes either real samples or complex convolution results.
- Short odd axes use paired samples and a shared sine and cosine table. For longer composites the planner strips factors through seven first and handles further factors through 31 with paired stages. For a small prime or a prime with a suitable period, the [opening pass](../fft/real/factor.blood) runs four columns together. The Rader convolution keeps the response in the order produced by decimation in frequency. Decimation in time then consumes the product without a separate permutation.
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
| v0.4.0 | 32 | 0.815 [0.810–0.827] | 27 | 0.901 [0.889–0.904] | 30 |
| RealFFT | 27 | 0.680 [0.660–0.683] | 27 | 0.634 [0.622–0.645] | 27 |
| PFFFT | 19 | 0.934 [0.898–0.937] | 13 | 0.931 [0.916–0.942] | 13 |
| FFTW ESTIMATE | 32 | 0.480 [0.477–0.484] | 32 | 0.680 [0.660–0.695] | 30 |
| FFTW MEASURE | 7 | 0.691 [0.687–0.717] | 7 | 0.857 [0.834–0.861] | 7 |
| oneMKL | 32 | 1.053 [1.011–1.036] | 15 | 0.879 [0.867–0.883] | 27 |
| AOCL-FFTZ | 32 | 0.826 [0.802–0.832] | 26 | 0.689 [0.680–0.722] | 31 |
| PocketFFT | 32 | 0.305 [0.299–0.310] | 32 | 0.326 [0.321–0.327] | 32 |

### Intel, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.761 [0.759–0.789] | 9 | 0.903 [0.818–0.931] | 9 |
| FFTW ESTIMATE | 11 | 0.470 [0.442–0.483] | 11 | 0.505 [0.439–0.528] | 11 |
| FFTW MEASURE | 3 | 0.561 [0.352–0.604] | 3 | 0.593 [0.573–0.593] | 3 |
| oneMKL | 11 | 1.794 [0.840–2.167] | 2 | 2.060 [1.378–2.236] | 1 |
| PocketFFT | 8 | 0.378 [0.356–0.433] | 8 | 0.355 [0.233–0.597] | 7 |

Timings can vary substantially across processes. On the [folded revision](https://github.com/GuardedAirplane/blood-fft/commit/41adcddac9b721fb42217a3d18dcf89fc16cc06a), oneMKL took 154–11,421 µs for the f32 512 × 512 pair in three processes. The ratio for that grid changed from 0.186× to 5.176× when we repeated the comparison with the same binaries in 11 new processes. Across all 11 shapes, the longer run gave 2.240× and 2.414× in f32 and f64. That repeat used the same Focus settings and isolated processes for Blood, oneMKL and the Rust probe. The tables here use the current build and three processes per library.

### Apple, one worker

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 32 | 0.910 [0.904–0.910] | 31 | 0.910 [0.908–0.914] | 30 |
| RealFFT | 27 | 0.431 [0.428–0.434] | 27 | 0.549 [0.544–0.550] | 27 |
| PFFFT | 19 | 1.044 [1.027–1.044] | 7 | 0.972 [0.969–0.975] | 13 |
| FFTW ESTIMATE | 32 | 0.658 [0.650–0.661] | 31 | 0.851 [0.844–0.858] | 30 |
| FFTW MEASURE | 7 | 0.855 [0.840–0.857] | 7 | 0.920 [0.899–0.926] | 6 |
| PocketFFT | 32 | 0.276 [0.274–0.276] | 32 | 0.427 [0.427–0.428] | 32 |
| CMSIS-DSP | 7 | 1.148 [1.129–1.148] | 0 | 0.447 [0.441–0.447] | 7 |
| vDSP | 17 | 0.851 [0.783–0.896] | 11 | 0.508 [0.512–0.519] | 17 |

### Apple, four workers

| Against | Shapes | f32 ratio [spread] | Faster | f64 ratio [spread] | Faster |
|---|---:|---:|---:|---:|---:|
| v0.4.0 | 11 | 0.914 [0.861–0.914] | 8 | 0.792 [0.792–0.918] | 8 |
| FFTW ESTIMATE | 11 | 0.529 [0.473–0.547] | 11 | 0.739 [0.700–0.762] | 10 |
| FFTW MEASURE | 3 | 0.864 [0.797–0.940] | 3 | 0.877 [0.841–0.937] | 3 |
| PocketFFT | 8 | 0.580 [0.551–0.665] | 8 | 0.641 [0.611–0.708] | 8 |

## Broad one-dimensional panel

The public Broad panel gives equal weight to 2,323 lengths. It includes **every length from 1 through 2,048**, 256 sampled larger lengths and additional anchors. This distribution emphasizes small transforms and arbitrary composite factors. Each interval is short. Reproduce with `--suite broad --workers 1 --repeats 3`. The columns count cases with ratios below 0.97 and above 1.03 respectively, excluding closer results. The precision columns can have different matched counts.

| CPU | Against | Shapes f32 / f64 | f32 [spread] | Faster / slower | f64 [spread] | Faster / slower |
|---|---|---:|---:|---:|---:|---:|
| Intel | v0.4.0 | 2323 / 2323 | 0.479 [0.477–0.483] | 2225 / 22 | 0.532 [0.533–0.533] | 2212 / 16 |
| Intel | RealFFT | 2323 / 2323 | 0.708 [0.691–0.714] | 1969 / 255 | 0.603 [0.602–0.610] | 2149 / 140 |
| Intel | oneMKL | 2323 / 2323 | 0.740 [0.736–0.746] | 1793 / 458 | 0.566 [0.558–0.572] | 2074 / 196 |
| Intel | FFTW ESTIMATE | 2323 / 2323 | 0.429 [0.428–0.431] | 2263 / 45 | 0.444 [0.441–0.445] | 2188 / 100 |
| Intel | PFFFT | 37 / 37 | 0.944 [0.938–0.951] | 20 / 12 | 0.997 [0.966–1.010] | 18 / 16 |
| Intel | PocketFFT | 2323 / 2323 | 0.314 [0.314–0.316] | 2187 / 118 | 0.353 [0.349–0.354] | 2144 / 148 |
| Apple | v0.4.0 | 2323 / 2323 | 0.523 [0.517–0.523] | 2275 / 8 | 0.560 [0.558–0.560] | 2265 / 8 |
| Apple | RealFFT | 2323 / 2323 | 0.343 [0.342–0.345] | 2241 / 59 | 0.454 [0.454–0.456] | 2210 / 94 |
| Apple | PFFFT | 37 / 37 | 1.030 [1.019–1.032] | 14 / 18 | 0.974 [0.955–0.978] | 17 / 8 |
| Apple | CMSIS-DSP | 8 / 8 | 1.161 [1.146–1.174] | 1 / 7 | 0.441 [0.427–0.454] | 8 / 0 |
| Apple | vDSP | 38 / 35 | 0.740 [0.740–0.752] | 27 / 9 | 0.508 [0.508–0.516] | 34 / 1 |
| Apple | PocketFFT | 2323 / 2323 | 0.304 [0.302–0.304] | 2253 / 48 | 0.468 [0.465–0.469] | 2036 / 261 |


**Where the time went.** On 1,006 even composite lengths with a prime factor above seven, Intel f32 took 0.426× the v0.4.0 time, 0.766× RealFFT time and 0.888× oneMKL time. The opening pass isolates difficult factors that previously required padding the entire row. On the 772 odd composites with such factors, Blood used 0.444× its previous time. On the 330 primes of length 37 and above, it took 0.619× RealFFT time. For the 20 powers of two it took 1.142× oneMKL time. A different mixture of lengths can change the ranking.

### Skipping padding in chirp convolutions

Bluestein’s algorithm pads the input and uses only a prefix of the convolution output. Each opening butterfly draws one element from every fourth or eighth of the line. If the input fits in the first half, the remaining butterfly inputs are known zeros. The plan skips those loads and stops clearing the buffer at the midpoint. On the reverse traversal it can also skip the upper stores if the result fits in the lower half. The two tests are independent because a rectangular DFT and its adjoint exchange the input and output lengths. Large transforms that use a second forward traversal still write the entire convolution.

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
| Odd, non-smooth through 31 | 7 | 0.171 (7/0) | 0.152 (7/0) | 0.162 (7/0) | 0.171 (7/0) |
| Same outer lengths with even rows | 7 | 0.441 (7/0) | 0.385 (7/0) | 0.352 (7/0) | 0.344 (7/0) |
| Binary outer lengths, 16–1,024 | 7 | 0.512 (7/0) | 0.625 (7/0) | 0.520 (7/0) | 0.692 (7/0) |
| Other smooth outer lengths, 12–1,024 | 126 | 0.534 (126/0) | 0.627 (126/0) | 0.546 (126/0) | 0.713 (126/0) |
| All direct eight-lane lengths | 83 | 0.797 (83/0) | 0.920 (48/3) | 0.921 (64/0) | 0.936 (52/0) |
| 481–544 excluding 512 | 63 | 0.495 (61/0) | 0.530 (61/1) | 0.500 (61/0) | 0.600 (61/0) |
| Long batches, four workers | 14 | 0.793 (14/0) | 0.900 (12/1) | 0.944 (8/3) | 0.963 (7/2) |

For each odd outer length n use 16 + 2(n mod 4) real samples per row. The smooth grids have 64 samples per row. Their 33 bins include a short final strip. The direct eight-lane lengths are the multiples of 64 in [256, 65536) with only factors 2, 3 and 5. Only the Intel f32 column uses eight lanes. The same engine runs inside eligible padded convolutions, so neighboring lengths can benefit too. Batches use 8, 16, 32, 64 or 128 rows at lengths 1,024, 1,440, 2,048, 3,072 and 4,096, keeping products of at least 65,536.

Use the same two planner probes with the suite's `inputs` and `measure` functions, five shuffled processes with seeds 78411–78415, no eviction or latency samples, and clamp(262144 ÷ real points, 2, 4096) calls. Use one worker except on batches. Both revisions shared a process, Intel affinity was 4–7 throughout and Apple used default scheduling. For the 126 mixed grids the five process medians ranged from 0.534–0.542 and 0.619–0.639 on Intel and from 0.532–0.548 and 0.705–0.714 on Apple, f32 then f64. Intel f32 batch medians spanned 0.774–0.802. Parallel measurements varied more than serial measurements.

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
| Intel | Complex | 0.854 [0.83–0.894] (5) | 0.311 [0.309–0.317] (7) | 0.688 [0.663–0.776] (4) | 0.443 [0.433–0.494] (7) |
| Intel | Real | 0.558 [0.524–0.558] (7) | 0.268 [0.25–0.301] (7) | 0.702 [0.654–0.73] (7) | 0.288 [0.281–0.296] (7) |
| Intel | DCT-I | 0.599 [0.566–0.609] (7) | 0.629 [0.62–0.647] (7) | 0.486 [0.477–0.498] (7) | 0.599 [0.588–0.646] (7) |
| Intel | DCT-II | 0.39 [0.349–0.39] (6) | 0.556 [0.528–0.628] (7) | 0.426 [0.38–0.467] (7) | 0.508 [0.494–0.541] (7) |
| Intel | DCT-III | 0.362 [0.351–0.371] (6) | 0.546 [0.521–0.559] (7) | 0.436 [0.391–0.452] (6) | 0.515 [0.494–0.53] (7) |
| Intel | DCT-IV | 0.42 [0.417–0.432] (7) | 0.448 [0.431–0.448] (7) | 0.48 [0.456–0.497] (6) | 0.537 [0.496–0.555] (7) |
| Intel | DST-I | 0.47 [0.461–0.483] (7) | 0.551 [0.531–0.552] (7) | 0.435 [0.42–0.468] (6) | 0.577 [0.555–0.598] (7) |
| Intel | DST-II | 0.362 [0.355–0.377] (7) | 0.511 [0.5–0.521] (7) | 0.467 [0.376–0.492] (7) | 0.469 [0.404–0.49] (7) |
| Intel | DST-III | 0.36 [0.354–0.373] (7) | 0.521 [0.505–0.53] (7) | 0.436 [0.391–0.438] (7) | 0.479 [0.423–0.488] (7) |
| Intel | DST-IV | 0.427 [0.409–0.449] (7) | 0.404 [0.401–0.414] (7) | 0.477 [0.475–0.497] (7) | 0.502 [0.493–0.508] (7) |
| Intel | Hartley | 0.322 [0.317–0.328] (6) | 0.413 [0.398–0.418] (7) | 0.439 [0.431–0.472] (6) | 0.415 [0.376–0.426] (7) |
| Apple | Complex | 0.928 [0.897–0.966] (5) | 0.327 [0.324–0.347] (7) | 0.998 [0.983–1.012] (4) | 0.551 [0.546–0.561] (7) |
| Apple | Real | 0.704 [0.703–0.711] (7) | 0.241 [0.237–0.263] (7) | 0.861 [0.844–0.885] (7) | 0.357 [0.351–0.362] (7) |
| Apple | DCT-I | 0.441 [0.423–0.442] (7) | 0.623 [0.604–0.631] (7) | 0.453 [0.439–0.471] (7) | 0.602 [0.587–0.604] (6) |
| Apple | DCT-II | 0.519 [0.514–0.536] (6) | 0.368 [0.366–0.374] (7) | 0.664 [0.638–0.694] (6) | 0.475 [0.383–0.483] (7) |
| Apple | DCT-III | 0.518 [0.515–0.538] (6) | 0.369 [0.343–0.397] (7) | 0.688 [0.667–0.698] (6) | 0.48 [0.476–0.483] (7) |
| Apple | DCT-IV | 0.569 [0.569–0.586] (6) | 0.542 [0.52–0.542] (7) | 0.766 [0.763–0.779] (6) | 0.602 [0.582–0.605] (7) |
| Apple | DST-I | 0.283 [0.278–0.285] (6) | 0.458 [0.454–0.47] (7) | 0.388 [0.377–0.434] (6) | 0.492 [0.485–0.511] (7) |
| Apple | DST-II | 0.53 [0.512–0.544] (6) | 0.353 [0.339–0.358] (7) | 0.72 [0.719–0.723] (6) | 0.506 [0.485–0.511] (7) |
| Apple | DST-III | 0.522 [0.491–0.529] (6) | 0.35 [0.344–0.355] (7) | 0.727 [0.72–0.758] (6) | 0.493 [0.477–0.511] (7) |
| Apple | DST-IV | 0.563 [0.56–0.596] (6) | 0.491 [0.481–0.504] (7) | 0.77 [0.765–0.805] (6) | 0.542 [0.467–0.559] (7) |
| Apple | Hartley | 0.522 [0.501–0.535] (6) | 0.337 [0.323–0.347] (7) | 0.734 [0.72–0.742] (6) | 0.452 [0.431–0.464] (7) |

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
| Type 1, 1e−2 | 6.3 [6.0–6.9] | 462.8 [384.0–581.2] | 8.5 [8.4–8.6] | 86.3 [83.1–93.4] |
| Type 1, 1e−12 | 12.4 [11.8–14.3] | 466.4 [404.4–665.0] | 16.6 [16.5–16.7] | 85.8 [80.9–94.2] |
| Type 2, 1e−2 | 6.3 [6.0–6.7] | 424.8 [417.5–659.2] | 7.7 [7.6–8.0] | 89.8 [86.1–111.5] |
| Type 2, 1e−12 | 12.6 [11.9–12.7] | 448.3 [389.6–626.4] | 14.0 [13.7–14.2] | 90.4 [83.6–115.0] |
| Zoom [−0.125, 0.125) | 7.4 [7.4–23.9] | 415.0 [400.0–484.5] | 9.7 [9.6–10.1] | 90.3 [86.8–94.1] |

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
| 32 | 3.89 | 0.031 [0.030–0.031] | 1.018 | 0.609 | 0.623 | 0.550 | — | 0.768 | 0.510 | 0.129 |
| 96 | 6.74 | 0.087 [0.084–0.090] | 0.926 | 0.895 | 1.078 | 0.365 | — | 0.918 | 0.260 | 0.218 |
| 256 | 6.32 | 0.195 [0.195–0.196] | 0.862 | 0.743 | 1.084 | 0.500 | — | 1.260 | 1.081 | 0.231 |
| 441 | 8.97 | 0.417 [0.396–0.437] | 0.401 | 0.415 | — | 0.235 | — | 0.349 | 0.761 | 0.245 |
| 480 | 9.41 | 0.434 [0.430–0.453] | 0.968 | 0.857 | 1.162 | 0.591 | 0.843 | 1.129 | 1.337 | 0.301 |
| 512 | 8.14 | 0.384 [0.379–0.390] | 0.825 | 0.750 | 1.057 | 0.482 | — | 1.330 | 1.085 | 0.269 |
| 960 | 10.54 | 0.777 [0.740–0.799] | 0.805 | 0.652 | 0.994 | 0.449 | — | 0.908 | 0.833 | 0.293 |
| 997 | 25.83 | 4.816 [4.705–4.907] | 0.947 | 0.653 | — | 0.126 | 0.145 | 0.795 | 0.542 | 0.232 |
| 1024 | 12.38 | 0.794 [0.786–0.808] | 0.753 | 0.705 | 1.028 | 0.478 | 0.683 | 1.287 | 0.975 | 0.288 |
| 1152 | 11.43 | 0.957 [0.926–0.972] | 0.793 | 0.712 | 0.950 | 0.584 | — | 0.923 | 0.859 | 0.282 |
| 1536 | 14.87 | 1.234 [1.204–1.276] | 0.799 | 0.710 | 0.982 | 0.442 | — | 0.962 | 0.793 | 0.279 |
| 1920 | 16.95 | 1.657 [1.615–1.690] | 0.800 | 0.656 | 0.930 | 0.443 | — | 0.929 | 0.840 | 0.308 |
| 2048 | 17.34 | 1.653 [1.590–1.674] | 0.764 | 0.660 | 0.909 | 0.483 | — | 1.304 | 0.894 | 0.312 |
| 3528 | 29.43 | 4.071 [3.870–4.140] | 1.010 | 0.820 | — | 0.494 | — | 1.204 | 0.909 | 0.350 |
| 4093 | 70.12 | 22.790 [22.142–23.042] | 0.942 | 0.384 | — | 0.148 | — | 0.729 | 0.429 | 0.130 |
| 4096 | 29.39 | 3.492 [3.267–3.503] | 0.724 | 0.658 | 0.872 | 0.467 | 0.714 | 1.126 | 0.822 | 0.316 |
| 8192 | 51.91 | 7.496 [7.472–7.508] | 0.785 | 0.680 | 0.466 | 0.464 | — | 1.087 | 0.830 | 0.243 |
| 11025 | 58.19 | 14.719 [14.582–15.200] | 0.381 | 0.383 | — | 0.208 | — | 0.293 | 0.705 | 0.292 |
| 44100 | 122.27 | 73.390 [71.288–73.774] | 0.932 | 0.652 | — | 0.548 | — | 0.920 | 0.888 | 0.302 |
| 48000 | 295.44 | 57.021 [57.006–59.284] | 0.843 | 0.615 | 0.500 | 0.455 | — | 0.888 | 0.742 | 0.315 |
| 65536 | 231.63 | 95.089 [93.770–99.464] | 1.006 | 0.833 | 0.490 | 0.542 | 0.769 | 1.296 | 0.832 | 0.326 |
| 65537 | 740.55 | 347.672 [331.179–348.485] | 0.989 | 0.579 | — | 0.147 | — | 0.172 | 0.273 | 0.175 |
| 262144 | 918.82 | 486.688 [485.113–532.156] | 1.012 | 0.781 | 0.501 | 0.534 | — | 1.096 | 0.709 | 0.333 |
| 1048576 | 3914.70 | 3352.564 [2848.037–3573.956] | 1.000 | 0.793 | 0.506 | 0.604 | — | 1.051 | 0.781 | 0.393 |
| 17 × 31 | 13.51 | 2.592 [2.589–2.663] | 0.266 | — | — | 0.935 | — | 0.666 | 0.347 | 0.781 |
| 256 × 256 | 22.09 | 92.568 [91.817–94.825] | 0.497 | — | — | 0.529 | 0.691 | 1.055 | 0.794 | 0.752 |
| 512 × 512 | 45.06 | 486.755 [472.652–503.222] | 0.582 | — | — | 0.608 | — | 1.114 | 0.708 | 0.658 |
| Batch 8 × 480 | 9.22 | 3.452 [3.412–3.586] | 0.955 | 0.797 | 1.091 | 0.452 | 0.687 | 1.119 | 1.284 | 0.856 |
| Batch 16 × 997 | 26.70 | 78.517 [78.329–80.656] | 0.992 | 0.669 | — | 0.132 | — | 0.819 | 0.563 | 0.500 |
| Batch 64 × 1024 | 13.05 | 49.487 [48.983–54.119] | 0.768 | 0.681 | 0.934 | 0.428 | — | 1.171 | 0.858 | 0.396 |
| 16 × 15 × 32 | 13.94 | 18.164 [18.082–18.455] | 0.296 | — | — | 0.975 | — | 1.274 | 2.062 | 0.855 |
| 32 × 64 × 128 | 64.88 | 533.479 [505.610–542.890] | 0.379 | — | — | 0.684 | — | 1.492 | 1.199 | 0.878 |

### Intel f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | oneMKL | AOCL-FFTZ | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4.17 | 0.040 [0.039–0.040] | 0.989 | 0.707 | 0.678 | 0.787 | — | 0.876 | 0.658 | 0.168 |
| 96 | 6.62 | 0.110 [0.104–0.110] | 0.928 | 0.714 | 0.916 | 0.535 | — | 0.881 | 0.302 | 0.248 |
| 256 | 6.26 | 0.267 [0.261–0.283] | 0.867 | 0.747 | 1.093 | 0.630 | — | 0.988 | 0.955 | 0.287 |
| 441 | 8.98 | 0.561 [0.554–0.614] | 0.385 | 0.402 | — | 0.325 | — | 0.472 | 0.779 | 0.281 |
| 480 | 8.99 | 0.538 [0.532–0.566] | 0.950 | 0.648 | 1.162 | 0.716 | 0.925 | 0.888 | 0.989 | 0.345 |
| 512 | 6.89 | 0.546 [0.519–0.558] | 0.902 | 0.723 | 1.086 | 0.708 | — | 1.004 | 0.931 | 0.315 |
| 960 | 9.28 | 1.112 [1.111–1.151] | 0.880 | 0.624 | 1.129 | 0.594 | — | 0.770 | 0.643 | 0.365 |
| 997 | 25.01 | 5.674 [5.667–5.769] | 0.919 | 0.405 | — | 0.144 | 0.158 | 0.513 | 0.410 | 0.203 |
| 1024 | 8.71 | 1.108 [1.059–1.151] | 0.860 | 0.645 | 1.090 | 0.734 | 0.857 | 0.995 | 0.751 | 0.329 |
| 1152 | 11.00 | 1.332 [1.304–1.358] | 0.903 | 0.631 | 0.977 | 0.711 | — | 0.737 | 0.640 | 0.330 |
| 1536 | 11.90 | 1.838 [1.745–1.874] | 0.899 | 0.600 | 0.931 | 0.813 | — | 0.763 | 0.631 | 0.324 |
| 1920 | 14.35 | 2.400 [2.325–2.477] | 0.900 | 0.625 | 0.960 | 0.638 | — | 0.769 | 0.758 | 0.353 |
| 2048 | 11.88 | 2.450 [2.434–2.519] | 0.869 | 0.634 | 0.846 | 0.748 | — | 0.971 | 0.721 | 0.328 |
| 3528 | 29.41 | 6.652 [6.619–7.303] | 0.999 | 0.881 | — | 0.909 | — | 1.004 | 0.896 | 0.357 |
| 4093 | 73.97 | 34.326 [32.593–35.034] | 1.024 | 0.373 | — | 0.189 | — | 0.574 | 0.364 | 0.208 |
| 4096 | 17.59 | 5.722 [5.410–6.135] | 0.948 | 0.682 | 0.520 | 0.776 | 0.948 | 0.978 | 0.656 | 0.278 |
| 8192 | 31.01 | 12.786 [12.435–13.254] | 0.982 | 0.696 | 0.440 | 0.560 | — | 0.893 | 0.572 | 0.252 |
| 11025 | 60.94 | 23.204 [21.939–23.763] | 0.365 | 0.335 | — | 0.317 | — | 0.409 | 0.613 | 0.284 |
| 44100 | 134.36 | 103.739 [102.656–108.823] | 0.818 | 0.721 | — | 0.701 | — | 0.843 | 0.792 | 0.283 |
| 48000 | 212.88 | 106.542 [103.984–115.280] | 1.012 | 0.649 | 0.559 | 0.680 | — | 0.824 | 0.863 | 0.357 |
| 65536 | 237.14 | 137.281 [136.931–141.176] | 0.994 | 0.622 | 0.398 | 0.503 | 0.784 | 0.932 | 0.604 | 0.273 |
| 65537 | 839.93 | 470.200 [467.479–476.050] | 0.939 | 0.351 | — | 0.159 | — | 0.103 | 0.178 | 0.110 |
| 262144 | 898.41 | 851.568 [848.912–1031.222] | 0.982 | 0.660 | 0.402 | 0.519 | — | 0.757 | 0.546 | 0.297 |
| 1048576 | 3943.17 | 7306.888 [6470.352–7830.883] | 0.997 | 0.837 | 0.602 | 0.616 | — | 1.152 | 0.739 | 0.490 |
| 17 × 31 | 7.89 | 2.726 [2.685–2.759] | 0.236 | — | — | 0.668 | — | 0.605 | 0.280 | 0.510 |
| 256 × 256 | 26.82 | 156.403 [155.238–165.689] | 0.660 | — | — | 0.698 | 0.956 | 0.949 | 0.795 | 0.764 |
| 512 × 512 | 66.31 | 836.111 [815.276–848.192] | 0.610 | — | — | 0.804 | — | 0.924 | 0.730 | 0.628 |
| Batch 8 × 480 | 9.19 | 4.274 [4.254–4.284] | 0.884 | 0.597 | 1.017 | 0.680 | 0.829 | 0.857 | 0.852 | 0.704 |
| Batch 16 × 997 | 27.92 | 99.146 [93.593–100.323] | 0.919 | 0.432 | — | 0.156 | — | 0.531 | 0.438 | 0.303 |
| Batch 64 × 1024 | 11.24 | 75.269 [73.367–78.601] | 0.878 | 0.602 | 0.954 | 0.685 | — | 0.969 | 0.649 | 0.355 |
| 16 × 15 × 32 | 15.30 | 25.533 [25.289–25.813] | 0.368 | — | — | 1.546 | — | 1.223 | 1.580 | 0.746 |
| 32 × 64 × 128 | 65.09 | 1008.199 [819.817–1015.169] | 0.474 | — | — | 1.034 | — | 1.134 | 0.784 | 0.960 |

### Intel f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 233.14 | 98.360 [94.743–99.412] | 1.027 | 0.474 | 0.561 | 1.794 | — |
| 262144 | 913.63 | 489.201 [472.851–503.241] | 0.983 | 0.471 | — | 2.361 | — |
| 1048576 | 6696.23 | 2995.305 [2904.209–3071.437] | 0.839 | 0.436 | — | 1.360 | — |
| 17 × 31 | 9.22 | 2.596 [2.483–2.600] | 0.261 | 0.134 | — | 0.520 | 0.063 |
| 256 × 256 | 25.27 | 93.529 [91.805–99.870] | 0.492 | 0.470 | 0.650 | 2.017 | 0.132 |
| 512 × 512 | 269.42 | 519.751 [363.242–618.211] | 0.698 | 0.557 | — | 0.104 | 0.458 |
| Batch 8 × 480 | 7.92 | 3.637 [3.374–3.677] | 0.951 | 0.112 | 0.236 | 1.555 | 0.852 |
| Batch 16 × 997 | 57.73 | 68.466 [65.350–73.923] | 1.044 | 0.109 | — | 1.026 | 0.408 |
| Batch 64 × 1024 | 12.42 | 50.567 [49.926–50.986] | 0.761 | 0.392 | — | 3.643 | 0.347 |
| 16 × 15 × 32 | 16.42 | 17.613 [17.188–18.669] | 0.284 | 0.483 | — | 2.167 | 0.205 |
| 32 × 64 × 128 | 224.93 | 643.012 [435.062–676.724] | 0.481 | 0.765 | — | 5.834 | 0.879 |

### Intel f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | oneMKL | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 248.90 | 142.865 [139.414–147.318] | 0.969 | 0.439 | 0.593 | 1.424 | — |
| 262144 | 971.15 | 882.356 [848.881–959.669] | 0.982 | 0.396 | — | 2.695 | — |
| 1048576 | 9695.81 | 6894.417 [6293.062–7306.331] | 1.043 | 0.850 | — | 2.768 | — |
| 17 × 31 | 10.48 | 2.711 [2.648–2.739] | 0.230 | 0.192 | — | 0.630 | 0.076 |
| 256 × 256 | 41.82 | 151.619 [146.409–155.505] | 0.652 | 0.505 | 0.712 | 2.060 | 0.573 |
| 512 × 512 | 601.02 | 699.335 [628.085–1212.225] | 0.417 | 0.633 | — | 2.383 | 0.413 |
| Batch 8 × 480 | 8.28 | 4.420 [4.347–4.672] | 0.920 | 0.196 | 0.251 | 1.778 | 0.742 |
| Batch 16 × 997 | 44.58 | 87.850 [76.018–127.603] | 1.186 | 0.133 | — | 1.684 | 0.273 |
| Batch 64 × 1024 | 10.23 | 74.484 [72.160–77.124] | 0.903 | 0.585 | — | 2.893 | 0.296 |
| 16 × 15 × 32 | 18.06 | 25.149 [24.824–25.161] | 0.358 | 0.656 | — | 2.047 | 0.195 |
| 32 × 64 × 128 | 452.47 | 1152.700 [594.973–1253.527] | 0.446 | 0.798 | — | 5.268 | 1.194 |

### Apple f32, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 5.42 | 0.029 [0.029–0.029] | 1.005 | 0.799 | 0.656 | 0.692 | — | 0.097 | 1.027 | 0.672 |
| 96 | 10.96 | 0.089 [0.088–0.089] | 0.877 | 0.471 | 0.947 | 0.448 | — | 0.179 | — | 0.638 |
| 256 | 7.12 | 0.201 [0.198–0.202] | 0.896 | 0.581 | 1.009 | 0.521 | — | 0.222 | 1.156 | 1.042 |
| 441 | 7.00 | 0.482 [0.481–0.491] | 0.443 | 0.138 | — | 0.404 | — | 0.196 | — | — |
| 480 | 7.38 | 0.418 [0.417–0.424] | 0.929 | 0.426 | 1.074 | 0.688 | 0.855 | 0.254 | — | 0.711 |
| 512 | 6.71 | 0.417 [0.417–0.418] | 0.902 | 0.547 | 1.044 | 0.634 | — | 0.248 | 1.221 | 1.022 |
| 960 | 6.50 | 0.871 [0.864–0.874] | 0.911 | 0.423 | 1.120 | 0.594 | — | 0.276 | — | 0.780 |
| 997 | 18.67 | 4.697 [4.583–4.721] | 0.917 | 0.363 | — | 0.157 | 0.181 | 0.181 | — | — |
| 1024 | 8.67 | 0.860 [0.859–0.862] | 0.897 | 0.532 | 1.086 | 0.684 | 0.880 | 0.259 | 1.148 | 0.851 |
| 1152 | 7.00 | 1.056 [1.054–1.065] | 0.921 | 0.353 | 1.085 | 0.708 | — | 0.262 | — | — |
| 1536 | 15.67 | 1.385 [1.332–1.398] | 0.919 | 0.538 | 1.057 | 0.785 | — | 0.269 | — | 0.727 |
| 1920 | 11.54 | 1.858 [1.836–1.862] | 0.914 | 0.366 | 1.102 | 0.705 | — | 0.282 | — | 0.788 |
| 2048 | 11.08 | 1.862 [1.860–1.864] | 0.909 | 0.525 | 1.064 | 0.738 | — | 0.275 | 1.188 | 0.867 |
| 3528 | 23.83 | 4.202 [4.192–4.210] | 0.978 | 0.324 | — | 0.700 | — | 0.218 | — | — |
| 4093 | 67.25 | 21.236 [20.965–22.024] | 0.888 | 0.324 | — | 0.188 | — | 0.182 | — | — |
| 4096 | 17.92 | 3.941 [3.835–4.006] | 0.906 | 0.495 | 1.027 | 0.730 | 0.834 | 0.285 | 1.101 | 0.932 |
| 8192 | 27.71 | 10.125 [8.564–10.233] | 0.913 | 0.589 | 1.126 | 0.683 | — | 0.335 | — | 1.212 |
| 11025 | 51.29 | 16.426 [16.224–16.446] | 0.398 | 0.200 | — | 0.319 | — | 0.244 | — | — |
| 44100 | 94.50 | 78.187 [77.455–78.960] | 0.872 | 0.258 | — | 0.695 | — | 0.244 | — | — |
| 48000 | 150.50 | 74.873 [74.657–77.972] | 0.971 | 0.246 | 0.793 | 0.597 | — | 0.321 | — | — |
| 65536 | 166.21 | 92.865 [91.716–94.221] | 0.960 | 0.552 | 0.613 | 0.499 | 0.749 | 0.279 | — | 1.366 |
| 65537 | 508.46 | 306.303 [295.519–306.339] | 0.961 | 0.193 | — | 0.140 | — | 0.113 | — | — |
| 262144 | 662.67 | 441.844 [436.021–445.042] | 0.976 | 0.602 | 0.649 | 0.391 | — | 0.288 | — | 1.277 |
| 1048576 | 2631.58 | 2200.729 [2184.479–2210.791] | 0.991 | 0.658 | 0.759 | 0.422 | — | 0.299 | — | 1.192 |
| 17 × 31 | 8.67 | 2.321 [2.319–2.348] | 0.214 | — | — | 0.544 | — | 0.595 | — | — |
| 256 × 256 | 12.29 | 103.510 [102.654–103.865] | 0.495 | — | — | 0.574 | 0.899 | 0.661 | — | — |
| 512 × 512 | 20.58 | 468.062 [467.667–473.833] | 0.576 | — | — | 0.714 | — | 0.649 | — | — |
| Batch 8 × 480 | 9.04 | 3.408 [3.354–3.411] | 0.920 | 0.431 | 1.048 | 0.730 | 0.986 | 0.583 | — | 0.716 |
| Batch 16 × 997 | 25.25 | 75.923 [73.522–80.137] | 0.940 | 0.365 | — | 0.158 | — | 0.448 | — | — |
| Batch 64 × 1024 | 7.67 | 57.138 [57.047–57.430] | 0.905 | 0.527 | 0.991 | 0.698 | — | 0.574 | 1.110 | 0.598 |
| 16 × 15 × 32 | 9.79 | 18.676 [18.490–19.347] | 0.290 | — | — | 1.891 | — | 0.577 | — | — |
| 32 × 64 × 128 | 21.58 | 572.771 [560.625–576.396] | 0.413 | — | — | 0.919 | — | 0.696 | — | — |

### Apple f64, one worker

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | RealFFT | PFFFT | FFTW ESTIMATE | FFTW MEASURE | PocketFFT | CMSIS-DSP | vDSP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3.71 | 0.035 [0.035–0.035] | 1.014 | 0.715 | 0.583 | 0.962 | — | 0.112 | 0.401 | 0.508 |
| 96 | 8.29 | 0.132 [0.130–0.133] | 0.926 | 0.546 | 0.875 | 0.972 | — | 0.253 | — | 0.504 |
| 256 | 9.17 | 0.349 [0.347–0.354] | 0.971 | 0.675 | 1.054 | 0.964 | — | 0.366 | 0.484 | 0.718 |
| 441 | 10.21 | 0.858 [0.852–0.880] | 0.452 | 0.207 | — | 0.702 | — | 0.335 | — | — |
| 480 | 8.46 | 0.692 [0.690–0.701] | 0.913 | 0.543 | 0.996 | 0.835 | 0.939 | 0.410 | — | 0.501 |
| 512 | 7.29 | 0.684 [0.681–0.685] | 0.898 | 0.619 | 0.972 | 0.870 | — | 0.380 | 0.434 | 0.685 |
| 960 | 8.12 | 1.544 [1.527–1.567] | 0.934 | 0.557 | 1.078 | 0.926 | — | 0.472 | — | 0.527 |
| 997 | 24.46 | 7.401 [7.308–7.440] | 0.908 | 0.290 | — | 0.242 | 0.275 | 0.240 | — | — |
| 1024 | 6.12 | 1.543 [1.527–1.556] | 0.930 | 0.639 | 1.075 | 0.892 | 0.941 | 0.451 | 0.455 | 0.703 |
| 1152 | 14.04 | 1.761 [1.750–1.773] | 0.907 | 0.428 | 0.995 | 0.824 | — | 0.426 | — | — |
| 1536 | 15.92 | 2.375 [2.364–2.446] | 0.901 | 0.625 | 1.012 | 0.891 | — | 0.441 | — | 0.463 |
| 1920 | 11.38 | 3.113 [3.111–3.123] | 0.895 | 0.433 | 1.005 | 0.837 | — | 0.469 | — | 0.476 |
| 2048 | 9.12 | 3.151 [3.130–3.151] | 0.891 | 0.549 | 0.928 | 0.854 | — | 0.440 | 0.429 | 0.686 |
| 3528 | 21.67 | 8.652 [8.608–8.702] | 1.006 | 0.531 | — | 0.992 | — | 0.413 | — | — |
| 4093 | 67.42 | 37.901 [37.899–38.173] | 0.947 | 0.312 | — | 0.300 | — | 0.230 | — | — |
| 4096 | 14.04 | 7.472 [7.347–7.511] | 0.875 | 0.624 | 1.037 | 0.882 | 0.920 | 0.490 | 0.448 | 0.727 |
| 8192 | 24.58 | 16.626 [16.451–16.674] | 0.932 | 0.616 | 0.880 | 0.865 | — | 0.423 | — | 0.782 |
| 11025 | 47.17 | 31.484 [31.315–31.941] | 0.376 | 0.258 | — | 0.606 | — | 0.372 | — | — |
| 44100 | 99.42 | 153.342 [150.433–153.388] | 0.879 | 0.395 | — | 0.947 | — | 0.362 | — | — |
| 48000 | 149.54 | 136.883 [136.692–137.688] | 0.979 | 0.321 | 0.840 | 0.776 | — | 0.469 | — | — |
| 65536 | 171.75 | 177.557 [177.060–179.534] | 0.933 | 0.631 | 0.479 | 0.566 | 0.835 | 0.411 | — | 0.474 |
| 65537 | 583.21 | 536.483 [530.017–537.811] | 0.961 | 0.246 | — | 0.145 | — | 0.183 | — | — |
| 262144 | 676.33 | 831.042 [829.521–836.969] | 0.955 | 0.663 | 0.623 | 0.488 | — | 0.429 | — | 0.446 |
| 1048576 | 2658.67 | 4135.375 [4078.583–4425.583] | 0.942 | 0.651 | 0.689 | 0.463 | — | 0.450 | — | 0.502 |
| 17 × 31 | 9.62 | 2.763 [2.744–2.780] | 0.215 | — | — | 0.545 | — | 0.453 | — | — |
| 256 × 256 | 14.21 | 176.461 [175.133–180.336] | 0.643 | — | — | 0.875 | 1.004 | 0.751 | — | — |
| 512 × 512 | 31.58 | 806.583 [801.781–812.073] | 0.713 | — | — | 0.899 | — | 0.743 | — | — |
| Batch 8 × 480 | 6.62 | 5.687 [5.624–5.847] | 0.917 | 0.555 | 0.978 | 0.845 | 0.915 | 0.625 | — | 0.504 |
| Batch 16 × 997 | 24.62 | 118.740 [118.204–119.683] | 0.906 | 0.298 | — | 0.242 | — | 0.349 | — | — |
| Batch 64 × 1024 | 15.58 | 102.141 [101.956–102.148] | 0.916 | 0.620 | 0.969 | 0.847 | — | 0.653 | 0.447 | 0.703 |
| 16 × 15 × 32 | 13.25 | 28.259 [27.956–28.278] | 0.431 | — | — | 1.968 | — | 0.553 | — | — |
| 32 × 64 × 128 | 34.92 | 937.927 [936.698–939.448] | 0.588 | — | — | 1.248 | — | 0.766 | — | — |

### Apple f32, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 169.38 | 90.714 [86.503–92.344] | 1.000 | 0.529 | 0.870 | — |
| 262144 | 710.96 | 329.729 [315.906–335.344] | 0.942 | 0.454 | — | — |
| 1048576 | 3152.42 | 1591.042 [1570.646–1612.562] | 1.035 | 0.547 | — | — |
| 17 × 31 | 10.29 | 2.447 [2.399–2.643] | 0.222 | 0.117 | — | 0.088 |
| 256 × 256 | 29.92 | 90.810 [82.333–112.716] | 0.688 | 0.722 | 0.864 | 0.790 |
| 512 × 512 | 48.08 | 235.000 [209.323–251.833] | 0.516 | 0.831 | — | 0.837 |
| Batch 8 × 480 | 12.92 | 3.419 [3.415–3.441] | 0.928 | 0.118 | 0.166 | 0.579 |
| Batch 16 × 997 | 43.00 | 44.846 [40.782–60.239] | 1.065 | 0.250 | — | 0.265 |
| Batch 64 × 1024 | 26.50 | 34.732 [30.964–43.227] | 0.914 | 0.589 | — | 0.580 |
| 16 × 15 × 32 | 23.17 | 19.302 [19.150–19.305] | 0.297 | 0.448 | — | 0.243 |
| 32 × 64 × 128 | 51.75 | 256.552 [247.938–260.208] | 0.405 | 0.919 | — | 0.819 |

### Apple f64, four workers

| Shape | Plan µs | Pair µs [spread] | v0.4.0 | FFTW ESTIMATE | FFTW MEASURE | PocketFFT |
|---|---:|---:|---:|---:|---:|---:|
| 65536 | 174.75 | 154.570 [144.682–160.878] | 1.001 | 0.744 | 0.962 | — |
| 262144 | 669.71 | 578.188 [560.375–580.531] | 1.040 | 0.791 | — | — |
| 1048576 | 3053.96 | 2958.209 [2798.938–3031.375] | 0.892 | 0.696 | — | — |
| 17 × 31 | 13.17 | 2.898 [2.877–3.001] | 0.225 | 0.133 | — | 0.070 |
| 256 × 256 | 44.88 | 102.138 [100.404–119.578] | 0.539 | 0.900 | 0.877 | 0.771 |
| 512 × 512 | 110.38 | 330.125 [320.541–373.646] | 0.598 | 0.882 | — | 0.834 |
| Batch 8 × 480 | 10.96 | 5.665 [5.608–6.000] | 0.918 | 0.191 | 0.266 | 0.632 |
| Batch 16 × 997 | 46.38 | 59.810 [51.660–65.813] | 1.007 | 0.323 | — | 0.298 |
| Batch 64 × 1024 | 28.96 | 49.828 [46.878–61.112] | 0.792 | 0.739 | — | 0.651 |
| 16 × 15 × 32 | 25.42 | 30.171 [28.125–31.005] | 0.457 | 0.647 | — | 0.346 |
| 32 × 64 × 128 | 90.33 | 366.604 [352.490–634.615] | 0.514 | 1.230 | — | 0.816 |
