# Where do oneMKL and RealFFT save time?

On a Core Ultra 9 275HX, giving oneMKL four workers cut median time for a batch of 64 real 1,024-point transforms from **43.2 to 12.8 µs**. Blood’s default stayed serial, around 50 µs. On single rows the gaps depended on the factorization and the work done per pass. RustFFT sometimes used a small butterfly where Blood needed an extra traversal, or transformed a shorter padded line.

These diagnostics use the [earlier Blood build](https://github.com/GuardedAirplane/blood-fft/commit/28cfb136b15579955744d46ddd116be3b3a73494) unless marked otherwise. See the [0.0.23 comparison](roofline.md#wider-workloads-on-0023) for current timings and the [0.0.22 results](performance-041.md#cpu-comparison) for the earlier panel. Times cover a warm real forward transform and normalized inverse with plans, buffers and scratch reused. The timing harness checked the forward transform, an independent inverse and a round trip. The diagnostic changes below apply only to the experiments specified.

## oneMKL and worker availability

The [Intel oneMKL implementation](https://www.intel.com/content/www/us/en/developer/articles/tool/onemkl-license-faq.html) is [distributed as proprietary binaries](https://www.intel.com/content/www/us/en/developer/articles/technical/how-to-move-from-cuda-math-library-calls-to-onemkl.html). The [open-source oneMath project](https://github.com/uxlfoundation/oneMath), formerly oneMKL Interfaces, provides interfaces to several backends. The benchmark calls Intel’s CPU DFTI library directly. Its two out-of-place descriptors set the strides, batch distances and inverse scale in advance. A batch takes one library call per direction.

In separate [verbose runs](https://www.intel.com/content/www/us/en/developer/articles/technical/verbose-mode-supported-in-onemkl-112.html), Intel reported build 20260401, AVX2 and a [thread limit](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/dfti-thread-limit.html) of four for the 11 four-worker Focus shapes. Some short rows reported a limit of one even with four workers available. Those limits do not measure actual concurrent work. Verbose logging was off for timing. The internal radix and data layout are unknown.

We changed two things separately. We requested four workers explicitly in Blood, retaining the Instant kernel, its tiling choice and a block size of one. In a different run we asked Intel’s OpenMP runtime to let waiting threads sleep immediately. Here are the medians and interquartile ranges across seven processes per configuration for the f32 batch of 64 × 1,024.

| Configuration | µs per pair [middle 50%] | Process CPU time ÷ elapsed time |
|---|---:|---:|
| Blood, one worker | 50.01 [49.50–51.06] | 0.99 |
| Blood, four allowed | 50.52 [48.50–51.40] | 1.00 |
| Blood, four requested explicitly | 42.89 [38.79–58.77] | 1.46 |
| oneMKL, one worker | 43.20 [42.06–43.73] | 1.00 |
| oneMKL, four allowed | 12.80 [12.23–14.05] | 3.98 |
| oneMKL, four allowed, passive wait and zero block time | 37.76 [31.75–42.50] | 1.58 |

The ratio of default medians grew from 1.16× to 3.95×. Changing only the Intel waiting policy nearly tripled its elapsed time at four workers. CPU time covers the entire measurement call, including work outside the timed loop and any spinning. It cannot tell us how many cycles produced FFT results. The host was shared and the slowest ordinary four-worker oneMKL sample took 44.16 µs. These settings reveal sensitivity to worker availability. They do not isolate the cost of an individual wakeup or justify busy waiting in a client library.

The [Blood planner](../fft/real/planner.blood) kept eight of 11 shapes serial. Forcing four workers on the shorter 8 × 480 batch increased the median from 3.55 to 7.77 µs. Even when tasks are selected, [private output tiles](../parallel/tasks.blood) can require a separate copy dispatch. On a [split binary row](../fft/real/lib.blood), only the middle subtransforms run in parallel. A useful improvement needs to amortize dispatch, reduce those serial passes and account for how the application manages the pool.

Blood 0.0.22’s [mutable chunks](https://github.com/anomalyco/blood/blob/v0.0.22/std/tasks.blood#L2810-L2862) use scoped jobs that share a counter. In the [worker loop](https://github.com/anomalyco/blood/blob/v0.0.22/std/rt/sync.blood#L5731-L5808), an idle worker can retry for four pause steps before parking, with checks for work or wakeups. A waiting caller joining a job follows a different path. Counting its spin iterations does not tell us how long idle workers stay available.

## RealFFT and the work per row

[RealFFT 3.5.1](https://docs.rs/realfft/3.5.1/realfft/) is open source under [MIT](https://github.com/HEnquist/realfft). Its complex engine, [RustFFT 6.4.1](https://docs.rs/rustfft/6.4.1/rustfft/), offers [MIT or Apache-2.0](https://github.com/ejmahler/RustFFT). For even lengths RealFFT packs consecutive real samples together and does a half-length complex FFT. For odd lengths it uses the full complex length. The benchmark reuses scratch and includes the copies and normalization needed to preserve the input and return the same result.

We logged the [AVX planner](https://docs.rs/crate/rustfft/6.4.1/source/src/avx/avx_planner.rs) decisions in a separate instrumented build for all 2,323 Broad lengths and both precisions. All timing used uninstrumented binaries.

- At length 286, the complex length was 143. RustFFT used a 13-point base and a radix-11 stage, with no additional FFT scratch. Blood’s paired complex opening took 14.5% longer for the f32 pair. This length has **two** factors above seven, so the new single-factor real path below leaves it alone.
- At length 214, the 107-point complex FFT used a 216-point Bluestein convolution in RustFFT and 256 points in Blood. With mixed factors, RustFFT could also apply Bluestein to just the difficult factor. Of 104 even lengths where RustFFT combined a Bluestein base with further stages and Blood used a full padded convolution, 70 f32 and 39 f64 lengths took over 3% longer in Blood.
- Of 106 lengths where RustFFT included a radix-11 stage and Blood used paired odd butterflies, 68 f32 and 60 f64 lengths took over 3% longer. These groups describe where the losses occurred. The plan trace alone cannot assign the difference to one stage.

## How much does SIMD matter?

We reran the 24 single rows in Focus on one core, limiting oneMKL to [SSE4.2](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/mkl-enable-instructions.html) or rebuilding the Rust adapter with only RustFFT’s SSE backend enabled. The table shows restricted time divided by default time, first taking a median per length, then the median across lengths. Brackets span the five process medians.

| Restricted path | f32 | f64 |
|---|---:|---:|
| oneMKL | 1.472 [1.443–1.482] | 1.395 [1.343–1.452] |
| RealFFT with RustFFT | 1.782 [1.764–1.809] | 1.567 [1.551–1.616] |

Dispatch can change the algorithm and instruction mix as well as vector width. The Rust build retained native CPU optimization outside backend selection. These ratios measure the value of the available optimized paths. They cannot predict the gain from doubling the vector width of an arbitrary loop.

## Changes tested in Blood

The next two experiments compare [a5473bf](https://github.com/GuardedAirplane/blood-fft/commit/a5473bf521391479a881cec5957f2c34a671cd48) with 28cfb13 unless otherwise noted. Later measurements use a5473bf as the baseline where indicated.

### Keep only the independent frequencies

Remove all factors of 2, 3, 5 and 7 from the length. If one prime from 11 through 31 remains and there are at least four columns, [pair opposite real samples](../fft/real/folded.blood). Their sums feed the cosine terms and their differences feed the sine terms. This leaves only the nonnegative frequencies of the opening transform to carry through the remaining stages. Two outputs can accumulate independently from the same loads. The inverse reuses the matrix. For other odd rows that need a general complex transform, conjugation and scaling now share the input and output passes.

Here are all qualifying Broad lengths measured against the earlier build. Entries show the median paired time ratio, the range of the five seed medians and counts over 3% faster or slower. The order of medians can put the overall number just outside the range. These development measurements include all changes through a5473bf.

| CPU | Lengths | f32 ratio [spread] | Faster / slower | f64 ratio [spread] | Faster / slower |
|---|---:|---:|---:|---:|---:|
| Intel | 101 odd | 0.437 [0.436–0.447] | 101 / 0 | 0.473 [0.466–0.471] | 101 / 0 |
| Intel | 222 even | 0.879 [0.879–0.884] | 181 / 1 | 0.881 [0.877–0.892] | 194 / 5 |
| Apple | 101 odd | 0.418 [0.413–0.421] | 101 / 0 | 0.447 [0.446–0.454] | 101 / 0 |
| Apple | 222 even | 0.847 [0.843–0.848] | 218 / 1 | 0.853 [0.849–0.858] | 192 / 6 |

The odd rows previously carried a full complex line. The even rows already used a half-length transform. Their smaller improvements and occasional regressions matter when choosing a layout.

### Keep the convolution in vector order

An upper limit for eight-lane f32 rows also applied to padded complex FFTs. Large binary real rows can switch to a tiled or parallel algorithm. The convolution has a different layout and can feed the inverse directly from its frequency products. We kept the real-row limit and [removed the shared cutoff](../fft/real/single/wide.blood) for eligible convolution widths.

On Intel, changing only that limit to include widths through 262,144 reduced median time to 0.852× on the 111 affected rows (five seed medians from 0.842 to 0.858). On the same inputs, the count over 3% slower than RealFFT fell from 67 to 39. Against oneMKL it fell from 32 to 19.

With all changes through a5473bf, the test included six more rows at width 327,680. The median ratio against the earlier build on all 117 was **0.841×** [0.833–0.847]. Of those lengths, 114 improved by over 3% and none regressed by over 3%. In these same runs, 40 lengths still lost to RealFFT by over 3% and 27 lost to oneMKL. The 26 full convolutions at width 32,768 improved to 0.769× their previous time but 24 still lost to oneMKL by over 3%. Removing wasted work from one pass leaves costs elsewhere.

A separate comparison with the earlier build used 40 larger cases. Its median ratio was 0.822× [0.802–0.862]. Of those, 39 improved by more than 3% and one regressed by 6.4%. The largest tested width was 2,097,152. The constructor accepts larger widths subject to memory. We have no measurements for those sizes.

### Count the packets in later stages

Folding an odd opening saves arithmetic but can leave empty lanes. For an even row of length N with residual prime r, let q = N/r. Each packet holds four complex values. Compare the workspace carried through **every** remaining pass.

- Folding uses q × ceil((⌊r/2⌋ + 1)/4) packets.
- Packing adjacent samples first uses (q/2) × ceil(r/4) packets.

At radix 11 this gives four packets per two columns instead of three. Radices 17 and 19 cost six instead of five. At 13, 23, 29 and 31 the counts agree. All 13 regressions over 3% in the four even-row cells above had extra packets. In a development trial we switched back to packing whenever the extra packets occupied at least 8 KiB. Across the 448 even lengths below, that changed 37 f32 and 46 f64 layouts with a third more packets. Their median time ratios against a5473bf ranged from 0.923 to 0.983 across the two CPUs and precisions. For the 74 f32 and 92 f64 layouts with a fifth more packets the medians ranged from 1.020 to 1.045. The smaller saving usually did not cover the extra work of packing.

The v0.4.1 planner kept packing on even rows when folding would increase packet storage by **more than 25% and at least 8 KiB**. Those measurements use 32 bytes per f32 packet and 64 per f64 packet. See [the v0.4.2 layout policy](row-performance.md#what-changed) for the additional choices available with paired passes.

Here and below, brackets span five seed medians. Counts in parentheses are lengths over 3% faster / slower. This is a descriptive cutoff. We repeated the original 323 Broad cases against 28cfb13 and tested 448 longer even rows against a5473bf. The longer set includes unchanged layouts. Differences between whole builds include changes in code generation and the other kernels.

| Host | Rows | f32 | f64 |
|---|---|---:|---:|
| Intel | 101 odd vs 28cfb13 | 0.428 [0.424–0.429] (101/0) | 0.467 [0.459–0.467] (101/0) |
| Apple | 101 odd vs 28cfb13 | 0.423 [0.419–0.427] (101/0) | 0.441 [0.438–0.448] (101/0) |
| Intel | 222 even vs 28cfb13 | 0.845 [0.842–0.848] (209/0) | 0.861 [0.859–0.868] (200/0) |
| Apple | 222 even vs 28cfb13 | 0.839 [0.839–0.843] (220/0) | 0.848 [0.843–0.847] (193/5) |
| Intel | 448 even vs a5473bf | 0.980 [0.977–0.981] (138/2) | 1.005 [1.004–1.010] (25/98) |
| Apple | 448 even vs a5473bf | 0.993 [0.992–0.995] (37/61) | 0.995 [0.994–0.995] (40/5) |

The layout changed at 37 of the 448 lengths for f32 and 46 for f64. The counts measure the packet buffers only. At N = 2,816 in f64, folding uses 512 packets (32,768 bytes) and packing uses 384 (24,576 bytes). The packed path can also need a 22,528-byte complex line, bringing these two buffers to 47,104 bytes. Shared scratch, tables and alignment affect full plan size. It does not predict a speedup at every length. The packed route pays for a complex opening and a separate real spectrum conversion. For the small complex butterflies, fixed inner bounds at five or six pairs expose independent products to the compiler on narrow packets with native fused multiply-add. We left larger packets on the general loop.

### Use the exact period when enough columns fit

A prime factor p can use a [Rader convolution](../fft/real/factor.blood) of length p − 1. In the complex opening, four columns share a packet. Two active columns still pay for four lanes. In an earlier trial that allowed two columns for longer periods, 21 of 42 Intel f32 lengths regressed by over 3%. Above p = 1,024 the complex path now requires three or more columns after any real packing. The [period and extra-factor checks](performance-041.md#one-more-factor-in-a-rader-convolution) also apply.

The [folded path](../fft/real/folded.blood) instead starts with a real transform of length r = N/p for r from 3 through 7. This leaves at most four independent values per column. One Rader convolution can process them in parallel. Here r counts real samples before packing. The planner compares the cost of the full packet and its permutations with the padded width required by a chirp convolution. A qualifying four-sample opening can therefore use folding even when packing would leave just two columns.

The following development run used Blood 0.0.22, after adding folded cyclic openings and before Stockham and automatic host selection. Both builds used the same toolchain. The [cycle_rows generator](../bench/suite/cases.py) covers 1,235 candidate real openings and 528 longer complex-column cases. The 1,763 lengths include cases that keep the previous algorithm. Each entry gives the median time ratio relative to a5473bf, the range of five seed medians and counts over 3% faster / slower.

| Host | Lengths | f32 | f64 |
|---|---:|---:|---:|
| Intel | 1,763 | 0.701 [0.699–0.704] (1,499/6) | 0.508 [0.506–0.514] (1,511/10) |
| Apple | 1,763 | 0.545 [0.544–0.548] (1,497/0) | 0.592 [0.589–0.593] (1,488/0) |

### Isolate temporary arrays

The [paired stage](../fft/real/factor.blood) needs temporary sums, differences and results. Inlining it into the shared traversal can change stack layout even for a smooth transform that never runs that stage. We moved the stage into its own function.

In a development build on the M4 Pro, a warm 80-point f32 pair took about 144 ns in the full suite and 95 ns in isolation. A separate test varied the caller’s stack depth with identical data and binaries. The median across offsets was 94.2 ns, with a maximum of 143.1 ns. Moving the paired stage out of line gave 94.9 and 102.0 ns. That change helped the slow tail in this case. It did not remove all variation. At length 126 the maximum increased from 167.4 to 171.2 ns. The experiment shows sensitivity to stack placement without identifying the underlying hardware mechanism.

[Proof results](../BENCHMARKS.md#v041-regression-checks) cover bounds and arithmetic in the implementation. Proving a check redundant can remove a branch. It cannot shorten a dependency chain, reduce the number of FFT stages or keep worker threads scheduled.

## Repeating the diagnostics

Use the [suite builds](../bench/suite/README.md) and [measurement adapter](../bench/suite/run.py) with no latency or eviction samples. Times above use the warm pair interval divided by the loop count. Use Linux logical CPU 4 or CPUs 4–7, and the default scheduler on the Apple M4 Pro. Use one thread for the reference BLAS. All divisions in loop counts round down.

- **Workers.** Set the Blood, MKL and OpenMP thread counts to the budget, with `MKL_DYNAMIC=FALSE`. Leave wait policy and block time unset except in the passive control, which sets `OMP_WAIT_POLICY=PASSIVE` and `KMP_BLOCKTIME=0`. For repetitions 0 through 6, shuffle the six conditions with Python seed 88341 plus the repetition. In a fresh process per condition, shuffle the two batches, a 262,144-point row and a 512 × 512 grid with seed 28520 plus the repetition. Call `inputs` with seed 73192 plus the repetition. Warm up with a three-pair measurement, then measure clamp(4194304 ÷ real points, 8, 2048) pairs.
- **Dispatch.** Use one worker and five fresh processes per condition with the default settings, `MKL_ENABLE_INSTRUCTIONS=SSE4_2` for the Intel control, or RustFFT with default features disabled and feature `sse` for the Rust control. Use seeds 41182–41186 and clamp(1048576 ÷ length, 3, 4096) pairs. For the separate plan trace, create a new RealFftPlanner per length and precision. Record the plan returned by `plan_fft` inside RustFFT’s AVX planner before construction and query both directions’ scratch lengths.
- **Paired rows.** Use one worker and seeds 64329–64333. Shuffle all qualifying Broad lengths and precisions together and randomize build order for each. Time clamp(131072 ÷ length, 3, 512) pairs.
- **Longer rows.** Use [paired_rows and cycle_rows](../bench/suite/cases.py) with seeds 128123–128127 and 412345–412349 respectively. In one process per host and panel, shuffle lengths and precisions together at every seed and randomize build order per case. Use one worker and clamp(65536 ÷ length, 3, 256) pairs.
- **Stack placement.** Compare builds with and without `@inline(never)` on `paired_pass`. Call the same adapter through a C function with a volatile automatic byte array of length 16 to 2,048 in steps of 16. Write and read its first byte around the call. Use Broad inputs with seed 94021. Shuffle build and depth together three times per length with a single pseudorandom generator seeded at 112823, using 80, 72, 12, 126, 256 and 2,048 in that order. Use min(1024, 65536 ÷ length) warm pairs. Report the median per depth.
- **Padded rows.** On Intel use one worker and f32. Start with the 69 Broad chirps with widths 32,768 through 49,152. Add widths 65,536, 81,920, 98,304, 131,072, 163,840, 196,608, 262,144 and 327,680. For each width W take L = 3W/4 for powers of two, otherwise 4W/5. At 40%, 65% and 90% of the interval from L to W, take the first eligible full chirp at or above the integer target and the first rectangular chirp at or above two thirds of the target rounded down. Check the selected width. Shuffle cases and the four implementations within each case using seeds 83621–83625. Use clamp(262144 ÷ length, 3, 512) pairs.
- **Larger widths.** Repeat the selection at 43% and 83% of each interval for widths 262,144, 327,680, 393,216, 524,288, 655,360, 786,432, 1,048,576, 1,310,720, 1,572,864 and 2,097,152. Compare only the two Blood builds using seeds 42863–42865.
