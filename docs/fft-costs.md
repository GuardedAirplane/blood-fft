# Where do oneMKL and RealFFT save time?

On a Core Ultra 9 275HX, giving oneMKL four workers cut median time for a batch of 64 real 1,024-point transforms from **43.2 to 12.8 µs**. Blood’s default stayed serial, around 50 µs. On single rows the gaps depended on the factorization and the work done per pass. RustFFT sometimes used a small butterfly where Blood needed an extra traversal, or transformed a shorter padded line.

These diagnostics use the [earlier Blood build](https://github.com/GuardedAirplane/blood-fft/commit/28cfb136b15579955744d46ddd116be3b3a73494) unless marked otherwise. See the [matched results](performance-041.md#cpu-comparison) for current timings. Times cover a warm real forward transform and normalized inverse with plans, buffers and scratch reused. The timing harness checked the forward transform, an independent inverse and a round trip. The diagnostic changes below apply only to the experiments specified.

## oneMKL and worker availability

The [Intel oneMKL implementation](https://www.intel.com/content/www/us/en/developer/articles/tool/onemkl-license-faq.html) is [proprietary](https://simplecore.intel.com/oneapi-io/wp-content/uploads/sites/98/Hugh-B-Performant-Portable-HPC-Applications-with-SYCL-and-oneMKL-Interface.pdf#page=11). The [open-source oneMath project](https://github.com/uxlfoundation/oneMath), formerly oneMKL Interfaces, provides interfaces to several backends. The benchmark calls Intel’s CPU DFTI library directly. Its two out-of-place descriptors set the strides, batch distances and inverse scale in advance. A batch takes one library call per direction.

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

### Keep only the independent frequencies

Remove all factors of 2, 3, 5 and 7 from the length. If one prime from 11 through 31 remains and there are at least four columns, [pair opposite real samples](../fft/real/folded.blood). Their sums feed the cosine terms and their differences feed the sine terms. This leaves only the nonnegative frequencies of the opening transform to carry through the remaining stages. Two outputs can accumulate independently from the same loads. The inverse reuses the matrix. For other odd rows that need a general complex transform, conjugation and scaling now share the input and output passes.

Here are all qualifying Broad lengths measured against the earlier build. Entries show the median paired time ratio, the range of the five seed medians and counts over 3% faster or slower. The order of medians can put the overall number just outside the range. These development measurements include all changes in the candidate.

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

With all changes enabled, the test included six more rows at width 327,680. The median ratio against the earlier build on all 117 was **0.841×** [0.833–0.847]. Of those lengths, 114 improved by over 3% and none regressed by over 3%. In these same runs, 40 lengths still lost to RealFFT by over 3% and 27 lost to oneMKL. The 26 full convolutions at width 32,768 improved to 0.769× their previous time but 24 still lost to oneMKL by over 3%. Removing wasted work from one pass leaves costs elsewhere.

A separate comparison with the earlier build used 40 larger cases. Its median ratio was 0.822× [0.802–0.862]. Of those, 39 improved by more than 3% and one regressed by 6.4%. The largest tested width was 2,097,152. The constructor accepts larger widths subject to memory. We have no measurements for those sizes.

[Proof results](../BENCHMARKS.md#v041-regression-checks) cover bounds and arithmetic in the implementation. Proving a check redundant can remove a branch. It cannot shorten a dependency chain, reduce the number of FFT stages or keep worker threads scheduled.

## Repeating the diagnostics

Use the [suite builds](../bench/suite/README.md) and [measurement adapter](../bench/suite/run.py) with no latency or eviction samples. Times above use the warm pair interval divided by the loop count. Use Linux logical CPU 4 or CPUs 4–7, and the default scheduler on the Apple M4 Pro. Use one thread for the reference BLAS. All divisions in loop counts round down.

- **Workers.** Set the Blood, MKL and OpenMP thread counts to the budget, with `MKL_DYNAMIC=FALSE`. Leave wait policy and block time unset except in the passive control, which sets `OMP_WAIT_POLICY=PASSIVE` and `KMP_BLOCKTIME=0`. For repetitions 0 through 6, shuffle the six conditions with Python seed 88341 plus the repetition. In a fresh process per condition, shuffle the two batches, a 262,144-point row and a 512 × 512 grid with seed 28520 plus the repetition. Call `inputs` with seed 73192 plus the repetition. Warm up with a three-pair measurement, then measure clamp(4194304 ÷ real points, 8, 2048) pairs.
- **Dispatch.** Use one worker and five fresh processes per condition with the default settings, `MKL_ENABLE_INSTRUCTIONS=SSE4_2` for the Intel control, or RustFFT with default features disabled and feature `sse` for the Rust control. Use seeds 41182–41186 and clamp(1048576 ÷ length, 3, 4096) pairs. For the separate plan trace, create a new RealFftPlanner per length and precision. Record the plan returned by `plan_fft` inside RustFFT’s AVX planner before construction and query both directions’ scratch lengths.
- **Paired rows.** Use one worker and seeds 64329–64333. Shuffle all qualifying Broad lengths and precisions together and randomize build order for each. Time clamp(131072 ÷ length, 3, 512) pairs.
- **Padded rows.** On Intel use one worker and f32. Start with the 69 Broad chirps with widths 32,768 through 49,152. Add widths 65,536, 81,920, 98,304, 131,072, 163,840, 196,608, 262,144 and 327,680. For each width W take L = 3W/4 for powers of two, otherwise 4W/5. At 40%, 65% and 90% of the interval from L to W, take the first eligible full chirp at or above the integer target and the first rectangular chirp at or above two thirds of the target rounded down. Check the selected width. Shuffle cases and the four implementations within each case using seeds 83621–83625. Use clamp(262144 ÷ length, 3, 512) pairs.
- **Larger widths.** Repeat the selection at 43% and 83% of each interval for widths 262,144, 327,680, 393,216, 524,288, 655,360, 786,432, 1,048,576, 1,310,720, 1,572,864 and 2,097,152. Compare only the two Blood builds using seeds 42863–42865.
