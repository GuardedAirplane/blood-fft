# CPU scheduling and real FFT throughput

For v0.4.2, see [row and batch throughput](row-performance.md).

The [planner](real-plans.md) chooses a schedule once. At short power-of-two lengths, the cost of converting between real samples, split complex vectors and interleaved outputs is comparable to the cost of the butterflies. With a longer row the same conversion can pay for itself by letting the middle stages process more samples per instruction.

[Stockham](../fft/real/stockham.blood) treats every fourth sample as a real sequence. It alternates two buffers, retains only independent frequencies and writes the final bins in order. This avoids a digit permutation and a separate real unpacking pass. Inverse scaling precedes the potentially large sums. This path trades more scratch traffic for simpler opening and closing passes.

- On AArch64 a four-lane f32 packet fits a NEON register. Stockham covers binary rows of at least 128 points and at most 32 KiB of input. The two row buffers and rotations together occupy at most 96 KiB of element storage.
- Wide x86 profiles switched back to the packed path above 512 f32 or 1,024 f64 samples in these measurements. It processes eight floats or four doubles per vector. An eight-float packet can do twice the work of the four-float implementation for a similar instruction count. Since then, eight-lane Stockham kernels have raised the f32 limit to 2,048 outside macOS.
- These are empirical crossovers on two machines. A different Arm core can have a smaller cache. [Override the schedule](portability.md#automatic-scheduling) when needed. A profile does not enable new instructions. Split products, WebAssembly and the portable profile skip Stockham. The compact power-of-two constructor stays on the packed path.

## Paired whole transforms

This experiment isolates the binary scheduling change before the later odd-length optimization. One worker, warm real forward and normalized inverse, reused plan, no eviction. Blood 0.0.23 with safety checks, O3 and full LTO, Clang 23.1.8, Rust 1.101.0. The Intel Core Ultra 9 275HX ran on one Linux P-core with fixed affinity. The Apple M4 Pro used default macOS scheduling. Each cell is the median over lengths of the median of 15 paired time ratios. **Below 1 favors the new plan.** The eight lengths double from 128 to 16,384. CMSIS covers the first six through 4,096.

| Blood time divided by | Lengths | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| Previous explicit host schedule, before Stockham, rebuilt with 0.0.23 | 8 | 0.992 | 0.928 | 0.846 | 0.829 |
| RealFFT 3.5.1 / RustFFT 6.4.1 | 8 | 0.681 | 0.624 | 0.452 | 0.528 |
| PFFFT 1.3.2 | 8 | 0.898 | 0.798 | 0.865 | 0.809 |
| CMSIS-DSP 1.18.0 | 6 | — | — | 0.981 | 0.372 |

The f32 medians hide losses. The intervals below are the first and third quartiles across repetitions. They describe the spread, without a claim of statistical significance.

| N | Intel ns/pair | Intel / PFFFT | Apple ns/pair | Apple / CMSIS |
|---:|---:|---:|---:|---:|
| 128 | 88.2 | 0.817 [0.801–0.832] | 85.2 | 1.038 [1.030–1.040] |
| 256 | 186.7 | 1.021 [0.994–1.046] | 169.8 | 0.974 [0.971–0.979] |
| 512 | 383.0 | 1.011 [0.984–1.020] | 334.7 | 0.976 [0.974–0.983] |
| 1,024 | 774.2 | 1.006 [0.982–1.018] | 743.7 | 1.007 [1.003–1.012] |
| 2,048 | 1,647.0 | 0.934 [0.920–0.941] | 1,542.1 | 0.982 [0.978–0.983] |
| 4,096 | 3,462.6 | 0.863 [0.848–0.876] | 3,435.1 | 0.980 [0.975–0.995] |
| 8,192 | 7,673.3 | 0.475 [0.472–0.481] | 7,481.6 | — |
| 16,384 | 18,858.2 | 0.510 [0.503–0.526] | 20,279.9 | — |

Each repetition shuffles the shapes and implementations, uses the same input for each library and times 4,194,304 / N pairs. The probes also check forward and inverse separately. The largest Blood peak-relative or relative L2 error in this panel was below 3.85e-7 in f32 and 9.38e-16 in f64. No slow repetitions were removed. Median thread CPU time divided by wall time for each Blood trial group was at least 0.995 on Intel and 0.998 on Apple. That ratio includes setup and validation. It can reveal descheduling, but shared caches, bandwidth, clock changes and core migration can still affect timings. The [broader workloads](performance-041.md) include many lengths outside this experiment.

## Where the time goes

Separate timer samples of the instruction pointer were mapped to symbols in the release probes. Counts below include only samples in the probe and cover the whole trial including the separate forward and inverse loops. Inlining and timer resolution limit attribution to specific instructions.

| f32 row | Intel | Apple |
|---|---|---|
| 512 | 810 of 1,622 samples in lane_start and lane_finish (50%) | 121 of 270 (45%) in those routines |
| 4,096 | 1,151 of 1,666 (69%) in wide_forward and wide_inverse, including their inlined work. The other 515 were in the two stage routines. | 134 of 368 (36%) in lane_start and lane_finish |
| 997 | 274 of 1,655 (17%) in smooth_transform | 67 of 283 (24%) in apply_filter |

The prime case goes through convolution. A faster real power-of-two opening alone cannot fix its cost. See [prime and composite paths](fft-costs.md).

## Arithmetic and data traffic

To separate arithmetic throughput from data motion, we timed the library's four-lane **join** and eight-lane **split4** in isolation. These are radix-four passes in the packed implementation. These rates cover only that building block. The isolated input stays zero to avoid overflow over millions of iterations. Rotations vary across the span. Disassembly confirms that the computations remain.

The f32 loop contains 22 vector adds, subtracts or multiplies and six fused operations, or 34 FLOPs per lane. The eight-lane Intel loop has 54 instructions and the four-lane Apple loop has 46. Each has one loop branch, no vector stack references and no lane permutations in the loop. For example, the following instructions implement a complex product in the release builds.

```text
Intel, AT&T syntax                     Apple, AArch64
vmulps       %ymm4, %ymm2, %ymm8       fmul.4s v16, v4, v7
vfnmadd231ps %ymm5, %ymm3, %ymm8       fmls.4s v16, v5, v6
vmulps       %ymm4, %ymm3, %ymm3       fmul.4s v4, v4, v6
vfmadd231ps  %ymm5, %ymm2, %ymm3       fmla.4s v4, v5, v7
```

One iteration reads four complex inputs and three complex factors and writes four complex outputs in place. This touches 14 distinct vectors and transfers 22 vectors at the register boundary. The arithmetic intensity is 34 / 88 FLOPs per byte for f32 and 34 / 176 for f64. Actual traffic to DRAM depends on cache reuse.

For an ideal all-FMA loop, two 256-bit instructions per cycle × eight f32 lanes × two operations × [5.4 GHz maximum turbo](https://www.intel.com/content/www/us/en/products/sku/242293/intel-core-ultra-9-processor-275hx-36m-cache-up-to-5-40-ghz/specifications.html) gives 172.8 GFLOP/s on one Intel P-core, or 86.4 in f64. The [Arrow Lake P FMA throughput](https://uops.info/html-instr/VFMADD231PS_YMM_YMM_YMM.html) is for independent operations. [Adds use different ports](https://uops.info/html-instr/VADDPS_YMM_YMM_YMM.html). The all-FMA rate cannot predict the exact mixed instruction throughput or sustained clock. Apple lists [273 GB/s for the chip](https://support.apple.com/en-us/121555). We use measured single-thread rates on that machine.

The calibration uses twelve independent vector FMA accumulators and a separate stream with seven reads and four writes per iteration. Reported rates are medians of nine repetitions after one warm-up. GB/s is decimal. The stream columns refer to approximate working set sizes.

| Host | Type | FMA GFLOP/s | 32 KiB GB/s | 128 KiB GB/s | 512 KiB GB/s | 256 MiB GB/s |
|---|---|---:|---:|---:|---:|---:|
| Intel | f32 | 148.0 | 411 | 205 | 178 | 30 |
| Intel | f64 | 74.9 | 416 | 224 | 185 | 30 |
| Apple | f32 | 90.5 | 247 | 253 | 144 | 129 |
| Apple | f64 | 44.7 | 244 | 253 | 143 | 135 |

A useful reference is `min(measured FMA rate, intensity × stream rate)`. For the 28 KiB f32 pass use the nearby 32 KiB stream. This gives about 148 GFLOP/s on Intel and 90.5 on Apple. The measured passes reach 98% and 82% of those references. These are empirical calibrations. Different addressing and prefetch patterns let a pass exceed the corresponding stream estimate, as at 448 KiB on Intel. Neither number is a hard ceiling.

| Radix-four pass | 28 KiB GFLOP/s | 112 KiB GFLOP/s | 448 KiB GFLOP/s |
|---|---:|---:|---:|
| Intel, eight f32 lanes | 144.6 | 99.0 | 83.9 |
| Intel, four f64 lanes | 69.6 | 48.3 | 40.1 |
| Apple, four f32 lanes | 74.4 | 74.9 | 54.4 |
| Apple, four f64 lanes | 37.5 | 37.3 | 25.4 |

The small Intel pass is already close to the arithmetic reference. Reducing layout work or keeping more of a row in cache has more potential than saving an isolated multiply there. For the 28 KiB f32 pass the four-lane Intel loop processes about 73 GFLOP/s against 145 for eight lanes. Increasing the working set to 112 KiB cuts the eight-lane result by nearly a third. The four-lane Apple result remains near its small working-set rate through that range.

## A code generation limit in Blood 0.0.23

The [four-lane load, store and transpose](../fft/real/single/lib.blood) use scalar lanes to express the transformations. The [Blood 0.0.23 f32x4 API](https://github.com/anomalyco/blood/blob/v0.0.23/std/simd.blood#L724-L765) exposes construction and lane extraction. It lacks a two-input constant-mask shuffle and a checked interleaved complex load/store. Even when the input bounds are proved, the compiler has to rediscover the whole permutation. In a separate earlier Intel experiment, reducing retired instructions by 6% and branches by 23% with extra contracts and vectorized twiddles left the 4,096-point pair time nearly unchanged (+0.4%). A count of proved checks is a poor substitute for inspecting the resulting loop.

To test this explanation we compared two **diagnostic** builds using the same Blood 0.0.23 output and link pipeline. One passed through unchanged. In the other we changed only the successful f32 gather and scatter blocks and the four-vector transpose in LLVM IR. We retained the boundary checks and FFT arithmetic. Loading eight adjacent floats with four-byte alignment, selecting lanes [0, 2, 4, 6] and [1, 3, 5, 7], reversing that operation for stores and using two levels of fixed shuffles for transpose made the data movement explicit.

On Apple, the disassembled lane_start loop went from 129 to 108 instructions and from two vector stack references to zero. The lane_finish loop went from 114 to 106. Both kept nine branch instructions. The test used Clang 23.1.8 with full LTO on Linux and linked LLVM bitcode followed by Clang O3 on macOS. The control can differ from an ordinary Blood build.

| f32, 15 paired repetitions | Intel | Apple |
|---|---:|---:|
| Diagnostic / matched control, median of eight lengths | 0.908 | 0.939 |
| Diagnostic / PFFFT, lengths with lower median time | 8 of 8 | 8 of 8 |
| Diagnostic / CMSIS, lengths with lower median time | — | 6 of 6 |
| Ordinary build / PFFFT, lengths with lower median time in the original run | 5 of 8 | 8 of 8 |
| Ordinary build / CMSIS, lengths with lower median time in the original run | — | 4 of 6 |

The modified probes passed the same numerical gates. The diagnostic isolates the combined effect of three layout operations. It does not establish that a compiler change alone could close gaps on arbitrary lengths or with multiple workers. The library uses checked Blood throughout. It includes no IR rewriting or custom compiler.

### SIMD status in Blood 0.0.28

The [upstream request](https://github.com/anomalyco/blood/issues/5862#issuecomment-8102488958) covers the two-vector shuffle and the interleaved complex loads and stores used by Blood FFT. The [0.0.28 library](https://github.com/anomalyco/blood/blob/v0.0.28/std/simd.blood#L1002-L1090) still has no direct floating-point operations for these permutations. You can check the installed compiler with `blood map std.simd.f32x4 std.simd.f32x8 std.simd.f64x4 --names --all`. The same 75 names appeared on 0.0.25, 0.0.26 and 0.0.28.

The [eight-lane f32 transpose](../fft/real/single/wide.blood) works around one part of the problem. Each half of a vector holds four lanes. The first step interleaves pairs of rows and flips their signs. The second interleaves pairs of those results and restores the signs. With the sign changes in place, the Intel build used vector unpack instructions for both steps. Without them it combined the steps into a longer sequence of broadcasts and blends. [A regression test](../fft/real/single/tests.blood) checks every output lane by its bits, including positive and negative zero.

We isolated this change on the Intel host used for the [four-worker comparison](parallel-028.md). With the workaround at **1.00×**, the same build without the sign flips took **1.05×** at the median across 24 f32 batch shapes. The workaround reduced time on 22 shapes and increased it on 8 × 4,096 and 64 × 512. This test covers a different set of transforms from the four-lane diagnostic above.

For this comparison, cross row lengths 128, 256, 512, 1,024, 2,048 and 4,096 with totals of 32,768, 65,536, 262,144 and 1,048,576 samples. Use the same Instant probes and CPU affinity as the four-worker comparison. In the control remove the four input and four output negations in `transpose_halves`. Use five repeats with shuffled shapes, rotating the build order between repeats. Time `max(8, 4194304 / total)` forward and normalized inverse pairs per interval and take the median of the paired ratios per shape.

## Four-bin rotations for odd real rows

The first Broad run with automatic scheduling had 234 Apple f32 lengths over 3% slower than the previous explicit schedule. Of the 126 that crossed that threshold in all three processes, 125 were odd. We inspected the code before attributing the change to a particular kernel. At 895 and 1,369 points the [rectangular chirp](../fft/real/mixed.blood) still multiplied one complex pair per iteration on both builds. The original source of the timing change remains uncertain.

On AArch64 that loop used `fmul.2s`, `rev64.2s` and a lane move to form one complex result. The new loop gathers four adjacent values, multiplies their real and imaginary vectors using `fmul.4s` and `fmla.4s`, and interleaves the results with `zip1.4s` and `zip2.4s`. It handles DC separately on inverse, normalizes before multiplying and leaves a scalar tail. The compiler still emits individual lane moves and temporary stores. The new path applies to f32 builds with fused products. Double precision stayed on the scalar path after an exploratory trial showed little change.

We repeated all 572 odd composite lengths above 31 in Broad with at least one prime factor above 31. That includes lengths that use other algorithms. The table compares the new build to the automatic schedule before the rotation change. Times include both full transforms. Counts use a 3% cutoff. Ranges cover the five seed medians.

| Host | f32 ratio [range] | Faster / slower | f64 ratio [range] | Faster / slower |
|---|---:|---:|---:|---:|
| Intel | 0.976 [0.969–0.970] | 273 / 5 | 1.000 [0.998–1.001] | 6 / 14 |
| Apple | 0.989 [0.980–0.984] | 238 / 3 | 1.001 [1.000–1.001] | 0 / 3 |

At 895 points, the median f32 pair on the M4 Pro fell from 6,247 to 5,710 ns. The earlier explicit schedule took 6,050 ns. At 1,369 points the corresponding times were 10,066, 9,241 and 9,706 ns. These examples came from the slow group and should not be used to estimate typical gains.

To repeat, use the [suite adapter](../bench/suite/run.py) with one worker. Start with [Broad](../bench/suite/cases.py) in ascending order and both precisions per length. Shuffle that list in place five times with Python random seeds 85213–85217. At each iteration use input seed 65102 plus the zero-based iteration, randomize the three builds per shape, and run floor(65536 / N) pairs clamped to 8–384. The overall ratio takes medians per shape first. A median taken in the opposite order can fall outside the reported range.

## Wider workloads on 0.0.23

The v0.4.1 Focus results and the Broad run below include both automatic scheduling and the odd-length optimization. These are development workloads. Each panel used three repetitions per worker count, warm pairs, no eviction and default wait policies. Each repetition used fresh processes, isolating competing runtimes at four workers. The Intel runs used CPU 4 or CPUs 4–7. Some verification and size builds overlapped on CPUs 16–21, so shared cache, power and memory contention are possible. Apple used default scheduling. For each shape, take the median of three paired ratios, then the median across shapes. Ranges are the minimum and maximum of the three process medians. The 3% cutoff is descriptive. Broad includes 2,323 lengths per precision. No peer failed an accuracy gate in these reruns.

| Host | Type | Blood / RealFFT [process range] | Over 3% slower | Blood / previous explicit schedule [process range] | Over 3% slower |
|---|---|---:|---:|---:|---:|
| Intel | f32 | 0.668 [0.658–0.675] | 177 | 0.999 [0.997–0.999] | 157 |
| Intel | f64 | 0.566 [0.565–0.569] | 114 | 0.999 [0.999–0.999] | 202 |
| Apple | f32 | 0.330 [0.330–0.330] | 54 | 0.998 [0.997–1.000] | 35 |
| Apple | f64 | 0.435 [0.435–0.436] | 87 | 1.001 [1.000–1.001] | 46 |

The median against the previous explicit schedule remains close to one. The number of Apple f32 lengths more than 3% slower than that baseline fell from 234 to 35. In three cases the difference exceeded 3% in all three processes. The two runs were separate. The paired odd-row experiment above provides a closer comparison. See the [earlier panel](performance-041.md) for results against the released v0.4.0 on Blood 0.0.22.

The one-worker Focus medians include individual losses. Blood was faster than PFFFT on 13/19 and 15/19 matched Intel cases and 13/19 and 15/19 Apple cases (f32 and f64). On Apple, the f32 CMSIS result was 5/7. On Intel, Blood beat oneMKL on 15/32 f32 cases, with Blood / oneMKL process medians ranging from 0.996 to 1.068. With four workers available, the 11 Intel cases took 1.91× / 2.02× oneMKL time (f32 / f64). On Apple with four workers, Blood beat FFTW MEASURE on 2/3 matched f64 cases, with a median ratio of 0.971 and process medians ranging from 0.850 to 1.027. These results do not support a claim of universal parity.

A separate four-worker repeat ran the same 11 shapes nine times without concurrent verification jobs from this project. We randomized the order of the builds, ran each in its own fresh process and used the same input, pair counts and affinity as Focus. Compared with the previous explicit schedule, the median ratios were 1.002 and 1.008 on Intel, 0.997 and 0.990 on Apple (f32 and f64). For the Intel 16 × 997 f64 batch alone, the ratios ranged from 0.591 to 1.166 with a median of 1.033. Timing differences of a few percent here are inconclusive. Against oneMKL the overall Intel ratios remained high at 2.176 [1.476–2.307] and 2.131 [1.701–2.203].

### Size and verification

The full check passed 55 workspace tests each in release, ASan and UBSan on both native hosts. The reference run passed 6,840 comparisons on each host and in each scalar and SIMD128 run on Node and Bun.

Stripped executable sizes in bytes from [the client probe](../scripts/footprint.py), before and after the new scheduling paths, both compiled with Blood 0.0.23. The input length is 1,024. A fixed-length constructor keeps the compact implementation available.

| Target | General f32 | General f64 | PowerOfTwoPlan f32 / f64, unchanged |
|---|---:|---:|---:|
| Intel Linux | 298,560 → 323,768 | 280,272 → 308,856 | 103,648 / 104,048 |
| Apple arm64 | 282,208 → 298,704 | 282,208 → 298,688 | 134,352 / 134,352 |
| WASI | 255,919 → 274,775 | 308,398 → 334,121 | 20,675 / 23,554 |

The proof command below reported 3,731 proved and 893 checked operations. Blood proved the bounds of the f32 rectangular chirp’s SIMD load and store. Some scalar tail indices still require checks. The profile skipped 18 non-closed functions and reported no checked body for 78 of 569 definitions. Counts cover the selected sources only. Isolated state and property testing with the matching verify dependency passed 26 tests and 14 seeded suites of 512 cases each.

## Reproducing the measurements

From the project root, with [the development tools](real-plans.md#development) and a native Clang that supports vector extensions, run the following on an AVX2/FMA x86-64 or AArch64 machine. Use the same affinity for the compiler probes and transforms. For example, prefix each timed command with `taskset -c 4` on Linux after identifying a suitable P-core. Use default scheduling on macOS.

```bash
work=$(mktemp -d)
flag=-march=native
case "$(uname -m)" in arm64|aarch64) flag=-mcpu=native ;; esac
clang++ -O3 -std=c++17 "$flag" bench/roofline/calibrate.cpp -o "$work/calibrate"
"$work/calibrate"
python3 bench/roofline/stages.py "$work/stages"
llvm-objdump -d --no-show-raw-insn "$work/stages/stage.so"
blood profile --prove fft/cpu.blood fft/real/stockham.blood fft/real/single/stockham.blood \
  fft/real/plan.blood fft/real/planner.blood fft/real/grid.blood \
  fft/real/mixed.blood fft/real/single/mixed.blood fft/real/lib.blood fft/real/single/lib.blood
export CARGO_TARGET_DIR="$work/target"
python3 bench/suite/build.py "$work/build" --planner
python3 bench/roofline/pairs.py "$work/build" "$work/pairs.jsonl"
```

Add [optional comparators](../bench/suite/README.md#adding-comparators) to the build command for PFFFT and, on Arm, CMSIS. The script records each library's warm pair time, correctness, CPU and elapsed times. Match rows by repeat, precision and length. Changing the set of peers changes the randomized order. A second 15-repetition run with the checked-in script gave 0.890 for Intel f32 against PFFFT and 0.986 for Apple f32 against CMSIS. The 1,024-point Intel ratio moved from 1.006 to 0.999. The 128-point Apple ratio stayed above one at 1.040.

The stage tool appends benchmark-only entry points to a temporary copy. It times 4,194,304 inner iterations per repetition, excludes allocation and table construction, and reports the median of the last nine repetitions. CPU/wall includes construction. The calibration prints all ten repetitions starting at zero. Keep the two diagnostics separate from elapsed time for the public API. The IR substitution experiment above requires compiler instrumentation and is excluded from these commands.
