# CPU and WebAssembly measurements

See the [v0.4.1 performance report](performance-041.md) for updated CPU, GPU and nonuniform transform comparisons.

The main change on Intel was the choice of four workers for large real grids. On Apple silicon the native scheduling rule stayed the same. WebAssembly avoided unused worker buffers. The [build guide](portability.md) explains how to select a compatible executable and a planner profile.

## Hardware and method

The two machines were a Core Ultra 9 275HX running Linux (Avx2, pinned to logical CPUs 4, 4–5 or 4–7) and an Apple M4 Pro running macOS (Neon, default scheduling). Both used Blood 0.0.22, Clang 23.1.8, O3 with full native LTO, Python 3.15.3 and NumPy 2.5.5. The Rust probes used Rust 1.101.0. Separate release tests with Blood 0.0.23 passed on Linux after changing the workspace pin. All comparisons use 0.0.22.

Prior means [2248615](https://github.com/GuardedAirplane/blood-fft/commit/22486158be96a19b5feb2389203ad05fd71350b7). Build the [suite](../bench/suite/README.md) with `--planner` at **each** revision and put the older `blood.so` in the new build as `baseline.so` to compare Instant with Instant. The ordinary `--baseline` flag builds the older direct plan instead. Use `--suite focus --evict 0 --repeats 3` at worker limits 1, 2 and 4. Serial comparisons interleave backends within a process. Parallel runs isolate backends by process. Reported ranges describe the repeat spread on shared machines.

The single-worker peer table and unseen workloads use the v0.2.0 release build. The other experiments used [2554af6](https://github.com/GuardedAirplane/blood-fft/commit/2554af6a7a253f98c88187133a46e90009d85a21). The release updated the package versions and the saved-choice version marker. Transform kernels and scheduling stayed the same.

A native pair is a warm real forward transform and normalized inverse, with plans and buffers reused. Both precisions are included. The panel additionally checks forward, inverse with a separate input and round trip, input preservation and finite results. Worst peak-relative or relative L2 error across current native Blood entries was below 7.08e−7 for f32 and 3.13e−15 for f64. Limits were 2e−5 and 2e−12.

## Generic x86

On the same modern Intel host, the default generic executable made scalar library calls for fused multiply-add. In the [small consumer described below](#cross-build-evidence), disassembly counted 4,680 call sites to `fma` or `fmaf`. The [unfused build option](portability.md#native-applications) reduced this to zero and passed the full numerical suite. Even a library using hardware FMA internally pays for those calls. These ratios cannot predict older hardware. A CPU without FMA may also pay for software emulation. Older physical CPUs were unavailable.

We interleaved both generic builds and v3 for the 24 individual Focus lengths on one core. Take the median paired warm time ratio over five processes at each length, then the median over lengths. Ranges span process medians. Generic used Portable and v3 used Avx2.

| Precision | Generic fused / v3 | Generic unfused / v3 | Unfused / fused, both generic |
|---|---:|---:|---:|
| f32 | 6.55 (6.52–6.68) | 1.20 (1.12–1.20) | 0.172 (0.171–0.180) |
| f64 | 5.40 (5.23–5.60) | 1.55 (1.52–1.56) | 0.298 (0.280–0.303) |

## Scheduling and resource costs

In development, forcing parallelism with only two workers cost up to 44% on the tested grid shapes at the median of five repeats. Instant keeps the serial path on wide x86 profiles below a four-worker budget. The four-worker results below include both of the large grids in Focus that changed selection. Times are microseconds per pair, with medians and ranges over three processes.

| Intel grid | Precision | Prior | Current | FFTW ESTIMATE | Setup, prior → current | First forward, prior → current |
|---|---|---:|---:|---:|---:|---:|
| 512 × 512 | f32 | 776 (765–855) | 649 (424–2,089) | 345 (320–530) | 80 → 216 | 405 → 758 |
| 512 × 512 | f64 | 1,163 (1,118–1,325) | 885 (747–2,199) | 1,756 (1,331–1,856) | 91 → 360 | 650 → 1,135 |
| 32 × 64 × 128 | f32 | 1,279 (1,270–1,396) | 817 (639–2,299) | 630 (287–700) | 77 → 176 | 595 → 660 |
| 32 × 64 × 128 | f64 | 1,676 (1,650–1,808) | 1,744 (843–3,096) | 637 (411–942) | 65 → 330 | 743 → 809 |

Setup and first forward are medians in µs. All four cases cost more on first use. Warm measurements varied widely, especially for four-worker grids. The f64 three-dimensional grid had a 4% higher median time than before.

A repeat with 48 warm pairs per interval interleaved the two builds in each of five processes. In table order, median paired current / prior ratios were 0.58, 0.70, 0.80 and 0.66 with four threads. Requesting four tasks on just two threads gave 0.83, 0.75, 0.80 and 0.81. This differs from requesting two tasks. The planner only sees the requested limit. Use the actual pool size and measure before changing it.

Across the full panel the median of per-case paired ratios (current / prior) was 1.001, 0.999 and 1.005 on Intel at one, two and four workers. Apple gave 0.999, 0.990 and 0.996. The four-worker panel had 22 cases. Four got more than 3% faster and five more than 3% slower on Intel. On Apple the counts were five and four. The single-worker panel had 64 cases.

Five additional processes per build exercised the 512 × 512 grid with a four-worker limit. Peak RSS includes the Python host and references. On Intel, package energy from RAPL includes other activity, setup, verification and sampling overhead. After warmup each interval timed 512 forwards, 512 independent inverses and 512 pairs. Divide the total package reading by 1,024 for an approximate energy per pair of transforms. No idle subtraction. No Apple energy readings.

| Host | Precision | Median peak MiB, prior → current | Package mJ, prior → current (range) |
|---|---|---:|---:|
| Intel | f32 | 47.82 → 48.27 | 84.4 (82.0–91.4) → 60.1 (45.9–72.8) |
| Intel | f64 | 54.99 → 58.45 | 124.5 (108.2–138.7) → 92.4 (64.6–111.7) |
| Apple | f32 | 66.73 → 66.75 | — |
| Apple | f64 | 74.09 → 74.00 | — |

Both package medians fell in this run. In an earlier development run the f32 median rose from 47.3 to 51.5 mJ. Background load can change even the direction of this comparison. Use a one-worker limit to minimize additional worker storage.

## Native peers

For each shape and precision, take the median of three paired Blood / peer warm time ratios. The table shows the median across shapes with one worker. Below one favors Blood. The same shapes were measured in f32 and f64 for each library. Shape sets differ across libraries. A dash means no measurement. See the [build and layout details](../bench/suite/README.md#adding-comparators).

| Library | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| RealFFT 3.5.1 / RustFFT 6.4.1 | 27 | 0.819 | 0.700 | 0.503 | 0.601 |
| PFFFT 1.3.2 | 19 | 1.174 | 1.043 | 1.148 | 1.063 |
| FFTW 3.3.11 ESTIMATE | 32 | 0.564 | 0.784 | — | — |
| FFTW 3.3.11 MEASURE | 7 | 0.794 | 0.964 | — | — |
| oneMKL 2026.0 | 32 | 1.175 | 0.956 | — | — |
| AOCL-FFTZ 6.0.0 | 32 | 1.063 | 0.812 | — | — |
| CMSIS-DSP 1.18.0 | 7 | — | — | 1.285 | 0.492 |
| Accelerate vDSP | 17 | — | — | 0.855 | 0.549 |

As a noise check, compute the median across shapes separately in each process. For f32 against RealFFT the three process medians ranged from 0.831 to 0.837 on Intel and 0.498 to 0.508 on Apple. The f64 ranges were 0.692–0.710 and 0.596–0.604. Changing the order of the two medians can put the table value outside the process range.

CMSIS-DSP was faster on all seven f32 shapes and Blood on all seven f64 shapes. CMSIS used NEON with inverse scaling in f32 and its f64 path. At 1,024 points in f32, CMSIS took 0.73 µs on Apple versus 0.96 µs for Blood. The median also changed direction with precision for oneMKL and AOCL-FFTZ. AOCL-FFTZ ran separately with its AVX256 ceiling on Intel.

In the earlier four-worker run at `2554af6` on Intel, the median Blood / oneMKL time across 11 shapes was 3.32 for f32 and 2.72 for f64. Blood / FFTW ESTIMATE was 0.86 and 0.78 respectively.

Three Intel f64 comparisons changed direction across processes. The process medians spanned 0.988–1.046 for PFFFT and 0.900–1.013 for FFTW MEASURE at one worker, and 0.755–1.127 for FFTW ESTIMATE at four workers.

No AMD processor, Arm server or embedded device was measured. Arm Performance Libraries was unavailable for a new run. The [earlier ArmPL study](comparisons.md) includes accuracy exclusions.

## Unseen native workloads

Before the draw we fixed the native binaries, policy, prior, hosts, ordering, repeats and criteria. The [draw procedure](../bench/suite/README.md#unseen-validation) excluded development, reference and all earlier draws. A separate validator checked the same commitment on both hosts, reported only aggregates and retired the draw. We repeated validation on fresh draws after adding the optional generic path and after updating the release version. The table reports the final draw.

There were 128 serial lengths and 16 four-worker grids per precision and host. The first eight lengths from each of the two smallest bands supplied the final dimension of grids with 128 and 64 rows respectively. Each process shuffled cases and interleaved current and prior implementations. We required complete numerical and preservation checks for both panels and median paired serial time at most 1.05 times prior Instant per host and precision. Grid timing was descriptive. All gates passed.

| Host | Precision | Serial / prior | Serial / best prior | Grid / prior (process range) | Grid / best prior |
|---|---|---:|---:|---:|---:|
| Intel | f32 | 0.9998 | 1.0040 | 0.637 (0.611–0.643) | 0.640 |
| Intel | f64 | 0.9998 | 1.0055 | 0.643 (0.626–0.776) | 0.644 |
| Apple | f32 | 0.9992 | 1.0028 | 1.002 (0.985–1.005) | 1.003 |
| Apple | f64 | 1.0003 | 1.0043 | 1.002 (0.994–1.004) | 0.995 |

For each shape take the median of five paired ratios against prior Instant, then the median across shapes. The range spans five process medians. Best prior instead divides the current median time by the smallest prior median across Instant, portable and eligible compact rows, or across one and four workers for grids. This selection favors the prior and can amplify noise. All 32 Intel grid comparisons exceeded a 3% time saving. Worst peak or L2 error across the two panels was below 1.01e−6 and 7.32e−15 in f32 and f64 respectively.

## WebAssembly and size

Use the [host timer](../scripts/wasm.py) with Node 26.15.1 and Bun 1.5.0. The [14 lengths](../bench/wasm.mjs) span 32 through 65,536. Each [bulk call](../bench/wasm.blood.in) includes one plan, buffer setup and repeated pairs on a shifted impulse. The clock runs outside the module. Two warmup passes precede five timed passes in rotating order. For each process take the median paired time ratio per length and then across lengths. Shown are medians and ranges of five process results for SIMD128 / scalar on identical hardware.

| Engine | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|
| Node | 0.317 (0.315–0.321) | 0.526 (0.501–0.533) | 0.278 (0.277–0.279) | 0.441 (0.438–0.448) |
| Bun | 0.426 (0.421–0.427) | 0.596 (0.592–0.613) | 0.229 (0.228–0.231) | 0.402 (0.400–0.406) |

SIMD was already available in the prior version. Across these groups, median current / prior SIMD times ranged from 0.993 to 1.001. An earlier change to the f64 conjugate arithmetic cost 6.4% at the median on Intel Node and was dropped. No browser or threaded WebAssembly timing is implied.

In Node, constructing a 512 × 512 f64 `ParallelPlan` with four workers used 2,141,136 bytes versus 6,451,256 before, measured by the change in `std.perf.heap_bytes()` around construction. This counts allocated bytes, excluding caller buffers. The one-worker result was 2,141,136 bytes in both versions. SIMD and scalar agreed.

[Stripped clients](../scripts/footprint.py) used O3 with full native or thin WASI LTO. Compact f32 / f64 sizes held at 97,888 / 98,592 bytes on Intel, 134,224 each on Apple and 24,584 / 29,278 on WASI. WASI f32 Plan fell from 169,851 to 168,467 bytes. The WASI f64 ParallelPlan client fell from 355,981 to 352,939 bytes. The separate f32 halves keep code small without a clear speed gain. Shipping both WebAssembly variants costs additional storage.

## Cross-build evidence

Both Intel and Apple passed 6,840 downstream comparisons per build with the default target and with `BLOOD_CPU=generic python3 scripts/reference.py`. On Intel, Node and Bun passed 6,840 each for both WebAssembly builds. With Bun SIMD disabled, automatic selection loaded the scalar module and passed again. A smaller consumer checked forward bins against the shifted impulse formula and inverse samples against an independent sinusoid in both precisions at 13 lengths from 2 through 4,096. It also checked grid selection and ran as SIMD and scalar WASI in Node.

| Target | Evidence and limits |
|---|---|
| x86-64 | The GCC selector chose generic under QEMU 11.1.4 Conroe, Nehalem, Sandy Bridge and `max` with XSAVE, AVX2, BMI2, FMA or F16C separately masked. It chose v3 for Haswell, EPYC and unmasked `max`. The selected consumer passed in each model. QEMU omitted some requested EPYC features. |
| AVX-512 | v4 compiled with ZMM instructions. QEMU `max` lacked v4 and a forced v4 development run faulted. No v4 execution pass. |
| Linux arm64 | Generic Blood LLVM IR compiled with Clang for Armv8-A passed on emulated Cortex-A53 and A76. An experimental `-march=armv8-a+sve -msve-vector-bits=256` build passed with a 256-bit emulated vector length. Arithmetic remained mostly NEON. Disassembly showed 42 scalable multiplies or multiply-adds versus 3,230 NEON vector multiply-adds. This fixed-width experiment requires matching hardware and OS settings. |
| RISC-V | Blood 0.0.22 rejected a direct riscv64 target. For an experiment only, we retargeted generic Linux x86 LLVM IR, removing the x86 CPU attribute and pause hint. Clang built RV64GC and RV64GCV objects. QEMU passed without V on the scalar build and at VLEN 128, 256 and 512 on the vector build. Disassembly showed vector floating-point arithmetic. |

The experimental Linux cross-links used static musl via Zig 0.17.1. Retargeting IR does not validate a platform ABI, threading, signals or the runtime in general. Use supported Blood targets for deployment. No speed claim comes from compilation or emulation.
