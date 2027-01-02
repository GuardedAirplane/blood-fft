# Native real FFT comparisons

Run from the repository root. The Blood packages do not import any benchmark code. Use a fresh local directory outside the checkout. Keep the raw files, binary hashes and build log together. [Results and limits](../../docs/comparisons.md) describe the reference runs. The original [pair and grid fixtures](../../BENCHMARKS.md) remain available.

## Quick start

Use Blood 0.0.28, Rust 1.101.0, Python 3 with NumPy and the native tools in [the test instructions](../../docs/real-plans.md#development). Every build includes Blood and RealFFT/RustFFT. Only add comparators you have installed. The optional probes need C and C++17 compilers.

```bash
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/target"
./check-work.sh
python3 bench/suite/build.py "$work/base"
python3 bench/suite/run.py "$work/base" "$work/smoke" --repeats 1
python3 bench/suite/report.py "$work/smoke"
```

`build.py` creates a downstream Blood workspace, builds with O3 and full LTO, and reuses the locked Rust build with native CPU features and thin LTO. C and C++ default to `cc` and `c++` with O3, PIC and the native CPU. Set `CC` and `CXX` to individual compiler paths to override them. The loadable probes have a `.so` suffix on both platforms. Keep their build directory and external installations in place until the run finishes. Never copy native builds between CPUs.

## Adding comparators

Use the upstream distributions. These commands assume Bash and point at the versions measured here. Keep vendor libraries and headers outside Git. Check the resulting links with `ldd` on Linux or `otool -L` on macOS, especially when you have multiple FFTW providers. Never preload another FFTW implementation.

```bash
git clone https://github.com/mreineck/pocketfft.git "$work/pocket"
git -C "$work/pocket" checkout 2b80f5e8f323e5c5f5aa8f4f579265d9c364728d
git clone --depth 1 --branch v1.3.2 https://github.com/marton78/pffft.git "$work/pffft"
portable=(--pocket "$work/pocket" --pffft "$work/pffft")

# Intel Linux with FFTW 3.3.11 and oneAPI 2026.0 installed
python3 bench/suite/build.py "$work/intel" "${portable[@]}" \
  --fftw /usr --mkl /opt/intel/oneapi/mkl/latest

# Apple silicon with a local FFTW build and the macOS SDK
python3 bench/suite/build.py "$work/apple" "${portable[@]}" \
  --fftw "$work/fftw" --vdsp
```

For [FFTW](https://www.fftw.org/download.html) supply both precisions with pthreads. For v0.4.1 on Apple silicon we used the 3.3.11 source archive (SHA-256 `5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1`). Unpack into `$work` and build twice. Leave the FMA preference at its default on this target, as recommended in FFTW’s NEON header.

```bash
for precision in double float; do
  mkdir "$work/$precision"
  (cd "$work/$precision" || exit
   flags=()
   if [[ $precision == float ]]; then flags+=(--enable-float); fi
   ../fftw-3.3.11/configure --prefix="$work/fftw" --enable-neon \
     --enable-threads --disable-fortran --disable-doc --with-pic \
     CC=clang CFLAGS="-O3 -mcpu=native" "${flags[@]}" &&
   make -j8 && make install)
done
```

Use separate builds for the vendor FFTW compatibility interfaces. They share API names and sometimes library names. Each build includes the same two baselines. Run the same panels on each, retaining separate output directories.

- [Arm Performance Libraries](https://developer.arm.com/Tools%20and%20Software/Arm%20Performance%20Libraries) 26.07 uses `--armpl "$ARMPL_DIR"` with the LP64 OpenMP library and its matching OpenMP runtime in `lib`. Follow the vendor's installation and license terms.
- [AOCL-FFTZ](https://github.com/amd/aocl-fftz/tree/6.0.0) 6.0.0 uses `--fftz "$work/z"`. From its sources use `cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$work/z" -DCMAKE_BUILD_TYPE=Release -DENABLE_MULTI_THREADING=ON -DBUILD_THIRD_PARTY_WRAPPERS=ON -DENABLE_STRICT_WARNINGS=OFF -DENABLE_INSTRUCTIONS_UPTO=AVX256` then `cmake --build build --target install -j6`. We used GCC 16.2.1 on AVX2 hardware. Select the appropriate instruction ceiling on other CPUs. This wrapper uses its own planner.
- [AOCL-FFTW](https://github.com/amd/amd-fftw/tree/6.0.0) 6.0.0 uses `--aocl "$work/aocl"`. Build both precisions as for FFTW above with `--prefix="$work/aocl" --enable-sse2 --enable-avx --enable-avx2 --enable-amd-opt --enable-dynamic-dispatcher --enable-threads --enable-shared --disable-static --disable-fortran --disable-doc CC=clang CFLAGS="-O3 -march=native"`, adding `--enable-float --enable-sse` for f32. Use the configure script from this distribution.
- [CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP/tree/v1.18.0) 1.18.0 uses `--cmsis "$work/cmsis"`. From the source tree use `cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$work/cmsis" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DHOST=ON -DDISABLEFLOAT16=ON -DCMAKE_C_FLAGS_RELEASE="-O3 -ffast-math -march=native"` then `cmake --build build -j6 && cmake --install build`. On AArch64 use `-mcpu=native` and `-DNEON=ON` with RIFFT scaling enabled. The Apple build passed `-DCMSIS_NE10_DSP_RIFFT_SCALING` to the C compiler for both the CMSIS and Ne10 objects. The wrapper expects exactly that ABI. The Arm run used the matching transform and table objects only. Both runs used static initialization for powers of two from 32 through 4,096. No embedded target is emulated.

## Measurements

```bash
probes="$work/intel"     # or another build above
mkdir "$work/run"
for panel in broad focus memory; do
  dir="$work/run/$panel"
  taskset -c 4 python3 bench/suite/run.py "$probes" "$dir" --suite "$panel"
  python3 bench/suite/report.py "$dir"
done
for w in 2 4; do
  dir="$work/run/focus$w"
  taskset -c "4-$((3+w))" python3 bench/suite/run.py "$probes" "$dir" --suite focus --workers "$w"
  python3 bench/suite/report.py "$dir"
done
```

Replace the CPU numbers with allowed cores of the same type, or remove `taskset` on macOS. Run on an otherwise quiet machine. Avoid simultaneous benchmark processes. Use `--repeats N` for more independent processes, `--evict MiB` to change the pressure buffer, or zero to disable eviction. In a diagnostic campaign add `--record-rejections` to retain finite peer errors above tolerance, including those seen with ArmPL. Every such failure excludes the whole peer case from reports. Blood failures, changed inputs, nonfinite values and native errors stop the run.

`--scale N` multiplies the calls in each of the three bulk intervals (forward, inverse and pair) by N, for every library. First calls and individually timed calls stay the same. Use `--scale 40` with two through four workers. Each repeat starts a new process and a new set of worker threads, which need a few milliseconds to spread out over the cores. At the default of 1, small parallel workloads mostly measure that start-up and change with the load on the machine.

Build with `--team` to also time this checkout on [`fft.team`](../../docs/real-plans.md#keeping-workers-awake). It appears as a separate `team` backend with two through four workers, next to `blood` with the default pool. `report.py --against team` then puts the team in the numerator of every ratio in place of the pool. The report prints each library’s median time relative to that backend, with the number of cases more than 3% faster and slower.

- **Smoke** checks the wiring, including a shifted impulse and a closed-form inverse with DC, a sine and, for even lengths, Nyquist. Batches and grids use the same random reference as the larger runs.
- **Broad** covers lengths 1–2,048, 256 fixed draws from 2,049–32,767 and the anchors in [cases.py](cases.py), deduplicated. The low lengths are deliberately dense. Each bulk interval uses `clamp(8192 // real_points, 2, 4096)` calls. Use it to locate difficult cases. Remeasure short or noisy intervals before making a decision.
- **Focus** raises the numerator to 1,048,576. The serial set includes audio frames, primes, powers through 2²⁰, mixed factors, batches and 2-D/3-D grids. Worker budgets of two through four select the large binary rows and all the batches and grids. Add FFTW MEASURE at 480, 997, 1,024, 4,096, 65,536, batch 8×480 and grid 256×256 where included. No wisdom is shared. The rest use ESTIMATE. The native plan timers include construction of both directions, required scratch, temporary planning storage and resetting FFTW wisdom. The measured planner uses initialized, disposable arrays. Explicit FFTW thread initialization is timed. Blood enters the pool provider before starting the setup clock. Lazy worker startup can appear in first use. The timers exclude caller buffers and teardown. PocketFFT has no explicit planning API here. Its setup time measures layout construction, and its first call may build or retrieve a plan from the eight-entry cache.
- **Paired** covers the 448 lengths from `paired_rows()` with factors from 11 through 31. Each warm interval takes `max(3, 65536 // length)` iterations with one worker.
- **Batch** crosses five binary row lengths (256–4,096) with six total input sizes (32,768–1,048,576 real samples). Each warm interval takes `max(4, 2097152 // samples)` iterations. To exercise the parallel planner use `--suite batch --workers 4` with the same affinity as Focus.
- **Scheduling** uses the Batch timing loop with eight row lengths from 64 to 8,192 and three totals of 32,768, 65,536 and 131,072 real samples, rounded up to whole rows. Run `--suite scheduling` with `--workers 2`, `3` and `4` on the same number of cores. Build both Blood versions with `--planner` to compare the automatic choices. Some cases exercise the serial fallback. The existing Batch and Focus panels are unchanged.
- **Memory** starts a fresh process per backend, precision and repeat for a 2²⁰ row. Report peak process RSS in bytes including Python, reference arrays, loaded code and validation. This is neither a plan allocation count nor an incremental memory estimate.

Each serial repeat shuffles cases and interleaves native backends within a case. At two through four workers, each backend runs its shuffled case list in a separate process. Shuffle the backend order across repeats and let each process exit before starting the next. This keeps idle worker pools from contending for the measured cores. Clear inherited `OMP_WAIT_POLICY` and `KMP_BLOCKTIME` to use the runtimes’ default waiting policies. Parallel comparisons pair by repeat, with more time between peers than in the serial case. The same seeded, finite, contiguous inputs go to all peers, with no input drift. Timing takes place inside the compiled loop. Use the standard real DFT with negative forward sign, no forward scale and a normalized inverse. The inverse divisor is the transformed size, excluding the batch count. Both directions preserve their source. A pair materializes the full forward result before inversion. The public layout is row-major, scalar stride one, interleaved complex bins with complex stride one and row distances `n` and `n//2 + 1`. Only the last axis shortens. There are no external non-unit sample strides. Internal grid strides, destructive-input copies, endpoint packing, split/interleaved conversion and normalization are charged to execution. The scalar FFI conversion of Blood's native complex arrays is outside timing. Reuse explicit scratch. Library-internal allocations and task scheduling remain timed.

Blood uses `Plan`, its parallel methods for large rows, `ParallelPlan.batch` and serial or parallel grid plans. RealFFT uses scratch-taking calls and copies each row. FFTW uses many-transform plans, input preservation on rows and a scratch copy for destructive multidimensional c2r. oneMKL uses separate out-of-place DFTI descriptors with explicit real and complex strides. PocketFFT uses its native multidimensional API. PFFFT uses ordered real transforms. vDSP uses real split DFT setups and corrects the factor of two on forward. The latter two and CMSIS-DSP unpack Nyquist from the DC imaginary slot. Those three and RealFFT are serial row/batch adapters. PocketFFT parallelism is limited here to grids and batches. Worker counts are budgets, with Blood, FFTW, MKL, OpenMP and PocketFFT set explicitly. Libraries may use fewer lanes. Unsupported cases carry a skip reason.

## Reading the files

`machine.json` records CPU, OS, affinity when available, probe hashes and settings. Each JSONL line stores a case, process number and ordered results. `ns` contains plan, first forward, first independent inverse, bulk forward, bulk inverse and bulk normalized pair in that order. Divide only the three bulk entries by `count`. First calls use a new plan in a running process, with the inverse after the forward. They exclude process startup. The next `latency` entries are individually timed hot pairs. The final `cold` entries are individual pairs after read-modify-writing one word per 64 bytes of a 96 MiB buffer by default. The sweep is outside the clock. This is cache pressure, with no guarantee that every line was evicted.

Check every final bin and sample against double-precision NumPy, using a different signal's spectrum rounded to the tested precision for the inverse. The pair compares against the original input. Record maximum absolute error, peak-relative error and relative L2 error. Reject either relative error at or above 2e−5 for f32 or 2e−12 for f64. NumPy also uses PocketFFT, so agreement with it alone is weaker evidence for that peer. The smoke formulas and direct DFT check of a rejected row's worst forward bin provide independent references.

`cost.csv` contains process medians and ranges in ns per call, worst errors, real points per second for a pair and pooled nearest-rank p95/p99 for at least 100 individual calls. `ratio` is the median of Blood time divided by peer time for each matched repeat. Serial pairs share a process. Parallel pairs use separate processes. Memory runs omit ratios. The broad chart `pairs.svg` counts differences outside 0.97–1.03. Compare identical rows within the same run. Use `family` for the current binary, packed, prime (prime ≥37), remaining, batch and grid groups. Small samples, clock granularity, load and frequency changes limit precision. Treat ranges as descriptive. They do not establish statistical significance.

## Planner panel

Use the full Git history to extract the earlier implementation. Add the same external flags as above when building the probes. The release measurements used FFTW, PFFFT, PocketFFT and the appropriate native vendor backend. To repeat a smaller comparison with just Blood and RealFFT, run the following in Bash.

```bash
mkdir "$work/previous"
git archive aae5fc7c75a32cef6710f5e7a48ec3e1c1d625fe | tar xf - -C "$work/previous"
python3 bench/suite/build.py "$work/adaptive" --planner --baseline "$work/previous"
for w in 1 2 4; do
  dir="$work/plan$w"
  python3 bench/suite/run.py "$work/adaptive" "$dir" --suite planner --workers "$w" --repeats 3
  python3 bench/suite/report.py "$dir"
done
python3 bench/suite/run.py "$work/adaptive" "$work/rss" --suite memory
python3 bench/suite/report.py "$work/rss"
python3 scripts/footprint.py --before "$work/previous" --planner --wasm
```

Apply the affinity settings above on Intel. The planner probe uses the public constructor defaults, including [automatic scheduling](../../docs/portability.md#automatic-scheduling) in setup. Older panels passed a profile explicitly. The planner panel uses 262,144 points per bulk interval with the same call clamps as Focus, the same hot latency rule and no eviction. FFTW uses ESTIMATE. At one worker, rows run the serial API, grids use serial grid plans and batches use the parallel interface with a one-worker budget. Other budgets use the parallel interface. Only the applicable serial rows have a narrow or direct comparison.

| Entry | Setup included |
|---|---|
| `blood` | Instant choice and materialized plan |
| `baseline` | Prior general, grid or batch plan at the requested worker budget |
| `direct` | Current `Plan.new` with default profile |
| `power`, `oldpower` | Current and prior `PowerOfTwoPlan.new` with defaults |
| `measured`, `exhaustive` | Planner, trial plans, disposable buffers, all timing and final plan |
| `reuse` | Fresh planner, in-memory record validation and materialization. A separate Measured run produced the record before timing |

Reusing a record does not reuse twiddles. A reloaded plan can have a different winner from the independent Measured entry. Each series uses separate setup calls. Compare the same workload and precision. For break-even exclude requests that run no trials (a single choice or an oversized Measured request). Divide added setup time by time saved per normalized pair and round up. The cost files do not record the winner, so times alone cannot show a change in algorithm. A slower pair with higher setup cost never pays back. Differences within run-to-run variation should not be used to predict a crossover. See [results](../../docs/planning.md).

## Unseen validation

Create the draw outside the checkout in a private directory. Share only its printed digest with the implementer. Freeze both binaries, the candidate policy, acceptance criteria and environment before a separate validator opens the file.

```bash
python3 bench/suite/cases.py "$vault/draw1.json"
# Build both compatible source trees with the same harness.
# Freeze these binaries and the policy before validation.
python3 bench/suite/build.py "$work/paired" --planner --baseline "$previous"
python3 bench/suite/run.py "$work/paired" "$vault/results1" --suite holdout --repeats 5 --holdout "$vault/draw1.json"
python3 bench/suite/report.py "$vault/results1" --validate "$vault/draw1.json"
# For a later release, supply every previous draw including abandoned ones
python3 bench/suite/cases.py "$vault/draw2.json" "$vault/draw1.json"
```

Each draw uses fresh system randomness, a new input seed and 32 lengths in each of four disjoint ranges from 2,049 through 131,071. It excludes Broad, the numerical references, all [eight-lane diagnostic lengths](../../docs/performance-041.md#do-the-gains-extend-to-other-shapes), the 340 [folded real lengths](../../docs/performance-041.md#folded-real-rows), the [paired and cyclic families](cases.py) of 448 and 1,763 lengths, additional padded widths and grid sizes, and the previous draws supplied. Set `previous` to a compatible source tree with both packages. Baseline and candidate share inputs, CPU budget and repeat count. Keep raw validation records separate. The regular cost report refuses validation runs. With a matching `--validate` file it prints aggregate ratios, counts in both directions and worst peak-relative and relative L2 errors only. Release only aggregate validation results, retire the sample after use and draw afresh if the algorithm changes. The draw checks new 1-D lengths only.

Before freezing acceptance criteria, estimate timing noise by comparing identical code on a separate disposable draw. Use the same host and worker budget. In a two-repeat control on Intel, 19 of 128 f64 lengths appeared slower by over 3% and 26 appeared faster by over 3%. The Mac control had zero in both directions. Treat these counts as diagnostics. If noise is large, increase `--repeats` and repeat the control before opening the validation draw.

## Independent row filters

This separate test compares [`process_rows`](../../docs/real-plans.md#editing-independent-spectra-in-one-pass) with explicit `ParallelPlan.batch` forward and inverse calls. Both multiply every row’s DC bin by 0.75. The separate version stores the entire spectrum and edits the bins in a serial loop. The fused version can discard each spectrum after use. These timings include the edit and are outside the cross-library FFT suites.

```bash
taskset -c 4-7 python3 bench/suite/filter.py "$work/filter" --workers 4
```

Use a new output directory and choose available cores on your machine. The probe alternates the two paths ten times, drops the first pair and reports median microseconds per batch and the median paired ratio in `filter.csv`. A ratio of 1.20 means the separate calls took 20% longer. It checks exact agreement between paths, unchanged input and the independent expectation `x - 0.25 * mean(x)` for each row.

## Independent streams

Use [`StreamPlan`](../../docs/real-plans.md#processing-ready-frames-from-independent-streams) to process one ready window across several independent channels. This benchmark compares it with two ways of using `process_rows`. The flat version handles the same window in one call. The other version makes one call per frame across all channels.

```bash
taskset -c 4-7 python3 bench/suite/streams.py "$work/streams" --workers 4
```

Choose a new directory and cores available on your machine. Each case uses 5 or 8 streams and 1, 4 or 16 frames per stream. Each input frame has distinct samples. All paths apply the same 0.75 DC gain. The driver supplies stream-major input for whole windows and frame-major input for separate calls. It checks input preservation, compares outputs in the original order and validates the result against the expected change in each frame’s mean.

Each of six blocks starts with six warmup windows and times 18 more, balancing all six orders of the three paths. The measured interval includes dispatch, filtering and completion of the full output. It excludes planning, layout conversion, validation and time spent waiting for frames to arrive. `streams.csv` records median and 95th percentile microseconds per window over 108 observations, plus median paired time ratios with `StreamPlan` at 1.00×.

## Transform rows

Use the FFTW prefix (both precisions) and pinned PocketFFT checkout described above. The row driver has separate symbols and a different timing protocol from the original real suite. Build it in a fresh directory. Verification works without SciPy.

```bash
python3 bench/suite/rows.py "$work/rows" --fftw /usr --pocket "$work/pocket"
# To verify an existing build instead, omit both library paths.
# Optional development panel, one process per seed. Requires SciPy.
for seed in 0 1 2 3 4; do
    python3 bench/suite/rows.py "$work/rows" --times "$seed" >"$work/rows-$seed.jsonl"
done
```

On macOS use the local FFTW prefix in place of `/usr`. The default comparison covers both directions, precisions and all normalization modes, including singleton, odd and even lengths, against [direct matrices](../../scripts/direct.py). FFTW uses ESTIMATE and input preservation. Its orthogonalized adapters adjust endpoints on temporary input and on output as required. PocketFFT uses its native orthogonalization flag, `r2r_separable_fht` for cos + sin, one thread and an eight-entry plan cache.

The timing panel uses backward normalization, a warm-up and then max(2, min(2048, floor(65536/n))) calls per direction. It reports the sum of forward and inverse average nanoseconds, with independent inputs. Plan construction, the warm-up, FFI conversion and verification against SciPy are outside the timer. All implementations include scaling. Case and backend order are shuffled. See [results and scope](../../docs/transform-results.md). Never pass a retired draw to the timing panel.
