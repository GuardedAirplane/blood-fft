# Real FFT timings on Blood 0.0.28

**Blood FFT = 1.00×. Lower is faster.** Each time covers one forward transform followed by a normalized inverse. A batch time includes every row. The per-shape Blood columns show microseconds per pair for this checkout. The other columns show each library’s elapsed time divided by Blood FFT’s for that shape and precision. “Before” is the [merged code at `7dd3454`](https://github.com/GuardedAirplane/blood-fft/commit/7dd3454) on the same toolchain.

## Four-worker comparison

| Library | Focus f32 | Focus f64 | Batch f32 | Batch f64 |
|---|---:|---:|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| Blood FFT at `7dd3454` | 1.37× | 1.09× | 1.09× | 1.02× |
| oneMKL | 0.83× | 0.75× | 0.69× | 0.87× |

oneMKL had the lower median time in both suites. The table below counts individual shapes where oneMKL took more than 1.03× Blood’s time. The 3% margin applies before rounding. We used these workloads during development and tuning. See also the [separate test of the f32 SIMD transpose](roofline.md#simd-status-in-blood-0028).

| Suite | Faster with Blood in f32 | Faster with Blood in f64 |
|---|---:|---:|
| Focus | 2 of 11 | 2 of 11 |
| Batch | 0 of 30 | 1 of 30 |

## Focus

The three batches are 8 × 480, 16 × 997 and 64 × 1,024. The other entries are single rows or multidimensional grids. The worker count is an upper bound. The planner can run small workloads serially. On the 32 × 64 × 128 grid, [combining adjacent stages](real-plans.md#combining-grid-stages) cuts the number of parallel rounds per pair from eight to five.

| Shape | Blood f32 | Before f32 | oneMKL f32 | Blood f64 | Before f64 | oneMKL f64 |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 480 | 2.36 µs | 1.41× | 0.83× | 4.10 µs | 1.00× | 0.63× |
| 16 × 15 × 32 | 15.77 µs | 1.05× | 0.49× | 20.88 µs | 1.09× | 0.54× |
| 16 × 997 | 22.47 µs | 1.37× | 1.11× | 32.77 µs | 1.01× | 1.51× |
| 17 × 31 | 2.33 µs | 1.00× | 1.92× | 2.63 µs | 0.97× | 1.51× |
| 32 × 64 × 128 | 165.20 µs | 1.47× | 0.63× | 287.13 µs | 1.15× | 0.70× |
| 64 × 1,024 | 25.67 µs | 1.00× | 0.50× | 30.02 µs | 1.02× | 0.72× |
| 256 × 256 | 55.69 µs | 1.58× | 0.80× | 89.18 µs | 1.53× | 0.74× |
| 512 × 512 | 164.47 µs | 1.17× | 0.86× | 318.56 µs | 1.09× | 0.75× |
| 65,536 | 69.26 µs | 1.37× | 0.73× | 97.36 µs | 1.37× | 0.87× |
| 262,144 | 210.83 µs | 2.21× | 0.85× | 358.47 µs | 2.36× | 0.87× |
| 1,048,576 | 938.27 µs | 2.74× | 0.88× | 2,794.13 µs | 1.99× | 0.79× |

## Batch

Each shape is the number of independent rows × real samples per row. The [suite](../bench/suite/cases.py) crosses five row lengths from 256 through 4,096 with six total sample counts from 32,768 through 1,048,576.

| Shape | Blood f32 | Before f32 | oneMKL f32 | Blood f64 | Before f64 | oneMKL f64 |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 4,096 | 17.87 µs | 1.42× | 0.45× | 23.58 µs | 1.89× | 0.64× |
| 16 × 2,048 | 16.94 µs | 1.48× | 0.41× | 21.62 µs | 1.68× | 0.59× |
| 16 × 4,096 | 24.50 µs | 1.05× | 0.61× | 35.11 µs | 1.04× | 0.82× |
| 32 × 1,024 | 16.74 µs | 1.42× | 0.38× | 20.82 µs | 1.53× | 0.54× |
| 32 × 2,048 | 24.80 µs | 1.07× | 0.53× | 30.76 µs | 1.04× | 0.79× |
| 32 × 4,096 | 36.63 µs | 1.07× | 0.81× | 63.17 µs | 1.04× | 0.90× |
| 64 × 512 | 15.45 µs | 1.52× | 0.41× | 20.92 µs | 1.27× | 0.51× |
| 64 × 1,024 | 25.07 µs | 0.99× | 0.47× | 29.18 µs | 1.03× | 0.75× |
| 64 × 2,048 | 36.10 µs | 1.10× | 0.69× | 53.52 µs | 1.05× | 0.90× |
| 64 × 4,096 | 67.26 µs | 1.05× | 0.88× | 117.92 µs | 1.05× | 0.94× |
| 128 × 256 | 16.02 µs | 1.42× | 0.42× | 21.87 µs | 1.25× | 0.48× |
| 128 × 512 | 22.44 µs | 1.05× | 0.51× | 27.55 µs | 0.99× | 0.75× |
| 128 × 1,024 | 37.45 µs | 1.06× | 0.61× | 49.79 µs | 1.07× | 0.86× |
| 128 × 2,048 | 66.60 µs | 1.10× | 0.73× | 105.96 µs | 0.99× | 0.91× |
| 128 × 4,096 | 135.28 µs | 1.08× | 0.88× | 240.44 µs | 1.02× | 1.00× |
| 256 × 256 | 25.56 µs | 1.06× | 0.47× | 31.90 µs | 1.02× | 0.64× |
| 256 × 512 | 31.34 µs | 1.22× | 0.72× | 46.00 µs | 1.04× | 0.87× |
| 256 × 1,024 | 64.64 µs | 1.07× | 0.70× | 94.99 µs | 1.03× | 0.91× |
| 256 × 2,048 | 131.65 µs | 1.11× | 0.75× | 211.60 µs | 0.96× | 0.98× |
| 256 × 4,096 | 269.69 µs | 1.03× | 0.92× | 589.30 µs | 0.84× | 0.90× |
| 512 × 256 | 34.24 µs | 1.16× | 0.68× | 54.72 µs | 0.97× | 0.73× |
| 512 × 512 | 59.72 µs | 1.24× | 0.76× | 87.85 µs | 0.97× | 0.90× |
| 512 × 1,024 | 140.33 µs | 1.06× | 0.68× | 189.54 µs | 1.01× | 0.97× |
| 512 × 2,048 | 254.00 µs | 1.10× | 0.82× | 481.51 µs | 0.97× | 0.99× |
| 1,024 × 256 | 59.04 µs | 1.23× | 0.78× | 109.02 µs | 1.05× | 0.74× |
| 1,024 × 512 | 129.22 µs | 1.06× | 0.70× | 185.95 µs | 1.02× | 0.96× |
| 1,024 × 1,024 | 287.99 µs | 0.95× | 0.71× | 433.74 µs | 0.91× | 1.00× |
| 2,048 × 256 | 144.38 µs | 1.05× | 0.69× | 224.45 µs | 0.95× | 0.85× |
| 2,048 × 512 | 220.62 µs | 1.21× | 0.85× | 410.26 µs | 0.95× | 1.03× |
| 4,096 × 256 | 229.76 µs | 1.12× | 1.02× | 592.46 µs | 0.75× | 0.81× |

The median hides regressions in large f64 batches. On 4,096 × 256, the merged build took 0.75× this checkout’s time. A follow-up test increased the number of tiles from two to four per worker for inputs of at least 1 MiB per worker. Across the ten affected f64 cases, the original two-tile version took 1.04× the four-tile time in one run and 1.00× in a repeat. We kept two tiles per worker.

## Worker limits

The Scheduling suite covers 24 batches per precision. It includes small cases that stay serial and larger batches that Instant can now split across two or three workers. Each cell gives the median of the 24 elapsed-time ratios at the same worker limit. You can compare builds in a row. Each row uses a different Blood baseline, so the ratios do not measure scaling between worker counts.

| Workers | Blood FFT | Before f32 | oneMKL f32 | Before f64 | oneMKL f64 |
|---:|---:|---:|---:|---:|---:|
| 2 | **1.00×** | 1.67× | 0.80× | 1.53× | 0.96× |
| 3 | **1.00×** | 1.90× | 0.65× | 1.80× | 0.81× |
| 4 | **1.00×** | 1.44× | 0.53× | 1.40× | 0.68× |

Repeat the commands below with `--suite scheduling`, five repeats and `--workers 2`, `3` or `4`. Pin each run to the corresponding number of cores starting at core 4 and give each run its own directory.

The [Blood runtime experiment](https://github.com/anomalyco/blood/issues/11751#issuecomment-8228741393) measures scheduling overhead with fixed arithmetic and no FFT. On four workers, two passes in one call took 3.46 µs. The same passes in two calls took 6.15 µs. This includes synchronization and any worker wakeups. The test does not isolate the cost of waking a worker.

## One-worker comparison

The Broad suite covers 2,323 individual row lengths. One-worker Focus covers 32 workloads, including the 11 in the four-worker table. RealFFT and RustFFT cover 27 of the 32. Each comparison uses only the shapes supported by both libraries.

| Library | Broad f32 | Broad f64 | Focus f32 | Focus f64 |
|---|---:|---:|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| Blood FFT at `7dd3454` | 1.01× | 1.00× | 1.02× | 1.00× |
| oneMKL | 1.60× | 1.92× | 1.03× | 1.19× |
| RealFFT / RustFFT | 1.62× | 1.80× | 1.65× | 1.62× |

For the one-worker measurements, pin the process to core 4 and use `--workers 1 --evict 0`. Run Broad with three repeats and Focus with five. The harness interleaves the libraries inside one process for each repeat.

## Independent row filters

This separate four-worker test includes a spectral edit. It multiplies each row’s DC bin by 0.75 and reconstructs the signal. [`process_rows`](real-plans.md#editing-independent-spectra-in-one-pass) keeps each spectrum on the same task until the inverse finishes. The separate Blood calls materialize the whole batch and edit the bins in a serial loop. Both paths produced identical samples. The standard comparisons above require the full spectrum and exclude this edit.

| Blood API | Median f32 | Median f64 | 64 × 1,024 f32 | 64 × 1,024 f64 |
|---|---:|---:|---:|---:|
| **`process_rows`** | **1.00×** | **1.00×** | 21.23 µs | 27.10 µs |
| Separate batch calls | 1.30× | 1.17× | 27.45 µs | 31.97 µs |

We ran the [filter benchmark](../bench/suite/README.md#independent-row-filters) in five processes on cores 4–7. The first two columns take the median paired ratio for each shape across processes, then the median across 27 shapes. The last two columns give the median elapsed time for one complete batch of the indicated shape.

## Filtering ready windows

The [stream benchmark](../bench/suite/README.md#independent-streams) uses distinct data in every frame. Each path multiplies DC by 0.75 and writes the reconstructed samples. **StreamPlan = 1.00×.** The flat batch uses one call to `process_rows` over all rows. The per-frame version calls it once per frame across the streams. All three paths receive ready buffers in their preferred order.

| Frames per stream | StreamPlan | Flat f32 | Per frame f32 | Flat f64 | Per frame f64 |
|---:|---:|---:|---:|---:|---:|
| 1 | **1.00×** | 0.99× | 1.00× | 0.99× | 0.99× |
| 4 | **1.00×** | 1.01× | 2.54× | 0.99× | 2.10× |
| 16 | **1.00×** | 1.02× | 3.42× | 1.00× | 2.23× |

We used four workers on cores 4–7. Each case measured 108 windows per run. We took the median paired ratio across windows, the median of three runs per shape, then the median across four shapes. The largest benefit comes from scheduling a whole ready window at once. A stream plan keeps each stream together even when the regular flat split would divide it between tasks.

For 8 streams with 16 frames of 1,024 samples each, the following times cover the entire window. The loaded test ran a competing CPU-bound process on core 7. Each reported percentile is the median of three runs. These timings exclude any wait to accumulate frames.

| Conditions | Precision | StreamPlan median | StreamPlan p95 | Flat median | Per frame median |
|---|---|---:|---:|---:|---:|
| Idle | f32 | 47.45 µs | 52.90 µs | 49.95 µs | 97.55 µs |
| Idle | f64 | 71.18 µs | 77.96 µs | 71.55 µs | 120.10 µs |
| Loaded | f32 | 68.35 µs | 85.52 µs | 70.74 µs | 129.56 µs |
| Loaded | f64 | 98.36 µs | 107.67 µs | 99.09 µs | 181.70 µs |

## Reproduction

We used a Core Ultra 9 275HX running Linux, pinned to four performance cores (4–7), Intel oneMKL 2026.0 with Intel OpenMP, Blood 0.0.28 with Instant planning, O3 and full LTO, and NumPy 2.5.5 for validation. Both builds used the normal safety checks. The [benchmark harness](../bench/suite/README.md) checks unchanged inputs, the forward result, an independent inverse and the round trip. Planning, first use and cache eviction are excluded from the warm timings.

Use [the suite build instructions](../bench/suite/README.md#adding-comparators) with `--mkl /opt/intel/oneapi/mkl/2026.0`. Build this checkout and `7dd3454` separately with `--planner` so both use Instant. Copy the old build’s `blood.so` into the new build directory as `baseline.so`. The `--baseline` build option on its own selects the direct API for the old code. With `probes` pointing at the new build directory and `out` at a fresh output directory, run the following from the repository root.

```sh
for suite in focus batch
do
    taskset -c 4-7 python3 bench/suite/run.py "$probes" "$out/$suite" \
        --suite "$suite" --workers 4 --repeats 9 --evict 0
    python3 bench/suite/report.py "$out/$suite"
done
```

Each four-worker repeat runs the libraries in separate processes in shuffled order. For each shape we took the median of the paired library time divided by Blood time. Because the repeat count is odd, this equals `1 / ratio` in `cost.csv`. The absolute times are medians of the measured pair times and may not divide to the displayed ratios. The summary takes the median of the per-shape ratios, so a large transform gets the same weight as a small one.
