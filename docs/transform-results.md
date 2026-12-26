# Transform checks and costs

These are historical measurements. See the [v0.4.1 comparison](performance-041.md#complex-and-real-to-real-transforms) for the updated kernels and matched workloads.

These are single-worker measurements of the [new plans](transforms.md) on an Intel Core Ultra 9 275HX (Linux, pinned to one logical CPU) and Apple M4 Pro (macOS, default scheduling). Blood 0.0.22 used full LTO, opt 3 and the Avx2 or Neon locality hint where supported. Both C++ adapters used native CPU optimization and O3. See the [row driver](../bench/suite/README.md#transform-rows) for reproduction on development lengths.

## Warm execution

We froze the policy, binaries, previous revision, repeat count and thresholds before drawing 32 unseen lengths without replacement in each half-open interval [2049, 4096), [4096, 16384), [16384, 65536) and [65536, 131072). The draw excluded development lengths and all previous draws. Both hosts used the same draw. The real FFT used all 128 lengths. All other transforms shared the same 32 lengths, eight per band, selected by position before timing. This matched sample replaces a preliminary run where different length mixes obscured the behavior of inverse pairs. The preliminary draw was retired and excluded. Read each row against its own peer baseline. Ratios across different transforms do not measure their relative execution times.

Each cell is the median across lengths of the median of five paired Blood/peer time ratios. Below 1 favors Blood. Brackets show the range of the five process medians, a different aggregation that need not enclose the point estimate. These descriptive ranges do not quantify uncertainty across new lengths or machines. Each time sums two separately timed directions with independent inputs, forward unscaled and inverse normalized. The peers are FFTW 3.3.11 ESTIMATE and PocketFFT at `2b80f5e`. SciPy 1.18.1 supplied double-precision references.

### Intel

| Plan or kind | f32 / FFTW | f32 / PocketFFT | f64 / FFTW | f64 / PocketFFT |
|---|---:|---:|---:|---:|
| Complex | 0.995 [0.987–1.007] | 0.648 [0.646–0.672] | 1.079 [1.046–1.147] | 0.838 [0.816–0.866] |
| Real | 0.626 [0.626–0.637] | 0.396 [0.384–0.395] | 0.836 [0.822–0.849] | 0.541 [0.526–0.542] |
| Dct1 | 0.345 [0.341–0.345] | 0.307 [0.302–0.310] | 0.562 [0.555–0.571] | 0.404 [0.393–0.426] |
| Dct2 | 0.424 [0.419–0.438] | 0.510 [0.506–0.522] | 0.555 [0.548–0.573] | 0.676 [0.652–0.668] |
| Dct3 | 0.432 [0.421–0.434] | 0.508 [0.496–0.520] | 0.567 [0.538–0.567] | 0.652 [0.646–0.652] |
| Dct4 | 0.700 [0.693–0.705] | 1.257 [1.205–1.276] | 1.053 [1.031–1.118] | 1.447 [1.417–1.494] |
| Dst1 | 0.324 [0.310–0.327] | 0.600 [0.584–0.609] | 0.518 [0.508–0.526] | 0.585 [0.572–0.587] |
| Dst2 | 0.431 [0.411–0.439] | 0.506 [0.487–0.520] | 0.553 [0.536–0.568] | 0.642 [0.616–0.659] |
| Dst3 | 0.434 [0.420–0.440] | 0.515 [0.503–0.518] | 0.558 [0.537–0.571] | 0.653 [0.619–0.674] |
| Dst4 | 0.696 [0.688–0.706] | 1.235 [1.206–1.258] | 1.067 [1.030–1.091] | 1.454 [1.409–1.509] |
| Hartley | 0.411 [0.402–0.421] | 0.446 [0.441–0.458] | 0.561 [0.544–0.576] | 0.611 [0.590–0.619] |

### Apple

| Plan or kind | f32 / FFTW | f32 / PocketFFT | f64 / FFTW | f64 / PocketFFT |
|---|---:|---:|---:|---:|
| Complex | 1.079 [1.057–1.093] | 0.714 [0.709–0.730] | 1.238 [1.223–1.254] | 1.071 [1.052–1.083] |
| Real | 0.779 [0.777–0.783] | 0.477 [0.474–0.480] | 1.029 [1.018–1.035] | 0.666 [0.663–0.674] |
| Dct1 | 0.394 [0.392–0.397] | 0.324 [0.316–0.326] | 0.640 [0.638–0.664] | 0.517 [0.514–0.521] |
| Dct2 | 0.511 [0.504–0.519] | 0.595 [0.585–0.602] | 0.710 [0.708–0.718] | 0.807 [0.789–0.818] |
| Dct3 | 0.507 [0.499–0.522] | 0.589 [0.587–0.593] | 0.710 [0.704–0.736] | 0.794 [0.786–0.803] |
| Dct4 | 0.852 [0.832–0.864] | 1.273 [1.251–1.300] | 1.264 [1.254–1.272] | 1.837 [1.750–1.847] |
| Dst1 | 0.368 [0.364–0.371] | 0.406 [0.399–0.408] | 0.587 [0.576–0.588] | 0.602 [0.602–0.616] |
| Dst2 | 0.510 [0.498–0.522] | 0.576 [0.567–0.580] | 0.717 [0.708–0.735] | 0.780 [0.769–0.793] |
| Dst3 | 0.508 [0.504–0.519] | 0.586 [0.584–0.592] | 0.711 [0.706–0.715] | 0.777 [0.776–0.788] |
| Dst4 | 0.844 [0.833–0.864] | 1.238 [1.224–1.252] | 1.271 [1.257–1.316] | 1.784 [1.751–1.830] |
| Hartley | 0.508 [0.504–0.518] | 0.551 [0.548–0.554] | 0.796 [0.788–0.803] | 0.742 [0.730–0.754] |

The DCT-II and DCT-III rows each include both kernels, with the normalized direction exchanged. The same holds for DST-II and DST-III. Differences between paired rows cannot establish that one individual kernel is faster. The preliminary mismatched samples made those differences particularly misleading.

For example, f64 complex transforms took 1.08× FFTW time on Intel and 1.24× on Apple. DCT-IV uses a padded 2n real FFT and took 1.45× and 1.84× PocketFFT time respectively. The panel does not measure arbitrary strides, multidimensional throughput, cold planning, energy or parallel scaling. There are no Zen, Arm server or embedded hardware results.

## Regression and accuracy checks

The existing Instant real row also ran against the [previous revision](https://github.com/GuardedAirplane/blood-fft/commit/a2ee008e27524a42916df5d05902431d11a71d48) on all 128 lengths with the original suite's normalized forward-then-inverse loop. Each bulk interval used max(2, floor(131072/n)) pairs. The preselected ceiling was 1.05 for each median against the previous portable plan. The [draw exclusions](../bench/suite/cases.py) cover all powers of two in the eligible range, so this panel cannot assess the narrow power-of-two path. This loop uses the forward result for the inverse and is distinct from the tables above.

| Host | f32 / previous | f64 / previous | f32 / RealFFT 3.5.1 | f64 / RealFFT 3.5.1 |
|---|---:|---:|---:|---:|
| Intel | 1.0005 [0.9999–1.0010] | 1.0032 [1.0019–1.0043] | 1.640 [1.618–1.643] | 1.265 [1.251–1.286] |
| Apple | 1.0129 [1.0110–1.0153] | 0.9783 [0.9773–0.9803] | 0.761 [0.752–0.765] | 0.828 [0.824–0.849] |

All 5,760 records per host met the relative peak and L2 limits of 2e−5 for f32 and 2e−12 for f64. The largest observed errors across both metrics, hosts and implementations were approximately 8.41e-07 and 8.66e-15 respectively. The separate native comparison made 6,828 checks per host against independent definitions, including every supported scaling convention. The downstream suite made 6,840 comparisons on each native host and on Node and Bun WebAssembly, including in-place and multidimensional cases.

A separate regression case puts a unit sample before 65,536 samples of half an ulp at one. Sequential accumulation lost every small term. The complex Rader path now takes the sum of the nonzero indices from its first FFT, then adds the zeroth input. Both precisions reproduce the exact forward DC for this case.

## Stripped client bytes

Run `python3 scripts/footprint.py --planner --transforms --before "$prior" --wasm` on Linux, with the previous tree extracted at `$prior`. Omit `--wasm` for native macOS. These are separate speed-optimized, linked and executed programs, including runtime code. Each cell gives f32 / f64.

| Plan | Intel | Apple | WASI |
|---|---:|---:|---:|
| PowerOfTwoPlan | 97,888 / 98,592 | 134,224 / 134,224 | 24,584 / 29,278 |
| Plan | 181,344 / 196,000 | 199,952 / 199,952 | 169,851 / 201,901 |
| ComplexPlan | 214,816 / 227,040 | 232,800 / 232,800 | 150,299 / 161,495 |
| RealPlan | 318,752 / 332,064 | 298,544 / 298,528 | 239,600 / 271,361 |
| TrigPlan | 301,152 / 313,760 | 282,144 / 298,560 | 241,399 / 273,751 |

Changes from the original clients at `a2ee008` in stripped bytes follow. The Rader DC correction also applies to complex axes used by existing plans. These sizes include compiler and linker layout effects.

| Existing client | Intel | Apple | WASI |
|---|---:|---:|---:|
| PowerOfTwoPlan f32 | 0 | 0 | 0 |
| PowerOfTwoPlan f64 | 0 | 0 | 0 |
| Plan f32 | -192 | 0 | +74 |
| Plan f64 | +64 | -16,416 | -982 |
| NdPlan f64 | -25,024 | -16,432 | +64 |
| ParallelPlan f64 | +1,024 | 0 | -459 |

The new probes use in-place calls and exercise the layout machinery. For a small real-only application, keep the original entry points unless you need those options.
