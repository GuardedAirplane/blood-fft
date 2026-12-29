# Blood 0.0.25 and FFT v0.4.3

## Upgrading

Use Blood 0.0.25 and pin every FFT package to v0.4.3. Rebuild plan caches. The C ABI remains at 1 and the version is `0x000403`.

Blood 0.0.25 checks the permissions used by default arguments in fetched packages. The former architecture query caused even a caller passing an explicit CPU to fail installation. The default now uses the target OS and Blood's v4 probe. The core still needs no capabilities. On **Linux Arm64**, pass `.Neon` explicitly. See [scheduling profiles](portability.md#automatic-scheduling) for other targets and how to use an architecture supplied by your application.

## Where time was saved

- **Short primes.** The seven primes from 37 through 61 now use the direct real kernel. This avoids a permutation and two transforms per direction. That kernel scales inverse contributions before accumulation. In both precisions on both machines, every length from 1 through 63 recovered an impulse from a flat real spectrum at one quarter of the largest finite value. All seven primes failed this stress test in v0.4.2. Larger transforms can still overflow intermediate sums and products.
- **Longer primes.** The [real Rader kernel](../fft/real/prime.blood) uses the exact period when it is divisible by eight and has only factors 2, 3, 5 and 7. For example, 73 points now use a 72-point convolution. An odd packet count puts the center frequency in lane two. The filter accounts for the overlap and runs a second forward transform when the opening has no matching reverse pass. Padded convolutions skip the zero upper half of the input and omit unused output stores.
- **x86 f32.** The [eight-lane path](../fft/real/single/wide.blood) loads and stores contiguous groups of four complex bins. The inverse combines opposite frequencies before transposing, then uses two four-point transforms for even and odd outputs.
- **Batches and grids.** With a budget of at least four workers, x86 Instant now splits eligible batches at 49,152 samples. Use a budget of one to guarantee a serial plan. The standard adapter can write 4,096-point Stockham rows directly into the destination, at the cost of [larger task-local arrays](real-plans.md). On macOS the f32 column transform uses contiguous four-bin transfers.

## Measurement

We compared v0.4.3 on Blood 0.0.25 with v0.4.2 on Blood 0.0.23. Both used the same Instant probe, full native LTO and normal safety checks. The ratios include the compiler change. The Intel Core Ultra 9 275HX ran on Linux with affinity to one or four P-cores. The Apple M4 Pro used the macOS scheduler. The [comparison libraries](../bench/suite/README.md#adding-comparators) used the same optimized builds as the [v0.4.2 tests](row-performance.md).

Each ratio divides the new warm forward and normalized inverse time by the comparison time. **Lower is better.** Planning and caller allocations are excluded. Each shape contributes the median of paired ratios across processes. The tables give the median over shapes. Brackets span the per-process medians. Broad and Focus used three processes each, Batch used five. The panels overlap.

### Rows with one worker

| Relative to v0.4.2 | Lengths | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| All Broad | 2,323 | 0.992 [0.990–0.991] | 0.999 [0.997–0.999] | 0.998 [0.998–0.998] | 0.997 [0.996–0.997] |
| Short primes | 7 | 0.435 [0.433–0.440] | 0.421 [0.403–0.422] | 0.396 [0.391–0.451] | 0.441 [0.439–0.443] |
| Primes ≥67 | 323 | 0.937 [0.933–0.939] | 0.897 [0.892–0.900] | 0.956 [0.955–0.956] | 0.939 [0.939–0.939] |
| New exact periods | 12 | 0.566 [0.555–0.600] | 0.609 [0.601–0.634] | 0.623 [0.623–0.632] | 0.573 [0.564–0.572] |
| Padded | 298 | 0.937 [0.933–0.939] | 0.897 [0.891–0.900] | 0.956 [0.955–0.956] | 0.939 [0.939–0.939] |
| Wide f32 lengths | 19 | 0.934 [0.928–0.934] | 1.003 [0.998–1.004] | 1.005 [1.000–1.006] | 1.008 [1.004–1.007] |

The last row selects the same lengths everywhere. Only the Intel f32 column uses the eight-lane real kernel. In a separate five-repeat test the Intel f32 ratios at 1,024, 2,048 and 4,096 points were 0.89, 0.92 and 0.94. In the Linux probe on Blood 0.0.25 the body of `wide_inverse` went from 723 to 576 instructions in the disassembly. These are static counts, independent of loop trip counts.

On Intel, 155 f32 and 160 f64 lengths took over 3% longer than v0.4.2 by the median ratio. Of these, 19 and 11 exceeded that margin in all three runs. On Apple the corresponding counts were 33 and 34, with none in all three runs. On the same Broad panel, Blood took a median **0.653× / 0.517×** the single-worker time of oneMKL on Intel. The [Focus comparison](../README.md#performance) gives much more weight to binary lengths, grids and batches.

### Four-worker budgets

| Panel and comparison | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| Focus vs v0.4.2 | 11 | 0.981 [0.926–0.989] | 0.950 [0.900–0.995] | 0.998 [0.987–1.009] | 1.007 [0.997–1.017] |
| Focus vs oneMKL | 11 | 1.847 [1.756–1.919] | 1.710 [1.448–1.949] | — | — |
| Batch vs v0.4.2 | 30 | 0.962 [0.944–1.069] | 1.036 [0.831–1.253] | 0.980 [0.927–0.994] | 0.965 [0.894–0.985] |
| Batch vs oneMKL | 30 | 1.973 [0.790–2.597] | 1.756 [0.621–2.331] | — | — |

**Intel parallel performance remains the largest gap.** OneMKL won 10 of 11 Focus shapes in f32 and 9 in f64. It beat Blood by over 3% on 27 of 30 Batch shapes in each precision. The Intel f64 Batch median also regressed 3.6% against v0.4.2, with considerable variation between processes. This panel has no shapes between 32,768 and 65,536 samples, where the new scheduling rule applies.

For a closer look at that boundary, we randomized the order of two separate processes in each of seven pairs. For each batch shape we divided the median times, then took the median across row sizes 256, 512, 1,024, 2,048 and 4,096. On Intel, at **49,152 samples** the f32 / f64 ratios were **0.72 / 0.74**. At 57,344 they were **0.61 / 0.73**. At 32,768 both releases stayed serial. On Apple, for 4,096-point rows and batches of 65,536 to 1,048,576 samples in powers of two, the ratios ranged from **0.72 to 0.81** in f32 and **0.75 to 0.84** in f64.

We repeated the two largest parallel grids in 15 randomized process pairs with 32 warm pairs per interval. Brackets here show the middle half of paired ratios. The wide spread on Intel makes these results unsuitable for predicting a speedup there.

| Grid vs v0.4.2 | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|
| 512 × 512 | 1.037 [0.871–1.112] | 0.986 [0.861–1.110] | 0.941 [0.921–0.970] | 0.992 [0.984–1.022] |
| 32 × 64 × 128 | 0.996 [0.886–1.093] | 0.965 [0.746–1.246] | 0.953 [0.929–0.966] | 0.998 [0.990–1.011] |

### Fresh lengths and correctness

We froze the policy, binaries and thresholds before drawing 128 new lengths in [four bands](../bench/suite/README.md). We excluded the public and development lengths and all 28 previous draws. The SHA-256 commitment for the retired draw is `8c2802c6822ec4414655356f2dabddef7edf8d0e4fe3badeb3c508d14bad20a9`.

For each machine and precision the median of the five-run paired row ratios had to stay at or below 1.05. The 16 additional grids had an accuracy requirement only. The first eight lengths in each of the two shortest bands supplied the last dimensions of 128-row and 64-row grids, respectively. These are new row lengths, with no claim that the grid layouts are new. All ratios below compare Instant with the previous release.

| Host | Serial rows f32 | Serial rows f64 | Grids f32 | Grids f64 |
|---|---:|---:|---:|---:|
| Intel | 0.9904 | 0.9980 | 1.0010 | 0.9949 |
| Apple | 0.9993 | 1.0001 | 0.9926 | 0.9897 |

Across both validation panels the worst peak-relative or relative L2 error was below 8.3 × 10⁻⁷ in f32 and 3.7 × 10⁻¹⁵ in f64, within the 2 × 10⁻⁵ and 2 × 10⁻¹² limits. The independent reference checks covered 6,906 comparisons per native and WebAssembly configuration, including inverses of spectra generated separately from the forward input.

### Client size

For this comparison only, both source versions used Blood 0.0.25. These are stripped bytes for the 1,024-point client before and after the changes. The compact binary client stayed the same size on every target.

| Target | Plan f32 | Plan f64 | PowerOfTwoPlan f32 / f64 |
|---|---:|---:|---:|
| Intel Linux | 347,136 → 339,224 | 329,504 → 326,392 | 122,440 / 122,904 |
| Apple arm64 | 315,408 → 298,928 | 315,392 → 315,328 | 151,072 / 151,072 |
| WASI | 274,702 → 283,615 | 336,120 → 347,933 | 20,769 / 23,649 |

### Reproduce the public panels

Follow the [build guide](../bench/suite/README.md) for Rust and optional comparators. Run these commands from a v0.4.3 checkout with Blood 0.0.25. Use Blood 0.0.23 in the extracted v0.4.2 checkout. Use the same affinity for both probes. The optional AOCL-FFTZ and Apple FFTW comparisons used separate builds. The example measures Blood and RealFFT with the default probe set.

```bash
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/target"
mkdir "$work/previous"
git archive v0.4.2 | tar xf - -C "$work/previous"
(cd "$work/previous" && python3 bench/suite/build.py "$work/old" --planner)
python3 bench/suite/build.py "$work/current" --planner
cp "$work/old/blood.so" "$work/current/baseline.so"
for spec in 'broad 1 3' 'focus 1 3' 'focus 4 3' 'batch 4 5'; do
    read -r panel workers repeats <<< "$spec"
    out="$work/$panel-$workers"
    python3 bench/suite/run.py "$work/current" "$out" --suite "$panel" --workers "$workers" --repeats "$repeats" --evict 0
    python3 bench/suite/report.py "$out"
done
python3 scripts/footprint.py --before "$work/previous" --planner --wasm
```

Omit `--wasm` on macOS. To repeat the batch threshold check, use the [measurement adapter](../bench/suite/run.py) with a four-worker budget, at least eight pairs per interval or 4,194,304 samples divided by the batch size, whichever is larger. Use the five binary row sizes above on Intel and 4,096 on Apple. For grids, use the two shapes above with separate processes for each version. Check forward, independent inverse and round-trip error before comparing timings.
