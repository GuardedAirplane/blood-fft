# Precision measurements

These are historical measurements. See the [v0.4.1 comparison](performance-041.md#fixed-point-transforms) for the updated kernels and matched workloads.

Use [mixed storage](precision.md) when reducing I/O is the goal. At 1,024 real samples, converting f16 input to f32 bins and the corresponding independent inverse took a combined 1.61 µs on Intel and 1.72 µs on Apple. With E4M3FN output a long normalized inverse lost as much as 35.2% in relative L2 because small results round to zero. Keeping f32 output avoids that last quantization.

The complex fixed-point implementation favors rounded, saturating arithmetic. CMSIS-DSP was substantially faster, particularly with NEON. The fixed-point Blood plans had lower errors on the 32-point panel. Double-double fell between FFTW long double and FFTW quad in both speed and accuracy on Intel. Software binary128 was slower than FFTW quad. The latter reuses a plan.

## Procedure

Blood 0.0.22, Clang 23.1.8, release optimization level 3 with full LTO and ordinary safety checks. One worker on an Intel Core Ultra 9 275HX (Linux x86-64, pinned core, AVX2) and Apple M4 Pro (macOS arm64, default scheduling, NEON). Intel has F16C conversions. Disassembly showed conversion and wider arithmetic for the half experiment there and scalar half multiply/add/subtract instructions on M4 Pro. Neither result establishes behavior on another CPU. A separate Linux release test with Blood 0.0.23 used a copy with its workspace pin updated. All timings use 0.0.22.

Five processes per host, each shuffling modes, directions and lengths 32, 256, 1,024, 4,096 and (mixed only) 65,537. Components are uniform integer draws from −64 through 64 divided by 128. The same complex input goes to every complex peer for each direction and seed. Forward and inverse are timed separately with independent inputs. Mixed rows identify the input and output type of **each** direction. The first eight rows are real transforms. All later rows are complex. Each row reports the median sum of the two warm times with the process minimum and maximum in brackets. Ranges describe variation, without a statistical confidence claim.

Plan construction, one warm call and benchmark wire conversions are outside timing. In-place implementations copy from an unchanged source each iteration. MPFR is one-shot and includes allocation, roots, interchange conversion, the copy and a Python foreign call. Other timing loops run in compiled code. GB/s is useful caller input plus output bytes divided by execution time, including interleaved complex components. It does not measure DRAM traffic. Plan bytes are cumulative Blood heap requests during construction, excluding caller buffers, the plan value and allocator overhead. The Blood plans made zero warm heap allocations in these probes.

| 1,024 points | Intel µs | M4 Pro µs | Intel GB/s | M4 Pro GB/s | Plan bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| f16 → f32 | 1.61 [1.58, 1.67] | 1.72 [1.69, 1.83] | 7.64 | 7.14 | 18616 |
| f16 → f16 | 1.63 [1.61, 1.69] | 1.7 [1.66, 1.81] | 5.02 | 4.82 | 18616 |
| bf16 → f32 | 1.61 [1.57, 1.68] | 1.79 [1.76, 1.9] | 7.65 | 6.86 | 18616 |
| bf16 → bf16 | 2.34 [2.22, 2.34] | 2.89 [2.56, 4.56] | 3.5 | 2.84 | 18616 |
| E4M3FN → f32 | 2.06 [2.06, 2.17] | 2.54 [2.24, 2.59] | 4.97 | 4.03 | 18616 |
| E4M3FN → E4M3FN | 4.72 [4.63, 4.84] | 4.85 [4.62, 5.04] | 0.868 | 0.846 | 18616 |
| E5M2 → f32 | 2.04 [2, 2.09] | 2.36 [2.28, 2.81] | 5.04 | 4.35 | 18616 |
| E5M2 → E5M2 | 4.78 [4.71, 4.9] | 3.71 [3.6, 3.85] | 0.857 | 1.1 | 18616 |
| f16 arithmetic | 48.1 [47.6, 49] | 15.2 [14.9, 15.5] | 0.341 | 1.08 | 2056 |
| Q15 | 32.3 [32.1, 32.8] | 29.6 [28.6, 29.9] | 0.508 | 0.553 | 8200 |
| CMSIS Q15 | 11.9 [11.8, 12.5] | 2.05 [1.91, 3.56] | 1.38 | 7.97 | — |
| Q31 | 45.8 [45.6, 47.7] | 25.2 [24.5, 25.7] | 0.716 | 1.3 | 8200 |
| CMSIS Q31 | 9.72 [9.59, 10.3] | 2.28 [2.16, 2.38] | 3.37 | 14.4 | — |
| Double-double | 164 [162, 165] | 121 [119, 184] | 0.797 | 1.08 | 16392 |
| FFTW long double | 58.1 [58, 58.4] | — | 2.26 | — | — |
| FFTW quad | 1.41e+03 [1.4e+03, 1.46e+03] | — | 0.0933 | — | — |
| MPFR binary128 | 5.05e+03 [4.98e+03, 5.09e+03] | 4.56e+03 [4.53e+03, 4.73e+03] | 0.026 | 0.0288 | — |
| MPFR 241 bits | 8.53e+03 [8.32e+03, 8.55e+03] | 7.63e+03 [7.52e+03, 7.81e+03] | 0.0307 | 0.0344 | — |

For a constant 1,024-point complex forward, a fresh process with GMP allocation hooks measured 49,872 bytes of peak outstanding requests at 113 bits and 83,304 at 241 bits on both hosts. Add 65,536 bytes for the MPFR descriptor array in each case, giving 115,408 and 148,840 bytes before caller buffers, stack and allocator overhead. These workload measurements can vary with inputs. In a separate check on each host, 778 short-lived workers ran one eight-point transform each, using 2, 4, 64 or 1,024 words per component. GMP allocation hooks recorded zero outstanding bytes after the workers exited.

[FFTW](https://www.fftw.org/) 3.3.11 system libraries on Linux used GCC 16.2.1 adapters, native optimization, ESTIMATE, preserved input and explicit inverse scaling. Long double had 64 significant bits and occupied 16 bytes here. Quad used the GCC binary128 ABI. No equivalent extended FFTW build was used on Apple. [CMSIS-DSP](https://github.com/ARM-software/CMSIS-DSP/tree/v1.18.0) 1.18.0 used optimized host code and static tables, with the NEON implementation on Apple. Each fixed-point direction includes 1/n. Rounding and intermediate shifts differ. No embedded timing, energy, Zen or Arm server measurements were taken.

## Accuracy

The [independent reference](../bench/precision/reference.py) evaluates a direct DFT with 384-bit mpmath arithmetic. It checks both directions, including cancellation with low components. These are the largest relative L2 errors for forward / inverse on matched 32-point inputs across five seeds. The extended outputs enter the comparison with both double-double components, the actual binary128 or wider bits, or 27 decimal digits for long double. Larger timing rows also check against NumPy at binary64 resolution.

| Complex path | Intel | M4 Pro |
| --- | ---: | ---: |
| f16 arithmetic | 0.000627 / 0.000538 | 0.000627 / 0.000538 |
| Q15 | 0.000208 / 0.000252 | 0.000208 / 0.000252 |
| CMSIS Q15 | 0.00151 / 0.00144 | 0.000473 / 0.000432 |
| Q31 | 3.68e-09 / 3.38e-09 | 3.68e-09 / 3.38e-09 |
| CMSIS Q31 | 6.13e-08 / 5.96e-08 | 7.06e-09 / 6.72e-09 |
| Double-double | 2.31e-32 / 2.26e-32 | 2.31e-32 / 2.26e-32 |
| FFTW long double | 6.27e-20 / 5.48e-20 | — |
| FFTW quad | 9.5e-35 / 1.08e-34 | — |
| MPFR binary128 | 1.06e-34 / 1.06e-34 | 1.06e-34 / 1.06e-34 |
| MPFR 241 bits | 3.31e-73 / 3.46e-73 | 3.31e-73 / 3.46e-73 |

A separate direct sweep covered 2 through 64 by powers of two, and real lengths 1, 2, 7, 16, 37, 64, 127. Across the four storage types with f32 results the worst peak-relative or relative L2 error was 2.51 × 10⁻⁷ forward and 2.77 × 10⁻⁷ inverse, measured **after** input quantization. Narrow output was checked against independent rounding of the f32 result. At 65,537 the highest normalized inverse relative L2 errors across the five timing inputs were 0.000209 for half, 0.00167 for bf16, 0.352 for E4M3FN and 0.0530 for E5M2 (rounded up). The impulse, independent inverse and small-increment DC cases also passed at this length. DC increments were 2⁻²⁴ for f16 and bf16, 2⁻⁹ for E4M3FN and 2⁻¹⁶ for E5M2. E5M2 started with 32,768 to exercise accumulation below the f32 spacing at that magnitude.

The conversion sweep included every representable value, adjacent finite midpoints and their immediate f32 neighbors, plus 100,000 random f32 bit patterns per format, with both overflow policies. It also probes both signed overflow midpoints and their immediate neighbors. The checks compare raw encodings and decoded values, including signed zero. NaNs are checked by classification. Tests also cover full-scale coherent signals, saturation at complex corners, overflow and gradual underflow. On Intel, 40,000 signed two-point binary128 transforms agreed bit for bit with GCC `__float128` across ordinary, extreme and subnormal exponents. The caller's MPFR range and flags were preserved. This checks basic operations and interchange, without implying correct rounding of an entire FFT.

## Size and regression checks

Stripped 1,024-point forward/inverse executables in bytes, run after stripping. Native used full LTO and Node WASI used thin LTO. The MPFR row uses system shared libraries on Intel and locally linked static archives on Apple, so those file sizes account for different dependencies. WASI sizes are functional smoke tests.

| Client | Intel | M4 Pro | WASI |
| --- | ---: | ---: | ---: |
| f16 samples, f32 bins | 204,256 | 216,368 | 172,664 |
| bf16 samples, f32 bins | 200,928 | 216,368 | 172,100 |
| E4M3FN samples, f32 bins | 206,240 | 216,368 | 173,165 |
| E5M2 samples, f32 bins | 207,200 | 216,368 | 173,303 |
| Half arithmetic | 93,600 | 117,744 | 16,678 |
| Q15 | 90,912 | 117,744 | 13,079 |
| Q31 | 90,912 | 117,744 | 13,110 |
| Double-double | 70,624 | 101,216 | 9,246 |
| Software binary128 | 71,520 | 414,624 | — |
| Existing PowerOfTwoPlan f32 | 97,888 | 134,224 | 24,584 |
| Existing PowerOfTwoPlan f64 | 98,592 | 134,224 | 29,278 |

The last two clients retained their previous sizes. With 128 independently held-out lengths in four bands from 2,049 through 131,071 and five repetitions per host, all 3,840 records per host passed. The maximum mixed error with f32 output was below 5.81 × 10⁻⁷. All old real plans stayed below 2 × 10⁻⁵ for f32 and 2 × 10⁻¹² for f64 in both peak-relative and relative L2 error.

The current and [previous](https://github.com/GuardedAirplane/blood-fft/commit/5b0ac472f6ab19a38cf854dae1fab6f5c330de69) real benchmark libraries built **byte for byte identically** on each host. Timing them against each other measures noise. Taking the fastest prior time from Instant, portable and eligible narrow calls also favors the denominator. On the six published power-of-two rows, the narrow client took over 3% longer than that minimum on one f32 and two f64 lengths on Intel and one f32 length on Apple. The median ratio across those six lengths was between 1.002 and 1.008 for all four host and precision combinations. These timings do not establish a performance change.

## Reproduce the public panel

Use Python 3.15.3, NumPy 2.5.5, ml_dtypes 0.7.0 and mpmath 1.4.1 with the toolchain above. Start with a new output directory. Remove `--wide` to omit MPFR, and skip the peers command to omit external comparisons. For the C probe use MPFR 4.2.2 and GMP on the compiler's header and library paths. The peers script needs a CMSIS-DSP v1.18.0 checkout, and on Linux x86-64 it also expects FFTW long double and quad development libraries. No external sources are built into the core.

```sh
work=$(mktemp -d)
python3 bench/precision/probe.py "$work/probe"
python3 bench/precision/reference.py "$work/probe" --wide
bash bench/precision/peers.sh "$work/probe" "$CMSIS_DSP"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLOOD_THREADS=1 OMP_NUM_THREADS=1
for seed in 0 1 2 3 4; do
    python3 bench/precision/measure.py "$work/probe" "$seed" > "$work/$seed.jsonl"
done
```

Use `taskset -c 4` before the timing command to match Linux affinity where appropriate. Each line contains one direction. Sum `ns` by mode, length and seed before taking the median. Sum `ns * GBps` for both directions and divide by the combined time for the bandwidth figure. The `direct` pair records peak-relative and relative L2 errors on the short complex panel. Run `FFT_WIDE_TEST=1 ./check-work.sh` for the system MPFR package tests and isolated Git example in addition to the usual workspace checks.
