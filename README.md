# <img src="docs/fft.png" width="56" height="56" alt=""> Blood FFT

Real and complex Fourier transforms for [Blood](https://blood-lang.org/) 0.0.22. The MIT-licensed core has no external dependencies, FFI or capability requirements.

- [Real and complex FFTs](docs/transforms.md) support arbitrary lengths, multidimensional arrays, selected axes, signed strides and in-place transforms. DCT and DST types I–IV and Hartley transforms are included.
- [Reusable plans](docs/real-plans.md) own the tables and scratch space. Add parallel batches, offline tuning or a plan cache independently.
- [Precision options](docs/precision.md) include f32 and f64, mixed storage, Q15 and Q31, and double-double. Only the optional binary128 and wider package requires MPFR and GMP.
- [CPU and WebAssembly builds](docs/portability.md) cover x86-64, Arm64 and SIMD128 with a scalar WebAssembly fallback. For older x86 CPUs, use `BLOOD_CPU=generic` and check the [cost of fused operations](docs/portability-results.md#generic-x86).

## Performance

For f32, Blood used **18% less time than RealFFT on Intel** and **50% less on Apple silicon** at the median. Median ratios favored PFFFT on both hosts in both precisions, with a close result for Intel f64.

The table shows **Blood time ÷ library time** for a warm real forward transform and normalized inverse with one worker and reused plans. **Below 1× favors Blood.** Each row covers the same shapes in both precisions. The set of shapes varies by library.

| Library | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| RealFFT / RustFFT | 27 | 0.82× | 0.70× | 0.50× | 0.60× |
| PFFFT | 19 | 1.17× | 1.04× | 1.15× | 1.06× |
| FFTW ESTIMATE | 32 | 0.56× | 0.78× | — | — |
| FFTW MEASURE | 7 | 0.79× | 0.96× | — | — |
| oneMKL | 32 | 1.18× | 0.96× | — | — |
| AOCL-FFTZ | 32 | 1.06× | 0.81× | — | — |
| CMSIS-DSP | 7 | — | — | 1.29× | 0.49× |
| Accelerate vDSP | 17 | — | — | 0.86× | 0.55× |

These are median ratios from the Focus benchmarks on an Intel Core Ultra 9 275HX and Apple M4 Pro. A dash means no measurement. In an [earlier four-worker run](https://github.com/GuardedAirplane/blood-fft/commit/2554af6a7a253f98c88187133a46e90009d85a21) on Intel, Blood took 3.32× the time of oneMKL for f32 and 2.72× for f64 across 11 shapes. See [workloads, setup costs and timing ranges](docs/portability-results.md).

## Quick start

Add the core to your project. Pin all FFT packages to the same tag and commit `package.lock`.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.2.0 --path fft --name fft
blood check
```

This test transforms 997 real samples into 499 complex bins and recovers the signal. The inverse includes normalization.

```blood
test "round trip" {
    let plan = fft.real.Plan.new(997)?
    let input = Vec.filled(plan.len(), 0.0f64)
    input[1] = 1.0
    let spectrum = Vec.filled(plan.bins(), fft.real.Complex { re: 0.0, im: 0.0 })
    let output = Vec.filled(plan.len(), 0.0f64)
    plan.forward(input, mut spectrum)?
    plan.inverse(spectrum, mut output)?
    assert (output[1] - 1.0).abs() < 1e-11
}
```

[Plan selection](docs/real-plans.md#choosing-a-plan) · [Migration](docs/transforms.md#limits-and-migration-from-v010) · [Development](docs/real-plans.md#development) · [Benchmarks](bench/suite/README.md) · [License](LICENSE)
