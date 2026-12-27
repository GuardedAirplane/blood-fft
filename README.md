# <img src="docs/fft.png" width="56" height="56" alt=""> Blood FFT

Real and complex Fourier transforms for [Blood](https://blood-lang.org/) 0.0.25. The MIT-licensed core has no external dependencies, FFI or capability requirements.

- [Real and complex FFTs](docs/transforms.md) support arbitrary lengths, multidimensional arrays, selected axes, signed strides and in-place transforms. DCT and DST types I–IV and Hartley transforms are included.
- [Reusable real plans](docs/real-plans.md) select an Arm, x86 or portable schedule at construction and own their scratch space. Add parallel batches, offline tuning or a plan cache independently.
- [Precision options](docs/precision.md) include f32 and f64, mixed storage, Q15 and Q31, and double-double. Only the optional binary128 and wider package requires MPFR and GMP.
- [Streaming DSP](docs/streaming.md) includes STFT and inverse, overlap-add, overlap-save, partitioned convolution and correlations.
- [GPU batches](docs/gpu.md) keep complex f32 rows and filters resident on OpenCL devices, with explicit transfers and optional CPU fallback.
- [Nonuniform FFTs, Chirp Z and Zoom FFTs](docs/special.md) provide reusable f64 plans. The optional [C and Python bindings](docs/bindings.md) also support distributed MPI slabs and out-of-core matrices through Python.
- [CPU and WebAssembly builds](docs/portability.md) cover x86-64, Arm64 and SIMD128 with a scalar WebAssembly fallback. For older x86 CPUs, use `BLOOD_CPU=generic` and check the [cost of fused operations](docs/portability-results.md#generic-x86).

## Performance

With **v0.4.3 on Blood 0.0.25**, a real forward and normalized inverse took a median **0.63× / 0.55×** the time of RealFFT on the Intel Core Ultra 9 275HX and **0.32× / 0.42×** on the Apple M4 Pro (f32 / f64, one worker, 2,323 lengths). Blood was over 3% slower on 122 / 69 Intel lengths and 10 / 37 Apple lengths.

The largest gains over v0.4.2 were on prime lengths. The seven primes from 37 through 61 took **56–60% less time** and now pass the large finite inverse test. Twelve longer primes that can skip padding took **38–43% less time**. Across all 2,323 lengths the median change was under 1%.

The **32-shape Focus panel** also includes batches and grids. Each entry is median **Blood time ÷ library time** for a warm pair with one worker. **Below 1× favors Blood.** Counts show matched shapes per precision. A dash means no measurement.

| Library | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| RealFFT / RustFFT | 27 | 0.64× | 0.61× | 0.43× | 0.53× |
| PFFFT | 19 | 0.94× | 0.88× | 0.90× | 0.86× |
| PocketFFT | 32 | 0.30× | 0.30× | 0.26× | 0.42× |
| FFTW ESTIMATE | 32 | 0.47× | 0.64× | 0.59× | 0.77× |
| FFTW MEASURE | 7 | 0.69× | 0.83× | 0.77× | 0.87× |
| oneMKL | 32 | 1.03× | 0.84× | — | — |
| AOCL-FFTZ | 32 | 0.80× | 0.70× | — | — |
| CMSIS-DSP | 7 | — | — | 0.99× | 0.38× |
| Accelerate vDSP | 17 | — | — | 0.75× | 0.52× |

With **four workers available** on Intel, Blood took 1.85× / 1.71× the time of oneMKL and 0.42× / 0.51× the time of FFTW ESTIMATE across 11 Focus shapes. See [v0.4.3 performance and upgrade notes](docs/blood-025.md) and the [benchmark method](bench/suite/README.md).

In the [earlier GPU run](docs/performance-041.md#gpu-batches) on an RTX 5090 Laptop, resident complex f32 forward transforms took **1.04× the time of cuFFT and 1.03× that of VkFFT** across four shapes. With transfers those ratios were 1.02× and 1.00×. See also [nonuniform FFTs](docs/performance-041.md#nonuniform-transforms) and [MPI and file workloads](docs/advanced-results.md#mpi-and-file-throughput).

## Quick start

Add the core to your project. Pin all FFT packages to the same tag and commit `package.lock`. On Linux Arm64, [pass the Neon profile explicitly](docs/portability.md#automatic-scheduling).

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.3 --path fft --name fft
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
