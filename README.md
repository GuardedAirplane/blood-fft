# <img src="docs/fft.png" width="56" height="56" alt=""> Blood FFT

Real and complex Fourier transforms for [Blood](https://blood-lang.org/) 0.0.22. The MIT-licensed core has no external dependencies, FFI or capability requirements.

- [Real and complex FFTs](docs/transforms.md) support arbitrary lengths, multidimensional arrays, selected axes, signed strides and in-place transforms. DCT and DST types I–IV and Hartley transforms are included.
- [Reusable plans](docs/real-plans.md) own the tables and scratch space. Add parallel batches, offline tuning or a plan cache independently.
- [Precision options](docs/precision.md) include f32 and f64, mixed storage, Q15 and Q31, and double-double. Only the optional binary128 and wider package requires MPFR and GMP.
- [Streaming DSP](docs/streaming.md) includes STFT and inverse, overlap-add, overlap-save, partitioned convolution and correlations.
- [GPU batches](docs/gpu.md) keep complex f32 rows and filters resident on OpenCL devices, with explicit transfers and optional CPU fallback.
- [Nonuniform FFTs, Chirp Z and Zoom FFTs](docs/special.md) provide reusable f64 plans. The optional [C and Python bindings](docs/bindings.md) also support distributed MPI slabs and out-of-core matrices through Python.
- [CPU and WebAssembly builds](docs/portability.md) cover x86-64, Arm64 and SIMD128 with a scalar WebAssembly fallback. For older x86 CPUs, use `BLOOD_CPU=generic` and check the [cost of fused operations](docs/portability-results.md#generic-x86).

## Performance

Across **2,323 lengths**, the median reduction in warm time from v0.4.0 to v0.4.1 was **51% / 46%** on the Intel Core Ultra 9 275HX and **47% / 43%** on the Apple M4 Pro (f32 / f64). Against RealFFT, Blood took 0.75× / 0.64× the time on Intel and 0.35× / 0.47× the time on Apple.

The **32-shape Focus panel** also includes batches and grids. Ratios are median **Blood time ÷ library time** for a real forward and normalized inverse with a reused plan and one worker. **Below 1× favors Blood.** Counts show matched shapes per precision. A dash means no measurement.

| Library | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| RealFFT / RustFFT | 27 | 0.66× | 0.64× | 0.42× | 0.55× |
| PFFFT | 19 | 0.95× | 0.93× | 1.04× | 0.98× |
| PocketFFT | 32 | 0.30× | 0.32× | 0.28× | 0.43× |
| FFTW ESTIMATE | 32 | 0.47× | 0.68× | 0.66× | 0.83× |
| FFTW MEASURE | 7 | 0.72× | 0.88× | 0.84× | 0.91× |
| oneMKL | 32 | 1.06× | 0.85× | — | — |
| AOCL-FFTZ | 32 | 0.82× | 0.69× | — | — |
| CMSIS-DSP | 7 | — | — | 1.14× | 0.44× |
| Accelerate vDSP | 17 | — | — | 0.82× | 0.51× |

With **four workers available** on Intel, the planner ran eight of 11 shapes serially. Across all 11, Blood took 2.11× (f32) and 2.32× (f64) the time of oneMKL. Taking the median across shapes first gave ranges of 2.06–2.22× and 1.87–2.32× across the three runs. Against FFTW ESTIMATE the ratios were 0.45× and 0.53×. The Intel cores were shared with other work during these tests.

On an RTX 5090 Laptop GPU, resident complex f32 forward transforms took **1.04× the time of cuFFT and 1.03× that of VkFFT** across four shapes. With transfers those ratios were 1.02× and 1.00×. See [per-shape timings, uncertainty and nonuniform FFTs](docs/performance-041.md) and [MPI and file workloads](docs/advanced-results.md#mpi-and-file-throughput).

**Code size** depends on the plan. On Intel Linux, a stripped f32 client grew from 181 to 277 kB for arbitrary lengths. The f64 multidimensional client grew from 220 to 326 kB. The f32 power-of-two client stayed near 98 kB. See [native and WASI sizes](BENCHMARKS.md#footprint-and-setup).

## Quick start

Add the core to your project. Pin all FFT packages to the same tag and commit `package.lock`.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path fft --name fft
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
