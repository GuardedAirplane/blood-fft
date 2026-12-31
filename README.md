# <img src="docs/fft.png" width="56" height="56" alt=""> Blood FFT

Real and complex Fourier transforms for [Blood](https://blood-lang.org/) 0.0.28. The MIT-licensed core has no external dependencies, FFI or capability requirements.

- [Real and complex FFTs](docs/transforms.md) support arbitrary lengths, multidimensional arrays, selected axes, signed strides and in-place transforms. DCT and DST types I–IV and Hartley transforms are included.
- [Reusable real plans](docs/real-plans.md) select an Arm, x86 or portable schedule at construction and own their scratch space. Add parallel batches, offline tuning or a plan cache independently.
- [Independent streams](docs/real-plans.md#processing-ready-frames-from-independent-streams) can filter several ready frames in one call. Each task runs the forward transform, spectral edit and inverse for its streams without waiting for other streams between frames.
- [Precision options](docs/precision.md) include f32 and f64, mixed storage, Q15 and Q31, and double-double. Only the optional binary128 and wider package requires MPFR and GMP.
- [Streaming DSP](docs/streaming.md) includes STFT and inverse, overlap-add, overlap-save, partitioned convolution and correlations.
- [GPU batches](docs/gpu.md) keep complex f32 rows and filters resident on OpenCL devices, with explicit transfers and optional CPU fallback.
- [Nonuniform FFTs, Chirp Z and Zoom FFTs](docs/special.md) provide reusable f64 plans. The optional [C and Python bindings](docs/bindings.md) also support distributed MPI slabs and out-of-core matrices through Python.
- [CPU and WebAssembly builds](docs/portability.md) cover x86-64, Arm64 and SIMD128 with a scalar WebAssembly fallback. For older x86 CPUs, use `BLOOD_CPU=generic` and check the [cost of fused operations](docs/portability-results.md#generic-x86).

## Performance

**Blood FFT = 1.00×. Lower is faster.** For each workload, divide the library’s elapsed time by Blood FFT’s. A result of 0.50× means half the time and 2.00× means twice the time.

### Development build on Blood 0.0.28

These are median relative times for a forward transform and normalized inverse on an Intel Core Ultra 9 275HX. `33f77f0` is the previous merged code, built with the same compiler. See the [times by shape](docs/parallel-028.md), [two to four workers](docs/parallel-028.md#worker-limits) and [how to reproduce the results](docs/parallel-028.md#reproduction).

#### Four workers

The optional [`fft.team`](docs/real-plans.md#keeping-workers-awake) package keeps its workers awake between transforms, as oneMKL does. The default pool parks them, which leaves the cores free but costs time on every transform. Focus covers 11 workloads, including grids and single rows. Batch covers 30 batches of power-of-two rows.

| Library | Focus f32 | Focus f64 | Batch f32 | Batch f64 |
|---|---:|---:|---:|---:|
| **Blood FFT with `fft.team`** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| Blood FFT with the default pool | 1.58× | 1.63× | 1.76× | 1.60× |
| Blood FFT at `33f77f0`, default pool | 1.53× | 1.62× | 1.81× | 1.59× |
| oneMKL | 1.10× | 1.12× | 1.15× | 1.20× |

With the team, Blood FFT took over 3% longer than oneMKL on one of these 82 cases, the f64 32 × 64 × 128 grid. With the default pool it is still slower than oneMKL, which took 0.80× and 0.71× of its time on Focus and 0.67× and 0.77× on Batch.

#### One worker

Broad covers 2,323 row lengths and Focus covers 32 workloads. PFFFT supports 37 of the Broad lengths and 19 of the Focus workloads, and RealFFT supports 27 of the Focus workloads. A dash means no measurement.

| Library | Broad f32 | Broad f64 | Focus f32 | Focus f64 |
|---|---:|---:|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| Blood FFT at `33f77f0` | 1.01× | 1.00× | 1.07× | 1.00× |
| oneMKL | 1.64× | 1.92× | 1.17× | 1.19× |
| RealFFT / RustFFT | 1.64× | 1.82× | 1.78× | 1.61× |
| FFTW ESTIMATE | 2.75× | 2.53× | 2.45× | 1.56× |
| PocketFFT | 3.59× | 3.00× | 3.73× | 3.26× |
| PFFFT | 1.25× | 1.08× | 1.36× | 1.16× |
| AOCL-FFTZ | — | — | 1.44× | 1.49× |

Medians hide individual losses. Blood FFT took over 3% longer than oneMKL on 187 of the 2,323 Broad lengths in f32 and 135 in f64. In Focus it lost to oneMKL on two workloads in f32 and one in f64, and to PFFFT on one and three.

An earlier test of [filters with 16 ready frames per stream](docs/parallel-028.md#filtering-ready-windows) used the default pool. Calling Blood FFT separately for each frame took 3.42× the time of one `StreamPlan` call in f32 and 2.23× in f64. A single flat batch took 1.02× and 1.00×, respectively. These tests include a spectral edit and exclude time spent waiting for frames to arrive.

### Published benchmarks

We tested **Blood FFT v0.4.3 with Blood 0.0.25** on an Intel Core Ultra 9 275HX and an Apple M4 Pro. As above, CPU times cover a real forward transform and normalized inverse with plans and buffers ready. Each cell is the median of the per-workload time ratios, with each workload weighted equally. A dash means no measurement.

#### One worker across 2,323 lengths

| Library | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| RealFFT / RustFFT | 1.58× | 1.82× | 3.14× | 2.36× |
| oneMKL | 1.53× | 1.94× | — | — |
| FFTW ESTIMATE | 2.59× | 2.56× | — | — |
| PocketFFT | 3.42× | 3.05× | 3.59× | 2.36× |

Blood FFT took over 3% longer than RealFFT on 122 Intel lengths in f32 and 69 in f64. On Apple the counts were 10 and 37, respectively.

Compared with v0.4.2, the seven primes from 37 through 61 took **56–60% less time** and now pass the large finite inverse test. Twelve longer primes that can skip padding took **38–43% less time**. Across all 2,323 lengths the median change was under 1%.

#### One worker across 32 Focus workloads

The Focus suite gives more weight to powers of two and includes batches and grids. Counts show matched shapes per precision. A single 4,096-point f32 pair on Intel took **3.19 µs** with Blood FFT, **3.11 µs** with oneMKL and **5.20 µs** with RealFFT.

| Library | Shapes | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|---:|
| **Blood FFT** | 32 | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| RealFFT / RustFFT | 27 | 1.55× | 1.64× | 2.32× | 1.90× |
| oneMKL | 32 | 0.97× | 1.18× | — | — |
| FFTW ESTIMATE | 32 | 2.13× | 1.57× | 1.69× | 1.30× |
| FFTW MEASURE | 7 | 1.44× | 1.21× | 1.30× | 1.15× |
| PocketFFT | 32 | 3.38× | 3.29× | 3.83× | 2.39× |
| PFFFT | 19 | 1.07× | 1.14× | 1.12× | 1.14× |
| AOCL-FFTZ | 32 | 1.25× | 1.43× | — | — |
| CMSIS-DSP | 7 | — | — | 1.01× | 2.60× |
| Accelerate vDSP | 17 | — | — | 1.34× | 1.94× |

#### Up to four workers across 11 Focus workloads

| Library | Intel f32 | Intel f64 | Apple f32 | Apple f64 |
|---|---:|---:|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** | **1.00×** | **1.00×** |
| oneMKL | 0.54× | 0.58× | — | — |
| FFTW ESTIMATE | 2.36× | 1.95× | 2.03× | 1.26× |

See the [benchmark method](bench/suite/README.md) and [v0.4.3 performance notes](docs/blood-025.md). The CPU reports use the opposite ratio. To reproduce these tables, take `1 / ratio` for each matched workload in `cost.csv` before taking the median.

#### GPU time on an RTX 5090 Laptop

The [v0.4.1 GPU tests](docs/performance-041.md#gpu-batches) measured complex f32 forward transforms across four shapes. The table shows median relative times with data already on the GPU and with upload and download included.

| Library | Data on GPU | With transfers |
|---|---:|---:|
| **Blood FFT** | **1.00×** | **1.00×** |
| cuFFT | 0.96× | 0.98× |
| VkFFT | 0.97× | 1.00× |

See also [nonuniform FFTs](docs/performance-041.md#nonuniform-transforms) and [MPI and file workloads](docs/advanced-results.md#mpi-and-file-throughput).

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
