# Blood FFT v0.4.0 results and limits

See the [v0.4.1 performance report](performance-041.md) for updated CPU, GPU and nonuniform transform comparisons.

## Choosing a path

Use [ordinary Blood plans](real-plans.md) for repeated transforms. The core has no dependency, FFI or capability grants. Add [special](special.md) for irregular points or a zoomed frequency band. The [native interface](bindings.md) trades per-call setup and copies for simple buffer ownership. Its Python adapters handle distributed arrays with MPI and files larger than memory. Only the MPI adapter needs mpi4py.

The measured CPU targets are the Intel Core Ultra 9 275HX on Linux and Apple M4 Pro on macOS. Native checks used Blood 0.0.22 and Clang 23.1.8 with safety checks enabled. A separate Linux release test passed with Blood 0.0.23 and the workspace pin updated. Python 3.15.3 and NumPy 2.5.5 supplied the array interface and independent references. All new numerical paths are complex f64 or real f64. The distributed and file adapters call the shipping complex row export for all transforms.

## Numerical checks

[The binding tests](../scripts/bindings.py) compare real and complex rows with NumPy, normalized inverses with independent inputs, and rectangular CZTs and descending zoom bands with direct complex exponentials. They exercise independent concurrent calls and compare file transforms in both directions with NumPy at two buffer budgets. Blood checks plan reuse under a zero-allocation and zero-buffer-copy budget.

The NUFFT comparison uses both signs, 8, 11, 257 and 513 points paired with 1, 8, 333 and 512 modes, including endpoints, duplicate points and near-cell boundaries. The table gives the maximum absolute error divided by the input 1-norm across modes or points, directions and both hosts. A separate stress test used a unit impulse at half a cell from zero and the most negative mode on an 8,192-mode grid. Values are rounded.

| Tolerance | Direct sums | Half-cell impulse |
|---:|---:|---:|
| 1e−2 | 2.34e−4 | 9.89e−4 |
| 1e−4 | 1.75e−5 | 7.77e−5 |
| 1e−8 | 1.20e−10 | 6.12e−10 |
| 1e−12 | 1.63e−13 | 8.58e−13 |

A 65,536-sample CZT with 262,144 outputs used a final-sample impulse, start −377/512 and step 140123/262144. Reducing the rational phases independently with integer arithmetic gave peak absolute error under 4e−15. Repeating the call produced identical arrays on each host. These checks do not imply identical results across CPUs, toolchains or reassociated sums.

## Warm specialist plans

At 1,024 complex inputs and 1,024 outputs, tightening NUFFT tolerance from 0.01 to 1e−12 raised the FFT count from 4 to 11. On Apple, a precomputed dense matrix was faster at the tighter setting. It requires 16 MiB of complex weights at this size and grows quadratically. These are comparisons with direct sums only. We did not time other NUFFT or CZT implementations.

| f64 transform | Intel Blood µs | Intel direct µs | Apple Blood µs | Apple direct µs |
|---|---:|---:|---:|---:|
| Type 1, 4 terms | 33.0 [33.0–34.5] | 341.5 [338.4–342.2] | 42.4 [41.0–42.6] | 91.5 [88.3–93.0] |
| Type 1, 11 terms | 90.1 [89.7–94.1] | 339.5 [337.7–346.9] | 117.1 [115.6–118.2] | 91.1 [88.9–93.5] |
| Type 2, 4 terms | 46.1 [45.6–46.8] | 336.8 [335.0–340.6] | 54.4 [54.2–55.4] | 103.4 [89.7–120.7] |
| Type 2, 11 terms | 126.6 [124.4–128.2] | 337.1 [336.1–338.9] | 151.0 [148.8–153.3] | 97.9 [89.6–115.8] |
| Zoom [−0.125, 0.125) | 7.4 [7.4–7.5] | 339.8 [337.6–345.5] | 9.9 [9.7–10.0] | 91.7 [90.3–93.5] |

Each cell shows the median [minimum–maximum] of five process means. Use NumPy default_rng seeds 319–323, uniform positions in [−0.5, 0.5) then independent standard normal real and imaginary parts. For each case, warm up once and average 100 calls into a reused output. The Blood loop timed only plan execution with `std.perf.now_ns()`, excluding setup and foreign calls. No warm Blood heap allocations were observed. The direct reference timed NumPy `matmul` with a precomputed C-order complex128 exponential matrix and an output array, including Python dispatch. We used one worker, Intel CPU 4 or Apple default scheduling, and compared results after timing. The [specialist formulas](special.md) give the matrix entries.

## MPI and file throughput

The [end-to-end probe](../bench/special.py) uses a shifted unit impulse with a separable analytic reference for every output element. Times include plan creation, conversions and both transposes. Ranges are minima and maxima across five runs on shared machines. Throughput counts input points once. Setup of the reference, process launch and verification are outside timing.

**MPI ran entirely on one Intel laptop.** Open MPI 5.0.11 and mpi4py 4.1.2 used 1–4 processes, a 1024 × 1024 matrix and 128 × 128 complex tiles (256 KiB maximum payload). Each entry uses the maximum elapsed time across ranks, including control collectives, communicator setup and both redistribution steps. Five separate launches per rank count used default placement. A second series interleaved rank counts and bound ranks in order to logical CPUs 4–7.

| Ranks | Default ms | Mpoints/s | Bound ms | Mpoints/s |
|---:|---:|---:|---:|---:|
| 1 | 88.6 [41.0–111.9] | 11.8 | 150.1 [27.7–274.5] | 7.0 |
| 2 | 24.3 [15.3–29.3] | 43.1 | 69.0 [49.5–91.6] | 15.2 |
| 3 | 21.4 [14.1–78.7] | 49.1 | 32.2 [11.0–70.5] | 32.6 |
| 4 | 41.4 [16.4–82.1] | 25.3 | 15.7 [10.5–20.9] | 66.7 |

The wide spread and reversal at four ranks make speedup estimates unreliable. This tests real process communication on one host. Network transport and cluster scaling remain unmeasured. Smaller 2D, 3D and 4D inputs checked uneven slabs in both directions against NumPy, including ranks with unequal message lengths. Tile edges 1 and 2 produced identical arrays. Each run also exercised collective rejection of a malformed slab and, with multiple ranks, inconsistent tile settings.

**File transforms** used 4096 × 4096 complex doubles (256 MiB), an 8 MiB I/O budget and five iterations in one process. The sparse input and warm filesystem cache favor reads. Both temporary matrices were written in full. Timings include opening the input, reads, writes, output fsync, publication and temporary file cleanup. They describe the application path, with no claim of cold physical disk bandwidth.

| Host | Median seconds [range] | Mpoints/s | Peak process RSS |
|---|---:|---:|---:|
| Intel Linux | 1.351 [1.269–1.961] | 12.4 | 37.2 MiB |
| Apple M4 Pro | 2.504 [2.477–2.581] | 6.70 | 48.7 MiB |

On Linux the process ran with a hard 192 MiB virtual address space limit, smaller than a single matrix. The Apple run had no address space cap. RSS includes the interpreter and reference checks. The algorithm still needs a complete row and its plan in memory.

After [building the library](bindings.md), choose a disk-backed temporary directory with room for the files. On Linux use the following commands. On macOS select the dylib and omit `--limit`. MPI requires a separate installation.

```sh
export PYTHONPATH="$PWD/bindings" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLOOD_THREADS=1
python3 bench/special.py "$out/libbfft.so" disk --limit --repeats 5
for p in 1 2 3 4; do
  for run in 1 2 3 4 5; do
    mpirun -n "$p" python3 bench/special.py "$out/libbfft.so" mpi
  done
done
```

For the bound series, put the five-run loop outside the rank loop and use `mpirun --map-by pe-list=4,5,6,7:ordered -n "$p"` with the same script arguments on Open MPI. Choose available core IDs for your system.

## Coverage across releases

- [CPU comparisons](portability-results.md) include RustFFT/RealFFT, FFTW, oneMKL, AOCL-FFTZ, PFFFT, CMSIS-DSP and Accelerate. The v0.4.0 README used those v0.2.0 measurements. See [current comparisons](performance-041.md) for v0.4.1. Blood often wins single-worker real pairs against RealFFT. In the earlier measurements, PFFFT had lower median times on both machines and oneMKL led the four-worker panel.
- [Precision experiments](precision-results.md) compare fixed point with CMSIS-DSP and extended precision with FFTW. See [other transforms](transform-results.md) for complex and real-to-real measurements. [Streaming](streaming.md) covers CPU STFT and FIR processing.
- [OpenCL measurements](../bench/gpu/README.md) cover f32 GPU batches on NVIDIA, Intel and Apple, with v0.3.0 head-to-head timings against cuFFT and VkFFT on NVIDIA. Resident Blood execution was slower. Transfers narrowed the gap. Apple OpenCL is deprecated, and only host elapsed time was reliable there.
- [The v0.4.0 regression panel](../BENCHMARKS.md#v040-regression-checks) found single-worker medians within 0.1% of v0.3.0, with unchanged stripped core clients. Native, Node and Bun checks each ran 6,840 independent core comparisons per configuration, including SIMD128 and scalar WebAssembly. These engine results apply to the core, not the native adapters.
- [Portability evidence](portability.md) distinguishes cross-builds and generic instruction paths from physical hardware. Older x86, AVX-512, Arm servers, SVE, RVV, embedded boards, AMD GPUs, rocFFT and ArmPL lack target timings here. There are no new vendor comparisons for MPI, file, CZT or NUFFT workloads. The native bindings are source builds. The disk adapter supports matrices, the distributed adapter uses slabs, and the NUFFT supports one-dimensional types 1 and 2.
