# GPU forward timing

See the [v0.4.1 performance report](../../docs/performance-041.md) for updated CPU, GPU and nonuniform transform comparisons.

These v0.3.0 measurements cover in-place, unscaled, complex f32 forward transforms. Each batch has contiguous rows and one shared plan. The probe calls the shipping OpenCL backend from C. It excludes Blood wrapper costs, inverse and filtering. Each comparator uses its native planning interface, one queue or stream, and a resident device allocation. We check all output bins against shifted impulses after each process run.

For 256 rows of 1024 points on the RTX 5090 Laptop GPU, Blood took **11.35 µs resident** and **329 µs with transfers**. cuFFT took 8.07 and 322 µs. Keeping intermediate spectra resident matters more here than the difference in transform time. A single small row pays substantial fixed costs. Measure CPU execution separately for that workload.

| Device and runtime | Comparison | Resident | With transfers |
|---|---|---:|---:|
| NVIDIA GeForce RTX 5090 Laptop GPU, 620.85.02 | cuFFT 12.5.0.14 | 1.34× | 1.03× |
| NVIDIA, OpenCL 3.0 CUDA | VkFFT 1.3.4 | 1.34× | 1.00× |
| Intel Graphics, OpenCL 3.0 NEO 26.40.40196 | VkFFT 1.3.4 | 1.05× | 1.01× |
| Apple M4 Pro, macOS 27.2.1, OpenCL 1.2 driver 1.2 1.0 | VkFFT 1.3.4 | 1.02× | 1.00× |

Each ratio is the median of four matched per-shape Blood time ÷ comparator time ratios. Lower is better. Intel and Apple ranges often overlap. Small differences do not establish a reliable lead. Linux used an Intel Core Ultra 9 275HX. No AMD GPU or rocFFT runtime was available. AMD OpenCL compatibility is unverified. We did not test HIP, Metal, Vulkan, Windows or mobile devices. The macOS path relies on Apple's deprecated OpenCL framework.

## Measurement protocol

All times below are **microseconds except Open in milliseconds**. Brackets give the minimum and maximum of five process medians. The driver shuffles backend and shape order each round. Each process warms up five times and takes 31 observations. The host timer is monotonic. Frequencies, driver caches, other processes and thermal conditions are uncontrolled.

- **Open** is a single setup sample per fresh process, including discovery or device selection, context, queue, device allocations, kernel build or planning. Driver caches can survive process exit. Host input generation, process start and destruction are outside the interval. VkFFT requests a forward-only plan.
- **Upload** and **Download** time completed transfers to and from ordinary host memory, including synchronization. The three larger shapes each transfer 2 MiB in each direction.
- **Enqueue** times the host call that adds the transform to the queue. The driver can defer execution until the wait. **Wait** blocks for completion. **Resident** spans both, with input already on the device. **Total** spans upload through completed download including the resident transform and intermediate waits, excluding setup. Columns are medians of separate intervals and need not add up.
- **Device** comes from a separate profiling process. OpenCL uses the completed kernel event's START to END interval. The VkFFT probe captures its single dispatch and rejects multiple launches. cuFFT uses CUDA events on its own stream around the library call. This includes stream gaps and may include launch overhead. Device intervals overlap host work. Apple event deltas looked implausibly small for the data volume, so we omit them and compare the synchronized host times only.

### NVIDIA RTX 5090 Laptop

| Backend | N × rows | Open (ms) | Upload | Enqueue | Wait | Resident | Download | Total | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood | 256 × 1 | 100.5 [99.60–118.6] | 5.10 | 2.16 | 4.47 | 6.64 [6.50–6.76] | 5.60 | 17.30 [17.20–17.39] | 4.06 [3.87–4.45] |
| VkFFT | 256 × 1 | 110.5 [99.06–157.3] | 5.19 | 1.97 | 3.92 | 6.02 [5.81–6.34] | 5.66 | 16.87 [16.39–17.28] | 3.68 [3.65–3.78] |
| cuFFT | 256 × 1 | 97.96 [93.92–124.4] | 4.62 | 1.38 | 4.52 | 5.89 [5.87–5.89] | 5.01 | 15.53 [15.49–15.73] | 3.49 [2.69–3.55] |
| Blood | 256 × 1024 | 106.7 [104.2–222.1] | 133.8 | 3.12 | 6.96 | 10.09 [9.93–10.58] | 204.4 | 351.1 [344.4–356.8] | 6.82 [6.62–7.10] |
| VkFFT | 256 × 1024 | 102.3 [99.84–107.6] | 137.8 | 3.08 | 4.79 | 7.93 [7.75–8.12] | 202.9 | 349.2 [343.5–356.9] | 4.58 [4.38–4.70] |
| cuFFT | 256 × 1024 | 95.89 [95.19–154.5] | 133.2 | 2.22 | 5.64 | 7.87 [6.67–8.24] | 205.0 | 344.6 [340.7–379.4] | 6.02 [5.79–6.08] |
| Blood | 1024 × 256 | 100.9 [99.96–126.5] | 116.6 | 2.90 | 8.48 | 11.35 [11.26–11.67] | 202.5 | 329.3 [326.3–343.8] | 8.42 [8.35–8.51] |
| VkFFT | 1024 × 256 | 103.4 [101.0–127.7] | 120.0 | 2.77 | 5.28 | 8.04 [7.83–8.24] | 201.1 | 330.9 [326.2–333.8] | 5.57 [5.06–5.95] |
| cuFFT | 1024 × 256 | 99.86 [97.59–122.7] | 113.0 | 2.12 | 5.92 | 8.07 [7.93–8.23] | 203.9 | 322.2 [316.3–336.4] | 5.95 [5.86–6.08] |
| Blood | 4096 × 64 | 102.1 [100.8–113.7] | 102.2 | 2.88 | 10.81 | 13.70 [13.67–13.79] | 200.9 | 318.3 [316.4–321.7] | 10.56 [10.46–10.82] |
| VkFFT | 4096 × 64 | 108.5 [105.7–177.3] | 101.5 | 2.73 | 5.96 | 8.60 [8.47–9.11] | 208.4 | 319.7 [307.2–326.3] | 6.08 [5.89–6.37] |
| cuFFT | 4096 × 64 | 98.70 [95.23–112.5] | 99.81 | 1.88 | 6.41 | 8.29 [8.22–8.41] | 199.3 | 307.6 [305.4–309.9] | 5.98 [5.92–6.27] |

### Intel Graphics

| Backend | N × rows | Open (ms) | Upload | Enqueue | Wait | Resident | Download | Total | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood | 256 × 1 | 24.83 [20.80–66.50] | 82.23 | 7.45 | 66.31 | 73.67 [61.65–74.19] | 96.28 | 253.8 [249.6–265.3] | 13.23 [12.92–13.75] |
| VkFFT | 256 × 1 | 22.46 [21.46–30.57] | 85.94 | 7.75 | 65.95 | 73.05 [69.94–73.52] | 98.31 | 259.0 [253.0–263.7] | 11.98 [11.67–12.29] |
| Blood | 256 × 1024 | 24.31 [24.26–44.75] | 209.5 | 8.03 | 160.8 | 168.7 [162.1–186.7] | 200.5 | 580.5 [567.5–618.3] | 77.19 [77.08–78.44] |
| VkFFT | 256 × 1024 | 27.73 [24.53–28.69] | 211.0 | 8.13 | 146.8 | 155.8 [152.1–330.7] | 199.1 | 568.0 [552.0–1040.2] | 69.17 [69.06–69.69] |
| Blood | 1024 × 256 | 24.39 [23.57–58.53] | 211.8 | 8.23 | 184.8 | 193.1 [190.6–201.3] | 199.6 | 607.0 [596.8–614.1] | 94.17 [92.71–95.10] |
| VkFFT | 1024 × 256 | 29.14 [25.05–47.79] | 210.0 | 8.03 | 160.2 | 167.7 [162.4–184.4] | 201.4 | 580.1 [551.9–596.1] | 79.06 [78.85–79.79] |
| Blood | 4096 × 64 | 24.47 [23.33–27.04] | 211.8 | 8.07 | 211.9 | 219.6 [216.9–223.5] | 202.1 | 637.2 [623.1–653.6] | 123.6 [123.2–124.9] |
| VkFFT | 4096 × 64 | 27.58 [24.52–60.40] | 209.0 | 8.14 | 216.5 | 224.6 [219.0–234.2] | 201.3 | 636.1 [625.0–666.5] | 126.1 [125.5–129.6] |

### Apple M4 Pro

| Backend | N × rows | Open (ms) | Upload | Enqueue | Wait | Resident | Download | Total | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Blood | 256 × 1 | 22.33 [22.27–22.74] | 119.0 | 1.00 | 136.0 | 139.0 [128.0–142.0] | 129.0 | 384.0 [376.0–391.0] | — |
| VkFFT | 256 × 1 | 22.60 [22.30–23.38] | 118.0 | 1.00 | 141.0 | 142.0 [128.0–143.0] | 128.0 | 388.0 [369.0–389.0] | — |
| Blood | 256 × 1024 | 22.05 [21.76–23.56] | 183.0 | 1.00 | 161.0 | 163.0 [145.0–206.0] | 184.0 | 536.0 [482.0–653.0] | — |
| VkFFT | 256 × 1024 | 22.29 [22.18–24.98] | 220.0 | 1.00 | 183.0 | 184.0 [179.0–188.0] | 220.0 | 622.0 [615.0–645.0] | — |
| Blood | 1024 × 256 | 22.29 [22.01–23.96] | 210.0 | 1.00 | 202.0 | 203.0 [165.0–215.0] | 211.0 | 640.0 [521.0–646.0] | — |
| VkFFT | 1024 × 256 | 22.80 [22.55–23.15] | 218.0 | 1.00 | 191.0 | 192.0 [189.0–193.0] | 219.0 | 628.0 [618.0–630.0] | — |
| Blood | 4096 × 64 | 22.07 [21.69–23.15] | 218.0 | 1.00 | 244.0 | 245.0 [236.0–251.0] | 219.0 | 681.0 [626.0–690.0] | — |
| VkFFT | 4096 × 64 | 23.32 [22.62–23.76] | 218.0 | 1.00 | 208.0 | 209.0 [201.0–212.0] | 219.0 | 647.0 [634.0–662.0] | — |

## Reproduce

Use Clang 23.1.8 and Python 3.15.3. The [VkFFT 1.3.4 headers](https://github.com/DTolm/VkFFT/releases/tag/v1.3.4) and CUDA libraries are only needed for their respective probes. From the repository root, set `VKFFT` to the extracted VkFFT source directory and `OUT` to an empty build directory. Use the system OpenCL headers or set `CPATH` to the SDK include directory.

```sh
src=bench/gpu/forward.c
clang -O3 -std=c11 "$src" -lOpenCL -lm -o "$OUT/blood"
clang -O3 -std=gnu11 -DVKFFT -I"$VKFFT/vkFFT" "$src" -lOpenCL -lm -o "$OUT/vkfft"
clang -O3 -std=c11 -DCUFFT -I"$CUDA_HOME/include" "$src" -L"$CUDA_HOME/lib64" -lcudart -lcufft -lm -o "$OUT/cufft"
python3 bench/gpu/run.py --device 0 "$OUT/blood" "$OUT/vkfft" "$OUT/cufft"
```

Omit cuFFT for non-NVIDIA hardware. On macOS replace `-lOpenCL -lm` with `-framework OpenCL`. Verify that the GPU ordinal selects the same physical device in every API before comparing. The runner prints raw event deltas even on Apple. The [OpenCL specification](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html) and [cuFFT documentation](https://docs.nvidia.com/cuda/cufft/index.html) describe the timing and execution interfaces.

To exercise the Blood API, run `python3 scripts/examples.py --device 0`. This requires actual GPU execution. `--gpu` alone allows CPU fallback. We tested every supported length on all three GPUs with shifted impulses, repeated forward/inverse pairs and a resident phase-shift filter. A separate NumPy complex128 reference used seven rows of seeded random complex inputs per length for forward, independent inverse, round trip, 16 inverse/forward pairs and a complex spectral filter followed by inverse. Maximum relative L2 error across these checks was below 1.5 × 10⁻⁶.
