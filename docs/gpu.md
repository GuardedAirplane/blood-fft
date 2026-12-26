# Resident GPU batches

Install [the core](../README.md#quick-start) and grant FFI only to this optional package. Build on 64-bit Linux with OpenCL headers and a linkable OpenCL loader, or on macOS with the OpenCL framework. The core and DSP packages need neither.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path gpu --name fft.gpu --allow-ffi
```

```blood
test "two resident complex rows" {
    provide { fft.gpu.Driver } {
        let p = fft.gpu.Plan.open(256, 2, .PreferGpu)?
        defer fft.gpu.Plan.close(move p)
        let data = Vec.filled(p.scalars(), 0.0f32)
        data[2] = 1.0
        data[513] = 2.0
        p.upload(data)?
        let gains = Vec.filled(2 * p.len(), 0.0f32)
        for i in 0..p.len() { gains[2*i+1] = 1.0 }
        p.set_filter(gains)?
        p.enqueue_filtered()?
        p.enqueue(.Inverse)?
        p.finish()?
        p.download(mut data)?
        assert (data[3] - 1.0).abs() < 1e-5 && (data[512] + 2.0).abs() < 1e-5
    }
}
```

`Plan.open(n, rows, policy, index)` transforms rows of n interleaved complex f32 values in place. Use `len()` and `rows()` to retrieve the row length and count. There is no stride or padding. Supply exactly 2 × n × rows scalars, real part first. Forward uses a negative exponent and inverse divides by n. Each row has natural frequency order. All policies return `.Shape` for zero dimensions or more than 2³⁰ complex elements.

- `.RequireGpu` fails with `.Unavailable` if a valid shape is unsupported on the GPU or device setup fails. Use this for GPU tests. The kernel supports powers of two from 2 through 4096, one work group per row. It needs an online OpenCL C 1.2 compiler and at least 8n bytes of local memory. Setup checks the compiled kernel’s local memory, first-axis and work-group limits, device address width and maximum allocation. A later driver or resource failure still returns `.Execution`.
- `.PreferGpu` (default) tries that device once and falls back to the synchronous Blood single-precision complex plan. Check `on_gpu()` before assuming acceleration. The optional fourth argument is a zero-based GPU ordinal across OpenCL platforms, default 0. The backend enumerates up to 32 platforms and the first 32 GPUs on each.
- `.Cpu` skips discovery. Both CPU paths accept arbitrary positive lengths within the total limit of 2³⁰ complex elements and available memory. The package still links OpenCL. For machines without a loader, use the [core complex plan](transforms.md) directly.

At lengths of 256 and above the planner first tries a Stockham kernel with 16 points per work item. The first pass uses radix 2, 4, 8 or 16 and subsequent passes use radix 16. If compilation, kernel creation or the device limit checks fail, setup retries the smaller radix kernel used for short rows. Both implementations stay on the selected device. Execution errors propagate to the caller. See [completed GPU timings](performance-041.md#gpu-batches) for the cost of setup, execution and transfers.

For repeated circular filtering, upload one row of n interleaved complex gains with `set_filter`. The blocking call copies the gains once for all rows and subsequent batches. `enqueue_filtered` computes the forward FFT and multiplies each output bin by its gain in the same kernel. Queue a normalized inverse to return to the time domain. The example multiplies by i, rotating every complex sample by a quarter turn. Ordinary `enqueue` ignores the gains.

The plan owns its queue, coefficients and buffer until close. Both paths reserve one extra row of gains at setup so replacing a filter needs no new application storage. Pass it by mutable borrow and register the deferred close immediately. Upload blocks and replaces the whole batch. Enqueue adds work to the in-order queue without a transfer or explicit flush. Execution may wait for a blocking call, so overlap with CPU work is not guaranteed. Finish waits for completion. Download also waits and copies into the caller's slice. No call retains host memory. Before the first upload, enqueue and download fail with `.Empty`. Close waits for pending work but cannot report execution errors. After `.Execution`, discard the results and close the plan. There is no mid-stream retry. Driver allocations and scheduling are outside Blood's heap counters.

This shape forces CPU fallback even on a host with a working GPU.

```blood
test "fallback and input checks" {
    provide { fft.gpu.Driver } {
        let p = fft.gpu.Plan.open(7, 1)?
        defer fft.gpu.Plan.close(move p)
        assert !p.on_gpu()
        let data = Vec.filled(p.scalars(), 0.0f32)
        assert (try p.enqueue()) is .Err(.Empty)
        data[0] = 1.0
        p.upload(data)?
        assert (try p.enqueue_filtered()) is .Err(.NoFilter)
        assert (try p.upload(data[..6])) is .Err(.Length)
        p.enqueue()?
        p.download(mut data)?
        for k in 0..7u64 {
            assert (data[2*k] - 1.0).abs() < 1e-5 && data[2*k+1].abs() < 1e-5
        }
    }
}
```

## Build and test

On Debian, the development package is `ocl-icd-opencl-dev`. A vendor driver with an OpenCL implementation is also needed for GPU execution. Blood verifies C dependencies of Git packages. Use system development headers or a Clang toolchain with the OpenCL headers installed in its resource include directory. Setting `CPATH` alone may fail for an external install.

Run `FFT_GPU_TEST=1 ./check-work.sh` for the optional examples in release and UBSan builds. Use `python3 scripts/examples.py --device 0` to require a GPU and check all supported sizes. See the [measurements and hardware limits](../bench/gpu/README.md) for tested devices, drivers and comparison commands.
