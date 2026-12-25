# <img src="docs/fft.png" width="56" height="56" alt=""> fft

Real fast Fourier transforms in Blood 0.0.22. Both single and double precision support arbitrary positive lengths, row-major arrays of any rank and parallel batches. A plan owns its tables and workspace. You own the input and output buffers. The inverse includes normalization.

**0.1.0 is in private development.** There is no public release tag. The library has no external dependencies or FFI. The `fft` package needs no capabilities. The optional `fft.parallel` package schedules work on Blood Tasks.

## Try it

From a Blood 0.0.22 project with read access, add the core and commit the resulting `package.lock`. Serial applications can set `caps: []`, including for multidimensional transforms.

```sh
blood pkg add https://git.godfreyhendrix.com/GodfreyHendrix/blood-fft.git --branch main --path fft --name fft
blood check
```

Add this test to a consumer package.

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

Use `fft.real.single` for f32. This example transforms an image with 11 rows and 15 columns.

```blood
test "single precision grid" {
    let plan = fft.real.single.NdPlan.new([11, 15])?
    let x = Vec.filled(plan.len(), 1.0f32)
    let z = Vec.filled(plan.bins(), fft.real.single.Complex { re: 0.0, im: 0.0 })
    assert plan.bins() == 11 * 8
    plan.forward(x, mut z)?
    assert (z[0].re - 165.0).abs() < 0.001
}
```

## Choosing a plan

Each namespace provides the same constructors, `len()`, `bins()`, `forward(input, mut bins)` and `inverse(bins, mut output)`. Reuse plans across calls. Independent streams need separate plans.

| Constructor | Input layout | Execution |
|---|---|---|
| `Plan.new(n)` | One row of n real values | Serial by default. Optional `forward_parallel` and `inverse_parallel` |
| `PowerOfTwoPlan.new(n)` | One row, power of two from 2 through 2³⁰ | Serial, [smaller executable](BENCHMARKS.md#release-executables) |
| `NdPlan.new(shape)` | Flat row-major array, last dimension contiguous | Serial, separable along each axis |
| `ParallelPlan.new(shape, workers)` | Same as NdPlan | Rows and then independent lines along outer axes |
| `ParallelPlan.batch(n, count, workers)` | count independent contiguous rows of n values | Parallel across rows, with no transform between rows |

For a small application with fixed power-of-two blocks, use the narrower plan. It calls the same packed kernels and rejects other lengths with `Error.UnsupportedLength`. Use `Plan` for all positive lengths, including 1.

```blood
test "small audio block" {
    let p = fft.real.single.PowerOfTwoPlan.new(1024)?
    let x = Vec.filled(p.len(), 0.0f32)
    x[1] = 1.0
    let z = Vec.filled(p.bins(), fft.real.single.Complex { re: 0.0, im: 0.0 })
    p.forward(x, mut z)?
    assert (z[256].im + 1.0).abs() < 0.00001
}
```

## Parallel execution

Keep the core dependency. Add `.Scheduler` to the application's `caps` and grant it only to the task adapter. Both dependencies must resolve to the same revision. When updating, run `blood pkg update` together for the two packages.

```sh
blood pkg add https://git.godfreyhendrix.com/GodfreyHendrix/blood-fft.git --branch main --path parallel --name fft.parallel --caps Scheduler
blood check
```

Provide `fft.parallel.Pool` once around the processing loop. It binds both precisions to the standard pool. If the application already provides `std.tasks.Tasks`, add `fft.parallel.OnTasks` to that `provide` block instead.

```blood
test "independent blocks" {
    provide { fft.parallel.Pool } {
        let p = fft.real.ParallelPlan.batch(480, 12, 4)?
        let input = Vec.filled(p.len(), 1.0f64)
        let bins = Vec.filled(p.bins(), fft.real.Complex { re: 0.0, im: 0.0 })
        p.forward(input, mut bins)?
        assert p.bins() == 12 * 241
        assert (bins[241].re - 480.0).abs() < 1e-10
    }
}
```

Worker count is a positive upper bound on private workspaces, capped at the number of real rows. The runtime decides how many execute simultaneously. Use the serial plans for small grids. The parallel variants have extra scheduling, storage and data movement costs. A single large binary row can use the explicit parallel methods on `Plan`, which process four independent quarters at lengths of 65,536 or above. Other lengths and single-threaded runtimes fall back to serial processing.

## Migrating from rfft

1. Run `blood pkg remove rfft` and use the core installation command above. Remove the old scheduler grant if no other code needs it.
2. Replace `rfft.` with `fft.real.` and `rfft.single.` with `fft.real.single.`. Blood resolves qualified names directly. The shapes, normalization, errors and existing plan methods are unchanged.
3. For parallel calls install the adapter and update the provider as above. Helpers that forward the effect need `needs { fft.real.Dispatch }` or `needs { fft.real.single.Dispatch }` for their precision. The [dispatch operations](fft/real/dispatch.blood) and their opaque workspace types are for the adapter. Applications use the plan methods.
4. Check and test the application, then commit its updated manifest and lockfile.

## Numerical contract

- The forward convention is exp(−2πijk/N). Each row of length n produces floor(n/2) + 1 complex bins in natural order. For a grid, only the final dimension shortens. A real [3, 4, 5] grid has a [3, 4, 3] spectrum. Supply the original real shape to the plan in both directions.
- Each inverse axis includes 1/n. Remove caller-side scaling when migrating from an unnormalized inverse. Inputs are preserved. The package does not expose a general complex-to-complex API.
- A one-dimensional or batch inverse rejects nonzero imaginary DC and, for even lengths, Nyquist components. The last bin of an odd length can be complex. N-D boundary planes can contain complex values. N-D inverses use the real projection of row endpoints **after** the outer inverses, including when outer axes are singletons. This follows the real-output convention of `irfftn`.
- `Error.UnsupportedLength` covers zero lengths, an empty shape, totals above 2³⁰ real elements and zero workers. `Error.WrongBufferLength` and `Error.NonRealEndpoint` report invalid calls before writing to the destination. Error types live in the selected precision namespace.
- The element cap is an arithmetic limit. Actual limits depend on address space and free memory. Tables, padded convolutions, staging and worker buffers can require several times the input size. The API assumes finite data in a representable range. It does not check for numerical overflow.

## Implementation

[The one-dimensional planner](fft/real/plan.blood) chooses an algorithm at construction. All four paths return the same natural-order bins and normalized inverse.

- [Power-of-two transforms](fft/real/lib.blood) combine digit permutation with the opening pass. Small transforms through 64 points need no scratch buffer. Large transforms split into cache-local quarters. On Linux, serial real transforms from 131,072 points visit the opening permutation in tiles and combine the last forward stage with the real split. The other targets retain sequential stores and a separate split.
- The mixed-radix SIMD path keeps groups of four complex values together from the opening pass through the real split. It handles the remaining multiples of eight with at least 32 real points and no prime factor above seven.
- [Real Rader transforms](fft/real/prime.blood) use one real convolution for prime lengths of 37 and up. The cosine terms repeat halfway through the period and the sine terms change sign. Adding and subtracting the two halves recovers both components. When the period is a power of two, the convolution fits exactly. Other periods need padding.
- [General transforms](fft/real/mixed.blood) handle the other lengths and complex axes. Even rows pack real samples in pairs. Unsupported factors use Bluestein's padded convolution or a cyclic convolution at complex lengths 257 and 65,537. [Grid plans](fft/real/grid.blood) share immutable tables while workers own disjoint storage.

[The plan API](fft/real/plan.blood) keeps checks at the public boundary. Shape contracts let Blood prove many inner accesses. For example, Blood 0.0.22 proves all 47 index operations inside the loops of the radix 2, 3, 5 and 7 packet butterflies in each precision. Run `blood profile --prove fft/real/lib.blood --limit 2000` to inspect the individual sites. Remaining range, arithmetic and contract checks stay enabled. Serial allocation tests cover representative repeated calls after setup. Task scheduling may allocate.

[Double-precision](fft/real/vectors.blood) and [single-precision](fft/real/single/vectors.blood) vector helpers differ in lane width. For real coefficients, all four real and four imaginary components fit into one eight-lane f32 vector. The f64 helpers use two four-lane vectors. The two files are maintained by hand.

All other transform code is shared. [The generator](scripts/precision.py) derives the checked-in f32 files from f64 sources. The f32 planner evaluates sine and cosine in f64 and rounds the base rotations to f32. The packed radix-four stages derive their squared and cubed rotations with f32 multiplication. Run `python3 scripts/precision.py` after changing shared code.

## Development

Use Blood 0.0.22, Git, Clang and Python with NumPy. For reproducible testing we use LLVM 23.1.8, Python 3.15.3 and NumPy 2.5.5. WebAssembly checks also need wasm-ld and either Node 26.15.1 or Bun 1.5.0. Rust 1.101.0 is only used for benchmark comparisons. The [Rust toolchain file](rust-toolchain.toml) selects this release when using rustup.

On Linux x86-64, [the CI script](scripts/ci-linux.sh) downloads checksum-verified tools into a temporary directory. It expects Node, Bash, Git, curl, tar, unzip, zstd, and the system C development tools. The Forgejo container cannot run LeakSanitizer reliably. Its workflow sets `FFT_MEMORY_TEST=guard` to run Blood's overflow and underflow guards in place of AddressSanitizer. Both environments run UndefinedBehaviorSanitizer. Run the commands below on a host to include AddressSanitizer and, where supported, leak detection.

```sh
./check-work.sh
./check-work.sh --wasm node bun
blood test --tsan
blood profile --prove fft/real/mixed.blood --limit 2000
```

The checks run the precision generator in verification mode, type checking, lint, release and sanitizer tests and a downstream numerical reference suite. The README examples run in isolated Git consumers with and without the task adapter. Tests include a direct DFT, independent inverse spectra, singleton axes, allocation budgets, invalid buffers, repeated use and serial versus parallel equivalence. [Benchmark methodology and commands](BENCHMARKS.md) cover the performance comparisons and current limitations.

[MIT license](LICENSE)
