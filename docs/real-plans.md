# Real FFT plans

[Install the core](../README.md#quick-start) and use `fft.real` for f64. Both precisions accept arbitrary positive lengths up to the [size and memory limits](#numerical-contract-for-real-input-plans).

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
| `PowerOfTwoPlan.new(n)` | One row, power of two from 2 through 2³⁰ | Serial, [smaller executable](planning.md#stripped-executables) |
| `NdPlan.new(shape)` | Flat row-major array, last dimension contiguous | Serial, separable along each axis |
| `ParallelPlan.new(shape, workers)` | Same as NdPlan | Rows and then independent lines along outer axes |
| `ParallelPlan.batch(n, count, workers)` | count independent contiguous rows of n values | Parallel across rows, with no transform between rows |

For fixed power-of-two blocks, `PowerOfTwoPlan` links only the packed binary transforms and rejects other lengths with `Error.UnsupportedLength`. Use `Plan` for all positive lengths, including 1, and for the additional Stockham and reverse-stage paths on eligible inputs.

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

Keep the core dependency. Add `.Scheduler` to the application's `caps` and grant it only to the task adapter. All FFT dependencies must resolve to the same revision. Update the tag for all installed FFT packages together, then run `blood pkg update`.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.3 --path parallel --name fft.parallel --caps Scheduler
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

If several independent batches of the same row length are already contiguous, pass the total row count to one batch plan. For example, four batches of 64 rows of 1,024 samples can share a single call per direction. The output keeps the same row order. Each original batch occupies 64 × 513 consecutive complex bins. This saves three rounds of scheduling per direction for direct writes. For a live stream, include any time spent waiting for more rows when deciding how many to group.

```blood
test "group four ready batches without mixing their spectra" {
    provide { fft.parallel.Pool } {
        let planner = fft.real.single.Planner.batch(1024, 4 * 64, 4)?
        let plan = planner.parallel()?
        let input = Vec.filled(plan.len(), 0.0f32)
        for group in 0..4u64 { input[group * 64 * 1024] = (group + 1).to_f32() }
        let bins = Vec.filled(plan.bins(), fft.real.single.Complex { re: 0.0, im: 0.0 })
        plan.forward(input, mut bins)?
        for group in 0..4u64 {
            let offset = group * 64 * 513
            assert bins[offset].re == (group + 1).to_f32()
            assert bins[offset + 513].re == 0.0
        }
    }
}
```

Worker count is a positive upper bound on private workspaces, capped at the number of real rows. The runtime decides how many execute simultaneously. Use the serial plans for small grids. The parallel variants have extra scheduling, storage and data movement costs. A single binary row can use `Plan.forward_parallel` and `Plan.inverse_parallel` from 65,536 samples. Shorter rows, other factorizations and single-threaded runtimes use the serial path.

For 65,536 through 4,194,304 samples the standard adapter runs [three rounds of four tiles](../fft/real/steps.blood). The first transforms columns into the destination buffer. The second joins them by frequency and the third puts the result in natural order. The plan reuses its serial workspace. Allow for additional stack space in each task. The largest local arrays occupy 128 KiB in the opening round and 256 KiB in the join, in either precision. Larger rows use the original four-quarter split.

Custom `Dispatch` providers retain the quarter split by default. To opt in, return `true` from `steps()` and implement `step_bins`, `step_samples` and `step_packets`. Split the destination into contiguous slices of the supplied chunk length, pass the zero-based tile index to the matching `Round` method and finish all tiles before returning. The default methods run those tiles sequentially.

For independent rows, the standard adapter writes directly to disjoint output tiles when `local_rows()` is true. Each task reuses its local arrays across the tile. The two Stockham arrays use **64 KiB in f64 or 32 KiB in f32** at 4,096 samples. The Neon profile also uses Stockham for 8,192-sample f32 rows, which need 64 KiB. Allow for other stack use in addition to these arrays.

| Engine | Largest local scratch |
|---|---|
| Four-lane packets | 1,024 packets (64 KiB in f64 or 32 KiB in f32) |
| Eight-lane f32 packets | 512 packets for rows through 8,192 samples |
| Paired f32 Stockham rows | Two buffers of 64 eight-lane packets each, plus two buffers of 64 four-lane packets for a final odd row |
| Paired smooth f32 rows | 512 eight-lane packets, plus 512 four-lane packets for a final odd row |
| Real Stockham | Two buffers of 512 four-lane packets each in f64 or 1,024 each in f32 |
| Real Rader | 2,048 real samples and 256 four-lane packets, plus 128 eight-lane packets on the wide f32 path |

When the pool width is within the plan’s worker budget, the adapter can split independent rows into up to two tiles per active worker. A worker that finishes early can take another tile. Tiles contain whole rows. The adapter prefers an even number of rows per tile when that leaves enough work for every worker.

On wide x86 profiles with fused operations, the f32 kernels can process [two short Stockham rows](../fft/real/single/paired.blood) or two eligible [smooth rows](../fft/real/single/wide.blood) at once. Each row uses four lanes of an eight-lane vector and shares the phase table with its neighbor. An odd final row uses the single-row kernel. This also applies to independent batches with one worker.

Other rows use the plan’s worker buffers. Parallel plans still reserve these buffers for custom dispatchers even when the standard adapter writes directly. For a batch with N samples per row, R rows and W allocated workers, allow for W × ceil(R/W) rows of both samples and bins, plus per-worker scratch and the serial plan. For grid inverses, the first outer transform reads directly from your spectrum. Later passes reuse staging. The input remains unchanged.

Custom Dispatch providers should pass the dimension unchanged to `Worker.lines`. It borrows the input for the duration of the call. Check `plane_size()` before using `planes`. A zero size requests the line path. The low-level `forward_rows` and `inverse_rows` methods are for adapters with complete tiles and `local_rows()` true. The plan validates batch endpoints before dispatch. During a grid inverse, use `scatter_tile` or `planes` to project row endpoints after the last outer transform. Pass the original dimension through to these methods, including when splitting a row across tiles.

### Keeping workers awake

`fft.parallel.Pool` parks its workers between rounds. That suits occasional transforms, but on small and medium workloads waking them can cost more than the transform saves. The optional `fft.team` package keeps a small team awake while you run many transforms in a row. v0.4.3 does not include it, so use the first later tag in this command.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.3 --path team --name fft.team --caps Scheduler --allow-ffi
```

Add `.Scheduler` to `caps` and `ffi: Ffi { symbols: [] }` to the application's own package. Open one team around the whole processing loop, because starting it costs far more than a round. Use `On` for f64 plans and `OnSingle` for f32.

```blood development
test "many transforms on one team" {
    provide { std.tasks.PoolTasks, fft.team.Gang } {
        let planner = fft.real.single.Planner.batch(1024, 64, 4, fft.default_profile(), true)?
        let plan = planner.parallel()?
        let input = Vec.filled(plan.len(), 1.0f32)
        let bins = Vec.filled(plan.bins(), fft.real.single.Complex { re: 0.0, im: 0.0 })
        let output = Vec.filled(plan.len(), 0.0f32)
        fft.team.run(4) { team =>
            provide { fft.team.OnSingle(team) } {
                for _ in 0..100 {
                    plan.forward(input, mut bins)?
                    plan.inverse(bins, mut output)?
                }
            }
        }
        assert bins[513].re == 1024.0 && (output[0] - 1.0).abs() < 0.00001
    }
}
```

The last argument of `Planner.batch` and `Planner.grid` tells Instant that the workers stay awake. With `.Avx2` or `.Avx512` and a budget of at least four workers, it then uses four from 3,072 samples in a batch and 6,144 in a grid. With a budget of two or three workers, or a batch of two or three rows, the limits are 8,192 and 32,768. These batch limits cover rows of 64 to 8,192 samples that use a power-of-two or packet kernel. A grid needs at least 8 rows and 8 columns. Without the argument, the [usual limits](portability.md#automatic-scheduling) are 32,768 samples or more. Other profiles ignore the argument.

A waiting worker keeps its core busy for up to 1 ms and then parks. Set `fft.team.Options { spin_ns: ... }` to change that. The first few milliseconds of a new team are slower while its threads spread out over the cores, longer on a busy machine. Keep one team open rather than opening one per transform. The team is a poor fit when transforms are far apart or other threads need the same cores. `run` joins every worker before it returns, also when the body fails.

**Limits.** [One C file](../team/gang.c) holds the atomic words that start and finish a round, so the package needs `allow_ffi`. A trap inside a transform's tile ends the whole process, also in a native library where `fft.parallel` would recover. Tiles write different elements of one shared slice, which the compiler cannot check for this provider. The tests compare every result with the serial plan bit for bit on one to eight workers and run under ThreadSanitizer. Do not call POSIX `fork()` while a team is open. As with any thread pool, the child has none of the workers and can wait for them forever. In WebAssembly and on Windows a team has one worker.

Because its tasks can share an output, a team transforms strided grid axes in place and finishes large binary rows in two rounds instead of three. A custom `Dispatch` provider with the same property can return true from `shared_output()` and implement [the calls that follow it](../fft/real/dispatch.blood).

### Combining grid stages

In this checkout, the standard adapter can run a real row transform and the first complex axis on the same task when each worker can take a whole plane. On inverse grids it can scatter directly into a local buffer and finish the remaining transforms there. For a 32 × 64 × 128 grid with four workers, this reduces the forward pass from four scheduling rounds to three and the inverse from four to two. Larger tiles use the existing separate passes. The plan still reserves staging for those passes.

Allow up to 4,100 extra complex values per task for the final row scatter, or 8,320 for a whole plane, in addition to the row and column scratch. Custom `Dispatch` providers keep their existing behavior by default. To combine stages, implement [the three grid methods](../fft/real/dispatch.blood) and return true from `fused_grid()`. The default bodies run the tiles sequentially.

### Editing independent spectra in one pass

The following two examples use development APIs added after v0.4.3. To use them, replace `--tag v0.4.3` in both package commands with `--rev` followed by the same full commit ID containing these changes.

Use [`process_rows`](../parallel/pipeline.blood) when a filter needs only one row’s spectrum at a time. It keeps the forward transform, your edit and the normalized inverse on the same task. It needs no batch-sized spectrum. For example, setting the DC bin to zero removes each row’s mean.

```blood development
@derive(Copy)
struct DropDC {}

impl fft.parallel.SpectrumEdit for DropDC {
    fn apply(_op: DropDC, _index: u64, mut bins: [fft.real.Complex]) {
        bins[0].re = 0.0
    }
}

test "remove a different mean from each row" {
    provide { fft.parallel.Pool } {
        let row = fft.real.Plan.new(1024)?
        let input = Vec.filled(8 * row.len(), 0.0f64)
        let output = Vec.filled(input.len(), 0.0f64)
        for j in 0..input.len() { input[j] = (j / row.len()).to_f64() }
        fft.parallel.process_rows(row, input, mut output, 4, DropDC {})?
        for value in output { assert value.abs() < 1e-10 }
    }
}
```

Use `fft.parallel.single` and `fft.real.single` for f32. The edit must be shareable and free of effects. It receives the original zero-based row index and may run in any order. Reconstruction ignores the imaginary part of DC and, for even lengths, Nyquist. Odd lengths retain the final bin’s imaginary part.

Pass a positive worker limit and a plan with `local_rows()` true and at most 8,192 samples per row. Buffers must have equal lengths and contain whole rows, up to 2³⁰ samples total. Empty buffers are valid. Each task uses up to 1,026 complex values for rows through 1,024 samples or 4,098 for longer rows, in addition to the row scratch. Use the separate batch calls for other plans, for edits that depend on other rows or to retain the full spectrum.

### Processing ready frames from independent streams

Use [`StreamPlan`](../parallel/stream.blood) when several channels have a window of frames ready. A task owns a contiguous group of streams for the whole call. It can start its next frame as soon as its own work allows. The caller gets all the output when the tasks finish. The plan reuses its FFT tables across calls. The task pool chooses threads each time, so a stream can run on a different thread on a later call.

The buffers are flat, with all frames of stream 0 first, then all frames of stream 1, and so on. The edit receives the zero-based row number `stream * frames + frame`. A plan fixes the samples per frame and number of streams. Each call can supply a different number of frames, including zero. This example removes each frame’s mean across three channels.

```blood development
test "filter windows of different sizes on the same streams" {
    provide { fft.parallel.Pool } {
        let plan = fft.parallel.StreamPlan.new(256, 3, 2)?
        for frames in [4u64, 1] {
            let rows = plan.streams() * frames
            let input = Vec.filled(rows * plan.len(), 0.0f64)
            let output = Vec.filled(input.len(), 0.0f64)
            for i in 0..rows { input[i * plan.len()] = (i + 1).to_f64() }
            plan.process(input, mut output, DropDC {})?
            for i in 0..rows {
                let mean = (i + 1).to_f64() / plan.len().to_f64()
                assert (output[i * plan.len() + 1] + mean).abs() < 1e-10
            }
        }
    }
}
```

The example uses `DropDC` from the previous section. The same row, scratch and endpoint rules apply. Use `fft.parallel.single.StreamPlan` for f32. The worker limit is capped at the number of streams. One stream or a one-worker pool runs serially. Every stream must have the same number of complete frames and both buffers must have the same length. The plan checks lengths before writing.

Choose the window based on how long the application can wait. If it needs each frame immediately, process it as soon as it arrives. If rows are already in frame order and the edit can use that order, `process_rows` can filter them directly without rearranging samples. Use separate batch transforms when the edit needs spectra from other rows.

## Adaptive planning

Use **Instant** for low setup cost. All existing constructors use deterministic policies. For more control, create a `Planner`, then build a plan once outside the processing loop. A planner stores choices and shape data. Only the resulting plan owns tables and scratch space.

```blood
test "reuse an Instant choice" {
    let p = fft.real.Planner.row(1331)?
    let plan = p.plan()?
    assert plan.bins() == 666
    let key = fft.CacheKey { machine: 7, build: 19 }
    let bytes = p.save(key)
    let next = fft.real.Planner.row(1331)?
    assert next.restore(key, bytes)
    assert p.choice() == next.choice()
}
```

Real plans choose a [scheduling profile](portability.md#automatic-scheduling) at construction without querying the host architecture. The default assumes Apple silicon on macOS and x86-64 on Linux and Windows. Use `.Neon` on Linux Arm64. To pin a schedule, supply `.Portable`, `.Neon`, `.Avx2` or `.Avx512` as the final CPU argument. The compact `PowerOfTwoPlan` retains its portable default and one packed kernel family. The C ABI uses a fixed portable profile.

The profile can change operation order and last-bit rounding. Pin the profile and compiler settings for repeatability. It cannot make a v3 binary run on an older x86 machine. [Choose a compatible build](portability.md) first.

```blood
test "inspect and pin a scheduling profile" {
    let automatic = fft.real.Planner.row(512)?
    assert automatic.profile() == fft.default_profile()
    let fixed = fft.real.Planner.row(512, 1, .Portable)?
    assert fixed.profile() == .Portable
}
```

| Request | Materialize | Behavior |
|---|---|---|
| `Planner.row(n)` | `p.plan()?` | Serial, uses the same kernels as Plan |
| `Planner.grid(shape)` or `Planner.batch(n, count)` | `p.serial()?` | Serial, including independent batches |
| Any of these with a worker limit, e.g. `Planner.row(n, 4, .Neon)` | `p.parallel()?` | Requires a Dispatch provider when executing, even if the choice uses one worker |

`p.profile()` reports the resolved schedule. `p.choice()` reports the row kernel, preferred tiling and grid block, and worker budget. `p.select(0)` resets to Instant. The planner considers up to 64 row workspaces, bounded by the requested workers and row count. Large binary rows can instead issue four tasks at a time. If a smaller budget would be exceeded by the available pool, the plan executes serially. Grid blocks can shrink at stride boundaries. If the tile would exceed 64 KiB the plan falls back to the default traversal. This can process four adjacent columns together on smooth outer axes from 12 through 1,024.

**Instant uses at most four workers.** With a limit of at least four, the `.Avx2` and `.Avx512` profiles choose four workers at the following thresholds in either precision.

| Workload | Minimum work |
|---|---|
| Single binary row | 65,536 samples |
| Grid | 65,536 samples, at least eight rows and eight samples per row. Rows of eight or nine also need 512 KiB of real input in total. |
| Batch of binary or packet rows | 32,768 samples total for 256–4,096 samples per row, or 65,536 total for 64–8,192 samples per row |
| Batch of Rader rows | 8,192 convolution points summed over all rows, including padding |

With two or three workers available, these x86 profiles also split batches of binary or packet rows at 65,536 samples total and 64–8,192 samples per row. Each plan uses at most its requested worker count.

Other native profiles and smaller pools can split Rader batches when two transforms per row total at least 256 KiB of real samples. `.Neon` also considers parallel execution from 256 KiB of real input. `.Portable` and WebAssembly always select one worker under Instant.

Use `p.parallel()?` with a multi-worker budget. To force a serial plan, request one worker. Compare `ParallelPlan.new`, `ParallelPlan.batch` or `search_parallel` with the actual pool width and memory budget.

### Optional offline search and files

Install only the adapters you need, at the same tag as the core. Add `.Clock` for timing and `.Fs` for files to the application's capabilities. Neither adapter depends on the other.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.3 --path tune --name fft.tune --caps Clock
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.3 --path cache --name fft.cache --caps Fs
blood check
```

```blood
test "measure and restore a single precision grid" {
    provide { std.sys.Clock.Live, std.sys.MemFs } {
        let p = fft.real.single.Planner.grid([17, 33])?
        let tried = fft.tune.single.search(mut p, .Measured)?
        assert tried <= 4
        let key = fft.CacheKey { machine: 7, build: 19 }
        assert fft.cache.single.save("/grid", p, key)?
        let q = fft.real.single.Planner.grid([17, 33])?
        assert fft.cache.single.load("/grid", mut q, key)?
        let plan = q.serial()?
        assert plan.len() == 561
    }
}
```

```blood
test "compare worker counts" {
    provide { fft.parallel.Pool, std.sys.Clock.Live } {
        let p = fft.real.Planner.batch(480, 8, 4)?
        let _ = fft.tune.search_parallel(mut p, .Exhaustive)?
        let plan = p.parallel()?
        assert plan.len() == 3840
    }
}
```

**Measured** tries at most four choices through 2²¹ real points. **Exhaustive** tries every enumerated choice regardless of size. Each trial builds one temporary plan, warms up and times three or seven groups of at most 32 normalized pairs on disposable data. These are work limits, with no wall-time guarantee. Search returns the number tried. A single choice, an oversized Measured request or a clock that fails to advance leaves Instant selected. Use `search` for a worker limit of one and `search_parallel` for other limits. Timing noise can select a slower alternative. Live-clock tuning was verified on Linux and macOS. On WASI, use Instant or restore a compatible record. The live clock failed to link in our Blood 0.0.23 WASI test (missing `__wasi_clock_time_get`). See [planning measurements](planning.md).

Cache only choices. Rebuild saved choices after an upgrade. Records from v0.1.0, v0.2.0, v0.3.0, v0.4.0, v0.4.1 and v0.4.2 miss in v0.4.3. Replace the example IDs with nonzero application fingerprints of the architecture, CPU model, features, cache and pool configuration, and of your exact build including compiler options. Change them whenever those inputs change. With either ID set to zero, `p.save` returns an empty byte vector. In that case `p.restore`, `fft.cache.save` and `fft.cache.load` return false without accessing storage. A hit still constructs fresh tables and workspaces. The record also binds the library and format versions, target OS, CPU profile, precision, complete shape, row-major strides, layout, inverse scaling and requested worker limit. Incompatible data returns false without changing the selection. Treat file errors such as a missing or oversized file as a miss if appropriate. File saves use atomic replacement without a power-loss durability guarantee. Keep caches in an application-controlled directory. Records are validated choices, without authentication.

## Migrating from rfft

1. Run `blood pkg remove rfft` and use the [core installation command](../README.md#quick-start). Remove the old scheduler grant if no other code needs it.
2. Replace `rfft.` with `fft.real.` and `rfft.single.` with `fft.real.single.`. Blood resolves qualified names directly. The shapes, normalization, errors and existing plan methods are unchanged.
3. For parallel calls install the adapter and update the provider as above. Helpers that forward the effect need `needs { fft.real.Dispatch }` or `needs { fft.real.single.Dispatch }` for their precision. The [dispatch operations](../fft/real/dispatch.blood) and their opaque workspace types are for the adapter. Applications use the plan methods.
4. Check and test the application, then commit its updated manifest and lockfile.

## Numerical contract for real-input plans

- The forward convention is exp(−2πijk/N). Each row of length n produces floor(n/2) + 1 complex bins in natural order. For a grid, only the final dimension shortens. A real [3, 4, 5] grid has a [3, 4, 3] spectrum. Supply the original real shape to the plan in both directions.
- Each inverse axis includes 1/n. Remove caller-side scaling when migrating from an unnormalized inverse. Inputs are preserved.
- A one-dimensional or batch inverse rejects nonzero imaginary DC and, for even lengths, Nyquist components. The last bin of an odd length can be complex. N-D boundary planes can contain complex values. N-D inverses use the real projection of row endpoints **after** the outer inverses, including when outer axes are singletons. This follows the real-output convention of `irfftn`.
- `Error.UnsupportedLength` covers zero lengths, an empty shape, totals above 2³⁰ real elements and zero workers. It also reports incompatible requests. `p.plan()` requires a row, both `p.plan()` and `p.serial()` require a one-worker choice, and `fft.tune.search` requires a one-worker limit. `Error.WrongBufferLength` and `Error.NonRealEndpoint` report invalid calls before writing to the destination. Error types live in the selected precision namespace.
- The element cap is an arithmetic limit. Actual limits depend on address space and free memory. Tables, padded convolutions, staging and worker buffers can require several times the input size. The API assumes finite data in a representable range. It does not check for numerical overflow.

## Implementation

[The one-dimensional planner](../fft/real/planner.blood) chooses an algorithm at construction. All paths return the same natural-order bins and normalized inverse.

- [Direct real Stockham passes](../fft/real/stockham.blood) process four real sequences together. Each pass stores only the nonnegative frequencies and the final radix writes natural bin order. Two scratch buffers and the rotations take at most three real rows of element storage. On fused Neon profiles the planner uses this path for binary lengths from 128 through 32 KiB of input. On wide x86 profiles it covers 128–1,024 in f64 and 128–2,048 in f32, where each length has its own eight-lane kernel. Builds for macOS stop at 512 in f32 and stay on four lanes. The [kernel measurements](roofline.md) explain the original crossover.
- [Packed power-of-two transforms](../fft/real/lib.blood) combine digit permutation with the opening pass. Small transforms through 64 points need no scratch buffer. Large transforms split into cache-local quarters. For large working sets the planner tiles the opening permutation and combines the last forward stage with the real split. It uses the CPU profile and scalar size to choose the crossover. With `.Avx2` or `.Avx512` on fused builds outside macOS, f32 rows of 65,536, 262,144 and each further factor of four stay in eight-lane blocks from the opening to the split. They reuse the four-lane scratch and tables. A contiguous copy of the inner rotations adds about 10% to the plan.
- The mixed-radix SIMD path normally keeps groups of four complex values together from the opening pass through the real split. It handles the remaining multiples of eight with at least 32 real points and no prime factor above seven. The general planner can also use this layout with paired stages for factors from 11 through 31 when packing saves enough packets.
- [Folded real transforms](../fft/real/folded.blood) keep the independent frequencies from each opening butterfly. For smooth rows the planner prefers a radix of 7, 6 or 5 with at least four butterflies, then 3 for lengths above 31. These plans appear as `.General`.
- The [paired real opening](fft-costs.md#keep-only-the-independent-frequencies) can leave multiple factors from 11 through 31 for the remaining passes. For example, a 143-point row has eleven columns of 13 samples. Each column needs seven independent frequencies in two four-lane packets. The remaining eleven-way pass applies rotations on input in the forward direction and on output in the inverse. The [planner compares packet counts](row-performance.md) and can instead open with a small radix or pack pairs of samples.
- For short rows without a suitable opening, the direct real transform pairs opposite samples and processes up to eight frequencies per iteration. The table also handles even lengths, whose middle sample contributes alternating signs. This path covers remaining lengths through 31 and remaining odd rows through 63, including the seven primes from 37 to 61. It has no separate complex work line.
- The [folded cyclic opening](fft-costs.md#use-the-exact-period-when-enough-columns-fit) handles selected lengths of the form r × p, with r from 3 through 7 and p a prime from 37 through 8,192. A real radix-r butterfly leaves at most four independent values, so one four-lane Rader convolution handles them together. The choice depends on the factors of p − 1 and the width of the alternative padded transform. The planner reports `.General`.
- [Real Rader transforms](../fft/real/prime.blood) use one real convolution for prime lengths of 67 and up. The cosine terms repeat halfway through the period and the sine terms change sign. Adding and subtracting the two halves recovers both components. If the period is divisible by eight and has only factors 2, 3, 5 and 7, the convolution fits exactly. Otherwise the plan chooses a padded width covering positive and negative lags. It skips the zero upper half on input and discards the unused upper half on output. With fused arithmetic on wide CPUs, eligible padded f32 convolutions with 256–2,048 real samples keep the filter product in eight-lane packets. Leave headroom for intermediate sums and products in these convolutions.
- [General transforms](../fft/real/mixed.blood) handle the other lengths and complex axes. Even rows pack real samples in pairs. Odd axes up to 31 with factors above seven use small direct tables of paired sines and cosines. For composites, [the opening pass](../fft/real/factor.blood) strips factors of 2, 3, 5 and 7, then extracts additional prime factors from 11 through 31. Each of these additional stages reuses the paired butterfly. When the remaining factor is a prime through 31, four columns share paired sums. For a remaining prime through 8,192, they share a cyclic Rader convolution when its period has only factors 2, 3, 5 and 7. The period can also include [one extra prime from 11 through 31](performance-041.md#one-more-factor-in-a-rader-convolution) in a full complex transform if enough lanes are active to cover the extra work. Both paths require at least two columns. For primes above 1,024 the planner requires [at least three](fft-costs.md#use-the-exact-period-when-enough-columns-fit). Count columns after packing for even rows.
- A complex prime length of at least 37 can also use Rader directly if its period has only factors 2, 3, 5 and 7 and is divisible by four. Remaining unsupported lengths use Bluestein's padded convolution. For odd real rows, only the first half of the spectrum is needed. A rectangular convolution needs n + floor(n/2) slots and its adjoint handles the inverse. The fused f32 path processes [four chirp rotations at a time](roofline.md#four-bin-rotations-for-odd-real-rows). For the packed even case the minimum is 2m − 1 for m = n/2. For a complex convolution the planner tries 9/16, 5/8, 3/4, 25/32 and 27/32 of the next power of two, in order, before using the full width. The width must cover all lags and leave enough lanes for the opening and final radix-four stage. Padded real Rader convolutions try only 5/8 and 3/4 before the full width.

  When the live input fits in half the padded line, the convolution can supply zeros directly to the opening butterflies. The reverse permutation can independently omit stores above the midpoint for short outputs. [See timings](performance-041.md#skipping-padding-in-chirp-convolutions). Small convolutions keep the product in vector form between FFTs. For the four-lane kernel, the second transform reads a contiguous buffer at 2,048 packets and above to avoid scattered final stores. The eight-lane f32 kernel keeps the product in packet order throughout its supported range.
- [Grid plans](../fft/real/grid.blood) share immutable tables while workers own disjoint storage. On axes from 12 to 1,024 whose only prime factors are 2, 3, 5 and 7, groups of four or eight columns combine the final butterfly with the output store. The f32 plans use eight columns with `.Avx2` or `.Avx512` on fused builds. `NdPlan.new` uses the target default. Pass `.Portable` to keep four-column strips. A complete strip must fit in both the row and the current worker tile. Eight columns reserve up to 64 KiB of extra scratch for the serial fallback and up to 64 KiB for each worker that takes part in the axis.

  For axes of up to 256 entries with a column kernel and at least one independent plane per worker, the task adapter can transform whole planes in place. This saves one dispatch and a scatter per axis. Allow 20 KiB of temporary arrays per task in f64 or 26 KiB in f32, which can process eight columns together on wide CPUs.

[The plan API](../fft/real/plan.blood) keeps checks at the public boundary. Shape contracts let Blood prove many inner accesses. For example, Blood can prove bounds for adjacent packet accesses when the butterfly specifies its input span. Run `blood profile --prove fft/real/lib.blood --limit 2000` to inspect the individual sites. Remaining range, arithmetic and contract checks stay enabled. Serial allocation tests cover representative repeated calls after setup. Task scheduling may allocate.

[Double-precision](../fft/real/vectors.blood) and [single-precision](../fft/real/single/vectors.blood) vector helpers differ in lane width. For real coefficients on fused native builds, all four real and four imaginary components fit into one eight-lane f32 vector. The f64 helpers use two four-lane vectors. The two files are maintained by hand.

The implementation builds on the [Cooley–Tukey decomposition](https://doi.org/10.1090/S0025-5718-1965-0178586-1), [Rader’s prime-length transform](https://doi.org/10.1109/PROC.1968.6477) and [Bluestein’s chirp convolution](https://doi.org/10.1109/TAU.1970.1162132). The Blood kernels and adapters live in this repository. The [comparison libraries](../bench/suite/README.md#adding-comparators) are external benchmark tools with their own licenses. No vendor source or binaries are bundled.

Outside that Stockham range, on fused `.Avx2` and `.Avx512` profiles the [eight-lane f32 engine](../fft/real/single/wide.blood) handles lengths divisible by 64 from 256 up to but excluding 65,536 whose only prime factors are 2, 3, 5 and 7. It keeps real and imaginary components in separate eight-lane vectors. The same engine serves the padded convolution in a real row when its complex width is at least 128, divisible by 32 and has only those factors. The [convolution](fft-costs.md#keep-the-convolution-in-vector-order) can keep the product in vector order at larger widths too. The 65,536 limit on this optimization applies to the real row itself. Other f32 packet rows keep the four-lane layout, but on fused builds outside macOS some of their passes load two packets and work on eight lanes at a time. Rows of at least 192 samples whose only prime factors are 2, 3, 5 and 7 do so in most passes. Folded rows, prime cycles and convolutions do so in transforms of at least 48 packets that have a radix-5 or radix-7 stage. In `PowerOfTwoPlan` and larger binary rows only the last pass and the real split do so. The remaining passes stay on four lanes, which measured faster. Short binary and eligible mixed inverses can run their butterflies in reverse stage order and write samples directly in the last permutation. Rounding may change across profiles or versions.

Apart from the vector helpers and that f32 kernel, the transform code is shared across precisions. [The generator](../scripts/precision.py) derives the checked-in f32 files from f64 sources. The f32 planner evaluates sine and cosine in f64 and rounds the base rotations to f32. The eight-lane plan evaluates each power in f64. The four-lane packed radix-four stages derive their squared and cubed rotations with f32 multiplication. Run `python3 scripts/precision.py` after changing shared code.

## Development

Use Blood 0.0.28, Git, Clang and Python with NumPy. For reproducible testing we use LLVM 23.1.8, Python 3.15.3 and NumPy 2.5.5. If you have multiple Clang installations, set `BLOOD_CC` to the absolute path of Clang 23.1.8 so WebAssembly builds use the same compiler as native builds. WebAssembly checks also need wasm-ld and either Node 26.15.1 or Bun 1.5.0. Rust 1.101.0 is only used for benchmark comparisons. The [Rust toolchain file](../rust-toolchain.toml) selects this release when using rustup.

On Linux x86-64, [the CI script](../scripts/ci-linux.sh) downloads checksum-verified tools into a temporary directory. It expects Node, Bash, Git, curl, tar, unzip, zstd, and the system C development tools. The [GitHub Actions workflow](../.github/workflows/test.yml) runs in a Node container and sets `FFT_MEMORY_TEST=guard` to run Blood's overflow and underflow guards in place of AddressSanitizer. Both environments run UndefinedBehaviorSanitizer. Run the commands below on a host to include AddressSanitizer and, where supported, leak detection.

```sh
./check-work.sh
./check-work.sh --wasm node bun
blood test --tsan
blood profile --prove fft/real/mixed.blood --limit 2000
```

The checks run the precision generator in verification mode, type checking, lint, release and sanitizer tests and a downstream numerical reference suite. The README and guide examples run in isolated Git consumers, including one without any capabilities. Tests include a direct DFT, independent inverse spectra, singleton axes, allocation budgets, invalid buffers, repeated use and serial versus parallel equivalence. [Benchmark methodology and commands](../BENCHMARKS.md) cover the performance comparisons and current limitations.

[MIT license](../LICENSE)
