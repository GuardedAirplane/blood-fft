# Choosing a build and a plan

This guide covers [v0.4.2](../README.md#quick-start) with Blood 0.0.23. Pin all FFT dependencies to the same tag. The v0.1.0 tag predates the conservative x86 probe, grid policy and WebAssembly changes.

**Choose a compatible executable before starting it.** The compiler sets the instruction baseline for the whole program. A planner can only change how that program uses memory and workers. In particular, a Portable plan inside an AVX2 executable still needs AVX2. For a single binary, build for the least capable deployment target. Check the [Blood defaults](https://github.com/anomalyco/blood/blob/v0.0.23/docs/blood-defaults.md#cpu) and [supported targets](https://github.com/anomalyco/blood/blob/v0.0.23/docs/targets.md) for the pinned compiler.

## Native applications

* **Intel and AMD x86-64** share the same code. Blood's standard build requires x86-64-v3. For older CPUs or unknown VM features, set `BLOOD_CPU=generic` when building the application on a supported build machine. Baseline x86-64 can still use SSE2. See the FMA cost below. The distributed compiler itself needs v3.
* **Apple silicon** uses the native arm64 build. **Linux arm64** defaults to Armv8.2-A with dot product and LSE. Use `BLOOD_CPU=generic` for older Armv8-A machines. Both use the same four-lane expressions, with LLVM splitting wide operations for NEON.
* **Unknown or translated host** — use the executable's guaranteed baseline and pass `.Portable` explicitly. Avoid inferring process capabilities from the kernel name or the build machine.

**Generic x86 cost.** Blood 0.0.23 exposes no FMA feature query. By default a generic build preserves fused rounding through scalar math library calls. To avoid that cost, set `const NATIVE_FMA: bool = false` in [fft/cpu.blood](../fft/cpu.blood) in a local source copy for the generic build. Keep `BLOOD_CPU=generic`. This uses the same separate multiply and add operations as WebAssembly, with slightly different rounding. This setting covers the real FFT packet kernels. Double-double arithmetic in `fft.precision` still needs exact fusion to recover product errors. Leave the default for v3, v4 and arm64. Include this setting in cache keys.

For a mixed Linux fleet, build three executables on x86-64 and use the [baseline selector](../examples/x86.c). Substitute your entry point for `app.main`. The selector uses [GCC's CPU built-ins](https://gcc.gnu.org/onlinedocs/gcc/x86-Built-in-Functions.html), including OS vector-state support. Compile the selector and its dependencies for the oldest supported CPU. Run from the directory containing the binaries. This example keeps the default rounding for all three, including the [cost of generic FMA](portability-results.md#generic-x86), and passes the selected tier as the first application argument.

We verified v4 compilation only. Before shipping that tier, test it on compatible hardware. To cap this launcher at v3, assign `cpu = "x86-64-v3";` inside the v3 check in the selector and omit v4 from the build loop.

```sh
gcc -O2 -march=x86-64 examples/x86.c -o pick
for cpu in generic x86-64-v3 x86-64-v4; do
  BLOOD_CPU="$cpu" blood build app.main --release --opt 3 --lto full -o "app.$cpu" || exit 1
done
cpu=$(./pick) || exit 1
exec "./app.$cpu" "$cpu" "$@"
```

## Automatic scheduling

Real FFT constructors take the architecture from the application at plan creation. No query runs inside a butterfly or on successive executions. Use `planner.profile()` to inspect the resolved hint. With a positive v4 probe, the planner can choose a 64-byte scheduling profile. Blood 0.0.23 has no runtime AVX2 or FMA query. An Avx2 hint on an x86-64 host describes the **cost model**, never a guarantee of instruction support.

| Host | Default schedule |
|---|---|
| Unknown architecture or WebAssembly | Portable |
| AArch64, including Apple silicon | Neon |
| x86-64 with a positive Blood v4 probe | Avx512 |
| Other x86-64 | Avx2 for fused builds, Portable for split products |

The default argument evaluates `std.os.host_arch_raw()` in the caller. A fetched package without host access should accept a profile from its application or pass `.Portable` explicitly. A wrapper can also forward the same default argument as the [DSP constructors](../dsp/stft.blood). This keeps the core free of host service grants. Use an explicit hint on a translated host or when replaying a plan across machines.

To choose once for several plans, use `let cpu = fft.host_profile(std.os.host_arch_raw())` at the application boundary. For a conservative x86 choice use `fft.cpu_for(std.os.host_arch_raw())`. That helper keeps the Portable profile on x86 without a positive v4 probe unless the caller guarantees a v3 baseline. For example, after running the selector above, pass its result to the application.

```blood
let tier: str = provide { std.sys.SystemEnv } { std.sys.Env.arg(0u64) } ?? ""
let cpu = fft.cpu_for(std.os.host_arch_raw(), tier == "x86-64-v3" || tier == "x86-64-v4")
```

The [v4 probe](https://github.com/anomalyco/blood/blob/v0.0.23/std/cpu.blood) includes OS-enabled ZMM state. It returns false on generic builds. The hint never enables a wider instruction. Give each build a distinct cache identity, including compiler flags, CPU features and the actual worker pool.

Instant counts bytes at the chosen precision. On Avx2 and Avx512, a grid needs at least 1 MiB of real input, eight rows, eight samples per row and a requested limit of at least four workers to choose four workers. A 256 × 512 grid qualifies in f64 and stays serial in f32. These profiles process a single large binary row serially under Instant. Timed search and explicit parallel calls can still split the row.

On the same x86 profiles, Instant also chooses four workers for batches of at least 65,536 samples with 256–4,096 samples per row, a binary or smooth packet kernel and a budget of at least four. Rader batches have a [separate rule](real-plans.md#adaptive-planning). Since v0.4.2, a previously serial batch can therefore allocate worker buffers. Use `p.parallel()?` with a multi-worker choice. To keep using `p.serial()?`, set the worker budget to one. A multi-worker choice returns `UnsupportedLength` from `serial()`.

Instant cannot inspect the pool. Match the limit to its actual width. A width of one runs a grid serially, but a two-thread pool can still execute four tasks. Use one for the smallest workspace. The [planning guide](planning.md) records the earlier behavior and offline choices.

## WebAssembly

Build two versions of the same entry point. A runtime without SIMD cannot instantiate a module containing SIMD instructions, even behind an untaken branch. The [selector](../examples/wasm.mjs) validates a small SIMD128 module before downloading either file. Let errors from the selected application surface normally.

```sh
BLOOD_CPU=-msimd128 blood build app.root --release --opt 3 --lto thin \
  --target wasm32-unknown-unknown --emit cdylib -o simd.wasm
BLOOD_CPU=-mno-simd128 blood build app.root --release --opt 3 --lto thin \
  --target wasm32-unknown-unknown --emit cdylib -o scalar.wasm
```

```js
import { selectWasm } from './examples/wasm.mjs'
const url = selectWasm('simd.wasm', 'scalar.wasm')
const { instance } = await WebAssembly.instantiateStreaming(fetch(url))
instance.exports.__wasm_call_ctors?.()
```

This example assumes a freestanding module without imports and a server sending `application/wasm`. The scalar variant still needs Blood's other WebAssembly features such as bulk memory. The same choice of CPU flags works for WASI. Both builds use one worker with Blood 0.0.23. Grid and batch plans skip the private worker buffers. The planner skips parallel candidates, including quarter splits, even if the caller requests more workers. Use Instant or a compatible record where a live clock is unavailable.

Eligible wide-vector native profiles have an additional [eight-lane f32 path](real-plans.md). [Single-precision packet operations](../fft/real/single/vectors.blood) keep four real and four imaginary lanes separate on WebAssembly and in the unfused generic build. Other native builds can combine the two halves for real coefficients. Standard WebAssembly uses separate multiply and add, so expect small rounding differences from native fused operations.

## Reproducing the checks

* `./check-work.sh --wasm node bun` runs native and downstream module comparisons. A SIMD engine runs both builds. A scalar-only engine checks automatic fallback. With Bun 1.5.0 use `BUN_JSC_useWasmSIMD=false python3 scripts/reference.py --wasm bun` to exercise that path.
* `python3 scripts/wasm.py node bun --before "$previous"` measures both builds using the host clock on SIMD-capable engines. Use a checkout or archive of the prior source tree. Omit `--before` to compare SIMD with scalar alone.
* For an older CPU smoke test, run `cpu=$(qemu-x86_64 -cpu Nehalem ./pick)`, check for `generic`, then run `qemu-x86_64 -cpu Nehalem "./app.$cpu" "$cpu"`. Use the same emulated CPU for both steps. Confirm the distribution's loader and libc support it.

See [hardware results, cross-build limits and regressions](portability-results.md).
