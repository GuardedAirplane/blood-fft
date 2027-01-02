# Choosing a build and a plan

This guide covers [v0.4.3](../README.md#quick-start) with Blood 0.0.28. Pin all FFT dependencies to the same tag. The v0.1.0 tag predates the conservative x86 probe, grid policy and WebAssembly changes.

**Choose a compatible executable before starting it.** The compiler sets the instruction baseline for the whole program. A planner can only change how that program uses memory and workers. In particular, a Portable plan inside an AVX2 executable still needs AVX2. For a single binary, build for the least capable deployment target. Check the [Blood defaults](https://github.com/anomalyco/blood/blob/v0.0.28/docs/blood-defaults.md#cpu) and [supported targets](https://github.com/anomalyco/blood/blob/v0.0.28/docs/targets.md) for the pinned compiler.

## Native applications

* **Intel and AMD x86-64** share the same code. Blood's standard build requires x86-64-v3. For older CPUs or unknown VM features, set `BLOOD_CPU=generic` when building the application on a supported build machine. Baseline x86-64 can still use SSE2. See the FMA cost below. The distributed compiler itself needs v3.
* **Apple silicon** uses the native arm64 build. **Linux arm64** defaults to Armv8.2-A with dot product and LSE. Use `BLOOD_CPU=generic` for older Armv8-A machines. Both use the same four-lane expressions, with LLVM splitting wide operations for NEON.
* **Unknown or translated host** — use the executable's guaranteed baseline and pass `.Portable` explicitly. Avoid inferring process capabilities from the kernel name or the build machine.

**Generic x86 cost.** Blood 0.0.28 exposes no FMA feature query. By default a generic build preserves fused rounding through scalar math library calls. To avoid that cost, set `const NATIVE_FMA: bool = false` in [fft/cpu.blood](../fft/cpu.blood) in a local source copy for the generic build. Keep `BLOOD_CPU=generic`. This uses the same separate multiply and add operations as WebAssembly, with slightly different rounding. This setting covers the real FFT packet kernels. Double-double arithmetic in `fft.precision` still needs exact fusion to recover product errors. Leave the default for v3, v4 and arm64. Include this setting in cache keys.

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

Real FFT constructors use `fft.default_profile()` at plan creation. Blood 0.0.28 checks host access in default arguments of fetched packages, so the library uses the build target and Blood's v4 probe without requesting host access. Inspect the resolved hint with `planner.profile()`. It changes the cost model only. The executable's instruction baseline still applies.

| Target | Default schedule |
|---|---|
| WebAssembly | Portable |
| macOS | Neon |
| Linux or Windows with a positive Blood v4 probe | Avx512 |
| Other Linux or Windows builds | Avx2 for fused builds, Portable for split products |

**Linux on Arm** should pass `.Neon` explicitly. The defaults assume Apple silicon on macOS and x86-64 on other native targets. On Intel macOS, translated hosts or a different architecture, choose a profile in the application. Blood 0.0.28 has no runtime AVX2 or FMA query.

The f32 steps that pair four-lane packets into eight lanes were tuned on AVX2. The whole-row blocks for 65,536 samples and more require an x86 profile. The openings of folded rows, prime cycles and rows of small factors follow the target instead, because a package cannot query the architecture. macOS and WebAssembly builds leave all of these out. Linux and Windows builds for Arm include them, but they have not been timed there.

Intel's hybrid processors run the same program on performance and efficiency cores, and Blood has no query for the core type. Kernels are therefore chosen to suit both. On efficiency cores, one four-lane f64 permute (`vpermpd` with a constant) costs several times as much as other shuffles, so the kernels move lanes in ways that LLVM compiles to something else.

To choose once for several plans, use `let cpu = fft.host_profile(std.os.host_arch_raw())` at the application boundary. For a conservative x86 choice use `fft.cpu_for(std.os.host_arch_raw())`. That helper keeps the Portable profile on x86 without a positive v4 probe unless the caller guarantees a v3 baseline. For example, after running the selector above, pass its result to the application.

```blood
let tier: str = provide { std.sys.SystemEnv } { std.sys.Env.arg(0u64) } ?? ""
let cpu = fft.cpu_for(std.os.host_arch_raw(), tier == "x86-64-v3" || tier == "x86-64-v4")
```

The [v4 probe](https://github.com/anomalyco/blood/blob/v0.0.28/std/cpu/lib.blood) includes OS-enabled ZMM state. It returns false on generic builds. The hint never enables a wider instruction. Give each build a distinct cache identity, including compiler flags, CPU features and the actual worker pool.

With a budget of at least four workers, Instant on Avx2 and Avx512 can split a single binary row or grid starting at 65,536 samples in either precision. A 256 × 256 grid qualifies in both. Grids need at least eight rows and eight samples per row. With just eight or nine samples per row the input must also total at least 512 KiB. With four workers, binary and packet batches of 256–4,096 samples per row can split at 32,768 samples total. With at least two workers, the range expands to 64–8,192 samples per row for batches of at least 65,536 samples. See the [planning thresholds](real-plans.md#adaptive-planning) for row sizes and Rader batches.

A previously serial workload can therefore allocate worker buffers. Use `p.parallel()?` with a multi-worker choice. To keep using `p.plan()?` or `p.serial()?`, set the worker budget to one. These serial constructors return `UnsupportedLength` for a multi-worker choice.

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

This example assumes a freestanding module without imports and a server sending `application/wasm`. The scalar variant still needs Blood's other WebAssembly features such as bulk memory. The same choice of CPU flags works for WASI. Both builds use one worker with Blood 0.0.28. Grid and batch plans skip the private worker buffers. The planner skips parallel candidates, including quarter splits, even if the caller requests more workers. Use Instant or a compatible record where a live clock is unavailable.

Eligible wide-vector native profiles have an additional [eight-lane f32 path](real-plans.md). [Single-precision packet operations](../fft/real/single/vectors.blood) keep four real and four imaginary lanes separate on WebAssembly and in the unfused generic build. Other native builds can combine the two halves for real coefficients. Standard WebAssembly uses separate multiply and add, so expect small rounding differences from native fused operations.

## Reproducing the checks

* `./check-work.sh --wasm node bun` runs native and downstream module comparisons. A SIMD engine runs both builds. A scalar-only engine checks automatic fallback. With Bun 1.5.0 use `BUN_JSC_useWasmSIMD=false python3 scripts/reference.py --wasm bun` to exercise that path.
* `python3 scripts/wasm.py node bun --before "$previous"` measures both builds using the host clock on SIMD-capable engines. Use a checkout or archive of the prior source tree. Omit `--before` to compare SIMD with scalar alone.
* For an older CPU smoke test, run `cpu=$(qemu-x86_64 -cpu Nehalem ./pick)`, check for `generic`, then run `qemu-x86_64 -cpu Nehalem "./app.$cpu" "$cpu"`. Use the same emulated CPU for both steps. Confirm the distribution's loader and libc support it.

See [hardware results, cross-build limits and regressions](portability-results.md).
