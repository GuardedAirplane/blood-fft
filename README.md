# Real FFT for Blood 0.0.22

This library transforms real, double-precision values. Each plan owns its temporary storage. The caller supplies the input and output slices. The package uses the standard library, has no external dependencies and requests no capabilities.

```blood
test "round trip" {
    let plan = rfft.Plan.new(4096)?
    let input = Vec.filled(plan.len(), 0.0f64)
    input[1] = 1.0
    let spectrum = Vec.filled(plan.bins(), rfft.Complex { re: 0.0, im: 0.0 })
    let output = Vec.filled(plan.len(), 0.0f64)
    plan.forward(input, mut spectrum)?
    plan.inverse(spectrum, mut output)?
    assert (output[1] - 1.0).abs() < 1e-11
}
```

## Public contract

- `Plan.new(n)` accepts powers of two from 2 through 2³⁰, subject to available memory. Allocate a separate plan for each concurrent stream. `plan.len()` is the number of real samples. `plan.bins()` is half that number plus one.
- The forward transform uses a negative exponent. It returns the nonredundant half of the complex spectrum in natural order from DC through Nyquist. The other half follows by conjugate reflection.
- The inverse scales by 1/N during processing. Remove extra caller normalization when switching from RealFFT. Both functions preserve their inputs.
- Unsupported lengths, mismatched buffers and imaginary DC or Nyquist components return `Error.UnsupportedLength`, `Error.WrongBufferLength` or `Error.NonRealEndpoint` as applicable. The public validation checks run before writing results. Nonfinite values and floating-point overflow are outside the tested contract.
- Plans up to 262,144 points were checked against a numerical reference on two native CPUs. Larger plans may require substantial memory.

## How it works

The smallest sizes use real transforms directly. A 16-point input splits into even and odd eight-point transforms. A 32-point input fits into four groups of packed complex values. Larger inputs use a radix-4 or radix-8 opening pass, a precomputed digit permutation, then radix-4 combinations on four frequencies in parallel. From 4,096 real points up, each quarter is processed separately before the final combination. Complex multiplication uses standard SIMD fused operations on native targets. The inverse combines bin reconstruction with normalization and uses the destination as temporary storage.

The plane of real values and the plane of imaginary values in each group start on 32-byte boundaries. The group itself has 64-byte alignment. Public slices do not need special alignment.

## Verification

Run `blood check`, `blood lint`, `blood test --release`, `blood test --asan` and `blood test --ubsan`. For the proof report run `blood profile --prove lib.blood --limit 500`. Public length checks, internal contracts and permutation range assertions remain enabled. The compiler proved all 126 reported index operations. Three outer subslices retain range checks. A budget in the tests requires zero heap allocations and buffer copies in repeated forward and inverse calls.

The source has no handwritten assembly or unchecked indexing. Numerical accuracy is tested separately from bounds safety. Earlier WebAssembly measurements do not apply to this revision. The package remains unpublished. The code is available under the MIT license.
