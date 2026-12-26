# Choosing precision

Use the same release tag for every FFT dependency in a Blood 0.0.22 application. Keep the resulting lockfile. Neither the core nor `fft.precision` uses FFI or needs any capabilities.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path fft --name fft
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path precision --name fft.precision
```

| Use case | Plan or call | Arithmetic | Supported lengths |
| --- | --- | --- | --- |
| Real samples, small I/O | `fft.precision.Plan` | f32 | 1 through 2³⁰ |
| Complex half experiment | `HalfPlan.in_place` | f16 | powers of two from 2 through 65,536 |
| Complex signed fractions | `FixedPlan.q15`, `.q31` | integer | powers of two from 2 through 2³⁰ |
| Complex extended precision | `DoublePlan.in_place` | two f64 parts | powers of two from 2 through 2³⁰ |
| Complex binary128 or wider | `fft.wide.in_place` | software, MPFR 4.2+ | powers of two from 2 through 2³⁰ |

These are contiguous one-dimensional APIs. All limits assume sufficient memory and a target that can address the buffers. Reuse the plans. Each exposes `len()`. The mixed plan owns mutable scratch, the three complex plans hold immutable tables, and the separate wide package allocates per call. All use natural order, a negative forward exponent and a positive inverse exponent. The forward scale is one and the inverse scale is 1/n except for fixed-point. See [measurements and tradeoffs](precision-results.md).

## Mixed storage

```blood
test "half samples and f32 bins" {
    let p = fft.precision.Plan.new(997)?
    let x = Vec.filled(p.len(), 0.0f32.to_f16())
    x[1] = 1.0f32.to_f16()
    let z = Vec.filled(p.bins(), fft.precision.Complex { re: 0.0f32, im: 0.0f32 })
    p.forward(x, mut z)?
    let y = Vec.filled(p.len(), fft.precision.BFloat16 { bits: 0 })
    p.inverse(z, mut y, .{ overflow: .Saturate })?
    assert fft.precision.Storage.decode(y[1]) == 1.0
}
```

Choose each side of each call independently. `Plan.forward` takes n samples and writes n/2 + 1 bins, with integer division. `Plan.inverse` takes those bins and writes n samples. Use `fft.precision.Complex<T>` for bins. The plan runs the existing f32 real kernels after decoding the input into f32 workspace. Pass a CPU profile as the second constructor argument to select the same fast paths as [the real planner](planning.md). This saves I/O space, while still requiring n f32 samples and n/2 + 1 complex f32 bins in addition to the underlying plan.

| T | Bits and bias | Smallest positive subnormal | Smallest positive normal | Largest finite | Overflow with `.NonFinite` |
| --- | --- | ---: | ---: | ---: | --- |
| `f32` | 1/8/23, 127 | 2⁻¹⁴⁹ | 2⁻¹²⁶ | (2 − 2⁻²³) × 2¹²⁷ | computation error |
| `f16` | 1/5/10, 15 | 2⁻²⁴ | 2⁻¹⁴ | 65,504 | ±∞ |
| `fft.precision.BFloat16` | 1/8/7, 127 | 2⁻¹³³ | 2⁻¹²⁶ | (2 − 2⁻⁷) × 2¹²⁷ | ±∞ |
| `fft.precision.fp8.E4M3FN` | 1/4/3, 7 | 2⁻⁹ | 2⁻⁶ | 448 | NaN |
| `fft.precision.fp8.E5M2` | 1/5/2, 15 | 2⁻¹⁶ | 2⁻¹⁴ | 57,344 | ±∞ |

The two experimental [FP8 formats](https://onnx.ai/onnx/technical/float8.html) use signed zero. In E4M3FN only 0x7f and 0xff represent NaN. In E5M2 exponent 31 with zero fraction represents infinity and a nonzero fraction encodes NaN. The three wrapper types have a public `bits` field. Use `fft.precision.Storage.encode(x, .Saturate)` with an explicit destination type, or `Storage.decode(value)` in that namespace. Standalone conversion preserves signed zeros and NaN classification. Do not rely on NaN payloads.

Pass a final policy argument such as `.{ scale: 0.25, overflow: .Saturate }` to either direction. Defaults are 1 and `.NonFinite`. The positive finite scale multiplies each decoded component **before** the FFT. It changes the mathematical result. For example, use a forward scale of 1/n and an inverse scale of n to keep a coherent signal in range when the inverse has enough intermediate headroom. Count on up to n-fold forward growth, and allow more headroom for unnormalized intermediate stages, especially convolutions. f32 intermediate overflow cannot be repaired by clipping on output.

Narrowing rounds directly from f32 to nearest, ties to even. Gradual underflow can reach signed zero. For a value that rounds beyond the last finite encoding, `.NonFinite` uses the table and `.Saturate` clamps to the signed maximum. At the top midpoint, E4M3FN rounds 464 to 448 and E5M2 rounds 61,440 to infinity with the default policy. Small normalized inverse results often need an f32 output or a larger input scale.

Use finite inputs. A non-finite FFT result returns `Error.NonFinite` before any output is stored. Narrowing itself may produce infinities or NaNs with the default policy. `Length`, `Scale` and `Endpoint` reject wrong lengths, invalid scales and nonzero imaginary DC or even-length Nyquist components before publishing results. Endpoint validation comes first if a DC or Nyquist imaginary part is NaN. The underlying plan remains reusable.

### Experimental half computation

`fft.precision.HalfPlan.new(n)` takes `Complex<f16>` data via `in_place(mut x)` or `in_place(mut x, .Inverse)`. It rounds the roots from f64, then uses half multiplication, addition and subtraction with inverse scaling after the butterflies. Leave headroom for the full unscaled transform in both directions. This is a separate arithmetic experiment. Prefer the mixed plan for real data. The compiler may widen operations and round back to half. Instruction support depends on the target.

## Fixed-point

```blood
test "Q15 constant" {
    let plan = fft.precision.FixedPlan.new(64)?
    let x = Vec.filled(64, fft.precision.Complex { re: 16384i16, im: 0i16 })
    plan.q15(mut x)?
    assert x[0].re == 16384 && x[1].re == 0
    plan.q15(mut x, .Inverse)?
    assert x[1].re == 256
}
```

Use `Complex<i16>` for Q1.15 and `Complex<i32>` for Q1.31. A raw integer k stands for k/2ᵇ with b equal to 15 or 31. Both intervals are [−1, 1 − 2⁻ᵇ]. For a real value, multiply by 2ᵇ, round to nearest even and clamp before casting. The plan takes raw integers.

Each radix-two stage computes (a ± wb)/2, rounds once to nearest even per component and saturates to the signed range. Roots are computed in f64 during planning and rounded to multiples of 2⁻³¹, including exact +1. The first two stages use sums, differences and quarter turns. They keep both rounding steps. The [integer path](../precision/fixed.blood) handles WebAssembly, lengths below 16 and stages beyond a 4,096-point tile. Each rotated component fits in i64 because |cos| + |sin| ≤ √2 before coefficient rounding. Shifting the product by one before adding the scaled input avoids overflow. The discarded bit distinguishes an exact tie from a value just above it.

The native [four-lane path](../precision/rotation.blood) uses binary64 with default IEEE nearest-even rounding. Keep reassociation disabled. A Q15 butterfly with Q31 roots fits exactly. For Q31, each coefficient splits at bit 16. The upper product plus the scaled input fits in 53 significant bits. Adding 1.5 × 2⁵² places this sum where adjacent binary64 values differ by one. Subtracting the bias gives a nearby integer k. The residual plus the lower product has magnitude at most 32,768.5 and is exactly representable in units of 2⁻³². The two unrounded components sum to the input a, so the second uses the integer a − k and the opposite residual. Adding each signed residual to its own biased integer rounds ties with the correct parity for each output. The opening stages need no clamp for a mean of two inputs. A halved difference can round to +1, so the upper clamp also covers differences introduced by quarter turns.

The packed path measures the largest absolute component after the first two stages. If it is at most 11/16 of full scale, every complex magnitude is bounded by 11√2/16 of full scale. The normalized butterfly cannot increase the largest magnitude with an exact unit root. Rounding a root adds at most √2 × 2⁻³² in modulus before multiplication. Even for a full-scale Q31 complex input the resulting change after division by two is at most 0.5 in raw units. Rounding the output adds at most √2/2. The margin exceeds 900 raw units even for Q15, so fewer than two units of growth per stage over at most 30 stages cannot reach saturation. These tiles skip the clamps.

The packed table holds 128 bytes per group of four rotations, up to 1,023 groups (130,944 bytes). Plans above 4,096 also retain the scalar roots. The native vector workspace uses 2 KiB of stack for lengths 16 through 128, 16 KiB through 1,024 and 64 KiB above that. Allow additional stack for the caller and other function frames. Execution allocates no heap storage.

Inputs with both components near full scale can still clip. Both directions include 1/n, so a round trip gives approximately x/n. Restoring gain cannot recover values already rounded to zero.

## Double-double

```blood
test "low component survives cancellation" {
    let plan = fft.precision.DoublePlan.new(2)?
    let zero = fft.precision.Double { hi: 0.0 }
    let x = Vec.filled(2, fft.precision.Complex { re: zero, im: zero })
    x[0].re = fft.precision.Double { hi: 1.0, lo: 1e-28 }
    x[1].re = fft.precision.Double { hi: -1.0 }
    plan.in_place(mut x)?
    assert x[0].re.hi == 1e-28
}
```

Supply normalized, finite pairs with `hi` the nearest binary64 and `lo` the residual (default zero). The sum carries roughly 106 significant bits for ordinary magnitudes. It has binary64 exponent limits. Near underflow the second part loses precision. Error-free sums and explicit fused multiply-add residuals rely on round-to-nearest, gradual underflow and no reassociation. Dyadic roots are built from a split π and a short series in this arithmetic. Operations do not promise correct rounding. Use software binary128 if the exponent range or the exact format matters.

For both `DoublePlan` and `HalfPlan`, a non-finite result returns `Error.NonFinite` after mutation. Discard the buffer on that error. Wrong lengths fail before mutation.

## Software binary128 and wider

This separate package requires explicit FFI permission and thread-local [MPFR](https://www.mpfr.org/mpfr-current/mpfr.html) 4.2 or newer plus GMP. With headers and libraries on the compiler's default paths, use the same tag as above.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path wide --name fft.wide --allow-ffi
```

```blood
test "binary128 impulse" {
    provide { fft.wide.Mpfr } {
        let one = 0x3fff000000000000u64
        let x = [0u64, one, 0, 0, 0, 0, 0, 0]
        fft.wide.in_place(mut x)?
        assert x[1] == one && x[5] == one
        fft.wide.in_place(mut x, .Inverse)?
        assert x[1] == one && x[5] == 0
    }
}
```

The example uses the 128-bit interchange format. Store real then imaginary for each point. Within a scalar put the low u64 first. The top word holds the sign, the 15-bit biased exponent (bias 16,383) and the high 48 fraction bits. This is a word order, independent of the order of bytes in a file. Binary128 has 113 significant bits, minimum normal 2⁻¹⁶³⁸², minimum positive subnormal 2⁻¹⁶⁴⁹⁴ and maximum (2 − 2⁻¹¹²) × 2¹⁶³⁸³.

An optional third argument selects the number of words per scalar. For example, `fft.wide.in_place(mut x, .Forward, 4)` uses four words per component and 241 significant bits. Any count w ≥ 2 within MPFR, buffer and memory limits selects 64w − 15 bits, keeping the same exponent field and adding fraction words at the low end. Only w = 2 is IEEE binary128. The other widths are a library convention for arbitrary precision.

This is software arithmetic even on a machine with a native wide type. The backend rounds each basic operation to nearest even and calls `mpfr_subnormalize` with its ternary rounding result. Roots use MPFR sinpi and cospi on exact dyadics. Scaling follows the unscaled inverse. Overflow produces infinity, and invalid arithmetic may produce a canonical quiet NaN. No exception flags or NaN payloads are returned. The backend restores the thread's previous MPFR range and flags. Each call clears the current thread's MPFR caches so a short-lived worker leaves no local cache behind. Other MPFR users on that thread may need to recompute cached constants. `Shape` rejects invalid lengths or widths. `Backend` covers missing TLS or a failed outer allocation. GMP can terminate the process on allocation failure. Size large workloads in advance.

On macOS with a non-system prefix, use a local copy of `wide/`. Put the matching headers in `wide/deps/include` and the libraries in `wide/deps/lib` and add that package to the local workspace. Blood restricts package build paths. Match deployment targets when building those libraries. Review the licenses of external libraries before redistributing a linked binary.
