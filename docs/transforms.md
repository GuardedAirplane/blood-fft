# Complex, strided and real-to-real transforms

Install the core with Blood 0.0.23 and use the same tag for every FFT package.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path fft --name fft
blood check
blood test --release --frozen
```

Keep the lockfile. The examples use the existing `fft.real` namespace and its `Complex` type. Substitute `fft.real.single` and `f32` for single precision. Both use `fft.Norm`, `fft.Direction`, `fft.Trig` and `fft.TransformError`.

## One row

```blood
test "unit impulse one sample after the origin" {
    let p = fft.real.ComplexPlan.new(12)?
    let x = Vec.filled(12, fft.real.Complex { re: 0.0, im: 0.0 })
    x[1].re = 1.0
    p.in_place(mut x)?
    assert (x[3].im + 1.0).abs() < 1e-12
    p.in_place(mut x, .Inverse)?
    assert (x[1].re - 1.0).abs() < 1e-12
}
```

| Constructor | Forward input | Forward output |
|---|---|---|
| `ComplexPlan.new(n, norm)` | n complex values | n complex values |
| `RealPlan.new(n, norm, cpu)` | n real samples | floor(n/2) + 1 complex bins |
| `TrigPlan.new(n, kind, norm, cpu)` | n real values | n real coefficients |

Trailing `norm` defaults to `.Backward`. Real and trigonometric plans use [automatic CPU scheduling](portability.md#automatic-scheduling) unless you pass a profile. The forward DFT uses exp(−2πijk/n) and natural frequency order. The inverse changes the sign. Call `forward(x, mut y)` or `inverse(y, mut x)` on disjoint buffers. The read side stays intact. Blood's exclusive borrow rules apply even to views of the same owner. For overlapping storage use one mutable slice with `in_place(mut data, .Forward)` or `in_place(mut data, .Inverse)`. Omitting the direction means forward.

## Axes and distances

These Instant constructors return execution plans directly. They need no clock, task provider or persisted search choice.

| Constructor | Result |
|---|---|
| `Planner.complex(shape, axes, input, output, norm)` | `ComplexPlan` |
| `Planner.real(shape, axes, input, output, norm, cpu)` | `RealPlan` |
| `Planner.trig(shape, axes, kinds, input, output, norm, cpu)` | `TrigPlan` |

Use the full forward input shape in both directions. List distinct zero-based axes. Other dimensions index independent batches. Supply one trigonometric kind per selected axis. Only the last **listed** axis of a real FFT shrinks. For example, `[3, 4, 5]` with axes `[2, 0]` produces `[2, 4, 5]`. The result retains the original dimension order.

`input` and `output` are signed i64 strides, one per dimension in shape order. Units are elements of that side, including whole complex bins. Each empty list selects row-major order for its own shape. Batch dimensions have their own strides and may be interleaved with a transformed dimension. Inverse reads the forward output layout and writes the forward input layout.

```blood
test "two interleaved channels into padded rows" {
    let p = fft.real.single.Planner.real([2, 5], [1], [1, 2], [4, 1])?
    let x = Vec.filled(p.input_len(), 0.0f32)
    x[0] = 1.0
    x[1] = 2.0
    let z = Vec.filled(p.output_len(), fft.real.single.Complex { re: -1.0, im: 0.0 })
    p.forward(x, mut z)?
    assert z.len() == 7 && z[0].re == 1.0 && z[4].re == 2.0
    assert z[3].re == -1.0
    p.inverse(z, mut x)?
    assert (x[1] - 2.0).abs() < 0.00001
}
```

For coordinate i along a dimension of size n with stride s, add `i * s` if s is positive or `(n - 1 - i) * abs(s)` if negative. Sum over all dimensions, starting from the beginning of the supplied slice. Pass a subslice for a nonzero base. A singleton contributes zero regardless of stride. Every logical element on a side must have a distinct physical address. Both sides may include holes and unused suffixes. Only addressed destination elements change.

`input_len()` and `output_len()` are minimum physical lengths including holes. For complex or trigonometric in-place data use the larger. For **real FFTs in place** allocate `packed_len()` real scalars, the larger of the input length and twice the output length. Complex offset k occupies scalar positions 2k and 2k+1 (real, imaginary). Dense input rows need no extra pitch. Changing layout may overwrite the old source, including its padding, after all required values have been read.

```blood
test "odd packed real transform" {
    let p = fft.real.RealPlan.new(7, .Ortho)?
    let x = Vec.filled(p.packed_len(), 0.0f64)
    assert x.len() == 8
    x[2] = 1.0
    p.in_place(mut x)?
    assert x[1] == 0.0
    p.in_place(mut x, .Inverse)?
    assert (x[2] - 1.0).abs() < 1e-12
}
```

A one-axis inverse checks all batches for real DC and, at even lengths, real Nyquist. The highest odd-length bin can have an imaginary part. For multiple selected axes the boundary planes can be complex. As in `NdPlan`, the inverse projects row endpoints onto the real axis after the other inverse transforms, even if those other axes have length one.

## Scaling and real-to-real conventions

Let L be the product of the logical lengths of **selected** axes. Batch dimensions do not enter L.

| Norm | Forward multiplier | Inverse multiplier |
|---|---:|---:|
| `.Backward` (default) | 1 | 1/L |
| `.Forward` | 1/L | 1 |
| `.Ortho` | 1/√L | 1/√L |
| `.None` | 1 | 1 |

Unscaled real-to-real definitions follow [FFTW](https://www.fftw.org/fftw3_doc/Real_002dto_002dReal-Transform-Kinds.html). Types II and III pair with each other. All other real-to-real kinds pair with themselves. For `.None`, a forward/inverse pair multiplies by L. For `.Ortho`, cosine and sine transforms also apply the endpoint factors below. For real FFTs this is unitary scaling of the full complex spectrum. To compute energy from stored bins, count omitted conjugate partners twice except on DC and even Nyquist planes.

| Kind | FFTW kind | Logical length | Additional factors for Ortho |
|---|---|---:|---|
| Complex or real FFT | DFT | n | None |
| `.Hartley` | DHT | n | None |
| `.Dct1` | REDFT00 | 2(n−1) | Multiply first and last input by √2, divide first and last output by √2 |
| `.Dct2` | REDFT10 | 2n | Divide first output by √2 |
| `.Dct3` | REDFT01 | 2n | Multiply first input by √2 |
| `.Dct4` | REDFT11 | 2n | None |
| `.Dst1` | RODFT00 | 2(n+1) | None |
| `.Dst2` | RODFT10 | 2n | Divide last output by √2 |
| `.Dst3` | RODFT01 | 2n | Multiply last input by √2 |
| `.Dst4` | RODFT11 | 2n | None |

Use the factors of the operation actually executed, so the inverse of a DCT-II applies the DCT-III factors. Hartley uses cos + sin, or Re(DFT) − Im(DFT). Multiple Hartley axes apply that kernel separately along each axis. A single cosine and sine of the summed multidimensional phase would give different coefficients.

```blood
test "cosine columns and sine rows" {
    let p = fft.real.Planner.trig([8, 5], [0, 1], [.Dct2, .Dst4], [], [], .Ortho)?
    let x = Vec.filled(40, 0.0f64)
    x[7] = 1.0
    let y = Vec.filled(40, 0.0f64)
    p.forward(x, mut y)?
    let energy = 0.0f64
    for v in y { energy += v * v }
    assert (energy - 1.0).abs() < 1e-12
    p.inverse(y, mut x)?
    assert (x[7] - 1.0).abs() < 1e-12
}
```

DCT-I requires at least two samples. At length one, unscaled DCT-II, DST-I and DST-II return 2x, type IV returns √2x, and all remaining supported transforms return x. The usual logical lengths and scaling still apply.

## Limits and migration from v0.1.0

Existing real plan calls can omit the CPU argument. Rebuild saved choices after upgrading and [check the new host scheduling defaults](portability.md#automatic-scheduling). Keep `Plan` for compact real rows, `PowerOfTwoPlan` for the smallest binary-only client and the original planner for parallelism, offline tuning or saved choices. To opt in, change `Plan.new(n)` to `RealPlan.new(n)` or `NdPlan.new(shape)` to `Planner.real(shape, axes, [], [])`. For an N-D transform include all axes in order. A single selected axis uses strict endpoint checks even when replacing a rank-one `NdPlan`. Use the new length queries and handle `fft.TransformError`.

| Error | Meaning |
|---|---|
| `.Shape` | Empty shape, zero dimension, product above 2³⁰, unsupported extension or length-one DCT-I |
| `.Axes` | Empty, repeated or out-of-range axes, or mismatched kind count |
| `.Strides` | Incorrect stride count, zero step on a nonsingleton or span above 2⁵⁹ elements |
| `.Overlap` | Two logical elements on one side would share an address |
| `.Length` | Buffer shorter than its required span |
| `.Endpoint` | Invalid imaginary endpoint in a one-axis real inverse |

Type I uses a real FFT of its logical length. Types II and III use n-point rows. Type IV pairs opposite samples into an n/2-point complex FFT for even n and uses a signed permutation with an n-point real FFT for odd n. Its logical length remains 2n. Each logical extension must fit within 2³⁰ for types I and IV. These limits do not guarantee enough memory. Use finite, suitably scaled inputs so intermediate values are representable. Invalid calls return before writing output.

Construct once per simultaneous stream. Each plan owns reusable scratch and runs serially. A contiguous complex axis can run directly in its destination. A layout that requires reordering stores an index per logical element on each reordered side and stages the data. Irregular higher-rank layouts can require an extra sorted index copy during planning. Real plans reserve a compact spectrum for in-place use. In-place refers to caller storage and does not promise constant auxiliary space.

See [measured costs and compiled sizes](transform-results.md) before choosing a plan.
