# Streaming signal processing

Add [the core](../README.md#quick-start) and the matching package. Use `fft.dsp` with `fft.real.Complex` for f64, or `fft.dsp.single` with `fft.real.single.Complex` for f32. Both support the same operations. No extra services or C libraries are needed.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.0 --path dsp --name fft.dsp
```

## Blocks, latency and tails

Use one mutable plan per stream. The constructors copy the taps or window and reserve all workspace. For each input chunk, split off at most `p.needed()` samples at a time. A short push stores the samples and leaves the output untouched. Empty pushes do nothing. Output buffers must always have the exact requested length. After the last push, even on a block boundary, call `drain` until it returns zero or false. Call `reset` to discard history and start another stream with the same settings.

```blood
test "finite impulse response" {
    let p = fft.dsp.Convolver.new([1.0, 0.5, -1.0], 2, .Partitioned)?
    let y = Vec.filled(p.block(), 0.0f64)
    assert p.push([2.0], mut y)? == 0
    assert p.push([4.0], mut y)? == 2
    assert (y[0] - 2.0).abs() < 1e-12 && (y[1] - 5.0).abs() < 1e-12
    assert p.drain(mut y)? == 2
    assert y[0].abs() < 1e-12 && (y[1] + 4.0).abs() < 1e-12
    assert p.drain(mut y)? == 0
}
```

For B samples per block and M taps, the first aligned result is available on receipt of B samples (B − 1 samples of lookahead for the first output). Read only the returned prefix of each block. A nonempty stream of L samples yields L + M − 1 values, an empty stream yields none.

| Method | History | FFT length before rounding up to a power of two |
|---|---|---|
| `.OverlapAdd` (default) | accumulated output tail | B + M − 1 |
| `.OverlapSave` | last M − 1 inputs, discard the circular prefix | B + M − 1 |
| `.Partitioned` | ring of input spectra and one output overlap | B + min(B, M) − 1 |

Partitioning keeps transforms short for long filters. It precomputes one spectrum per B taps and combines multiply and accumulation in one pass per partition. All three methods use one forward and one normalized inverse per block. `fft_len()` reports the actual transform length.

## Short-time analysis and synthesis

```blood
test "short-time reconstruction" {
    let p = fft.dsp.Stft.new([0.0, 1.0, 1.0, 0.0], 2, 8)?
    let bins = Vec.filled(p.bins(), fft.real.Complex { re: 0.0, im: 0.0 })
    let y = Vec.filled(p.hop(), 0.0f64)
    assert p.push([3.0, -1.0], mut bins)?
    p.synthesize(bins, mut y)?
    assert p.delay() == 2 && y[0].abs() < 1e-12 && y[1].abs() < 1e-12
    assert p.drain(mut bins)?
    p.synthesize(bins, mut y)?
    assert (y[0] - 3.0).abs() < 1e-12 && (y[1] + 1.0).abs() < 1e-12
    assert !p.drain(mut bins)?
}
```

For a window of W samples and a hop H in 1…W, choose any FFT length N ≥ W. Read it back with `fft_len()`. Frames start at H − W, 2H − W, and so on. The first spectrum needs H samples. Analysis multiplies by the window and zero-pads to N. A true return yields floor(N/2) + 1 natural-order complex bins. Synthesize each spectrum exactly once, including those from drain. Analysis and synthesis can also run on separate plans with identical settings.

Each inverse emits H samples. Drop the first W − H samples (`delay()`) and keep exactly the original count. For a nonempty stream there are ceil((L + W − H)/H) frames. Synthesis multiplies sample i by w[i] divided by the sum of w[j]² for all j congruent to i modulo H, then adds into the overlap. Zero, subnormal or nonfinite sums of squared weights are rejected. Avoid ill-conditioned windows. Use finite inputs with enough headroom for products and unscaled forward transforms.

To filter during synthesis, use `p.synthesize_filtered(bins, mut y, response)` with one complex gain per bin. Multiplication uses private scratch and preserves the input. DC and even-N Nyquist must be real. This is a frame effect with only the first W inverse samples retained. Use Convolver for exact linear filtering.

## Correlations

```blood
test "lag convention" {
    let p = fft.dsp.single.Correlation.new(4)?
    let out = Vec.filled(4, 0.0f32)
    p.cross([1.0, 2.0, 3.0], [4.0, 5.0], mut out)?
    assert (out[0] - 5.0).abs() < 1e-5 && (out[3] - 12.0).abs() < 1e-5
}
```

`cross(x, y, mut out)` computes the sum of x[i + lag] × y[i] with zero extension. Lags increase from 1 − len(y) to len(x) − 1. Use exactly len(x) + len(y) − 1 outputs. `auto(x, mut out)` reuses one spectrum for both operands. Both accept varying nonempty lengths up to the plan's rounded output capacity. The sums are unnormalized.

FFT lengths are limited to 2³⁰, subject to available memory. Plan construction can exhaust memory well below that limit. Reject out-of-budget requests before construction. A length error does not consume input. After arithmetic overflow or nonfinite data, reset the stream.

## Validation

The release tests check direct convolution, unequal-length correlations, reconstruction, resets, repeated drainage and Blood heap counters. Additional isolated tests used Blood's state explorer for 42 transitions over seven stream states per precision, with all three filter methods and the STFT. They also checked 1,024 generated window, hop, length and chunk combinations and 512 seeded direct convolution and correlation cases per precision. These are finite checks. Driver and operating-system allocations are outside their scope.
