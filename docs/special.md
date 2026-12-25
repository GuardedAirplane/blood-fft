# Nonuniform FFT, Chirp Z-transform and Zoom FFT

Add [the core](../README.md#quick-start) and the specialist package. Both are pure Blood. These plans operate on `fft.real.Complex` (f64), copy any positions, own their tables and scratch, and allocate nothing during execution. Use a separate plan per concurrent caller. Input and output lengths must match exactly.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.0 --path special --name fft.special
```

## Nonuniform points

Give positions in turns in [−0.5, 0.5]. Both endpoints represent the same position. Repeats contribute separately. For M modes, element j has frequency k = j − floor(M/2).

- `type1` computes Σ x[l] exp(−2πi k p[l]) at each k.
- `type2` computes Σ c[k] exp(+2πi k p[l]) at each position. This is the unscaled adjoint. Recovering unknown samples from arbitrary observations requires a separate inverse problem.

```blood
test "centered modes" {
    let p = fft.special.Nufft.new([0.0, 0.25], 4, 1e-10)?
    let x = Vec.filled(p.len(), fft.real.Complex { re: 1.0, im: 0.0 })
    let y = Vec.filled(p.bins(), fft.real.Complex { re: 0.0, im: 0.0 })
    p.type1(x, mut y)?
    assert (y[2].re - 2.0).abs() < 1e-9 && (y[3].im + 1.0).abs() < 1e-9
    p.type2(y, mut x)?
    assert (x[1].re - 4.0).abs() < 1e-9
}
```

Choose a finite tolerance from 1e−12 to 0.01. The truncation bound for **each absolute output error** is tolerance times the sum of input magnitudes. Floating-point error is additional, especially with long sums, large values or cancellation. There is no relative guarantee for a nearly zero bin.

Each point uses the nearest cell of a power-of-two grid G ≥ 4M. The remaining phase has magnitude at most π/8. The plan takes the smallest T with (π/8)ᵀ/T! ≤ tolerance, from the integral remainder of the exponential along the imaginary axis. `p.terms()` reports T. Each term uses a weighted gridding or sampling pass and one FFT. Time is O(T (N + G log G)) for N points, storage O(N + G). Accumulation follows input order. Limits are 2³⁰ points and 2²⁸ modes subject to memory. Only types 1 and 2 in one dimension are available.

## Zoom and spiral contours

`Czt.zoom(n, m, start, stop)` samples m equally spaced frequencies in cycles per sample, including start and excluding stop. Descending bands work. The band [0, 1) with m = n spans the DFT grid. Zoom rounds the derived step to f64 before forming chirps. At the far end of a full band the phase error can grow on the order of n times machine epsilon. Prefer the ordinary complex plan for a full DFT. Both endpoints must be finite and in [−1, 1].

```blood
test "quarter turn" {
    let plan = fft.special.Czt.zoom(7, 4, 0.0, 0.5)?
    let x = Vec.filled(plan.len(), fft.real.Complex { re: 0.0, im: 0.0 })
    let y = Vec.filled(plan.bins(), x[0])
    x[1].re = 1.0
    plan.forward(x, mut y)?
    assert (y[2].im + 1.0).abs() < 1e-12
}
```

For a spiral use `Czt.new(n, m, start, step, log_start, log_step)`. Output k is Σ x[j] z[k]⁻ʲ, with z[k] = exp(log_start + k log_step + 2πi (start + k step)). The two natural log parameters default to zero. The implementation multiplies by chirps before and after an FFT convolution padded to the next power of two ≥ n + m − 1. It reduces products in turns using fused residuals before evaluating sine and cosine.

Lengths must be in 1…2²⁶. Nonfinite parameters, |start| or |step| above 1 and |log_start| (n−1) + |log_step| (max(n,m)−1)² above 4 are rejected. The last limit bounds intermediate scaling. Near cancellation and error in a supplied frequency step can still affect accuracy. Scale inputs to avoid overflow. See [measured errors](advanced-results.md).
