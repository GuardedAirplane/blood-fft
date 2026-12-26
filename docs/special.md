# Nonuniform FFT, Chirp Z-transform and Zoom FFT

Add [the core](../README.md#quick-start) and the specialist package. Both are pure Blood. These plans operate on `fft.real.Complex` (f64), copy any positions, own their tables and scratch, and allocate nothing during execution. Use a separate plan per concurrent caller. Input and output lengths must match exactly.

```sh
blood pkg add https://github.com/GuardedAirplane/blood-fft.git --tag v0.4.1 --path special --name fft.special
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

The plan spreads each point over a short Gaussian stencil on a periodic grid of G cells. G is the smallest power of two at least max(32, 2M). Type 1 spreads, runs one FFT and corrects each mode for the Gaussian response. Type 2 applies the same correction, runs one unnormalized inverse FFT and samples the grid. A shared table of real weights makes the two directions adjoints. Accumulation order is fixed for a given plan.

**Plan cost.** In v0.4.1, `p.terms()` reports the number T of weights per point (8 to 30). In v0.4.0 it counted Taylor terms and thus FFTs. A call takes O(TN + G log G) time for N points. Reuse the plan to amortize construction. The start index and weights cost 8(T + 1) bytes per point in addition to O(G) grid and FFT storage. At 1e−12 that is 248 bytes per point, up from 24 in v0.4.0. A million points take about 248 MB for the weights and indices alone. Limits are 2³⁰ points and 2²⁸ modes subject to available memory. Only types 1 and 2 in one dimension are available.

### Error bound

Write L = ln(16 / tolerance), a = π² / (2L), R = ceil(√(9L / (8a))) and T = 2R. At grid coordinate u = Gp the plan keeps weights √(a/π) exp(−a(u−j)²) from j = floor(u) − R + 1 through floor(u) + R. The correction at angular frequency ω = 2πk/G is exp(ω²/(4a)), at most exp(L/8) since |ω| ≤ π/2.

For the infinite stencil, Poisson summation gives a sum of shifted Gaussian responses at ω + 2πℓ. The corrected central term is the desired exponential. Each other term has magnitude at most exp(−L|ℓ|), so their sum in magnitude is at most 2 exp(−L)/(1 − exp(−L)). Both omitted spatial tails start at distance at least R. Their combined corrected weight is bounded by 2√(a/π) exp(L/8 − aR²)/(1 − exp(−a(2R + 1))), below 4 exp(−L). Together these bounds are below the requested tolerance per matrix entry. The same absolute bound holds after conjugate transposition. See the [tolerance sweep and timings](performance-041.md#nonuniform-transforms).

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
