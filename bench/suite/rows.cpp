// Serial native row references. Use the same order as scripts/direct.py.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#if BITS == 32
using T = float;
#define FFT(x) fftwf_##x
#else
using T = double;
#define FFT(x) fftw_##x
#endif
using Z = std::complex<T>;
using Clock = std::chrono::steady_clock;

#ifdef USE_FFTW
#include <fftw3.h>
#else
#include <pocketfft_hdronly.h>
#endif

extern "C" uint64_t trial(unsigned kind, unsigned n, unsigned mode, unsigned inverse,
                          unsigned count, T *x, size_t nx, T *y, size_t ny) {
    const bool ortho = mode == 2;
    const unsigned length = kind == 2 ? 2 * (n - 1) : kind == 6 ? 2 * (n + 1)
                            : kind >= 2 && kind < 10 ? 2 * n : n;
    const T scale = ortho ? T(1) / std::sqrt(T(length)) : mode == (inverse ? 0u : 1u)
                        ? T(1) / T(length) : T(1);
    constexpr unsigned dual[] = {0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 10};
    if (inverse)
        kind = dual[kind];
#ifdef USE_FFTW
    constexpr fftw_r2r_kind kinds[] = {FFTW_REDFT00, FFTW_REDFT10, FFTW_REDFT01, FFTW_REDFT11,
                                      FFTW_RODFT00, FFTW_RODFT10, FFTW_RODFT01, FFTW_RODFT11, FFTW_DHT};
    const unsigned flags = FFTW_ESTIMATE | FFTW_PRESERVE_INPUT;
    const bool adjust = ortho && (kind == 2 || kind == 4 || kind == 8);
    std::vector<T> tmp(adjust ? nx : 0);
    auto u = adjust ? tmp.data() : x;
    auto a = reinterpret_cast<FFT(complex) *>(u), b = reinterpret_cast<FFT(complex) *>(y);
    auto plan = kind == 0 ? FFT(plan_dft_1d)(n, a, b, inverse ? FFTW_BACKWARD : FFTW_FORWARD, flags)
              : kind != 1 ? FFT(plan_r2r_1d)(n, u, y, kinds[kind - 2], flags)
              : inverse ? FFT(plan_dft_c2r_1d)(n, a, y, flags) : FFT(plan_dft_r2c_1d)(n, u, b, flags);
    if (!plan)
        return 0;
    auto run = [&] {
        if (adjust) {
            std::copy_n(x, nx, u);
            if (kind == 2 || kind == 4) u[0] *= std::sqrt(T(2));
            if (kind == 2 || kind == 8) u[n-1] *= std::sqrt(T(2));
        }
        FFT(execute)(plan);
        if (ortho) {
            if (kind == 2 || kind == 3) y[0] *= std::sqrt(T(0.5));
            if (kind == 2 || kind == 7) y[n-1] *= std::sqrt(T(0.5));
        }
        if (scale != T(1))
            for (size_t j = 0; j < ny; ++j) y[j] *= scale;
    };
#else
    const pocketfft::shape_t dims{n}, axes{0};
    const pocketfft::stride_t s{sizeof(T)}, z{sizeof(Z)};
    const auto a = reinterpret_cast<const Z *>(x);
    auto b = reinterpret_cast<Z *>(y);
    auto run = [&] {
        if (kind == 0) pocketfft::c2c(dims, z, z, axes, !inverse, a, b, scale);
        else if (kind == 1 && inverse) pocketfft::c2r(dims, z, s, axes, false, a, y, scale);
        else if (kind == 1) pocketfft::r2c(dims, s, z, axes, true, x, b, scale);
        else if (kind < 6) pocketfft::dct(dims, s, s, axes, kind - 1, x, y, scale, ortho);
        else if (kind < 10) pocketfft::dst(dims, s, s, axes, kind - 5, x, y, scale, ortho);
        else pocketfft::r2r_separable_fht(dims, s, s, axes, x, y, scale);
    };
#endif
    run();
    auto start = Clock::now();
    for (unsigned j = 0; j < count; ++j) run();
    auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
#ifdef USE_FFTW
    FFT(destroy_plan)(plan);
#endif
    return elapsed;
}
