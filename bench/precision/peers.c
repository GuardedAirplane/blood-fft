// Compare preserved-input complex calls in the same scale and order.
// Build once per backend. The caller supplies short, aligned native buffers.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

#ifdef CMSIS
#include "dsp/transform_functions.h"
#ifdef Q15
typedef q15_t real;
typedef arm_cfft_instance_q15 plan;
#define init arm_cfft_init_q15
#define run arm_cfft_q15
#else
typedef q31_t real;
typedef arm_cfft_instance_q31 plan;
#define init arm_cfft_init_q31
#define run arm_cfft_q31
#endif

uint64_t trial(int n, int inv, int count, const real *src, real *dst) {
    plan p;
    if (init(&p, n) != ARM_MATH_SUCCESS) return 0;
    size_t bytes = 2 * n * sizeof(real);
#ifdef ARM_MATH_NEON
    real *work = malloc(bytes);
    if (!work) return 0;
#endif
    uint64_t start = 0;
    for (int j = -1; j < count; ++j) {
        if (j == 0) start = ns();
#ifdef ARM_MATH_NEON
        run(&p, src, dst, work, inv);
#else
        memcpy(dst, src, bytes);
        run(&p, dst, inv, 1);
#endif
    }
    uint64_t elapsed = ns() - start;
#ifdef ARM_MATH_NEON
    free(work);
#endif
    return elapsed;
}
#else
#include <fftw3.h>
#ifdef QUAD
#define FFT(name) fftwq_ ## name
typedef __float128 real;
#else
#define FFT(name) fftwl_ ## name
typedef long double real;
#endif

uint64_t trial(int n, int inv, int count, real *src, real *dst) {
    FFT(plan) p = FFT(plan_dft_1d)(n, (FFT(complex) *)src, (FFT(complex) *)dst,
                                inv ? FFTW_BACKWARD : FFTW_FORWARD, FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
    if (!p) return 0;
    uint64_t start = 0;
    const real factor = (real)1/n;
    for (int j = -1; j < count; ++j) {
        if (j == 0) start = ns();
        FFT(execute)(p);
        if (inv) for (int i = 0; i < 2*n; ++i) dst[i] *= factor;
    }
    uint64_t elapsed = ns() - start;
    FFT(destroy_plan)(p);
    return elapsed;
}
#endif
