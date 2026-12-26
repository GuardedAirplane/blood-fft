// Build with Clang at -O3 for the host. Output uses ns, GFLOP/s and decimal GB/s.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#if defined(__AVX2__) && defined(__FMA__)
#define VBYTES 32
#elif defined(__aarch64__)
#define VBYTES 16
#else
#error "Use Clang on AVX2 with FMA or AArch64"
#endif
double nanos(clockid_t id) {
    timespec t;
    clock_gettime(id, &t);
    return double(t.tv_sec) * 1e9 + t.tv_nsec;
}
template <class T> using V = T __attribute__((vector_size(VBYTES)));
// Independent accumulators let the processor overlap FMA latency.
template <class T> __attribute__((noinline)) T fmas(const V<T> *a, size_t n) {
    V<T> u = a[12], v = a[13];
    V<T> x[12];
    for (int j = 0; j < 12; j++)
        x[j] = a[j];
    for (size_t i = 0; i < n; i++) {
#pragma clang loop unroll(full)
        for (int j = 0; j < 12; j++)
            x[j] = __builtin_elementwise_fma(u, v, x[j]);
    }
    V<T> s = {};
    for (int j = 0; j < 12; j++)
        s += x[j];
    T r = 0;
    for (int j = 0; j < int(VBYTES / sizeof(T)); j++)
        r += s[j];
    return r;
}
// Same seven reads and four writes as one component of a radix-four join.
template <class T>
__attribute__((noinline)) void stream(V<T> *__restrict a, const V<T> *__restrict b, size_t n) {
    for (size_t j = 0; j < n; j++) {
        V<T> t = b[3 * j], u = b[3 * j + 1], v = b[3 * j + 2];
        a[j] += t;
        a[n + j] += u;
        a[2 * n + j] += v;
        a[3 * n + j] += t;
    }
}
template <class T> void run() {
    const int l = VBYTES / sizeof(T);
    size_t nmax = (1u << 28) / 7 / VBYTES;
    V<T> *a = (V<T> *)aligned_alloc(256, ((7 * nmax * VBYTES + 255) / 256) * 256);
    if (!a)
        std::abort();
    for (size_t j = 0; j < nmax * 7; j++)
        for (int k = 0; k < l; k++)
            a[j][k] = T(0.96 - (j + k) % 13 * 0.01);
    double sink = 0;
    for (int i = 0; i < 10; i++) {
        a[0][0] = T(i + 1);
        double t = nanos(CLOCK_MONOTONIC), c = nanos(CLOCK_THREAD_CPUTIME_ID);
        sink += fmas<T>(a, 16000000);
        c = nanos(CLOCK_THREAD_CPUTIME_ID) - c;
        t = nanos(CLOCK_MONOTONIC) - t;
        printf("%zu fma %d %d %.8g %.5g\n", sizeof(T) * 8, 0, i, 2.0 * l * 12 * 16000000 / t,
               c / t);
    }
    for (int kb : {8, 16, 32, 64, 128, 512, 1024, 4096, 8192, 65536, 262144}) {
        size_t n = kb * 1024 / 7 / VBYTES;
        int loops = std::max(1, 524288 / kb);
        for (int i = 0; i < 10; i++) {
            double t = nanos(CLOCK_MONOTONIC), c = nanos(CLOCK_THREAD_CPUTIME_ID);
            for (int j = 0; j < loops; j++)
                stream<T>(a, a + 4 * n, n);
            c = nanos(CLOCK_THREAD_CPUTIME_ID) - c;
            t = nanos(CLOCK_MONOTONIC) - t;
            sink += a[0][0];
            printf("%zu traffic %d %d %.8g %.5g\n", sizeof(T) * 8, kb, i,
                   11. * n * VBYTES * loops / t, c / t);
        }
    }
    if (!std::isfinite(sink))
        std::abort();
    fprintf(stderr, "checksum %.9g\n", sink);
    free(a);
}
int main() {
    puts("bits probe KiB repeat rate cpu/wall");
    run<float>();
    run<double>();
}
