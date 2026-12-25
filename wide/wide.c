// One-shot software FFT for IEEE binary128 and wider significands.
// MPFR numbers are private to this call. Do not expose allocator-owned
// pointers or require a host compiler with a __float128 ABI.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <mpfr.h>

#if MPFR_VERSION < MPFR_VERSION_NUM(4, 2, 0)
#error "fft.wide needs MPFR 4.2 or newer for sinpi and cospi"
#endif

#define RN MPFR_RNDN
#define SIGN (UINT64_C(1) << 63)
#define INF  (UINT64_C(0x7fff) << 48)
#define MASK ((UINT64_C(1) << 48) - 1)

static void unpack(mpfr_ptr x, const uint64_t *src, size_t words, mpz_t z) {
    uint64_t top = src[words - 1];
    unsigned e = (top & INF) >> 48;
    size_t fraction = 64 * words - 16;
    mpz_import(z, words, -1, sizeof(*src), 0, 0, src);
    mpz_fdiv_r_2exp(z, z, fraction);
    if (e == 32767) {
        if (mpz_sgn(z)) mpfr_set_nan(x);
        else mpfr_set_inf(x, 1);
    } else {
        if (e) mpz_setbit(z, fraction);
        // Every input (including a subnormal) is exactly representable.
        mpfr_set_z_2exp(x, z, (mpfr_exp_t)(e ? e : 1) - 16383 - (mpfr_exp_t)fraction, RN);
    }
    if (top & SIGN) mpfr_neg(x, x, RN);
}

static void pack(uint64_t *dst, size_t words, mpfr_srcptr x, mpz_t z) {
    uint64_t top = mpfr_signbit(x) ? SIGN : 0;
    memset(dst, 0, words * sizeof(*dst));
    if (mpfr_nan_p(x)) top = INF | (UINT64_C(1) << 47);
    else if (mpfr_inf_p(x)) top |= INF;
    else if (!mpfr_zero_p(x)) {
        mpfr_get_z_2exp(z, x);
        mpfr_exp_t e = mpfr_get_exp(x) + 16382;
        if (e < 1) mpz_tdiv_q_2exp(z, z, 1 - e);
        else top |= (uint64_t)e << 48;
        mpz_export(dst, NULL, -1, sizeof(*dst), 0, 0, z);
        top |= dst[words - 1] & MASK;
    }
    dst[words - 1] = top;
}

// Pass the original ternary rounding result on to avoid double rounding
// at the normal/subnormal boundary. All basic operations round separately.
#define ROUND(dst, op) mpfr_subnormalize(dst, (op), RN)
#define MUL(d,x,y) ROUND(d, mpfr_mul(d,x,y,RN))
#define ADD(d,x,y) ROUND(d, mpfr_add(d,x,y,RN))
#define SUB(d,x,y) ROUND(d, mpfr_sub(d,x,y,RN))

static void transform(mpfr_t *x, size_t n, int inverse, mpfr_prec_t precision) {
    mpfr_t c, s, r, i, t;
    mpfr_inits2(precision, c, s, r, i, t, (mpfr_ptr)0);
    for (size_t h = 1; h < n; h *= 2) {
        for (size_t k = 0; k < h; k++) {
            // k/h is an exact dyadic. sinpi and cospi handle axes exactly.
            mpfr_set_si(t, inverse ? (long)k : -(long)k, RN);
            mpfr_div_ui(t, t, h, RN);
            mpfr_cospi(c, t, RN);
            mpfr_sinpi(s, t, RN);
            for (size_t j = k; j < n; j += 2*h) {
                mpfr_ptr ar = x[2*j], ai = x[2*j+1];
                mpfr_ptr br = x[2*(j+h)], bi = x[2*(j+h)+1];
                if (!k) {
                    mpfr_set(r, br, RN);
                    mpfr_set(i, bi, RN);
                } else {
                    MUL(r, br, c);
                    MUL(t, bi, s);
                    SUB(r, r, t);
                    MUL(i, bi, c);
                    MUL(t, br, s);
                    ADD(i, i, t);
                }
                SUB(br, ar, r);
                SUB(bi, ai, i);
                ADD(ar, ar, r);
                ADD(ai, ai, i);
            }
        }
    }
    if (inverse) {
        for (size_t j = 0; j < 2*n; j++)
            ROUND(x[j], mpfr_div_ui(x[j], x[j], n, RN));
    }
    mpfr_clears(c, s, r, i, t, (mpfr_ptr)0);
}

int32_t blood_fft_wide(uint64_t *data, size_t length, uint64_t words, uint32_t inverse) {
    if (!data || words < 2 || words > length / 4 || length > SIZE_MAX / sizeof(*data)
        || words > MPFR_PREC_MAX / 64 || length % (2 * words)) return 1;
    size_t n = length / (2 * words);
    if ((n & (n - 1)) || n > (1u << 30) || n > SIZE_MAX / (2 * sizeof(mpfr_t))) return 1;
    mpfr_prec_t p = 64 * words - 15;
    if (p > -MPFR_EMIN_MIN - 16380) return 1;
    if (!mpfr_buildopt_tls_p()) return 2;
    mpfr_t *x = malloc(2 * n * sizeof(*x));
    if (!x) return 2;

    mpfr_exp_t low = mpfr_get_emin(), high = mpfr_get_emax();
    mpfr_flags_t flags = mpfr_flags_save();
    mpfr_set_emin(MPFR_EMIN_MIN);
    mpfr_set_emax(16384);
    mpfr_set_emin(-16380 - p);
    mpz_t z;
    mpz_init(z);
    size_t rev = 0;
    for (size_t j = 0; j < n; j++) {
        for (size_t lane = 0; lane < 2; lane++) {
            mpfr_ptr v = x[2*rev + lane];
            mpfr_init2(v, p);
            unpack(v, data + (2*j + lane)*words, words, z);
        }
        size_t bit = n / 2;
        while (rev & bit) { rev ^= bit; bit >>= 1; }
        rev ^= bit;
    }
    transform(x, n, inverse, p);
    for (size_t j = 0; j < 2*n; j++) {
        pack(data + j*words, words, x[j], z);
        mpfr_clear(x[j]);
    }
    mpz_clear(z);
    free(x);
    // The caller may be a short-lived worker with no MPFR teardown hook.
    // Never clear shared caches or another worker's local storage.
    mpfr_free_cache2(MPFR_FREE_LOCAL_CACHE);
    mpfr_set_emin(MPFR_EMIN_MIN);
    mpfr_set_emax(high);
    mpfr_set_emin(low);
    mpfr_flags_restore(flags, MPFR_FLAGS_ALL);
    return 0;
}
