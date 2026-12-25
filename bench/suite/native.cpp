// Compile once per adapter and precision. Separate libraries prevent collisions
// between vendor compatibility symbols and the real FFTW installation.
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

#if BITS == 32
using Real = float;
#define API(f, d) f
#else
using Real = double;
#define API(f, d) d
#endif
using Bin = std::complex<Real>;
using Clock = std::chrono::steady_clock;
using namespace std::chrono;
using std::size_t;
using std::uint64_t;

struct Problem {
    const uint64_t *shape;
    int rank, batch, workers, n, samples, bins;
    bool measured;
    Real scale() const { return Real(1) / (samples / batch); }
};

#if defined(USE_FFTW) || defined(USE_ARMPL) || defined(USE_AOCL) || defined(USE_FFTZ)
#include <fftw3.h>
#define FFT(name) API(fftwf_##name, fftw_##name)
using Z = FFT(complex);
struct Plan {
    FFT(plan) f, b;
    Z *copy;
    int samples, bins;
    Real scale;
    explicit Plan(Problem p) : samples(p.samples), bins(p.bins), scale(p.scale()) {
        std::vector<int> dims(p.shape, p.shape + p.rank);
        // MEASURE may scribble on both arrays. Only plan on disposable,
        // equivalently aligned storage. Never carry wisdom across cases.
        auto x = FFT(alloc_real)(samples);
        auto z = FFT(alloc_complex)(bins);
        if (!x || !z)
            throw std::bad_alloc();
        if (p.workers > 1) {
            if (!FFT(init_threads)())
                throw std::runtime_error("FFTW threads");
            FFT(plan_with_nthreads)(p.workers);
        }
        FFT(forget_wisdom)();
        if (p.measured) {
            std::fill_n(x, samples, Real(0));
            std::fill_n(reinterpret_cast<Real *>(z), 2 * bins, Real(0));
        }
        unsigned flags = p.measured ? FFTW_MEASURE : FFTW_ESTIMATE;
        int dx = samples / p.batch, dz = bins / p.batch;
        f = FFT(plan_many_dft_r2c)(p.rank, dims.data(), p.batch, x, nullptr, 1, dx, z, nullptr, 1, dz,
                                   flags);
        // Multidimensional c2r cannot plan with PRESERVE_INPUT.
        copy = p.rank > 1 ? z : nullptr;
        if (p.measured)
            std::fill_n(reinterpret_cast<Real *>(z), 2 * bins, Real(0));
        b = FFT(plan_many_dft_c2r)(p.rank, dims.data(), p.batch, z, nullptr, 1, dz, x, nullptr, 1, dx,
                                   flags | (copy ? 0 : FFTW_PRESERVE_INPUT));
        FFT(free)(x);
        if (!copy)
            FFT(free)(z);
        if (!f || !b)
            throw std::runtime_error("FFTW planning");
    }
    void forward(Real *x, Bin *z) { FFT(execute_dft_r2c)(f, x, reinterpret_cast<Z *>(z)); }
    void inverse(Bin *z, Real *y) {
        if (copy)
            std::copy_n(z, bins, reinterpret_cast<Bin *>(copy));
        FFT(execute_dft_c2r)(b, copy ? copy : reinterpret_cast<Z *>(z), y);
        for (int i = 0; i < samples; ++i)
            y[i] *= scale;
    }
    ~Plan() {
        FFT(destroy_plan)(f);
        FFT(destroy_plan)(b);
        FFT(free)(copy);
    }
};
#elif defined(USE_POCKET)
#include <pocketfft_hdronly.h>
struct Plan {
    pocketfft::shape_t shape, axes;
    pocketfft::stride_t real, freq;
    Real scale;
    size_t workers;
    explicit Plan(Problem p)
        : shape(p.shape, p.shape + p.rank), axes(p.rank), scale(p.scale()), workers(p.workers) {
        if (p.batch > 1)
            shape.insert(shape.begin(), p.batch);
        std::iota(axes.begin(), axes.end(), shape.size() - p.rank);
        real.resize(shape.size(), sizeof(Real));
        freq.resize(shape.size(), sizeof(Bin));
        for (int i = int(shape.size()) - 1; i > 0; --i) {
            real[i - 1] = real[i] * shape[i];
            freq[i - 1] = freq[i] * (size_t(i) == shape.size() - 1 ? p.n / 2 + 1 : shape[i]);
        }
    }
    void forward(Real *x, Bin *z) {
        pocketfft::r2c(shape, real, freq, axes, true, x, z, Real(1), workers);
    }
    void inverse(Bin *z, Real *y) {
        pocketfft::c2r(shape, freq, real, axes, false, z, y, scale, workers);
    }
};
#elif defined(USE_MKL)
#include <mkl_dfti.h>
static void check(MKL_LONG status) {
    if (status)
        throw std::runtime_error(DftiErrorMessage(status));
}
struct Plan {
    DFTI_DESCRIPTOR_HANDLE f = nullptr, b = nullptr;
    explicit Plan(Problem p) {
        std::vector<MKL_LONG> dims(p.shape, p.shape + p.rank);
        std::vector<MKL_LONG> real(p.rank + 1), freq(p.rank + 1);
        MKL_LONG dx = 1, dz = 1;
        for (int i = p.rank; i > 0; --i) {
            real[i] = dx;
            freq[i] = dz;
            dx *= dims[i - 1];
            dz *= i == p.rank ? p.n / 2 + 1 : dims[i - 1];
        }
        for (auto ptr : {&f, &b}) {
            auto precision = API(DFTI_SINGLE, DFTI_DOUBLE);
            if (p.rank == 1)
                check(DftiCreateDescriptor(ptr, precision, DFTI_REAL, 1, dims[0]));
            else
                check(DftiCreateDescriptor(ptr, precision, DFTI_REAL, p.rank, dims.data()));
            auto desc = *ptr;
            check(DftiSetValue(desc, DFTI_PLACEMENT, DFTI_NOT_INPLACE));
            check(DftiSetValue(desc, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX));
            check(DftiSetValue(desc, DFTI_NUMBER_OF_TRANSFORMS, p.batch));
            check(DftiSetValue(desc, DFTI_INPUT_DISTANCE, ptr == &f ? dx : dz));
            check(DftiSetValue(desc, DFTI_OUTPUT_DISTANCE, ptr == &f ? dz : dx));
            check(DftiSetValue(desc, DFTI_INPUT_STRIDES, ptr == &f ? real.data() : freq.data()));
            check(DftiSetValue(desc, DFTI_OUTPUT_STRIDES, ptr == &f ? freq.data() : real.data()));
            if (ptr == &b)
                check(DftiSetValue(desc, DFTI_BACKWARD_SCALE, p.scale()));
            check(DftiCommitDescriptor(desc));
        }
    }
    void forward(Real *x, Bin *z) { check(DftiComputeForward(f, x, z)); }
    void inverse(Bin *z, Real *y) { check(DftiComputeBackward(b, z, y)); }
    ~Plan() {
        DftiFreeDescriptor(&f);
        DftiFreeDescriptor(&b);
    }
};
#else
// The packed adapters use the first imaginary slot for the Nyquist bin.
struct Unsupported {};
#if defined(USE_PFFFT)
#include <pffft.h>
#include <pffft_double.h>
#define PF(name) API(pffft_##name, pffftd_##name)
struct Row {
    API(PFFFT_Setup, PFFFTD_Setup) * plan;
    Real *packed, *work;
    explicit Row(int n) {
        if (!PF(is_valid_size)(n, PFFFT_REAL))
            throw Unsupported{};
        plan = PF(new_setup)(n, PFFFT_REAL);
        packed = static_cast<Real *>(PF(aligned_malloc)(2 * n * sizeof(Real)));
        if (!plan || !packed)
            throw std::bad_alloc();
        work = packed + n;
    }
    void forward(int n, Real *x, Bin *z) {
        // The canonical row distance isn't necessarily SIMD aligned.
        Real *out = reinterpret_cast<uintptr_t>(z) % 64 ? packed : reinterpret_cast<Real *>(z);
        PF(transform_ordered)(plan, x, out, work, PFFFT_FORWARD);
        if (out == packed)
            std::copy_n(out, n, reinterpret_cast<Real *>(z));
        z[n / 2] = z[0].imag();
        z[0].imag(0);
    }
    void inverse(int n, Bin *z, Real *y) {
        std::copy_n(reinterpret_cast<Real *>(z), n, packed);
        packed[1] = z[n / 2].real();
        PF(transform_ordered)(plan, packed, y, work, PFFFT_BACKWARD);
        Real scale = Real(1) / n;
        for (int i = 0; i < n; ++i)
            y[i] *= scale;
    }
    ~Row() {
        PF(destroy_setup)(plan);
        PF(aligned_free)(packed);
    }
};
#elif defined(USE_CMSIS)
#include <dsp/transform_functions.h>
struct Row {
    API(arm_rfft_fast_instance_f32, arm_rfft_fast_instance_f64) plan;
    std::vector<Real> packed, work;
    explicit Row(int n) {
        if (n < 32 || n > 4096 || (n & (n - 1)))
            throw Unsupported{};
        if (API(arm_rfft_fast_init_f32, arm_rfft_fast_init_f64)(&plan, n) != ARM_MATH_SUCCESS)
            throw std::runtime_error("CMSIS-DSP setup");
        packed.resize(n);
#if BITS == 32 && defined(ARM_MATH_NEON)
        work.resize(2 * n);
#endif
    }
    void forward(int n, Real *x, Bin *z) {
        Real *out = reinterpret_cast<Real *>(z);
#if BITS == 32 && defined(ARM_MATH_NEON)
        arm_rfft_fast_f32(&plan, x, out, work.data(), 0);
#else
        std::copy_n(x, n, packed.data());
        API(arm_rfft_fast_f32, arm_rfft_fast_f64)(&plan, packed.data(), out, 0);
#endif
        z[n / 2] = z[0].imag();
        z[0].imag(0);
    }
    void inverse(int n, Bin *z, Real *y) {
        std::copy_n(reinterpret_cast<Real *>(z), n, packed.data());
        packed[1] = z[n / 2].real();
#if BITS == 32 && defined(ARM_MATH_NEON)
        arm_rfft_fast_f32(&plan, packed.data(), y, work.data(), 1);
#else
        API(arm_rfft_fast_f32, arm_rfft_fast_f64)(&plan, packed.data(), y, 1);
#endif
    }
};
#elif defined(USE_VDSP)
#include <Accelerate/Accelerate.h>
#define DSP(name) API(vDSP_DFT_##name, vDSP_DFT_##name##D)
struct Row {
    DSP(Setup) f, b;
    std::vector<Real> re, im;
    explicit Row(int n) : re(n / 2), im(n / 2) {
        f = DSP(zrop_CreateSetup)(nullptr, n, vDSP_DFT_FORWARD);
        if (!f)
            throw Unsupported{};
        b = DSP(zrop_CreateSetup)(nullptr, n, vDSP_DFT_INVERSE);
        if (!b) {
            DSP(DestroySetup)(f);
            throw std::runtime_error("vDSP inverse setup");
        }
    }
    void forward(int n, Real *x, Bin *z) {
        for (int i = 0; i < n / 2; ++i) {
            re[i] = x[2 * i];
            im[i] = x[2 * i + 1];
        }
        DSP(Execute)(f, re.data(), im.data(), re.data(), im.data());
        // The real vDSP forward transform is twice the conventional DFT.
        for (int i = 0; i < n / 2; ++i)
            z[i] = Bin(re[i], im[i]) * Real(0.5);
        z[n / 2] = z[0].imag();
        z[0].imag(0);
    }
    void inverse(int n, Bin *z, Real *y) {
        for (int i = 0; i < n / 2; ++i) {
            re[i] = z[i].real();
            im[i] = z[i].imag();
        }
        im[0] = z[n / 2].real();
        DSP(Execute)(b, re.data(), im.data(), re.data(), im.data());
        Real scale = Real(1) / n;
        for (int i = 0; i < n / 2; ++i) {
            y[2 * i] = scale * re[i];
            y[2 * i + 1] = scale * im[i];
        }
    }
    ~Row() {
        DSP(DestroySetup)(f);
        DSP(DestroySetup)(b);
    }
};
#endif
struct Plan {
    Row row;
    int n, batch;
    explicit Plan(Problem p) : row(p.n), n(p.n), batch(p.batch) {}
    void forward(Real *x, Bin *z) {
        for (int i = 0; i < batch; ++i)
            row.forward(n, x + i * n, z + i * (n / 2 + 1));
    }
    void inverse(Bin *z, Real *y) {
        for (int i = 0; i < batch; ++i)
            row.inverse(n, z + i * (n / 2 + 1), y + i * n);
    }
};
#endif

// Same eight pointer/length pairs as the Blood and Rust probes. Never
// propagate exceptions through the C ABI. Status 2 denotes a size exclusion.
extern "C" int trial(const uint64_t *cfg, size_t nc, Real *x, size_t nx, Bin *z, size_t nz, Bin *forward,
                     size_t, Real *inverse, size_t, Real *pair, size_t, uint64_t *pressure, size_t words,
                     uint64_t *times, size_t nt) try {
    bool batch = cfg[4];
    Problem p{cfg + 6 + batch, int(nc) - 6 - batch, batch ? int(cfg[6]) : 1,
              int(cfg[3]),     int(cfg[nc - 1]),    int(nx),
              int(nz / 2),     bool(cfg[5])};
    auto start = Clock::now();
    Plan plan(p);
    times[0] = duration_cast<nanoseconds>(Clock::now() - start).count();
    for (size_t k = 1; k < nt; ++k) {
        if (k >= 6 + cfg[1])
            for (size_t j = 0; j < words; j += 8)
                ++pressure[j];
        size_t loops = k >= 3 && k <= 5 ? cfg[0] : 1;
        start = Clock::now();
        for (size_t j = 0; j < loops; ++j) {
            if (k == 1 || k == 3)
                plan.forward(x, forward);
            else if (k == 2 || k == 4)
                plan.inverse(z, inverse);
            else {
                plan.forward(x, forward);
                plan.inverse(forward, pair);
            }
        }
        times[k] = duration_cast<nanoseconds>(Clock::now() - start).count();
    }
    return 1;
}
#if defined(USE_VDSP) || defined(USE_PFFFT) || defined(USE_CMSIS)
catch (Unsupported &) {
    return 2;
}
#endif
catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 0;
}
