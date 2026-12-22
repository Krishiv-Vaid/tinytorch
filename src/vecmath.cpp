// The loop bodies are written once as branch-free scalar code and compiled
// three times under different target attributes; the compiler vectorises each.
//
// exp: Cephes-style. x = k ln2 + r with |r| <= ln2/2, a degree-6 minimax
// polynomial for e^r, then scaling by 2^k in two steps so results overflow to
// inf and underflow through the denormals correctly. NaN propagates.

#include "vecmath.h"

#include <bit>
#include <limits>

#include "gemm_kernels.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define TT_VEC_X86 1
#endif
#if defined(__GNUC__) || defined(__clang__)
#define TT_INLINE inline __attribute__((always_inline))
#define TT_INLINE_LAMBDA __attribute__((always_inline))
#else
#define TT_INLINE inline
#define TT_INLINE_LAMBDA
#endif

namespace tt::vec {
namespace {

template <bool FMA>
TT_INLINE float mad(float a, float b, float c) {
    if constexpr (FMA) return __builtin_fmaf(a, b, c);
    else return a * b + c;
}

// The clamp is a separate pass (see exp_map): with the selects in the same
// loop as the polynomial, GCC turns them into branches and stops vectorising.
TT_INLINE float clamp_exp_arg(float x) {
    const float c = x > 89.0f ? 89.0f : x;  // e^89 overflows float, e^-104 rounds to 0
    return c < -104.0f ? -104.0f : c;       // NaN passes through both selects
}

// e^x for x in [-104, 89] (or NaN). Branch free.
template <bool F>
TT_INLINE float exp_core(float x) {
    const float magic = 12582912.0f;  // 1.5 * 2^23: adding it rounds to an integer
    const float kf = mad<F>(x, 1.44269504088896341f, magic);
    const int32_t k = std::bit_cast<int32_t>(kf) - std::bit_cast<int32_t>(magic);
    const float n = kf - magic;
    float r = mad<F>(n, -0.693359375f, x);
    r = mad<F>(n, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = mad<F>(p, r, 1.3981999507e-3f);
    p = mad<F>(p, r, 8.3334519073e-3f);
    p = mad<F>(p, r, 4.1665795894e-2f);
    p = mad<F>(p, r, 1.6666665459e-1f);
    p = mad<F>(p, r, 5.0000001201e-1f);
    p = mad<F>(p, r * r, r) + 1.0f;
    const int32_t h = k >> 1;  // 2^k in two factors, so k = -150 still reaches the denormals
    return p * std::bit_cast<float>((h + 127) << 23) * std::bit_cast<float>((k - h + 127) << 23);
}

constexpr float kGeluA = 0.7978845608028654f, kGeluC = 0.044715f;
constexpr int64_t kBlock = 256;

// y[i] = post(x[i], exp(pre(x[i]))), in blocks of three simple loops each.
// y may alias x exactly.
template <bool F, class Pre, class Post>
TT_INLINE void exp_map(int64_t n, const float* x, float* y, const Pre& pre, const Post& post) {
    float u[kBlock];
    for (int64_t b = 0; b < n; b += kBlock) {
        const int64_t m = n - b < kBlock ? n - b : kBlock;
        for (int64_t i = 0; i < m; ++i) u[i] = clamp_exp_arg(pre(x[b + i]));
        for (int64_t i = 0; i < m; ++i) u[i] = exp_core<F>(u[i]);
        for (int64_t i = 0; i < m; ++i) y[b + i] = post(x[b + i], u[i]);
    }
}

template <bool F>
TT_INLINE void tanh_loop(int64_t n, const float* x, float* y) {
    // |x| < 0.625: odd polynomial (1 - 2/(e^2x + 1) would cancel); else via exp.
    float e[kBlock], s[kBlock];
    for (int64_t b = 0; b < n; b += kBlock) {
        const int64_t m = n - b < kBlock ? n - b : kBlock;
        for (int64_t i = 0; i < m; ++i) e[i] = clamp_exp_arg(2.0f * x[b + i]);
        for (int64_t i = 0; i < m; ++i) e[i] = 1.0f - 2.0f / (exp_core<F>(e[i]) + 1.0f);
        for (int64_t i = 0; i < m; ++i) {
            const float v = x[b + i], z = v * v;
            float p = -5.70498872745e-3f;
            p = mad<F>(p, z, 2.06390887954e-2f);
            p = mad<F>(p, z, -5.37397155531e-2f);
            p = mad<F>(p, z, 1.33314422036e-1f);
            p = mad<F>(p, z, -3.33332819422e-1f);
            s[i] = mad<F>(p * z, v, v);
        }
        for (int64_t i = 0; i < m; ++i) y[b + i] = x[b + i] * x[b + i] < 0.390625f ? s[i] : e[i];
    }
}

// gelu(x) = 0.5 x (1 + tanh(u)) = x * sigmoid(2u) = x / (1 + e^(-2u)),
// u = a (x + c x^3). Beyond |x| = 20 both tails have saturated.
TT_INLINE float gelu_clamp(float x) {
    const float c = x > 20.0f ? 20.0f : x;
    return c < -20.0f ? -20.0f : c;
}
TT_INLINE float gelu_neg2u(float x) {
    const float c = gelu_clamp(x);
    return -2.0f * kGeluA * c * (kGeluC * c * c + 1.0f);
}

template <bool F>
TT_INLINE void gelu_grad_loop(int64_t n, const float* g, const float* x, float* o) {
    float e[kBlock];
    for (int64_t b = 0; b < n; b += kBlock) {
        const int64_t m = n - b < kBlock ? n - b : kBlock;
        for (int64_t i = 0; i < m; ++i) e[i] = clamp_exp_arg(gelu_neg2u(x[b + i]));
        for (int64_t i = 0; i < m; ++i) e[i] = exp_core<F>(e[i]);
        for (int64_t i = 0; i < m; ++i) {
            const float c = gelu_clamp(x[b + i]), c2 = c * c, s = 1.0f / (1.0f + e[i]);
            const float w = 2.0f * kGeluA * c * mad<F>(3.0f * kGeluC, c2, 1.0f);  // x * d(2u)/dx
            o[b + i] = g[b + i] * (s + s * (1.0f - s) * w);
        }
    }
}

template <bool F>
TT_INLINE void silu_grad_loop(int64_t n, const float* g, const float* x, float* o) {
    float e[kBlock];
    for (int64_t b = 0; b < n; b += kBlock) {
        const int64_t m = n - b < kBlock ? n - b : kBlock;
        for (int64_t i = 0; i < m; ++i) e[i] = clamp_exp_arg(-x[b + i]);
        for (int64_t i = 0; i < m; ++i) e[i] = exp_core<F>(e[i]);
        for (int64_t i = 0; i < m; ++i) {
            const float v = x[b + i], s = 1.0f / (1.0f + e[i]);
            const float vc = v < -104.0f ? 0.0f : v;  // s == 0 there; avoids 0 * -inf
            o[b + i] = g[b + i] * s * (1.0f + vc * (1.0f - s));
        }
    }
}

// Reductions keep 16 independent partial sums, which is what lets them vectorise
// without -ffast-math; the order of additions does not depend on the ISA.
constexpr int kLanes = 16;

template <class G>
TT_INLINE double reduce(int64_t n, const G& term) {
    double acc[kLanes] = {};
    int64_t i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int l = 0; l < kLanes; ++l) acc[l] += term(i + l);
    double tail = 0;
    for (; i < n; ++i) tail += term(i);
    for (int w = kLanes / 2; w; w /= 2)
        for (int l = 0; l < w; ++l) acc[l] += acc[l + w];
    return acc[0] + tail;
}

template <bool F>
TT_INLINE double exp_shift_sum1(int64_t n, const float* x, float shift, float* y) {
    exp_map<F>(n, x, y, [shift](float v) TT_INLINE_LAMBDA { return v - shift; }, [](float, float e) TT_INLINE_LAMBDA { return e; });
    return reduce(n, [y](int64_t i) TT_INLINE_LAMBDA { return double(y[i]); });
}

TT_INLINE float max1(int64_t n, const float* x) {
    float m[kLanes];
    for (float& v : m) v = -std::numeric_limits<float>::infinity();
    int64_t i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int l = 0; l < kLanes; ++l) m[l] = x[i + l] > m[l] ? x[i + l] : m[l];
    for (; i < n; ++i) m[0] = x[i] > m[0] ? x[i] : m[0];
    for (int l = 1; l < kLanes; ++l) m[0] = m[l] > m[0] ? m[l] : m[0];
    return m[0];
}

template <bool F>
TT_INLINE void dot4_loop(int64_t n, const float* x, const float* y, int64_t st, float* out) {
    float a[4][2 * kLanes] = {};
    int64_t i = 0;
    for (; i + 2 * kLanes <= n; i += 2 * kLanes)
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 2 * kLanes; ++l) a[j][l] = mad<F>(x[i + l], y[j * st + i + l], a[j][l]);
    for (int j = 0; j < 4; ++j) {
        float tail = 0;
        for (int64_t k = i; k < n; ++k) tail = mad<F>(x[k], y[j * st + k], tail);
        for (int w = kLanes; w; w /= 2)
            for (int l = 0; l < w; ++l) a[j][l] += a[j][l + w];
        out[j] = a[j][0] + tail;
    }
}

template <bool F>
TT_INLINE void dot4_i8_loop(int64_t n, const float* x, const int8_t* w, int64_t st, float* out) {
    float a[4][2 * kLanes] = {};
    int64_t i = 0;
    for (; i + 2 * kLanes <= n; i += 2 * kLanes)
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 2 * kLanes; ++l) a[j][l] = mad<F>(x[i + l], float(w[j * st + i + l]), a[j][l]);
    for (int j = 0; j < 4; ++j) {
        float tail = 0;
        for (int64_t k = i; k < n; ++k) tail = mad<F>(x[k], float(w[j * st + k]), tail);
        for (int s = kLanes; s; s /= 2)
            for (int l = 0; l < s; ++l) a[j][l] += a[j][l + s];
        out[j] = a[j][0] + tail;
    }
}

#define TT_DEFINE(NS, ATTR, F)                                                                                    \
    namespace NS {                                                                                                \
    ATTR void exp_(int64_t n, const float* x, float* y) { exp_map<F>(n, x, y, [](float v) TT_INLINE_LAMBDA { return v; }, [](float, float e) TT_INLINE_LAMBDA { return e; }); }  \
    ATTR void tanh_(int64_t n, const float* x, float* y) { tanh_loop<F>(n, x, y); } \
    ATTR void sigmoid_(int64_t n, const float* x, float* y) { exp_map<F>(n, x, y, [](float v) TT_INLINE_LAMBDA { return -v; }, [](float, float e) TT_INLINE_LAMBDA { return 1.0f / (1.0f + e); }); } \
    ATTR void gelu_(int64_t n, const float* x, float* y) { exp_map<F>(n, x, y, [](float v) TT_INLINE_LAMBDA { return gelu_neg2u(v); }, [](float v, float e) TT_INLINE_LAMBDA { return v / (1.0f + e); }); } \
    ATTR void silu_(int64_t n, const float* x, float* y) { exp_map<F>(n, x, y, [](float v) TT_INLINE_LAMBDA { return -v; }, [](float v, float e) TT_INLINE_LAMBDA { return v / (1.0f + e); }); } \
    ATTR void gelu_g(int64_t n, const float* g, const float* x, float* o) { gelu_grad_loop<F>(n, g, x, o); } \
    ATTR void silu_g(int64_t n, const float* g, const float* x, float* o) { silu_grad_loop<F>(n, g, x, o); } \
    ATTR float max_(int64_t n, const float* x) { return max1(n, x); }                                              \
    ATTR double ess_(int64_t n, const float* x, float s, float* y) { return exp_shift_sum1<F>(n, x, s, y); }        \
    ATTR double sum_(int64_t n, const float* x) { return reduce(n, [x](int64_t i) TT_INLINE_LAMBDA { return double(x[i]); }); } \
    ATTR double dot_(int64_t n, const float* x, const float* y) { return reduce(n, [x, y](int64_t i) TT_INLINE_LAMBDA { return double(x[i]) * double(y[i]); }); } \
    ATTR double dev_(int64_t n, const float* x, double m) { return reduce(n, [x, m](int64_t i) TT_INLINE_LAMBDA { const double d = double(x[i]) - m; return d * d; }); } \
    ATTR void dot4_(int64_t n, const float* x, const float* y, int64_t st, float* o) { dot4_loop<F>(n, x, y, st, o); } \
    ATTR void dot4i8_(int64_t n, const float* x, const int8_t* w, int64_t st, float* o) { dot4_i8_loop<F>(n, x, w, st, o); } \
    ATTR void scale_(int64_t n, float a, float* x) { for (int64_t i = 0; i < n; ++i) x[i] *= a; }                  \
    ATTR void axpy_(int64_t n, float a, const float* x, float* y) { for (int64_t i = 0; i < n; ++i) y[i] = mad<F>(a, x[i], y[i]); } \
    const Kernels table{#NS, exp_, tanh_, sigmoid_, gelu_, silu_, gelu_g, silu_g, max_, ess_, sum_, dot_, dev_, dot4_, dot4i8_, scale_, axpy_}; \
    }

TT_DEFINE(baseline, , false)
#if TT_VEC_X86
TT_DEFINE(avx2_fma, __attribute__((target("avx2,fma"))), true)
#if defined(__clang__)
TT_DEFINE(avx512, __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma"))), true)
#else  // GCC would otherwise use 256-bit vectors in AVX-512 code
TT_DEFINE(avx512, __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,prefer-vector-width=512"))), true)
#endif
#endif

}  // namespace

const Kernels* kernels_for(int level) {
    if (level == 0) return &baseline::table;
#if TT_VEC_X86
    if (level == 1 && detail::cpu_has_avx2_fma()) return &avx2_fma::table;
    if (level == 2 && detail::cpu_has_avx512f() && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl"))
        return &avx512::table;
#endif
    return nullptr;
}

const Kernels& kernels() {
    static const Kernels& k = [&]() -> const Kernels& {
        for (int l = 2; l > 0; --l)
            if (const Kernels* t = kernels_for(l)) return *t;
        return baseline::table;
    }();
    return k;
}

}  // namespace tt::vec
