// x86 GEMM micro-kernels. Each function carries its own target attribute so
// this file builds without -mavx2/-mavx512f; the driver only calls a kernel
// after checking CPUID.
//
// Register budgets:
//   AVX2   float  6x16: 12 accumulators + 2 B vectors + 1 broadcast = 15 of 16 ymm
//   AVX2   double 6x8 : same layout with 4-wide vectors
//   AVX512 float 14x32: 28 accumulators + 2 B vectors + 1 broadcast = 31 of 32 zmm
//   AVX512 double 14x16: same layout with 8-wide vectors

#include "gemm_kernels.h"

// The kernels rely on GCC/Clang function-level target attributes and
// __builtin_cpu_supports; other compilers get the portable kernel only.
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TT_X86 1
#endif

namespace tt::detail {

#if TT_X86

bool cpu_has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}
bool cpu_has_avx512f() {
    static const bool ok = __builtin_cpu_supports("avx512f");
    return ok;
}

namespace {

#define TT_PRAGMA(x) _Pragma(#x)
#define TT_UNROLL(n) TT_PRAGMA(GCC unroll n)

// ---------------------------------------------------------------- AVX2 + FMA

__attribute__((target("avx2,fma"))) void sgemm_avx2_6x16(int64_t kc, const float* a, const float* b, float* c,
                                                         int64_t rsc, float alpha, float beta) {
    __m256 acc[6][2];
    TT_UNROLL(6)
    for (int i = 0; i < 6; ++i) {
        acc[i][0] = _mm256_setzero_ps();
        acc[i][1] = _mm256_setzero_ps();
        _mm_prefetch(reinterpret_cast<const char*>(c + i * rsc), _MM_HINT_T0);
    }
    TT_UNROLL(4)
    for (int64_t k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_load_ps(b);
        const __m256 b1 = _mm256_load_ps(b + 8);
        _mm_prefetch(reinterpret_cast<const char*>(b + 128), _MM_HINT_T0);
        TT_UNROLL(6)
        for (int i = 0; i < 6; ++i) {
            const __m256 av = _mm256_broadcast_ss(a + i);
            acc[i][0] = _mm256_fmadd_ps(av, b0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(av, b1, acc[i][1]);
        }
        a += 6;
        b += 16;
    }
    const __m256 va = _mm256_set1_ps(alpha);
    if (beta == 0.0f) {
        TT_UNROLL(6)
        for (int i = 0; i < 6; ++i) {
            _mm256_storeu_ps(c + i * rsc, _mm256_mul_ps(va, acc[i][0]));
            _mm256_storeu_ps(c + i * rsc + 8, _mm256_mul_ps(va, acc[i][1]));
        }
    } else {
        const __m256 vb = _mm256_set1_ps(beta);
        TT_UNROLL(6)
        for (int i = 0; i < 6; ++i) {
            float* p = c + i * rsc;
            _mm256_storeu_ps(p, _mm256_fmadd_ps(vb, _mm256_loadu_ps(p), _mm256_mul_ps(va, acc[i][0])));
            _mm256_storeu_ps(p + 8, _mm256_fmadd_ps(vb, _mm256_loadu_ps(p + 8), _mm256_mul_ps(va, acc[i][1])));
        }
    }
}

__attribute__((target("avx2,fma"))) void dgemm_avx2_6x8(int64_t kc, const double* a, const double* b, double* c,
                                                        int64_t rsc, double alpha, double beta) {
    __m256d acc[6][2];
    TT_UNROLL(6)
    for (int i = 0; i < 6; ++i) {
        acc[i][0] = _mm256_setzero_pd();
        acc[i][1] = _mm256_setzero_pd();
        _mm_prefetch(reinterpret_cast<const char*>(c + i * rsc), _MM_HINT_T0);
    }
    TT_UNROLL(4)
    for (int64_t k = 0; k < kc; ++k) {
        const __m256d b0 = _mm256_load_pd(b);
        const __m256d b1 = _mm256_load_pd(b + 4);
        _mm_prefetch(reinterpret_cast<const char*>(b + 64), _MM_HINT_T0);
        TT_UNROLL(6)
        for (int i = 0; i < 6; ++i) {
            const __m256d av = _mm256_broadcast_sd(a + i);
            acc[i][0] = _mm256_fmadd_pd(av, b0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_pd(av, b1, acc[i][1]);
        }
        a += 6;
        b += 8;
    }
    const __m256d va = _mm256_set1_pd(alpha);
    if (beta == 0.0) {
        TT_UNROLL(6)
        for (int i = 0; i < 6; ++i) {
            _mm256_storeu_pd(c + i * rsc, _mm256_mul_pd(va, acc[i][0]));
            _mm256_storeu_pd(c + i * rsc + 4, _mm256_mul_pd(va, acc[i][1]));
        }
    } else {
        const __m256d vb = _mm256_set1_pd(beta);
        TT_UNROLL(6)
        for (int i = 0; i < 6; ++i) {
            double* p = c + i * rsc;
            _mm256_storeu_pd(p, _mm256_fmadd_pd(vb, _mm256_loadu_pd(p), _mm256_mul_pd(va, acc[i][0])));
            _mm256_storeu_pd(p + 4, _mm256_fmadd_pd(vb, _mm256_loadu_pd(p + 4), _mm256_mul_pd(va, acc[i][1])));
        }
    }
}

// ---------------------------------------------------------------- AVX-512F

__attribute__((target("avx512f"))) void sgemm_avx512_14x32(int64_t kc, const float* a, const float* b, float* c,
                                                           int64_t rsc, float alpha, float beta) {
    __m512 acc[14][2];
    TT_UNROLL(14)
    for (int i = 0; i < 14; ++i) {
        acc[i][0] = _mm512_setzero_ps();
        acc[i][1] = _mm512_setzero_ps();
        _mm_prefetch(reinterpret_cast<const char*>(c + i * rsc), _MM_HINT_T0);
    }
    TT_UNROLL(2)
    for (int64_t k = 0; k < kc; ++k) {
        const __m512 b0 = _mm512_load_ps(b);
        const __m512 b1 = _mm512_load_ps(b + 16);
        _mm_prefetch(reinterpret_cast<const char*>(b + 256), _MM_HINT_T0);
        TT_UNROLL(14)
        for (int i = 0; i < 14; ++i) {
            const __m512 av = _mm512_set1_ps(a[i]);
            acc[i][0] = _mm512_fmadd_ps(av, b0, acc[i][0]);
            acc[i][1] = _mm512_fmadd_ps(av, b1, acc[i][1]);
        }
        a += 14;
        b += 32;
    }
    const __m512 va = _mm512_set1_ps(alpha);
    if (beta == 0.0f) {
        TT_UNROLL(14)
        for (int i = 0; i < 14; ++i) {
            _mm512_storeu_ps(c + i * rsc, _mm512_mul_ps(va, acc[i][0]));
            _mm512_storeu_ps(c + i * rsc + 16, _mm512_mul_ps(va, acc[i][1]));
        }
    } else {
        const __m512 vb = _mm512_set1_ps(beta);
        TT_UNROLL(14)
        for (int i = 0; i < 14; ++i) {
            float* p = c + i * rsc;
            _mm512_storeu_ps(p, _mm512_fmadd_ps(vb, _mm512_loadu_ps(p), _mm512_mul_ps(va, acc[i][0])));
            _mm512_storeu_ps(p + 16, _mm512_fmadd_ps(vb, _mm512_loadu_ps(p + 16), _mm512_mul_ps(va, acc[i][1])));
        }
    }
}

__attribute__((target("avx512f"))) void dgemm_avx512_14x16(int64_t kc, const double* a, const double* b,
                                                           double* c, int64_t rsc, double alpha, double beta) {
    __m512d acc[14][2];
    TT_UNROLL(14)
    for (int i = 0; i < 14; ++i) {
        acc[i][0] = _mm512_setzero_pd();
        acc[i][1] = _mm512_setzero_pd();
        _mm_prefetch(reinterpret_cast<const char*>(c + i * rsc), _MM_HINT_T0);
    }
    TT_UNROLL(2)
    for (int64_t k = 0; k < kc; ++k) {
        const __m512d b0 = _mm512_load_pd(b);
        const __m512d b1 = _mm512_load_pd(b + 8);
        _mm_prefetch(reinterpret_cast<const char*>(b + 128), _MM_HINT_T0);
        TT_UNROLL(14)
        for (int i = 0; i < 14; ++i) {
            const __m512d av = _mm512_set1_pd(a[i]);
            acc[i][0] = _mm512_fmadd_pd(av, b0, acc[i][0]);
            acc[i][1] = _mm512_fmadd_pd(av, b1, acc[i][1]);
        }
        a += 14;
        b += 16;
    }
    const __m512d va = _mm512_set1_pd(alpha);
    if (beta == 0.0) {
        TT_UNROLL(14)
        for (int i = 0; i < 14; ++i) {
            _mm512_storeu_pd(c + i * rsc, _mm512_mul_pd(va, acc[i][0]));
            _mm512_storeu_pd(c + i * rsc + 8, _mm512_mul_pd(va, acc[i][1]));
        }
    } else {
        const __m512d vb = _mm512_set1_pd(beta);
        TT_UNROLL(14)
        for (int i = 0; i < 14; ++i) {
            double* p = c + i * rsc;
            _mm512_storeu_pd(p, _mm512_fmadd_pd(vb, _mm512_loadu_pd(p), _mm512_mul_pd(va, acc[i][0])));
            _mm512_storeu_pd(p + 8, _mm512_fmadd_pd(vb, _mm512_loadu_pd(p + 8), _mm512_mul_pd(va, acc[i][1])));
        }
    }
}

}  // namespace

//                                  name               mr  nr   mc   kc    nc
KernelSpec<float> avx2_spec_f32() { return {"avx2-fma 6x16", 6, 16, 72, 384, 4080, sgemm_avx2_6x16}; }
KernelSpec<double> avx2_spec_f64() { return {"avx2-fma 6x8", 6, 8, 72, 256, 4080, dgemm_avx2_6x8}; }
KernelSpec<float> avx512_spec_f32() { return {"avx512f 14x32", 14, 32, 168, 256, 4096, sgemm_avx512_14x32}; }
KernelSpec<double> avx512_spec_f64() { return {"avx512f 14x16", 14, 16, 112, 256, 4096, dgemm_avx512_14x16}; }

#else  // not x86

bool cpu_has_avx2_fma() { return false; }
bool cpu_has_avx512f() { return false; }
KernelSpec<float> avx2_spec_f32() { return {}; }
KernelSpec<double> avx2_spec_f64() { return {}; }
KernelSpec<float> avx512_spec_f32() { return {}; }
KernelSpec<double> avx512_spec_f64() { return {}; }

#endif

}  // namespace tt::detail
