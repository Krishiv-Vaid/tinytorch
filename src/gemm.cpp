// GEMM driver: blocking, packing, threading and kernel dispatch.

#include "tinytorch/gemm.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>

#include "gemm_kernels.h"
#include "parallel.h"
#include "tinytorch/allocator.h"
#include "tinytorch/error.h"
#include "vecmath.h"

namespace tt {

namespace detail {
namespace {

// ---------------------------------------------------------------- portable kernel

template <class T, int MR, int NR>
void generic_kernel(int64_t kc, const T* a, const T* b, T* c, int64_t rsc, T alpha, T beta) {
    T acc[MR][NR] = {};
    for (int64_t k = 0; k < kc; ++k) {
        for (int i = 0; i < MR; ++i) {
            const T av = a[i];
            for (int j = 0; j < NR; ++j) acc[i][j] += av * b[j];
        }
        a += MR;
        b += NR;
    }
    for (int i = 0; i < MR; ++i) {
        T* p = c + i * rsc;
        if (beta == T(0)) {
            for (int j = 0; j < NR; ++j) p[j] = alpha * acc[i][j];
        } else {
            for (int j = 0; j < NR; ++j) p[j] = alpha * acc[i][j] + beta * p[j];
        }
    }
}

template <class T>
KernelSpec<T> generic_spec();
template <>
KernelSpec<float> generic_spec() { return {"generic 4x8", 4, 8, 128, 256, 4096, generic_kernel<float, 4, 8>}; }
template <>
KernelSpec<double> generic_spec() { return {"generic 4x4", 4, 4, 64, 256, 4096, generic_kernel<double, 4, 4>}; }

// ---------------------------------------------------------------- dispatch

GemmKernel parse_env() {
    const char* e = std::getenv("TT_GEMM_KERNEL");
    if (!e) return GemmKernel::Auto;
    const std::string s(e);
    if (s == "generic") return GemmKernel::Generic;
    if (s == "avx2") return GemmKernel::Avx2;
    if (s == "avx512") return GemmKernel::Avx512;
    return GemmKernel::Auto;
}

std::atomic<GemmKernel> g_requested{parse_env()};
std::atomic<const KernelSpec<float>*> g_float_override{nullptr};

GemmKernel resolve(GemmKernel k) {
    if (k == GemmKernel::Auto || !gemm_kernel_supported(k)) {
        if (cpu_has_avx512f()) return GemmKernel::Avx512;
        if (cpu_has_avx2_fma()) return GemmKernel::Avx2;
        return GemmKernel::Generic;
    }
    return k;
}

template <class T>
KernelSpec<T> spec_for(GemmKernel k);
template <>
KernelSpec<float> spec_for(GemmKernel k) {
    switch (resolve(k)) {
        case GemmKernel::Avx512: return avx512_spec_f32();
        case GemmKernel::Avx2: return avx2_spec_f32();
        default: return generic_spec<float>();
    }
}
template <>
KernelSpec<double> spec_for(GemmKernel k) {
    switch (resolve(k)) {
        case GemmKernel::Avx512: return avx512_spec_f64();
        case GemmKernel::Avx2: return avx2_spec_f64();
        default: return generic_spec<double>();
    }
}

// TT_GEMM_BLOCKING="mc,kc,nc" overrides the cache blocking (for tuning on a
// new CPU with bench_gemm). mc is rounded to a multiple of MR, nc of NR.
template <class T>
KernelSpec<T> tuned(KernelSpec<T> ks) {
    static const struct Override {
        long mc = 0, kc = 0, nc = 0;
        Override() {
            if (const char* e = std::getenv("TT_GEMM_BLOCKING")) std::sscanf(e, "%ld,%ld,%ld", &mc, &kc, &nc);
        }
    } o;
    if (o.mc > 0) ks.mc = int(std::max<long>(ks.mr, o.mc / ks.mr * ks.mr));
    if (o.kc > 0) ks.kc = int(o.kc);
    if (o.nc > 0) ks.nc = int(std::max<long>(ks.nr, o.nc / ks.nr * ks.nr));
    return ks;
}

// ---------------------------------------------------------------- packing

// A block (mc x kc) -> panels of MR rows; within a panel, k-major (MR values per k).
template <class T>
void pack_a(int64_t mc, int64_t kc, const T* A, int64_t rsA, int64_t csA, int mr, T* dst) {
    for (int64_t p = 0; p < mc; p += mr) {
        const int64_t rows = std::min<int64_t>(mr, mc - p);
        const T* src = A + p * rsA;
        if (rows == mr && rsA == 1) {
            for (int64_t k = 0; k < kc; ++k) {
                std::memcpy(dst, src + k * csA, sizeof(T) * size_t(mr));
                dst += mr;
            }
        } else if (rows == mr) {
            for (int64_t k = 0; k < kc; ++k) {
                for (int i = 0; i < mr; ++i) dst[i] = src[i * rsA + k * csA];
                dst += mr;
            }
        } else {
            for (int64_t k = 0; k < kc; ++k) {
                int i = 0;
                for (; i < rows; ++i) dst[i] = src[i * rsA + k * csA];
                for (; i < mr; ++i) dst[i] = T(0);
                dst += mr;
            }
        }
    }
}

// One NR-wide panel of B (kc x cols) -> k-major (NR values per k), zero padded.
template <class T>
void pack_b_panel(int64_t kc, int64_t cols, const T* B, int64_t rsB, int64_t csB, int nr, T* dst) {
    if (cols == nr && csB == 1) {
        for (int64_t k = 0; k < kc; ++k) {
            std::memcpy(dst, B + k * rsB, sizeof(T) * size_t(nr));
            dst += nr;
        }
    } else {
        for (int64_t k = 0; k < kc; ++k) {
            int j = 0;
            for (; j < cols; ++j) dst[j] = B[k * rsB + j * csB];
            for (; j < nr; ++j) dst[j] = T(0);
            dst += nr;
        }
    }
}

// Thread-local, growable, aligned buffer for the packed A block.
template <class T>
T* a_buffer(size_t n) {
    struct Buf {
        T* p = nullptr;
        size_t cap = 0;
        ~Buf() { aligned_free_bytes(p); }
    };
    thread_local Buf buf;
    if (buf.cap < n) {
        aligned_free_bytes(buf.p);
        buf.p = static_cast<T*>(aligned_alloc_bytes(n * sizeof(T)));
        buf.cap = n;
    }
    return buf.p;
}

// C[0:m, 0:n] = beta * C (used when K == 0).
template <class T>
void scale_c(int64_t M, int64_t N, T beta, T* C, int64_t rsC, int64_t csC) {
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
            T& c = C[i * rsC + j * csC];
            c = beta == T(0) ? T(0) : beta * c;
        }
}

// Direct loops for tiny problems, where packing would cost more than it saves.
template <class T>
void small_gemm(int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA, const T* B,
                int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC) {
    for (int64_t i = 0; i < M; ++i) {
        T row[64];
        for (int64_t j = 0; j < N; ++j) row[j] = T(0);
        for (int64_t k = 0; k < K; ++k) {
            const T a = A[i * rsA + k * csA];
            const T* b = B + k * rsB;
            for (int64_t j = 0; j < N; ++j) row[j] += a * b[j * csB];
        }
        for (int64_t j = 0; j < N; ++j) {
            T& c = C[i * rsC + j * csC];
            c = beta == T(0) ? alpha * row[j] : alpha * row[j] + beta * c;
        }
    }
}

template <class T>
void gemm_impl(int max_threads, int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA,
               const T* B, int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC) {
    TT_CHECK(M >= 0 && N >= 0 && K >= 0, "gemm: negative dimension");
    if (M == 0 || N == 0) return;
    if (K == 0 || alpha == T(0)) {
        scale_c(M, N, beta, C, rsC, csC);
        return;
    }
    if (N <= 64 && M * N * K <= 32 * 32 * 32) {
        small_gemm(M, N, K, alpha, A, rsA, csA, B, rsB, csB, beta, C, rsC, csC);
        return;
    }

    // Few rows against contiguous columns of B (decoding one token through a
    // linear layer): packing all of B to use it M times costs more than the
    // product, so take dot products straight from memory.
    if constexpr (std::is_same_v<T, float>) {
        if (M <= 3 && rsB == 1 && csA == 1 && csC == 1) {
            const vec::Kernels& vk = vec::kernels();
            const int64_t grain = max_threads > 1 ? std::max<int64_t>(1, 65536 / std::max<int64_t>(K * M, 1)) : N;
            parallel_for(0, (N + 3) / 4, grain, [&](int64_t b, int64_t e) {
                for (int64_t j = 4 * b; j < std::min(4 * e, N); j += 4)
                    for (int64_t i = 0; i < M; ++i) {
                        float r[4];
                        const int64_t nj = std::min<int64_t>(4, N - j);
                        if (nj == 4) vk.dot4(K, A + i * rsA, B + j * csB, csB, r);
                        else
                            for (int64_t l = 0; l < nj; ++l) r[l] = float(vk.dot(K, A + i * rsA, B + (j + l) * csB));
                        float* c = C + i * rsC + j;
                        for (int64_t l = 0; l < nj; ++l) c[l] = beta == 0.0f ? alpha * r[l] : alpha * r[l] + beta * c[l];
                    }
            });
            return;
        }
    }

    KernelSpec<T> ks = tuned(spec_for<T>(g_requested.load(std::memory_order_relaxed)));
    if constexpr (std::is_same_v<T, float>)
        if (const KernelSpec<float>* o = g_float_override.load(std::memory_order_acquire)) ks = *o;
    const int MR = ks.mr, NR = ks.nr;
    const int64_t KC = ks.kc;
    const int64_t NC = ks.nc;

    // Threads: roughly one per 1.5 MFLOP of work, capped by the configured count.
    const double flops = 2.0 * double(M) * double(N) * double(K);
    int nt = std::max(1, int(std::min<double>(max_threads, flops / 1.5e6)));

    const int64_t MC = ks.mc;
    ScratchMark scratch;
    const int64_t nc_max = std::min<int64_t>(NC, N);
    const int64_t panels_max = (nc_max + NR - 1) / NR;
    T* Bp = scratch.arena().allocate_array<T>(size_t(KC * panels_max * NR));
    const bool unit_c = csC == 1;
    const int64_t row_panels = (M + MR - 1) / MR;

    for (int64_t jc = 0; jc < N; jc += NC) {
        const int64_t nc = std::min<int64_t>(NC, N - jc);
        const int64_t n_panels = (nc + NR - 1) / NR;

        // Split C into an mp x np grid of thread tiles (mp * np = nt). Each
        // tile costs its area plus the A rows it must pack (a column split
        // makes several threads pack the same rows). Packing an element costs about
        // as much as eight of the FMAs that use it, hence the + 8 columns.
        int mp = 1, np = 1;
        {
            int64_t best = INT64_MAX;
            for (int m = nt; m >= 1; --m) {
                if (nt % m) continue;
                const int n = nt / m;
                const int64_t cost = ((row_panels + m - 1) / m) * MR * (((n_panels + n - 1) / n) * NR + 8);
                if (cost < best) {
                    best = cost;
                    mp = m;
                    np = n;
                }
            }
        }
        const int64_t rows_per = (row_panels + mp - 1) / mp * MR;
        const int64_t panels_per = (n_panels + np - 1) / np;

        for (int64_t pc = 0; pc < K; pc += KC) {
            const int64_t kc = std::min<int64_t>(KC, K - pc);
            const T beta_eff = pc == 0 ? beta : T(1);

            auto pack_b = [&](int64_t b, int64_t e) {
                for (int64_t p = b; p < e; ++p) {
                    const int64_t j0 = p * NR;
                    pack_b_panel(kc, std::min<int64_t>(NR, nc - j0), B + pc * rsB + (jc + j0) * csB, rsB, csB, NR,
                                 Bp + p * NR * kc);
                }
            };

            // Thread tile (ti, tj): rows [r0, r1), column panels [p0, p1).
            auto run_tile = [&](int ti, int tj) {
                const int64_t r0 = ti * rows_per, r1 = std::min<int64_t>(M, r0 + rows_per);
                const int64_t p0 = tj * panels_per, p1 = std::min<int64_t>(n_panels, p0 + panels_per);
                if (r0 >= r1 || p0 >= p1) return;
                T* Ap = a_buffer<T>(size_t((MC + MR) * KC));
                alignas(64) T tile[16 * 32];
                for (int64_t ic = r0; ic < r1; ic += MC) {
                    const int64_t mc = std::min<int64_t>(MC, r1 - ic);
                    pack_a(mc, kc, A + ic * rsA + pc * csA, rsA, csA, MR, Ap);
                    for (int64_t p = p0; p < p1; ++p) {
                        const int64_t j0 = p * NR;
                        const int64_t nr = std::min<int64_t>(NR, nc - j0);
                        const T* bp = Bp + p * NR * kc;
                        for (int64_t ir = 0; ir < mc; ir += MR) {
                            const int64_t mr = std::min<int64_t>(MR, mc - ir);
                            T* c = C + (ic + ir) * rsC + (jc + j0) * csC;
                            const T* ap = Ap + ir * kc;
                            if (mr == MR && nr == NR && unit_c) {
                                ks.fn(kc, ap, bp, c, rsC, alpha, beta_eff);
                            } else {
                                ks.fn(kc, ap, bp, tile, NR, T(1), T(0));
                                for (int64_t i = 0; i < mr; ++i)
                                    for (int64_t j = 0; j < nr; ++j) {
                                        T& dst = c[i * rsC + j * csC];
                                        const T v = alpha * tile[i * NR + j];
                                        dst = beta_eff == T(0) ? v : v + beta_eff * dst;
                                    }
                            }
                        }
                    }
                }
            };

#ifdef _OPENMP
            if (nt > 1 && !omp_in_parallel()) {
// The full team is started even when fewer tiles exist (see parallel_for).
#pragma omp parallel num_threads(std::max(nt, std::min(max_threads, num_threads())))
                {
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < n_panels; ++p) pack_b(p, p + 1);
                    // The implicit barrier above publishes the packed B panel.
                    // Dealt round-robin: the team may be smaller than requested.
                    const int team = omp_get_num_threads();
                    for (int t = omp_get_thread_num(); t < nt; t += team) run_tile(t / np, t % np);
                }
                continue;
            }
#endif
            pack_b(0, n_panels);
            for (int t = 0; t < mp * np; ++t) run_tile(t / np, t % np);
        }
    }
}

}  // namespace

void set_float_kernel_override(const KernelSpec<float>* spec) { g_float_override.store(spec, std::memory_order_release); }

}  // namespace detail

bool gemm_kernel_supported(GemmKernel k) {
    switch (k) {
        case GemmKernel::Auto:
        case GemmKernel::Generic: return true;
        case GemmKernel::Avx2: return detail::cpu_has_avx2_fma();
        case GemmKernel::Avx512: return detail::cpu_has_avx512f();
    }
    return false;
}

bool set_gemm_kernel(GemmKernel k) {
    if (!gemm_kernel_supported(k)) return false;
    detail::g_requested.store(k);
    return true;
}

GemmKernel gemm_kernel() { return detail::resolve(detail::g_requested.load()); }

const char* gemm_kernel_name(GemmKernel k, bool double_precision) {
    if (k == GemmKernel::Auto) k = gemm_kernel();
    return double_precision ? detail::spec_for<double>(k).name : detail::spec_for<float>(k).name;
}

template <class T>
void gemm(int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA, const T* B, int64_t rsB,
          int64_t csB, T beta, T* C, int64_t rsC, int64_t csC) {
    detail::gemm_impl<T>(num_threads(), M, N, K, alpha, A, rsA, csA, B, rsB, csB, beta, C, rsC, csC);
}

template <class T>
void gemm_threads(int threads, int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA,
                  const T* B, int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC) {
    detail::gemm_impl<T>(std::max(1, threads), M, N, K, alpha, A, rsA, csA, B, rsB, csB, beta, C, rsC, csC);
}

template <class T>
void gemm_reference(int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA, const T* B,
                    int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC) {
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
            double acc = 0;
            for (int64_t k = 0; k < K; ++k) acc += double(A[i * rsA + k * csA]) * double(B[k * rsB + j * csB]);
            T& c = C[i * rsC + j * csC];
            c = beta == T(0) ? T(alpha * acc) : T(alpha * acc + beta * c);
        }
}

#define TT_INST(T)                                                                                          \
    template void gemm<T>(int64_t, int64_t, int64_t, T, const T*, int64_t, int64_t, const T*, int64_t,       \
                          int64_t, T, T*, int64_t, int64_t);                                                 \
    template void gemm_threads<T>(int, int64_t, int64_t, int64_t, T, const T*, int64_t, int64_t, const T*,   \
                                  int64_t, int64_t, T, T*, int64_t, int64_t);                                \
    template void gemm_reference<T>(int64_t, int64_t, int64_t, T, const T*, int64_t, int64_t, const T*,      \
                                    int64_t, int64_t, T, T*, int64_t, int64_t);
TT_INST(float)
TT_INST(double)
#undef TT_INST

}  // namespace tt
