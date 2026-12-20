#pragma once
// General matrix multiply, C = alpha * A * B + beta * C.
//
// A is M x K, B is K x N and C is M x N; each is described by a pointer plus a
// row stride and a column stride (in elements), so transposed or sliced views
// are multiplied in place without first being copied. beta == 0 overwrites C
// (its old contents may be uninitialised).
//
// The implementation follows the GotoBLAS/BLIS design: B is packed into
// KC x NC panels that stay in L3, A into MC x KC blocks that stay in L2, and a
// register-blocked micro-kernel streams both packed panels through FMA units.
// Micro-kernels are selected at run time from what the CPU supports.

#include <cstdint>

namespace tt {

enum class GemmKernel {
    Auto,     // best kernel the CPU supports (default; env TT_GEMM_KERNEL overrides)
    Generic,  // portable C++ (compiler auto-vectorised)
    Avx2,     // AVX2 + FMA: 6x16 (float) / 6x8 (double) register tiles
    Avx512,   // AVX-512F: 14x32 (float) / 14x16 (double) register tiles
};

template <class T>
void gemm(int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA, const T* B,
          int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC);

// Same as gemm, but never uses more than `threads` threads (1 = serial).
template <class T>
void gemm_threads(int threads, int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA,
                  const T* B, int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC);

// Straightforward triple loop (double accumulation), for testing.
template <class T>
void gemm_reference(int64_t M, int64_t N, int64_t K, T alpha, const T* A, int64_t rsA, int64_t csA, const T* B,
                    int64_t rsB, int64_t csB, T beta, T* C, int64_t rsC, int64_t csC);

// Selects the micro-kernel; returns false if the CPU does not support it.
bool set_gemm_kernel(GemmKernel k);
GemmKernel gemm_kernel();
bool gemm_kernel_supported(GemmKernel k);
// Kernel name with its register tile, e.g. "avx2-fma 6x16" (float) or "avx2-fma 6x8"
// (double_precision). Auto means the active kernel.
const char* gemm_kernel_name(GemmKernel k = GemmKernel::Auto, bool double_precision = false);

}  // namespace tt
