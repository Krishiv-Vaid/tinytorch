#pragma once
// Internal: micro-kernel interface shared by the GEMM driver and kernels.
//
// A micro-kernel computes the MR x NR tile
//     C = alpha * (Ap * Bp) + beta * C       (beta == 0: C is overwritten)
// from a packed A panel (kc steps of MR values) and a packed B panel (kc steps
// of NR values, 64-byte aligned). C has row stride rsc and unit column stride.

#include <cstdint>

namespace tt::detail {

template <class T>
using MicroKernel = void (*)(int64_t kc, const T* a, const T* b, T* c, int64_t rsc, T alpha, T beta);

template <class T>
struct KernelSpec {
    const char* name;
    int mr, nr;      // register tile
    int mc, kc, nc;  // cache blocking
    MicroKernel<T> fn;
};

// Research hook: while set, float GEMM uses this kernel and blocking instead of
// the dispatched one (research/kernel_autotuning evaluates generated kernels in
// the real driver this way). Not thread safe with concurrent GEMM calls.
void set_float_kernel_override(const KernelSpec<float>* spec);

bool cpu_has_avx2_fma();
bool cpu_has_avx512f();

KernelSpec<float> avx2_spec_f32();
KernelSpec<double> avx2_spec_f64();
KernelSpec<float> avx512_spec_f32();
KernelSpec<double> avx512_spec_f64();

}  // namespace tt::detail
