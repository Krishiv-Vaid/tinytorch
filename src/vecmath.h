#pragma once
// Internal: vectorised float kernels, dispatched at run time (AVX-512 / AVX2+FMA /
// baseline). Pointers may alias only if equal. Any n, any alignment.

#include <cstdint>

namespace tt::vec {

using Unary = void (*)(int64_t n, const float* x, float* y);
using UnaryGrad = void (*)(int64_t n, const float* g, const float* x, float* out);

struct Kernels {
    const char* isa;
    Unary exp, tanh, sigmoid, gelu, silu;
    UnaryGrad gelu_grad, silu_grad;                      // out = g * f'(x)
    float (*max)(int64_t n, const float* x);             // -inf for n == 0; ignores NaN
    // y = exp(x - shift); returns the sum of y (accumulated in double).
    double (*exp_shift_sum)(int64_t n, const float* x, float shift, float* y);
    double (*sum)(int64_t n, const float* x);
    double (*dot)(int64_t n, const float* x, const float* y);
    double (*sum_sq_dev)(int64_t n, const float* x, double mean);  // sum (x - mean)^2
    // out[j] = x . (y + j * stride) for j in 0..3, accumulated in float.
    void (*dot4)(int64_t n, const float* x, const float* y, int64_t stride, float* out);
    // out[j] = x . w_j for int8 rows w_j = w + j * stride, j in 0..3 (exact int8 -> float).
    void (*dot4_i8)(int64_t n, const float* x, const int8_t* w, int64_t stride, float* out);
    void (*scale)(int64_t n, float a, float* x);
    void (*axpy)(int64_t n, float a, const float* x, float* y);
};

const Kernels& kernels();
// Table for a specific level: 0 baseline, 1 AVX2+FMA, 2 AVX-512. nullptr if unsupported here.
const Kernels* kernels_for(int level);

}  // namespace tt::vec
