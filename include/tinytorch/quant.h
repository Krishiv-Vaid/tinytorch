#pragma once
// Weight-only int8 quantisation for inference.
//
// Each output row of a [out, in] weight gets its own scale s = max|w| / 127 and
// is stored as round(w / s), so every weight is reproduced to within s / 2.
// Activations stay float. A product with few rows (decoding) reads the int8
// rows directly, a quarter of the memory traffic of float32; larger products
// dequantise one block of rows at a time into float and call gemm.

#include <cstdint>
#include <memory>
#include <vector>

#include "tinytorch/tensor.h"

namespace tt {

struct Int8Weight {
    int64_t out = 0, in = 0;
    std::vector<int8_t> q;     // [out, in], row-major
    std::vector<float> scale;  // [out]

    static Int8Weight quantize(const Tensor& w);
    Tensor dequantize() const;
    int64_t bytes() const { return int64_t(q.size()) + int64_t(scale.size() * sizeof(float)); }
};

// x [..., in] -> [..., out]: x @ dequantize(w)^T + bias. Not differentiable.
Tensor linear_int8(const Tensor& x, const Int8Weight& w, const Tensor& bias = {});

}  // namespace tt
