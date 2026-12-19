#pragma once
// Thread count for kernels (GEMM, elementwise, reductions, convolution).
// Backed by OpenMP when TinyTorch is built with it; otherwise always 1.

namespace tt {

int num_threads();
void set_num_threads(int n);  // n <= 0 restores the default (hardware threads)

}  // namespace tt
