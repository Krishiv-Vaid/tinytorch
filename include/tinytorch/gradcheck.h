#pragma once
// Finite-difference gradient checking.
//
// For f: inputs -> tensor, gradcheck forms the scalar L = sum(f(inputs) * R)
// with a fixed random R (so every output element contributes with a distinct
// weight), backpropagates L, and compares each analytic partial derivative
// with the central difference (L(x + eps) - L(x - eps)) / (2 eps). Run it in
// double precision (TensorD): every op is instantiated for double.

#include <functional>
#include <string>
#include <vector>

#include "tinytorch/tensor.h"

namespace tt {

struct GradcheckOptions {
    double eps = 1e-6;
    double atol = 1e-6;
    double rtol = 1e-4;
    uint64_t seed = 1234;
    // A check that compared nothing fails unless this is set.
    bool allow_empty = false;
};

struct GradcheckResult {
    bool ok = true;
    double max_abs_error = 0;
    double max_rel_error = 0;
    int64_t checked = 0;  // number of partial derivatives compared
    std::string message;  // first failure, if any
    explicit operator bool() const { return ok; }
};

using GradcheckFn = std::function<TensorD(const std::vector<TensorD>&)>;

// Fails on any non-finite analytic or numeric derivative, and when nothing was compared.
// Inputs that require grad are checked; the others are held constant.
GradcheckResult gradcheck(const GradcheckFn& f, const std::vector<TensorD>& inputs, GradcheckOptions opt = {});

// Checks second derivatives: applies gradcheck to the backward pass of f itself,
// as a function of both the inputs and the incoming gradient.
GradcheckResult gradgradcheck(const GradcheckFn& f, const std::vector<TensorD>& inputs,
                              GradcheckOptions opt = {.eps = 1e-5, .atol = 1e-5, .rtol = 1e-4});

}  // namespace tt
