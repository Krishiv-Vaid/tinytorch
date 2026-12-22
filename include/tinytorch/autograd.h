#pragma once
// Functional differentiation on top of tt::grad, activation checkpointing and
// graph inspection. Everything works for TensorT<float> and TensorT<double>.

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "tinytorch/tensor.h"

namespace tt {

template <class T>
using TensorFn = std::function<TensorT<T>(const TensorT<T>&)>;

// (f(x), v^T J): reverse mode, one backward pass.
template <class T>
std::pair<TensorT<T>, TensorT<T>> vjp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v);

// (f(x), J v): forward-mode product. Computed as the derivative of u -> u^T J
// (two reverse passes), so it needs every op in f to be twice differentiable.
template <class T>
std::pair<TensorT<T>, TensorT<T>> jvp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v);

// (f(x), H v) for scalar f, without forming H.
template <class T>
std::pair<TensorT<T>, TensorT<T>> hvp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v);

// Shape f(x).shape + x.shape; one backward pass per output element.
template <class T>
TensorT<T> jacobian(const TensorFn<T>& f, const TensorT<T>& x);

// Shape x.shape + x.shape for scalar f; one backward pass per input element.
template <class T>
TensorT<T> hessian(const TensorFn<T>& f, const TensorT<T>& x);

// Runs f(inputs) without recording it; the backward pass re-runs f with
// recording on. Trades one extra forward for not holding f's activations.
// Parameters used inside f receive their gradients as usual under backward()
// (tt::grad cannot see them). The random generator is rewound for the re-run, so
// dropout repeats its masks. f must be deterministic otherwise, and is copied
// into the graph.
template <class T>
TensorT<T> checkpoint(const std::function<TensorT<T>(const std::vector<TensorT<T>>&)>& f,
                      const std::vector<TensorT<T>>& inputs);

// Graphviz source for the graph that produced t.
template <class T>
std::string graph_to_dot(const TensorT<T>& t);

}  // namespace tt
