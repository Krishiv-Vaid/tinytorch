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

// (f(x), J v): native forward mode. One pass, no graph, and memory for one
// tangent per live value.
template <class T>
std::pair<TensorT<T>, TensorT<T>> jvp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v);

// The same product as the derivative of u -> u^T J (two reverse passes). Slower;
// kept as an independent check of the forward rules.
template <class T>
std::pair<TensorT<T>, TensorT<T>> jvp_by_double_vjp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v);

// (f(x), H v) for scalar f, without forming H. ForwardOverReverse propagates the
// tangent v through one forward and one backward pass; ReverseOverReverse
// differentiates the recorded gradient. Same result, different cost and memory.
enum class HvpMode { ForwardOverReverse, ReverseOverReverse };
template <class T>
std::pair<TensorT<T>, TensorT<T>> hvp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v,
                                      HvpMode mode = HvpMode::ForwardOverReverse);

// Shape f(x).shape + x.shape; one backward pass per output element.
template <class T>
TensorT<T> jacobian(const TensorFn<T>& f, const TensorT<T>& x);

// The same matrix from one forward pass per input element: cheaper when f has
// more outputs than inputs.
template <class T>
TensorT<T> jacobian_forward(const TensorFn<T>& f, const TensorT<T>& x);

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
