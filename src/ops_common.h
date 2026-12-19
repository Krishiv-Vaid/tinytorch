#pragma once
// Internal helpers shared by the op implementations.

#include <vector>

#include "strided.h"
#include "tinytorch/ops.h"

namespace tt::detail {

template <class T>
using Grads = std::vector<TensorT<T>>;

// out = f(a) for a tensor of any layout; out is contiguous.
template <class T, class F>
TensorT<T> unary_map(const TensorT<T>& a, F f) {
    TensorT<T> out = TensorT<T>::empty(a.shape());
    map1<T>(a.shape(), out.data(), out.strides().data(), a.data(), a.strides().data(), f);
    return out;
}

// out = f(a, b) with broadcasting; out is contiguous.
template <class T, class F>
TensorT<T> binary_map(const TensorT<T>& a, const TensorT<T>& b, F f) {
    const Shape s = broadcast_shapes(a.shape(), b.shape());
    TensorT<T> out = TensorT<T>::empty(s);
    const Strides sa = broadcast_strides(a.shape(), a.strides(), s);
    const Strides sb = broadcast_strides(b.shape(), b.strides(), s);
    map2<T>(s, out.data(), out.strides().data(), a.data(), sa.data(), b.data(), sb.data(), f);
    return out;
}

// out = f(a, b, c) with broadcasting.
template <class T, class F>
TensorT<T> ternary_map(const TensorT<T>& a, const TensorT<T>& b, const TensorT<T>& c, F f) {
    const Shape s = broadcast_shapes(broadcast_shapes(a.shape(), b.shape()), c.shape());
    TensorT<T> out = TensorT<T>::empty(s);
    const Strides sa = broadcast_strides(a.shape(), a.strides(), s);
    const Strides sb = broadcast_strides(b.shape(), b.strides(), s);
    const Strides sc = broadcast_strides(c.shape(), c.strides(), s);
    map3<T>(s, out.data(), out.strides().data(), a.data(), sa.data(), b.data(), sb.data(), c.data(), sc.data(), f);
    return out;
}

}  // namespace tt::detail
