#pragma once
// Internal helpers shared by the op implementations.

#include <vector>

#include "strided.h"
#include "tinytorch/ops.h"
#include "vecmath.h"

namespace tt::detail {

template <class T>
using Grads = std::vector<TensorT<T>>;

// An op's own output, saved for its backward pass. Holding the output itself
// would make a reference cycle (output -> node -> output), so this keeps a
// detached alias plus a weak link to the node, and reconnects the two when the
// backward pass is being recorded (create_graph).
template <class T>
class SavedOutput {
public:
    explicit SavedOutput(const TensorT<T>& out)
        : value_(out.detach()), node_(std::make_shared<std::weak_ptr<Node<T>>>()) {}
    void attach(const TensorT<T>& out) const { *node_ = out.grad_fn(); }
    TensorT<T> get() const {
        TensorT<T> v = value_.get();
        if (!GradMode::enabled()) return v;
        v = v.detach();
        v.impl_ptr()->grad_fn = node_->lock();
        v.impl_ptr()->requires_grad = v.impl_ptr()->grad_fn != nullptr;
        return v;
    }

private:
    Saved<T> value_;
    std::shared_ptr<std::weak_ptr<Node<T>>> node_;
};

using IndexList = std::shared_ptr<const std::vector<int64_t>>;
// out.flat[i] = a.flat[idx[i]], or 0 where idx[i] < 0; `a` is read in row-major order.
template <class T>
TensorT<T> take(const TensorT<T>& a, const IndexList& idx, const Shape& out_shape);
// Adjoint of take: zeros(shape), then out.flat[idx[i]] += g.flat[i].
template <class T>
TensorT<T> put_add(const TensorT<T>& g, const IndexList& idx, const Shape& shape);

// out = f(a) for a tensor of any layout; out is contiguous.
template <class T, class F>
TensorT<T> unary_map(const TensorT<T>& a, F f) {
    TensorT<T> out = TensorT<T>::empty(a.shape());
    map1<T>(a.shape(), out.data(), out.strides().data(), a.data(), a.strides().data(), f);
    return out;
}

// out = kernel(a) with a vectorised float kernel; strided rows go through a
// small contiguous buffer.
inline TensorT<float> unary_map_vec(const TensorT<float>& a, vec::Unary kernel) {
    TensorT<float> out = TensorT<float>::empty(a.shape());
    strided_for<2, float>(a.shape(), {out.data(), a.data()}, {out.strides().data(), a.strides().data()},
                          [&](int64_t n, std::array<float*, 2> p, std::array<int64_t, 2> s) {
                              if (s[0] == 1 && s[1] == 1) return kernel(n, p[1], p[0]);
                              float buf[256];
                              for (int64_t i = 0; i < n; i += 256) {
                                  const int64_t m = std::min<int64_t>(256, n - i);
                                  for (int64_t j = 0; j < m; ++j) buf[j] = p[1][(i + j) * s[1]];
                                  kernel(m, buf, buf);
                                  for (int64_t j = 0; j < m; ++j) p[0][(i + j) * s[0]] = buf[j];
                              }
                          });
    return out;
}

// out = g * f'(x) with a vectorised float kernel; falls back to dense copies for views.
inline TensorT<float> grad_map_vec(const TensorT<float>& g_in, const TensorT<float>& x_in, vec::UnaryGrad kernel) {
    const TensorT<float> g = g_in.contiguous(), x = x_in.contiguous();
    TensorT<float> out = TensorT<float>::empty(x.shape());
    parallel_for(0, x.numel(), 1 << 14, [&](int64_t b, int64_t e) { kernel(e - b, g.data() + b, x.data() + b, out.data() + b); });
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

// Vector-Jacobian product of a fused op under create_graph: rebuilds the op from
// recorded primitives and differentiates that. Slower than the fused kernel but
// only used for higher-order derivatives.
template <class T, class F>
Grads<T> vjp_by_composition(const TensorT<T>& g, const std::vector<TensorT<T>>& inputs, const F& compose) {
    std::vector<TensorT<T>> wrt;
    for (auto& t : inputs)
        if (t.defined() && t.requires_grad()) wrt.push_back(t);
    const auto r = grad<T>({compose()}, wrt, {g}, {.create_graph = true});
    Grads<T> out;
    size_t k = 0;
    for (auto& t : inputs) out.push_back(t.defined() && t.requires_grad() ? r[k++] : TensorT<T>());
    return out;
}

}  // namespace tt::detail
