#pragma once
// Internal helpers shared by the op implementations.

#include <vector>

#include "strided.h"
#include "tinytorch/ops.h"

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
