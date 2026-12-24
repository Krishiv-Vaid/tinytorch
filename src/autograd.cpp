#include "tinytorch/autograd.h"

#include <sstream>
#include <unordered_map>

#include "instantiate.h"
#include "op_hooks.h"
#include "tinytorch/ops.h"
#include "tinytorch/random.h"

namespace tt {

namespace {

using detail::EnableGrad;

template <class T>
TensorT<T> tracked_copy(const TensorT<T>& x) {
    TensorT<T> l = x.detach().clone();
    l.requires_grad_(true);
    return l;
}

template <class T>
TensorT<T> or_zeros(const TensorT<T>& g, const Shape& s) {
    return g.defined() ? g.detach() : TensorT<T>::zeros(s);
}

}  // namespace

template <class T>
std::pair<TensorT<T>, TensorT<T>> vjp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v) {
    EnableGrad on;
    const TensorT<T> l = tracked_copy(x), y = f(l);
    if (!y.requires_grad()) return {y, TensorT<T>::zeros(x.shape())};
    return {y.detach(), or_zeros(grad<T>({y}, {l}, {v}, {.allow_unused = true})[0], x.shape())};
}

template <class T>
std::pair<TensorT<T>, TensorT<T>> jvp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v) {
    TT_CHECK(v.shape() == x.shape(), "jvp: tangent shape ", to_string(v.shape()), " does not match ", to_string(x.shape()));
    if (ForwardAD::scope_id()) return jvp_by_double_vjp(f, x, v);  // scopes do not nest
    EnableGrad on;  // f may itself call tt::grad
    ForwardAD fwd;
    const TensorT<T> y = f(make_dual(x.detach(), v.detach()));
    return {y.detach(), or_zeros(tangent_of(y), y.shape())};
}

template <class T>
std::pair<TensorT<T>, TensorT<T>> jvp_by_double_vjp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v) {
    TT_CHECK(v.shape() == x.shape(), "jvp: tangent shape ", to_string(v.shape()), " does not match ", to_string(x.shape()));
    EnableGrad on;
    const TensorT<T> l = tracked_copy(x), y = f(l);
    if (!y.requires_grad()) return {y, TensorT<T>::zeros(y.shape())};
    const TensorT<T> u = TensorT<T>::zeros(y.shape(), true);
    const TensorT<T> g = grad<T>({y}, {l}, {u}, {.create_graph = true, .allow_unused = true})[0];
    if (!g.defined() || !g.requires_grad()) return {y.detach(), TensorT<T>::zeros(y.shape())};
    return {y.detach(), or_zeros(grad<T>({g}, {u}, {v.detach()}, {.allow_unused = true})[0], y.shape())};
}

template <class T>
std::pair<TensorT<T>, TensorT<T>> hvp(const TensorFn<T>& f, const TensorT<T>& x, const TensorT<T>& v, HvpMode mode) {
    TT_CHECK(v.shape() == x.shape(), "hvp: direction shape ", to_string(v.shape()), " does not match ", to_string(x.shape()));
    EnableGrad on;
    const TensorT<T> l = tracked_copy(x);
    if (mode == HvpMode::ForwardOverReverse && !ForwardAD::scope_id()) {
        ForwardAD fwd;
        detail::set_tangent(l, v.detach());
        const TensorT<T> y = f(l);
        TT_CHECK(y.numel() == 1, "hvp: f must return one element, got ", to_string(y.shape()));
        if (!y.requires_grad()) return {y, TensorT<T>::zeros(x.shape())};
        const TensorT<T> g = grad<T>({y}, {l}, {}, {.allow_unused = true})[0];
        return {y.detach(), or_zeros(g.defined() ? tangent_of(g) : g, x.shape())};
    }
    const TensorT<T> y = f(l);
    TT_CHECK(y.numel() == 1, "hvp: f must return one element, got ", to_string(y.shape()));
    if (!y.requires_grad()) return {y, TensorT<T>::zeros(x.shape())};
    const TensorT<T> g = grad<T>({y}, {l}, {}, {.create_graph = true, .allow_unused = true})[0];
    if (!g.defined() || !g.requires_grad()) return {y.detach(), TensorT<T>::zeros(x.shape())};
    return {y.detach(), or_zeros(grad<T>({g}, {l}, {v.detach()}, {.allow_unused = true})[0], x.shape())};
}

namespace {
// Rows of d(y)/d(l), one backward pass per element of y.
template <class T>
TensorT<T> rows_of_jacobian(const TensorT<T>& y, const TensorT<T>& l) {
    Shape s = y.shape();
    s.insert(s.end(), l.shape().begin(), l.shape().end());
    TensorT<T> out = TensorT<T>::zeros({y.numel(), l.numel()});
    if (y.requires_grad())
        for (int64_t i = 0; i < y.numel(); ++i) {
            TensorT<T> seed = TensorT<T>::zeros(y.shape());
            seed.data()[i] = T(1);
            const TensorT<T> g = grad<T>({y}, {l}, {seed}, {.retain_graph = true, .allow_unused = true})[0];
            if (g.defined()) out.select(0, i).copy_(g.detach().reshape({l.numel()}));
        }
    return out.reshape(s);
}
}  // namespace

template <class T>
TensorT<T> jacobian(const TensorFn<T>& f, const TensorT<T>& x) {
    EnableGrad on;
    const TensorT<T> l = tracked_copy(x);
    return rows_of_jacobian(f(l), l);
}

template <class T>
TensorT<T> jacobian_forward(const TensorFn<T>& f, const TensorT<T>& x) {
    TensorT<T> cols;  // [y..., x.numel()]
    Shape s;
    TensorT<T> seed = TensorT<T>::zeros(x.shape());
    for (int64_t j = 0; j < x.numel(); ++j) {
        seed.data()[j] = T(1);
        const TensorT<T> col = jvp(f, x, seed).second;
        seed.data()[j] = T(0);
        if (j == 0) {
            s = col.shape();
            cols = TensorT<T>::empty({col.numel(), x.numel()});
        }
        cols.select(1, j).copy_(col.reshape({col.numel()}));
    }
    if (!cols.defined()) {
        s = f(x.detach()).shape();
        cols = TensorT<T>::zeros({numel(s), 0});
    }
    s.insert(s.end(), x.shape().begin(), x.shape().end());
    return cols.reshape(s);
}

template <class T>
TensorT<T> hessian(const TensorFn<T>& f, const TensorT<T>& x) {
    EnableGrad on;
    const TensorT<T> l = tracked_copy(x), y = f(l);
    TT_CHECK(y.numel() == 1, "hessian: f must return one element, got ", to_string(y.shape()));
    TensorT<T> g = TensorT<T>::zeros(x.shape());
    if (y.requires_grad()) {
        const TensorT<T> r = grad<T>({y}, {l}, {}, {.create_graph = true, .allow_unused = true})[0];
        if (r.defined()) g = r;
    }
    return rows_of_jacobian(g, l);
}

template <class T>
TensorT<T> checkpoint(const std::function<TensorT<T>(const std::vector<TensorT<T>>&)>& f,
                      const std::vector<TensorT<T>>& inputs) {
    if (!GradMode::enabled()) return f(inputs);
    const std::mt19937_64 rng = generator();
    TensorT<T> out;
    {
        NoGradGuard ng;
        // A fresh handle: f may return one of its inputs or a parameter.
        const TensorT<T> y = f(inputs);
        out = y.detach();
        detail::set_tangent(out, tangent_of(y));
    }
    std::vector<Saved<T>> saved;
    for (auto& t : inputs) saved.emplace_back(t);
    set_history<T>(out, "CheckpointBackward", inputs, [f, saved, rng](const TensorT<T>& g) -> std::vector<TensorT<T>> {
        struct RestoreRng {
            std::mt19937_64 now = generator();
            ~RestoreRng() { generator() = now; }
        } restore;
        generator() = rng;
        std::vector<TensorT<T>> leaves;
        for (auto& s : saved) {
            const TensorT<T> t = s.get();
            TensorT<T> l = t.detach();
            if (t.requires_grad()) l.requires_grad_(true);
            leaves.push_back(l);
        }
        EnableGrad on;
        const TensorT<T> y = f(leaves);
        std::vector<TensorT<T>> grads(leaves.size());
        if (y.requires_grad()) {
            backward<T>({y}, {g});
            for (size_t i = 0; i < leaves.size(); ++i)
                if (leaves[i].requires_grad()) grads[i] = leaves[i].grad();
        }
        return grads;
    }, true);
    // Its tangent is known (above), but the re-run cannot be differentiated again.
    out.grad_fn()->twice_differentiable = false;
    return out;
}

template <class T>
std::string graph_to_dot(const TensorT<T>& t) {
    std::ostringstream os;
    os << "digraph autograd {\n  rankdir=BT;\n  node [shape=box, fontname=\"monospace\"];\n";
    std::unordered_map<const void*, int> ids;
    std::vector<const Node<T>*> stack;
    auto id_of = [&](const void* p) { return ids.try_emplace(p, int(ids.size())); };
    auto visit = [&](const Node<T>* n) {
        auto [it, fresh] = id_of(n);
        if (fresh) {
            os << "  n" << it->second << " [label=\"" << n->name() << "\"];\n";
            stack.push_back(n);
        }
        return it->second;
    };
    if (t.grad_fn()) visit(t.grad_fn().get());
    while (!stack.empty()) {
        const Node<T>* n = stack.back();
        stack.pop_back();
        const int me = ids.at(n);
        for (auto& e : n->next) {
            if (!e.active()) continue;
            int src;
            if (e.fn) {
                src = visit(e.fn.get());
            } else {
                auto [it, fresh] = id_of(e.leaf.get());
                src = it->second;
                if (fresh)
                    os << "  n" << src << " [label=\"leaf " << to_string(e.leaf->shape) << "\", style=filled, fillcolor=lightblue];\n";
            }
            os << "  n" << src << " -> n" << me << " [label=\"" << to_string(e.shape) << "\"];\n";
        }
    }
    os << "}\n";
    return os.str();
}

#define TT_INST(T)                                                                                               \
    template std::pair<TensorT<T>, TensorT<T>> vjp<T>(const TensorFn<T>&, const TensorT<T>&, const TensorT<T>&); \
    template std::pair<TensorT<T>, TensorT<T>> jvp<T>(const TensorFn<T>&, const TensorT<T>&, const TensorT<T>&); \
    template std::pair<TensorT<T>, TensorT<T>> jvp_by_double_vjp<T>(const TensorFn<T>&, const TensorT<T>&, const TensorT<T>&); \
    template std::pair<TensorT<T>, TensorT<T>> hvp<T>(const TensorFn<T>&, const TensorT<T>&, const TensorT<T>&, HvpMode); \
    template TensorT<T> jacobian_forward<T>(const TensorFn<T>&, const TensorT<T>&);                              \
    template TensorT<T> jacobian<T>(const TensorFn<T>&, const TensorT<T>&);                                      \
    template TensorT<T> hessian<T>(const TensorFn<T>&, const TensorT<T>&);                                       \
    template TensorT<T> checkpoint<T>(const std::function<TensorT<T>(const std::vector<TensorT<T>>&)>&,          \
                                      const std::vector<TensorT<T>>&);                                           \
    template std::string graph_to_dot<T>(const TensorT<T>&);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
