#include "tinytorch/tensor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "instantiate.h"
#include "op_hooks.h"
#include "strided.h"
#include "tinytorch/ops.h"
#include "tinytorch/random.h"

namespace tt {

// ---------------------------------------------------------------- storage

namespace detail {
namespace {
thread_local StorageSlots* t_slots = nullptr;
}
StorageSlots::StorageSlots(std::vector<StorageSlot>& slots, std::shared_ptr<void> keepalive)
    : slots_(slots), keepalive_(std::move(keepalive)), previous_(t_slots) {
    t_slots = this;
}
StorageSlots::~StorageSlots() { t_slots = previous_; }
std::byte* StorageSlots::take(size_t bytes, std::shared_ptr<void>& keepalive) {
    if (!t_slots) return nullptr;
    for (auto& s : t_slots->slots_)
        if (!s.used && s.bytes == bytes) {
            s.used = true;
            keepalive = t_slots->keepalive_;
            return s.data;
        }
    return nullptr;
}
}  // namespace detail

std::shared_ptr<Storage> Storage::create(size_t nbytes) {
    std::shared_ptr<void> keep;
    if (void* p = detail::StorageSlots::take(nbytes, keep)) return std::make_shared<Storage>(p, nbytes, nullptr, std::move(keep));
    if (void* p = ArenaScope::allocate(nbytes, keep))
        return std::make_shared<Storage>(p, nbytes, nullptr, std::move(keep));
    Allocator* a = default_allocator();
    return std::make_shared<Storage>(a->allocate(nbytes), nbytes, a, nullptr);
}

uint64_t Storage::next_id() {
    static std::atomic<uint64_t> n{1};
    return n.fetch_add(1, std::memory_order_relaxed);
}

Storage::~Storage() {
    if (alloc_) alloc_->deallocate(data_, nbytes_);
}

// ---------------------------------------------------------------- grad mode

namespace {
thread_local bool t_grad_enabled = true;
}
bool GradMode::enabled() { return t_grad_enabled; }
void GradMode::set_enabled(bool on) { t_grad_enabled = on; }

// ---------------------------------------------------------------- forward mode

namespace {
thread_local uint64_t t_fwd_scope = 0;     // id of the live scope
thread_local bool t_fwd_on = false;        // live and not inside a tangent rule
thread_local bool t_fwd_differentiable = false;
}  // namespace

ForwardAD::ForwardAD(bool differentiable) {
    TT_CHECK(t_fwd_scope == 0, "ForwardAD scopes cannot be nested; use hvp, hessian or tt::grad for higher derivatives");
    static std::atomic<uint64_t> next{1};
    t_fwd_scope = next.fetch_add(1, std::memory_order_relaxed);
    t_fwd_on = true;
    t_fwd_differentiable = differentiable;
}
ForwardAD::~ForwardAD() {
    t_fwd_scope = 0;
    t_fwd_on = false;
}
bool ForwardAD::enabled() { return t_fwd_on; }
uint64_t ForwardAD::scope_id() { return t_fwd_scope; }

template <class T>
TensorT<T> make_dual(const TensorT<T>& primal, const TensorT<T>& tangent) {
    TT_CHECK(ForwardAD::scope_id() != 0, "make_dual needs a live ForwardAD scope");
    TT_CHECK(primal.shape() == tangent.shape(), "make_dual: tangent shape ", to_string(tangent.shape()), " does not match ",
             to_string(primal.shape()));
    TT_CHECK(!detail::has_tangent(primal), "make_dual: the primal already has a tangent");
    // Always a new handle, so that `primal` itself stays free of the tangent.
    TensorT<T> d = primal.unsqueeze(0).squeeze(0);
    detail::set_tangent(d, tangent);
    return d;
}
template <class T>
TensorT<T> tangent_of(const TensorT<T>& t) {
    return detail::has_tangent(t) ? TensorT<T>(t.impl_ptr()->tangent) : TensorT<T>();
}

namespace detail {

int& trace_pause_count();  // trace.cpp

RawScope::RawScope() : grad_(t_grad_enabled), fwd_(t_fwd_on), trace_pause_(trace_pause_count()) {
    t_grad_enabled = t_fwd_on = false;
    ++trace_pause_count();
}
RawScope::~RawScope() {
    t_grad_enabled = grad_;
    t_fwd_on = fwd_;
    trace_pause_count() = trace_pause_;
}
void set_forward_enabled(bool on) { t_fwd_on = on; }
RuleScope::RuleScope() : grad_(t_grad_enabled), fwd_(t_fwd_on) {
    t_fwd_on = false;
    if (!t_fwd_differentiable) t_grad_enabled = false;
}
RuleScope::~RuleScope() {
    t_grad_enabled = grad_;
    t_fwd_on = fwd_;
}

template <class T>
TensorT<T> plus(const TensorT<T>& a, const TensorT<T>& b) {
    if (!a.defined()) return b;
    return b.defined() ? add(a, b) : a;
}
template TensorT<float> plus(const TensorT<float>&, const TensorT<float>&);
template TensorT<double> plus(const TensorT<double>&, const TensorT<double>&);

}  // namespace detail

using detail::linear_rule;
using detail::OpCode;

// ---------------------------------------------------------------- nodes

template <class T>
std::vector<TensorT<T>> FunctionNode<T>::apply(const TensorT<T>& g) {
    TT_CHECK(fn, "trying to backward through ", name_,
             " a second time; its saved tensors were freed after the first backward "
             "(pass retain_graph = true to keep them)");
    return fn(g);
}

template <class T>
Saved<T>::Saved(const TensorT<T>& t) : impl_(t.impl_ptr()), version_(t.defined() ? t.storage()->version() : 0) {}

template <class T>
TensorT<T> Saved<T>::get() const {
    TT_CHECK(!impl_ || impl_->storage->version() == version_,
             "a tensor saved for backward was modified by an in-place operation (version ", version_,
             " when saved, ", impl_->storage->version(), " now)");
    return TensorT<T>(impl_);
}

template <class T>
static Edge<T> make_edge(const TensorT<T>& t) {
    Edge<T> e;
    if (!t.defined() || !t.requires_grad()) return e;
    if (t.grad_fn()) e.fn = t.grad_fn();
    else e.leaf = t.impl_ptr();
    e.shape = t.shape();
    return e;
}

template <class T>
void set_history(TensorT<T>& out, const char* name, std::initializer_list<const TensorT<T>*> inputs,
                 BackwardFn<T> fn, bool twice) {
    if (!twice && ForwardAD::enabled())
        for (auto* t : inputs)
            TT_CHECK(!detail::has_tangent(*t), name, " has no forward-mode rule, so the tangent of its input would be lost");
    auto node = std::make_shared<FunctionNode<T>>(name, std::move(fn));
    node->next.reserve(inputs.size());
    for (auto* t : inputs) node->next.push_back(make_edge(*t));
    node->twice_differentiable = twice;
    out.impl_ptr()->grad_fn = std::move(node);
    out.impl_ptr()->requires_grad = true;
}

template <class T>
void set_history(TensorT<T>& out, const char* name, const std::vector<TensorT<T>>& inputs, BackwardFn<T> fn,
                 bool twice) {
    if (!twice && ForwardAD::enabled())
        for (auto& t : inputs)
            TT_CHECK(!detail::has_tangent(t), name, " has no forward-mode rule, so the tangent of its input would be lost");
    auto node = std::make_shared<FunctionNode<T>>(name, std::move(fn));
    node->next.reserve(inputs.size());
    for (auto& t : inputs) node->next.push_back(make_edge(t));
    node->twice_differentiable = twice;
    out.impl_ptr()->grad_fn = std::move(node);
    out.impl_ptr()->requires_grad = true;
}

// ---------------------------------------------------------------- backward engine

namespace {

template <class T>
void accumulate_leaf(TensorImpl<T>& leaf, const TensorT<T>& g) {
    NoArenaGuard no_arena;  // gradients of leaves outlive any per-step arena
    if (!leaf.grad) {
        // Always a fresh dense copy: g may be a stride-0 view, or a handle that
        // the caller or another graph edge still holds.
        leaf.grad = g.detach().clone().impl_ptr();
    } else {
        TensorT<T>(leaf.grad).add_(g);
    }
}

}  // namespace

namespace {

thread_local bool t_anomaly = false;

template <class T>
TensorT<T> run_hooks(const std::vector<GradHook<T>>& hooks, TensorT<T> g) {
    for (auto& h : hooks) {
        TensorT<T> r = h(g);
        if (!r.defined()) continue;
        TT_CHECK(r.shape() == g.shape(), "gradient hook changed the shape from ", to_string(g.shape()), " to ",
                 to_string(r.shape()));
        g = std::move(r);
    }
    return g;
}

template <class T>
bool all_finite(const TensorT<T>& t) {
    const TensorT<T> c = t.detach().contiguous();
    for (int64_t i = 0; i < c.numel(); ++i)
        if (!std::isfinite(c.data()[i])) return false;
    return true;
}

// Runs the graph from `roots`. With `captures` == nullptr, gradients of leaves
// accumulate into .grad. Otherwise only nodes that lead to a captured tensor
// run, .grad is left alone and the captured gradients are returned.
template <class T>
std::vector<TensorT<T>> run_engine(const std::vector<TensorT<T>>& roots, const std::vector<TensorT<T>>& grads,
                                   const std::vector<TensorT<T>>* captures, bool retain_graph, bool create_graph) {
    TT_CHECK(roots.size() == grads.size(), "backward: ", roots.size(), " roots but ", grads.size(), " gradients");

    struct GradModeRestore {
        bool prev = GradMode::enabled();
        ~GradModeRestore() { GradMode::set_enabled(prev); }
    } restore;
    GradMode::set_enabled(create_graph);

    std::unordered_map<Node<T>*, int> deps;
    std::unordered_map<Node<T>*, TensorT<T>> pending;
    std::unordered_map<TensorImpl<T>*, TensorT<T>> leaf_pending;  // captured or hooked leaves
    // The maps are keyed by address, so iterating them would make the order of
    // execution, and with it rounding and hook order, depend on the heap. These
    // lists hold the same keys in the order the graph was walked.
    std::vector<Node<T>*> stack, order, discovered;
    std::vector<TensorImpl<T>*> leaf_order;

    std::unordered_set<Node<T>*> capture_nodes;
    std::unordered_set<TensorImpl<T>*> capture_leaves;
    if (captures)
        for (auto& c : *captures) {
            if (c.grad_fn()) capture_nodes.insert(c.grad_fn().get());
            else capture_leaves.insert(c.impl_ptr().get());
        }
    auto to_leaf = [&](const std::shared_ptr<TensorImpl<T>>& leaf, const TensorT<T>& g) {
        if (captures ? capture_leaves.count(leaf.get()) == 0 : leaf->hooks.empty()) {
            if (!captures) accumulate_leaf(*leaf, g);
            return;
        }
        auto [it, inserted] = leaf_pending.try_emplace(leaf.get(), g);
        if (inserted) leaf_order.push_back(leaf.get());
        else it->second = add(it->second, g);
    };

    // Count, for every node reachable from the roots, how many edges point at it.
    for (size_t r = 0; r < roots.size(); ++r) {
        const TensorT<T>& root = roots[r];
        TT_CHECK(root.requires_grad(), "backward on a tensor that does not require grad");
        TT_CHECK(grads[r].shape() == root.shape(), "backward: gradient shape ", to_string(grads[r].shape()),
                 " does not match tensor shape ", to_string(root.shape()));
        if (!root.grad_fn()) {
            to_leaf(root.impl_ptr(), grads[r]);
            continue;
        }
        Node<T>* n = root.grad_fn().get();
        auto [it, inserted] = pending.try_emplace(n, grads[r]);
        if (!inserted) it->second = add(it->second, grads[r]);
        if (deps.try_emplace(n, 0).second) stack.push_back(n), discovered.push_back(n);
    }
    std::unordered_map<TensorImpl<T>*, std::shared_ptr<TensorImpl<T>>> hooked_leaves;
    while (!stack.empty()) {
        Node<T>* n = stack.back();
        stack.pop_back();
        for (auto& e : n->next) {
            if (e.leaf && !e.leaf->hooks.empty()) hooked_leaves[e.leaf.get()] = e.leaf;
            if (!e.fn) continue;
            auto [it, inserted] = deps.try_emplace(e.fn.get(), 0);
            ++it->second;
            if (inserted) stack.push_back(e.fn.get()), discovered.push_back(e.fn.get());
        }
    }
    // Kahn's algorithm: every node comes after all of its consumers.
    for (size_t i = discovered.size(); i-- > 0;)
        if (deps[discovered[i]] == 0) stack.push_back(discovered[i]);
    order.reserve(deps.size());
    while (!stack.empty()) {
        Node<T>* n = stack.back();
        stack.pop_back();
        order.push_back(n);
        for (auto& e : n->next)
            if (e.fn && --deps[e.fn.get()] == 0) stack.push_back(e.fn.get());
    }
    // needed[n]: applying n contributes to a captured tensor.
    std::unordered_set<Node<T>*> needed;
    if (captures)
        for (size_t i = order.size(); i-- > 0;)
            for (auto& e : order[i]->next)
                if ((e.leaf && capture_leaves.count(e.leaf.get())) ||
                    (e.fn && (capture_nodes.count(e.fn.get()) || needed.count(e.fn.get())))) {
                    needed.insert(order[i]);
                    break;
                }

    std::unordered_map<Node<T>*, TensorT<T>> captured_nodes;
    for (Node<T>* n : order) {
        TensorT<T> g;
        if (auto it = pending.find(n); it != pending.end()) {
            g = std::move(it->second);
            pending.erase(it);
        }
        if (g.defined()) {
            g = run_hooks(n->hooks, std::move(g));
            if (captures && capture_nodes.count(n)) captured_nodes[n] = g;
            if (!captures || needed.count(n)) {
                TT_CHECK(!(create_graph || ForwardAD::enabled()) || n->twice_differentiable, n->name(),
                         " does not support create_graph or forward over reverse: its backward pass cannot be differentiated again");
                const std::vector<TensorT<T>> input_grads = n->apply(g);
                TT_CHECK(input_grads.size() == n->next.size(), n->name(), " returned ", input_grads.size(),
                         " gradients for ", n->next.size(), " inputs");
                for (size_t i = 0; i < n->next.size(); ++i) {
                    const Edge<T>& e = n->next[i];
                    const TensorT<T>& gi = input_grads[i];
                    if (!gi.defined() || !e.active()) continue;
                    TT_CHECK(gi.shape() == e.shape, n->name(), " produced a gradient of shape ", to_string(gi.shape()),
                             " for input ", i, " of shape ", to_string(e.shape));
                    if (t_anomaly)
                        TT_CHECK(all_finite(gi), "anomaly: ", n->name(), " produced a NaN or Inf gradient for input ", i,
                                 " of shape ", to_string(e.shape), all_finite(g) ? "" : " (its incoming gradient was already not finite)");
                    if (e.leaf) {
                        to_leaf(e.leaf, gi);
                    } else {
                        auto [pit, inserted] = pending.try_emplace(e.fn.get(), gi);
                        if (!inserted) pit->second = add(pit->second, gi);
                    }
                }
            }
        }
        if (!retain_graph) n->release();
    }

    std::vector<TensorT<T>> out;
    if (!captures) {
        for (auto* leaf : leaf_order) accumulate_leaf(*leaf, run_hooks(leaf->hooks, leaf_pending[leaf]));
        return out;
    }
    for (auto& c : *captures) {
        if (c.grad_fn()) {
            auto it = captured_nodes.find(c.grad_fn().get());
            out.push_back(it == captured_nodes.end() ? TensorT<T>() : it->second);
        } else {
            auto it = leaf_pending.find(c.impl_ptr().get());
            out.push_back(it == leaf_pending.end() ? TensorT<T>() : run_hooks(c.impl_ptr()->hooks, it->second));
        }
    }
    return out;
}

}  // namespace

AnomalyGuard::AnomalyGuard() : prev_(t_anomaly) { t_anomaly = true; }
AnomalyGuard::~AnomalyGuard() { t_anomaly = prev_; }

template <class T>
void backward(const std::vector<TensorT<T>>& roots, const std::vector<TensorT<T>>& grads, bool retain_graph) {
    run_engine<T>(roots, grads, nullptr, retain_graph, false);
}

template <class T>
std::vector<TensorT<T>> grad(const std::vector<TensorT<T>>& outputs, const std::vector<TensorT<T>>& inputs,
                             const std::vector<TensorT<T>>& grad_outputs, GradOptions opt) {
    std::vector<TensorT<T>> gs = grad_outputs;
    if (gs.empty())
        for (auto& o : outputs) {
            TT_CHECK(o.numel() == 1, "grad: grad_outputs is required for an output of shape ", to_string(o.shape()));
            gs.push_back(TensorT<T>::ones(o.shape()));
        }
    for (auto& i : inputs) TT_CHECK(i.defined() && i.requires_grad(), "grad: every input must require grad");
    auto r = run_engine<T>(outputs, gs, &inputs, opt.retain_graph || opt.create_graph, opt.create_graph);
    for (size_t i = 0; i < r.size(); ++i)
        TT_CHECK(r[i].defined() || opt.allow_unused, "grad: input ", i,
                 " is not part of the graph of the outputs (set allow_unused to get an undefined gradient)");
    return r;
}

// ---------------------------------------------------------------- factories

template <class T>
TensorT<T> TensorT<T>::empty(const Shape& shape, bool requires_grad) {
    for (int64_t s : shape) TT_CHECK(s >= 0, "negative dimension in shape ", tt::to_string(shape));
    auto impl = std::make_shared<TensorImpl<T>>();
    const int64_t n = tt::numel(shape);
    TT_CHECK(n <= int64_t(PTRDIFF_MAX / sizeof(T)), "shape ", tt::to_string(shape), " needs more bytes than a pointer can address");
    impl->storage = Storage::create(size_t(n) * sizeof(T));
    impl->shape = shape;
    impl->strides = contiguous_strides(shape);
    impl->requires_grad = requires_grad;
    return TensorT(std::move(impl));
}

template <class T>
TensorT<T> TensorT<T>::full(const Shape& shape, T value, bool requires_grad) {
    TensorT t = empty(shape);
    std::fill_n(t.data(), t.numel(), value);
    t.impl().requires_grad = requires_grad;
    t.impl().factory_constant = true;
    return t;
}

template <class T>
TensorT<T> TensorT<T>::zeros(const Shape& shape, bool requires_grad) { return full(shape, T(0), requires_grad); }
template <class T>
TensorT<T> TensorT<T>::ones(const Shape& shape, bool requires_grad) { return full(shape, T(1), requires_grad); }
template <class T>
TensorT<T> TensorT<T>::scalar(T value, bool requires_grad) { return full({}, value, requires_grad); }

template <class T>
TensorT<T> TensorT<T>::from(const std::vector<T>& data, const Shape& shape, bool requires_grad) {
    TT_CHECK(int64_t(data.size()) == tt::numel(shape), "from: ", data.size(), " values for shape ",
             tt::to_string(shape));
    TensorT t = empty(shape);
    std::copy(data.begin(), data.end(), t.data());
    t.impl().requires_grad = requires_grad;
    t.impl().factory_constant = true;
    return t;
}

template <class T>
TensorT<T> TensorT<T>::arange(T start, T stop, T step) {
    TT_CHECK(step != T(0), "arange: step must be nonzero");
    // Counted in double and range-checked first: converting a NaN or an
    // out-of-range value to an integer is undefined.
    const double count = std::ceil((double(stop) - double(start)) / double(step));
    TT_CHECK(count < double(int64_t(1) << 62), "arange: ", start, " to ", stop, " step ", step, " is not a finite range");
    const int64_t n = count > 0 ? int64_t(count) : 0;
    TensorT t = empty({n});
    for (int64_t i = 0; i < n; ++i) t.data()[i] = start + T(i) * step;
    t.impl().factory_constant = true;
    return t;
}

template <class T>
TensorT<T> TensorT<T>::linspace(T start, T stop, int64_t steps) {
    TT_CHECK(steps >= 0, "linspace: steps must be non-negative");
    TensorT t = empty({steps});
    for (int64_t i = 0; i < steps; ++i)
        t.data()[i] = steps == 1 ? start : start + (stop - start) * T(i) / T(steps - 1);
    t.impl().factory_constant = true;
    return t;
}

template <class T>
TensorT<T> TensorT<T>::eye(int64_t n) {
    TensorT t = zeros({n, n});
    for (int64_t i = 0; i < n; ++i) t.data()[i * n + i] = T(1);
    return t;
}

template <class T>
TensorT<T> TensorT<T>::randn(const Shape& shape, bool requires_grad) {
    TensorT t = empty(shape);
    t.normal_();
    t.impl().requires_grad = requires_grad;
    return t;
}

template <class T>
TensorT<T> TensorT<T>::rand(const Shape& shape, bool requires_grad) { return uniform(shape, T(0), T(1), requires_grad); }

template <class T>
TensorT<T> TensorT<T>::uniform(const Shape& shape, T lo, T hi, bool requires_grad) {
    TensorT t = empty(shape);
    t.uniform_(lo, hi);
    t.impl().requires_grad = requires_grad;
    return t;
}

// ---------------------------------------------------------------- metadata & access

template <class T>
int64_t TensorT<T>::size(int64_t d) const {
    return impl().shape[size_t(normalize_dim(d, dim()))];
}

template <class T>
bool TensorT<T>::shares_storage(const TensorT& o) const {
    return defined() && o.defined() && impl().storage == o.impl().storage;
}

template <class T>
T TensorT<T>::item() const {
    TT_CHECK(numel() == 1, "item() needs a one-element tensor, got shape ", tt::to_string(shape()));
    return *data();
}

namespace {
int64_t element_offset(const Shape& shape, const Strides& strides, std::initializer_list<int64_t> index) {
    TT_CHECK(index.size() == shape.size(), "index has ", index.size(), " entries for a ", shape.size(), "-d tensor");
    int64_t off = 0;
    size_t d = 0;
    for (int64_t i : index) {
        if (i < 0) i += shape[d];
        TT_CHECK(i >= 0 && i < shape[d], "index ", i, " out of range for dimension ", d, " of size ", shape[d]);
        off += i * strides[d++];
    }
    return off;
}
}  // namespace

template <class T>
T TensorT<T>::at(std::initializer_list<int64_t> index) const {
    return data()[element_offset(shape(), strides(), index)];
}

template <class T>
void TensorT<T>::set(std::initializer_list<int64_t> index, T value) {
    TT_CHECK(!(requires_grad() && GradMode::enabled()), "set() on a tensor that requires grad");
    data()[element_offset(shape(), strides(), index)] = value;
    storage()->bump_version();
}

template <class T>
std::vector<T> TensorT<T>::to_vector() const {
    TensorT c = contiguous();
    return std::vector<T>(c.data(), c.data() + c.numel());
}

template <class T>
template <class U>
TensorT<U> TensorT<T>::to() const {
    TensorT<U> out = TensorT<U>::empty(shape());
    std::vector<T> v = to_vector();
    for (size_t i = 0; i < v.size(); ++i) out.data()[i] = U(v[i]);
    return out;
}

// ---------------------------------------------------------------- autograd accessors

template <class T>
TensorT<T>& TensorT<T>::requires_grad_(bool on) {
    TT_CHECK(is_leaf(), "requires_grad_ can only be changed on leaf tensors");
    impl().requires_grad = on;
    return *this;
}

template <class T>
TensorT<T> TensorT<T>::grad() const {
    return impl().grad ? TensorT(impl().grad) : TensorT();
}

template <class T>
void TensorT<T>::set_grad(const TensorT& g) {
    TT_CHECK(!g.defined() || g.shape() == shape(), "set_grad: shape mismatch");
    impl().grad = g.defined() ? g.impl_ptr() : nullptr;
}

template <class T>
void TensorT<T>::backward(const TensorT& grad, bool retain_graph) const {
    TensorT g = grad;
    if (!g.defined()) {
        TT_CHECK(numel() == 1, "backward() without a gradient needs a one-element tensor, got shape ",
                 tt::to_string(shape()));
        g = ones(shape());
    }
    tt::backward<T>({*this}, {g}, retain_graph);
}

template <class T>
TensorT<T> TensorT<T>::detach() const {
    TensorT d = make_view(shape(), strides(), offset());
    // Same value, so the same node of a captured graph.
    d.impl().trace_epoch = impl().trace_epoch;
    d.impl().trace_value = impl().trace_value;
    d.impl().factory_constant = impl().factory_constant;
    return d;
}

template <class T>
void TensorT<T>::register_hook(GradHook<T> hook) const {
    TT_CHECK(requires_grad(), "register_hook on a tensor that does not require grad");
    if (impl().grad_fn) impl().grad_fn->hooks.push_back(std::move(hook));
    else impl().hooks.push_back(std::move(hook));
}

// ---------------------------------------------------------------- views

template <class T>
TensorT<T> TensorT<T>::make_view(Shape shape, Strides strides, int64_t offset) const {
    auto v = std::make_shared<TensorImpl<T>>();
    v->storage = impl().storage;
    v->shape = std::move(shape);
    v->strides = std::move(strides);
    v->offset = offset;
    return TensorT(std::move(v));
}

template <class T>
TensorT<T> TensorT<T>::view(const Shape& new_shape) const {
    const Shape target = infer_shape(new_shape, numel());
    Strides st;
    TT_CHECK(view_strides(shape(), strides(), target, st), "view ", tt::to_string(target),
             " is incompatible with the strides of this tensor; use reshape() (copies) instead");
    TensorT out = make_view(target, st, offset());
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.reshape(target); });
    TT_TRACED(T, ({"view", OpCode::View, 0, 0, detail::make_key(target)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.reshape(target); });
    if (any_requires_grad<T>({this})) {
        Shape in_shape = shape();
        set_history<T>(out, "ViewBackward", {this}, [in_shape](const TensorT& g) -> std::vector<TensorT> {
            return {g.reshape(in_shape)};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> TensorT<T>::reshape(const Shape& new_shape) const {
    const Shape target = infer_shape(new_shape, numel());
    Strides st;
    if (view_strides(shape(), strides(), target, st)) return view(target);
    return contiguous().view(target);
}

template <class T>
TensorT<T> TensorT<T>::flatten(int64_t start, int64_t end) const {
    if (dim() == 0) return reshape({1});
    start = normalize_dim(start, dim());
    end = normalize_dim(end, dim());
    TT_CHECK(start <= end, "flatten: start dim after end dim");
    Shape s;
    for (int64_t d = 0; d < start; ++d) s.push_back(shape()[d]);
    int64_t m = 1;
    for (int64_t d = start; d <= end; ++d) m *= shape()[d];
    s.push_back(m);
    for (int64_t d = end + 1; d < dim(); ++d) s.push_back(shape()[d]);
    return reshape(s);
}

template <class T>
TensorT<T> TensorT<T>::transpose(int64_t d0, int64_t d1) const {
    d0 = normalize_dim(d0, dim());
    d1 = normalize_dim(d1, dim());
    Shape s = shape();
    Strides st = strides();
    if (dim() > 0) {
        std::swap(s[d0], s[d1]);
        std::swap(st[d0], st[d1]);
    }
    TensorT out = make_view(s, st, offset());
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.transpose(d0, d1); });
    TT_TRACED(T, ({"transpose", OpCode::View, 0, 0, detail::make_key(d0, d1)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.transpose(d0, d1); });
    if (any_requires_grad<T>({this}))
        set_history<T>(out, "TransposeBackward", {this}, [d0, d1](const TensorT& g) -> std::vector<TensorT> {
            return {g.transpose(d0, d1)};
        }, true);
    return out;
}

template <class T>
TensorT<T> TensorT<T>::permute(const std::vector<int64_t>& dims) const {
    TT_CHECK(int64_t(dims.size()) == dim(), "permute: expected ", dim(), " dims, got ", dims.size());
    Shape s(dims.size());
    Strides st(dims.size());
    std::vector<int64_t> inv(dims.size(), -1);
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t d = normalize_dim(dims[i], dim());
        TT_CHECK(inv[d] < 0, "permute: repeated dim ", d);
        inv[d] = int64_t(i);
        s[i] = shape()[d];
        st[i] = strides()[d];
    }
    TensorT out = make_view(s, st, offset());
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.permute(dims); });
    TT_TRACED(T, ({"permute", OpCode::View, 0, 0, detail::make_key(dims)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.permute(dims); });
    if (any_requires_grad<T>({this}))
        set_history<T>(out, "PermuteBackward", {this}, [inv](const TensorT& g) -> std::vector<TensorT> {
            return {g.permute(inv)};
        }, true);
    return out;
}

template <class T>
TensorT<T> TensorT<T>::expand(const Shape& target_in) const {
    Shape target = target_in;
    TT_CHECK(target.size() >= shape().size(), "expand: target ", tt::to_string(target), " has fewer dims than ",
             tt::to_string(shape()));
    const size_t lead = target.size() - shape().size();
    for (size_t i = 0; i < target.size(); ++i)
        if (target[i] == -1) {
            TT_CHECK(i >= lead, "expand: -1 is not allowed for new leading dims");
            target[i] = shape()[i - lead];
        }
    for (int64_t s : target) TT_CHECK(s >= 0, "expand: negative size in ", tt::to_string(target));
    (void)tt::numel(target);  // throws if the expanded shape has more than 2^63 - 1 elements
    if (target == shape()) return *this;
    TensorT out = make_view(target, broadcast_strides(shape(), strides(), target), offset());
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.expand(target); });
    TT_TRACED(T, ({"expand", OpCode::View, 0, 0, detail::make_key(target)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.expand(target); });
    if (any_requires_grad<T>({this})) {
        Shape in_shape = shape();
        set_history<T>(out, "ExpandBackward", {this}, [in_shape](const TensorT& g) -> std::vector<TensorT> {
            return {sum_to(g, in_shape)};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> TensorT<T>::squeeze(int64_t d) const {
    d = normalize_dim(d, dim());
    if (dim() == 0 || shape()[d] != 1) return *this;
    Shape s = shape();
    Strides st = strides();
    s.erase(s.begin() + d);
    st.erase(st.begin() + d);
    TensorT out = make_view(s, st, offset());
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.squeeze(d); });
    TT_TRACED(T, ({"squeeze", OpCode::View, 0, 0, detail::make_key(d)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.squeeze(d); });
    if (any_requires_grad<T>({this}))
        set_history<T>(out, "SqueezeBackward", {this}, [d](const TensorT& g) -> std::vector<TensorT> {
            return {g.unsqueeze(d)};
        }, true);
    return out;
}

template <class T>
TensorT<T> TensorT<T>::squeeze() const {
    Shape s;
    for (int64_t x : shape())
        if (x != 1) s.push_back(x);
    return s.size() == shape().size() ? *this : reshape(s);
}

template <class T>
TensorT<T> TensorT<T>::unsqueeze(int64_t d) const {
    d = normalize_dim(d, dim() + 1);
    Shape s = shape();
    Strides st = strides();
    const int64_t stride = d < dim() ? st[d] * s[d] : 1;
    s.insert(s.begin() + d, 1);
    st.insert(st.begin() + d, stride);
    TensorT out = make_view(s, st, offset());
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.unsqueeze(d); });
    TT_TRACED(T, ({"unsqueeze", OpCode::View, 0, 0, detail::make_key(d)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.unsqueeze(d); });
    if (any_requires_grad<T>({this}))
        set_history<T>(out, "UnsqueezeBackward", {this}, [d](const TensorT& g) -> std::vector<TensorT> {
            return {g.squeeze(d)};
        }, true);
    return out;
}

// Zeros of `shape` with g written into slice(d, start, end, step).
template <class T>
static TensorT<T> slice_adjoint(const TensorT<T>& g, const Shape& shape, int64_t d, int64_t start, int64_t end,
                                int64_t step) {
    TensorT<T> out = TensorT<T>::zeros(shape);
    {
        detail::RawScope raw;
        out.slice(d, start, end, step).copy_(g);
    }
    out.impl_ptr()->factory_constant = false;
    linear_rule<T>(out, g, [&](const TensorT<T>& x) { return slice_adjoint(x, shape, d, start, end, step); });
    TT_TRACED(T, ({"slice_adjoint", OpCode::Other, 0, 0, detail::make_key(shape, d, start, end, step)}), ({g}), out,
              [=](const auto& in) { return slice_adjoint(in[0], shape, d, start, end, step); });
    if (any_requires_grad<T>({&g}))
        set_history<T>(out, "SliceAdjointBackward", {&g}, [=](const TensorT<T>& gg) -> std::vector<TensorT<T>> {
            return {gg.slice(d, start, end, step)};
        }, true);
    return out;
}

template <class T>
TensorT<T> TensorT<T>::slice(int64_t d, int64_t start, int64_t end, int64_t step) const {
    d = normalize_dim(d, dim());
    TT_CHECK(step > 0, "slice: step must be positive");
    const int64_t n = shape()[d];
    if (start < 0) start += n;
    if (end < 0) end += n;
    start = std::clamp<int64_t>(start, 0, n);
    end = std::clamp<int64_t>(end, start, n);
    Shape s = shape();
    Strides st = strides();
    // Written so that no intermediate overflows for any step, including INT64_MAX.
    s[d] = end == start ? 0 : (end - start - 1) / step + 1;
    // With at most one element the stride is never used; keep it representable.
    if (s[d] > 1) st[d] *= step;
    TensorT out = make_view(s, st, offset() + start * strides()[d]);
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.slice(d, start, end, step); });
    TT_TRACED(T, ({"slice", OpCode::View, 0, 0, detail::make_key(d, start, end, step)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.slice(d, start, end, step); });
    if (any_requires_grad<T>({this})) {
        Shape in_shape = shape();
        set_history<T>(out, "SliceBackward", {this}, [=](const TensorT& g) -> std::vector<TensorT> {
            return {slice_adjoint(g, in_shape, d, start, end, step)};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> TensorT<T>::narrow(int64_t d, int64_t start, int64_t length) const {
    d = normalize_dim(d, dim());
    if (start < 0) start += shape()[d];
    TT_CHECK(start >= 0 && length >= 0 && start <= shape()[d] && length <= shape()[d] - start, "narrow: start ", start,
             ", length ", length, " out of bounds for size ", shape()[d]);
    return slice(d, start, start + length);
}

template <class T>
TensorT<T> TensorT<T>::select(int64_t d, int64_t index) const {
    d = normalize_dim(d, dim());
    const int64_t n = shape()[d];
    if (index < 0) index += n;
    TT_CHECK(index >= 0 && index < n, "select: index ", index, " out of range for size ", n);
    Shape s = shape();
    Strides st = strides();
    const int64_t off = offset() + index * st[d];
    s.erase(s.begin() + d);
    st.erase(st.begin() + d);
    TensorT out = make_view(s, st, off);
    linear_rule<T>(out, *this, [&](const TensorT& x) { return x.select(d, index); });
    TT_TRACED(T, ({"select", OpCode::View, 0, 0, detail::make_key(d, index)}), ({*this}), out, [=](const auto& in) { const TensorT& x = in[0]; return x.select(d, index); });
    if (any_requires_grad<T>({this})) {
        Shape in_shape = shape();
        set_history<T>(out, "SelectBackward", {this}, [=](const TensorT& g) -> std::vector<TensorT> {
            return {slice_adjoint(g.unsqueeze(d), in_shape, d, index, index + 1, int64_t(1))};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> TensorT<T>::contiguous() const {
    return is_contiguous() ? *this : clone();
}

template <class T>
TensorT<T> TensorT<T>::clone() const {
    TensorT out = empty(shape());
    detail::map1<T>(shape(), out.data(), out.strides().data(), data(), strides().data(), [](T x) { return x; });
    linear_rule<T>(out, *this, [](const TensorT& x) { return x.clone(); });
    TT_TRACED(T, ({"clone"}), ({*this}), out, [](const auto& in) { return in[0].clone(); });
    if (any_requires_grad<T>({this}))
        set_history<T>(out, "CloneBackward", {this}, [](const TensorT& g) -> std::vector<TensorT> { return {g}; }, true);
    return out;
}

// ---------------------------------------------------------------- in-place

namespace {
template <class T>
void check_inplace(const TensorT<T>& t, const char* op) {
    TT_CHECK(!(t.requires_grad() && GradMode::enabled()), op,
             " on a tensor that requires grad; wrap it in tt::NoGradGuard");
    TT_CHECK(!(ForwardAD::enabled() && detail::has_tangent(t)), op, " on a tensor with a tangent would leave the tangent stale");
    TT_CHECK(!detail::tracing(), op, " cannot be captured in a graph; use an out-of-place op");
    TT_CHECK(!has_internal_overlap(t.shape(), t.strides()), op,
             " on a tensor whose elements share memory (an expanded view); clone() it first");
}
// Writing a tracked tensor into an untracked one would silently cut the graph.
template <class T>
void check_source(const TensorT<T>& src, const char* op) {
    TT_CHECK(!(src.requires_grad() && GradMode::enabled()), op,
             " from a tensor that requires grad is not recorded by autograd; detach() the source or use NoGradGuard");
    TT_CHECK(!(ForwardAD::enabled() && detail::has_tangent(src)), op, " from a tensor with a tangent would drop the tangent");
}
}  // namespace

template <class T>
TensorT<T>& TensorT<T>::fill_(T value) {
    check_inplace(*this, "fill_");
    detail::map1<T>(shape(), data(), strides().data(), data(), strides().data(), [value](T) { return value; });
    storage()->bump_version();
    return *this;
}

template <class T>
TensorT<T>& TensorT<T>::copy_(const TensorT& src_in) {
    check_inplace(*this, "copy_");
    check_source(src_in, "copy_");
    TensorT src = shares_storage(src_in) ? src_in.detach().clone() : src_in;
    const Strides ss = broadcast_strides(src.shape(), src.strides(), shape());
    detail::map1<T>(shape(), data(), strides().data(), src.data(), ss.data(), [](T x) { return x; });
    storage()->bump_version();
    return *this;
}

template <class T>
TensorT<T>& TensorT<T>::add_(const TensorT& other_in, T alpha) {
    check_inplace(*this, "add_");
    check_source(other_in, "add_");
    TensorT other = shares_storage(other_in) && !other_in.is_same(*this) ? other_in.detach().clone() : other_in;
    const Strides so = broadcast_strides(other.shape(), other.strides(), shape());
    detail::map2<T>(shape(), data(), strides().data(), data(), strides().data(), other.data(), so.data(),
                    [alpha](T a, T b) { return a + alpha * b; });
    storage()->bump_version();
    return *this;
}

template <class T>
TensorT<T>& TensorT<T>::mul_(T value) {
    check_inplace(*this, "mul_");
    detail::map1<T>(shape(), data(), strides().data(), data(), strides().data(), [value](T x) { return x * value; });
    storage()->bump_version();
    return *this;
}

template <class T>
TensorT<T>& TensorT<T>::uniform_(T lo, T hi) {
    check_inplace(*this, "uniform_");
    std::uniform_real_distribution<T> dist(lo, hi);
    auto& gen = generator();
    TensorT c = is_contiguous() ? *this : empty(shape());
    for (int64_t i = 0; i < c.numel(); ++i) c.data()[i] = dist(gen);
    if (!c.is_same(*this)) copy_(c);
    storage()->bump_version();
    return *this;
}

template <class T>
TensorT<T>& TensorT<T>::normal_(T mean, T stddev) {
    check_inplace(*this, "normal_");
    std::normal_distribution<T> dist(mean, stddev);
    auto& gen = generator();
    TensorT c = is_contiguous() ? *this : empty(shape());
    for (int64_t i = 0; i < c.numel(); ++i) c.data()[i] = dist(gen);
    if (!c.is_same(*this)) copy_(c);
    storage()->bump_version();
    return *this;
}

// ---------------------------------------------------------------- math methods

template <class T> TensorT<T> TensorT<T>::sum() const { return tt::sum(*this); }
template <class T> TensorT<T> TensorT<T>::sum(const std::vector<int64_t>& d, bool k) const { return tt::sum(*this, d, k); }
template <class T> TensorT<T> TensorT<T>::mean() const { return tt::mean(*this); }
template <class T> TensorT<T> TensorT<T>::mean(const std::vector<int64_t>& d, bool k) const { return tt::mean(*this, d, k); }
template <class T> TensorT<T> TensorT<T>::max() const { return tt::max(*this); }
template <class T> TensorT<T> TensorT<T>::max(int64_t d, bool k) const { return tt::max(*this, d, k); }
template <class T> TensorT<T> TensorT<T>::argmax(int64_t d, bool k) const { return tt::argmax(*this, d, k); }
template <class T> TensorT<T> TensorT<T>::exp() const { return tt::exp(*this); }
template <class T> TensorT<T> TensorT<T>::log() const { return tt::log(*this); }
template <class T> TensorT<T> TensorT<T>::sqrt() const { return tt::sqrt(*this); }
template <class T> TensorT<T> TensorT<T>::relu() const { return tt::relu(*this); }
template <class T> TensorT<T> TensorT<T>::sigmoid() const { return tt::sigmoid(*this); }
template <class T> TensorT<T> TensorT<T>::tanh() const { return tt::tanh(*this); }
template <class T> TensorT<T> TensorT<T>::pow(T e) const { return tt::pow(*this, e); }
template <class T> TensorT<T> TensorT<T>::abs() const { return tt::abs(*this); }
template <class T> TensorT<T> TensorT<T>::matmul(const TensorT& o) const { return tt::matmul(*this, o); }

// ---------------------------------------------------------------- printing

namespace {

template <class T>
void print_rec(std::ostream& os, const T* data, const Shape& shape, const Strides& strides, size_t d, int width,
               int indent, bool summarize) {
    const int64_t n = shape[d];
    const int64_t edge = 3;
    os << '[';
    for (int64_t i = 0; i < n; ++i) {
        if (summarize && n > 2 * edge && i == edge) {
            os << (d + 1 == shape.size() ? "..., " : "...,\n");
            if (d + 1 != shape.size()) os << std::string(size_t(indent + 1), ' ');
            i = n - edge;
        }
        const T* p = data + i * strides[d];
        if (d + 1 == shape.size()) {
            os << std::setw(width) << *p;
        } else {
            print_rec(os, p, shape, strides, d + 1, width, indent + 1, summarize);
        }
        if (i + 1 < n) {
            if (d + 1 == shape.size()) os << ", ";
            else os << ',' << std::string(shape.size() - d - 1, '\n') << std::string(size_t(indent + 1), ' ');
        }
    }
    os << ']';
}

}  // namespace

template <class T>
std::string TensorT<T>::to_string() const {
    std::ostringstream os;
    os << *this;
    return os.str();
}

template <class T>
std::ostream& operator<<(std::ostream& os, const TensorT<T>& t) {
    if (!t.defined()) return os << "tensor(undefined)";
    std::ostringstream body;
    body << std::fixed << std::setprecision(4);
    const bool summarize = t.numel() > 1000;
    if (t.dim() == 0) {
        body << t.item();
    } else if (t.numel() == 0) {
        body << "[]";
    } else {
        int width = 1;
        for (T v : t.to_vector()) {
            std::ostringstream s;
            s << std::fixed << std::setprecision(4) << v;
            width = std::max(width, int(s.str().size()));
        }
        print_rec(body, t.data(), t.shape(), t.strides(), 0, width, 7, summarize);
    }
    os << "tensor(" << body.str();
    if (summarize || t.dim() > 1) os << ", shape=" << tt::to_string(t.shape());
    if (t.grad_fn()) os << ", grad_fn=<" << t.grad_fn()->name() << '>';
    else if (t.requires_grad()) os << ", requires_grad=true";
    return os << ')';
}

#define TT_INST(T)                                                                                     \
    template struct FunctionNode<T>;                                                                   \
    template class Saved<T>;                                                                           \
    template class TensorT<T>;                                                                         \
    template std::ostream& operator<<(std::ostream&, const TensorT<T>&);                               \
    template void set_history<T>(TensorT<T>&, const char*, std::initializer_list<const TensorT<T>*>,   \
                                 BackwardFn<T>, bool);                                                 \
    template void set_history<T>(TensorT<T>&, const char*, const std::vector<TensorT<T>>&, BackwardFn<T>, bool); \
    template TensorT<T> make_dual<T>(const TensorT<T>&, const TensorT<T>&);                            \
    template TensorT<T> tangent_of<T>(const TensorT<T>&);                                              \
    template void backward<T>(const std::vector<TensorT<T>>&, const std::vector<TensorT<T>>&, bool);   \
    template std::vector<TensorT<T>> grad<T>(const std::vector<TensorT<T>>&, const std::vector<TensorT<T>>&, \
                                             const std::vector<TensorT<T>>&, GradOptions);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

template TensorT<double> TensorT<float>::to<double>() const;
template TensorT<float> TensorT<double>::to<float>() const;
template TensorT<float> TensorT<float>::to<float>() const;
template TensorT<double> TensorT<double>::to<double>() const;

}  // namespace tt
