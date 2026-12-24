#pragma once
// TensorT<T>: an n-dimensional strided view onto shared Storage, plus the
// reverse-mode autograd machinery (graph nodes, grad mode, backward engine).
//
// A tensor is a cheap handle (one shared_ptr). Copying a handle aliases the
// same tensor; view operations (reshape when possible, transpose, permute,
// expand, narrow, select, squeeze, unsqueeze, ...) create a new handle that
// shares storage and only changes shape/strides/offset.

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "tinytorch/error.h"
#include "tinytorch/shape.h"
#include "tinytorch/storage.h"

namespace tt {

template <class T>
class TensorT;
template <class T>
struct Node;

using Tensor = TensorT<float>;
using TensorD = TensorT<double>;

// ---------------------------------------------------------------- grad mode

class GradMode {
public:
    static bool enabled();
    static void set_enabled(bool on);
};

// Disables graph recording for its lifetime (inference, optimizer updates).
class NoGradGuard {
public:
    NoGradGuard() : prev_(GradMode::enabled()) { GradMode::set_enabled(false); }
    ~NoGradGuard() { GradMode::set_enabled(prev_); }
    NoGradGuard(const NoGradGuard&) = delete;
    NoGradGuard& operator=(const NoGradGuard&) = delete;

private:
    bool prev_;
};

// ---------------------------------------------------------------- forward mode

// While alive on this thread, tensors made by make_dual carry a tangent and every
// built-in op propagates it (native forward-mode differentiation, no graph).
// Tangents die with the scope. Scopes do not nest: two live perturbations need
// separate tags, and refusing is better than mixing them up.
//
// `differentiable` records the tangent computation when grad mode is on, so
// tangents can themselves be backpropagated (reverse over forward).
class ForwardAD {
public:
    explicit ForwardAD(bool differentiable = false);
    ~ForwardAD();
    ForwardAD(const ForwardAD&) = delete;
    ForwardAD& operator=(const ForwardAD&) = delete;

    static bool enabled();         // a scope is alive and not paused by a tangent rule
    static uint64_t scope_id();    // 0 outside any scope
};

// ---------------------------------------------------------------- impl

// Called with a gradient on its way to a tensor; a defined return value replaces it.
template <class T>
using GradHook = std::function<TensorT<T>(const TensorT<T>&)>;

template <class T>
struct TensorImpl {
    std::shared_ptr<Storage> storage;
    Shape shape;
    Strides strides;
    int64_t offset = 0;  // in elements
    bool requires_grad = false;
    std::shared_ptr<TensorImpl> grad;     // accumulated gradient (leaves)
    std::shared_ptr<Node<T>> grad_fn;     // creator (non-leaves)
    std::vector<GradHook<T>> hooks;       // leaves only; other tensors keep them on grad_fn
    std::shared_ptr<TensorImpl> tangent;  // forward mode; valid while scope tangent_scope is alive
    uint64_t tangent_scope = 0;
    uint64_t trace_epoch = 0, trace_value = 0;  // graph capture: which value of which trace this is
    bool factory_constant = false;              // made by zeros/ones/full/...: a constant to a trace

    T* data() const { return reinterpret_cast<T*>(storage->data()) + offset; }
};

// ---------------------------------------------------------------- autograd graph

template <class T>
struct Edge {
    std::shared_ptr<Node<T>> fn;            // gradient flows to this node, or
    std::shared_ptr<TensorImpl<T>> leaf;    // is accumulated into this leaf's .grad
    Shape shape;                            // expected gradient shape
    bool active() const { return fn || leaf; }
};

template <class T>
struct Node {
    virtual ~Node();
    // Gradients w.r.t. each input (one per edge, undefined = zero / not needed).
    virtual std::vector<TensorT<T>> apply(const TensorT<T>& grad_output) = 0;
    // Drops saved tensors after backward (unless retain_graph).
    virtual void release() {}
    virtual const char* name() const = 0;

    std::vector<Edge<T>> next;
    std::vector<GradHook<T>> hooks;  // run on the gradient of this node's output
    // True if apply() is itself built from recorded operations when grad mode is
    // on, so its result can be differentiated again (create_graph).
    bool twice_differentiable = false;
};

// Freeing a long chain of nodes through nested shared_ptr destructors would
// recurse once per node and overflow the stack on deep graphs (an RNN unrolled
// for 10^5 steps). Instead, the outermost destructor drains a work list: inner
// destructors hand over the children they would have destroyed recursively.
template <class T>
Node<T>::~Node() {
    thread_local std::vector<std::shared_ptr<Node<T>>>* active = nullptr;
    auto hand_over = [this](std::vector<std::shared_ptr<Node<T>>>& work) {
        for (auto& e : next)
            if (e.fn && e.fn.use_count() == 1) work.push_back(std::move(e.fn));
    };
    if (active) {
        hand_over(*active);
        return;
    }
    std::vector<std::shared_ptr<Node<T>>> work;
    active = &work;
    hand_over(work);
    while (!work.empty()) {
        std::shared_ptr<Node<T>> n = std::move(work.back());
        work.pop_back();
        n.reset();  // its destructor appends to `work` instead of recursing
    }
    active = nullptr;
}

template <class T>
using BackwardFn = std::function<std::vector<TensorT<T>>(const TensorT<T>&)>;

template <class T>
struct FunctionNode final : Node<T> {
    FunctionNode(const char* n, BackwardFn<T> f) : name_(n), fn(std::move(f)) {}
    std::vector<TensorT<T>> apply(const TensorT<T>& g) override;
    void release() override { fn = nullptr; }
    const char* name() const override { return name_; }

    const char* name_;
    BackwardFn<T> fn;
};

// A tensor saved for backward, with the storage version at save time.
template <class T>
class Saved {
public:
    Saved() = default;
    explicit Saved(const TensorT<T>& t);
    TensorT<T> get() const;  // throws if modified in place since saving

private:
    std::shared_ptr<TensorImpl<T>> impl_;
    uint64_t version_ = 0;
};

// ---------------------------------------------------------------- tensor

template <class T>
class TensorT {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "TinyTorch tensors hold float or double");

public:
    using value_type = T;

    TensorT() = default;  // undefined tensor
    explicit TensorT(std::shared_ptr<TensorImpl<T>> impl) : impl_(std::move(impl)) {}

    // ---- factories
    static TensorT empty(const Shape& shape, bool requires_grad = false);
    static TensorT zeros(const Shape& shape, bool requires_grad = false);
    static TensorT ones(const Shape& shape, bool requires_grad = false);
    static TensorT full(const Shape& shape, T value, bool requires_grad = false);
    static TensorT scalar(T value, bool requires_grad = false);
    static TensorT from(const std::vector<T>& data, const Shape& shape, bool requires_grad = false);
    static TensorT arange(T start, T stop, T step = T(1));
    static TensorT linspace(T start, T stop, int64_t steps);
    static TensorT eye(int64_t n);
    static TensorT randn(const Shape& shape, bool requires_grad = false);              // N(0, 1)
    static TensorT rand(const Shape& shape, bool requires_grad = false);               // U[0, 1)
    static TensorT uniform(const Shape& shape, T lo, T hi, bool requires_grad = false);
    static TensorT zeros_like(const TensorT& t) { return zeros(t.shape()); }
    static TensorT ones_like(const TensorT& t) { return ones(t.shape()); }

    // ---- metadata
    bool defined() const { return static_cast<bool>(impl_); }
    const Shape& shape() const { return impl().shape; }
    const Strides& strides() const { return impl().strides; }
    int64_t offset() const { return impl().offset; }
    int64_t dim() const { return static_cast<int64_t>(impl().shape.size()); }
    int64_t size(int64_t d) const;
    int64_t numel() const { return tt::numel(impl().shape); }
    bool is_contiguous() const { return tt::is_contiguous(impl().shape, impl().strides); }
    bool is_same(const TensorT& o) const { return impl_ == o.impl_; }
    bool shares_storage(const TensorT& o) const;
    const std::shared_ptr<Storage>& storage() const { return impl().storage; }
    const std::shared_ptr<TensorImpl<T>>& impl_ptr() const { return impl_; }

    // ---- element access
    T* data() const { return impl().data(); }  // pointer to element [0, 0, ...]
    T item() const;
    T at(std::initializer_list<int64_t> index) const;
    void set(std::initializer_list<int64_t> index, T value);
    std::vector<T> to_vector() const;  // row-major copy
    template <class U>
    TensorT<U> to() const;             // dtype conversion (no autograd)

    // ---- autograd
    bool requires_grad() const { return impl().requires_grad; }
    TensorT& requires_grad_(bool on = true);
    bool is_leaf() const { return !impl().grad_fn; }
    TensorT grad() const;
    void set_grad(const TensorT& g);
    void zero_grad() { impl().grad.reset(); }
    const std::shared_ptr<Node<T>>& grad_fn() const { return impl().grad_fn; }
    // Backpropagates from this tensor. `grad` defaults to 1 for one-element tensors.
    void backward(const TensorT& grad = TensorT(), bool retain_graph = false) const;
    TensorT detach() const;  // shares storage, no history
    // Observes (or, by returning a defined tensor, replaces) the gradient that
    // reaches this tensor during backward, after all paths have been summed.
    void register_hook(GradHook<T> hook) const;

    // ---- views (no copy)
    TensorT view(const Shape& shape) const;     // throws if strides forbid a view
    TensorT reshape(const Shape& shape) const;  // view when possible, else copy
    TensorT flatten(int64_t start = 0, int64_t end = -1) const;
    TensorT transpose(int64_t d0, int64_t d1) const;
    TensorT t() const { return transpose(0, 1); }
    TensorT mT() const { return transpose(-2, -1); }
    TensorT permute(const std::vector<int64_t>& dims) const;
    TensorT expand(const Shape& shape) const;
    TensorT squeeze(int64_t d) const;
    TensorT squeeze() const;
    TensorT unsqueeze(int64_t d) const;
    TensorT narrow(int64_t d, int64_t start, int64_t length) const;
    TensorT slice(int64_t d, int64_t start, int64_t end, int64_t step = 1) const;
    TensorT select(int64_t d, int64_t index) const;
    TensorT operator[](int64_t index) const { return select(0, index); }
    TensorT contiguous() const;
    TensorT clone() const;

    // ---- in-place (not recorded by autograd; refused on tensors that require
    //      grad while grad mode is on)
    TensorT& fill_(T value);
    TensorT& zero_() { return fill_(T(0)); }
    TensorT& copy_(const TensorT& src);  // src broadcasts to this shape
    TensorT& add_(const TensorT& other, T alpha = T(1));
    TensorT& mul_(T value);
    TensorT& uniform_(T lo, T hi);
    TensorT& normal_(T mean = T(0), T stddev = T(1));

    // ---- math (methods forward to the free functions in ops.h)
    TensorT sum() const;
    TensorT sum(const std::vector<int64_t>& dims, bool keepdim = false) const;
    TensorT mean() const;
    TensorT mean(const std::vector<int64_t>& dims, bool keepdim = false) const;
    TensorT max() const;
    TensorT max(int64_t dim, bool keepdim = false) const;
    TensorT argmax(int64_t dim, bool keepdim = false) const;  // indices stored as T
    TensorT exp() const;
    TensorT log() const;
    TensorT sqrt() const;
    TensorT relu() const;
    TensorT sigmoid() const;
    TensorT tanh() const;
    TensorT pow(T exponent) const;
    TensorT abs() const;
    TensorT matmul(const TensorT& other) const;

    std::string to_string() const;

private:
    TensorImpl<T>& impl() const {
        TT_CHECK(impl_, "operation on an undefined tensor");
        return *impl_;
    }
    TensorT make_view(Shape shape, Strides strides, int64_t offset) const;

    std::shared_ptr<TensorImpl<T>> impl_;
};

template <class T>
std::ostream& operator<<(std::ostream& os, const TensorT<T>& t);

// An alias of `primal` (with its autograd history) that carries `tangent`.
template <class T>
TensorT<T> make_dual(const TensorT<T>& primal, const TensorT<T>& tangent);
// Tangent of t in the current ForwardAD scope; undefined means zero.
template <class T>
TensorT<T> tangent_of(const TensorT<T>& t);

// ---------------------------------------------------------------- recording helpers

// True if grad mode is on and any input requires grad.
template <class T>
bool any_requires_grad(std::initializer_list<const TensorT<T>*> inputs) {
    if (!GradMode::enabled()) return false;
    for (auto* t : inputs)
        if (t->defined() && t->requires_grad()) return true;
    return false;
}

// Makes `fn` the grad_fn of `out`, with one edge per input (in order). This is
// also the extension point for custom operations. Pass twice_differentiable =
// true only if `fn` uses nothing but recorded ops while grad mode is on;
// otherwise create_graph refuses the node instead of returning a wrong answer.
template <class T>
void set_history(TensorT<T>& out, const char* name, std::initializer_list<const TensorT<T>*> inputs,
                 BackwardFn<T> fn, bool twice_differentiable = false);
template <class T>
void set_history(TensorT<T>& out, const char* name, const std::vector<TensorT<T>>& inputs,
                 BackwardFn<T> fn, bool twice_differentiable = false);

// Runs backward from several roots at once.
template <class T>
void backward(const std::vector<TensorT<T>>& roots, const std::vector<TensorT<T>>& grads,
              bool retain_graph = false);

struct GradOptions {
    bool create_graph = false;  // record the backward pass so the result can be differentiated
    bool retain_graph = false;  // implied by create_graph
    bool allow_unused = false;  // undefined result for unreachable inputs instead of an error
};
// d(sum of outputs * grad_outputs) / d(inputs). Touches no .grad field and runs
// only the part of the graph between outputs and inputs, which may be any
// tensors in the graph. grad_outputs may be empty for one-element outputs.
template <class T>
std::vector<TensorT<T>> grad(const std::vector<TensorT<T>>& outputs, const std::vector<TensorT<T>>& inputs,
                             const std::vector<TensorT<T>>& grad_outputs = {}, GradOptions opt = {});

// While alive on this thread, backward throws at the first node that produces a
// NaN or Inf gradient and names it.
class AnomalyGuard {
public:
    AnomalyGuard();
    ~AnomalyGuard();
    AnomalyGuard(const AnomalyGuard&) = delete;
    AnomalyGuard& operator=(const AnomalyGuard&) = delete;

private:
    bool prev_;
};

}  // namespace tt
