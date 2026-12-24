#pragma once
// Internal: what an op does besides computing its result and recording its
// backward pass.
//
//  * forward_rule(): in a ForwardAD scope, computes the tangent of the output.
//  * traced(): while a graph is being captured, records the op with a pure
//    function that recomputes it from its inputs.
//
// Both cost one thread-local load when unused.

#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

#include "tinytorch/tensor.h"

namespace tt::detail {

// ---------------------------------------------------------------- scopes

// Suspends autograd recording, tangent propagation and graph capture: for code
// inside an op that uses other ops as raw kernels.
class RawScope {
public:
    RawScope();
    ~RawScope();
    RawScope(const RawScope&) = delete;
    RawScope& operator=(const RawScope&) = delete;

private:
    bool grad_, fwd_;
    int trace_pause_;
};

// Suspends tangent propagation (a tangent is computed from primal values), and
// autograd recording unless the scope asked for differentiable tangents.
class RuleScope {
public:
    RuleScope();
    ~RuleScope();
    RuleScope(const RuleScope&) = delete;
    RuleScope& operator=(const RuleScope&) = delete;

private:
    bool grad_, fwd_;
};

struct EnableGrad {
    bool prev = GradMode::enabled();
    EnableGrad() { GradMode::set_enabled(true); }
    ~EnableGrad() { GradMode::set_enabled(prev); }
};

void set_forward_enabled(bool on);  // only inside a RuleScope
bool tracing();  // a capture is active and not suspended

// True if backward closures must compute with ops instead of fused raw loops,
// because something (autograd, tangents, a trace) observes the computation.
inline bool composing() { return GradMode::enabled() || ForwardAD::enabled() || tracing(); }

// ---------------------------------------------------------------- tangents

template <class T>
bool has_tangent(const TensorT<T>& t) {
    return t.defined() && t.impl_ptr()->tangent && t.impl_ptr()->tangent_scope == ForwardAD::scope_id();
}
template <class T>
bool any_tangent(std::initializer_list<const TensorT<T>*> in) {
    if (!ForwardAD::enabled()) return false;
    for (auto* t : in)
        if (has_tangent(*t)) return true;
    return false;
}
template <class T>
void set_tangent(const TensorT<T>& t, const TensorT<T>& tangent) {
    if (!tangent.defined()) return;
    t.impl_ptr()->tangent = tangent.impl_ptr();
    t.impl_ptr()->tangent_scope = ForwardAD::scope_id();
}
// a + b where an undefined tensor is zero.
template <class T>
TensorT<T> plus(const TensorT<T>& a, const TensorT<T>& b);

// rule() returns the output's tangent (broadcastable to its shape), and is only
// called when an input has one.
template <class T, class F>
void forward_rule(const TensorT<T>& out, std::initializer_list<const TensorT<T>*> in, const F& rule) {
    if (!any_tangent<T>(in)) return;
    RuleScope scope;
    TensorT<T> t = rule();
    if (t.defined() && t.shape() != out.shape()) t = t.expand(out.shape());
    set_tangent(out, t);
}
// For ops that are linear in `a`: the tangent is the same op applied to a's tangent.
template <class T, class F>
void linear_rule(const TensorT<T>& out, const TensorT<T>& a, const F& op) {
    forward_rule<T>(out, {&a}, [&] { return op(tangent_of(a)); });
}

// ---------------------------------------------------------------- capture

// Elementwise operations the compiler can fuse; everything else is replayed.
enum class OpCode {
    Other, View,
    Add, Sub, Mul, Div, Max, Min,            // binary
    Where,                                   // ternary
    AddS, MulS, RsubS, RdivS, PowS, ClampS,  // scalar parameters s0, s1
    Neg, Exp, Log, Sqrt, Abs, Square, Sin, Cos, Relu, LeakyRelu, Gelu, Silu, Sigmoid, Tanh,
    Step,  // derivative of a piecewise linear op: see StepKind in s0
    Sum,   // over the dims listed in key
};

template <class T>
using Replay = std::function<std::vector<TensorT<T>>(const std::vector<TensorT<T>>&)>;

struct OpDesc {
    const char* name;
    OpCode code = OpCode::Other;
    double s0 = 0, s1 = 0;
    // Everything else that determines the result. Two ops with equal
    // descriptors and inputs are interchangeable; "!" marks one that never is.
    std::string key = {};
};

template <class T>
void record_op(OpDesc d, const std::vector<TensorT<T>>& in, const std::vector<TensorT<T>>& out, Replay<T> f);

// f: const std::vector<TensorT<T>>& -> TensorT<T>
template <class T, class F>
void traced(OpDesc d, const std::vector<TensorT<T>>& in, const TensorT<T>& out, F f) {
    record_op<T>(std::move(d), in, {out}, [f](const std::vector<TensorT<T>>& x) -> std::vector<TensorT<T>> { return {f(x)}; });
}

std::string key_of(const std::vector<int64_t>& v);
template <class... A>
std::string make_key(const A&... a) {
    std::string s;
    auto put = [&s](const auto& x) {
        if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::vector<int64_t>>) s += key_of(x);
        else if constexpr (std::is_pointer_v<std::decay_t<decltype(x)>>) s += std::to_string(reinterpret_cast<uintptr_t>(x));
        else s += std::to_string(x);
        s += ';';
    };
    (put(a), ...);
    return s;
}

}  // namespace tt::detail

// Usage inside an op, after computing `out`:
//   TT_TRACED(T, ({"mul", OpCode::Mul}), ({a, b}), out, [](const auto& x) { return mul(x[0], x[1]); });
#define TT_UNPAREN(...) __VA_ARGS__
#define TT_TRACED(T, desc, inputs, out, ...) \
    do {                                     \
        if (::tt::detail::tracing())         \
            ::tt::detail::traced<T>(::tt::detail::OpDesc(TT_UNPAREN desc), std::vector<TensorT<T>> TT_UNPAREN inputs, out, __VA_ARGS__); \
    } while (0)
