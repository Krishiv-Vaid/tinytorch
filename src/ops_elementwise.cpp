// Elementwise ops: broadcasting binary ops, tensor-scalar ops and unary math.
// Backward passes are fused into one strided loop each where possible.

#include <cmath>

#include "instantiate.h"
#include "ops_common.h"

namespace tt {

using detail::binary_map;
using detail::Grads;
using detail::ternary_map;
using detail::unary_map;
using detail::composing;
using detail::forward_rule;
using detail::linear_rule;
using detail::OpCode;
using detail::plus;

// ---------------------------------------------------------------- binary

template <class T>
TensorT<T> add(const TensorT<T>& a, const TensorT<T>& b) {
    TensorT<T> out = binary_map(a, b, [](T x, T y) { return x + y; });
    forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> da = tangent_of(a), db = tangent_of(b);
        return plus(da, db);
    });
    TT_TRACED(T, ({"add", OpCode::Add}), ({a, b}), out, [](const auto& x) { return add(x[0], x[1]); });
    if (any_requires_grad<T>({&a, &b})) {
        Shape sa = a.shape(), sb = b.shape();
        set_history<T>(out, "AddBackward", {&a, &b}, [sa, sb](const TensorT<T>& g) -> Grads<T> {
            return {sum_to(g, sa), sum_to(g, sb)};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> sub(const TensorT<T>& a, const TensorT<T>& b) {
    TensorT<T> out = binary_map(a, b, [](T x, T y) { return x - y; });
    forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> da = tangent_of(a), db = tangent_of(b);
        return db.defined() ? (da.defined() ? sub(da, db) : neg(db)) : da;
    });
    TT_TRACED(T, ({"sub", OpCode::Sub}), ({a, b}), out, [](const auto& x) { return sub(x[0], x[1]); });
    if (any_requires_grad<T>({&a, &b})) {
        Shape sa = a.shape(), sb = b.shape();
        const bool rb = b.requires_grad();
        set_history<T>(out, "SubBackward", {&a, &b}, [sa, sb, rb](const TensorT<T>& g) -> Grads<T> {
            return {sum_to(g, sa), rb ? sum_to(neg(g), sb) : TensorT<T>()};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> mul(const TensorT<T>& a, const TensorT<T>& b) {
    TensorT<T> out = binary_map(a, b, [](T x, T y) { return x * y; });
    forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> da = tangent_of(a), db = tangent_of(b);
        return plus(da.defined() ? mul(da, b) : da, db.defined() ? mul(a, db) : db);
    });
    TT_TRACED(T, ({"mul", OpCode::Mul}), ({a, b}), out, [](const auto& x) { return mul(x[0], x[1]); });
    if (any_requires_grad<T>({&a, &b})) {
        const bool ra = a.requires_grad(), rb = b.requires_grad();
        // Save only what each gradient needs.
        Saved<T> sa(rb ? a : TensorT<T>()), sb(ra ? b : TensorT<T>());
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, "MulBackward", {&a, &b}, [=](const TensorT<T>& g) -> Grads<T> {
            return {ra ? sum_to(mul(g, sb.get()), sha) : TensorT<T>(),
                    rb ? sum_to(mul(g, sa.get()), shb) : TensorT<T>()};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> div(const TensorT<T>& a, const TensorT<T>& b) {
    TensorT<T> out = binary_map(a, b, [](T x, T y) { return x / y; });
    forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> da = tangent_of(a), db = tangent_of(b);
        // d(a/b) = (da - (a/b) db) / b
        const TensorT<T> n = db.defined() ? neg(mul(div(a, b), db)) : db;
        return div(plus(da, n), b);
    });
    TT_TRACED(T, ({"div", OpCode::Div}), ({a, b}), out, [](const auto& x) { return div(x[0], x[1]); });
    if (any_requires_grad<T>({&a, &b})) {
        const bool ra = a.requires_grad(), rb = b.requires_grad();
        Saved<T> sa(rb ? a : TensorT<T>()), sb(b);
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, "DivBackward", {&a, &b}, [=](const TensorT<T>& g) -> Grads<T> {
            const TensorT<T> bv = sb.get();
            TensorT<T> ga, gb;
            if (ra) ga = sum_to(div(g, bv), sha);
            if (rb && composing()) gb = sum_to(neg(mul(g, div(sa.get(), square(bv)))), shb);
            else if (rb) gb = sum_to(ternary_map(g, sa.get(), bv, [](T gg, T x, T y) { return -gg * x / (y * y); }), shb);
            return {ga, gb};
        }, true);
    }
    return out;
}

// Share of the derivative that goes to `a`: 1 where a wins, 1/2 at a tie, else 0.
template <class T>
static TensorT<T> side_mask(const TensorT<T>& a, const TensorT<T>& b, bool is_max) {
    TensorT<T> m = binary_map(a, b, [is_max](T p, T q) { return p == q ? T(0.5) : ((is_max ? p > q : p < q) ? T(1) : T(0)); });
    TT_TRACED(T, ({"side_mask", OpCode::Other, 0, 0, is_max ? "max" : "min"}), ({a, b}), m,
              [is_max](const auto& x) { return side_mask(x[0], x[1], is_max); });
    return m;
}

// Ties split the gradient evenly between both inputs. A NaN in either input gives
// NaN whichever side it is on, as in PyTorch and IEEE 754 maximum.
template <class T>
static TensorT<T> extremum(const TensorT<T>& a, const TensorT<T>& b, bool is_max) {
    TensorT<T> out = is_max ? binary_map(a, b, [](T x, T y) { return x >= y || x != x ? x : y; })
                            : binary_map(a, b, [](T x, T y) { return x <= y || x != x ? x : y; });
    forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> share = side_mask(a, b, is_max), da = tangent_of(a), db = tangent_of(b);
        return plus(da.defined() ? mul(da, share) : da, db.defined() ? mul(db, rsub_scalar(share, T(1))) : db);
    });
    TT_TRACED(T, ({is_max ? "maximum" : "minimum", is_max ? OpCode::Max : OpCode::Min}), ({a, b}), out,
              [is_max](const auto& x) { return extremum(x[0], x[1], is_max); });
    if (any_requires_grad<T>({&a, &b})) {
        Saved<T> sa(a), sb(b);
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, is_max ? "MaximumBackward" : "MinimumBackward", {&a, &b},
                       [=](const TensorT<T>& g) -> Grads<T> {
                           const TensorT<T> x = sa.get(), y = sb.get();
                           auto share = [is_max](T gg, T p, T q) {
                               if (p == q) return gg * T(0.5);
                               return (is_max ? p > q : p < q) ? gg : T(0);
                           };
                           if (composing()) {  // linear in g with a locally constant mask
                               return {sum_to(mul(g, side_mask(x, y, is_max)), sha), sum_to(mul(g, side_mask(y, x, is_max)), shb)};
                           }
                           return {sum_to(ternary_map(g, x, y, share), sha), sum_to(ternary_map(g, y, x, share), shb)};
                       }, true);
    }
    return out;
}

template <class T>
TensorT<T> maximum(const TensorT<T>& a, const TensorT<T>& b) { return extremum(a, b, true); }
template <class T>
TensorT<T> minimum(const TensorT<T>& a, const TensorT<T>& b) { return extremum(a, b, false); }

template <class T>
TensorT<T> where(const TensorT<T>& cond, const TensorT<T>& a, const TensorT<T>& b) {
    TensorT<T> out = ternary_map(cond, a, b, [](T c, T x, T y) { return c != T(0) ? x : y; });
    forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> zero = TensorT<T>::scalar(T(0)), da = tangent_of(a), db = tangent_of(b);
        return where(cond, da.defined() ? da : zero, db.defined() ? db : zero);
    });
    TT_TRACED(T, ({"where", OpCode::Where}), ({cond, a, b}), out, [](const auto& x) { return where(x[0], x[1], x[2]); });
    if (any_requires_grad<T>({&a, &b})) {
        Saved<T> sc(cond);
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, "WhereBackward", {&a, &b}, [=](const TensorT<T>& g) -> Grads<T> {
            const TensorT<T> c = sc.get();
            if (composing()) {
                const TensorT<T> zero = TensorT<T>::scalar(T(0));
                return {sum_to(where(c, g, zero), sha), sum_to(where(c, zero, g), shb)};
            }
            return {sum_to(binary_map(g, c, [](T gg, T cc) { return cc != T(0) ? gg : T(0); }), sha),
                    sum_to(binary_map(g, c, [](T gg, T cc) { return cc != T(0) ? T(0) : gg; }), shb)};
        }, true);
    }
    return out;
}

// ---------------------------------------------------------------- unary helpers

namespace {

// f elementwise; float tensors use the vectorised kernel when there is one.
template <class T, class F>
TensorT<T> forward_map(const TensorT<T>& a, const F& f, [[maybe_unused]] vec::Unary kernel) {
    if constexpr (std::is_same_v<T, float>)
        if (kernel) return detail::unary_map_vec(a, kernel);
    return unary_map(a, f);
}

// Tag: the derivative is piecewise constant, so its own derivative is 0.
struct LocallyConstant {};

using detail::OpDesc;

// A piecewise constant derivative as a tensor. It has no derivative of its own.
template <class T, class D>
TensorT<T> step(const TensorT<T>& x, D d, const OpDesc& op) {
    TensorT<T> m = unary_map(x, d);
    // key: which op this is the derivative of.
    TT_TRACED(T, ({"step", OpCode::Step, op.s0, op.s1, op.name}), ({x}), m, [d, op](const auto& in) { return step(in[0], d, op); });
    return m;
}

// Unary op whose derivative is a function of the input: dx = g * d(x). `dt` is
// the same derivative written with recorded ops, used under create_graph.
template <class T, class F, class D, class DT>
TensorT<T> unary_in(const TensorT<T>& a, const char* name, const OpDesc& op, F f, D d, DT dt, vec::Unary vf = nullptr,
                    vec::UnaryGrad vd = nullptr) {
    TensorT<T> out = forward_map(a, f, vf);
    // The derivative as a tensor, from ops that can themselves be observed.
    auto derivative = [d, dt, op](const TensorT<T>& x) {
        (void)d, (void)dt;
        if constexpr (std::is_same_v<DT, LocallyConstant>) return step(x, d, op);
        else return dt(x);
    };
    forward_rule<T>(out, {&a}, [&] { return mul(tangent_of(a), derivative(a)); });
    TT_TRACED(T, (op), ({a}), out, [=](const auto& x) { return unary_in(x[0], name, op, f, d, dt, vf, vd); });
    if (any_requires_grad<T>({&a})) {
        Saved<T> sa(a);
        set_history<T>(out, name, {&a}, [sa, d, derivative, vd](const TensorT<T>& g) -> Grads<T> {
            (void)vd;  // unused in some instantiations (if constexpr)
            if (composing()) return {mul(g, derivative(sa.get()))};
            if constexpr (std::is_same_v<T, float>)
                if (vd) return {detail::grad_map_vec(g, sa.get(), vd)};
            return {binary_map(g, sa.get(), [d](T gg, T x) { return gg * d(x); })};
        }, true);
    }
    return out;
}

// Unary op whose derivative is a function of the output: dx = g * d(y).
template <class T, class F, class D, class DT>
TensorT<T> unary_out(const TensorT<T>& a, const char* name, const OpDesc& op, F f, D d, DT dt, vec::Unary vf = nullptr) {
    TensorT<T> out = forward_map(a, f, vf);
    TT_TRACED(T, (op), ({a}), out, [=](const auto& x) { return unary_out(x[0], name, op, f, d, dt, vf); });
    if (any_requires_grad<T>({&a})) {
        const detail::SavedOutput<T> so(out);
        set_history<T>(out, name, {&a}, [so, d, dt](const TensorT<T>& g) -> Grads<T> {
            if (composing()) return {mul(g, dt(so.get()))};
            return {binary_map(g, so.get(), [d](T gg, T y) { return gg * d(y); })};
        }, true);
        forward_rule<T>(out, {&a}, [&] { return mul(tangent_of(a), dt(out)); });
        so.attach(out);
    } else {
        forward_rule<T>(out, {&a}, [&] { return mul(tangent_of(a), dt(out)); });
    }
    return out;
}

// Unary op with a constant derivative: dx = g * c.
template <class T, class F>
TensorT<T> unary_linear(const TensorT<T>& a, const char* name, const OpDesc& op, F f, T c) {
    TensorT<T> out = unary_map(a, f);
    linear_rule<T>(out, a, [c](const TensorT<T>& t) { return c == T(1) ? t : mul_scalar(t, c); });
    TT_TRACED(T, (op), ({a}), out, [=](const auto& x) { return unary_linear(x[0], name, op, f, c); });
    if (any_requires_grad<T>({&a}))
        set_history<T>(out, name, {&a}, [c](const TensorT<T>& g) -> Grads<T> {
            if (c == T(1)) return {g};
            return {mul_scalar(g, c)};
        }, true);
    return out;
}

}  // namespace

// ---------------------------------------------------------------- tensor-scalar

template <class T>
TensorT<T> add_scalar(const TensorT<T>& a, T s) {
    return unary_linear(a, "AddScalarBackward", {"add_scalar", OpCode::AddS, double(s)}, [s](T x) { return x + s; }, T(1));
}
template <class T>
TensorT<T> mul_scalar(const TensorT<T>& a, T s) {
    return unary_linear(a, "MulScalarBackward", {"mul_scalar", OpCode::MulS, double(s)}, [s](T x) { return x * s; }, s);
}
template <class T>
TensorT<T> rsub_scalar(const TensorT<T>& a, T s) {
    return unary_linear(a, "RsubScalarBackward", {"rsub_scalar", OpCode::RsubS, double(s)}, [s](T x) { return s - x; }, T(-1));
}
template <class T>
TensorT<T> rdiv_scalar(const TensorT<T>& a, T s) {
    return unary_in(a, "RdivScalarBackward", {"rdiv_scalar", OpCode::RdivS, double(s)}, [s](T x) { return s / x; }, [s](T x) { return -s / (x * x); },
                    [s](const TensorT<T>& x) { return rdiv_scalar(square(x), -s); });
}
template <class T>
TensorT<T> pow(const TensorT<T>& a, T e) {
    if (e == T(2)) return square(a);
    if (e == T(0))  // d/dx x^0 is 0 everywhere, including x = 0 where e * x^(e-1) is 0 * inf
        return unary_linear(a, "PowBackward", {"pow", OpCode::PowS, double(e)}, [](T) { return T(1); }, T(0));
    return unary_in(a, "PowBackward", {"pow", OpCode::PowS, double(e)}, [e](T x) { return std::pow(x, e); },
                    [e](T x) { return e * std::pow(x, e - T(1)); },
                    [e](const TensorT<T>& x) { return mul_scalar(pow(x, e - T(1)), e); });
}

// ---------------------------------------------------------------- unary math

template <class T>
TensorT<T> neg(const TensorT<T>& a) {
    return unary_linear(a, "NegBackward", {"neg", OpCode::Neg}, [](T x) { return -x; }, T(-1));
}
template <class T>
TensorT<T> exp(const TensorT<T>& a) {
    return unary_out(a, "ExpBackward", {"exp", OpCode::Exp}, [](T x) { return std::exp(x); }, [](T y) { return y; },
                     [](const TensorT<T>& y) { return y; }, vec::kernels().exp);
}
template <class T>
TensorT<T> log(const TensorT<T>& a) {
    return unary_in(a, "LogBackward", {"log", OpCode::Log}, [](T x) { return std::log(x); }, [](T x) { return T(1) / x; },
                    [](const TensorT<T>& x) { return rdiv_scalar(x, T(1)); });
}
template <class T>
TensorT<T> sqrt(const TensorT<T>& a) {
    return unary_out(a, "SqrtBackward", {"sqrt", OpCode::Sqrt}, [](T x) { return std::sqrt(x); }, [](T y) { return T(0.5) / y; },
                     [](const TensorT<T>& y) { return rdiv_scalar(y, T(0.5)); });
}
template <class T>
TensorT<T> abs(const TensorT<T>& a) {
    return unary_in(a, "AbsBackward", {"abs", OpCode::Abs}, [](T x) { return std::abs(x); },
                    [](T x) { return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0)); }, LocallyConstant{});
}
template <class T>
TensorT<T> square(const TensorT<T>& a) {
    return unary_in(a, "SquareBackward", {"square", OpCode::Square}, [](T x) { return x * x; }, [](T x) { return T(2) * x; },
                    [](const TensorT<T>& x) { return mul_scalar(x, T(2)); });
}
template <class T>
TensorT<T> sin(const TensorT<T>& a) {
    return unary_in(a, "SinBackward", {"sin", OpCode::Sin}, [](T x) { return std::sin(x); }, [](T x) { return std::cos(x); },
                    [](const TensorT<T>& x) { return cos(x); });
}
template <class T>
TensorT<T> cos(const TensorT<T>& a) {
    return unary_in(a, "CosBackward", {"cos", OpCode::Cos}, [](T x) { return std::cos(x); }, [](T x) { return -std::sin(x); },
                    [](const TensorT<T>& x) { return neg(sin(x)); });
}
template <class T>
TensorT<T> relu(const TensorT<T>& a) {
    return unary_in(a, "ReluBackward", {"relu", OpCode::Relu}, [](T x) { return x > T(0) ? x : T(0); },
                    [](T x) { return x > T(0) ? T(1) : T(0); }, LocallyConstant{});
}
template <class T>
TensorT<T> leaky_relu(const TensorT<T>& a, T slope) {
    return unary_in(a, "LeakyReluBackward", {"leaky_relu", OpCode::LeakyRelu, double(slope)}, [slope](T x) { return x > T(0) ? x : slope * x; },
                    [slope](T x) { return x > T(0) ? T(1) : slope; }, LocallyConstant{});
}
namespace {
// tanh(u) = 1 - 2 / (exp(2u) + 1): accurate to an ulp of 1 (absolute, not
// relative: it cancels near u = 0), saturates correctly for large |u|, and
// std::exp is several times cheaper than std::tanh. GELU only uses 1 + tanh,
// where absolute accuracy is what counts.
template <class T>
inline T tanh_via_exp(T u) {
    return T(1) - T(2) / (std::exp(T(2) * u) + T(1));
}
}  // namespace

template <class T>
TensorT<T> gelu(const TensorT<T>& a) {
    constexpr T k = T(0.7978845608028654);  // sqrt(2 / pi)
    constexpr T c = T(0.044715);
    return unary_in(
        a, "GeluBackward", {"gelu", OpCode::Gelu},
        [](T x) { return T(0.5) * x * (T(1) + tanh_via_exp(k * (x + c * x * x * x))); },
        [](T x) {
            // Saturated: the derivative is exactly 0 or 1, and du would overflow.
            if (x > T(20)) return T(1);
            if (x < T(-20)) return T(0);
            const T th = tanh_via_exp(k * (x + c * x * x * x));
            const T du = k * (T(1) + T(3) * c * x * x);
            return T(0.5) * (T(1) + th) + T(0.5) * x * (T(1) - th * th) * du;
        },
        [](const TensorT<T>& x_in) {
            // Beyond |x| = 20 every derivative equals its limit in float and double;
            // clamping keeps x^2 finite there (0 * inf would be NaN).
            const TensorT<T> x = clamp(x_in, T(-20), T(20));
            const TensorT<T> x2 = square(x), th = tanh(mul_scalar(mul(x, add_scalar(mul_scalar(x2, c), T(1))), k));
            const TensorT<T> du = mul_scalar(add_scalar(mul_scalar(x2, T(3) * c), T(1)), k);
            return mul_scalar(add(add_scalar(th, T(1)), mul(mul(x, rsub_scalar(square(th), T(1))), du)), T(0.5));
        },
        vec::kernels().gelu, vec::kernels().gelu_grad);
}
template <class T>
TensorT<T> silu(const TensorT<T>& a) {
    return unary_in(a, "SiluBackward", {"silu", OpCode::Silu}, [](T x) { return x / (T(1) + std::exp(-x)); },
                    [](T x) {
                        const T s = T(1) / (T(1) + std::exp(-x));
                        return s * (T(1) + x * (T(1) - s));
                    },
                    [](const TensorT<T>& x) {
                        const TensorT<T> s = sigmoid(x);
                        return mul(s, add_scalar(mul(x, rsub_scalar(s, T(1))), T(1)));
                    },
                    vec::kernels().silu, vec::kernels().silu_grad);
}
template <class T>
TensorT<T> sigmoid(const TensorT<T>& a) {
    return unary_out(a, "SigmoidBackward", {"sigmoid", OpCode::Sigmoid},
                     [](T x) {
                         // Stable for large |x|: never evaluates exp of a large positive number.
                         if (x >= T(0)) return T(1) / (T(1) + std::exp(-x));
                         const T e = std::exp(x);
                         return e / (T(1) + e);
                     },
                     [](T y) { return y * (T(1) - y); },
                     [](const TensorT<T>& y) { return mul(y, rsub_scalar(y, T(1))); }, vec::kernels().sigmoid);
}
template <class T>
TensorT<T> tanh(const TensorT<T>& a) {
    return unary_out(a, "TanhBackward", {"tanh", OpCode::Tanh}, [](T x) { return std::tanh(x); }, [](T y) { return T(1) - y * y; },
                     [](const TensorT<T>& y) { return rsub_scalar(square(y), T(1)); }, vec::kernels().tanh);
}
template <class T>
TensorT<T> clamp(const TensorT<T>& a, T lo, T hi) {
    TT_CHECK(lo <= hi, "clamp: lo > hi");
    return unary_in(a, "ClampBackward", {"clamp", OpCode::ClampS, double(lo), double(hi)}, [lo, hi](T x) { return x < lo ? lo : (x > hi ? hi : x); },
                    [lo, hi](T x) { return (x >= lo && x <= hi) ? T(1) : T(0); }, LocallyConstant{});
}

// ---------------------------------------------------------------- comparisons

template <class T>
T max_abs_diff(const TensorT<T>& a, const TensorT<T>& b) {
    TT_CHECK(a.shape() == b.shape(), "max_abs_diff: shapes ", to_string(a.shape()), " and ", to_string(b.shape()));
    const auto va = a.to_vector(), vb = b.to_vector();
    T m = T(0);
    for (size_t i = 0; i < va.size(); ++i) m = std::max(m, std::abs(va[i] - vb[i]));
    return m;
}

template <class T>
bool allclose(const TensorT<T>& a, const TensorT<T>& b, double rtol, double atol) {
    if (a.shape() != b.shape()) return false;
    const auto va = a.to_vector(), vb = b.to_vector();
    for (size_t i = 0; i < va.size(); ++i) {
        const double x = va[i], y = vb[i];
        if (std::isnan(x) || std::isnan(y)) return false;
        if (std::abs(x - y) > atol + rtol * std::abs(y)) return false;
    }
    return true;
}

#define TT_INST(T)                                                                     \
    template TensorT<T> add(const TensorT<T>&, const TensorT<T>&);                     \
    template TensorT<T> sub(const TensorT<T>&, const TensorT<T>&);                     \
    template TensorT<T> mul(const TensorT<T>&, const TensorT<T>&);                     \
    template TensorT<T> div(const TensorT<T>&, const TensorT<T>&);                     \
    template TensorT<T> maximum(const TensorT<T>&, const TensorT<T>&);                 \
    template TensorT<T> minimum(const TensorT<T>&, const TensorT<T>&);                 \
    template TensorT<T> where(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&); \
    template TensorT<T> add_scalar(const TensorT<T>&, T);                              \
    template TensorT<T> mul_scalar(const TensorT<T>&, T);                              \
    template TensorT<T> rsub_scalar(const TensorT<T>&, T);                             \
    template TensorT<T> rdiv_scalar(const TensorT<T>&, T);                             \
    template TensorT<T> pow(const TensorT<T>&, T);                                     \
    template TensorT<T> neg(const TensorT<T>&);                                        \
    template TensorT<T> exp(const TensorT<T>&);                                        \
    template TensorT<T> log(const TensorT<T>&);                                        \
    template TensorT<T> sqrt(const TensorT<T>&);                                       \
    template TensorT<T> abs(const TensorT<T>&);                                        \
    template TensorT<T> square(const TensorT<T>&);                                     \
    template TensorT<T> sin(const TensorT<T>&);                                        \
    template TensorT<T> cos(const TensorT<T>&);                                        \
    template TensorT<T> relu(const TensorT<T>&);                                       \
    template TensorT<T> leaky_relu(const TensorT<T>&, T);                              \
    template TensorT<T> gelu(const TensorT<T>&);                                       \
    template TensorT<T> silu(const TensorT<T>&);                                       \
    template TensorT<T> sigmoid(const TensorT<T>&);                                    \
    template TensorT<T> tanh(const TensorT<T>&);                                       \
    template TensorT<T> clamp(const TensorT<T>&, T, T);                                \
    template T max_abs_diff(const TensorT<T>&, const TensorT<T>&);                     \
    template bool allclose(const TensorT<T>&, const TensorT<T>&, double, double);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
