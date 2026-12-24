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

// ---------------------------------------------------------------- binary

template <class T>
TensorT<T> add(const TensorT<T>& a, const TensorT<T>& b) {
    TensorT<T> out = binary_map(a, b, [](T x, T y) { return x + y; });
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
    if (any_requires_grad<T>({&a, &b})) {
        const bool ra = a.requires_grad(), rb = b.requires_grad();
        Saved<T> sa(rb ? a : TensorT<T>()), sb(b);
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, "DivBackward", {&a, &b}, [=](const TensorT<T>& g) -> Grads<T> {
            const TensorT<T> bv = sb.get();
            TensorT<T> ga, gb;
            if (ra) ga = sum_to(div(g, bv), sha);
            if (rb && GradMode::enabled()) gb = sum_to(neg(mul(g, div(sa.get(), square(bv)))), shb);
            else if (rb) gb = sum_to(ternary_map(g, sa.get(), bv, [](T gg, T x, T y) { return -gg * x / (y * y); }), shb);
            return {ga, gb};
        }, true);
    }
    return out;
}

// Ties split the gradient evenly between both inputs. A NaN in either input gives
// NaN whichever side it is on, as in PyTorch and IEEE 754 maximum.
template <class T>
static TensorT<T> extremum(const TensorT<T>& a, const TensorT<T>& b, bool is_max) {
    TensorT<T> out = is_max ? binary_map(a, b, [](T x, T y) { return x >= y || x != x ? x : y; })
                            : binary_map(a, b, [](T x, T y) { return x <= y || x != x ? x : y; });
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
                           if (GradMode::enabled()) {  // linear in g with a locally constant mask
                               const TensorT<T> one = TensorT<T>::scalar(T(1));
                               return {sum_to(mul(g, ternary_map(one, x, y, share)), sha),
                                       sum_to(mul(g, ternary_map(one, y, x, share)), shb)};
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
    if (any_requires_grad<T>({&a, &b})) {
        Saved<T> sc(cond);
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, "WhereBackward", {&a, &b}, [=](const TensorT<T>& g) -> Grads<T> {
            const TensorT<T> c = sc.get();
            if (GradMode::enabled()) {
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

// Unary op whose derivative is a function of the input: dx = g * d(x). `dt` is
// the same derivative written with recorded ops, used under create_graph.
template <class T, class F, class D, class DT>
TensorT<T> unary_in(const TensorT<T>& a, const char* name, F f, D d, DT dt, vec::Unary vf = nullptr,
                    vec::UnaryGrad vd = nullptr) {
    TensorT<T> out = forward_map(a, f, vf);
    if (any_requires_grad<T>({&a})) {
        Saved<T> sa(a);
        set_history<T>(out, name, {&a}, [sa, d, dt, vd](const TensorT<T>& g) -> Grads<T> {
            (void)dt, (void)vd;  // unused in some instantiations (if constexpr)
            if (GradMode::enabled()) {
                if constexpr (std::is_same_v<DT, LocallyConstant>) return {mul(g, unary_map(sa.get(), d))};
                else return {mul(g, dt(sa.get()))};
            }
            if constexpr (std::is_same_v<T, float>)
                if (vd) return {detail::grad_map_vec(g, sa.get(), vd)};
            return {binary_map(g, sa.get(), [d](T gg, T x) { return gg * d(x); })};
        }, true);
    }
    return out;
}

// Unary op whose derivative is a function of the output: dx = g * d(y).
template <class T, class F, class D, class DT>
TensorT<T> unary_out(const TensorT<T>& a, const char* name, F f, D d, DT dt, vec::Unary vf = nullptr) {
    TensorT<T> out = forward_map(a, f, vf);
    if (any_requires_grad<T>({&a})) {
        const detail::SavedOutput<T> so(out);
        set_history<T>(out, name, {&a}, [so, d, dt](const TensorT<T>& g) -> Grads<T> {
            if (GradMode::enabled()) return {mul(g, dt(so.get()))};
            return {binary_map(g, so.get(), [d](T gg, T y) { return gg * d(y); })};
        }, true);
        so.attach(out);
    }
    return out;
}

// Unary op with a constant derivative: dx = g * c.
template <class T, class F>
TensorT<T> unary_linear(const TensorT<T>& a, const char* name, F f, T c) {
    TensorT<T> out = unary_map(a, f);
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
    return unary_linear(a, "AddScalarBackward", [s](T x) { return x + s; }, T(1));
}
template <class T>
TensorT<T> mul_scalar(const TensorT<T>& a, T s) {
    return unary_linear(a, "MulScalarBackward", [s](T x) { return x * s; }, s);
}
template <class T>
TensorT<T> rsub_scalar(const TensorT<T>& a, T s) {
    return unary_linear(a, "RsubScalarBackward", [s](T x) { return s - x; }, T(-1));
}
template <class T>
TensorT<T> rdiv_scalar(const TensorT<T>& a, T s) {
    return unary_in(a, "RdivScalarBackward", [s](T x) { return s / x; }, [s](T x) { return -s / (x * x); },
                    [s](const TensorT<T>& x) { return rdiv_scalar(square(x), -s); });
}
template <class T>
TensorT<T> pow(const TensorT<T>& a, T e) {
    if (e == T(2)) return square(a);
    if (e == T(0))  // d/dx x^0 is 0 everywhere, including x = 0 where e * x^(e-1) is 0 * inf
        return unary_linear(a, "PowBackward", [](T) { return T(1); }, T(0));
    return unary_in(a, "PowBackward", [e](T x) { return std::pow(x, e); },
                    [e](T x) { return e * std::pow(x, e - T(1)); },
                    [e](const TensorT<T>& x) { return mul_scalar(pow(x, e - T(1)), e); });
}

// ---------------------------------------------------------------- unary math

template <class T>
TensorT<T> neg(const TensorT<T>& a) {
    return unary_linear(a, "NegBackward", [](T x) { return -x; }, T(-1));
}
template <class T>
TensorT<T> exp(const TensorT<T>& a) {
    return unary_out(a, "ExpBackward", [](T x) { return std::exp(x); }, [](T y) { return y; },
                     [](const TensorT<T>& y) { return y; }, vec::kernels().exp);
}
template <class T>
TensorT<T> log(const TensorT<T>& a) {
    return unary_in(a, "LogBackward", [](T x) { return std::log(x); }, [](T x) { return T(1) / x; },
                    [](const TensorT<T>& x) { return rdiv_scalar(x, T(1)); });
}
template <class T>
TensorT<T> sqrt(const TensorT<T>& a) {
    return unary_out(a, "SqrtBackward", [](T x) { return std::sqrt(x); }, [](T y) { return T(0.5) / y; },
                     [](const TensorT<T>& y) { return rdiv_scalar(y, T(0.5)); });
}
template <class T>
TensorT<T> abs(const TensorT<T>& a) {
    return unary_in(a, "AbsBackward", [](T x) { return std::abs(x); },
                    [](T x) { return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0)); }, LocallyConstant{});
}
template <class T>
TensorT<T> square(const TensorT<T>& a) {
    return unary_in(a, "SquareBackward", [](T x) { return x * x; }, [](T x) { return T(2) * x; },
                    [](const TensorT<T>& x) { return mul_scalar(x, T(2)); });
}
template <class T>
TensorT<T> sin(const TensorT<T>& a) {
    return unary_in(a, "SinBackward", [](T x) { return std::sin(x); }, [](T x) { return std::cos(x); },
                    [](const TensorT<T>& x) { return cos(x); });
}
template <class T>
TensorT<T> cos(const TensorT<T>& a) {
    return unary_in(a, "CosBackward", [](T x) { return std::cos(x); }, [](T x) { return -std::sin(x); },
                    [](const TensorT<T>& x) { return neg(sin(x)); });
}
template <class T>
TensorT<T> relu(const TensorT<T>& a) {
    return unary_in(a, "ReluBackward", [](T x) { return x > T(0) ? x : T(0); },
                    [](T x) { return x > T(0) ? T(1) : T(0); }, LocallyConstant{});
}
template <class T>
TensorT<T> leaky_relu(const TensorT<T>& a, T slope) {
    return unary_in(a, "LeakyReluBackward", [slope](T x) { return x > T(0) ? x : slope * x; },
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
        a, "GeluBackward",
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
    return unary_in(a, "SiluBackward", [](T x) { return x / (T(1) + std::exp(-x)); },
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
    return unary_out(a, "SigmoidBackward",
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
    return unary_out(a, "TanhBackward", [](T x) { return std::tanh(x); }, [](T y) { return T(1) - y * y; },
                     [](const TensorT<T>& y) { return rsub_scalar(square(y), T(1)); }, vec::kernels().tanh);
}
template <class T>
TensorT<T> clamp(const TensorT<T>& a, T lo, T hi) {
    TT_CHECK(lo <= hi, "clamp: lo > hi");
    return unary_in(a, "ClampBackward", [lo, hi](T x) { return x < lo ? lo : (x > hi ? hi : x); },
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
