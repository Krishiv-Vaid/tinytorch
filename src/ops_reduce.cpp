// Reductions (sum, mean, var, max/min/argmax, logsumexp), sum_to, cat, stack.

#include <algorithm>
#include <cmath>
#include <limits>

#include "instantiate.h"
#include "ops_common.h"

namespace tt {

using detail::Grads;

namespace {

template <class T>
using Acc = double;  // accumulate in double: float sums of 10^6 terms stay accurate

std::vector<bool> reduce_mask(int64_t ndim, const std::vector<int64_t>& dims) {
    std::vector<bool> mask(size_t(ndim), dims.empty());
    for (int64_t d : dims) {
        const int64_t nd = normalize_dim(d, ndim);
        if (ndim == 0) continue;
        TT_CHECK(!mask[size_t(nd)] || dims.empty(), "dimension ", d, " repeated in reduction");
        mask[size_t(nd)] = true;
    }
    return mask;
}

Shape keepdim_shape(const Shape& s, const std::vector<bool>& mask) {
    Shape out = s;
    for (size_t i = 0; i < s.size(); ++i)
        if (mask[i]) out[i] = 1;
    return out;
}

Shape squeezed_shape(const Shape& s, const std::vector<bool>& mask) {
    Shape out;
    for (size_t i = 0; i < s.size(); ++i)
        if (!mask[i]) out.push_back(s[i]);
    return out;
}

// Sum of a over the dims in mask, written to a contiguous keepdim-shaped tensor.
template <class T>
TensorT<T> sum_kernel(const TensorT<T>& a, const std::vector<bool>& mask) {
    const Shape& s = a.shape();
    const Strides& st = a.strides();
    TensorT<T> out = TensorT<T>::zeros(keepdim_shape(s, mask));
    if (a.numel() == 0) return out;

    int inner = -1;  // innermost dim with size > 1
    for (int d = int(s.size()) - 1; d >= 0; --d)
        if (s[size_t(d)] > 1) {
            inner = d;
            break;
        }
    if (inner < 0) {  // single element
        out.data()[0] = a.data()[0];
        return out;
    }

    if (mask[size_t(inner)]) {
        // Strategy A: the reduced dims include the innermost one. Each output
        // accumulates a register-resident sum over the reduced sub-block.
        Shape ks, rs;
        Strides kst, rst;
        for (size_t d = 0; d < s.size(); ++d) {
            if (mask[d]) {
                rs.push_back(s[d]);
                rst.push_back(st[d]);
            } else {
                ks.push_back(s[d]);
                kst.push_back(st[d]);
            }
        }
        const int64_t n_out = numel(ks), n_red = numel(rs);
        const detail::DimLayout<1> R(rs, {rst.data()});
        T* o = out.data();
        const T* base = a.data();
        detail::parallel_for(0, n_out, std::max<int64_t>(1, 16384 / std::max<int64_t>(n_red, 1)),
                             [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                int64_t rem = i, off = 0;
                for (size_t d = ks.size(); d-- > 0;) {
                    off += (rem % ks[d]) * kst[d];
                    rem /= ks[d];
                }
                const T* p = base + off;
                Acc<T> acc = 0;
                if (R.nd == 0) {
                    acc = p[0];
                } else {
                    const int last = R.nd - 1;
                    const int64_t n = R.size[last], sr = R.stride[0][last];
                    int64_t idx[detail::kMaxDims] = {0};
                    int64_t outer = 1;
                    for (int d = 0; d < last; ++d) outer *= R.size[d];
                    for (int64_t j = 0; j < outer; ++j) {
                        if (sr == 1) {
                            // Four partial sums let the compiler keep several adds in flight.
                            Acc<T> s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                            int64_t k = 0;
                            for (; k + 4 <= n; k += 4) {
                                s0 += p[k];
                                s1 += p[k + 1];
                                s2 += p[k + 2];
                                s3 += p[k + 3];
                            }
                            for (; k < n; ++k) s0 += p[k];
                            acc += (s0 + s1) + (s2 + s3);
                        } else {
                            for (int64_t k = 0; k < n; ++k) acc += p[k * sr];
                        }
                        for (int d = last - 1; d >= 0; --d) {
                            p += R.stride[0][d];
                            if (++idx[d] < R.size[d]) break;
                            p -= R.size[d] * R.stride[0][d];
                            idx[d] = 0;
                        }
                    }
                }
                o[i] = T(acc);
            }
        });
        (void)n_red;
    } else {
        // Strategy B: the innermost dim is kept. Walk the input in memory
        // order and add each row into the (stride-0 along reduced dims) output.
        // Runs of fewer than 2^12 additions go straight to T; longer ones are
        // summed in double and rounded once.
        const Strides os = broadcast_strides(out.shape(), out.strides(), s);
        if (sizeof(T) < sizeof(double) && a.numel() / std::max<int64_t>(out.numel(), 1) >= 4096) {
            std::vector<double> wide(size_t(out.numel()), 0.0);
            // Byte offsets of T outputs map 1:1 onto elements of `wide`.
            const T* o0 = out.data();
            detail::strided_for<2, T>(
                s, {out.data(), const_cast<T*>(a.data())}, {os.data(), st.data()},
                [&](int64_t n, std::array<T*, 2> p, std::array<int64_t, 2> q) {
                    double* w = wide.data() + (p[0] - o0);
                    for (int64_t i = 0; i < n; ++i) w[i * q[0]] += double(p[1][i * q[1]]);
                },
                std::numeric_limits<int64_t>::max());
            for (size_t i = 0; i < wide.size(); ++i) out.data()[i] = T(wide[i]);
            return out;
        }
        detail::strided_for<2, T>(
            s, {out.data(), const_cast<T*>(a.data())}, {os.data(), st.data()},
            [](int64_t n, std::array<T*, 2> p, std::array<int64_t, 2> q) {
                if (q[0] == 1 && q[1] == 1) {
                    for (int64_t i = 0; i < n; ++i) p[0][i] += p[1][i];
                } else if (q[0] == 0) {
                    Acc<T> acc = 0;
                    for (int64_t i = 0; i < n; ++i) acc += p[1][i * q[1]];
                    p[0][0] += T(acc);
                } else {
                    for (int64_t i = 0; i < n; ++i) p[0][i * q[0]] += p[1][i * q[1]];
                }
            },
            std::numeric_limits<int64_t>::max());  // serial: outputs are shared across rows
    }
    return out;
}

// Max or min along one dim; also returns the flat (row-major) input index of
// each winner for the backward pass.
template <class T>
TensorT<T> extreme_along(const TensorT<T>& a, int64_t dim, bool is_max, std::vector<int64_t>& winners,
                         TensorT<T>* indices_out) {
    TT_CHECK(a.numel() > 0, "max/min of an empty tensor");
    const Shape& s = a.shape();
    const Strides& st = a.strides();
    const int64_t n = s[size_t(dim)], sd = st[size_t(dim)];
    Shape os = s;
    os[size_t(dim)] = 1;
    TensorT<T> out = TensorT<T>::empty(os);
    if (indices_out) *indices_out = TensorT<T>::empty(os);
    const int64_t n_out = numel(os);
    winners.resize(size_t(n_out));
    const Strides cs = contiguous_strides(s);  // flat index of winners
    detail::parallel_for(0, n_out, std::max<int64_t>(1, 16384 / n), [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            int64_t rem = i, off = 0, flat = 0;
            for (size_t d = s.size(); d-- > 0;) {
                const int64_t id = d == size_t(dim) ? 0 : rem % os[d];
                rem /= os[d];
                off += id * st[d];
                flat += id * cs[d];
            }
            const T* p = a.data() + off;
            T best = p[0];
            int64_t arg = 0;
            for (int64_t k = 1; k < n; ++k) {
                const T v = p[k * sd];
                if (is_max ? (v > best || std::isnan(v)) : (v < best || std::isnan(v))) {
                    if (std::isnan(best)) break;
                    best = v;
                    arg = k;
                }
            }
            out.data()[i] = best;
            if (indices_out) indices_out->data()[i] = T(arg);
            winners[size_t(i)] = flat + arg * cs[size_t(dim)];
        }
    });
    return out;
}

}  // namespace

// ---------------------------------------------------------------- sum / mean / var

template <class T>
TensorT<T> sum(const TensorT<T>& a, const std::vector<int64_t>& dims, bool keepdim) {
    const auto mask = reduce_mask(a.dim(), dims);
    TensorT<T> out = sum_kernel(a, mask);
    if (!keepdim) out = out.view(squeezed_shape(a.shape(), mask));
    detail::linear_rule<T>(out, a, [&](const TensorT<T>& t) { return sum(t, dims, keepdim); });
    TT_TRACED(T, ({"sum", detail::OpCode::Sum, 0, 0, detail::make_key(dims, int(keepdim))}), ({a}), out,
              [dims, keepdim](const auto& x) { return sum(x[0], dims, keepdim); });
    if (any_requires_grad<T>({&a})) {
        Shape in_shape = a.shape(), kd = keepdim_shape(a.shape(), mask);
        set_history<T>(out, "SumBackward", {&a}, [in_shape, kd](const TensorT<T>& g) -> Grads<T> {
            return {g.reshape(kd).expand(in_shape)};  // stride-0 view: no copy
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> sum(const TensorT<T>& a) {
    return sum(a, std::vector<int64_t>{}, false);
}

template <class T>
TensorT<T> mean(const TensorT<T>& a, const std::vector<int64_t>& dims, bool keepdim) {
    const auto mask = reduce_mask(a.dim(), dims);
    int64_t count = 1;
    for (size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) count *= a.shape()[i];
    TT_CHECK(count > 0, "mean of an empty tensor");
    return mul_scalar(sum(a, dims, keepdim), T(1) / T(count));
}

template <class T>
TensorT<T> mean(const TensorT<T>& a) {
    return mean(a, std::vector<int64_t>{}, false);
}

template <class T>
TensorT<T> var(const TensorT<T>& a, const std::vector<int64_t>& dims, bool keepdim, bool unbiased) {
    const auto mask = reduce_mask(a.dim(), dims);
    int64_t count = 1;
    for (size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) count *= a.shape()[i];
    TensorT<T> centered = sub(a, mean(a, dims, true));
    TensorT<T> v = mean(square(centered), dims, keepdim);
    if (unbiased) {
        TT_CHECK(count > 1, "unbiased variance needs at least two elements");
        v = mul_scalar(v, T(count) / T(count - 1));
    }
    return v;
}

// ---------------------------------------------------------------- max / min / argmax

template <class T>
static TensorT<T> extreme_dim(const TensorT<T>& a, int64_t dim, bool keepdim, bool is_max) {
    if (a.dim() == 0) return a.clone();
    dim = normalize_dim(dim, a.dim());
    std::vector<int64_t> winners;
    TensorT<T> out = extreme_along(a, dim, is_max, winners, static_cast<TensorT<T>*>(nullptr));
    if (!keepdim) out = out.squeeze(dim);
    detail::linear_rule<T>(out, a, [&](const TensorT<T>& t) {
        return detail::take<T>(t, std::make_shared<const std::vector<int64_t>>(winners), out.shape());
    });
    TT_TRACED(T, ({is_max ? "max" : "min", detail::OpCode::Other, 0, 0, detail::make_key(dim, int(keepdim))}), ({a}), out,
              [=](const auto& x) { return extreme_dim(x[0], dim, keepdim, is_max); });
    if (any_requires_grad<T>({&a})) {
        // The gradient goes to the positions that won, which a trace must not
        // freeze: refuse rather than capture this input's winners as constants.
        TT_CHECK(!detail::tracing(), "the gradient of max/min depends on data in a way graph capture does not support");
        Shape in_shape = a.shape();
        set_history<T>(out, is_max ? "MaxBackward" : "MinBackward", {&a},
                       [in_shape, w = std::make_shared<const std::vector<int64_t>>(std::move(winners))](
                           const TensorT<T>& g) -> Grads<T> { return {detail::put_add(g, w, in_shape)}; },
                       true);
    }
    return out;
}

template <class T>
TensorT<T> max(const TensorT<T>& a, int64_t dim, bool keepdim) { return extreme_dim(a, dim, keepdim, true); }
template <class T>
TensorT<T> min(const TensorT<T>& a, int64_t dim, bool keepdim) { return extreme_dim(a, dim, keepdim, false); }

template <class T>
TensorT<T> max(const TensorT<T>& a) {
    return max(a.reshape({-1}), 0, false);
}

template <class T>
TensorT<T> argmax(const TensorT<T>& a, int64_t dim, bool keepdim) {
    dim = normalize_dim(dim, a.dim());
    if (a.dim() > 0)
        TT_CHECK(a.size(dim) - 1 <= (int64_t(1) << std::numeric_limits<T>::digits), "argmax: indices along a dimension of size ",
                 a.size(dim), " are not exactly representable in the tensor's dtype; use argmax_indices");
    std::vector<int64_t> winners;
    TensorT<T> idx;
    extreme_along(a.detach(), dim, true, winners, &idx);
    return keepdim ? idx : idx.squeeze(dim);
}

template <class T>
std::vector<int64_t> argmax_indices(const TensorT<T>& a, int64_t dim) {
    if (a.dim() == 0) return {0};
    dim = normalize_dim(dim, a.dim());
    std::vector<int64_t> winners;
    extreme_along(a.detach(), dim, true, winners, static_cast<TensorT<T>*>(nullptr));
    const int64_t stride = contiguous_strides(a.shape())[size_t(dim)], n = a.size(dim);
    for (auto& w : winners) w = w / stride % n;
    return winners;
}

template <class T>
static TensorT<T> finite_or_zero(const TensorT<T>& a) {
    TensorT<T> m = detail::unary_map(a, [](T x) { return std::isfinite(x) ? x : T(0); });
    TT_TRACED(T, ({"finite_or_zero"}), ({a}), m, [](const auto& x) { return finite_or_zero(x[0]); });
    return m;
}

template <class T>
TensorT<T> logsumexp(const TensorT<T>& a, int64_t dim, bool keepdim) {
    dim = normalize_dim(dim, a.dim());
    // The shift m is a constant for autograd: d/dm of the result is exactly 0.
    TensorT<T> m = max(a.detach(), dim, true);
    m = finite_or_zero(m);
    TensorT<T> out = add(log(sum(exp(sub(a, m)), {dim}, true)), m);
    return keepdim ? out : out.squeeze(dim);
}

// ---------------------------------------------------------------- sum_to

template <class T>
TensorT<T> sum_to(const TensorT<T>& a, const Shape& shape) {
    if (a.shape() == shape) return a;
    TT_CHECK(shape.size() <= a.shape().size(), "sum_to: cannot reduce ", to_string(a.shape()), " to ",
             to_string(shape));
    const size_t lead = a.shape().size() - shape.size();
    std::vector<int64_t> dims;
    for (size_t i = 0; i < a.shape().size(); ++i) {
        if (i < lead) dims.push_back(int64_t(i));
        else if (shape[i - lead] == 1 && a.shape()[i] != 1) dims.push_back(int64_t(i));
        else
            TT_CHECK(shape[i - lead] == a.shape()[i], "sum_to: cannot reduce ", to_string(a.shape()), " to ",
                     to_string(shape));
    }
    if (dims.empty()) return a.reshape(shape);
    return sum(a, dims, true).reshape(shape);
}

// ---------------------------------------------------------------- cat / stack

template <class T>
TensorT<T> cat(const std::vector<TensorT<T>>& ts, int64_t dim) {
    TT_CHECK(!ts.empty(), "cat: empty list");
    const int64_t nd = ts[0].dim();
    TT_CHECK(nd > 0, "cat: zero-dimensional tensors cannot be concatenated");
    dim = normalize_dim(dim, nd);
    Shape s = ts[0].shape();
    s[size_t(dim)] = 0;
    for (auto& t : ts) {
        TT_CHECK(t.dim() == nd, "cat: all tensors need ", nd, " dims");
        for (int64_t d = 0; d < nd; ++d)
            if (d != dim)
                TT_CHECK(t.shape()[size_t(d)] == ts[0].shape()[size_t(d)], "cat: sizes of ", to_string(t.shape()),
                         " and ", to_string(ts[0].shape()), " differ outside dim ", dim);
        s[size_t(dim)] += t.shape()[size_t(dim)];
    }
    TensorT<T> out = TensorT<T>::empty(s);
    std::vector<int64_t> sizes;
    {
        detail::RawScope raw;
        int64_t off = 0;
        for (auto& t : ts) {
            const int64_t len = t.shape()[size_t(dim)];
            out.narrow(dim, off, len).copy_(t);
            sizes.push_back(len);
            off += len;
        }
    }
    if (ForwardAD::enabled() && std::any_of(ts.begin(), ts.end(), [](auto& t) { return detail::has_tangent(t); })) {
        std::vector<TensorT<T>> d;
        detail::RuleScope rule;
        for (auto& t : ts) d.push_back(detail::has_tangent(t) ? tangent_of(t) : TensorT<T>::zeros(t.shape()));
        detail::set_tangent(out, cat(d, dim));
    }
    if (detail::tracing())
        detail::traced<T>({"cat", detail::OpCode::Other, 0, 0, detail::make_key(dim)}, ts, out, [dim](const auto& x) { return cat(x, dim); });
    bool need = false;
    for (auto& t : ts) need |= t.requires_grad();
    if (need && GradMode::enabled()) {
        set_history<T>(out, "CatBackward", ts, [dim, sizes](const TensorT<T>& g) -> Grads<T> {
            Grads<T> r;
            int64_t off = 0;
            for (int64_t len : sizes) {
                r.push_back(g.narrow(dim, off, len));
                off += len;
            }
            return r;
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> stack(const std::vector<TensorT<T>>& ts, int64_t dim) {
    TT_CHECK(!ts.empty(), "stack: empty list");
    dim = normalize_dim(dim, ts[0].dim() + 1);
    std::vector<TensorT<T>> u;
    u.reserve(ts.size());
    for (auto& t : ts) {
        TT_CHECK(t.shape() == ts[0].shape(), "stack: all tensors need the same shape");
        u.push_back(t.unsqueeze(dim));
    }
    return cat(u, dim);
}

#define TT_INST(T)                                                                       \
    template TensorT<T> sum(const TensorT<T>&);                                          \
    template TensorT<T> sum(const TensorT<T>&, const std::vector<int64_t>&, bool);       \
    template TensorT<T> mean(const TensorT<T>&);                                         \
    template TensorT<T> mean(const TensorT<T>&, const std::vector<int64_t>&, bool);      \
    template TensorT<T> var(const TensorT<T>&, const std::vector<int64_t>&, bool, bool); \
    template TensorT<T> max(const TensorT<T>&);                                          \
    template TensorT<T> max(const TensorT<T>&, int64_t, bool);                           \
    template TensorT<T> min(const TensorT<T>&, int64_t, bool);                           \
    template TensorT<T> argmax(const TensorT<T>&, int64_t, bool);                        \
    template std::vector<int64_t> argmax_indices(const TensorT<T>&, int64_t);            \
    template TensorT<T> logsumexp(const TensorT<T>&, int64_t, bool);                     \
    template TensorT<T> sum_to(const TensorT<T>&, const Shape&);                         \
    template TensorT<T> cat(const std::vector<TensorT<T>>&, int64_t);                    \
    template TensorT<T> stack(const std::vector<TensorT<T>>&, int64_t);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
