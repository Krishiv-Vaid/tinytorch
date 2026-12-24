// Neural-network functions with fused forward/backward kernels: softmax,
// log_softmax, losses, dropout, layer_norm, pooling and embedding.

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "instantiate.h"
#include "ops_common.h"
#include "tinytorch/random.h"

namespace tt {

using detail::Grads;
using detail::vjp_by_composition;

namespace {

// Calls f(in_offset, out_offset) for every 1-d row along `dim`; the output is
// a contiguous tensor of the same shape. Rows run in parallel.
template <class F>
void for_each_row(const Shape& s, const Strides& in_st, int64_t dim, const F& f) {
    const Strides os = contiguous_strides(s);
    const int64_t n = s[size_t(dim)];
    int64_t rows = 1;
    for (size_t d = 0; d < s.size(); ++d)
        if (int64_t(d) != dim) rows *= s[d];
    detail::parallel_for(0, rows, std::max<int64_t>(1, 8192 / std::max<int64_t>(n, 1)), [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            int64_t rem = r, io = 0, oo = 0;
            for (size_t d = s.size(); d-- > 0;) {
                if (int64_t(d) == dim) continue;
                const int64_t id = rem % s[d];
                rem /= s[d];
                io += id * in_st[d];
                oo += id * os[d];
            }
            f(io, oo);
        }
    });
}

template <class T>
TensorT<T> softmax_impl(const TensorT<T>& a, int64_t dim, bool log) {
    TT_CHECK(a.dim() > 0, "softmax: zero-dimensional input");
    dim = normalize_dim(dim, a.dim());
    TensorT<T> out = TensorT<T>::empty(a.shape());
    const int64_t n = a.shape()[size_t(dim)];
    const int64_t si = a.strides()[size_t(dim)], so = out.strides()[size_t(dim)];
    const T* x = a.data();
    T* y = out.data();
    for_each_row(a.shape(), a.strides(), dim, [&](int64_t io, int64_t oo) {
        if constexpr (std::is_same_v<T, float>) {
            if (si == 1 && so == 1) {
                const vec::Kernels& vk = vec::kernels();
                float mx = vk.max(n, x + io);
                if (!std::isfinite(mx)) mx = 0.0f;
                const double sm = vk.exp_shift_sum(n, x + io, mx, y + oo);
                if (log) {
                    const float lse = mx + float(std::log(sm));
                    for (int64_t k = 0; k < n; ++k) y[oo + k] = x[io + k] - lse;
                } else {
                    vk.scale(n, float(1.0 / sm), y + oo);
                }
                return;
            }
        }
        T m = -std::numeric_limits<T>::infinity();
        for (int64_t k = 0; k < n; ++k) m = std::max(m, x[io + k * si]);
        if (!std::isfinite(m)) m = T(0);
        double s = 0;
        for (int64_t k = 0; k < n; ++k) {
            const T e = std::exp(x[io + k * si] - m);
            if (!log) y[oo + k * so] = e;
            s += e;
        }
        if (log) {
            const T lse = m + T(std::log(s));
            for (int64_t k = 0; k < n; ++k) y[oo + k * so] = x[io + k * si] - lse;
        } else {
            const T inv = T(1.0 / s);
            for (int64_t k = 0; k < n; ++k) y[oo + k * so] *= inv;
        }
    });
    TT_TRACED(T, ({log ? "log_softmax" : "softmax", detail::OpCode::Other, 0, 0, detail::make_key(dim)}), ({a}), out,
              [dim, log](const auto& in) { return softmax_impl(in[0], dim, log); });
    auto tangent_rule = [&] {
        detail::forward_rule<T>(out, {&a}, [&] {
            const TensorT<T> da = tangent_of(a), p = log ? exp(out) : out;
            const TensorT<T> centred = sub(da, sum(mul(p, da), {dim}, true));  // da - E_p[da]
            return log ? centred : mul(p, centred);
        });
    };
    if (any_requires_grad<T>({&a})) {
        const detail::SavedOutput<T> sy(out);
        set_history<T>(out, log ? "LogSoftmaxBackward" : "SoftmaxBackward", {&a},
                       [sy, dim, log](const TensorT<T>& g) -> Grads<T> {
            const TensorT<T> yv = sy.get();
            if (detail::composing()) {
                if (log) return {sub(g, mul(exp(yv), sum(g, {dim}, true)))};
                return {mul(yv, sub(g, sum(mul(g, yv), {dim}, true)))};
            }
            TensorT<T> gx = TensorT<T>::empty(yv.shape());
            const int64_t len = yv.shape()[size_t(dim)];
            const int64_t sg = g.strides()[size_t(dim)], sc = yv.strides()[size_t(dim)];
            const T* gp = g.data();
            const T* yp = yv.data();
            T* out_p = gx.data();
            for_each_row(yv.shape(), g.strides(), dim, [&](int64_t go, int64_t oo) {
                double s = 0;
                if (log) {
                    for (int64_t k = 0; k < len; ++k) s += gp[go + k * sg];
                    for (int64_t k = 0; k < len; ++k)
                        out_p[oo + k * sc] = gp[go + k * sg] - std::exp(yp[oo + k * sc]) * T(s);
                } else {
                    for (int64_t k = 0; k < len; ++k) s += gp[go + k * sg] * yp[oo + k * sc];
                    for (int64_t k = 0; k < len; ++k)
                        out_p[oo + k * sc] = yp[oo + k * sc] * (gp[go + k * sg] - T(s));
                }
            });
            return {gx};
        }, true);
        tangent_rule();
        sy.attach(out);
    } else {
        tangent_rule();
    }
    return out;
}

template <class T>
TensorT<T> dense(const TensorT<T>& t) {
    detail::RawScope raw;
    return t.contiguous();
}

void check_targets(const std::vector<int64_t>& targets, int64_t n, int64_t c) {
    TT_CHECK(int64_t(targets.size()) == n, "expected ", n, " targets, got ", targets.size());
    for (int64_t t : targets) TT_CHECK(t >= 0 && t < c, "target ", t, " out of range for ", c, " classes");
}

}  // namespace

template <class T>
TensorT<T> softmax(const TensorT<T>& a, int64_t dim) { return softmax_impl(a, dim, false); }
template <class T>
TensorT<T> log_softmax(const TensorT<T>& a, int64_t dim) { return softmax_impl(a, dim, true); }

// ---------------------------------------------------------------- losses

template <class T>
TensorT<T> cross_entropy(const TensorT<T>& logits, const std::vector<int64_t>& targets, T eps) {
    TT_CHECK(logits.dim() == 2, "cross_entropy: logits must be [N, C], got ", to_string(logits.shape()));
    TT_CHECK(eps >= T(0) && eps < T(1), "cross_entropy: label_smoothing must be in [0, 1)");
    const int64_t N = logits.size(0), C = logits.size(1);
    TT_CHECK(N > 0, "cross_entropy: empty batch");
    check_targets(targets, N, C);
    const TensorT<T> x = dense(logits);
    TensorT<T> probs = TensorT<T>::empty({N, C});
    std::vector<double> row_loss(static_cast<size_t>(N));
    detail::parallel_for(0, N, std::max<int64_t>(1, 4096 / C), [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) {
            const T* r = x.data() + i * C;
            T* p = probs.data() + i * C;
            if constexpr (std::is_same_v<T, float>) {
                const vec::Kernels& vk = vec::kernels();
                const float mx = vk.max(C, r);
                const double sm = vk.exp_shift_sum(C, r, mx, p), lse_f = double(mx) + std::log(sm);
                vk.scale(C, float(1.0 / sm), p);
                const double mean_x = eps > 0 ? vk.sum(C, r) / double(C) : 0.0;
                row_loss[size_t(i)] = (1.0 - double(eps)) * (lse_f - double(r[targets[size_t(i)]])) +
                                      double(eps) * (lse_f - mean_x);
                continue;
            }
            T m = r[0];
            for (int64_t k = 1; k < C; ++k) m = std::max(m, r[k]);
            double s = 0, sum_x = 0;
            for (int64_t k = 0; k < C; ++k) {
                p[k] = std::exp(r[k] - m);
                s += p[k];
                sum_x += r[k];
            }
            const double lse = double(m) + std::log(s);
            const T inv = T(1.0 / s);
            for (int64_t k = 0; k < C; ++k) p[k] *= inv;
            const double nll = lse - double(r[targets[size_t(i)]]);
            const double smooth = lse - sum_x / double(C);  // -mean_c log p_c
            row_loss[size_t(i)] = (1.0 - double(eps)) * nll + double(eps) * smooth;
        }
    });
    double total = 0;
    for (double l : row_loss) total += l;
    TensorT<T> out = TensorT<T>::scalar(T(total / double(N)));
    // Gradient of the loss with respect to the logits, from recorded ops.
    auto slope = [targets, eps, N, C](const TensorT<T>& l) {
        TensorT<T> q = TensorT<T>::full({N, C}, eps / T(C));
        for (int64_t i = 0; i < N; ++i) q.data()[i * C + targets[size_t(i)]] += T(1) - eps;
        return mul_scalar(sub(softmax(l, 1), q), T(1) / T(N));
    };
    detail::forward_rule<T>(out, {&logits}, [&] { return sum(mul(tangent_of(logits), slope(logits))); });
    TT_TRACED(T, ({"cross_entropy", detail::OpCode::Other, double(eps), 0, detail::make_key(targets)}), ({logits}), out,
              [targets, eps](const auto& i) { return cross_entropy(i[0], targets, eps); });
    if (any_requires_grad<T>({&logits})) {
        set_history<T>(out, "CrossEntropyBackward", {&logits},
                       [probs, targets, eps, N, C, slope, sl = Saved<T>(logits)](const TensorT<T>& g) -> Grads<T> {
            if (detail::composing()) return {mul(g, slope(sl.get()))};
            // d/dlogits = (softmax - q) / N with q = (1 - eps) * onehot + eps / C.
            const T scale = g.item() / T(N);
            TensorT<T> gx = TensorT<T>::empty({N, C});
            const T off = eps / T(C);
            for (int64_t i = 0; i < N; ++i) {
                const T* p = probs.data() + i * C;
                T* o = gx.data() + i * C;
                for (int64_t k = 0; k < C; ++k) o[k] = (p[k] - off) * scale;
                o[targets[size_t(i)]] -= (T(1) - eps) * scale;
            }
            return {gx};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> nll_loss(const TensorT<T>& logp, const std::vector<int64_t>& targets) {
    TT_CHECK(logp.dim() == 2, "nll_loss: input must be [N, C]");
    const int64_t N = logp.size(0), C = logp.size(1);
    TT_CHECK(N > 0, "nll_loss: empty batch");
    check_targets(targets, N, C);
    double total = 0;
    for (int64_t i = 0; i < N; ++i) total -= logp.at({i, targets[size_t(i)]});
    TensorT<T> out = TensorT<T>::scalar(T(total / double(N)));
    auto weights = [targets, N, C] {
        TensorT<T> mask = TensorT<T>::zeros({N, C});
        for (int64_t i = 0; i < N; ++i) mask.data()[i * C + targets[size_t(i)]] = T(-1) / T(N);
        return mask;
    };
    detail::linear_rule<T>(out, logp, [&](const TensorT<T>& t) { return nll_loss(t, targets); });
    TT_TRACED(T, ({"nll_loss", detail::OpCode::Other, 0, 0, detail::make_key(targets)}), ({logp}), out,
              [targets](const auto& i) { return nll_loss(i[0], targets); });
    if (any_requires_grad<T>({&logp}))
        set_history<T>(out, "NllLossBackward", {&logp}, [weights](const TensorT<T>& g) -> Grads<T> { return {mul(g, weights())}; }, true);
    return out;
}

template <class T>
TensorT<T> mse_loss(const TensorT<T>& pred, const TensorT<T>& target) {
    TT_CHECK(pred.shape() == target.shape(), "mse_loss: shapes ", to_string(pred.shape()), " and ",
             to_string(target.shape()), " differ");
    return mean(square(sub(pred, target)));
}

template <class T>
TensorT<T> binary_cross_entropy_with_logits(const TensorT<T>& x, const TensorT<T>& t) {
    TT_CHECK(x.shape() == t.shape(), "binary_cross_entropy_with_logits: shape mismatch");
    // max(x, 0) - x t + log(1 + exp(-|x|)): never overflows.
    const TensorT<T> l = detail::binary_map(x, t, [](T xv, T tv) {
        return std::max(xv, T(0)) - xv * tv + std::log1p(std::exp(-std::abs(xv)));
    });
    TensorT<T> out = TensorT<T>::empty({});
    {
        detail::RawScope raw;
        out.data()[0] = mean(l).item();
    }
    detail::forward_rule<T>(out, {&x, &t}, [&] {
        const TensorT<T> dx = tangent_of(x), dt = tangent_of(t);
        return mean(detail::plus(dx.defined() ? mul(dx, sub(sigmoid(x), t)) : dx, dt.defined() ? neg(mul(dt, x)) : dt));
    });
    TT_TRACED(T, ({"bce_with_logits"}), ({x, t}), out, [](const auto& i) { return binary_cross_entropy_with_logits(i[0], i[1]); });
    if (any_requires_grad<T>({&x, &t})) {
        Saved<T> sx(x), st(t);
        const bool rx = x.requires_grad(), rt = t.requires_grad();
        const int64_t n = x.numel();
        set_history<T>(out, "BCEWithLogitsBackward", {&x, &t}, [=](const TensorT<T>& g) -> Grads<T> {
            TensorT<T> gx, gt;
            if (detail::composing()) {
                const TensorT<T> gn = mul_scalar(g, T(1) / T(n));
                if (rx) gx = mul(gn, sub(sigmoid(sx.get()), st.get()));
                if (rt) gt = mul(gn, neg(sx.get()));
                return {gx, gt};
            }
            const T s = g.item() / T(n);
            if (rx)
                gx = detail::binary_map(sx.get(), st.get(), [s](T xv, T tv) {
                    const T sig = xv >= T(0) ? T(1) / (T(1) + std::exp(-xv)) : std::exp(xv) / (T(1) + std::exp(xv));
                    return (sig - tv) * s;
                });
            if (rt) gt = detail::unary_map(sx.get(), [s](T xv) { return -xv * s; });
            return {gx, gt};
        }, true);
    }
    return out;
}

// ---------------------------------------------------------------- dropout

template <class T>
TensorT<T> dropout(const TensorT<T>& a, T p, bool training) {
    TT_CHECK(p >= T(0) && p < T(1), "dropout: p must be in [0, 1)");
    if (!training || p == T(0)) return a;
    TT_CHECK(!detail::tracing(), "dropout draws a new mask per call and cannot be captured in a graph; call eval() first");
    TensorT<T> mask = TensorT<T>::empty(a.shape());
    std::bernoulli_distribution keep(1.0 - double(p));
    const T scale = T(1) / (T(1) - p);
    auto& gen = generator();
    for (int64_t i = 0; i < mask.numel(); ++i) mask.data()[i] = keep(gen) ? scale : T(0);
    TensorT<T> out = detail::binary_map(a, mask, [](T x, T m) { return x * m; });
    detail::linear_rule<T>(out, a, [&](const TensorT<T>& t) { return mul(t, mask); });
    if (any_requires_grad<T>({&a}))
        set_history<T>(out, "DropoutBackward", {&a}, [mask](const TensorT<T>& g) -> Grads<T> {
            return {mul(g, mask)};
        }, true);
    return out;
}

// ---------------------------------------------------------------- layer norm

template <class T>
TensorT<T> layer_norm(const TensorT<T>& x_in, const TensorT<T>& w, const TensorT<T>& b, T eps) {
    TT_CHECK(x_in.dim() >= 1, "layer_norm: zero-dimensional input");
    const int64_t D = x_in.size(-1);
    if (w.defined()) TT_CHECK(w.shape() == Shape{D}, "layer_norm: weight must be [", D, "]");
    if (b.defined()) TT_CHECK(b.shape() == Shape{D}, "layer_norm: bias must be [", D, "]");
    auto compose = [eps](const TensorT<T>& xx, const TensorT<T>& ww, const TensorT<T>& bb) {
        TensorT<T> h = sub(xx, mean(xx, {-1}, true));
        h = div(h, sqrt(add_scalar(mean(square(h), {-1}, true), eps)));
        if (ww.defined()) h = mul(h, ww);
        return bb.defined() ? add(h, bb) : h;
    };
    if (detail::tracing()) return compose(x_in, w, b);  // the compiler sees (and can fuse) the parts
    const TensorT<T> x = dense(x_in);
    const int64_t rows = x.numel() / std::max<int64_t>(D, 1);
    TensorT<T> out = TensorT<T>::empty(x.shape());
    TensorT<T> xhat = TensorT<T>::empty(x.shape());
    std::vector<T> rstd(static_cast<size_t>(rows));
    const TensorT<T> wc = w.defined() ? dense(w) : w, bc = b.defined() ? dense(b) : b;
    detail::parallel_for(0, rows, std::max<int64_t>(1, 4096 / std::max<int64_t>(D, 1)), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const T* xp = x.data() + r * D;
            double mu = 0, var = 0;
            if constexpr (std::is_same_v<T, float>) {
                mu = vec::kernels().sum(D, xp) / double(D);
                var = vec::kernels().sum_sq_dev(D, xp, mu);
            } else {
                for (int64_t k = 0; k < D; ++k) mu += xp[k];
                mu /= double(D);
                for (int64_t k = 0; k < D; ++k) var += (xp[k] - mu) * (xp[k] - mu);
            }
            var /= double(D);
            const T rs = T(1.0 / std::sqrt(var + double(eps)));
            rstd[size_t(r)] = rs;
            T* hp = xhat.data() + r * D;
            T* op = out.data() + r * D;
            const T muf = T(mu);
            for (int64_t k = 0; k < D; ++k) hp[k] = (xp[k] - muf) * rs;
            std::copy_n(hp, D, op);
            if (wc.defined())
                for (int64_t k = 0; k < D; ++k) op[k] *= wc.data()[k];
            if (bc.defined())
                for (int64_t k = 0; k < D; ++k) op[k] += bc.data()[k];
        }
    });
    detail::forward_rule<T>(out, {&x_in, &w, &b}, [&] { return detail::jvp_by_composition<T>([&] { return compose(x_in, w, b); }); });
    if (any_requires_grad<T>({&x_in, &w, &b})) {
        const bool rx = x_in.requires_grad(), rw = w.defined() && w.requires_grad(), rb = b.defined() && b.requires_grad();
        Saved<T> sw(w), sxi(x_in), sb(b);
        set_history<T>(out, "LayerNormBackward", {&x_in, &w, &b},
                       [=, rstd = std::move(rstd)](const TensorT<T>& g_in) -> Grads<T> {
            if (detail::composing()) {
                const TensorT<T> xx = sxi.get(), ww = sw.get(), bb = sb.get();
                return vjp_by_composition<T>(g_in, {xx, ww, bb}, [&](const auto& i) { return compose(i[0], i[1], i[2]); });
            }
            const TensorT<T> g = g_in.contiguous();
            const TensorT<T> wv = sw.get();
            const TensorT<T> wcc = wv.defined() ? wv.contiguous() : TensorT<T>();
            TensorT<T> gx, gw, gb;
            if (rx) {
                gx = TensorT<T>::empty(g.shape());
                detail::parallel_for(0, rows, std::max<int64_t>(1, 4096 / std::max<int64_t>(D, 1)),
                                     [&](int64_t r0, int64_t r1) {
                    for (int64_t r = r0; r < r1; ++r) {
                        const T* gp = g.data() + r * D;
                        const T* hp = xhat.data() + r * D;
                        double m1 = 0, m2 = 0;  // mean(gxhat), mean(gxhat * xhat)
                        for (int64_t k = 0; k < D; ++k) {
                            const T gh = gp[k] * (wcc.defined() ? wcc.data()[k] : T(1));
                            m1 += gh;
                            m2 += gh * hp[k];
                        }
                        m1 /= double(D);
                        m2 /= double(D);
                        T* o = gx.data() + r * D;
                        for (int64_t k = 0; k < D; ++k) {
                            const T gh = gp[k] * (wcc.defined() ? wcc.data()[k] : T(1));
                            o[k] = rstd[size_t(r)] * (gh - T(m1) - hp[k] * T(m2));
                        }
                    }
                });
            }
            if (rw) {
                gw = TensorT<T>::zeros({D});
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t k = 0; k < D; ++k) gw.data()[k] += g.data()[r * D + k] * xhat.data()[r * D + k];
            }
            if (rb) gb = sum(g.reshape({rows, D}), {0});
            return {gx, gw, gb};
        }, true);
    }
    return out;
}

// ---------------------------------------------------------------- pooling

template <class T>
static TensorT<T> pool2d(const TensorT<T>& x_in, int64_t k, int64_t s, bool is_max) {
    TT_CHECK(x_in.dim() == 4, "pool2d: input must be [N, C, H, W]");
    if (s <= 0) s = k;
    TT_CHECK(k >= 1, "pool2d: kernel must be positive");
    const TensorT<T> x = dense(x_in);
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    TT_CHECK(H >= k && W >= k, "pool2d: kernel larger than input");
    const int64_t OH = (H - k) / s + 1, OW = (W - k) / s + 1;
    TensorT<T> out = TensorT<T>::empty({N, C, OH, OW});
    std::vector<int64_t> arg(is_max ? size_t(N * C * OH * OW) : 0);
    detail::parallel_for(0, N * C, 4, [&](int64_t b, int64_t e) {
        for (int64_t plane = b; plane < e; ++plane) {
            const T* xp = x.data() + plane * H * W;
            T* op = out.data() + plane * OH * OW;
            for (int64_t oh = 0; oh < OH; ++oh)
                for (int64_t ow = 0; ow < OW; ++ow) {
                    const int64_t h0 = oh * s, w0 = ow * s;
                    if (is_max) {
                        T best = xp[h0 * W + w0];
                        int64_t bi = h0 * W + w0;
                        for (int64_t i = 0; i < k; ++i)
                            for (int64_t j = 0; j < k; ++j) {
                                const int64_t idx = (h0 + i) * W + w0 + j;
                                if (xp[idx] > best || std::isnan(xp[idx])) {
                                    best = xp[idx];
                                    bi = idx;
                                }
                            }
                        op[oh * OW + ow] = best;
                        arg[size_t(plane * OH * OW + oh * OW + ow)] = plane * H * W + bi;
                    } else {
                        T acc = 0;
                        for (int64_t i = 0; i < k; ++i)
                            for (int64_t j = 0; j < k; ++j) acc += xp[(h0 + i) * W + w0 + j];
                        op[oh * OW + ow] = acc / T(k * k);
                    }
                }
        }
    });
    detail::linear_rule<T>(out, x_in, [&](const TensorT<T>& t) {
        return is_max ? detail::take<T>(t, std::make_shared<const std::vector<int64_t>>(arg), out.shape()) : pool2d(t, k, s, false);
    });
    TT_TRACED(T, ({is_max ? "max_pool2d" : "avg_pool2d", detail::OpCode::Other, 0, 0, detail::make_key(k, s)}), ({x_in}), out,
              [=](const auto& i) { return pool2d(i[0], k, s, is_max); });
    if (any_requires_grad<T>({&x_in})) {
        TT_CHECK(!(detail::tracing() && is_max), "the gradient of max_pool2d depends on data in a way graph capture does not support; "
                 "use avg_pool2d or a strided convolution");
        Shape in_shape = x.shape();
        set_history<T>(out, is_max ? "MaxPool2dBackward" : "AvgPool2dBackward", {&x_in},
                       [=, arg = std::move(arg)](const TensorT<T>& g_in) -> Grads<T> {
            if (detail::composing()) {
                // Both are linear in g: scatter it back to the inputs that were read.
                if (is_max) return {detail::put_add(g_in, std::make_shared<const std::vector<int64_t>>(arg), in_shape)};
                auto idx = std::make_shared<std::vector<int64_t>>();
                for (int64_t plane = 0; plane < N * C; ++plane)
                    for (int64_t oh = 0; oh < OH; ++oh)
                        for (int64_t ow = 0; ow < OW; ++ow)
                            for (int64_t i = 0; i < k; ++i)
                                for (int64_t j = 0; j < k; ++j) idx->push_back((plane * H + oh * s + i) * W + ow * s + j);
                return {detail::put_add<T>(mul_scalar(g_in.unsqueeze(-1), T(1) / T(k * k)).expand({N, C, OH, OW, k * k}),
                                           idx, in_shape)};
            }
            const TensorT<T> g = g_in.contiguous();
            TensorT<T> gx = TensorT<T>::zeros(in_shape);
            if (is_max) {
                // Windows overlap only if stride < kernel; keep the scatter serial per plane.
                detail::parallel_for(0, N * C, 4, [&](int64_t b, int64_t e) {
                    for (int64_t plane = b; plane < e; ++plane)
                        for (int64_t i = plane * OH * OW; i < (plane + 1) * OH * OW; ++i)
                            gx.data()[arg[size_t(i)]] += g.data()[i];
                });
            } else {
                const T inv = T(1) / T(k * k);
                detail::parallel_for(0, N * C, 4, [&](int64_t b, int64_t e) {
                    for (int64_t plane = b; plane < e; ++plane)
                        for (int64_t oh = 0; oh < OH; ++oh)
                            for (int64_t ow = 0; ow < OW; ++ow) {
                                const T v = g.data()[(plane * OH + oh) * OW + ow] * inv;
                                T* gp = gx.data() + plane * H * W;
                                for (int64_t i = 0; i < k; ++i)
                                    for (int64_t j = 0; j < k; ++j) gp[(oh * s + i) * W + ow * s + j] += v;
                            }
                });
            }
            return {gx};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> max_pool2d(const TensorT<T>& x, int64_t k, int64_t s) { return pool2d(x, k, s, true); }
template <class T>
TensorT<T> avg_pool2d(const TensorT<T>& x, int64_t k, int64_t s) { return pool2d(x, k, s, false); }

// ---------------------------------------------------------------- embedding

template <class T>
TensorT<T> embedding(const TensorT<T>& weight, const std::vector<int64_t>& idx) {
    TT_CHECK(weight.dim() == 2, "embedding: weight must be [V, D]");
    const int64_t V = weight.size(0), D = weight.size(1), n = int64_t(idx.size());
    for (int64_t i : idx) TT_CHECK(i >= 0 && i < V, "embedding: index ", i, " out of range for ", V, " rows");
    const TensorT<T> w = dense(weight);
    TensorT<T> out = TensorT<T>::empty({n, D});
    for (int64_t r = 0; r < n; ++r)
        std::copy_n(w.data() + idx[size_t(r)] * D, D, out.data() + r * D);
    detail::linear_rule<T>(out, weight, [&](const TensorT<T>& t) { return embedding(t, idx); });
    TT_TRACED(T, ({"embedding", detail::OpCode::Other, 0, 0, detail::make_key(idx)}), ({weight}), out,
              [idx](const auto& i) { return embedding(i[0], idx); });
    if (any_requires_grad<T>({&weight}))
        set_history<T>(out, "EmbeddingBackward", {&weight}, [idx, V](const TensorT<T>& g) -> Grads<T> {
            return {index_add_rows(g, idx, V)};
        }, true);
    return out;
}

template <class T>
TensorT<T> index_add_rows(const TensorT<T>& src, const std::vector<int64_t>& idx, int64_t rows) {
    TT_CHECK(src.dim() == 2 && src.size(0) == int64_t(idx.size()), "index_add_rows: src must be [indices, D]");
    for (int64_t i : idx) TT_CHECK(i >= 0 && i < rows, "index_add_rows: index ", i, " out of range for ", rows, " rows");
    const int64_t D = src.size(1);
    const TensorT<T> g = dense(src);
    TensorT<T> out = TensorT<T>::zeros({rows, D});
    for (size_t r = 0; r < idx.size(); ++r) {
        T* dst = out.data() + idx[r] * D;
        const T* sp = g.data() + int64_t(r) * D;
        for (int64_t k = 0; k < D; ++k) dst[k] += sp[k];
    }
    out.impl_ptr()->factory_constant = false;
    detail::linear_rule<T>(out, src, [&](const TensorT<T>& t) { return index_add_rows(t, idx, rows); });
    TT_TRACED(T, ({"index_add_rows", detail::OpCode::Other, 0, 0, detail::make_key(idx, rows)}), ({src}), out,
              [idx, rows](const auto& i) { return index_add_rows(i[0], idx, rows); });
    if (any_requires_grad<T>({&src}))
        set_history<T>(out, "IndexAddRowsBackward", {&src}, [idx](const TensorT<T>& gg) -> Grads<T> {
            return {embedding(gg, idx)};
        }, true);
    return out;
}

#define TT_INST(T)                                                                                    \
    template TensorT<T> softmax(const TensorT<T>&, int64_t);                                          \
    template TensorT<T> log_softmax(const TensorT<T>&, int64_t);                                      \
    template TensorT<T> cross_entropy(const TensorT<T>&, const std::vector<int64_t>&, T);             \
    template TensorT<T> nll_loss(const TensorT<T>&, const std::vector<int64_t>&);                     \
    template TensorT<T> mse_loss(const TensorT<T>&, const TensorT<T>&);                               \
    template TensorT<T> binary_cross_entropy_with_logits(const TensorT<T>&, const TensorT<T>&);       \
    template TensorT<T> dropout(const TensorT<T>&, T, bool);                                          \
    template TensorT<T> layer_norm(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, T);       \
    template TensorT<T> max_pool2d(const TensorT<T>&, int64_t, int64_t);                              \
    template TensorT<T> avg_pool2d(const TensorT<T>&, int64_t, int64_t);                              \
    template TensorT<T> embedding(const TensorT<T>&, const std::vector<int64_t>&);                    \
    template TensorT<T> index_add_rows(const TensorT<T>&, const std::vector<int64_t>&, int64_t);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
