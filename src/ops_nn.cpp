// Neural-network functions with fused forward/backward kernels: softmax,
// log_softmax, losses, dropout, layer_norm, conv2d (im2col + gemm), pooling
// and embedding.

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "instantiate.h"
#include "ops_common.h"
#include "tinytorch/gemm.h"
#include "tinytorch/random.h"

namespace tt {

using detail::Grads;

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
    if (any_requires_grad<T>({&a})) {
        const detail::SavedOutput<T> sy(out);
        set_history<T>(out, log ? "LogSoftmaxBackward" : "SoftmaxBackward", {&a},
                       [sy, dim, log](const TensorT<T>& g) -> Grads<T> {
            const TensorT<T> yv = sy.get();
            if (GradMode::enabled()) {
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
        sy.attach(out);
    }
    return out;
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
    const TensorT<T> x = logits.contiguous();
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
    if (any_requires_grad<T>({&logits})) {
        set_history<T>(out, "CrossEntropyBackward", {&logits},
                       [probs, targets, eps, N, C, sl = Saved<T>(logits)](const TensorT<T>& g) -> Grads<T> {
            if (GradMode::enabled()) {
                TensorT<T> q = TensorT<T>::full({N, C}, eps / T(C));
                for (int64_t i = 0; i < N; ++i) q.data()[i * C + targets[size_t(i)]] += T(1) - eps;
                return {mul(mul_scalar(g, T(1) / T(N)), sub(softmax(sl.get(), 1), q))};
            }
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
    if (any_requires_grad<T>({&logp})) {
        set_history<T>(out, "NllLossBackward", {&logp}, [targets, N, C](const TensorT<T>& g) -> Grads<T> {
            TensorT<T> mask = TensorT<T>::zeros({N, C});
            for (int64_t i = 0; i < N; ++i) mask.data()[i * C + targets[size_t(i)]] = T(-1) / T(N);
            return {mul(g, mask)};
        }, true);
    }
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
    TensorT<T> out = mean(l);
    if (any_requires_grad<T>({&x, &t})) {
        Saved<T> sx(x), st(t);
        const bool rx = x.requires_grad(), rt = t.requires_grad();
        const int64_t n = x.numel();
        out = TensorT<T>::scalar(out.item());
        set_history<T>(out, "BCEWithLogitsBackward", {&x, &t}, [=](const TensorT<T>& g) -> Grads<T> {
            TensorT<T> gx, gt;
            if (GradMode::enabled()) {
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
    TensorT<T> mask = TensorT<T>::empty(a.shape());
    std::bernoulli_distribution keep(1.0 - double(p));
    const T scale = T(1) / (T(1) - p);
    auto& gen = generator();
    for (int64_t i = 0; i < mask.numel(); ++i) mask.data()[i] = keep(gen) ? scale : T(0);
    TensorT<T> out = detail::binary_map(a, mask, [](T x, T m) { return x * m; });
    if (any_requires_grad<T>({&a}))
        set_history<T>(out, "DropoutBackward", {&a}, [mask](const TensorT<T>& g) -> Grads<T> {
            return {mul(g, mask)};
        }, true);
    return out;
}

// ---------------------------------------------------------------- double backward of fused ops

namespace {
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
}  // namespace

// ---------------------------------------------------------------- layer norm

template <class T>
TensorT<T> layer_norm(const TensorT<T>& x_in, const TensorT<T>& w, const TensorT<T>& b, T eps) {
    TT_CHECK(x_in.dim() >= 1, "layer_norm: zero-dimensional input");
    const int64_t D = x_in.size(-1);
    if (w.defined()) TT_CHECK(w.shape() == Shape{D}, "layer_norm: weight must be [", D, "]");
    if (b.defined()) TT_CHECK(b.shape() == Shape{D}, "layer_norm: bias must be [", D, "]");
    const TensorT<T> x = x_in.contiguous();
    const int64_t rows = x.numel() / std::max<int64_t>(D, 1);
    TensorT<T> out = TensorT<T>::empty(x.shape());
    TensorT<T> xhat = TensorT<T>::empty(x.shape());
    std::vector<T> rstd(static_cast<size_t>(rows));
    const TensorT<T> wc = w.defined() ? w.contiguous() : TensorT<T>();
    const TensorT<T> bc = b.defined() ? b.contiguous() : TensorT<T>();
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
    if (any_requires_grad<T>({&x_in, &w, &b})) {
        const bool rx = x_in.requires_grad(), rw = w.defined() && w.requires_grad(), rb = b.defined() && b.requires_grad();
        Saved<T> sw(w), sxi(x_in), sb(b);
        set_history<T>(out, "LayerNormBackward", {&x_in, &w, &b},
                       [=, rstd = std::move(rstd)](const TensorT<T>& g_in) -> Grads<T> {
            if (GradMode::enabled()) {
                const TensorT<T> xx = sxi.get(), ww = sw.get(), bb = sb.get();
                return vjp_by_composition<T>(g_in, {xx, ww, bb}, [&] {
                    TensorT<T> h = sub(xx, mean(xx, {-1}, true));
                    h = div(h, sqrt(add_scalar(mean(square(h), {-1}, true), eps)));
                    if (ww.defined()) h = mul(h, ww);
                    return bb.defined() ? add(h, bb) : h;
                });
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

// ---------------------------------------------------------------- conv2d

namespace {

struct ConvGeom {
    int64_t N, C, H, W, O, KH, KW, S, P, OH, OW;
    int64_t ckk() const { return C * KH * KW; }
    int64_t l() const { return OH * OW; }
};

// cols[(c, i, j), (oh, ow)] = x[c, oh*S - P + i, ow*S - P + j] (0 outside).
template <class T>
void im2col(const T* x, const ConvGeom& g, T* cols) {
    const int64_t L = g.l();
    for (int64_t c = 0; c < g.C; ++c)
        for (int64_t i = 0; i < g.KH; ++i)
            for (int64_t j = 0; j < g.KW; ++j) {
                T* row = cols + ((c * g.KH + i) * g.KW + j) * L;
                // Output columns whose input column lies inside the image.
                const int64_t ow_lo = std::clamp<int64_t>((g.P - j + g.S - 1) / g.S, 0, g.OW);
                const int64_t ow_hi = std::clamp<int64_t>((g.W + g.P - j + g.S - 1) / g.S, ow_lo, g.OW);
                for (int64_t oh = 0; oh < g.OH; ++oh) {
                    const int64_t ih = oh * g.S - g.P + i;
                    T* r = row + oh * g.OW;
                    if (ih < 0 || ih >= g.H) {
                        std::fill(r, r + g.OW, T(0));
                        continue;
                    }
                    const T* src = x + (c * g.H + ih) * g.W - g.P + j;
                    std::fill(r, r + ow_lo, T(0));
                    if (g.S == 1) std::copy(src + ow_lo, src + ow_hi, r + ow_lo);
                    else
                        for (int64_t ow = ow_lo; ow < ow_hi; ++ow) r[ow] = src[ow * g.S];
                    std::fill(r + ow_hi, r + g.OW, T(0));
                }
            }
}

// x[c, ih, iw] += cols[...] (adjoint of im2col).
template <class T>
void col2im(const T* cols, const ConvGeom& g, T* x) {
    const int64_t L = g.l();
    for (int64_t c = 0; c < g.C; ++c)
        for (int64_t i = 0; i < g.KH; ++i)
            for (int64_t j = 0; j < g.KW; ++j) {
                const T* row = cols + ((c * g.KH + i) * g.KW + j) * L;
                const int64_t ow_lo = std::clamp<int64_t>((g.P - j + g.S - 1) / g.S, 0, g.OW);
                const int64_t ow_hi = std::clamp<int64_t>((g.W + g.P - j + g.S - 1) / g.S, ow_lo, g.OW);
                for (int64_t oh = 0; oh < g.OH; ++oh) {
                    const int64_t ih = oh * g.S - g.P + i;
                    if (ih < 0 || ih >= g.H) continue;
                    T* dst = x + (c * g.H + ih) * g.W - g.P + j;
                    const T* r = row + oh * g.OW;
                    for (int64_t ow = ow_lo; ow < ow_hi; ++ow) dst[ow * g.S] += r[ow];
                }
            }
}

// Per-thread workspace for im2col columns.
template <class T>
T* cols_buffer(size_t n) {
    struct Buf {
        T* p = nullptr;
        size_t cap = 0;
        ~Buf() { aligned_free_bytes(p); }
    };
    thread_local Buf buf;
    if (buf.cap < n) {
        aligned_free_bytes(buf.p);
        buf.p = static_cast<T*>(aligned_alloc_bytes(n * sizeof(T)));
        buf.cap = n;
    }
    return buf.p;
}

}  // namespace

template <class T>
TensorT<T> conv2d(const TensorT<T>& x_in, const TensorT<T>& w_in, const TensorT<T>& bias, int64_t stride,
                  int64_t padding) {
    TT_CHECK(x_in.dim() == 4, "conv2d: input must be [N, C, H, W], got ", to_string(x_in.shape()));
    TT_CHECK(w_in.dim() == 4, "conv2d: weight must be [O, C, kh, kw], got ", to_string(w_in.shape()));
    TT_CHECK(x_in.size(1) == w_in.size(1), "conv2d: input has ", x_in.size(1), " channels, weight expects ",
             w_in.size(1));
    TT_CHECK(stride >= 1 && padding >= 0, "conv2d: invalid stride/padding");
    ConvGeom g{x_in.size(0), x_in.size(1), x_in.size(2), x_in.size(3), w_in.size(0), w_in.size(2), w_in.size(3),
               stride, padding, 0, 0};
    g.OH = (g.H + 2 * g.P - g.KH) / g.S + 1;
    g.OW = (g.W + 2 * g.P - g.KW) / g.S + 1;
    // Checked on the sizes themselves: (H + 2P - KH) / S rounds -1 / 2 up to 0.
    TT_CHECK(g.KH > 0 && g.KW > 0 && g.H + 2 * g.P >= g.KH && g.W + 2 * g.P >= g.KW,
             "conv2d: kernel larger than padded input");
    if (bias.defined()) TT_CHECK(bias.shape() == Shape{g.O}, "conv2d: bias must be [", g.O, "]");
    const TensorT<T> x = x_in.contiguous(), w = w_in.contiguous();
    const TensorT<T> bc = bias.defined() ? bias.contiguous() : TensorT<T>();
    TensorT<T> out = TensorT<T>::empty({g.N, g.O, g.OH, g.OW});
    const int64_t CKK = g.ckk(), L = g.l();

    const bool batch_parallel = g.N >= num_threads();
    auto forward_one = [&](int64_t n, int threads) {
        T* cols = cols_buffer<T>(size_t(CKK * L));
        im2col(x.data() + n * g.C * g.H * g.W, g, cols);
        T* o = out.data() + n * g.O * L;
        T beta = T(0);
        if (bc.defined()) {
            for (int64_t oc = 0; oc < g.O; ++oc) std::fill(o + oc * L, o + (oc + 1) * L, bc.data()[oc]);
            beta = T(1);
        }
        gemm_threads<T>(threads, g.O, L, CKK, T(1), w.data(), CKK, 1, cols, L, 1, beta, o, L, 1);
    };
    if (batch_parallel) {
        detail::parallel_for(0, g.N, 1, [&](int64_t b, int64_t e) {
            for (int64_t n = b; n < e; ++n) forward_one(n, 1);
        });
    } else {
        for (int64_t n = 0; n < g.N; ++n) forward_one(n, num_threads());
    }

    if (any_requires_grad<T>({&x_in, &w_in, &bias})) {
        const bool rx = x_in.requires_grad(), rw = w_in.requires_grad(), rb = bias.defined() && bias.requires_grad();
        Saved<T> sx(x), sw(w), sxi(x_in), swi(w_in), sbi(bias);
        set_history<T>(out, "Conv2dBackward", {&x_in, &w_in, &bias}, [=](const TensorT<T>& g_in) -> Grads<T> {
            if (GradMode::enabled()) {
                const TensorT<T> xx = sxi.get(), ww = swi.get(), bb = sbi.get();
                return vjp_by_composition<T>(g_in, {xx, ww, bb}, [&] {
                    // y = W @ im2col(x), with im2col as a differentiable gather.
                    auto idx = std::make_shared<std::vector<int64_t>>();
                    idx->reserve(size_t(g.N * CKK * L));
                    for (int64_t n = 0; n < g.N; ++n)
                        for (int64_t c = 0; c < g.C; ++c)
                            for (int64_t i = 0; i < g.KH; ++i)
                                for (int64_t j = 0; j < g.KW; ++j)
                                    for (int64_t oh = 0; oh < g.OH; ++oh)
                                        for (int64_t ow = 0; ow < g.OW; ++ow) {
                                            const int64_t h = oh * g.S - g.P + i, v = ow * g.S - g.P + j;
                                            const bool in = h >= 0 && h < g.H && v >= 0 && v < g.W;
                                            idx->push_back(in ? ((n * g.C + c) * g.H + h) * g.W + v : -1);
                                        }
                    TensorT<T> y = matmul(ww.reshape({g.O, CKK}), detail::take<T>(xx, idx, {g.N, CKK, L}));
                    y = y.reshape({g.N, g.O, g.OH, g.OW});
                    return bb.defined() ? add(y, bb.reshape({g.O, 1, 1})) : y;
                });
            }
            const TensorT<T> go = g_in.contiguous();
            const TensorT<T> xv = sx.get(), wv = sw.get();
            TensorT<T> gx, gw, gb;
            if (rx) gx = TensorT<T>::zeros({g.N, g.C, g.H, g.W});
            const int nt = batch_parallel ? std::max(1, num_threads()) : 1;
            std::vector<TensorT<T>> gw_parts;
            if (rw)
                for (int t = 0; t < nt; ++t) gw_parts.push_back(TensorT<T>::zeros({g.O, CKK}));
            auto backward_one = [&](int64_t n, int threads, int slot) {
                const T* gn = go.data() + n * g.O * L;
                T* cols = cols_buffer<T>(size_t(CKK * L));
                if (rw) {
                    im2col(xv.data() + n * g.C * g.H * g.W, g, cols);
                    // gW += g[n] (O x L) @ cols^T (L x CKK)
                    gemm_threads<T>(threads, g.O, CKK, L, T(1), gn, L, 1, cols, 1, L, T(1),
                                    gw_parts[size_t(slot)].data(), CKK, 1);
                }
                if (rx) {
                    // gcols = W^T (CKK x O) @ g[n] (O x L), then scatter back to the image.
                    gemm_threads<T>(threads, CKK, L, g.O, T(1), wv.data(), 1, CKK, gn, L, 1, T(0), cols, L, 1);
                    col2im(cols, g, gx.data() + n * g.C * g.H * g.W);
                }
            };
            if (batch_parallel) {
                detail::parallel_for(0, g.N, 1, [&](int64_t b, int64_t e) {
                    const int slot = detail::thread_id();
                    for (int64_t n = b; n < e; ++n) backward_one(n, 1, slot);
                });
            } else {
                for (int64_t n = 0; n < g.N; ++n) backward_one(n, num_threads(), 0);
            }
            if (rw) {
                gw = gw_parts[0];
                for (size_t t = 1; t < gw_parts.size(); ++t) gw.add_(gw_parts[t]);
                gw = gw.view({g.O, g.C, g.KH, g.KW});
            }
            if (rb) gb = sum(go, {0, 2, 3});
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
    const TensorT<T> x = x_in.contiguous();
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
                                if (xp[idx] > best) {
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
    if (any_requires_grad<T>({&x_in})) {
        Shape in_shape = x.shape();
        set_history<T>(out, is_max ? "MaxPool2dBackward" : "AvgPool2dBackward", {&x_in},
                       [=, arg = std::move(arg)](const TensorT<T>& g_in) -> Grads<T> {
            if (GradMode::enabled()) {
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
    const TensorT<T> w = weight.contiguous();
    TensorT<T> out = TensorT<T>::empty({n, D});
    for (int64_t r = 0; r < n; ++r)
        std::copy_n(w.data() + idx[size_t(r)] * D, D, out.data() + r * D);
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
    const TensorT<T> g = src.contiguous();
    TensorT<T> out = TensorT<T>::zeros({rows, D});
    for (size_t r = 0; r < idx.size(); ++r) {
        T* dst = out.data() + idx[r] * D;
        const T* sp = g.data() + int64_t(r) * D;
        for (int64_t k = 0; k < D; ++k) dst[k] += sp[k];
    }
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
    template TensorT<T> conv2d(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, int64_t, int64_t); \
    template TensorT<T> max_pool2d(const TensorT<T>&, int64_t, int64_t);                              \
    template TensorT<T> avg_pool2d(const TensorT<T>&, int64_t, int64_t);                              \
    template TensorT<T> embedding(const TensorT<T>&, const std::vector<int64_t>&);                    \
    template TensorT<T> index_add_rows(const TensorT<T>&, const std::vector<int64_t>&, int64_t);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
