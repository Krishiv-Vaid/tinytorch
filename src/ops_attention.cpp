// Attention with an online softmax, rotary embeddings and RMSNorm.
//
// For one query with scores s_j, split the keys into tiles. After each tile keep
//     m = max of the scores so far
//     l = sum_j exp(s_j - m)
//     o = sum_j exp(s_j - m) v_j
// When a tile raises the maximum to m', multiply l and o by exp(m - m') first.
// At the end o / l is exactly softmax(s) v: m only shifts numerator and
// denominator by the same factor, and every exponent is <= 0, so nothing overflows.
//
// Backward keeps m and l and the output, and rebuilds P = exp(s - m) / l tile by
// tile. With dO the incoming gradient,
//     dS_ij = P_ij (dO_i . v_j - sum_k P_ik dO_i . v_k) = P_ij (dO_i . v_j - dO_i . o_i)
// where the last step uses o_i = sum_k P_ik v_k: the sum over all keys collapses
// to a dot product with the output, so a single pass over the tiles suffices.

#include <cmath>
#include <limits>
#include <map>
#include <mutex>

#include "instantiate.h"
#include "ops_common.h"
#include "tinytorch/gemm.h"

namespace tt {

using detail::Grads;

namespace {

template <class T>
T row_max(int64_t n, const T* x) {
    if constexpr (std::is_same_v<T, float>) return vec::kernels().max(n, x);
    T m = -std::numeric_limits<T>::infinity();
    for (int64_t i = 0; i < n; ++i) m = std::max(m, x[i]);
    return m;
}
template <class T>
double row_exp(int64_t n, T* x, T shift) {
    if constexpr (std::is_same_v<T, float>) return vec::kernels().exp_shift_sum(n, x, shift, x);
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += x[i] = std::exp(x[i] - shift);
    return s;
}

struct AttnGeom {
    int64_t B, H, Hk, Tq, Tk, D, qb, kb;
    bool causal;
    // Number of keys query i may see.
    int64_t visible(int64_t i) const { return causal ? std::min(Tk, i + 1 + (Tk - Tq)) : Tk; }
};

// Strided [B, H, T, D] operand.
template <class T>
struct View4 {
    const T* p;
    int64_t sb, sh, st, sd;
    explicit View4(const TensorT<T>& t)
        : p(t.data()), sb(t.strides()[0]), sh(t.strides()[1]), st(t.strides()[2]), sd(t.strides()[3]) {}
    const T* at(int64_t b, int64_t h, int64_t t) const { return p + b * sb + h * sh + t * st; }
};

// Scores of queries [q0, q1) against keys [k0, k1) into s (row stride kb), with
// hidden keys at -inf. Rows past the causal limit are cut by the caller.
template <class T>
void tile_scores(const AttnGeom& g, const View4<T>& q, const View4<T>& k, int64_t b, int64_t h, int64_t q0, int64_t q1,
                 int64_t k0, int64_t k1, const T* mask, T* s) {
    gemm_threads<T>(1, q1 - q0, k1 - k0, g.D, T(1.0 / std::sqrt(double(g.D))), q.at(b, h, q0), q.st, q.sd,
                    k.at(b, h / (g.H / g.Hk), k0), k.sd, k.st, T(0), s, g.kb, 1);
    if (mask)
        for (int64_t j = k0; j < k1; ++j)
            if (mask[j] == T(0))
                for (int64_t i = 0; i < q1 - q0; ++i) s[i * g.kb + j - k0] = -std::numeric_limits<T>::infinity();
}

template <class T>
AttnGeom check_attention(const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const AttentionOptions& opt,
                         const TensorT<T>& mask) {
    TT_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "attention: q, k and v must be [batch, heads, time, dim]");
    TT_CHECK(k.shape() == v.shape(), "attention: k ", to_string(k.shape()), " and v ", to_string(v.shape()), " differ");
    AttnGeom g{q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), opt.query_block, opt.key_block, opt.causal};
    TT_CHECK(k.size(0) == g.B && k.size(3) == g.D && g.D > 0, "attention: q ", to_string(q.shape()), " does not match k ",
             to_string(k.shape()));
    TT_CHECK(g.Hk > 0 && g.H % g.Hk == 0, "attention: ", g.Hk, " key heads do not divide ", g.H, " query heads");
    TT_CHECK(!g.causal || g.Tk >= g.Tq, "attention: causal attention needs at least as many keys as queries");
    TT_CHECK(g.qb > 0 && g.kb > 0, "attention: tile sizes must be positive");
    if (mask.defined())
        TT_CHECK((mask.shape() == Shape{g.B, g.Tk}), "attention: key_mask must be [batch, keys], got ", to_string(mask.shape()));
    g.kb = std::min(g.kb, std::max<int64_t>(g.Tk, 1));
    return g;
}

}  // namespace

template <class T>
TensorT<T> attention_reference(const TensorT<T>& q, const TensorT<T>& k_in, const TensorT<T>& v_in,
                               const AttentionOptions& opt, const TensorT<T>& mask) {
    const AttnGeom g = check_attention(q, k_in, v_in, opt, mask);
    auto spread = [&](const TensorT<T>& t) {
        if (g.Hk == g.H) return t;
        return t.unsqueeze(2).expand({g.B, g.Hk, g.H / g.Hk, g.Tk, g.D}).reshape({g.B, g.H, g.Tk, g.D});
    };
    const TensorT<T> k = spread(k_in), v = spread(v_in);
    TensorT<T> s = mul_scalar(matmul(q, k.mT()), T(1.0 / std::sqrt(double(g.D))));
    TensorT<T> hide = TensorT<T>::zeros({g.B, 1, g.Tq, g.Tk}), any = TensorT<T>::zeros({g.B, 1, g.Tq, 1});
    const TensorT<T> mc = mask.defined() ? mask.contiguous() : mask;
    for (int64_t b = 0; b < g.B; ++b)
        for (int64_t i = 0; i < g.Tq; ++i)
            for (int64_t j = 0; j < g.Tk; ++j) {
                const bool see = j < g.visible(i) && (!mc.defined() || mc.data()[b * g.Tk + j] != T(0));
                hide.data()[(b * g.Tq + i) * g.Tk + j] = see ? T(0) : T(1);
                if (see) any.data()[b * g.Tq + i] = T(1);
            }
    // Rows with no visible key are given finite scores, then zeroed.
    const TensorT<T> fill = where(any, TensorT<T>::scalar(-std::numeric_limits<T>::infinity()), TensorT<T>::scalar(T(0)));
    s = where(hide, fill, s);
    return where(any, matmul(softmax(s, -1), v), TensorT<T>::scalar(T(0)));
}

template <class T>
TensorT<T> attention(const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const AttentionOptions& opt,
                     const TensorT<T>& mask_in) {
    const AttnGeom g = check_attention(q, k, v, opt, mask_in);
    const TensorT<T> mask = mask_in.defined() ? mask_in.detach().contiguous() : mask_in;
    TensorT<T> out = TensorT<T>::zeros({g.B, g.H, g.Tq, g.D});
    struct Stats {
        std::vector<T> m;       // running maximum per query
        std::vector<double> l;  // running normaliser per query
    };
    auto st = std::make_shared<Stats>();
    st->m.assign(size_t(g.B * g.H * g.Tq), -std::numeric_limits<T>::infinity());
    st->l.assign(size_t(g.B * g.H * g.Tq), 0.0);
    const View4<T> vq(q), vk(k), vv(v);
    const int64_t blocks = (g.Tq + g.qb - 1) / g.qb;

    detail::parallel_for(0, g.B * g.H * blocks, 1, [&](int64_t u0, int64_t u1) {
        ScratchMark scratch;
        T* s = scratch.arena().template allocate_array<T>(size_t(g.qb * g.kb));
        for (int64_t u = u0; u < u1; ++u) {
            const int64_t b = u / (g.H * blocks), h = u / blocks % g.H, q0 = u % blocks * g.qb, q1 = std::min(g.Tq, q0 + g.qb);
            T* o = out.data() + ((b * g.H + h) * g.Tq + q0) * g.D;
            T* m = st->m.data() + (b * g.H + h) * g.Tq + q0;
            double* l = st->l.data() + (b * g.H + h) * g.Tq + q0;
            const T* mk = mask.defined() ? mask.data() + b * g.Tk : nullptr;
            const int64_t k_end = g.Tq ? g.visible(q1 - 1) : 0;
            for (int64_t k0 = 0; k0 < k_end; k0 += g.kb) {
                const int64_t k1 = std::min(k_end, k0 + g.kb), nk = k1 - k0;
                tile_scores(g, vq, vk, b, h, q0, q1, k0, k1, mk, s);
                for (int64_t i = 0; i < q1 - q0; ++i) {
                    T* r = s + i * g.kb;
                    const int64_t n = std::clamp<int64_t>(g.visible(q0 + i) - k0, 0, nk);
                    const T mx = row_max(n, r);
                    if (n == 0 || mx == -std::numeric_limits<T>::infinity()) {
                        std::fill_n(r, nk, T(0));
                        continue;
                    }
                    if (mx > m[i]) {
                        const T f = std::exp(m[i] - mx);  // 0 on the first tile (m = -inf)
                        l[i] *= double(f);
                        for (int64_t d = 0; d < g.D; ++d) o[i * g.D + d] *= f;
                        m[i] = mx;
                    }
                    l[i] += row_exp(n, r, m[i]);
                    std::fill(r + n, r + nk, T(0));
                }
                gemm_threads<T>(1, q1 - q0, g.D, nk, T(1), s, g.kb, 1, vv.at(b, h / (g.H / g.Hk), k0), vv.st, vv.sd, T(1), o,
                                g.D, 1);
            }
            for (int64_t i = 0; i < q1 - q0; ++i)
                if (l[i] > 0) {
                    const T inv = T(1.0 / l[i]);
                    for (int64_t d = 0; d < g.D; ++d) o[i * g.D + d] *= inv;
                }
        }
    });

    if (any_requires_grad<T>({&q, &k, &v})) {
        Saved<T> sq(q), sk(k), sv(v), sm(mask);
        const detail::SavedOutput<T> so(out);
        const bool rq = q.requires_grad(), rk = k.requires_grad(), rv = v.requires_grad();
        set_history<T>(out, "AttentionBackward", {&q, &k, &v}, [=](const TensorT<T>& go_in) -> Grads<T> {
            const TensorT<T> qv = sq.get(), kv = sk.get(), v_v = sv.get(), km = sm.get();
            if (GradMode::enabled())
                return detail::vjp_by_composition<T>(go_in, {qv, kv, v_v},
                                                     [&] { return attention_reference(qv, kv, v_v, opt, km); });
            const TensorT<T> go = go_in.contiguous(), ov = so.get();
            TensorT<T> gq, gk, gv;
            if (rq) gq = TensorT<T>::zeros(qv.shape());
            if (rk) gk = TensorT<T>::zeros(kv.shape());
            if (rv) gv = TensorT<T>::zeros(kv.shape());
            const View4<T> wq(qv), wk(kv), wv(v_v);
            const int64_t share = g.H / g.Hk;
            const T scale = T(1.0 / std::sqrt(double(g.D)));
            // Query heads that share a key head write to the same gk, gv: one task per key head.
            detail::parallel_for(0, g.B * g.Hk, 1, [&](int64_t u0, int64_t u1) {
                ScratchMark scratch;
                T* p = scratch.arena().template allocate_array<T>(size_t(g.qb * g.kb));
                T* ds = scratch.arena().template allocate_array<T>(size_t(g.qb * g.kb));
                T* c = scratch.arena().template allocate_array<T>(size_t(g.qb));
                for (int64_t u = u0; u < u1; ++u)
                    for (int64_t hh = 0; hh < share; ++hh) {
                        const int64_t b = u / g.Hk, h = u % g.Hk * share + hh;
                        const T* mk = km.defined() ? km.data() + b * g.Tk : nullptr;
                        for (int64_t q0 = 0; q0 < g.Tq; q0 += g.qb) {
                            const int64_t q1 = std::min(g.Tq, q0 + g.qb), nq = q1 - q0, row = (b * g.H + h) * g.Tq + q0;
                            const T* dO = go.data() + row * g.D;
                            const T* O = ov.data() + row * g.D;
                            for (int64_t i = 0; i < nq; ++i) {
                                double a = 0;
                                for (int64_t d = 0; d < g.D; ++d) a += double(dO[i * g.D + d]) * double(O[i * g.D + d]);
                                c[i] = T(a);
                            }
                            const int64_t k_end = g.visible(q1 - 1);
                            for (int64_t k0 = 0; k0 < k_end; k0 += g.kb) {
                                const int64_t k1 = std::min(k_end, k0 + g.kb), nk = k1 - k0, kpos = (u * g.Tk + k0) * g.D;
                                tile_scores(g, wq, wk, b, h, q0, q1, k0, k1, mk, p);
                                for (int64_t i = 0; i < nq; ++i) {
                                    const int64_t n = std::clamp<int64_t>(g.visible(q0 + i) - k0, 0, nk);
                                    const double li = st->l[size_t(row + i)];
                                    T* r = p + i * g.kb;
                                    if (li > 0) {
                                        row_exp(n, r, st->m[size_t(row + i)]);
                                        const T inv = T(1.0 / li);
                                        for (int64_t j = 0; j < n; ++j) r[j] *= inv;
                                        std::fill(r + n, r + nk, T(0));
                                    } else {
                                        std::fill_n(r, nk, T(0));
                                    }
                                }
                                if (rv)
                                    gemm_threads<T>(1, nk, g.D, nq, T(1), p, 1, g.kb, dO, g.D, 1, T(1), gv.data() + kpos, g.D, 1);
                                if (!rq && !rk) continue;
                                gemm_threads<T>(1, nq, nk, g.D, T(1), dO, g.D, 1, wv.at(b, u % g.Hk, k0), wv.sd, wv.st, T(0), ds,
                                                g.kb, 1);
                                for (int64_t i = 0; i < nq; ++i)
                                    for (int64_t j = 0; j < nk; ++j)
                                        ds[i * g.kb + j] = scale * p[i * g.kb + j] * (ds[i * g.kb + j] - c[i]);
                                if (rq)
                                    gemm_threads<T>(1, nq, g.D, nk, T(1), ds, g.kb, 1, wk.at(b, u % g.Hk, k0), wk.st, wk.sd, T(1),
                                                    gq.data() + row * g.D, g.D, 1);
                                if (rk)
                                    gemm_threads<T>(1, nk, g.D, nq, T(1), ds, 1, g.kb, wq.at(b, h, q0), wq.st, wq.sd, T(1),
                                                    gk.data() + kpos, g.D, 1);
                            }
                        }
                    }
            });
            return {gq, gk, gv};
        }, true);
        so.attach(out);
    }
    return out;
}

// ---------------------------------------------------------------- rotary embedding

namespace {

struct Angles {
    int64_t rows = 0;
    std::vector<double> cos, sin;  // [rows, D / 2]
};

std::shared_ptr<const Angles> rotary_angles(int64_t D, double base, int64_t rows) {
    static std::mutex mu;
    static auto* cache = new std::map<std::pair<int64_t, double>, std::shared_ptr<const Angles>>();
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = (*cache)[{D, base}];
    if (!slot || slot->rows < rows) {
        auto a = std::make_shared<Angles>();
        a->rows = std::max<int64_t>(rows, slot ? 2 * slot->rows : 64);
        const int64_t half = D / 2;
        for (int64_t t = 0; t < a->rows; ++t)
            for (int64_t i = 0; i < half; ++i) {
                const double w = double(t) * std::pow(base, -2.0 * double(i) / double(D));
                a->cos.push_back(std::cos(w));
                a->sin.push_back(std::sin(w));
            }
        slot = a;
    }
    return slot;
}

template <class T>
TensorT<T> rotate(const TensorT<T>& x_in, int64_t offset, double base, bool inverse) {
    TT_CHECK(x_in.dim() >= 2, "rotary: input must be [..., time, dim]");
    const int64_t D = x_in.size(-1), Tn = x_in.size(-2), half = D / 2;
    TT_CHECK(D > 0 && D % 2 == 0, "rotary: dim must be even, got ", D);
    TT_CHECK(offset >= 0, "rotary: negative offset");
    const auto a = rotary_angles(D, base, offset + Tn);
    const TensorT<T> x = x_in.detach().contiguous();
    TensorT<T> out = TensorT<T>::empty(x.shape());
    std::vector<T> cs(size_t(Tn * half)), sn(size_t(Tn * half));
    for (size_t i = 0; i < cs.size(); ++i) {
        cs[i] = T(a->cos[size_t(offset * half) + i]);
        sn[i] = T(inverse ? -a->sin[size_t(offset * half) + i] : a->sin[size_t(offset * half) + i]);
    }
    detail::parallel_for(0, Tn ? x.numel() / D : 0, std::max<int64_t>(1, 16384 / D), [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const T* xp = x.data() + r * D;
            T* o = out.data() + r * D;
            const T* c = cs.data() + r % Tn * half;
            const T* s = sn.data() + r % Tn * half;
            for (int64_t i = 0; i < half; ++i) o[i] = xp[i] * c[i] - xp[i + half] * s[i];
            for (int64_t i = 0; i < half; ++i) o[i + half] = xp[i + half] * c[i] + xp[i] * s[i];
        }
    });
    if (any_requires_grad<T>({&x_in}))  // a rotation: the adjoint is the inverse rotation
        set_history<T>(out, "RotaryBackward", {&x_in}, [=](const TensorT<T>& g) -> Grads<T> {
            return {rotate(g, offset, base, !inverse)};
        }, true);
    return out;
}

}  // namespace

template <class T>
TensorT<T> rotary(const TensorT<T>& x, int64_t offset, double base) { return rotate(x, offset, base, false); }

// ---------------------------------------------------------------- RMSNorm

template <class T>
TensorT<T> rms_norm(const TensorT<T>& x_in, const TensorT<T>& w, T eps) {
    TT_CHECK(x_in.dim() >= 1, "rms_norm: zero-dimensional input");
    const int64_t D = x_in.size(-1);
    if (w.defined()) TT_CHECK(w.shape() == Shape{D}, "rms_norm: weight must be [", D, "]");
    const TensorT<T> x = x_in.contiguous(), wc = w.defined() ? w.contiguous() : w;
    const int64_t rows = D ? x.numel() / D : 0, grain = std::max<int64_t>(1, 8192 / std::max<int64_t>(D, 1));
    TensorT<T> out = TensorT<T>::empty(x.shape());
    auto inv = std::make_shared<std::vector<T>>(static_cast<size_t>(rows));
    auto dot = [D](const T* a, const T* b) {
        if constexpr (std::is_same_v<T, float>) return vec::kernels().dot(D, a, b);
        double s = 0;
        for (int64_t i = 0; i < D; ++i) s += a[i] * b[i];
        return s;
    };
    detail::parallel_for(0, rows, grain, [&](int64_t b, int64_t e) {
        for (int64_t r = b; r < e; ++r) {
            const T* xp = x.data() + r * D;
            T* o = out.data() + r * D;
            const T s = (*inv)[size_t(r)] = T(1.0 / std::sqrt(dot(xp, xp) / double(D) + double(eps)));
            if (wc.defined())
                for (int64_t i = 0; i < D; ++i) o[i] = xp[i] * s * wc.data()[i];
            else
                for (int64_t i = 0; i < D; ++i) o[i] = xp[i] * s;
        }
    });
    if (any_requires_grad<T>({&x_in, &w})) {
        Saved<T> sx(x_in), sw(w);
        const bool rx = x_in.requires_grad(), rw = w.defined() && w.requires_grad();
        set_history<T>(out, "RmsNormBackward", {&x_in, &w}, [=](const TensorT<T>& g_in) -> Grads<T> {
            const TensorT<T> xx = sx.get(), ww = sw.get();
            if (GradMode::enabled())
                return detail::vjp_by_composition<T>(g_in, {xx, ww}, [&] {
                    const TensorT<T> h = div(xx, sqrt(add_scalar(mean(square(xx), {-1}, true), eps)));
                    return ww.defined() ? mul(h, ww) : h;
                });
            const TensorT<T> g = g_in.contiguous(), xd = xx.contiguous(), wd = ww.defined() ? ww.contiguous() : ww;
            TensorT<T> gx, gw;
            if (rx) {
                // y = x s w with s = (|x|^2 / D + eps)^(-1/2): dx = s (g w - x s^2 (x . g w) / D)
                gx = TensorT<T>::empty(xd.shape());
                detail::parallel_for(0, rows, grain, [&](int64_t b, int64_t e) {
                    for (int64_t r = b; r < e; ++r) {
                        const T* gp = g.data() + r * D;
                        const T* xp = xd.data() + r * D;
                        T* o = gx.data() + r * D;
                        if (wd.defined())
                            for (int64_t i = 0; i < D; ++i) o[i] = gp[i] * wd.data()[i];
                        else
                            std::copy_n(gp, D, o);
                        const T s = (*inv)[size_t(r)], k = T(dot(xp, o) / double(D)) * s * s;
                        for (int64_t i = 0; i < D; ++i) o[i] = s * (o[i] - k * xp[i]);
                    }
                });
            }
            if (rw) {
                std::vector<double> acc(static_cast<size_t>(D), 0.0);
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t i = 0; i < D; ++i)
                        acc[size_t(i)] += double(g.data()[r * D + i] * xd.data()[r * D + i] * (*inv)[size_t(r)]);
                gw = TensorT<T>::empty({D});
                for (int64_t i = 0; i < D; ++i) gw.data()[i] = T(acc[size_t(i)]);
            }
            return {gx, gw};
        }, true);
    }
    return out;
}

#define TT_INST(T)                                                                                                   \
    template TensorT<T> attention(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, const AttentionOptions&,  \
                                  const TensorT<T>&);                                                                \
    template TensorT<T> attention_reference(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&,                 \
                                            const AttentionOptions&, const TensorT<T>&);                             \
    template TensorT<T> rotary(const TensorT<T>&, int64_t, double);                                                  \
    template TensorT<T> rms_norm(const TensorT<T>&, const TensorT<T>&, T);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
