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
//
// Forward tangents and the second-order products follow the same pattern, so
// attention costs O(T) memory in forward mode, in forward-over-reverse and in
// reverse-over-reverse too. Only a third derivative builds the [Tq, Tk] matrix.

#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <optional>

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

template <class T>
TensorT<T> dense(const TensorT<T>& t) {
    if (!t.defined()) return t;
    detail::RawScope raw;
    return t.contiguous();
}

struct AttnGeom {
    int64_t B, H, Hk, Tq, Tk, D, qb, kb;
    bool causal;
    // Query blocks per task: small problems are not worth waking threads for.
    int64_t grain() const { return std::max<int64_t>(1, 32768 / std::max<int64_t>(1, std::min(qb, Tq) * Tk * D)); }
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
    const TensorT<T> mc = dense(mask);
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

// ---- kernels: O(tile) scratch per thread, never a [Tq, Tk] matrix

namespace {

template <class T>
TensorT<T> fresh_zeros(const Shape& s) {
    TensorT<T> t = TensorT<T>::zeros(s);
    t.impl_ptr()->factory_constant = false;
    return t;
}

// Output and, per query, the pair (m, 1 / l) that lets any tile of P be rebuilt
// later; 1 / l is 0 for a query that sees no key. [B, H, Tq, 2].
template <class T>
struct Attended {
    TensorT<T> out, stats;
};

template <class T>
Attended<T> attention_kernel(const AttnGeom& g, const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const TensorT<T>& mask) {
    TensorT<T> out = fresh_zeros<T>({g.B, g.H, g.Tq, g.D}), stats = TensorT<T>::empty({g.B, g.H, g.Tq, 2});
    const View4<T> vq(q), vk(k), vv(v);
    const int64_t blocks = (g.Tq + g.qb - 1) / g.qb;
    detail::parallel_for(0, g.B * g.H * blocks, g.grain(), [&](int64_t u0, int64_t u1) {
        ScratchMark scratch;
        T* s = scratch.arena().template allocate_array<T>(size_t(g.qb * g.kb));
        T* m = scratch.arena().template allocate_array<T>(size_t(g.qb));            // running maximum
        double* l = scratch.arena().template allocate_array<double>(size_t(g.qb));  // running normaliser
        for (int64_t u = u0; u < u1; ++u) {
            const int64_t b = u / (g.H * blocks), h = u / blocks % g.H, q0 = u % blocks * g.qb, q1 = std::min(g.Tq, q0 + g.qb);
            const int64_t row = (b * g.H + h) * g.Tq + q0;
            T* o = out.data() + row * g.D;
            std::fill_n(m, q1 - q0, -std::numeric_limits<T>::infinity());
            std::fill_n(l, q1 - q0, 0.0);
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
            for (int64_t i = 0; i < q1 - q0; ++i) {
                const T inv = l[i] > 0 ? T(1.0 / l[i]) : l[i] == 0.0 ? T(0) : T(l[i]);  // NaN scores stay NaN
                stats.data()[2 * (row + i)] = m[i];
                stats.data()[2 * (row + i) + 1] = inv;
                if (inv != T(0))
                    for (int64_t d = 0; d < g.D; ++d) o[i * g.D + d] *= inv;
            }
        }
    });
    return {out, stats};
}

// Rows [q0, q1) x [k0, k1) of the attention matrix P into p (row stride kb).
template <class T>
void tile_probs(const AttnGeom& g, const View4<T>& q, const View4<T>& k, int64_t b, int64_t h, int64_t q0, int64_t q1,
                int64_t k0, int64_t k1, const T* mask, const T* stats, T* p) {
    tile_scores(g, q, k, b, h, q0, q1, k0, k1, mask, p);
    for (int64_t i = 0; i < q1 - q0; ++i) {
        const int64_t n = std::clamp<int64_t>(g.visible(q0 + i) - k0, 0, k1 - k0);
        const T m = stats[2 * i], inv = stats[2 * i + 1];
        T* r = p + i * g.kb;
        if (inv == T(0)) {
            std::fill_n(r, k1 - k0, T(0));
            continue;
        }
        row_exp(n, r, m);
        for (int64_t j = 0; j < n; ++j) r[j] *= inv;
        std::fill(r + n, r + (k1 - k0), T(0));
    }
}

// Tangent of the scores: ds = (dq k^T + q dk^T) / sqrt(D); an undefined tangent is zero.
template <class T>
struct ScoreTangent {
    const View4<T>&q, &k;
    std::optional<View4<T>> dq, dk;
    ScoreTangent(const View4<T>& q_, const View4<T>& k_, const TensorT<T>& dq_, const TensorT<T>& dk_) : q(q_), k(k_) {
        if (dq_.defined()) dq.emplace(dq_);
        if (dk_.defined()) dk.emplace(dk_);
    }
    void tile(const AttnGeom& g, int64_t b, int64_t h, int64_t q0, int64_t q1, int64_t k0, int64_t k1, T* ds) const {
        const T scale = T(1.0 / std::sqrt(double(g.D)));
        const int64_t kh = h / (g.H / g.Hk);
        for (int64_t i = 0; i < q1 - q0; ++i) std::fill_n(ds + i * g.kb, k1 - k0, T(0));
        if (dq) gemm_threads<T>(1, q1 - q0, k1 - k0, g.D, scale, dq->at(b, h, q0), dq->st, dq->sd, k.at(b, kh, k0), k.sd, k.st, T(1), ds, g.kb, 1);
        if (dk) gemm_threads<T>(1, q1 - q0, k1 - k0, g.D, scale, q.at(b, h, q0), q.st, q.sd, dk->at(b, kh, k0), dk->sd, dk->st, T(1), ds, g.kb, 1);
    }
};

// The tangent of the output, and a_i = sum_j P_ij ds_ij. With P = softmax(s),
// dP = P (ds - a), so dO = sum_j P_ij (dv_j + ds_ij v_j) - a_i O_i in one pass.
template <class T>
Attended<T> attention_jvp_kernel(const AttnGeom& g, const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const TensorT<T>& mask,
                                 const TensorT<T>& out, const TensorT<T>& stats, const TensorT<T>& dq, const TensorT<T>& dk, const TensorT<T>& dv) {
    TensorT<T> dout = fresh_zeros<T>({g.B, g.H, g.Tq, g.D}), shift = fresh_zeros<T>({g.B, g.H, g.Tq});
    const View4<T> vq(q), vk(k), vv(v);
    const ScoreTangent<T> st(vq, vk, dq, dk);
    std::optional<View4<T>> vdv;
    if (dv.defined()) vdv.emplace(dv);
    const int64_t blocks = (g.Tq + g.qb - 1) / g.qb;
    detail::parallel_for(0, g.B * g.H * blocks, g.grain(), [&](int64_t u0, int64_t u1) {
        ScratchMark scratch;
        T* p = scratch.arena().template allocate_array<T>(size_t(g.qb * g.kb));
        T* ds = scratch.arena().template allocate_array<T>(size_t(g.qb * g.kb));
        for (int64_t u = u0; u < u1; ++u) {
            const int64_t b = u / (g.H * blocks), h = u / blocks % g.H, q0 = u % blocks * g.qb, q1 = std::min(g.Tq, q0 + g.qb);
            const int64_t row = (b * g.H + h) * g.Tq + q0, kh = h / (g.H / g.Hk), nq = q1 - q0, k_end = g.visible(q1 - 1);
            const T* mk = mask.defined() ? mask.data() + b * g.Tk : nullptr;
            const T* O = out.data() + row * g.D;
            T* o = dout.data() + row * g.D;
            T* a = shift.data() + row;
            for (int64_t k0 = 0; k0 < k_end; k0 += g.kb) {
                const int64_t k1 = std::min(k_end, k0 + g.kb), nk = k1 - k0;
                tile_probs(g, vq, vk, b, h, q0, q1, k0, k1, mk, stats.data() + 2 * row, p);
                if (vdv) gemm_threads<T>(1, nq, g.D, nk, T(1), p, g.kb, 1, vdv->at(b, kh, k0), vdv->st, vdv->sd, T(1), o, g.D, 1);
                if (!st.dq && !st.dk) continue;
                st.tile(g, b, h, q0, q1, k0, k1, ds);
                for (int64_t i = 0; i < nq; ++i) {
                    double sum = 0;
                    for (int64_t j = 0; j < nk; ++j) sum += double(ds[i * g.kb + j] *= p[i * g.kb + j]);
                    a[i] += T(sum);
                }
                gemm_threads<T>(1, nq, g.D, nk, T(1), ds, g.kb, 1, vv.at(b, kh, k0), vv.st, vv.sd, T(1), o, g.D, 1);
            }
            for (int64_t i = 0; i < nq; ++i)
                for (int64_t d = 0; d < g.D; ++d) o[i * g.D + d] -= a[i] * O[i * g.D + d];
        }
    });
    return {dout, shift};
}

template <class T>
void row_dots(int64_t n, int64_t D, const T* a, const T* b, T* out) {
    for (int64_t i = 0; i < n; ++i) {
        double s = 0;
        for (int64_t d = 0; d < D; ++d) s += double(a[i * D + d]) * double(b[i * D + d]);
        out[i] += T(s);
    }
}

// Which of the gradients with respect to q, k and v are wanted.
struct Wrt {
    bool q, k, v;
};

// Runs body(b, h, q0, q1, first row, key head index) for every query block, one
// task per key head: query heads that share a key head write to the same gk, gv.
template <class F>
void for_key_heads(const AttnGeom& g, int buffers, const F& body) {
    const int64_t share = g.H / g.Hk;
    detail::parallel_for(0, g.B * g.Hk, std::max<int64_t>(1, g.grain() * std::min(g.qb, g.Tq) / std::max<int64_t>(1, g.Tq * share)), [&](int64_t u0, int64_t u1) {
        ScratchMark scratch;
        std::vector<std::byte*> buf;  // tile-sized, large enough for double
        for (int i = 0; i < buffers; ++i)
            buf.push_back(reinterpret_cast<std::byte*>(scratch.arena().template allocate_array<double>(size_t(g.qb * (g.kb + 4)))));
        for (int64_t u = u0; u < u1; ++u)
            for (int64_t hh = 0; hh < share; ++hh)
                for (int64_t q0 = 0; q0 < g.Tq; q0 += g.qb) {
                    const int64_t b = u / g.Hk, h = u % g.Hk * share + hh;
                    body(b, h, q0, std::min(g.Tq, q0 + g.qb), (b * g.H + h) * g.Tq + q0, u, buf);
                }
    });
}

// gq, gk, gv += the vector-Jacobian product for cotangent `go`; see the top of the file.
template <class T>
void attention_vjp_kernel(const AttnGeom& g, const TensorT<T>& go, const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v,
                          const TensorT<T>& mask, const TensorT<T>& out, const TensorT<T>& stats, TensorT<T>& gq, TensorT<T>& gk,
                          TensorT<T>& gv) {
    const View4<T> wq(q), wk(k), wv(v);
    const T scale = T(1.0 / std::sqrt(double(g.D)));
    for_key_heads(g, 3, [&](int64_t b, int64_t h, int64_t q0, int64_t q1, int64_t row, int64_t u, const std::vector<std::byte*>& buf) {
        T *p = reinterpret_cast<T*>(buf[0]), *ds = reinterpret_cast<T*>(buf[1]), *c = reinterpret_cast<T*>(buf[2]);
        const T* mk = mask.defined() ? mask.data() + b * g.Tk : nullptr;
        const int64_t nq = q1 - q0, kh = u % g.Hk, k_end = g.visible(q1 - 1);
        const T* G = go.data() + row * g.D;
        std::fill_n(c, nq, T(0));
        row_dots(nq, g.D, G, out.data() + row * g.D, c);
        for (int64_t k0 = 0; k0 < k_end; k0 += g.kb) {
            const int64_t k1 = std::min(k_end, k0 + g.kb), nk = k1 - k0, kpos = (u * g.Tk + k0) * g.D;
            tile_probs(g, wq, wk, b, h, q0, q1, k0, k1, mk, stats.data() + 2 * row, p);
            if (gv.defined()) gemm_threads<T>(1, nk, g.D, nq, T(1), p, 1, g.kb, G, g.D, 1, T(1), gv.data() + kpos, g.D, 1);
            if (!gq.defined() && !gk.defined()) continue;
            gemm_threads<T>(1, nq, nk, g.D, T(1), G, g.D, 1, wv.at(b, kh, k0), wv.sd, wv.st, T(0), ds, g.kb, 1);
            for (int64_t i = 0; i < nq; ++i)
                for (int64_t j = 0; j < nk; ++j) ds[i * g.kb + j] = scale * p[i * g.kb + j] * (ds[i * g.kb + j] - c[i]);
            if (gq.defined())
                gemm_threads<T>(1, nq, g.D, nk, T(1), ds, g.kb, 1, wk.at(b, kh, k0), wk.st, wk.sd, T(1), gq.data() + row * g.D, g.D, 1);
            if (gk.defined())
                gemm_threads<T>(1, nk, g.D, nq, T(1), ds, 1, g.kb, wq.at(b, h, q0), wq.st, wq.sd, T(1), gk.data() + kpos, g.D, 1);
        }
    });
}

// Tangent of attention_vjp_kernel along (dg, dq, dk, dv), any of which may be
// undefined (zero). dout and shift are the results of attention_jvp_kernel for
// the same direction. Differentiating S' = P (G v^T - c) / sqrt(D), c = G . O:
//     dP = P (ds - a),  dE = dG v^T + G dv^T - dc,  dc = dG . O + G . dO,
//     dS' = (dP E + P dE) / sqrt(D)
// and the product rule on gv = P^T G, gq = S' k, gk = S'^T q.
template <class T>
void attention_dual_kernel(const AttnGeom& g, const TensorT<T>& go, const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v,
                           const TensorT<T>& mask, const TensorT<T>& out, const TensorT<T>& stats, const TensorT<T>& dg, const TensorT<T>& dq,
                           const TensorT<T>& dk, const TensorT<T>& dv, const TensorT<T>& dout, const TensorT<T>& shift, TensorT<T>& gq,
                           TensorT<T>& gk, TensorT<T>& gv) {
    const View4<T> wq(q), wk(k), wv(v);
    const ScoreTangent<T> st(wq, wk, dq, dk);
    std::optional<View4<T>> wdv;
    if (dv.defined()) wdv.emplace(dv);
    const T scale = T(1.0 / std::sqrt(double(g.D)));
    for_key_heads(g, 6, [&](int64_t b, int64_t h, int64_t q0, int64_t q1, int64_t row, int64_t u, const std::vector<std::byte*>& buf) {
        T *p = reinterpret_cast<T*>(buf[0]), *dp = reinterpret_cast<T*>(buf[1]), *e = reinterpret_cast<T*>(buf[2]);
        T *de = reinterpret_cast<T*>(buf[3]), *c = reinterpret_cast<T*>(buf[4]), *dc = reinterpret_cast<T*>(buf[5]);
        const T* mk = mask.defined() ? mask.data() + b * g.Tk : nullptr;
        const int64_t nq = q1 - q0, kh = u % g.Hk, k_end = g.visible(q1 - 1), at = row * g.D;
        const T* G = go.data() + at;
        const T* a = shift.data() + row;
        std::fill_n(c, nq, T(0));
        std::fill_n(dc, nq, T(0));
        row_dots(nq, g.D, G, out.data() + at, c);
        row_dots(nq, g.D, G, dout.data() + at, dc);
        if (dg.defined()) row_dots(nq, g.D, dg.data() + at, out.data() + at, dc);
        for (int64_t k0 = 0; k0 < k_end; k0 += g.kb) {
            const int64_t k1 = std::min(k_end, k0 + g.kb), nk = k1 - k0, kpos = (u * g.Tk + k0) * g.D;
            tile_probs(g, wq, wk, b, h, q0, q1, k0, k1, mk, stats.data() + 2 * row, p);
            st.tile(g, b, h, q0, q1, k0, k1, dp);
            for (int64_t i = 0; i < nq; ++i)
                for (int64_t j = 0; j < nk; ++j) dp[i * g.kb + j] = p[i * g.kb + j] * (dp[i * g.kb + j] - a[i]);
            if (gv.defined()) {
                gemm_threads<T>(1, nk, g.D, nq, T(1), dp, 1, g.kb, G, g.D, 1, T(1), gv.data() + kpos, g.D, 1);
                if (dg.defined())
                    gemm_threads<T>(1, nk, g.D, nq, T(1), p, 1, g.kb, dg.data() + at, g.D, 1, T(1), gv.data() + kpos, g.D, 1);
            }
            if (!gq.defined() && !gk.defined()) continue;
            gemm_threads<T>(1, nq, nk, g.D, T(1), G, g.D, 1, wv.at(b, kh, k0), wv.sd, wv.st, T(0), e, g.kb, 1);
            for (int64_t i = 0; i < nq; ++i) std::fill_n(de + i * g.kb, nk, -dc[i]);
            if (dg.defined())
                gemm_threads<T>(1, nq, nk, g.D, T(1), dg.data() + at, g.D, 1, wv.at(b, kh, k0), wv.sd, wv.st, T(1), de, g.kb, 1);
            if (wdv) gemm_threads<T>(1, nq, nk, g.D, T(1), G, g.D, 1, wdv->at(b, kh, k0), wdv->sd, wdv->st, T(1), de, g.kb, 1);
            for (int64_t i = 0; i < nq; ++i)
                for (int64_t j = 0; j < nk; ++j) {
                    const int64_t ij = i * g.kb + j;
                    const T err = e[ij] - c[i];
                    de[ij] = scale * (dp[ij] * err + p[ij] * de[ij]);  // dS'
                    e[ij] = scale * p[ij] * err;                       // S'
                }
            if (gq.defined()) {
                T* o = gq.data() + at;
                gemm_threads<T>(1, nq, g.D, nk, T(1), de, g.kb, 1, wk.at(b, kh, k0), wk.st, wk.sd, T(1), o, g.D, 1);
                if (st.dk) gemm_threads<T>(1, nq, g.D, nk, T(1), e, g.kb, 1, st.dk->at(b, kh, k0), st.dk->st, st.dk->sd, T(1), o, g.D, 1);
            }
            if (gk.defined()) {
                T* o = gk.data() + kpos;
                gemm_threads<T>(1, nk, g.D, nq, T(1), de, 1, g.kb, wq.at(b, h, q0), wq.st, wq.sd, T(1), o, g.D, 1);
                if (st.dq) gemm_threads<T>(1, nk, g.D, nq, T(1), e, 1, g.kb, st.dq->at(b, h, q0), st.dq->st, st.dq->sd, T(1), o, g.D, 1);
            }
        }
    });
}

// ---- the kernels as ops: capture, tangents, history

// Runs f on a list of tensors some of which may be undefined, and records it.
template <class T, class F>
std::vector<TensorT<T>> run_traced(const char* name, std::string key, const std::vector<TensorT<T>>& in, const F& f) {
    std::vector<TensorT<T>> out;
    {
        detail::RawScope raw;
        out = f(in);
    }
    if (detail::tracing()) {
        std::vector<TensorT<T>> some, produced;
        std::vector<int64_t> at;
        for (size_t i = 0; i < in.size(); ++i)
            if (in[i].defined()) some.push_back(in[i]), at.push_back(int64_t(i));
        for (auto& t : out)
            if (t.defined()) produced.push_back(t);
        detail::record_op<T>({name, detail::OpCode::Other, 0, 0, key + detail::make_key(at)}, some, produced,
                             [f, at, n = in.size()](const std::vector<TensorT<T>>& x) {
                                 std::vector<TensorT<T>> full(n), r;
                                 for (size_t i = 0; i < at.size(); ++i) full[size_t(at[i])] = x[i];
                                 for (auto& t : f(full))
                                     if (t.defined()) r.push_back(t);
                                 return r;
                             });
    }
    return out;
}

std::string geom_key(const AttnGeom& g) {
    return detail::make_key(g.B, g.H, g.Hk, g.Tq, g.Tk, g.D, g.qb, g.kb, int(g.causal));
}

template <class T>
Attended<T> attention_jvp(const AttnGeom& g, const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const TensorT<T>& mask,
                          const TensorT<T>& out, const TensorT<T>& stats, const TensorT<T>& dq, const TensorT<T>& dk, const TensorT<T>& dv) {
    const auto r = run_traced<T>("attention_jvp", geom_key(g), {q, k, v, mask, out, stats, dq, dk, dv}, [g](const auto& x) {
        auto a = attention_jvp_kernel(g, x[0], x[1], x[2], dense(x[3]), dense(x[4]), dense(x[5]), x[6], x[7], x[8]);
        return std::vector<TensorT<T>>{a.out, a.stats};
    });
    return {r[0], r[1]};
}

template <class T>
Grads<T> wanted(const AttnGeom& g, Wrt w) {
    const Shape ks{g.B, g.Hk, g.Tk, g.D};
    return {w.q ? fresh_zeros<T>({g.B, g.H, g.Tq, g.D}) : TensorT<T>(), w.k ? fresh_zeros<T>(ks) : TensorT<T>(),
            w.v ? fresh_zeros<T>(ks) : TensorT<T>()};
}

template <class T>
Grads<T> attention_dual(const AttnGeom& g, Wrt w, const TensorT<T>& go, const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v,
                        const TensorT<T>& mask, const TensorT<T>& out, const TensorT<T>& stats, const TensorT<T>& dg, const TensorT<T>& dq,
                        const TensorT<T>& dk, const TensorT<T>& dv, const Attended<T>& d) {
    return run_traced<T>("attention_vjp_jvp", geom_key(g) + detail::make_key(int(w.q), int(w.k), int(w.v)),
                         {go, q, k, v, mask, out, stats, dg, dq, dk, dv, d.out, d.stats}, [g, w](const auto& x) {
                             Grads<T> r = wanted<T>(g, w);
                             const TensorT<T> none = TensorT<T>();
                             const TensorT<T> dO = x[11].defined() ? dense(x[11]) : fresh_zeros<T>({g.B, g.H, g.Tq, g.D});
                             const TensorT<T> a = x[12].defined() ? dense(x[12]) : fresh_zeros<T>({g.B, g.H, g.Tq});
                             attention_dual_kernel(g, dense(x[0]), x[1], x[2], x[3], dense(x[4]), dense(x[5]), dense(x[6]), dense(x[7]),
                                                   x[8], x[9], x[10], dO, a, r[0], r[1], r[2]);
                             return r;
                         });
}

// Gradients of <go, attention(q, k, v)>, themselves differentiable once more.
template <class T>
Grads<T> attention_vjp(const AttnGeom& g, const AttentionOptions& opt, Wrt w, const TensorT<T>& go, const TensorT<T>& q, const TensorT<T>& k,
                       const TensorT<T>& v, const TensorT<T>& mask, const TensorT<T>& out, const TensorT<T>& stats) {
    const bool dual = detail::any_tangent<T>({&go, &q, &k, &v});
    if (dual && GradMode::enabled())  // third order: ordinary ops, O(Tq Tk) memory
        return detail::vjp_by_composition<T>(go, {q, k, v}, [&](const auto& i) { return attention_reference(i[0], i[1], i[2], opt, mask); });
    auto compute = [g, w](const auto& x) {
        Grads<T> r = wanted<T>(g, w);
        attention_vjp_kernel(g, dense(x[0]), x[1], x[2], x[3], dense(x[4]), dense(x[5]), dense(x[6]), r[0], r[1], r[2]);
        return r;
    };
    const std::string key = geom_key(g) + detail::make_key(int(w.q), int(w.k), int(w.v));
    if (!GradMode::enabled()) {
        Grads<T> r = run_traced<T>("attention_vjp", key, {go, q, k, v, mask, out, stats}, compute);
        if (dual) {
            detail::RuleScope rule;
            const Grads<T> d = attention_dual<T>(g, w, go, q, k, v, mask, out, stats, tangent_of(go), tangent_of(q), tangent_of(k),
                                                 tangent_of(v), {tangent_of(out), tangent_of(stats)});
            for (size_t i = 0; i < 3; ++i)
                if (r[i].defined()) detail::set_tangent(r[i], d[i]);
        }
        return r;
    }
    // Recording. A node has one output, so the gradients are computed into one
    // vector and handed out as slices. Its own backward pass needs no new
    // derivation: with J the Jacobian of attention and H the Hessian of
    // <go, attention>, the adjoint applied to u = (uq, uk, uv) is
    //     d/dgo = J u,     d/d(q, k, v) = H u  (H is symmetric),
    // which are the forward tangent and the tangent of the vjp in direction u.
    const Shape qs = q.shape(), ks = k.shape();
    const int64_t nq = w.q ? q.numel() : 0, nk = w.k ? k.numel() : 0, nv = w.v ? v.numel() : 0;
    TensorT<T> flat = run_traced<T>("attention_vjp_flat", key, {go, q, k, v, mask, out, stats}, [compute, nq, nk, nv](const auto& x) {
        const Grads<T> r = compute(x);
        TensorT<T> all = TensorT<T>::empty({nq + nk + nv});
        T* p = all.data();
        for (auto& t : r)
            if (t.defined()) p = std::copy_n(t.data(), t.numel(), p);
        return std::vector<TensorT<T>>{all};
    })[0];
    auto unpack = [=](const TensorT<T>& t) -> Grads<T> {
        return {nq ? t.narrow(0, 0, nq).reshape(qs) : TensorT<T>(), nk ? t.narrow(0, nq, nk).reshape(ks) : TensorT<T>(),
                nv ? t.narrow(0, nq + nk, nv).reshape(ks) : TensorT<T>()};
    };
    if (any_requires_grad<T>({&go, &q, &k, &v})) {
        Saved<T> sg(go), sq(q), sk(k), sv(v), sm(mask), so(out.detach()), ss(stats);
        const Wrt again{q.requires_grad(), k.requires_grad(), v.requires_grad()};
        const bool rg = go.requires_grad();
        set_history<T>(flat, "AttentionDoubleBackward", {&go, &q, &k, &v}, [=](const TensorT<T>& u) -> Grads<T> {
            const TensorT<T> g0 = sg.get(), qv = sq.get(), kv = sk.get(), vv = sv.get(), km = sm.get();
            if (GradMode::enabled() || ForwardAD::enabled()) {  // third order
                const bool create = GradMode::enabled();
                detail::EnableGrad on;
                std::vector<TensorT<T>> wrt, first, parts = {qv, kv, vv};
                // Intermediate leaves, so that every argument can be differentiated.
                TensorT<T> l[3];
                for (int i = 0; i < 3; ++i) l[i] = parts[size_t(i)].requires_grad() ? parts[size_t(i)] : parts[size_t(i)].detach().requires_grad_(true);
                if (w.q) first.push_back(l[0]);
                if (w.k) first.push_back(l[1]);
                if (w.v) first.push_back(l[2]);
                const auto r = grad<T>({attention_reference(l[0], l[1], l[2], opt, km)}, first, {g0}, {.create_graph = true});
                Grads<T> us;
                for (auto& t : unpack(u))
                    if (t.defined()) us.push_back(t);
                if (rg) wrt.push_back(g0);
                if (again.q) wrt.push_back(qv);
                if (again.k) wrt.push_back(kv);
                if (again.v) wrt.push_back(vv);
                const auto h = grad<T>(r, wrt, us, {.create_graph = create, .allow_unused = true});
                Grads<T> result(4);
                size_t at = 0;
                if (rg) result[0] = h[at++];
                if (again.q) result[1] = h[at++];
                if (again.k) result[2] = h[at++];
                if (again.v) result[3] = h[at++];
                return result;
            }
            const Grads<T> d = unpack(u);
            const Attended<T> ju = attention_jvp(g, qv, kv, vv, km, so.get(), ss.get(), d[0], d[1], d[2]);
            Grads<T> r(4);
            if (rg) r[0] = ju.out;
            if (again.q || again.k || again.v) {
                const Grads<T> h = attention_dual<T>(g, again, g0, qv, kv, vv, km, so.get(), ss.get(), TensorT<T>(), d[0], d[1], d[2], ju);
                for (size_t i = 0; i < 3; ++i) r[i + 1] = h[i];
            }
            return r;
        }, true);
    }
    return unpack(flat);
}

}  // namespace

template <class T>
TensorT<T> attention(const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const AttentionOptions& opt,
                     const TensorT<T>& mask_in) {
    const AttnGeom g = check_attention(q, k, v, opt, mask_in);
    const TensorT<T> mask = mask_in.defined() ? mask_in.detach() : mask_in;
    const auto r = run_traced<T>("attention", geom_key(g), {q, k, v, mask}, [g](const auto& x) {
        auto a = attention_kernel(g, x[0], x[1], x[2], dense(x[3]));
        return std::vector<TensorT<T>>{a.out, a.stats};
    });
    TensorT<T> out = r[0], stats = r[1];
    if (detail::any_tangent<T>({&q, &k, &v})) {
        detail::RuleScope rule;
        if (GradMode::enabled() && any_requires_grad<T>({&q, &k, &v})) {
            detail::set_tangent(out, detail::jvp_by_composition<T>([&] { return attention_reference(q, k, v, opt, mask); }));
        } else {
            const Attended<T> d = attention_jvp(g, q, k, v, mask, out, stats, tangent_of(q), tangent_of(k), tangent_of(v));
            detail::set_tangent(out, d.out);
            detail::set_tangent(stats, d.stats);  // by convention the shift a, from which d(1 / l) follows
        }
    }
    if (any_requires_grad<T>({&q, &k, &v})) {
        Saved<T> sq(q), sk(k), sv(v), sm(mask), ss(stats);
        const detail::SavedOutput<T> so(out);
        const Wrt w{q.requires_grad(), k.requires_grad(), v.requires_grad()};
        set_history<T>(out, "AttentionBackward", {&q, &k, &v}, [=](const TensorT<T>& go) -> Grads<T> {
            return attention_vjp<T>(g, opt, w, go, sq.get(), sk.get(), sv.get(), sm.get(), so.get(), ss.get());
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
    const TensorT<T> x = dense(x_in);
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
    detail::linear_rule<T>(out, x_in, [&](const TensorT<T>& t) { return rotate(t, offset, base, inverse); });
    TT_TRACED(T, ({"rotary", detail::OpCode::Other, base, 0, detail::make_key(offset, int(inverse))}), ({x_in}), out,
              [=](const auto& i) { return rotate(i[0], offset, base, inverse); });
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
    auto compose = [eps](const TensorT<T>& xx, const TensorT<T>& ww) {
        const TensorT<T> h = div(xx, sqrt(add_scalar(mean(square(xx), {-1}, true), eps)));
        return ww.defined() ? mul(h, ww) : h;
    };
    if (detail::tracing()) return compose(x_in, w);
    const TensorT<T> x = dense(x_in), wc = dense(w);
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
    detail::forward_rule<T>(out, {&x_in, &w}, [&] { return detail::jvp_by_composition<T>([&] { return compose(x_in, w); }); });
    if (any_requires_grad<T>({&x_in, &w})) {
        Saved<T> sx(x_in), sw(w);
        const bool rx = x_in.requires_grad(), rw = w.defined() && w.requires_grad();
        set_history<T>(out, "RmsNormBackward", {&x_in, &w}, [=](const TensorT<T>& g_in) -> Grads<T> {
            const TensorT<T> xx = sx.get(), ww = sw.get();
            if (detail::composing()) return detail::vjp_by_composition<T>(g_in, {xx, ww}, [&](const auto& i) { return compose(i[0], i[1]); });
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
