// matmul (NumPy semantics, broadcast batch dims) and linear, on top of gemm.
// Operands are passed to gemm with their own strides, so a.mT() costs nothing.

#include "instantiate.h"
#include "ops_common.h"
#include "tinytorch/gemm.h"

namespace tt {

using detail::Grads;

namespace {

// Both operands have >= 2 dims. Returns a contiguous [batch..., M, N] tensor.
template <class T>
TensorT<T> matmul_forward(const TensorT<T>& a, const TensorT<T>& b) {
    const int64_t M = a.size(-2), K = a.size(-1), N = b.size(-1);
    TT_CHECK(b.size(-2) == K, "matmul: shapes ", to_string(a.shape()), " and ", to_string(b.shape()),
             " are not aligned (", K, " != ", b.size(-2), ")");
    const Shape ab(a.shape().begin(), a.shape().end() - 2), bb(b.shape().begin(), b.shape().end() - 2);
    const Shape batch = broadcast_shapes(ab, bb);
    Shape as = batch, bs = batch, os = batch;
    as.insert(as.end(), {M, K});
    bs.insert(bs.end(), {K, N});
    os.insert(os.end(), {M, N});
    const Strides ast = broadcast_strides(a.shape(), a.strides(), as);
    const Strides bst = broadcast_strides(b.shape(), b.strides(), bs);
    TensorT<T> out = TensorT<T>::empty(os);
    const int64_t nb = numel(batch);
    const size_t nd = batch.size();
    const int64_t rsA = ast[nd], csA = ast[nd + 1], rsB = bst[nd], csB = bst[nd + 1];

    auto run = [&](int64_t i, int threads) {
        int64_t rem = i, oa = 0, ob = 0;
        for (size_t d = nd; d-- > 0;) {
            const int64_t id = rem % batch[d];
            rem /= batch[d];
            oa += id * ast[d];
            ob += id * bst[d];
        }
        gemm_threads<T>(threads, M, N, K, T(1), a.data() + oa, rsA, csA, b.data() + ob, rsB, csB, T(0),
                        out.data() + i * M * N, N, 1);
    };
    // Many small matrices: one gemm per thread. Few large ones: threads inside gemm.
    const double flops_each = 2.0 * double(M) * double(N) * double(K);
    if (nb > 1 && flops_each < 8e6 && num_threads() > 1) {
        detail::parallel_for(0, nb, 1, [&](int64_t b0, int64_t e0) {
            for (int64_t i = b0; i < e0; ++i) run(i, 1);
        });
    } else {
        for (int64_t i = 0; i < nb; ++i) run(i, num_threads());
    }
    return out;
}

}  // namespace

template <class T>
TensorT<T> matmul(const TensorT<T>& a, const TensorT<T>& b) {
    TT_CHECK(a.dim() >= 1 && b.dim() >= 1, "matmul: zero-dimensional operand");
    if (a.dim() == 1 || b.dim() == 1) {
        // Promote vectors to matrices (differentiable views), then drop the added dims.
        const TensorT<T> a2 = a.dim() == 1 ? a.unsqueeze(0) : a;
        const TensorT<T> b2 = b.dim() == 1 ? b.unsqueeze(1) : b;
        TensorT<T> r = matmul(a2, b2);
        if (b.dim() == 1) r = r.squeeze(-1);
        if (a.dim() == 1) r = r.squeeze(a.dim() == 1 && b.dim() == 1 ? -1 : -2);
        return r;
    }
    TensorT<T> out = matmul_forward(a, b);
    detail::forward_rule<T>(out, {&a, &b}, [&] {
        const TensorT<T> da = tangent_of(a), db = tangent_of(b);
        return detail::plus(da.defined() ? matmul(da, b) : da, db.defined() ? matmul(a, db) : db);
    });
    TT_TRACED(T, ({"matmul"}), ({a, b}), out, [](const auto& x) { return matmul(x[0], x[1]); });
    if (any_requires_grad<T>({&a, &b})) {
        const bool ra = a.requires_grad(), rb = b.requires_grad();
        Saved<T> sa(rb ? a : TensorT<T>()), sb(ra ? b : TensorT<T>());
        Shape sha = a.shape(), shb = b.shape();
        set_history<T>(out, "MatmulBackward", {&a, &b}, [=](const TensorT<T>& g) -> Grads<T> {
            TensorT<T> ga, gb;
            if (detail::composing()) {
                if (ra) ga = sum_to(matmul(g, sb.get().mT()), sha);
                if (rb) gb = sum_to(matmul(sa.get().mT(), g), shb);
                return {ga, gb};
            }
            if (ra) ga = sum_to(matmul_forward(g, sb.get().mT()), sha);
            if (rb) gb = sum_to(matmul_forward(sa.get().mT(), g), shb);
            return {ga, gb};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> linear(const TensorT<T>& x, const TensorT<T>& w, const TensorT<T>& bias) {
    TT_CHECK(w.dim() == 2, "linear: weight must be [out, in], got ", to_string(w.shape()));
    TT_CHECK(x.dim() >= 1 && x.size(-1) == w.size(1), "linear: input ", to_string(x.shape()),
             " does not match weight ", to_string(w.shape()));
    const int64_t in = w.size(1), outf = w.size(0);
    if (bias.defined()) TT_CHECK(bias.shape() == Shape{outf}, "linear: bias must be [", outf, "]");
    if (x.dim() != 2) {
        Shape os = x.shape();
        os.back() = outf;
        return linear(x.reshape({-1, in}), w, bias).reshape(os);
    }
    const int64_t n = x.size(0);
    TensorT<T> out = TensorT<T>::empty({n, outf});
    T beta = T(0);
    if (bias.defined()) {
        // Seed C with the bias rows, then accumulate x @ w^T into it (beta = 1).
        const TensorT<T> bc = bias.contiguous();
        for (int64_t i = 0; i < n; ++i) std::copy(bc.data(), bc.data() + outf, out.data() + i * outf);
        beta = T(1);
    }
    gemm<T>(n, outf, in, T(1), x.data(), x.strides()[0], x.strides()[1], w.data(), w.strides()[1], w.strides()[0],
            beta, out.data(), outf, 1);
    detail::forward_rule<T>(out, {&x, &w, &bias}, [&] {
        const TensorT<T> dx = tangent_of(x), dw = tangent_of(w);
        return detail::plus(detail::plus(dx.defined() ? linear(dx, w) : dx, dw.defined() ? linear(x, dw) : dw), tangent_of(bias));
    });
    if (detail::tracing()) {
        if (bias.defined()) detail::traced<T>({"linear"}, {x, w, bias}, out, [](const auto& i) { return linear(i[0], i[1], i[2]); });
        else detail::traced<T>({"linear"}, {x, w}, out, [](const auto& i) { return linear(i[0], i[1]); });
    }
    if (any_requires_grad<T>({&x, &w, &bias})) {
        const bool rx = x.requires_grad(), rw = w.requires_grad(), rb = bias.defined() && bias.requires_grad();
        Saved<T> sx(rw ? x : TensorT<T>()), sw(rx ? w : TensorT<T>());
        set_history<T>(out, "LinearBackward", {&x, &w, &bias}, [=](const TensorT<T>& g) -> Grads<T> {
            TensorT<T> gx, gw, gb;
            if (detail::composing()) {
                if (rx) gx = matmul(g, sw.get());
                if (rw) gw = matmul(g.mT(), sx.get());
                if (rb) gb = sum(g, {0});
                return {gx, gw, gb};
            }
            if (rx) gx = matmul_forward(g, sw.get());      // [n, out] @ [out, in]
            if (rw) gw = matmul_forward(g.mT(), sx.get());  // [out, n] @ [n, in]
            if (rb) gb = sum(g, {0});
            return {gx, gw, gb};
        }, true);
    }
    return out;
}

#define TT_INST(T)                                                     \
    template TensorT<T> matmul(const TensorT<T>&, const TensorT<T>&); \
    template TensorT<T> linear(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
