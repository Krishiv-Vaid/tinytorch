#include "tinytorch/quant.h"

#include <algorithm>
#include <cmath>

#include "parallel.h"
#include "tinytorch/gemm.h"
#include "vecmath.h"

namespace tt {

Int8Weight Int8Weight::quantize(const Tensor& w_in) {
    TT_CHECK(w_in.dim() == 2, "Int8Weight: weight must be [out, in], got ", to_string(w_in.shape()));
    const Tensor w = w_in.detach().contiguous();
    Int8Weight r;
    r.out = w.size(0);
    r.in = w.size(1);
    r.q.resize(size_t(w.numel()));
    r.scale.resize(size_t(r.out));
    detail::parallel_for(0, r.out, 16, [&](int64_t b, int64_t e) {
        for (int64_t o = b; o < e; ++o) {
            const float* row = w.data() + o * r.in;
            float m = 0;
            for (int64_t i = 0; i < r.in; ++i) {
                TT_CHECK(std::isfinite(row[i]), "Int8Weight: non-finite weight in row ", o);
                m = std::max(m, std::abs(row[i]));
            }
            const float s = m > 0 ? m / 127.0f : 1.0f;
            r.scale[size_t(o)] = s;
            for (int64_t i = 0; i < r.in; ++i)
                r.q[size_t(o * r.in + i)] = int8_t(std::clamp(std::nearbyint(row[i] / s), -127.0f, 127.0f));
        }
    });
    return r;
}

Tensor Int8Weight::dequantize() const {
    Tensor w = Tensor::empty({out, in});
    for (int64_t o = 0; o < out; ++o)
        for (int64_t i = 0; i < in; ++i) w.data()[o * in + i] = float(q[size_t(o * in + i)]) * scale[size_t(o)];
    return w;
}

Tensor linear_int8(const Tensor& x_in, const Int8Weight& w, const Tensor& bias) {
    TT_CHECK(x_in.dim() >= 1 && x_in.size(-1) == w.in, "linear_int8: input ", to_string(x_in.shape()), " does not match [", w.out,
             ", ", w.in, "]");
    TT_CHECK(!x_in.requires_grad() || !GradMode::enabled(), "linear_int8 is not differentiable; use it under NoGradGuard");
    if (bias.defined()) TT_CHECK(bias.shape() == Shape{w.out}, "linear_int8: bias must be [", w.out, "]");
    const Tensor x = x_in.detach().contiguous();
    const int64_t M = x.numel() / w.in, N = w.out, K = w.in;
    Shape os = x.shape();
    os.back() = N;
    Tensor out = Tensor::empty(os);
    float* y = out.data();
    const float* bp = bias.defined() ? bias.contiguous().data() : nullptr;
    const Tensor keep_bias = bias.defined() ? bias.contiguous() : bias;
    bp = keep_bias.defined() ? keep_bias.data() : nullptr;

    if (M <= 4) {
        const vec::Kernels& vk = vec::kernels();
        detail::parallel_for(0, (N + 3) / 4, std::max<int64_t>(1, 32768 / std::max<int64_t>(K * M, 1)), [&](int64_t b, int64_t e) {
            for (int64_t j = 4 * b; j < std::min(4 * e, N); j += 4) {
                const int64_t nj = std::min<int64_t>(4, N - j);
                for (int64_t i = 0; i < M; ++i) {
                    float r[4];
                    if (nj == 4) {
                        vk.dot4_i8(K, x.data() + i * K, w.q.data() + j * K, K, r);
                    } else {
                        for (int64_t l = 0; l < nj; ++l) {
                            double a = 0;
                            for (int64_t k = 0; k < K; ++k) a += double(x.data()[i * K + k]) * double(w.q[size_t((j + l) * K + k)]);
                            r[l] = float(a);
                        }
                    }
                    for (int64_t l = 0; l < nj; ++l) y[i * N + j + l] = r[l] * w.scale[size_t(j + l)] + (bp ? bp[j + l] : 0.0f);
                }
            }
        });
        return out;
    }
    // Dequantise 64 rows at a time (64 x K floats stay in L2) and multiply.
    constexpr int64_t kRows = 64;
    detail::parallel_for(0, (N + kRows - 1) / kRows, 1, [&](int64_t b, int64_t e) {
        ScratchMark scratch;
        float* wf = scratch.arena().allocate_array<float>(size_t(kRows * K));
        for (int64_t blk = b; blk < e; ++blk) {
            const int64_t j0 = blk * kRows, nr = std::min(kRows, N - j0);
            for (int64_t r = 0; r < nr; ++r) {
                const float s = w.scale[size_t(j0 + r)];
                const int8_t* src = w.q.data() + (j0 + r) * K;
                for (int64_t k = 0; k < K; ++k) wf[r * K + k] = float(src[k]) * s;
            }
            if (bp)
                for (int64_t i = 0; i < M; ++i) std::copy_n(bp + j0, nr, y + i * N + j0);
            gemm_threads<float>(1, M, nr, K, 1.0f, x.data(), K, 1, wf, 1, K, bp ? 1.0f : 0.0f, y + j0, N, 1);
        }
    });
    return out;
}

}  // namespace tt
