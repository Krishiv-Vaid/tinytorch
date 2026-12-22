// Tiled attention against the textbook version: values, first and second
// derivatives, masks, grouped queries, tile sizes, extreme scores and memory.
#include <cmath>

#include "helpers.h"

namespace {
TensorD rnd(const Shape& s) { return TensorD::randn(s, true); }
}  // namespace

TEST_CASE("attention: tiled equals reference for every mask, head grouping and tile size") {
    manual_seed(1);
    for (auto [qb, kb] : std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {3, 5}, {64, 256}})
        for (int64_t hk : {1, 2, 4})
            for (bool causal : {false, true})
                for (bool masked : {false, true}) {
                    INFO("qb=", qb, " kb=", kb, " hk=", hk, " causal=", causal, " masked=", masked);
                    const int64_t Tq = 9, Tk = causal ? 13 : 7;  // causal with 4 cached keys
                    TensorD q = rnd({2, 4, Tq, 6}), k = rnd({2, hk, Tk, 6}), v = rnd({2, hk, Tk, 6});
                    TensorD mask;
                    if (masked) {
                        mask = TensorD::ones({2, Tk});
                        for (int64_t j : {0, 2}) mask.set({0, j}, 0.0);
                        mask.select(0, 1).fill_(0.0);  // batch 1 sees nothing at all
                    }
                    const AttentionOptions opt{causal, qb, kb};
                    const TensorD a = attention(q, k, v, opt, mask), b = attention_reference(q, k, v, opt, mask);
                    CHECK(max_abs_diff(a, b) < 1e-13);
                    const TensorD g = TensorD::randn(a.shape());
                    const auto ga = grad<double>({a}, {q, k, v}, {g}), gb = grad<double>({b}, {q, k, v}, {g});
                    for (size_t i = 0; i < 3; ++i) CHECK(max_abs_diff(ga[i], gb[i]) < 1e-13);
                }
}

TEST_CASE("attention, rotary and rms_norm pass gradcheck and gradgradcheck") {
    manual_seed(2);
    auto check = [](const GradcheckFn& f, const std::vector<TensorD>& in) {
        const auto r = gradcheck(f, in), r2 = gradgradcheck(f, in);
        INFO(r.message, " | ", r2.message);
        CHECK(r.ok);
        CHECK(r2.ok);
    };
    check([](const std::vector<TensorD>& x) { return attention<double>(x[0], x[1], x[2], {true, 2, 2}); },
          {rnd({1, 2, 3, 2}), rnd({1, 1, 4, 2}), rnd({1, 1, 4, 2})});
    // Strided operands, the layout multi-head attention really passes in.
    check([](const std::vector<TensorD>& x) {
        const TensorD h = x[0].reshape({1, 3, 2, 2}).transpose(1, 2);
        return attention<double>(h, h, h);
    }, {rnd({3, 4})});
    check([](const std::vector<TensorD>& x) { return rotary(x[0], 5, 100.0); }, {rnd({2, 3, 4})});
    check([](const std::vector<TensorD>& x) { return rms_norm(x[0], x[1], 1e-5); }, {rnd({3, 4}), rnd({4})});
    check([](const std::vector<TensorD>& x) { return rms_norm(x[0], TensorD(), 1e-5); }, {rnd({2, 3})});
}

TEST_CASE("attention: online softmax survives scores that would overflow exp") {
    // One key matches the query with a score of ~1e4; later tiles raise the maximum.
    Tensor q = Tensor::full({1, 1, 1, 4}, 100.0f), k = Tensor::zeros({1, 1, 8, 4}), v = Tensor::arange(0, 32).reshape({1, 1, 8, 4});
    for (int64_t j = 0; j < 8; ++j) k.select(2, j).fill_(float(j * 10));
    const Tensor o = attention<float>(q, k, v, {.key_block = 2});
    CHECK_VEC(o, {28, 29, 30, 31});  // all weight on the last key
}

TEST_CASE("attention: does not allocate the score matrix") {
    const int64_t T = 2048;
    Tensor q = Tensor::randn({1, 1, T, 16}, true), k = Tensor::randn({1, 1, T, 16}, true), v = Tensor::randn({1, 1, T, 16}, true);
    auto peak = [&](bool tiled) {
        const auto start = allocator_stats(caching_allocator()).bytes_in_use;
        reset_allocator_stats(caching_allocator());
        const Tensor o = tiled ? attention<float>(q, k, v, {true}) : attention_reference<float>(q, k, v, {true});
        grad<float>({o}, {q, k, v}, {Tensor::ones(o.shape())});
        return allocator_stats(caching_allocator()).peak_bytes_in_use - start;
    };
    const auto tiled = peak(true), full = peak(false);
    CHECK(full >= uint64_t(T * T) * 4);
    CHECK(tiled * 20 < full);
}

TEST_CASE("attention: argument checks") {
    const Tensor q = Tensor::zeros({1, 4, 3, 8});
    CHECK_THROWS_AS(attention(q, Tensor::zeros({1, 3, 3, 8}), Tensor::zeros({1, 3, 3, 8})), Error);
    CHECK_THROWS_AS(attention<float>(q, Tensor::zeros({1, 4, 2, 8}), Tensor::zeros({1, 4, 2, 8}), {true}), Error);
    CHECK_THROWS_AS(rotary(Tensor::zeros({2, 3})), Error);
}

TEST_CASE("rotary: scores depend only on relative position, and offsets continue the sequence") {
    manual_seed(4);
    const TensorD a = TensorD::randn({1, 8}), b = TensorD::randn({1, 8});
    auto score = [&](int64_t i, int64_t j) { return (rotary(a, i) * rotary(b, j)).sum().item(); };
    CHECK(score(3, 1) == doctest::Approx(score(12, 10)).epsilon(1e-12));
    const TensorD x = TensorD::randn({6, 8});
    CHECK(allclose(rotary(x).narrow(0, 4, 2), rotary(x.narrow(0, 4, 2), 4), 0, 0));
}

TEST_CASE("gemm: few-row path matches the reference for all tails") {
    manual_seed(6);
    for (int64_t M : {1, 2, 3})
        for (int64_t N : {65, 66, 67, 130})
            for (int64_t K : {257, 512, 519}) {
                const Tensor a = Tensor::randn({M, K}), w = Tensor::randn({N, K});
                for (float beta : {0.0f, 1.0f, -0.5f}) {
                    Tensor c = Tensor::randn({M, N}), r = c.clone();
                    gemm<float>(M, N, K, 1.5f, a.data(), K, 1, w.data(), 1, K, beta, c.data(), N, 1);
                    gemm_reference<float>(M, N, K, 1.5f, a.data(), K, 1, w.data(), 1, K, beta, r.data(), N, 1);
                    CHECK(max_abs_diff(c, r) < 1e-3f);
                }
            }
}
