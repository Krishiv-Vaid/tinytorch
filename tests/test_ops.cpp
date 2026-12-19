#include <cmath>

#include "helpers.h"

TEST_CASE("broadcasting arithmetic") {
    auto a = Tensor::from({1, 2, 3, 4, 5, 6}, {2, 3});
    auto row = Tensor::from({10, 20, 30}, {3});
    auto col = Tensor::from({100, 200}, {2, 1});
    CHECK_VEC(a + row, {11, 22, 33, 14, 25, 36});
    CHECK_VEC(a + col, {101, 102, 103, 204, 205, 206});
    CHECK_VEC(row - col, {-90, -80, -70, -190, -180, -170});
    CHECK_VEC(a * 2, {2, 4, 6, 8, 10, 12});
    CHECK_VEC(1 - a, {0, -1, -2, -3, -4, -5});
    CHECK_VEC(a / 2, {0.5f, 1, 1.5f, 2, 2.5f, 3});
    CHECK_VEC(6 / a, {6, 3, 2, 1.5f, 1.2f, 1});
    CHECK_VEC(maximum(a, Tensor::scalar(3.5f)), {3.5f, 3.5f, 3.5f, 4, 5, 6});
    CHECK_THROWS_AS(a + Tensor::ones({2}), tt::Error);
}

TEST_CASE("elementwise ops on non-contiguous inputs") {
    auto a = Tensor::arange(0, 6).reshape({2, 3});
    auto t = a.t();  // [3, 2]
    CHECK_VEC(t + t, {0, 6, 2, 8, 4, 10});
    CHECK_VEC(t * Tensor::from({1, 10}, {2}), {0, 30, 1, 40, 2, 50});
    CHECK_VEC(relu(t - 2), {0, 1, 0, 2, 0, 3});
}

TEST_CASE("unary math") {
    auto x = Tensor::from({-2, -0.5f, 0.5f, 2}, {4});
    CHECK_VEC(abs(x), {2, 0.5f, 0.5f, 2});
    CHECK_VEC(relu(x), {0, 0, 0.5f, 2});
    CHECK_VEC(leaky_relu(x, 0.1f), {-0.2f, -0.05f, 0.5f, 2});
    CHECK_VEC(clamp(x, -1.0f, 1.0f), {-1, -0.5f, 0.5f, 1});
    CHECK_VEC(square(x), {4, 0.25f, 0.25f, 4});
    CHECK(sigmoid(Tensor::scalar(0)).item() == doctest::Approx(0.5));
    CHECK(sigmoid(Tensor::scalar(-1000)).item() == 0.0f);  // no overflow
    CHECK(sigmoid(Tensor::scalar(1000)).item() == 1.0f);
    CHECK(tanh(Tensor::scalar(0.5f)).item() == doctest::Approx(std::tanh(0.5f)));
    CHECK(gelu(Tensor::scalar(1)).item() == doctest::Approx(0.841192).epsilon(1e-4));
    CHECK(silu(Tensor::scalar(1)).item() == doctest::Approx(0.731059).epsilon(1e-4));
    CHECK(pow(Tensor::scalar(2), 3.0f).item() == doctest::Approx(8));
    CHECK(exp(log(Tensor::scalar(3))).item() == doctest::Approx(3));
}

TEST_CASE("reductions") {
    auto x = Tensor::arange(0, 24).reshape({2, 3, 4});
    CHECK(x.sum().item() == 276);
    CHECK(x.sum().dim() == 0);
    CHECK_VEC(x.sum({0}), {12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34});
    CHECK_VEC(x.sum({2}), {6, 22, 38, 54, 70, 86});
    CHECK_VEC(x.sum({0, 2}), {60, 92, 124});
    CHECK(x.sum({1}, true).shape() == Shape{2, 1, 4});
    CHECK(x.sum({-1}).shape() == Shape{2, 3});
    CHECK_VEC(x.mean({1}), {4, 5, 6, 7, 16, 17, 18, 19});
    CHECK_VEC(x.transpose(0, 2).sum({0}), {6, 54, 22, 70, 38, 86});  // strided input
    CHECK_VEC(var(Tensor::from({1, 2, 3, 4}, {4}), {0}), {1.25f});
    CHECK_VEC(var(Tensor::from({1, 2, 3, 4}, {4}), {0}, false, true), {5.0f / 3.0f});
    CHECK_VEC(x.max({1}), {8, 9, 10, 11, 20, 21, 22, 23});
    CHECK(x.max().item() == 23);
    CHECK_VEC(min(x, 2), {0, 4, 8, 12, 16, 20});
    CHECK_VEC(Tensor::from({3, 9, 2, 7, 1, 8}, {2, 3}).argmax(1), {1, 2});
    CHECK_THROWS_AS(x.sum({0, 0}), tt::Error);
}

TEST_CASE("float sums stay accurate (double accumulation)") {
    auto x = Tensor::full({10'000'000}, 0.1f);
    CHECK(x.sum().item() == doctest::Approx(1e6).epsilon(1e-6));
}

TEST_CASE("logsumexp is stable") {
    auto x = Tensor::from({1000, 1000, -1000}, {1, 3});
    CHECK(logsumexp(x, 1).item() == doctest::Approx(1000 + std::log(2.0)));
}

TEST_CASE("softmax and log_softmax") {
    auto x = Tensor::from({1, 2, 3, 1000, 1000, 1000}, {2, 3});
    auto s = softmax(x, 1);
    CHECK(s.sum({1}).to_vector()[0] == doctest::Approx(1));
    CHECK(s.at({1, 2}) == doctest::Approx(1.0 / 3));
    auto ls = log_softmax(x, 1);
    CHECK(ls.at({0, 2}) == doctest::Approx(3 - std::log(std::exp(1.0) + std::exp(2.0) + std::exp(3.0))));
    auto s0 = softmax(x.t(), 0);  // along a strided dim
    CHECK(s0.at({2, 0}) == doctest::Approx(s.at({0, 2})));
}

TEST_CASE("cross entropy matches the definition") {
    auto logits = Tensor::from({2, 1, 0.1f, 0.5f, 2.5f, 0.3f}, {2, 3});
    std::vector<int64_t> y = {0, 1};
    double expect = 0;
    auto ls = log_softmax(logits, 1);
    expect = -(ls.at({0, 0}) + ls.at({1, 1})) / 2;
    CHECK(cross_entropy(logits, y).item() == doctest::Approx(expect));
    CHECK(nll_loss(ls, y).item() == doctest::Approx(expect));
    // Label smoothing: (1 - e) * nll + e * mean_c(-log p_c)
    double smooth = 0;
    for (int64_t i = 0; i < 2; ++i)
        for (int64_t c = 0; c < 3; ++c) smooth -= ls.at({i, c}) / 3.0 / 2.0;
    CHECK(cross_entropy(logits, y, 0.1f).item() == doctest::Approx(0.9 * expect + 0.1 * smooth));
    CHECK_THROWS_AS(cross_entropy(logits, {0, 3}), tt::Error);
}

TEST_CASE("cat, stack, where") {
    auto a = Tensor::from({1, 2, 3, 4}, {2, 2});
    auto b = Tensor::from({5, 6}, {1, 2});
    CHECK_VEC(cat<float>({a, b}, 0), {1, 2, 3, 4, 5, 6});
    CHECK_VEC(cat<float>({a, a.t()}, 1), {1, 2, 1, 3, 3, 4, 2, 4});
    CHECK(stack<float>({a, a}, 0).shape() == Shape{2, 2, 2});
    CHECK_VEC(stack<float>({a, a * 2}, 2), {1, 2, 2, 4, 3, 6, 4, 8});
    CHECK_VEC(where(Tensor::from({1, 0}, {2}), Tensor::from({1, 2}, {2}), Tensor::scalar(-1)), {1, -1});
}

TEST_CASE("matmul shapes and values") {
    auto a = Tensor::from({1, 2, 3, 4, 5, 6}, {2, 3});
    auto b = Tensor::from({7, 8, 9, 10, 11, 12}, {3, 2});
    CHECK_VEC(matmul(a, b), {58, 64, 139, 154});
    CHECK_VEC(matmul(b.t(), a.t()), {58, 139, 64, 154});  // strided operands, no copies
    CHECK_VEC(matmul(Tensor::from({1, 2, 3}, {3}), Tensor::from({4, 5, 6}, {3})), {32});
    CHECK(matmul(Tensor::from({1, 2, 3}, {3}), Tensor::from({4, 5, 6}, {3})).dim() == 0);
    CHECK_VEC(matmul(a, Tensor::from({1, 1, 1}, {3})), {6, 15});
    CHECK_VEC(matmul(Tensor::from({1, 1}, {2}), a), {5, 7, 9});
    auto batch = Tensor::randn({4, 1, 5, 3});
    auto rhs = Tensor::randn({6, 3, 2});
    auto c = matmul(batch, rhs);
    CHECK(c.shape() == Shape{4, 6, 5, 2});
    auto ref = matmul(batch[2][0], rhs[5]);
    CHECK(allclose(c[2][5], ref, 1e-5, 1e-5));
    CHECK_THROWS_AS(matmul(a, a), tt::Error);
}

TEST_CASE("linear equals x @ w^T + b") {
    manual_seed(3);
    auto x = Tensor::randn({7, 5}), w = Tensor::randn({4, 5}), b = Tensor::randn({4});
    CHECK(allclose(linear(x, w, b), matmul(x, w.t()) + b, 1e-5, 1e-5));
    auto x3 = Tensor::randn({2, 3, 5});
    CHECK(linear(x3, w, b).shape() == Shape{2, 3, 4});
    CHECK(allclose(linear(x3, w)[1], matmul(x3[1], w.t()), 1e-5, 1e-5));
}

TEST_CASE("conv2d matches a direct convolution") {
    manual_seed(11);
    for (auto [stride, pad] : std::vector<std::pair<int64_t, int64_t>>{{1, 0}, {1, 1}, {2, 1}, {2, 0}, {3, 2}}) {
        auto x = Tensor::randn({2, 3, 7, 6}), w = Tensor::randn({4, 3, 3, 3}), b = Tensor::randn({4});
        auto y = conv2d(x, w, b, stride, pad);
        const int64_t OH = (7 + 2 * pad - 3) / stride + 1, OW = (6 + 2 * pad - 3) / stride + 1;
        REQUIRE(y.shape() == Shape{2, 4, OH, OW});
        for (int64_t n = 0; n < 2; ++n)
            for (int64_t o = 0; o < 4; ++o)
                for (int64_t oh = 0; oh < OH; ++oh)
                    for (int64_t ow = 0; ow < OW; ++ow) {
                        double acc = b.at({o});
                        for (int64_t c = 0; c < 3; ++c)
                            for (int64_t i = 0; i < 3; ++i)
                                for (int64_t j = 0; j < 3; ++j) {
                                    const int64_t ih = oh * stride - pad + i, iw = ow * stride - pad + j;
                                    if (ih >= 0 && ih < 7 && iw >= 0 && iw < 6)
                                        acc += x.at({n, c, ih, iw}) * w.at({o, c, i, j});
                                }
                        CHECK(y.at({n, o, oh, ow}) == doctest::Approx(acc).epsilon(1e-4));
                    }
    }
}

TEST_CASE("pooling") {
    auto x = Tensor::arange(0, 16).reshape({1, 1, 4, 4});
    CHECK_VEC(max_pool2d(x, 2), {5, 7, 13, 15});
    CHECK_VEC(avg_pool2d(x, 2), {2.5f, 4.5f, 10.5f, 12.5f});
    CHECK_VEC(max_pool2d(x, 3, 1), {10, 11, 14, 15});
}

TEST_CASE("dropout, embedding, layer_norm") {
    manual_seed(1);
    auto x = Tensor::ones({10000});
    auto d = dropout(x, 0.25f, true);
    int64_t zeros = 0;
    for (float v : d.to_vector()) {
        if (v == 0) ++zeros;
        else CHECK(v == doctest::Approx(1 / 0.75f));
    }
    CHECK(zeros == doctest::Approx(2500).epsilon(0.08));
    CHECK(dropout(x, 0.25f, false).is_same(x));

    auto w = Tensor::arange(0, 6).reshape({3, 2});
    CHECK_VEC(embedding(w, {2, 0, 2}), {4, 5, 0, 1, 4, 5});

    auto ln = layer_norm(Tensor::from({1, 2, 3, 4, 2, 2, 2, 2}, {2, 4}), Tensor(), Tensor(), 0.0f);
    CHECK(ln.sum({1}).to_vector()[0] == doctest::Approx(0).scale(1));
    CHECK(var(ln[0], {0}).item() == doctest::Approx(1));
}

TEST_CASE("allclose / max_abs_diff") {
    auto a = Tensor::from({1, 2}, {2});
    CHECK(allclose(a, a + 1e-7f));
    CHECK_FALSE(allclose(a, a + 1e-2f));
    CHECK(max_abs_diff(a, a * 2) == 2);
}
