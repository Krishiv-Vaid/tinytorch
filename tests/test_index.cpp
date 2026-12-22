#include <cmath>
#include <limits>

#include "helpers.h"

TEST_CASE("gather, scatter_add and index_select") {
    const Tensor a = Tensor::arange(0, 6).reshape({2, 3});
    CHECK_VEC(gather<float>(a, 1, {2, 0, 1, 1}, {2, 2}), {2, 0, 4, 4});
    CHECK_VEC(gather<float>(a.t(), 0, {2, 1}, {1, 2}), {2, 4});  // strided input
    CHECK_VEC(scatter_add<float>({3}, 0, {0, 0, 2}, Tensor::from({1, 2, 3}, {3})), {3, 0, 3});
    CHECK_VEC(index_select(a, 1, {2, 2}), {2, 2, 5, 5});
    CHECK(index_select(a, 0, {}).shape() == Shape{0, 3});
    CHECK_THROWS_AS(gather<float>(a, 1, {3}, {1, 1}), Error);
    CHECK_THROWS_AS(index_select(a, 0, {-1}), Error);
}

TEST_CASE("masks, padding, splitting, repetition") {
    const Tensor a = Tensor::arange(0, 6).reshape({2, 3});
    CHECK_VEC(masked_select(a, Tensor::from({0, 1, 0, 1, 0, 1}, {2, 3})), {1, 3, 5});
    CHECK(masked_select(a, Tensor::zeros({2, 3})).shape() == Shape{0});
    CHECK_VEC(masked_fill(a, Tensor::from({1, 0, 0}, {3}), -1.0f), {-1, 1, 2, -1, 4, 5});
    CHECK_VEC(pad(Tensor::ones({1, 1}), {{0, 1}, {1, 0}}, 2.0f), {2, 1, 2, 2});
    auto p = split(a, 2, 1);
    REQUIRE(p.size() == 2);
    CHECK(p[1].shape() == Shape{2, 1});
    CHECK(p[0].shares_storage(a));
    CHECK(chunk(Tensor::zeros({7}), 3).size() == 3);
    CHECK_VEC(repeat(Tensor::from({1, 2}, {2}), {2, 2}), {1, 2, 1, 2, 1, 2, 1, 2});
    // Infinities outside the triangle are dropped, not turned into NaN.
    CHECK_VEC(tril(Tensor::full({2, 2}, std::numeric_limits<float>::infinity())).select(0, 0).slice(0, 1, 2), {0});
}

TEST_CASE("sort and topk: stable, NaN-aware, any dim") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto r = sort(Tensor::from({3, 1, nan, 1, 2}, {5}));
    CHECK(r.indices == std::vector<int64_t>{1, 3, 4, 0, 2});
    CHECK(std::isnan(r.values.at({4})));
    CHECK(sort(Tensor::from({3, 1, nan, 1, 2}, {5}), 0, true).indices == std::vector<int64_t>{2, 0, 4, 1, 3});
    auto t = topk(Tensor::from({1, 9, 3, 7, 5, 6}, {3, 2}), 2, 0);
    CHECK_VEC(t.values, {5, 9, 3, 7});
    CHECK(t.indices == std::vector<int64_t>{2, 0, 1, 1});
    CHECK_THROWS_AS(topk(Tensor::ones({2}), 3), Error);
    CHECK(sort(Tensor::zeros({0, 3}), 0).values.numel() == 0);
}

TEST_CASE("cumsum and einsum") {
    CHECK_VEC(cumsum(Tensor::arange(0, 6).reshape({2, 3}), 1), {0, 1, 3, 3, 7, 12});
    CHECK_VEC(cumsum(Tensor::arange(0, 6).reshape({2, 3}), 0), {0, 1, 2, 3, 5, 7});
    manual_seed(1);
    const TensorD a = TensorD::randn({3, 4}), b = TensorD::randn({4, 5}), s = TensorD::randn({4, 4});
    CHECK(allclose(einsum<double>("ij,jk->ik", {a, b}), matmul(a, b), 1e-12, 1e-12));
    CHECK(allclose(einsum<double>("ij,jk", {a, b}), matmul(a, b), 1e-12, 1e-12));
    CHECK(allclose(einsum<double>("ij->ji", {a}), a.t(), 0, 0));
    CHECK(allclose(einsum<double>("ij->", {a}), a.sum(), 1e-12, 1e-12));
    CHECK(allclose(einsum<double>("ij,ij->i", {a, a}), square(a).sum({1}), 1e-12, 1e-12));
    CHECK(allclose(einsum<double>("i,j->ij", {a.select(1, 0), b.select(1, 0)}),
                   a.select(1, 0).unsqueeze(1) * b.select(1, 0), 1e-12, 1e-12));
    double tr = 0;
    for (int64_t i = 0; i < 4; ++i) tr += s.at({i, i});
    CHECK(einsum<double>("ii->", {s}).item() == doctest::Approx(tr));
    CHECK_THROWS_AS(einsum<double>("ij,jk->ik", {a, a}), Error);
    CHECK_THROWS_AS(einsum<double>("ij->ik", {a}), Error);
}
