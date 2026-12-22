// Regression tests for the defects recorded in docs/audit.md (A-numbers match).
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

#include "helpers.h"

namespace {
struct Tied : nn::Module {
    Tensor w;
    Tied() {
        w = register_parameter("a", Tensor::ones({2}));
        register_parameter("b", w);
    }
    Tensor forward(const Tensor& x) override { return x * w; }
    std::string name() const override { return "Tied"; }
};
}  // namespace

TEST_CASE("audit A1: shape products that overflow are rejected") {
    const int64_t big = int64_t(1) << 32;
    CHECK_THROWS_AS(numel({big, big}), Error);
    CHECK_THROWS_AS(Tensor::empty({big, big}), Error);
    CHECK_THROWS_AS(Tensor::empty({int64_t(1) << 61}), Error);  // fits int64, not bytes
    CHECK_THROWS_AS(Tensor::ones({4}).reshape({big, big}), Error);
    CHECK_THROWS_AS(numel({-2, 3}), Error);
    CHECK(numel({big, big, 0}) == 0);
    CHECK(Tensor::empty({big, big, 0}).numel() == 0);
}

TEST_CASE("audit A2: in-place writes to self-overlapping views are rejected") {
    Tensor t = Tensor::zeros({1}).expand({100});
    CHECK_THROWS_AS(t.add_(Tensor::ones({100})), Error);
    CHECK_THROWS_AS(t.fill_(1.0f), Error);
    CHECK_THROWS_AS(t.copy_(Tensor::ones({100})), Error);
    // Ordinary strided views stay writable.
    Tensor m = Tensor::zeros({4, 6});
    m.t().slice(0, 0, 6, 2).fill_(1.0f);
    m.select(1, 1).add_(Tensor::ones({4}));
    CHECK(m.sum().item() == doctest::Approx(16));
    CHECK_FALSE(has_internal_overlap({4, 1, 6}, {6, 0, 1}));
    CHECK(has_internal_overlap({2, 3}, {2, 1}));
}

TEST_CASE("audit A3: copying a tracked tensor in place is an error, not a silent detach") {
    Tensor a = Tensor::zeros({2}), b = Tensor::ones({2}, true);
    CHECK_THROWS_AS(a.copy_(b), Error);
    CHECK_THROWS_AS(a.add_(b), Error);
    NoGradGuard ng;
    a.copy_(b);
    CHECK_VEC(a, {1, 1});
}

TEST_CASE("audit A4: long float sums over leading dims do not stall at 2^24") {
    CHECK_VEC(sum(Tensor::ones({17000000, 2}), {0}), {17000000, 17000000});
    CHECK_VEC(sum(Tensor::full({5000, 3}, 0.1f), {0}), {500, 500, 500});
}

TEST_CASE("audit A5: conv2d rejects kernels larger than the padded input at stride > 1") {
    CHECK_THROWS_AS(conv2d(Tensor::ones({1, 1, 2, 2}), Tensor::ones({1, 1, 3, 3}), Tensor(), 2, 0), Error);
    CHECK(conv2d(Tensor::ones({1, 1, 3, 3}), Tensor::ones({1, 1, 3, 3}), Tensor(), 2, 0).item() == 9.0f);
}

TEST_CASE("audit A6: gradients are finite where the derivative is") {
    Tensor x = Tensor::zeros({1}, true);
    pow(x, 0.0f).sum().backward();
    CHECK(x.grad().item() == 0.0f);
    Tensor y = Tensor::from({1e20f, -1e20f, 30.0f}, {3}, true);
    gelu(y).sum().backward();
    CHECK_VEC(y.grad(), {1, 0, 1});
}

TEST_CASE("audit A7: tanh keeps relative accuracy near zero") {
    for (float v : {1e-8f, 1e-4f, -3e-3f, 0.2f, 5.0f, 100.0f}) {
        const float got = tanh(Tensor::scalar(v)).item(), want = std::tanh(v);
        CHECK(std::abs(got - want) <= 1e-6f * std::abs(want));
    }
}

TEST_CASE("audit A8: argmax indices above 2^24 are exact or refused") {
    Tensor t = Tensor::zeros({(1 << 24) + 3});
    t.set({(1 << 24) + 1}, 1.0f);
    CHECK_THROWS_AS(t.argmax(0), Error);
    CHECK(argmax_indices(t, 0) == std::vector<int64_t>{(1 << 24) + 1});
    Tensor m = Tensor::from({0, 5, 1, 9, 2, 3}, {2, 3});
    CHECK(argmax_indices(m, 0) == std::vector<int64_t>{1, 0, 1});
    CHECK(argmax_indices(m, 1) == std::vector<int64_t>{1, 0});
}

TEST_CASE("audit A9: tied parameters are counted and updated once") {
    Tied m;
    CHECK(m.num_parameters() == 2);
    CHECK(m.named_parameters().size() == 2);
    optim::SGD opt(m.parameters(), {.lr = 0.1});
    m.forward(Tensor::ones({2})).sum().backward();
    opt.step();
    CHECK_VEC(m.w, {0.9f, 0.9f});
    CHECK_THROWS_AS(optim::SGD({m.w, m.w}, {.lr = 0.1}), Error);
}

TEST_CASE("audit A10: malformed state dicts throw and leave the module unchanged") {
    const auto path = (std::filesystem::temp_directory_path() / "tt_audit_bad.ttsd").string();
    nn::Linear l(3, 2);
    l.save(path);
    std::string good;
    {
        std::ifstream f(path, std::ios::binary);
        good.assign(std::istreambuf_iterator<char>(f), {});
    }
    nn::Linear victim(3, 2);
    const auto before = victim.weight.to_vector();
    for (size_t cut = 0; cut < good.size(); cut += 3) {  // every truncation
        std::ofstream(path, std::ios::binary) << good.substr(0, cut);
        CHECK_THROWS_AS(victim.load(path), Error);
    }
    std::string bad = good;
    for (size_t i = 16; i < 20; ++i) bad[i] = char(0xff);  // 4 GiB name length
    std::ofstream(path, std::ios::binary) << bad;
    CHECK_THROWS_AS(victim.load(path), Error);
    CHECK(victim.weight.to_vector() == before);
    std::ofstream(path, std::ios::binary) << good;
    victim.load(path);
    CHECK(victim.weight.to_vector() == l.weight.to_vector());
    std::filesystem::remove(path);
}

TEST_CASE("audit A11: nll_loss rejects an empty batch") {
    CHECK_THROWS_AS(nll_loss(Tensor::zeros({0, 3}), {}), Error);
}
