// Every differentiable op, checked against central finite differences in
// double precision, including broadcast and non-contiguous (strided) inputs.

#include <cmath>

#include "helpers.h"

namespace {

using In = std::vector<TensorD>;

TensorD rnd(const Shape& s) { return TensorD::randn(s, true); }

// Leaf whose memory layout is transposed (non-contiguous).
TensorD rnd_t(int64_t rows, int64_t cols) { return TensorD::randn({cols, rows}).t().detach().requires_grad_(); }

// Pushes values away from a kink at `at` so finite differences are valid.
TensorD away(TensorD t, double at = 0.0, double margin = 0.05) {
    for (int64_t i = 0; i < t.numel(); ++i) {
        double& v = t.data()[i];
        if (std::abs(v - at) < margin) v = at + (v >= at ? 1 : -1) * (margin + 0.3);
    }
    return t;
}

TensorD positive(const Shape& s) {
    TensorD t = TensorD::rand(s);
    for (int64_t i = 0; i < t.numel(); ++i) t.data()[i] = 0.5 + 2 * t.data()[i];
    return t.requires_grad_();
}

void check(const char* name, const GradcheckFn& f, const In& in) {
    const GradcheckResult r = gradcheck(f, in);
    const std::string label = std::string(name) + ": " + r.message;
    INFO(label);
    CHECK(r.ok);
    CHECK(r.checked > 0);
    // The backward pass must itself be differentiable (create_graph), and right.
    int64_t n = 0;
    for (auto& t : in) n += t.numel();
    if (n > 200) return;  // quadratic cost
    const GradcheckResult r2 = gradgradcheck(f, in);
    const std::string label2 = std::string(name) + " (second order): " + r2.message;
    INFO(label2);
    CHECK(r2.ok);
}

}  // namespace

TEST_CASE("gradcheck: binary ops with broadcasting") {
    manual_seed(100);
    check("add", [](const In& x) { return x[0] + x[1]; }, {rnd({3, 4}), rnd({4})});
    check("sub", [](const In& x) { return x[0] - x[1]; }, {rnd({2, 1, 4}), rnd({3, 1})});
    check("mul", [](const In& x) { return x[0] * x[1]; }, {rnd({3, 4}), rnd({3, 1})});
    check("div", [](const In& x) { return x[0] / x[1]; }, {rnd({2, 3}), positive({3})});
    check("maximum", [](const In& x) { return maximum(x[0], x[1]); }, {rnd({4, 3}), rnd({3})});
    check("minimum", [](const In& x) { return minimum(x[0], x[1]); }, {rnd({4, 3}), rnd({4, 1})});
    check("where", [](const In& x) { return where(TensorD::from({1, 0, 1}, {3}), x[0], x[1]); },
          {rnd({2, 3}), rnd({3})});
    check("mul (strided)", [](const In& x) { return x[0] * x[1]; }, {rnd_t(3, 4), rnd_t(3, 4)});
    check("same tensor twice", [](const In& x) { return x[0] * x[0] + x[0]; }, {rnd({5})});
}

TEST_CASE("gradcheck: scalar and unary ops") {
    manual_seed(101);
    check("add_scalar", [](const In& x) { return x[0] + 2.5; }, {rnd({4})});
    check("rsub", [](const In& x) { return 3.0 - x[0]; }, {rnd({4})});
    check("mul_scalar", [](const In& x) { return x[0] * -1.5; }, {rnd({4})});
    check("rdiv", [](const In& x) { return 2.0 / x[0]; }, {positive({4})});
    check("pow", [](const In& x) { return pow(x[0], 2.7); }, {positive({4})});
    check("square", [](const In& x) { return square(x[0]); }, {rnd({4})});
    check("neg", [](const In& x) { return -x[0]; }, {rnd({4})});
    check("exp", [](const In& x) { return exp(x[0]); }, {rnd({3, 2})});
    check("log", [](const In& x) { return log(x[0]); }, {positive({3, 2})});
    check("sqrt", [](const In& x) { return sqrt(x[0]); }, {positive({3, 2})});
    check("abs", [](const In& x) { return abs(x[0]); }, {away(rnd({6}))});
    check("sin", [](const In& x) { return sin(x[0]); }, {rnd({5})});
    check("cos", [](const In& x) { return cos(x[0]); }, {rnd({5})});
    check("relu", [](const In& x) { return relu(x[0]); }, {away(rnd({6}))});
    check("leaky_relu", [](const In& x) { return leaky_relu(x[0], 0.1); }, {away(rnd({6}))});
    check("gelu", [](const In& x) { return gelu(x[0]); }, {rnd({6})});
    check("silu", [](const In& x) { return silu(x[0]); }, {rnd({6})});
    check("sigmoid", [](const In& x) { return sigmoid(x[0]); }, {rnd({6})});
    check("tanh", [](const In& x) { return tanh(x[0]); }, {rnd({6})});
    check("clamp", [](const In& x) { return clamp(x[0], -0.5, 0.5); }, {away(away(rnd({8}), -0.5), 0.5)});
    check("exp (strided)", [](const In& x) { return exp(x[0]); }, {rnd_t(3, 2)});
}

TEST_CASE("gradcheck: reductions") {
    manual_seed(102);
    check("sum", [](const In& x) { return x[0].sum(); }, {rnd({2, 3})});
    check("sum dims", [](const In& x) { return x[0].sum({0, 2}); }, {rnd({2, 3, 4})});
    check("sum keepdim", [](const In& x) { return x[0].sum({1}, true); }, {rnd({2, 3, 4})});
    check("sum strided", [](const In& x) { return x[0].sum({0}); }, {rnd_t(3, 5)});
    check("mean", [](const In& x) { return x[0].mean({1}); }, {rnd({3, 4})});
    check("var", [](const In& x) { return var(x[0], {1}, false, true); }, {rnd({3, 4})});
    check("max dim", [](const In& x) { return x[0].max(1); }, {rnd({3, 5})});
    check("max all", [](const In& x) { return x[0].max(); }, {rnd({3, 5})});
    check("min dim", [](const In& x) { return min(x[0], 0, true); }, {rnd({3, 5})});
    check("logsumexp", [](const In& x) { return logsumexp(x[0], 1); }, {rnd({3, 5})});
    check("sum_to", [](const In& x) { return sum_to(x[0], {3, 1}); }, {rnd({2, 3, 4})});
}

TEST_CASE("gradcheck: views and joins") {
    manual_seed(103);
    check("transpose", [](const In& x) { return x[0].transpose(0, 2) * TensorD::arange(1, 3); }, {rnd({2, 3, 4})});
    check("permute", [](const In& x) { return x[0].permute({2, 0, 1}).contiguous(); }, {rnd({2, 3, 4})});
    check("slice step", [](const In& x) { return x[0].slice(1, 1, 6, 2); }, {rnd({3, 7})});
    check("select", [](const In& x) { return x[0].select(1, -1); }, {rnd({3, 4})});
    check("narrow", [](const In& x) { return x[0].narrow(0, 1, 2); }, {rnd({4, 2})});
    check("expand", [](const In& x) { return x[0].expand({4, 3, 2}); }, {rnd({3, 1})});
    check("reshape strided", [](const In& x) { return x[0].reshape({-1}); }, {rnd_t(3, 4)});
    check("view", [](const In& x) { return x[0].view({4, 3}); }, {rnd({2, 6})});
    check("squeeze/unsqueeze", [](const In& x) { return x[0].unsqueeze(1).squeeze(); }, {rnd({3, 1, 2})});
    check("flatten", [](const In& x) { return x[0].flatten(1); }, {rnd({2, 3, 2})});
    check("cat", [](const In& x) { return cat<double>({x[0], x[1].t()}, 0); }, {rnd({2, 3}), rnd({3, 4})});
    check("stack", [](const In& x) { return stack<double>({x[0], x[1]}, 1); }, {rnd({2, 3}), rnd({2, 3})});
    check("clone", [](const In& x) { return x[0].clone() * 2.0; }, {rnd({3})});
}

TEST_CASE("gradcheck: matmul and linear") {
    manual_seed(104);
    check("matmul 2d", [](const In& x) { return matmul(x[0], x[1]); }, {rnd({3, 4}), rnd({4, 5})});
    check("matmul strided", [](const In& x) { return matmul(x[0], x[1]); }, {rnd_t(3, 4), rnd_t(4, 2)});
    check("matmul batched broadcast", [](const In& x) { return matmul(x[0], x[1]); },
          {rnd({2, 1, 3, 4}), rnd({3, 4, 2})});
    check("matmul vec-mat", [](const In& x) { return matmul(x[0], x[1]); }, {rnd({4}), rnd({4, 3})});
    check("matmul mat-vec", [](const In& x) { return matmul(x[0], x[1]); }, {rnd({3, 4}), rnd({4})});
    check("matmul dot", [](const In& x) { return matmul(x[0], x[1]); }, {rnd({4}), rnd({4})});
    check("matmul large (packed path)", [](const In& x) { return matmul(x[0], x[1]); },
          {rnd({37, 41}), rnd({41, 23})});
    check("linear", [](const In& x) { return linear(x[0], x[1], x[2]); }, {rnd({5, 4}), rnd({3, 4}), rnd({3})});
    check("linear 3d, no bias", [](const In& x) { return linear(x[0], x[1]); }, {rnd({2, 3, 4}), rnd({5, 4})});
}

TEST_CASE("gradcheck: nn functions and losses") {
    manual_seed(105);
    check("softmax dim 1", [](const In& x) { return softmax(x[0], 1); }, {rnd({3, 4})});
    check("softmax dim 0 strided", [](const In& x) { return softmax(x[0], 0); }, {rnd_t(3, 4)});
    check("log_softmax", [](const In& x) { return log_softmax(x[0], -1); }, {rnd({2, 3, 4})});
    const std::vector<int64_t> y = {2, 0, 3};
    check("cross_entropy", [&](const In& x) { return cross_entropy(x[0], y); }, {rnd({3, 4})});
    check("cross_entropy smoothed", [&](const In& x) { return cross_entropy(x[0], y, 0.2); }, {rnd({3, 4})});
    check("nll_loss", [&](const In& x) { return nll_loss(log_softmax(x[0], 1), y); }, {rnd({3, 4})});
    check("mse_loss", [](const In& x) { return mse_loss(x[0], x[1]); }, {rnd({3, 2}), rnd({3, 2})});
    check("bce_with_logits", [](const In& x) { return binary_cross_entropy_with_logits(x[0], x[1]); },
          {rnd({5}), TensorD::rand({5}, true)});
    check("layer_norm", [](const In& x) { return layer_norm(x[0], x[1], x[2]); }, {rnd({3, 5}), rnd({5}), rnd({5})});
    check("layer_norm no affine", [](const In& x) { return layer_norm(x[0], TensorD(), TensorD()); }, {rnd({2, 2, 4})});
    check("embedding", [](const In& x) { return embedding(x[0], {1, 3, 1, 0}); }, {rnd({4, 3})});
}

TEST_CASE("gradcheck: conv2d and pooling") {
    manual_seed(106);
    for (auto [s, p] : std::vector<std::pair<int64_t, int64_t>>{{1, 0}, {1, 1}, {2, 1}}) {
        check("conv2d", [s = s, p = p](const In& x) { return conv2d(x[0], x[1], x[2], s, p); },
              {rnd({2, 2, 5, 5}), rnd({3, 2, 3, 3}), rnd({3})});
    }
    check("conv2d no bias, rectangular", [](const In& x) { return conv2d(x[0], x[1], TensorD(), 1, 0); },
          {rnd({1, 2, 4, 6}), rnd({2, 2, 2, 3})});
    check("max_pool2d", [](const In& x) { return max_pool2d(x[0], 2); }, {rnd({2, 2, 4, 4})});
    check("max_pool2d overlapping", [](const In& x) { return max_pool2d(x[0], 3, 1); }, {rnd({1, 1, 5, 5})});
    check("avg_pool2d", [](const In& x) { return avg_pool2d(x[0], 2, 1); }, {rnd({1, 2, 4, 4})});
}

TEST_CASE("gradcheck: a small network end to end") {
    manual_seed(107);
    const std::vector<int64_t> y = {1, 0, 2, 1};
    check("mlp", [&](const In& x) {
        auto h = tanh(linear(x[0], x[1], x[2]));
        auto logits = linear(layer_norm(h, TensorD(), TensorD()), x[3]);
        return cross_entropy(logits, y);
    }, {rnd({4, 5}), rnd({6, 5}), rnd({6}), rnd({3, 6})});
    check("cnn", [&](const In& x) {
        auto h = relu(conv2d(x[0], x[1], TensorD(), 1, 1));
        auto pooled = avg_pool2d(h, 2).flatten(1);
        return cross_entropy(linear(pooled, x[2]), y);
    }, {rnd({4, 1, 4, 4}), rnd({2, 1, 3, 3}), rnd({3, 8})});
}

TEST_CASE("gradcheck: indexing, padding, ordering") {
    manual_seed(108);
    check("gather", [](const In& x) { return gather<double>(x[0], 1, {0, 2, 2, 1, 0, 0}, {2, 3}); }, {rnd({3, 4})});
    check("scatter_add", [](const In& x) { return scatter_add<double>({3, 3}, 0, {0, 2, 2, 1, 0, 0}, x[0]); }, {rnd({2, 3})});
    check("index_select", [](const In& x) { return index_select(x[0], 1, {3, 0, 3}); }, {rnd({2, 4, 2})});
    check("masked_select", [](const In& x) { return masked_select(x[0], TensorD::from({1, 0, 1, 1, 0, 0}, {2, 3})); }, {rnd({2, 3})});
    check("masked_fill", [](const In& x) { return masked_fill(x[0], TensorD::from({1, 0, 1}, {3}), -7.0); }, {rnd({2, 3})});
    check("pad", [](const In& x) { return pad(x[0], {{1, 0}, {2, 1}}, 3.0); }, {rnd_t(2, 3)});
    check("split", [](const In& x) { auto p = split(x[0], 2, 1); return p[0] * p[1]; }, {rnd({3, 4})});
    check("repeat", [](const In& x) { return repeat(x[0], {2, 1, 3}); }, {rnd({2, 2})});
    check("cumsum", [](const In& x) { return cumsum(x[0], 0); }, {rnd({4, 2})});
    check("tril", [](const In& x) { return tril(x[0], -1); }, {rnd({3, 4})});
    check("sort", [](const In& x) { return sort(x[0], 0, true).values; }, {rnd({5, 2})});
    check("topk", [](const In& x) { return topk(x[0], 2).values; }, {rnd({3, 5})});
    check("index_add_rows", [](const In& x) { return index_add_rows(x[0], {1, 1, 3}, 4); }, {rnd({3, 2})});
    check("einsum batched", [](const In& x) { return einsum<double>("bij,bjk->ikb", {x[0], x[1]}); }, {rnd({2, 3, 2}), rnd({2, 2, 3})});
    check("einsum three, trace", [](const In& x) { return einsum<double>("ii,ij,k->jk", {x[0], x[1], x[2]}); }, {rnd({3, 3}), rnd({3, 2}), rnd({2})});
}

TEST_CASE("gradcheck reports a wrong gradient") {
    // A deliberately broken op: forward x^2, backward claims 3x.
    auto broken = [](const In& x) {
        TensorD out = x[0].detach() * x[0].detach();
        set_history<double>(out, "Broken", {&x[0]}, [x0 = x[0].detach()](const TensorD& g) -> std::vector<TensorD> {
            return {g * x0 * 3.0};
        });
        return out;
    };
    auto r = gradcheck(broken, {TensorD::from({1, 2}, {2}, true)});
    CHECK_FALSE(r.ok);
    CHECK(r.message.find("analytic") != std::string::npos);
}
