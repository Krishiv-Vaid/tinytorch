#pragma once
// Every differentiable op as a function of one flat vector (multi-input ops cut
// theirs out of it), shared by the forward-mode and graph-compiler tests.

#include <functional>
#include <string>
#include <vector>

#include "helpers.h"

struct OpCase {
    std::string name;
    int64_t n;  // length of the input vector
    TensorFn<double> f;
    bool positive = false;           // draw inputs from [0.5, 1.5) instead of N(0, 1)
    bool compiles_backward = true;   // false: the gradient depends on data in a way capture rejects
    bool compiles = true;
};

inline TensorD cut(const TensorD& x, int64_t from, const Shape& s) { return x.narrow(0, from, numel(s)).reshape(s); }

inline std::vector<OpCase> op_table() {
    using D = TensorD;
    std::vector<OpCase> t;
    auto add_case = [&](const char* n, int64_t len, TensorFn<double> f, bool pos = false, bool back = true, bool comp = true) {
        t.push_back({n, len, std::move(f), pos, back, comp});
    };
    auto two = [](const D& x, auto op) { return op(cut(x, 0, {3, 4}), cut(x, 12, {4})); };  // broadcasts
    add_case("add", 16, [=](const D& x) { return two(x, [](auto a, auto b) { return add(a, b); }); });
    add_case("sub", 16, [=](const D& x) { return two(x, [](auto a, auto b) { return sub(a, b); }); });
    add_case("mul", 16, [=](const D& x) { return two(x, [](auto a, auto b) { return mul(a, b); }); });
    add_case("div", 16, [=](const D& x) { return two(x, [](auto a, auto b) { return div(a, b); }); }, true);
    add_case("maximum", 16, [=](const D& x) { return two(x, [](auto a, auto b) { return maximum(a, b); }); });
    add_case("minimum", 16, [=](const D& x) { return two(x, [](auto a, auto b) { return minimum(a, b); }); });
    add_case("scalar ops", 6, [](const D& x) { return rdiv_scalar(rsub_scalar(mul_scalar(add_scalar(x, 0.3), -1.7), 9.0), 2.0); }, true);
    add_case("pow 2.5", 6, [](const D& x) { return pow(x, 2.5); }, true);
    add_case("neg", 6, [](const D& x) { return neg(x); });
    add_case("exp", 6, [](const D& x) { return exp(x); });
    add_case("log", 6, [](const D& x) { return log(x); }, true);
    add_case("sqrt", 6, [](const D& x) { return sqrt(x); }, true);
    add_case("abs", 6, [](const D& x) { return abs(x); });
    add_case("square", 6, [](const D& x) { return square(x); });
    add_case("sin", 6, [](const D& x) { return sin(x); });
    add_case("cos", 6, [](const D& x) { return cos(x); });
    add_case("relu", 6, [](const D& x) { return relu(x); });
    add_case("leaky_relu", 6, [](const D& x) { return leaky_relu(x, 0.1); });
    add_case("gelu", 6, [](const D& x) { return gelu(x); });
    add_case("silu", 6, [](const D& x) { return silu(x); });
    add_case("sigmoid", 6, [](const D& x) { return sigmoid(x); });
    add_case("tanh", 6, [](const D& x) { return tanh(x); });
    add_case("clamp", 8, [](const D& x) { return clamp(x, -0.4, 0.6); });
    add_case("sum all", 6, [](const D& x) { return sum(x); });
    add_case("sum dims", 24, [](const D& x) { return sum(cut(x, 0, {2, 3, 4}), {0, 2}, true); });
    add_case("mean", 24, [](const D& x) { return mean(cut(x, 0, {2, 3, 4}), {1}); });
    add_case("var", 12, [](const D& x) { return var(cut(x, 0, {3, 4}), {1}, false, true); });
    add_case("max dim", 12, [](const D& x) { return max(cut(x, 0, {3, 4}), 1); }, false, false);
    add_case("min dim", 12, [](const D& x) { return min(cut(x, 0, {3, 4}), 0, true); }, false, false);
    add_case("max all", 12, [](const D& x) { return max(x); }, false, false);
    add_case("logsumexp", 12, [](const D& x) { return logsumexp(cut(x, 0, {3, 4}), 1); });
    add_case("sum_to", 12, [](const D& x) { return sum_to(cut(x, 0, {3, 4}), {3, 1}); });
    add_case("cat", 16, [](const D& x) { return cat<double>({cut(x, 0, {3, 4}), cut(x, 12, {1, 4})}, 0); });
    add_case("stack", 12, [](const D& x) { return stack<double>({cut(x, 0, {2, 3}), cut(x, 6, {2, 3})}, 1); });
    add_case("where", 12, [](const D& x) {
        return where(D::from({1, 0, 0, 1, 1, 0}, {6}), cut(x, 0, {6}), cut(x, 6, {6}));
    });
    add_case("matmul", 24, [](const D& x) { return matmul(cut(x, 0, {3, 4}), cut(x, 12, {4, 3})); });
    add_case("matmul batched", 48, [](const D& x) { return matmul(cut(x, 0, {2, 1, 3, 4}), cut(x, 24, {2, 4, 3})); });
    add_case("matmul vector", 16, [](const D& x) { return matmul(cut(x, 0, {3, 4}), cut(x, 12, {4})); });
    add_case("linear", 6 + 12 + 4, [](const D& x) { return linear(cut(x, 0, {2, 3}), cut(x, 6, {4, 3}), cut(x, 18, {4})); });
    add_case("views", 24, [](const D& x) {
        const D a = cut(x, 0, {2, 3, 4});
        return a.transpose(0, 2).permute({1, 0, 2}).slice(1, 0, 4, 2).select(2, 1).unsqueeze(1).expand({3, 2, 2}).squeeze(1);
    });
    add_case("softmax", 12, [](const D& x) { return softmax(cut(x, 0, {3, 4}), 0); });
    add_case("log_softmax", 12, [](const D& x) { return log_softmax(cut(x, 0, {3, 4}), 1); });
    add_case("cross_entropy", 12, [](const D& x) { return cross_entropy(cut(x, 0, {3, 4}), {1, 0, 3}, 0.1); });
    add_case("nll_loss", 12, [](const D& x) { return nll_loss(cut(x, 0, {3, 4}), {1, 0, 3}); });
    add_case("mse_loss", 12, [](const D& x) { return mse_loss(cut(x, 0, {6}), cut(x, 6, {6})); });
    add_case("bce_with_logits", 12, [](const D& x) { return binary_cross_entropy_with_logits(cut(x, 0, {6}), cut(x, 6, {6})); }, true);
    add_case("layer_norm", 20, [](const D& x) { return layer_norm(cut(x, 0, {3, 4}), cut(x, 12, {4}), cut(x, 16, {4})); });
    add_case("rms_norm", 16, [](const D& x) { return rms_norm(cut(x, 0, {3, 4}), cut(x, 12, {4})); });
    add_case("conv2d", 50 + 36 + 2, [](const D& x) {
        return conv2d(cut(x, 0, {1, 2, 5, 5}), cut(x, 50, {2, 2, 3, 3}), cut(x, 86, {2}), 2, 1);
    });
    add_case("conv2d grouped", 60 + 24, [](const D& x) {
        return conv2d(cut(x, 0, {1, 2, 5, 6}), cut(x, 60, {4, 1, 2, 3}), D(),
                      Conv2dOptions{.stride = {1, 2}, .padding = {1, 0}, .dilation = {2, 1}, .groups = 2});
    });
    add_case("conv_transpose2d_wide_output_padding", 12 + 12, [](const D& x) {
        return conv_transpose2d(cut(x, 0, {2, 1, 2, 3}), cut(x, 12, {1, 3, 2, 2}), D(), Conv2dOptions{.padding = {1, 0}, .dilation = {2, 3}}, {1, 2});
    });
    add_case("conv_transpose2d", 12 + 27 + 3, [](const D& x) {
        return conv_transpose2d(cut(x, 0, {2, 1, 2, 3}), cut(x, 12, {1, 3, 3, 3}), cut(x, 39, {3}), Conv2dOptions{.stride = {2, 2}, .padding = {1, 1}}, {1, 1});
    });
    add_case("conv1d", 16 + 12, [](const D& x) { return conv1d(cut(x, 0, {2, 2, 4}), cut(x, 16, {2, 2, 3}), D(), 1, 2, 2); });
    add_case("max_pool2d", 32, [](const D& x) { return max_pool2d(cut(x, 0, {1, 2, 4, 4}), 2); }, false, false);
    add_case("avg_pool2d", 32, [](const D& x) { return avg_pool2d(cut(x, 0, {1, 2, 4, 4}), 3, 1); });
    add_case("embedding", 8, [](const D& x) { return embedding(cut(x, 0, {4, 2}), {3, 0, 3}); });
    add_case("rotary", 24, [](const D& x) { return rotary(cut(x, 0, {2, 3, 4}), 2); });
    add_case("gather", 12, [](const D& x) { return gather(cut(x, 0, {3, 4}), 1, {0, 3, 2, 2, 1, 0}, {3, 2}); });
    add_case("cumsum", 12, [](const D& x) { return cumsum(cut(x, 0, {3, 4}), 1); });
    add_case("topk", 12, [](const D& x) { return topk(cut(x, 0, {3, 4}), 2, 1).values; }, false, false, false);
    add_case("pad", 6, [](const D& x) { return pad(cut(x, 0, {2, 3}), {{1, 0}, {0, 2}}); });
    // Two batches, four query heads sharing two key heads, tiles smaller than the sequence.
    auto att = [](const D& x, bool causal, bool mask) {
        const D q = cut(x, 0, {2, 4, 3, 2}), k = cut(x, 48, {2, 2, 5, 2}), v = cut(x, 88, {2, 2, 5, 2});
        return attention(q, k, v, {.causal = causal, .query_block = 2, .key_block = 2},
                         mask ? D::from({0, 1, 1, 0, 1, 0, 0, 0, 1, 1}, {2, 5}) : D());
    };
    add_case("attention", 128, [=](const D& x) { return att(x, false, false); });
    add_case("attention causal masked", 128, [=](const D& x) { return att(x, true, true); });
    return t;
}

inline TensorD case_input(const OpCase& c) {
    return c.positive ? TensorD::uniform({c.n}, 0.5, 1.5) : TensorD::randn({c.n});
}
