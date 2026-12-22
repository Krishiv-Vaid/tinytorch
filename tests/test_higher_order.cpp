// tt::grad, higher-order derivatives, functional transforms, checkpointing,
// hooks and anomaly mode, against closed forms.
#include <cmath>
#include <limits>

#include "helpers.h"

TEST_CASE("grad returns gradients without touching .grad, including for non-leaf inputs") {
    Tensor x = Tensor::from({1, 2, 3}, {3}, true), w = Tensor::full({3}, 2.0f, true);
    Tensor h = x * w;
    Tensor y = square(h).sum();
    auto g = grad<float>({y}, {h, x}, {}, {.retain_graph = true});
    CHECK_VEC(g[0], {4, 8, 12});
    CHECK_VEC(g[1], {8, 16, 24});
    CHECK_FALSE(x.grad().defined());
    CHECK_FALSE(w.grad().defined());
    Tensor unused = Tensor::ones({1}, true);
    CHECK_THROWS_AS(grad<float>({y}, {unused}, {}, {.retain_graph = true}), Error);
    CHECK_FALSE(grad<float>({y}, {unused}, {}, {.allow_unused = true})[0].defined());
    CHECK_THROWS_AS(grad<float>({y}, {x}), Error);  // graph was released by the previous call
}

TEST_CASE("third derivative of sin(x) * x^2") {
    TensorD x = TensorD::full({1}, 0.7, true);
    TensorD d = sin(x) * square(x);
    for (int i = 0; i < 3; ++i) d = grad<double>({d}, {x}, {}, {.create_graph = true})[0];
    const double v = 0.7, want = -v * v * std::cos(v) - 6 * v * std::sin(v) + 6 * std::cos(v);
    CHECK(d.item() == doctest::Approx(want).epsilon(1e-12));
}

TEST_CASE("jacobian, hessian, jvp, vjp and hvp agree with each other and with closed forms") {
    manual_seed(3);
    const TensorD A = TensorD::randn({4, 4}), x = TensorD::randn({4}), v = TensorD::randn({4});
    // f = x^T A x: H = A + A^T.
    const TensorFn<double> quad = [&](const TensorD& z) { return matmul(z, matmul(A, z)); };
    const TensorD H = hessian(quad, x);
    CHECK(allclose(H, A + A.t(), 1e-12, 1e-12));
    CHECK(allclose(hvp(quad, x, v).second, matmul(H, v), 1e-12, 1e-12));
    // A nonlinear map R^4 -> R^3.
    const TensorD B = TensorD::randn({3, 4}), u = TensorD::randn({3});
    const TensorFn<double> f = [&](const TensorD& z) { return softmax(tanh(matmul(B, z)), 0); };
    const TensorD J = jacobian(f, x);
    CHECK(J.shape() == Shape{3, 4});
    CHECK(allclose(jvp(f, x, v).second, matmul(J, v), 1e-10, 1e-12));
    CHECK(allclose(vjp(f, x, u).second, matmul(u, J), 1e-10, 1e-12));
    // Linear and constant functions have a zero Hessian.
    CHECK(hessian<double>([](const TensorD& z) { return z.sum(); }, x).abs().sum().item() == 0.0);
    CHECK(hvp<double>([](const TensorD& z) { return z.sum(); }, x, v).second.abs().sum().item() == 0.0);
}

TEST_CASE("gradient penalty trains through create_graph") {
    // L = |d/dx sum((w x)^2)|^2 = 4 w^4 x^2, dL/dw = 16 w^3 x^2.
    TensorD w = TensorD::full({1}, 1.5, true), x = TensorD::full({1}, 2.0, true);
    TensorD g = grad<double>({square(w * x).sum()}, {x}, {}, {.create_graph = true})[0];
    square(g).sum().backward();
    CHECK(w.grad().item() == doctest::Approx(16 * std::pow(1.5, 3) * 4));
}

TEST_CASE("create_graph refuses nodes that are not twice differentiable") {
    TensorD x = TensorD::ones({2}, true);
    TensorD y = x.detach() * 2.0;
    set_history<double>(y, "Custom", {&x}, [](const TensorD& g) -> std::vector<TensorD> { return {g * 2.0}; });
    CHECK_THROWS_WITH_AS(grad<double>({y.sum()}, {x}, {}, {.create_graph = true}),
                         doctest::Contains("Custom does not support create_graph"), Error);
}

TEST_CASE("checkpoint gives the same gradients, repeats dropout masks and frees activations") {
    manual_seed(9);
    Tensor w = Tensor::randn({64, 64}, true), x = Tensor::randn({16, 64}, true);
    auto block = [&](const Tensor& h) { return dropout(tanh(matmul(h, w)), 0.3f, true); };
    auto run = [&](bool ckpt) {
        manual_seed(10);
        w.zero_grad();
        x.zero_grad();
        Tensor h = x;
        for (int i = 0; i < 4; ++i)
            h = ckpt ? checkpoint<float>([&](const std::vector<Tensor>& in) { return block(in[0]); }, {h}) : block(h);
        const auto live = allocator_stats(caching_allocator()).bytes_in_use;
        const uint64_t before = generator()();
        square(h).sum().backward();
        return std::tuple{w.grad().clone(), x.grad().clone(), live, before, generator()()};
    };
    auto [gw, gx, live, r0, r1] = run(false);
    auto [cw, cx, clive, c0, c1] = run(true);
    CHECK(max_abs_diff(gw, cw) == 0.0f);
    CHECK(max_abs_diff(gx, cx) == 0.0f);
    CHECK(clive < live);
    CHECK(r0 == c0);
    CHECK(r1 == c1);  // the re-run does not disturb the global generator
}

TEST_CASE("hooks observe and replace gradients, for leaves and non-leaves") {
    Tensor x = Tensor::from({1, 2}, {2}, true);
    Tensor h = x * 3.0f;
    std::vector<float> seen;
    h.register_hook([&](const Tensor& g) { seen = g.to_vector(); return Tensor(); });
    int calls = 0;
    x.register_hook([&](const Tensor& g) { ++calls; return g * 10.0f; });
    (h + h * h + x).sum().backward();  // three paths into x's gradient, summed before the hook
    CHECK(seen == std::vector<float>{7, 13});
    CHECK(calls == 1);
    CHECK_VEC(x.grad(), {220, 400});
}

TEST_CASE("anomaly mode names the node that produced a NaN") {
    Tensor x = Tensor::from({0.0f, 1.0f}, {2}, true);
    Tensor y = (sqrt(x) * Tensor::from({0, 1}, {2})).sum();  // d sqrt at 0 = inf, times 0
    AnomalyGuard on;
    CHECK_THROWS_WITH_AS(y.backward(), doctest::Contains("SqrtBackward"), Error);
}

TEST_CASE("graph_to_dot lists every node and leaf once") {
    Tensor x = Tensor::ones({2}, true);
    const std::string dot = graph_to_dot((x * x).sum());
    CHECK(dot.find("SumBackward") != std::string::npos);
    CHECK(dot.find("MulBackward") != std::string::npos);
    CHECK(dot.find("leaf [2]") == dot.rfind("leaf [2]"));
}
