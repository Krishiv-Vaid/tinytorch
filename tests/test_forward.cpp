// Native forward mode: every op's tangent rule against finite differences and
// against reverse mode, and the two orders of mixing the modes.
#include <cmath>

#include "op_table.h"

namespace {

double rel_error(const TensorD& a, const TensorD& b) {
    const double scale = std::max(abs(b).max().item(), 1.0);
    return abs(a - b).max().item() / scale;
}

// A scalar with a nonzero, input-dependent Hessian built on top of f.
TensorFn<double> loss_of(const OpCase& c, const TensorD& w) {
    return [&c, w](const TensorD& x) {
        const TensorD y = c.f(x);
        return sum(mul(sin(y), w.reshape(y.shape())));
    };
}

}  // namespace

TEST_CASE("forward mode: every op matches central differences and the double-vjp product") {
    manual_seed(21);
    for (const OpCase& c : op_table()) {
        CAPTURE(c.name);
        const TensorD x = case_input(c), v = TensorD::randn({c.n});
        const auto [y, dy] = jvp(c.f, x, v);
        CHECK(allclose(y, c.f(x), 0.0, 0.0));
        const double h = 1e-6;
        const TensorD fd = (c.f(x + v * h) - c.f(x - v * h)) * (0.5 / h);
        CHECK(rel_error(dy, fd) < 1e-7);
        CHECK(abs(dy).max().item() > 1e-3);
        CHECK(rel_error(dy, jvp_by_double_vjp(c.f, x, v).second) < 1e-12);
    }
}

TEST_CASE("Hessian-vector products: forward over reverse = reverse over reverse = differences of the gradient") {
    manual_seed(22);
    for (const OpCase& c : op_table()) {
        CAPTURE(c.name);
        const TensorD x = case_input(c), v = TensorD::randn({c.n}), w = TensorD::randn({c.f(x).numel()});
        const TensorFn<double> L = loss_of(c, w);
        const TensorD fr = hvp(L, x, v).second, rr = hvp(L, x, v, HvpMode::ReverseOverReverse).second;
        CHECK(rel_error(fr, rr) < 1e-11);
        auto g = [&](const TensorD& z) { return vjp(L, z, TensorD::scalar(1.0)).second; };
        const double h = 1e-5;
        CHECK(rel_error(fr, (g(x + v * h) - g(x - v * h)) * (0.5 / h)) < 1e-6);
    }
}

TEST_CASE("reverse over forward: tangents of a differentiable scope can be backpropagated") {
    manual_seed(23);
    for (const OpCase& c : op_table()) {
        CAPTURE(c.name);
        const TensorD x = case_input(c), v = TensorD::randn({c.n}), w = TensorD::randn({c.f(x).numel()});
        // d/dx <grad L(x), v> = H v as well.
        const TensorFn<double> L = loss_of(c, w);
        TensorD l = x.detach().clone();
        l.requires_grad_(true);
        TensorD t;
        {
            ForwardAD fwd(true);
            t = tangent_of(L(make_dual(l, v)));
        }
        REQUIRE(t.defined());
        const TensorD hv = grad<double>({t}, {l})[0];
        CHECK(rel_error(hv, hvp(L, x, v).second) < 1e-11);
    }
}

TEST_CASE("forward mode: scopes, tags and refusals") {
    const TensorD x = TensorD::from({1, 2}, {2}), v = TensorD::from({3, 4}, {2});
    CHECK_THROWS_AS(make_dual(x, v), Error);  // no scope
    TensorD stale;
    {
        ForwardAD a;
        CHECK_THROWS_AS(ForwardAD{}, Error);
        const TensorD d = make_dual(x, v);
        CHECK_FALSE(tangent_of(x).defined());
        CHECK_THROWS_AS(make_dual(d, v), Error);
        CHECK(allclose(tangent_of(d * d), TensorD::from({6, 16}, {2})));
        CHECK_FALSE(tangent_of(d.detach()).defined());
        TensorD m = d;
        CHECK_THROWS_AS(m.add_(v), Error);
        CHECK_THROWS_AS(TensorD::zeros({2}).copy_(d), Error);
        stale = d;
    }
    ForwardAD b;
    CHECK_FALSE(tangent_of(stale).defined());          // a tangent dies with its scope
    CHECK_FALSE(tangent_of(stale * stale).defined());  // and cannot leak into the next one
}

TEST_CASE("forward mode: detach stops tangents as it stops gradients") {
    const TensorD x = TensorD::from({2, 3}, {2}), v = TensorD::from({1, 10}, {2});
    const TensorFn<double> f = [](const TensorD& z) { return z * z.detach(); };
    CHECK(allclose(jvp(f, x, v).second, x * v));
    CHECK(allclose(jvp_by_double_vjp(f, x, v).second, x * v));
}

TEST_CASE("forward mode through whole models, and jacobians by rows and by columns") {
    manual_seed(24);
    const TensorD A = TensorD::randn({3, 5}), x = TensorD::randn({5});
    const TensorFn<double> f = [&](const TensorD& z) { return tanh(matmul(A, sin(z))); };
    CHECK(allclose(jacobian(f, x), jacobian_forward(f, x), 1e-12, 1e-14));
    // A checkpointed block passes tangents through as well.
    const TensorFn<double> g = [&](const TensorD& z) {
        return checkpoint<double>([&](const std::vector<TensorD>& in) { return f(in[0]); }, {z});
    };
    const TensorD v = TensorD::randn({5});
    CHECK(allclose(jvp(f, x, v).second, jvp(g, x, v).second, 0.0, 0.0));
    // hvp inside a function that is itself differentiated forward: the scope is
    // taken, so the inner product uses reverse over reverse.
    const TensorFn<double> cubic = [&](const TensorD& z) { return sum(z * z * z); };
    const TensorFn<double> inner = [&](const TensorD& z) { return hvp(cubic, z.detach(), v).second * z; };
    CHECK(allclose(jvp(inner, x, v).second, 6.0 * x * v * v, 1e-12, 1e-12));
}

TEST_CASE("third-order mixed mode is refused rather than wrong") {
    TensorD l = TensorD::from({0.3, -0.2}, {2}, true);
    ForwardAD fwd(true);
    const TensorD y = sum(exp(make_dual(l, TensorD::ones({2}))));
    CHECK_THROWS_AS(grad<double>({y}, {l}, {}, {.create_graph = true}), Error);
}

TEST_CASE("attention: second derivatives need O(T) memory") {
    // Peak extra memory of one Hessian-vector product must grow linearly in T.
    auto peak = [](int64_t T, HvpMode mode, bool tiled) {
        manual_seed(5);
        const Tensor x = Tensor::randn({1, 2, T, 8}), v = Tensor::randn({1, 2, T, 8});
        const TensorFn<float> f = [&](const Tensor& z) {
            const AttentionOptions opt{.causal = true};
            return sum(square(tiled ? attention(z, z, z, opt) : attention_reference(z, z, z, opt)));
        };
        reset_allocator_stats(caching_allocator());
        const uint64_t start = allocator_stats(caching_allocator()).bytes_in_use;
        (void)hvp(f, x, v, mode);
        return double(allocator_stats(caching_allocator()).peak_bytes_in_use - start);
    };
    for (HvpMode mode : {HvpMode::ForwardOverReverse, HvpMode::ReverseOverReverse}) {
        const double a = peak(256, mode, true), b = peak(1024, mode, true);
        CHECK(b / a < 4.5);
        CHECK(peak(1024, mode, false) / b > 10);
    }
}
