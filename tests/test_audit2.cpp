// Regression tests for the second audit (docs/audit.md, defects B1 to B12).
#include <cmath>
#include <limits>

#include "helpers.h"
#include "tinytorch/parallel.h"

namespace {
constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
using In = std::vector<TensorD>;

// Forward that is only non-finite while gradcheck probes it numerically.
GradcheckFn poisoned(double probe_value) {
    return [probe_value](const In& x) {
        TensorD o = x[0].detach() * 1.0;
        if (!GradMode::enabled()) {
            o.fill_(probe_value);
        } else {
            set_history<double>(o, "Wrong", {&x[0]}, [](const TensorD& g) -> In { return {g * 99.0}; });
        }
        return o;
    };
}
}  // namespace

TEST_CASE("audit B2: gradcheck rejects non-finite numeric derivatives") {
    const auto nan = gradcheck(poisoned(std::nan("")), {TensorD::from({1, 2}, {2}, true)});
    CHECK_FALSE(nan.ok);
    CHECK(std::isinf(nan.max_abs_error));
    // One-sided infinity: (inf - finite) / 2 eps = inf, and inf > inf is false.
    auto step = [](const In& x) {
        TensorD o = x[0].detach() * 1.0;
        if (!GradMode::enabled()) o.data()[0] = x[0].data()[0] > 1 ? HUGE_VAL : -HUGE_VAL;
        else set_history<double>(o, "Wrong", {&x[0]}, [](const TensorD& g) -> In { return {g * 99.0}; });
        return o;
    };
    CHECK_FALSE(gradcheck(step, {TensorD::from({1}, {1}, true)}).ok);
    // Infinite analytic gradient against a finite numeric one.
    auto inf_analytic = [](const In& x) {
        TensorD o = x[0].detach() * 1.0;
        set_history<double>(o, "Inf", {&x[0]}, [](const TensorD& g) -> In { return {g * HUGE_VAL}; });
        return o;
    };
    CHECK_FALSE(gradcheck(inf_analytic, {TensorD::from({1}, {1}, true)}).ok);
}

TEST_CASE("audit B3: a gradcheck that compares nothing fails") {
    auto f = [](const In& x) { return x[0] * 2.0; };
    const auto r = gradcheck(f, {TensorD::zeros({0}, true)});
    CHECK_FALSE(r.ok);
    CHECK(r.checked == 0);
    GradcheckOptions opt;
    opt.allow_empty = true;
    CHECK(gradcheck(f, {TensorD::zeros({0}, true)}, opt).ok);
}

TEST_CASE("audit B4: slice and narrow arithmetic does not overflow") {
    const Tensor t = Tensor::arange(0, 5);
    CHECK_VEC(t.slice(0, 1, 5, kMax), {1});
    CHECK_VEC(t.slice(0, 1, kMax, 3), {1, 4});
    CHECK(t.slice(0, 5, 5, kMax).numel() == 0);
    CHECK_THROWS_AS(t.narrow(0, 1, kMax), Error);
    CHECK_THROWS_AS(t.narrow(0, 6, 0), Error);
    CHECK(t.narrow(0, 5, 0).numel() == 0);
}

TEST_CASE("audit B5: expand, pad, repeat and arange reject impossible sizes") {
    CHECK_THROWS_AS(Tensor::ones({1}).expand({-3}), Error);
    CHECK_THROWS_AS(Tensor::ones({1, 1}).expand({int64_t(1) << 40, int64_t(1) << 40}), Error);
    CHECK(Tensor::ones({3, 1}).expand({-1, 2}).shape() == Shape{3, 2});
    CHECK_THROWS_AS(pad(Tensor::ones({4}), {{kMax, kMax}}), Error);
    CHECK_THROWS_AS(repeat(Tensor::ones({4}), {kMax / 2}), Error);
    CHECK_THROWS_AS(Tensor::arange(0, 1e30f), Error);
    CHECK_THROWS_AS(Tensor::arange(0, std::nanf("")), Error);
    CHECK_THROWS_AS(Tensor::arange(0, 1, 1e-38f), Error);
    CHECK(Tensor::arange(3, 0).numel() == 0);
    CHECK_VEC(Tensor::arange(3, 0, -1), {3, 2, 1});
}

TEST_CASE("audit B6: the recorded GELU derivative saturates instead of giving NaN") {
    const Tensor x = Tensor::from({1e20f, -1e20f, 30, -30, 0.5f}, {5}, true);
    const Tensor plain = grad<float>({gelu(x).sum()}, {x})[0];
    const Tensor rec = grad<float>({gelu(x).sum()}, {x}, {}, {.create_graph = true})[0];
    CHECK_VEC(rec.detach(), plain.to_vector());
    CHECK(rec.at({0}) == 1.0f);
    CHECK(rec.at({1}) == 0.0f);
}

TEST_CASE("audit B7: NaN propagates from either operand and through pooling") {
    const float nan = std::nanf("");
    const Tensor a = Tensor::from({nan, 1, nan}, {3}), b = Tensor::from({1, nan, nan}, {3});
    for (const Tensor& m : {maximum(a, b), minimum(a, b)})
        for (float v : m.to_vector()) CHECK(std::isnan(v));
    for (int at = 0; at < 4; ++at) {
        Tensor x = Tensor::from({1, 2, 3, 4}, {1, 1, 2, 2});
        x.data()[at] = nan;
        CHECK(std::isnan(max_pool2d(x, 2).item()));
    }
}

TEST_CASE("audit B8: in-place change of an attention key mask is detected") {
    manual_seed(3);
    const TensorD q = TensorD::randn({1, 1, 3, 2}, true), k = TensorD::randn({1, 1, 3, 2});
    TensorD mask = TensorD::ones({1, 3});
    const TensorD out = attention(q, k, k, {}, mask);
    mask.data()[0] = 0;
    mask.storage()->bump_version();
    CHECK_THROWS_AS(out.sum().backward(), Error);
}

TEST_CASE("audit B10: exceptions thrown by parallel kernels reach the caller") {
    // Large enough to be quantised by several threads.
    Tensor w = Tensor::ones({256, 64});
    w.data()[255 * 64] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_AS(Int8Weight::quantize(w), Error);
}

#ifdef _OPENMP
#include <omp.h>
TEST_CASE("audit B9, B11: results do not depend on the team OpenMP delivers") {
    manual_seed(4);
    const Tensor a = Tensor::randn({200, 300}), b = Tensor::randn({300, 170}), x = Tensor::randn({1 << 18});
    Tensor want = Tensor::empty({200, 170});
    gemm_reference<float>(200, 170, 300, 1, a.data(), 300, 1, b.data(), 170, 1, 0, want.data(), 170, 1);
    const int prev = num_threads();
    // CTest also runs this whole suite with OMP_THREAD_LIMIT=2, where most
    // regions get a smaller team than they ask for.
    for (int nt : {1, 2, 3, 4, 7}) {
        set_num_threads(nt);
        CHECK(max_abs_diff(matmul(a, b), want) < 1e-3f);
        CHECK(max_abs_diff(x * 2.0f, x + x) == 0.0f);
    }
    // Backward called from a caller's own parallel region, with more threads
    // there than num_threads(): per-part buffers must not be indexed by thread id.
    set_num_threads(1);
    const Tensor img = Tensor::randn({2, 1, 6, 6}), w0 = Tensor::randn({2, 1, 3, 3});
    Tensor ref = w0.clone().requires_grad_();
    conv2d(img, ref).sum().backward();
    double worst = 0;
#pragma omp parallel num_threads(4) reduction(max : worst)
    {
        Tensor w = w0.clone().requires_grad_();
        conv2d(img, w).sum().backward();
        worst = std::max(worst, double(max_abs_diff(w.grad(), ref.grad())));
    }
    CHECK(worst == 0.0);
    set_num_threads(prev);
}
#endif
