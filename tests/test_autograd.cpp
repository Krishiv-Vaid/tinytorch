#include "helpers.h"

TEST_CASE("basic gradients") {
    auto x = Tensor::from({1, 2, 3}, {3}, true);
    auto y = (x * x * 3 + x).sum();  // dy/dx = 6x + 1
    y.backward();
    CHECK_VEC(x.grad(), {7, 13, 19});
    CHECK(x.is_leaf());
    CHECK_FALSE(y.is_leaf());
    CHECK(std::string(y.grad_fn()->name()) == "SumBackward");
}

TEST_CASE("gradients accumulate until zero_grad") {
    auto x = Tensor::from({1, 2}, {2}, true);
    (x * 2).sum().backward();
    (x * 3).sum().backward();
    CHECK_VEC(x.grad(), {5, 5});
    x.zero_grad();
    CHECK_FALSE(x.grad().defined());
}

TEST_CASE("diamond graph sums both paths") {
    auto x = Tensor::scalar(3, true);
    auto a = x * 2, b = x * x;
    (a * b).backward();  // d/dx (2x * x^2) = 6x^2
    CHECK(x.grad().item() == doctest::Approx(54));
}

TEST_CASE("gradients of broadcast operands are reduced to their shapes") {
    auto w = Tensor::ones({2, 3}, true);
    auto b = Tensor::ones({3}, true);
    auto c = Tensor::ones({2, 1}, true);
    ((w + b) * c).sum().backward();
    CHECK(b.grad().shape() == Shape{3});
    CHECK_VEC(b.grad(), {2, 2, 2});
    CHECK_VEC(c.grad(), {6, 6});
    CHECK_VEC(w.grad(), {1, 1, 1, 1, 1, 1});
}

TEST_CASE("gradients flow through views") {
    auto x = Tensor::arange(0, 6).reshape({2, 3}).detach().requires_grad_();
    auto y = x.t().slice(0, 1, 3).select(1, 1);  // x[1, 1:3]
    (y * Tensor::from({10, 100}, {2})).sum().backward();
    CHECK_VEC(x.grad(), {0, 0, 0, 0, 10, 100});

    auto z = Tensor::ones({3}, true);
    z.unsqueeze(0).expand({4, 3}).sum().backward();
    CHECK_VEC(z.grad(), {4, 4, 4});
}

TEST_CASE("no_grad and detach stop recording") {
    auto x = Tensor::ones({2}, true);
    {
        NoGradGuard ng;
        auto y = x * 2;
        CHECK_FALSE(y.requires_grad());
    }
    auto d = (x * 2).detach();
    CHECK_FALSE(d.requires_grad());
    CHECK_FALSE((d * 3).requires_grad());
    CHECK(GradMode::enabled());
}

TEST_CASE("second backward through a freed graph is an error unless retained") {
    auto x = Tensor::scalar(2, true);
    auto y = x * x;
    y.backward(Tensor(), /*retain_graph=*/true);
    y.backward();
    CHECK(x.grad().item() == doctest::Approx(8));
    CHECK_THROWS_AS(y.backward(), tt::Error);
}

TEST_CASE("modifying a saved tensor in place is detected") {
    auto x = Tensor::ones({3}, true);
    auto a = Tensor::ones({3});
    auto y = (x * a).sum();
    a.fill_(2);  // a was saved by MulBackward
    CHECK_THROWS_AS(y.backward(), tt::Error);
}

TEST_CASE("backward needs a gradient for non-scalars") {
    auto x = Tensor::ones({3}, true);
    auto y = x * 2;
    CHECK_THROWS_AS(y.backward(), tt::Error);
    y.backward(Tensor::from({1, 2, 3}, {3}));
    CHECK_VEC(x.grad(), {2, 4, 6});
}

TEST_CASE("multiple roots") {
    auto x = Tensor::scalar(1, true);
    auto a = x * 2, b = x * 5;
    tt::backward<float>({a, b}, {Tensor::scalar(1), Tensor::scalar(1)});
    CHECK(x.grad().item() == doctest::Approx(7));
}

TEST_CASE("deep chains do not overflow the stack") {
    auto x = Tensor::scalar(1, true);
    Tensor y = x;
    for (int i = 0; i < 100000; ++i) y = y + 1.0f;
    y.backward();
    CHECK(x.grad().item() == 1);
}

TEST_CASE("leaf gradient is a dense, independent tensor") {
    auto x = Tensor::ones({4}, true);
    x.sum().backward();  // SumBackward yields a stride-0 view; .grad must still be dense
    CHECK(x.grad().is_contiguous());
    CHECK(x.grad().strides()[0] == 1);
    (x.sum() * 2).backward();
    CHECK_VEC(x.grad(), {3, 3, 3, 3});
}
