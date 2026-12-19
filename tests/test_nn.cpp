#include <cmath>
#include <cstdio>
#include <filesystem>

#include "helpers.h"

TEST_CASE("module parameters, names, train/eval") {
    manual_seed(0);
    auto model = std::make_shared<nn::Sequential>(
        std::make_shared<nn::Linear>(4, 8), std::make_shared<nn::ReLU>(), std::make_shared<nn::Dropout>(0.5f),
        std::make_shared<nn::Linear>(8, 2, false));
    CHECK(model->num_parameters() == 4 * 8 + 8 + 8 * 2);
    const auto named = model->named_parameters();
    REQUIRE(named.size() == 3);
    CHECK(named[0].first == "0.weight");
    CHECK(named[1].first == "0.bias");
    CHECK(named[2].first == "3.weight");
    model->eval();
    CHECK_FALSE((*model)[2]->is_training());
    auto x = Tensor::randn({3, 4});
    CHECK(allclose((*model)(x), (*model)(x)));  // dropout off in eval
    CHECK(model->summary().find("Linear(4 -> 8)") != std::string::npos);
}

TEST_CASE("save and load round-trip") {
    manual_seed(1);
    nn::Linear a(5, 3), b(5, 3);
    const auto path = (std::filesystem::temp_directory_path() / "tinytorch_test.ttsd").string();
    a.save(path);
    CHECK_FALSE(allclose(a.weight, b.weight));
    b.load(path);
    CHECK(allclose(a.weight, b.weight));
    CHECK(allclose(a.bias, b.bias));
    nn::Linear c(4, 3);
    CHECK_THROWS_AS(c.load(path), tt::Error);
    std::remove(path.c_str());
}

TEST_CASE("initialisers have the right scale") {
    manual_seed(2);
    auto w = Tensor::empty({256, 512});
    nn::init::kaiming_normal_(w);
    const float sd = std::sqrt(var(w.reshape({-1}), {0}).item());
    CHECK(sd == doctest::Approx(std::sqrt(2.0 / 512)).epsilon(0.05));
    nn::init::xavier_uniform_(w);
    CHECK(w.max().item() <= std::sqrt(6.0f / (256 + 512)) + 1e-6f);
}

TEST_CASE("SGD with momentum matches the update rule") {
    auto w = Tensor::from({1.0f}, {1}, true);
    optim::SGD opt({w}, {.lr = 0.1, .momentum = 0.9});
    // loss = w^2, grad = 2w.  v1 = g1, w1 = w0 - lr v1; v2 = 0.9 v1 + g2, ...
    float wv = 1, v = 0;
    for (int i = 0; i < 3; ++i) {
        opt.zero_grad();
        (w * w).sum().backward();
        opt.step();
        const float g = 2 * wv;
        v = i == 0 ? g : 0.9f * v + g;
        wv -= 0.1f * v;
        CHECK(w.item() == doctest::Approx(wv));
    }
}

TEST_CASE("Adam's first step moves each weight by lr") {
    auto w = Tensor::from({1.0f, -2.0f, 3.0f}, {3}, true);
    optim::Adam opt({w}, {.lr = 0.01});
    (w * w * Tensor::from({1, 5, 0.1f}, {3})).sum().backward();
    opt.step();
    CHECK_VEC(w, {0.99f, -1.99f, 2.99f});
}

TEST_CASE("AdamW decays weights without a gradient signal") {
    auto w = Tensor::from({1.0f}, {1}, true);
    optim::AdamW opt({w}, {.lr = 0.1, .weight_decay = 0.5});
    w.set_grad(Tensor::zeros({1}));
    opt.step();
    CHECK(w.item() == doctest::Approx(1.0f - 0.1f * 0.5f));
}

TEST_CASE("optimizers minimise a quadratic") {
    for (int which = 0; which < 4; ++which) {
        manual_seed(3);
        auto target = Tensor::randn({10});
        auto w = Tensor::zeros({10}, true);
        std::unique_ptr<optim::Optimizer> opt;
        if (which == 0) opt = std::make_unique<optim::SGD>(std::vector<Tensor>{w}, optim::SGDOptions{.lr = 0.1});
        if (which == 1) opt = std::make_unique<optim::SGD>(std::vector<Tensor>{w}, optim::SGDOptions{.lr = 0.05, .momentum = 0.9, .nesterov = true});
        if (which == 2) opt = std::make_unique<optim::Adam>(std::vector<Tensor>{w}, optim::AdamOptions{.lr = 0.05});
        if (which == 3) opt = std::make_unique<optim::Adam>(std::vector<Tensor>{w}, optim::AdamOptions{.lr = 0.05, .amsgrad = true});
        for (int i = 0; i < 500; ++i) {
            opt->zero_grad();
            mse_loss(w, target).backward();
            opt->step();
        }
        INFO("optimizer " << which);
        CHECK(max_abs_diff(w.detach(), target) < 1e-2f);
    }
}

TEST_CASE("gradient clipping") {
    auto a = Tensor::zeros({2}, true), b = Tensor::zeros({1}, true);
    a.set_grad(Tensor::from({3, 0}, {2}));
    b.set_grad(Tensor::from({4}, {1}));
    CHECK(optim::clip_grad_norm({a, b}, 1.0) == doctest::Approx(5));
    CHECK_VEC(a.grad(), {0.6f, 0});
    CHECK_VEC(b.grad(), {0.8f});
}

TEST_CASE("learning-rate schedules") {
    auto w = Tensor::zeros({1}, true);
    optim::SGD opt({w}, {.lr = 1.0});
    optim::StepLR step(opt, 2, 0.5);
    step.step();
    CHECK(opt.lr() == doctest::Approx(1.0));
    step.step();
    CHECK(opt.lr() == doctest::Approx(0.5));
    optim::SGD opt2({w}, {.lr = 1.0});
    optim::CosineLR cos(opt2, 10, 0.0, 2);
    CHECK(opt2.lr() == doctest::Approx(0.5));  // warmup epoch 0
    for (int i = 0; i < 6; ++i) cos.step();     // epoch 6: halfway through the cosine
    CHECK(opt2.lr() == doctest::Approx(0.5));
    for (int i = 0; i < 4; ++i) cos.step();
    CHECK(opt2.lr() == doctest::Approx(0.0).epsilon(1e-9));
}

TEST_CASE("an MLP learns XOR") {
    manual_seed(4);
    auto model = std::make_shared<nn::Sequential>(std::make_shared<nn::Linear>(2, 16), std::make_shared<nn::Tanh>(),
                                                  std::make_shared<nn::Linear>(16, 2));
    optim::Adam opt(model->parameters(), {.lr = 0.05});
    auto x = Tensor::from({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2});
    const std::vector<int64_t> y = {0, 1, 1, 0};
    float loss = 0;
    for (int i = 0; i < 300; ++i) {
        opt.zero_grad();
        auto l = cross_entropy((*model)(x), y);
        l.backward();
        opt.step();
        loss = l.item();
    }
    CHECK(loss < 0.01f);
    CHECK_VEC((*model)(x).argmax(1), {0, 1, 1, 0});
}

TEST_CASE("a CNN fits a tiny image task") {
    // Class = whether the bright pixel is in the left or right half.
    manual_seed(5);
    const int64_t n = 32;
    auto x = Tensor::zeros({n, 1, 6, 6});
    std::vector<int64_t> y(n);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t col = i % 6, row = (i / 6) % 6;
        x.set({i, 0, row, col}, 1);
        y[size_t(i)] = col >= 3;
    }
    auto model = std::make_shared<nn::Sequential>(
        std::make_shared<nn::Conv2d>(1, 4, 3, 1, 1), std::make_shared<nn::ReLU>(), std::make_shared<nn::MaxPool2d>(2),
        std::make_shared<nn::Flatten>(), std::make_shared<nn::Linear>(4 * 3 * 3, 2));
    optim::Adam opt(model->parameters(), {.lr = 0.02});
    for (int i = 0; i < 150; ++i) {
        opt.zero_grad();
        cross_entropy((*model)(x), y).backward();
        opt.step();
    }
    auto pred = (*model)(x).argmax(1).to_vector();
    int correct = 0;
    for (int64_t i = 0; i < n; ++i) correct += int64_t(pred[size_t(i)]) == y[size_t(i)];
    CHECK(correct == n);
}

TEST_CASE("embedding + layer norm module forward") {
    manual_seed(6);
    nn::Embedding emb(10, 4);
    nn::LayerNorm ln(4);
    auto idx = Tensor::from({1, 2, 3, 4, 5, 6}, {2, 3});
    auto h = ln(emb(idx));
    CHECK(h.shape() == Shape{2, 3, 4});
    h.sum().backward();
    CHECK(emb.weight.grad().defined());
}
