// Layers with state, optimizer state and exact resumption. Agreement with PyTorch
// is checked in python/tests.
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "helpers.h"

using namespace tt::nn;
using namespace tt::optim;

namespace {
struct TempFile {
    std::string path = temp_path("tt_test").string();
    ~TempFile() { std::remove(path.c_str()); }
};
std::shared_ptr<Sequential> small_net() {
    return std::make_shared<Sequential>(std::make_shared<Linear>(6, 12), std::make_shared<BatchNorm>(12), std::make_shared<GELU>(),
                                        std::make_shared<Dropout>(0.3f), std::make_shared<Linear>(12, 3));
}
}  // namespace

TEST_CASE("training resumed from a checkpoint repeats the uninterrupted run bit for bit") {
    using Make = std::function<std::shared_ptr<Optimizer>(std::vector<Tensor>)>;
    const std::vector<Make> makers{
        [](auto p) { return std::make_shared<SGD>(p, SGDOptions{.lr = 0.05, .momentum = 0.9}); },
        [](auto p) { return std::make_shared<AdamW>(p, AdamOptions{.lr = 0.01, .weight_decay = 0.1, .amsgrad = true}); },
        [](auto p) { return std::make_shared<RMSprop>(p, RMSpropOptions{.momentum = 0.5, .centered = true}); },
        [](auto p) { return std::make_shared<Adagrad>(p); },
        [](auto p) { return std::make_shared<Lion>(p); },
    };
    const Tensor x = Tensor::randn({16, 6});
    std::vector<int64_t> y;
    for (int i = 0; i < 16; ++i) y.push_back(i % 3);
    auto train = [&](Module& m, Optimizer& o, int steps) {
        for (int i = 0; i < steps; ++i) {
            o.zero_grad();
            cross_entropy(m(x), y).backward();
            o.step();
        }
    };
    for (size_t k = 0; k < makers.size(); ++k) {
        CAPTURE(k);
        TempFile f;
        manual_seed(3);
        const auto a = small_net();
        const auto oa = makers[k](a->parameters());
        train(*a, *oa, 4);
        oa->set_lr(oa->lr() * 0.5);
        save_checkpoint(f.path, *a, *oa);
        train(*a, *oa, 4);
        manual_seed(99);  // everything about the second process differs until it loads
        const auto b = small_net();
        const auto ob = makers[k](b->parameters());
        train(*b, *ob, 1);
        load_checkpoint(f.path, *b, *ob);
        CHECK(ob->steps() == 4);
        train(*b, *ob, 4);
        const auto sa = a->named_state(), sb = b->named_state();
        for (size_t i = 0; i < sa.size(); ++i) CHECK(sa[i].second.to_vector() == sb[i].second.to_vector());
    }
}

TEST_CASE("checkpoints: wrong or damaged files change nothing") {
    TempFile f;
    const auto m = small_net();
    SGD sgd(m->parameters(), {.momentum = 0.9});
    Adam adam(m->parameters(), {});
    save_checkpoint(f.path, *m, sgd);
    m->save(f.path + "x");
    CHECK_THROWS_AS(load_checkpoint(f.path + "x", *m, sgd), Error);  // a plain state dict
    std::remove((f.path + "x").c_str());
    const auto before = m->parameters()[0].to_vector();
    std::string bytes;
    {
        std::ifstream is(f.path, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(is), {});
    }
    std::mt19937_64 rng(1);
    int rejected = 0;
    for (int i = 0; i < 300; ++i) {
        std::string bad = bytes;
        if (i % 2) bad.resize(rng() % bytes.size());
        else for (int k = 0; k < 3; ++k) bad[rng() % 200] = char(rng());  // headers live at the front
        std::ofstream(f.path, std::ios::binary) << bad;
        try {
            nn::load_tensors(f.path);
        } catch (const Error&) {
            ++rejected;
        }
    }
    CHECK(rejected > 150);  // and none of the rest crashed or allocated absurd amounts
    CHECK(m->parameters()[0].to_vector() == before);
}

TEST_CASE("BatchNorm: batch statistics in training, running ones in evaluation") {
    manual_seed(1);
    BatchNorm bn(3, 1e-5f, 1.0f);  // momentum 1: running = last batch
    const Tensor x = Tensor::randn({8, 3, 4}) * 2.0f + 5.0f;
    const Tensor y = bn(x);
    CHECK(mean(y, {0, 2}).abs().max().item() < 1e-5f);
    CHECK(allclose(var(y, {0, 2}), Tensor::ones({3}), 1e-3, 0));
    CHECK(allclose(bn.running_mean, mean(x, {0, 2}), 1e-5, 0));
    CHECK(allclose(bn.running_var, var(x, {0, 2}, false, true), 1e-4, 0));
    bn.eval();
    const auto stats = bn.running_mean.to_vector();
    CHECK(bn(x.narrow(0, 0, 1)).shape() == Shape{1, 3, 4});
    CHECK(bn.running_mean.to_vector() == stats);
    CHECK(bn.named_parameters().size() == 2);  // buffers are not trained
    bn.train();
    CHECK_THROWS_AS(bn(Tensor::randn({1, 3})), Error);
}

TEST_CASE("EMA and PlateauLR") {
    Tensor p = Tensor::full({2}, 1.0f, true);
    EMA ema({p}, 0.9);
    {
        NoGradGuard ng;
        p.fill_(2.0f);
    }
    ema.update();
    CHECK_VEC(ema.averages()[0], {1.1f, 1.1f});
    ema.swap();
    CHECK_VEC(p, {1.1f, 1.1f});
    ema.swap();
    CHECK_VEC(p, {2, 2});
    SGD opt({p}, {.lr = 1.0});
    PlateauLR s(opt, 0.5, 1);
    for (double m : {3.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0}) s.step(m);
    CHECK(opt.lr() == 0.5);
}

TEST_CASE("parameter groups equal separate optimizers, for every optimizer") {
    // One optimizer with a configured group must behave like two optimizers.
    using Make = std::function<std::shared_ptr<Optimizer>(std::vector<Tensor>, double, double)>;
    const std::vector<Make> makers{
        [](auto p, double lr, double wd) { return std::make_shared<SGD>(p, SGDOptions{.lr = lr, .momentum = 0.9, .weight_decay = wd}); },
        [](auto p, double lr, double wd) { return std::make_shared<SGD>(p, SGDOptions{.lr = lr, .weight_decay = wd}); },
        [](auto p, double lr, double wd) { return std::make_shared<Adam>(p, AdamOptions{.lr = lr, .weight_decay = wd}); },
        [](auto p, double lr, double wd) { return std::make_shared<AdamW>(p, AdamOptions{.lr = lr, .weight_decay = wd}); },
        [](auto p, double lr, double wd) { return std::make_shared<RMSprop>(p, RMSpropOptions{.lr = lr, .weight_decay = wd}); },
        [](auto p, double lr, double wd) { return std::make_shared<Adagrad>(p, AdagradOptions{.lr = lr, .lr_decay = 0.1, .weight_decay = wd}); },
        [](auto p, double lr, double wd) { return std::make_shared<Lion>(p, LionOptions{.lr = lr, .weight_decay = wd}); },
    };
    const Tensor x = Tensor::randn({8, 5}), y = Tensor::randn({8, 2});
    for (size_t k = 0; k < makers.size(); ++k) {
        CAPTURE(k);
        manual_seed(4);
        Linear a(5, 2);
        manual_seed(4);
        Linear b(5, 2);
        const auto pa = a.parameters(), pb = b.parameters();
        REQUIRE(pa.size() == 2);
        const auto group = no_decay_parameters(a);
        REQUIRE(group.size() == 1);
        CHECK(group[0].dim() == 1);
        const auto one = makers[k](pa, 0.5, 0.25);
        one->configure(group, 0.5, 0.0);
        const size_t bias = pa[1].dim() == 1 ? 1 : 0;
        const auto weights = makers[k]({pb[1 - bias]}, 0.5, 0.25), biases = makers[k]({pb[bias]}, 0.25, 0.0);
        StepLR schedule(*one, 2, 0.5), s1(*weights, 2, 0.5), s2(*biases, 2, 0.5);
        for (int i = 0; i < 5; ++i) {
            a.zero_grad();
            b.zero_grad();
            mse_loss(a(x), y).backward();
            mse_loss(b(x), y).backward();
            one->step(), weights->step(), biases->step();
            schedule.step(), s1.step(), s2.step();
        }
        for (size_t i = 0; i < 2; ++i) CHECK(pa[i].to_vector() == pb[i].to_vector());
        CHECK_THROWS_AS(one->configure({pb[0]}, 1.0), tt::Error);
        CHECK_THROWS_AS(one->configure(group, -1.0), tt::Error);
    }
}
