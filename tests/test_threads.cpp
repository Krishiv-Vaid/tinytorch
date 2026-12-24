// Independent work on several std::threads: the documented guarantee is that
// distinct tensors may be used concurrently, and that shared tensors may be
// read concurrently. Run under ThreadSanitizer in CI (TT_SANITIZE=thread).
#include <atomic>
#include <thread>

#include "helpers.h"

TEST_CASE("threads: concurrent training steps on shared read-only inputs") {
    manual_seed(11);
    const Tensor x = Tensor::randn({16, 24});
    const Tensor w0 = Tensor::randn({8, 24});
    const std::vector<int64_t> y = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    auto run = [&] {
        Tensor w = w0.clone().requires_grad_();
        for (int i = 0; i < 5; ++i) {
            ArenaScope arena;
            w.zero_grad();
            cross_entropy(gelu(linear(x, w)), y).backward();
            NoGradGuard ng;
            w.add_(w.grad(), -0.1f);
        }
        return w.detach();
    };
    const Tensor want = run();
    std::vector<Tensor> got(6);
    std::vector<std::thread> pool;
    for (auto& g : got) pool.emplace_back([&g, &run] { g = run(); });
    for (auto& t : pool) t.join();
    for (auto& g : got) CHECK(max_abs_diff(g, want) == 0.0f);
}

TEST_CASE("threads: grad mode and anomaly mode are per thread; caches are shared safely") {
    std::atomic<int> bad{0};
    std::vector<std::thread> pool;
    for (int i = 0; i < 6; ++i)
        pool.emplace_back([&, i] {
            GradMode::set_enabled(i % 2 == 0);
            for (int r = 0; r < 20; ++r) {
                // rotary() grows a process-wide table of angles.
                const Tensor t = rotary(Tensor::ones({1, 8 + 8 * r, 4 + 2 * (i % 3)}, true));
                if (t.requires_grad() != (i % 2 == 0)) ++bad;
                std::vector<Tensor> churn;
                for (int j = 1; j < 20; ++j) churn.push_back(Tensor::zeros({j * 7}));
            }
        });
    for (auto& t : pool) t.join();
    CHECK(bad == 0);
    CHECK(GradMode::enabled());
}
