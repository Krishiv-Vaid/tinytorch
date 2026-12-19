// Training-step time and system allocator traffic for the three ways tensor
// memory can be provided: plain aligned new/delete, the caching allocator, and
// a per-step ArenaScope.
//
//   bench_alloc [--steps N]

#include <cstdio>
#include <cstring>

#include "bench_common.h"
#include "tinytorch/tinytorch.h"

namespace {

struct Model {
    std::shared_ptr<tt::nn::Sequential> net;
    std::unique_ptr<tt::optim::Adam> opt;
};

Model make_model(int64_t width) {
    tt::manual_seed(0);
    Model m;
    m.net = std::make_shared<tt::nn::Sequential>();
    m.net->add(std::make_shared<tt::nn::Linear>(64, width));
    for (int i = 0; i < 6; ++i) {
        m.net->add(std::make_shared<tt::nn::GELU>());
        m.net->add(std::make_shared<tt::nn::LayerNorm>(width));
        m.net->add(std::make_shared<tt::nn::Linear>(width, width));
    }
    m.net->add(std::make_shared<tt::nn::Linear>(width, 10));
    m.opt = std::make_unique<tt::optim::Adam>(m.net->parameters(), tt::optim::AdamOptions{.lr = 1e-3});
    return m;
}

void step(Model& m, const tt::Tensor& x, const std::vector<int64_t>& y) {
    m.opt->zero_grad();
    auto loss = tt::cross_entropy((*m.net)(x), y);
    loss.backward();
    m.opt->step();
}

}  // namespace

int main(int argc, char** argv) {
    int steps = 200;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--steps") && i + 1 < argc) steps = std::atoi(argv[++i]);

    std::printf("MLP 64 -> 6 x (GELU, LayerNorm, Linear) -> 10, Adam, %d steps per measurement\n\n", steps);
    std::printf("| batch x width | allocator | ms / step | system allocations / step |\n|---|---|---:|---:|\n");
    for (auto [batch, width] : std::vector<std::pair<int64_t, int64_t>>{{32, 64}, {64, 256}, {256, 512}}) {
        auto x = tt::Tensor::randn({batch, 64});
        std::vector<int64_t> y(static_cast<size_t>(batch));
        for (int64_t i = 0; i < batch; ++i) y[size_t(i)] = i % 10;

        for (int mode = 0; mode < 3; ++mode) {
            Model m = make_model(width);
            tt::Allocator* alloc = mode == 0 ? tt::malloc_allocator() : tt::caching_allocator();
            tt::set_default_allocator(alloc);
            uint64_t sys = 0;
            const double t = best_time([&] {
                tt::reset_allocator_stats(alloc);
                for (int s = 0; s < steps; ++s) {
                    if (mode == 2) {
                        tt::ArenaScope scope;
                        step(m, x, y);
                    } else {
                        step(m, x, y);
                    }
                }
                sys = tt::allocator_stats(alloc).system_allocations;
            }, 0.5, 2);
            const char* name = mode == 0 ? "malloc (aligned new/delete)" : mode == 1 ? "caching (default)" : "ArenaScope per step";
            std::printf("| %lld x %lld | %s | %.3f | %.2f |\n", (long long)batch, (long long)width, name,
                        t * 1e3 / steps, double(sys) / steps);
            std::fflush(stdout);
        }
        tt::set_default_allocator(nullptr);
    }
}
