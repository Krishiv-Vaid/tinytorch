// Trains replicas in real processes and compares with one process on the full batch.
#include <cstdio>
#include <sstream>

#include "tinytorch/tinytorch.h"

using namespace tt;

namespace {
constexpr int64_t kBatch = 24, kIn = 10;
constexpr int kSteps = 20;

std::shared_ptr<nn::Sequential> net() {
    return std::make_shared<nn::Sequential>(std::make_shared<nn::Linear>(kIn, 32), std::make_shared<nn::GELU>(), std::make_shared<nn::Linear>(32, 4));
}

// Rows [from, to) of a fixed data set.
double train(int from, int to, uint64_t seed, dist::ProcessGroup* group, std::vector<float>& result) {
    manual_seed(1);
    const Tensor all = Tensor::randn({kBatch, kIn});
    std::vector<int64_t> y;
    for (int i = from; i < to; ++i) y.push_back(i % 4);
    const Tensor x = all.narrow(0, from, to - from).contiguous();
    manual_seed(seed);
    const auto m = net();
    optim::AdamW opt(m->parameters(), {.lr = 0.01, .weight_decay = 0.1});
    opt.configure(optim::no_decay_parameters(*m), 1.0, 0.0);
    std::unique_ptr<dist::DataParallel> dp;
    if (group) dp = std::make_unique<dist::DataParallel>(*group, *m);
    double loss = 0;
    for (int s = 0; s < kSteps; ++s) {
        opt.zero_grad();
        const Tensor l = cross_entropy((*m)(x), y);
        l.backward();
        loss = double(l.item());
        if (dp) dp->average_gradients(double(to - from));
        opt.step();
    }
    for (auto& p : m->parameters()) {
        const auto v = p.to_vector();
        result.insert(result.end(), v.begin(), v.end());
    }
    return loss;
}
}  // namespace

int main() {
    int bad = 0;
    for (int world : {1, 2, 3, 4}) {
        const int failed = dist::launch(world, [&](int rank, const std::string& dir) {
            set_num_threads(1);
            dist::ProcessGroup g(dir, rank, world);
            // Uneven shards; each rank also starts from different weights until rank 0's arrive.
            const int cut[] = {0, 5, 7, 16, int(kBatch)};
            const int from = rank == 0 ? 0 : cut[rank], to = rank == world - 1 ? int(kBatch) : cut[rank + 1];
            std::vector<float> mine, reference;
            train(from, to, 7 + uint64_t(rank), &g, mine);
            train(0, int(kBatch), 7, nullptr, reference);
            std::vector<float> everyone(mine.size() * size_t(world));
            g.all_gather(mine, everyone);
            bool same = true;
            double worst = 0;
            for (size_t i = 0; i < everyone.size(); ++i) {
                same &= everyone[i] == mine[i % mine.size()];
                worst = std::max(worst, std::abs(double(everyone[i]) - double(reference[i % mine.size()])));
            }
            if (rank == 0) std::printf("%d processes: replicas %s, max distance to full-batch training %.2g\n", world, same ? "identical" : "DIFFER", worst);
            return same && worst < 1e-4 ? 0 : 1;
        });
        bad += failed;
    }
    // A failing rank is reported, and the others stop with an error instead of waiting.
    const int failed = dist::launch(3, [](int rank, const std::string& dir) {
        if (!std::freopen("/dev/null", "w", stderr)) return 1;
        dist::ProcessGroup g(dir, rank, 3);
        if (rank == 1) return 5;
        std::vector<float> x(100);
        g.all_reduce(x);
        return 0;
    });
    std::printf("one rank quits: %d of 3 report failure\n", failed);
    bad += failed != 3;
    return bad ? 1 : 0;
}
