// Scaling of data-parallel training on one machine at a fixed global batch, and the
// throughput of all_reduce.
//   bench_distributed [--reps N]
#include <cstring>

#include "bench_common.h"

using namespace tt;

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Seconds per training step, or of it spent in average_gradients, on rank 0.
struct Timing {
    std::vector<double> step, sync;
};
Timing train(dist::ProcessGroup& g, int64_t batch, int reps) {
    manual_seed(1);
    nn::TransformerConfig c;
    c.vocab_size = 256, c.max_len = 64, c.dim = 192, c.heads = 6, c.layers = 4;
    nn::TransformerLM model(c);
    optim::AdamW opt(model.parameters());
    dist::DataParallel dp(g, model);
    const int64_t local = batch / g.world(), T = 64;
    std::vector<int64_t> ids(size_t(local * T)), next(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t(i * 31 % 256), next[i] = int64_t((i + 1) * 31 % 256);
    Timing t;
    for (int r = -2; r < reps; ++r) {
        g.barrier();
        const double t0 = now();
        opt.zero_grad();
        cross_entropy(model.forward(ids, local).reshape({local * T, 256}), next).backward();
        const double t1 = now();
        dp.average_gradients();
        const double t2 = now();
        opt.step();
        if (r >= 0) t.step.push_back(now() - t0), t.sync.push_back(t2 - t1);
    }
    return t;
}
}  // namespace

int main(int argc, char** argv) {
    int reps = 30;
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--reps")) reps = std::max(3, std::atoi(argv[++i]));
    std::printf("Data-parallel training on one machine, global batch 32 x 64 tokens, transformer with 4 layers of width 192. Median of %d steps (5th-95th percentile), rank 0.\n\n",
                reps);
    std::printf("%s", environment().c_str());
    std::printf("\n| processes x threads | step ms | speedup | of it all_reduce and waiting ms |\n|---|---:|---:|---:|\n");
    std::fflush(stdout);
    int failed = 0;
    // The baseline comes to the later children through a file.
    char base_path[] = "/tmp/ttbenchXXXXXX";
    const int fd = ::mkstemp(base_path);
    if (fd < 0) return 1;
    for (auto [world, threads] : {std::pair{1, 1}, {1, 4}, {2, 2}, {4, 1}})
        failed += dist::launch(world, [&](int rank, const std::string& dir) {
            set_num_threads(threads);
            dist::ProcessGroup g(dir, rank, world);
            Timing t = train(g, 32, reps);
            if (rank) return 0;
            Stats step{t.step}, sync{t.sync};
            std::sort(step.samples.begin(), step.samples.end());
            std::sort(sync.samples.begin(), sync.samples.end());
            double base = step.median();
            if (world == 1 && threads == 1) std::ofstream(base_path) << base;
            else std::ifstream(base_path) >> base;
            std::printf("| %d x %d | %.1f (%.1f-%.1f) | %.2fx | %.1f |\n", world, threads, 1e3 * step.median(), 1e3 * step.quantile(.05),
                        1e3 * step.quantile(.95), base / step.median(), 1e3 * sync.median());
            return 0;
        });
    ::unlink(base_path);
    std::printf("\n| all_reduce, 4 processes | ms | MB/s of input per rank |\n|---|---:|---:|\n");
    std::fflush(stdout);
    failed += dist::launch(4, [&](int rank, const std::string& dir) {
        set_num_threads(1);
        dist::ProcessGroup g(dir, rank, 4);
        for (size_t n : {size_t(1) << 8, size_t(1) << 14, size_t(1) << 20, size_t(1) << 23}) {
            std::vector<float> x(n, 0.0f);
            Stats s;
            for (int r = 0; r < 40; ++r) {
                g.barrier();
                const double t0 = now();
                g.all_reduce(x);
                if (r >= 5) s.samples.push_back(now() - t0);
            }
            std::sort(s.samples.begin(), s.samples.end());
            if (rank == 0) std::printf("| %.0f KiB | %.3f | %.0f |\n", double(n) / 256, 1e3 * s.median(), double(n) * 4 / 1e6 / s.median());
        }
        return 0;
    });
    return failed ? 1 : 0;
}
