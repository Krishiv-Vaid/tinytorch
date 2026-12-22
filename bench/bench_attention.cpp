// Tiled (online-softmax) attention versus the textbook version that forms the
// T x T score matrix: forward and forward+backward latency, peak extra memory
// and the difference between the two results.
//
//   bench_attention [--threads N] [--csv FILE] [--quick]

#include <cstring>

#include "bench_common.h"

using namespace tt;

int main(int argc, char** argv) {
    int threads = num_threads();
    std::string csv_path;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
        else if (!std::strcmp(argv[i], "--quick")) quick = true;
    }
    set_num_threads(threads);
    std::printf("Attention benchmark, %d thread%s. Median of >= 5 runs (min-max in parentheses).\n\n%s\n", threads,
                threads == 1 ? "" : "s", environment().c_str());
    std::printf("| B x H x T x D | causal | impl | forward ms | fwd+bwd ms | peak extra MiB | max abs diff |\n|---|---|---|---:|---:|---:|---:|\n");
    std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
    if (csv) std::fprintf(csv, "threads,B,H,T,D,causal,impl,fwd_median_ms,fwd_min_ms,fwd_p95_ms,train_median_ms,train_min_ms,train_p95_ms,peak_mib,max_abs_diff\n");
    struct Case {
        int64_t B, H, T, D;
    };
    std::vector<Case> cases = {{4, 8, 256, 64}, {2, 8, 1024, 64}, {1, 8, 2048, 64}, {1, 4, 4096, 64}, {1, 8, 1024, 128}};
    if (quick) cases = {{1, 4, 512, 64}};
    manual_seed(0);
    for (const Case& c : cases)
        for (bool causal : {true, false}) {
            Tensor q = Tensor::randn({c.B, c.H, c.T, c.D}, true), k = Tensor::randn({c.B, c.H, c.T, c.D}, true),
                   v = Tensor::randn({c.B, c.H, c.T, c.D}, true);
            const Tensor g = Tensor::randn({c.B, c.H, c.T, c.D});
            Tensor out[2];
            for (int impl = 0; impl < 2; ++impl) {
                auto fwd = [&] {
                    return impl == 0 ? attention<float>(q, k, v, {.causal = causal}) : attention_reference<float>(q, k, v, {.causal = causal});
                };
                const Stats f = measure([&] { NoGradGuard ng; out[impl] = fwd(); }, 0.5);
                const Stats t = measure([&] { grad<float>({fwd()}, {q, k, v}, {g}); }, 0.5);
                empty_cache();
                const uint64_t base = allocator_stats(caching_allocator()).bytes_in_use;
                reset_allocator_stats(caching_allocator());
                grad<float>({fwd()}, {q, k, v}, {g});
                const double peak = double(allocator_stats(caching_allocator()).peak_bytes_in_use - base) / (1 << 20);
                const double diff = impl == 0 ? 0.0 : double(max_abs_diff(out[0], out[1]));
                const char* name = impl == 0 ? "tiled" : "reference";
                std::printf("| %lld x %lld x %lld x %lld | %s | %s | %.2f (%.2f-%.2f) | %.2f (%.2f-%.2f) | %.1f | %s |\n", (long long)c.B,
                            (long long)c.H, (long long)c.T, (long long)c.D, causal ? "yes" : "no", name, f.median() * 1e3, f.min() * 1e3,
                            f.samples.back() * 1e3, t.median() * 1e3, t.min() * 1e3, t.samples.back() * 1e3, peak,
                            impl == 0 ? "" : (std::to_string(diff).substr(0, 9)).c_str());
                std::fflush(stdout);
                if (csv)
                    std::fprintf(csv, "%d,%lld,%lld,%lld,%lld,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.3g\n", threads, (long long)c.B,
                                 (long long)c.H, (long long)c.T, (long long)c.D, int(causal), name, f.median() * 1e3, f.min() * 1e3,
                                 f.quantile(0.95) * 1e3, t.median() * 1e3, t.min() * 1e3, t.quantile(0.95) * 1e3, peak, diff);
            }
        }
    if (csv) std::fclose(csv);
}
