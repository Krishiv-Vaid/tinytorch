// Verifies and times every generated micro-kernel, then runs the most promising
// ones inside TinyTorch's GEMM driver on whole matrix products.
//
//   harness MICRO.csv GEMM.csv
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "../../src/gemm_kernels.h"
#include "kernels.inc"
#include "tinytorch/tinytorch.h"

using clk = std::chrono::steady_clock;

namespace {

template <class F>
double median_seconds(F&& f, int reps, double min_time) {
    std::vector<double> t;
    f();
    for (int r = 0; r < reps; ++r) {
        int n = 0;
        const auto t0 = clk::now();
        double dt = 0;
        do {
            f();
            ++n;
            dt = std::chrono::duration<double>(clk::now() - t0).count();
        } while (dt < min_time);
        t.push_back(dt / n);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

bool supported(const char* isa) {
    return std::string(isa) == "avx2" ? tt::detail::cpu_has_avx2_fma() : tt::detail::cpu_has_avx512f();
}

// Max error relative to sum |a||b| per element (the natural scale of rounding error).
double verify(const Candidate& c, std::mt19937& g) {
    std::uniform_real_distribution<float> d(-1, 1);
    for (int64_t kc : {1, 3, 4, 5, 257}) {  // every unroll remainder
        std::vector<float> a(size_t(kc * c.mr)), b(size_t(kc * c.nr)), cm(size_t(c.mr * c.nr)), c0;
        for (auto& x : a) x = d(g);
        for (auto& x : b) x = d(g);
        for (auto& x : cm) x = d(g);
        c0 = cm;
        auto* bp = static_cast<float*>(tt::aligned_alloc_bytes(b.size() * 4));
        std::copy(b.begin(), b.end(), bp);
        c.fn(kc, a.data(), bp, cm.data(), c.nr, 1.5f, 0.5f);
        double worst = 0;
        for (int i = 0; i < c.mr; ++i)
            for (int j = 0; j < c.nr; ++j) {
                double ref = 0, scale = 0;
                for (int64_t k = 0; k < kc; ++k) {
                    ref += double(a[size_t(k * c.mr + i)]) * double(bp[k * c.nr + j]);
                    scale += std::abs(double(a[size_t(k * c.mr + i)]) * double(bp[k * c.nr + j]));
                }
                ref = 1.5 * ref + 0.5 * double(c0[size_t(i * c.nr + j)]);
                worst = std::max(worst, std::abs(double(cm[size_t(i * c.nr + j)]) - ref) / (1.5 * scale + 1.0));
            }
        tt::aligned_free_bytes(bp);
        if (worst > 1e-6) return worst;
    }
    return 0;
}

// Micro-kernel GFLOP/s with kc = 256 and both panels resident in cache.
double micro_gflops(const Candidate& c) {
    const int64_t kc = 256;
    auto* a = static_cast<float*>(tt::aligned_alloc_bytes(size_t(kc * c.mr) * 4));
    auto* b = static_cast<float*>(tt::aligned_alloc_bytes(size_t(kc * c.nr) * 4));
    std::vector<float> cm(size_t(c.mr * c.nr));
    for (int64_t i = 0; i < kc * c.mr; ++i) a[i] = 0.001f * float(i % 7);
    for (int64_t i = 0; i < kc * c.nr; ++i) b[i] = 0.001f * float(i % 5);
    const double t = median_seconds([&] {
        for (int r = 0; r < 64; ++r) c.fn(kc, a, b, cm.data(), c.nr, 1.0f, 0.0f);
    }, 7, 0.01);
    tt::aligned_free_bytes(a);
    tt::aligned_free_bytes(b);
    return 64.0 * 2.0 * double(c.mr * c.nr * kc) / t * 1e-9;
}

struct Shape {
    int64_t m, n, k;
    const char* name;
    bool train;  // used to select kernels; the others test generalisation
};

double gemm_gflops(const Shape& s) {
    std::vector<float> A(size_t(s.m * s.k), 0.5f), B(size_t(s.k * s.n), 0.25f), C(size_t(s.m * s.n));
    const double t = median_seconds([&] {
        tt::gemm_threads<float>(1, s.m, s.n, s.k, 1.0f, A.data(), s.k, 1, B.data(), s.n, 1, 0.0f, C.data(), s.n, 1);
    }, 3, 0.03);
    return 2.0 * double(s.m) * double(s.n) * double(s.k) / t * 1e-9;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::FILE* micro = std::fopen(argv[1], "w");
    std::fprintf(micro, "id,isa,mr,nr,unroll,prefetch,registers,feasible,model,model_v2,verified,gflops\n");
    std::mt19937 g(1);
    struct Result {
        size_t id;
        double gflops;
    };
    std::vector<Result> results;
    const size_t n = sizeof(kCandidates) / sizeof(kCandidates[0]);
    for (size_t i = 0; i < n; ++i) {
        const Candidate& c = kCandidates[i];
        if (!supported(c.isa)) continue;
        const double err = verify(c, g);
        const double gf = err == 0 ? micro_gflops(c) : 0.0;
        std::fprintf(micro, "%zu,%s,%d,%d,%d,%d,%d,%d,%.5f,%.5f,%d,%.2f\n", i, c.isa, c.mr, c.nr, c.unroll, c.prefetch, c.registers,
                     int(c.feasible), c.model, c.model_v2, int(err == 0), gf);
        if (err != 0) std::fprintf(stderr, "kernel %zu FAILED verification (error %.3g)\n", i, err);
        results.push_back({i, gf});
    }
    std::fclose(micro);

    // Whole products: the 8 fastest micro-kernels per ISA, the model's top 3 per
    // ISA, and the hand-written kernels for reference.
    std::set<size_t> pick;
    for (const char* isa : {"avx2", "avx512"}) {
        std::vector<Result> r;
        for (auto& x : results)
            if (std::string(kCandidates[x.id].isa) == isa) r.push_back(x);
        std::sort(r.begin(), r.end(), [](auto& p, auto& q) { return p.gflops > q.gflops; });
        for (size_t k = 0; k < std::min<size_t>(8, r.size()); ++k) pick.insert(r[k].id);
        std::sort(r.begin(), r.end(), [](auto& p, auto& q) { return kCandidates[p.id].model > kCandidates[q.id].model; });
        for (size_t k = 0; k < std::min<size_t>(3, r.size()); ++k) pick.insert(r[k].id);
    }
    const std::vector<Shape> shapes = {{512, 512, 512, "square 512", true},     {256, 1024, 784, "MLP fwd", true},
                                       {128, 128, 128, "square 128", false},    {1024, 1024, 1024, "square 1024", false},
                                       {2048, 2048, 2048, "square 2048", false}, {64, 3136, 288, "conv im2col", false},
                                       {4096, 64, 4096, "tall-skinny", false},  {784, 1024, 256, "MLP dW", false}};
    // Kernels are interleaved: each round measures every kernel on a shape
    // before moving on, so slow drift in machine speed affects all of them alike.
    struct Entry {
        std::string label;
        const char* isa;
        int mr, nr;
        tt::detail::KernelSpec<float> spec;  // fn == nullptr: a hand-written kernel
        tt::GemmKernel hand;
    };
    std::vector<Entry> entries;
    for (size_t id : pick) {
        const Candidate& c = kCandidates[id];
        // Same blocking rule as the hand-written kernels: kc 256, an A block of
        // about 168 rows (in L2), B panels of about 4096 columns (in L3).
        const int mc = std::max(c.mr, (168 + c.mr / 2) / c.mr * c.mr), nc = 4096 / c.nr * c.nr;
        entries.push_back({"gen" + std::to_string(id), c.isa, c.mr, c.nr, {"generated", c.mr, c.nr, mc, 256, nc, c.fn}, tt::GemmKernel::Auto});
    }
    if (tt::gemm_kernel_supported(tt::GemmKernel::Avx512)) entries.push_back({"handwritten", "avx512", 14, 32, {}, tt::GemmKernel::Avx512});
    if (tt::gemm_kernel_supported(tt::GemmKernel::Avx2)) entries.push_back({"handwritten", "avx2", 6, 16, {}, tt::GemmKernel::Avx2});
    std::vector<std::vector<std::vector<double>>> runs(entries.size(), std::vector<std::vector<double>>(shapes.size()));
    for (int round = 0; round < 3; ++round)
        for (size_t s = 0; s < shapes.size(); ++s)
            for (size_t e = 0; e < entries.size(); ++e) {
                Entry& en = entries[e];
                if (en.spec.fn) tt::detail::set_float_kernel_override(&en.spec);
                else tt::set_gemm_kernel(en.hand);
                runs[e][s].push_back(gemm_gflops(shapes[s]));
                tt::detail::set_float_kernel_override(nullptr);
                tt::set_gemm_kernel(tt::GemmKernel::Auto);
            }
    std::FILE* gemm = std::fopen(argv[2], "w");
    std::fprintf(gemm, "kernel,isa,mr,nr,shape,train,gflops,min,max\n");
    for (size_t e = 0; e < entries.size(); ++e)
        for (size_t s = 0; s < shapes.size(); ++s) {
            auto v = runs[e][s];
            std::sort(v.begin(), v.end());
            std::fprintf(gemm, "%s,%s,%d,%d,%s,%d,%.2f,%.2f,%.2f\n", entries[e].label.c_str(), entries[e].isa, entries[e].mr,
                         entries[e].nr, shapes[s].name, int(shapes[s].train), v[1], v[0], v[2]);
        }
    std::fclose(gemm);
}
