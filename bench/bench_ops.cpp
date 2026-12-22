// Elementwise and row-wise kernels: the vectorised path of this build versus
// the portable scalar code it replaces, measured in the same binary.
//
//   bench_ops [--threads N] [--csv FILE]

#include <cstring>

#include "../src/vecmath.h"
#include "bench_common.h"

using namespace tt;

int main(int argc, char** argv) {
    int threads = 1;
    std::string csv_path;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
    }
    set_num_threads(threads);
    const int64_t n = int64_t(1) << 20;
    std::printf("Vectorised kernels on %lld floats (4 MiB), %d thread%s; median time per call.\n\n%s\n", (long long)n, threads,
                threads == 1 ? "" : "s", environment().c_str());
    std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
    if (csv) std::fprintf(csv, "kernel,isa,median_us,min_us,gelem_per_s\n");
    std::vector<float> x(static_cast<size_t>(n)), g(static_cast<size_t>(n)), y(static_cast<size_t>(n));
    manual_seed(0);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(std::sin(double(i)) * 6), g[i] = float(std::cos(double(i)));
    struct K {
        const char* name;
        std::function<void(const vec::Kernels&)> run;
    };
    const std::vector<K> ks = {
        {"exp", [&](const vec::Kernels& k) { k.exp(n, x.data(), y.data()); }},
        {"tanh", [&](const vec::Kernels& k) { k.tanh(n, x.data(), y.data()); }},
        {"sigmoid", [&](const vec::Kernels& k) { k.sigmoid(n, x.data(), y.data()); }},
        {"gelu", [&](const vec::Kernels& k) { k.gelu(n, x.data(), y.data()); }},
        {"gelu backward", [&](const vec::Kernels& k) { k.gelu_grad(n, g.data(), x.data(), y.data()); }},
        {"silu", [&](const vec::Kernels& k) { k.silu(n, x.data(), y.data()); }},
        {"softmax row (exp+sum)", [&](const vec::Kernels& k) { k.exp_shift_sum(n, x.data(), k.max(n, x.data()), y.data()); }},
        {"sum (double acc.)", [&](const vec::Kernels& k) { volatile double s = k.sum(n, x.data()); (void)s; }},
    };
    std::printf("| kernel | ");
    std::vector<const vec::Kernels*> levels;
    for (int l = 0; l < 3; ++l)
        if (const vec::Kernels* k = vec::kernels_for(l)) levels.push_back(k), std::printf("%s us | ", k->isa);
    std::printf("std:: scalar us | speedup vs std:: |\n|---|");
    for (size_t i = 0; i <= levels.size() + 1; ++i) std::printf("---:|");
    std::printf("\n");
    for (const K& k : ks) {
        std::printf("| %s |", k.name);
        double best = 1e30;
        for (const vec::Kernels* lv : levels) {
            const Stats s = measure([&] { k.run(*lv); }, 0.2);
            best = std::min(best, s.median());
            std::printf(" %.1f |", s.median() * 1e6);
            if (csv) std::fprintf(csv, "%s,%s,%.2f,%.2f,%.3f\n", k.name, lv->isa, s.median() * 1e6, s.min() * 1e6, double(n) / s.median() * 1e-9);
        }
        // What the code did before: one libm call per element.
        const Stats s = measure([&] {
            const std::string nm = k.name;
            if (nm == "exp") for (int64_t i = 0; i < n; ++i) y[size_t(i)] = std::exp(x[size_t(i)]);
            else if (nm == "tanh") for (int64_t i = 0; i < n; ++i) y[size_t(i)] = std::tanh(x[size_t(i)]);
            else if (nm == "sigmoid" || nm == "silu") for (int64_t i = 0; i < n; ++i) y[size_t(i)] = 1.0f / (1.0f + std::exp(-x[size_t(i)]));
            else if (nm == "gelu" || nm == "gelu backward")
                for (int64_t i = 0; i < n; ++i) {
                    const float v = x[size_t(i)];
                    y[size_t(i)] = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                }
            else if (nm == "sum (double acc.)") { double a = 0; for (float v : x) a += v; volatile double z = a; (void)z; }
            else { float m = x[0]; for (float v : x) m = std::max(m, v); double a = 0; for (int64_t i = 0; i < n; ++i) a += y[size_t(i)] = std::exp(x[size_t(i)] - m); volatile double z = a; (void)z; }
        }, 0.2);
        std::printf(" %.1f | %.1fx |\n", s.median() * 1e6, s.median() / best);
        if (csv) std::fprintf(csv, "%s,std-scalar,%.2f,%.2f,%.3f\n", k.name, s.median() * 1e6, s.min() * 1e6, double(n) / s.median() * 1e-9);
    }
    if (csv) std::fclose(csv);
}
