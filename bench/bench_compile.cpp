// Compiled programs against eager execution: time per call and peak memory.
//   bench_compile [--threads N]
// The variants of one workload are interleaved.

#include "bench_common.h"

using namespace tt;

namespace {

struct Workload {
    std::string name;
    MultiFn<float> f;
    std::vector<Tensor> in;
};

std::vector<Tensor> leaves(const std::vector<Tensor>& in, size_t first, size_t n) {
    std::vector<Tensor> p;
    for (size_t i = first; i < first + n; ++i) p.push_back(in[i].detach()), p.back().requires_grad_(true);
    return p;
}

Workload elementwise() {
    return {"12 elementwise ops, 1M floats", [](const std::vector<Tensor>& in) {
                Tensor h = in[0];
                for (int i = 0; i < 4; ++i) h = tanh(h * 1.01f + in[1]);
                return std::vector<Tensor>{h};
            }, {Tensor::randn({1024, 1024}), Tensor::randn({1024, 1024})}};
}

Workload mlp() {
    std::vector<Tensor> in{Tensor::randn({128, 256}), Tensor::randn({128, 256})};
    for (int i = 0; i < 4; ++i) in.push_back(Tensor::randn({256, 256}) * 0.06f);
    return {"MLP training step (4 x 256, batch 128)", [](const std::vector<Tensor>& in) {
                const auto p = leaves(in, 2, 4);
                Tensor h = in[0];
                for (auto& w : p) h = tanh(linear(h, w));
                const Tensor loss = mse_loss(h, in[1]);
                const auto g = grad<float>({loss}, p);
                std::vector<Tensor> out{loss.detach()};
                for (size_t i = 0; i < p.size(); ++i) out.push_back(in[2 + i] - g[i] * 0.1f);
                return out;
            }, in};
}

Workload transformer(bool second) {
    const int64_t D = 128, H = 4, T = 128, B = 4;
    std::vector<Tensor> in{Tensor::randn({B, T, D})};
    for (int i = 0; i < 4; ++i) in.push_back(Tensor::randn({D, D}) * 0.09f);
    in.push_back(Tensor::randn({4 * D, D}) * 0.05f);
    in.push_back(Tensor::randn({D, 4 * D}) * 0.05f);
    if (second)
        for (size_t i = 1; i <= 6; ++i) in.push_back(Tensor::randn(in[i].shape()));
    auto loss = [=](const Tensor& x, const std::vector<Tensor>& p) {
        auto heads = [&](const Tensor& t) { return t.reshape({B, T, H, D / H}).transpose(1, 2); };
        const Tensor n = layer_norm(x, Tensor(), Tensor());
        const Tensor a = attention(heads(linear(n, p[0])), heads(linear(n, p[1])), heads(linear(n, p[2])), {.causal = true});
        const Tensor h = x + linear(a.transpose(1, 2).reshape({B, T, D}), p[3]);
        return mean(square(h + linear(gelu(linear(layer_norm(h, Tensor(), Tensor()), p[4])), p[5])));
    };
    if (second)
        return {"transformer block, Hessian-vector product", [=](const std::vector<Tensor>& in) {
                    const auto p = leaves(in, 1, 6);
                    ForwardAD fwd;
                    std::vector<Tensor> duals, out;
                    for (size_t i = 0; i < 6; ++i) duals.push_back(make_dual(p[i], in[7 + i]));
                    for (auto& g : grad<float>({loss(in[0], duals)}, p)) out.push_back(tangent_of(g).detach());
                    return out;
                }, in};
    return {"transformer block, gradients (B 4, T 128, D 128)", [=](const std::vector<Tensor>& in) {
                const auto p = leaves(in, 1, 6);
                return grad<float>({loss(in[0], p)}, p);
            }, in};
}

int64_t peak(const std::function<void()>& f) {
    Allocator* a = default_allocator();
    f();
    const auto before = allocator_stats(a).bytes_in_use;
    reset_allocator_stats(a);
    f();
    return int64_t(allocator_stats(a).peak_bytes_in_use - before);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--threads") set_num_threads(std::stoi(argv[2]));
    else if (argc != 1) return std::fprintf(stderr, "usage: bench_compile [--threads N]\n"), 2;
    manual_seed(1);
    std::printf("Compiled programs against eager execution, %d threads. Median of 40 interleaved runs (5th-95th percentile).\n\n%s\n", num_threads(),
                environment().c_str());
    std::printf("Memory is what a call needs beyond its inputs: for compiled programs the arena, which they keep, plus the outputs.\n\n"
                "| workload | variant | ms | speedup | memory MiB | ops | compile ms |\n|---|---|---:|---:|---:|---:|---:|\n");
    for (const Workload& w : {elementwise(), mlp(), transformer(false), transformer(true)}) {
        struct Variant {
            const char* name;
            std::function<void()> run;
            double memory = 0, compile_ms = 0;
            int ops = 0;
            std::vector<double> t;
        };
        std::vector<Variant> vs;
        vs.push_back({"eager", [&] { w.f(w.in); }});
        vs[0].memory = double(peak(vs[0].run));
        for (auto& [name, opt] : std::vector<std::pair<const char*, CompileOptions>>{{"compiled, no fusion", {.fuse = false}},
                                                                                    {"compiled", {}},
                                                                                    {"compiled, min-peak order", {.schedule = ScheduleKind::MinPeak}}}) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto c = compile(w.f, w.in, opt);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            Variant v{name, [c, &w] { c(w.in); }};
            v.memory = double(peak(v.run)) + double(c.stats().arena_bytes);
            v.compile_ms = ms;
            v.ops = c.stats().instructions;
            vs.push_back(std::move(v));
            vs[0].ops = c.stats().captured_ops;
        }
        for (int rep = 0; rep < 41; ++rep)
            for (auto& v : vs) {
                const auto t0 = std::chrono::steady_clock::now();
                v.run();
                if (rep) v.t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        double base = 0;
        for (auto& v : vs) {
            std::sort(v.t.begin(), v.t.end());
            const Stats s{v.t};
            if (base == 0) base = s.median();
            std::printf("| %s | %s | %.2f (%.2f-%.2f) | %.2fx | %.2f | %d | %s |\n", w.name.c_str(), v.name, s.median(), s.quantile(0.05), s.quantile(0.95),
                        base / s.median(), v.memory / (1 << 20), v.ops, v.compile_ms > 0 ? std::to_string(int(v.compile_ms + 0.5)).c_str() : "");
        }
        std::fflush(stdout);
    }
}
