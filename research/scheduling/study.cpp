// One row of CSV per (model, derivative, fusion): the peak memory of program
// order, heuristics and the exact search, and the measured peak of the compiled
// program. Usage: scheduling_study MODEL KIND FUSE [max_states] ; see run.sh.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "tinytorch/tinytorch.h"

using namespace tt;
namespace nn = tt::nn;

namespace {

struct Task {
    std::vector<Tensor> params;
    std::function<Tensor(const std::vector<Tensor>&)> loss;  // of the parameters
};

Tensor param(const Shape& s, float scale) { return Tensor::randn(s) * scale; }

Task mlp(int depth) {
    Task t;
    const int64_t W = 128, B = 64;
    for (int i = 0; i < depth; ++i) t.params.push_back(param({W, W}, 0.09f)), t.params.push_back(param({W}, 0.1f));
    const Tensor x = Tensor::randn({B, W}), y = Tensor::randn({B, W});
    t.loss = [=](const std::vector<Tensor>& p) {
        Tensor h = x;
        for (int i = 0; i < depth; ++i) {
            h = linear(h, p[size_t(2 * i)], p[size_t(2 * i + 1)]);
            if (i + 1 < depth) h = tanh(h);
        }
        return mse_loss(h, y);
    };
    return t;
}

Tensor conv(const Tensor& x, const Tensor& w) { return conv2d(x, w, Tensor(), Conv2dOptions{.padding = {w.size(2) / 2, w.size(2) / 2}}); }

Task cnn() {
    Task t;
    const std::vector<int64_t> ch{3, 16, 16, 32, 32, 64, 64};
    for (size_t i = 0; i + 1 < ch.size(); ++i) t.params.push_back(param({ch[i + 1], ch[i], 3, 3}, 0.1f));
    t.params.push_back(param({10, 64}, 0.1f));
    const Tensor x = Tensor::randn({8, 3, 32, 32});
    t.loss = [=](const std::vector<Tensor>& p) {
        Tensor h = x;
        for (size_t i = 0; i < 6; ++i) {
            h = gelu(conv(h, p[i]));
            if (i % 2) h = avg_pool2d(h, 2);
        }
        return cross_entropy(linear(mean(h, {2, 3}), p[6]), {0, 1, 2, 3, 4, 5, 6, 7});
    };
    return t;
}

Task resnet() {
    Task t;
    t.params.push_back(param({16, 3, 3, 3}, 0.1f));
    for (int i = 0; i < 8; ++i) t.params.push_back(param({16, 16, 3, 3}, 0.05f));
    t.params.push_back(param({10, 16}, 0.1f));
    const Tensor x = Tensor::randn({8, 3, 16, 16});
    t.loss = [=](const std::vector<Tensor>& p) {
        Tensor h = silu(conv(x, p[0]));
        for (size_t i = 0; i < 4; ++i) h = h + conv(silu(conv(h, p[1 + 2 * i])), p[2 + 2 * i]);
        return cross_entropy(linear(mean(h, {2, 3}), p[9]), {0, 1, 2, 3, 4, 5, 6, 7});
    };
    return t;
}

Task unet() {
    Task t;
    const std::vector<int64_t> ch{4, 8, 16, 32};
    for (size_t i = 0; i < 3; ++i) t.params.push_back(param({ch[i + 1], ch[i], 3, 3}, 0.1f));          // down
    for (size_t i = 3; i-- > 0;) t.params.push_back(param({ch[i + 1], ch[i], 2, 2}, 0.1f));            // up (transposed)
    for (size_t i = 3; i-- > 0;) t.params.push_back(param({ch[i], 2 * ch[i], 3, 3}, 0.1f));            // merge
    const Tensor x = Tensor::randn({4, 4, 32, 32}), y = Tensor::randn({4, 4, 32, 32});
    t.loss = [=](const std::vector<Tensor>& p) {
        std::vector<Tensor> skip;
        Tensor h = x;
        for (size_t i = 0; i < 3; ++i) skip.push_back(h), h = avg_pool2d(silu(conv(h, p[i])), 2);
        for (size_t i = 0; i < 3; ++i) {
            const Tensor up = conv_transpose2d(h, p[3 + i], Tensor(), Conv2dOptions{.stride = {2, 2}});
            h = conv(silu(cat<float>({up, skip[2 - i]}, 1)), p[6 + i]);
        }
        return mse_loss(h, y);
    };
    return t;
}

Task inception() {
    Task t;
    for (int b = 0; b < 3; ++b) {
        t.params.push_back(param({8, 16, 1, 1}, 0.2f));   // bottleneck, then 5x5
        t.params.push_back(param({8, 8, 5, 5}, 0.05f));
        t.params.push_back(param({4, 16, 1, 1}, 0.2f));   // bottleneck, then 3x3
        t.params.push_back(param({4, 4, 3, 3}, 0.1f));
        t.params.push_back(param({4, 16, 1, 1}, 0.2f));   // 1x1
    }
    const Tensor x = Tensor::randn({8, 16, 16, 16});
    t.loss = [=](const std::vector<Tensor>& p) {
        Tensor h = x;
        for (size_t b = 0; b < 15; b += 5)
            h = cat<float>({silu(conv(conv(h, p[b]), p[b + 1])), silu(conv(conv(h, p[b + 2]), p[b + 3])), silu(conv(h, p[b + 4]))}, 1);
        return mean(square(h));
    };
    return t;
}

Task transformer(int layers, bool llama, bool tiled) {
    Task t;
    const int64_t D = 64, H = 4, T = 64, B = 2, V = 65, F = 4 * D;
    t.params.push_back(param({V, D}, 0.02f));
    for (int l = 0; l < layers; ++l) {
        for (int i = 0; i < 4; ++i) t.params.push_back(param({D, D}, 0.1f));
        t.params.push_back(param({F, D}, 0.05f));
        t.params.push_back(param({D, F}, 0.05f));
        t.params.push_back(llama ? param({F, D}, 0.05f) : Tensor::ones({D}) * 0.9f);
        t.params.push_back(Tensor::ones({D}) * 1.1f);
        t.params.push_back(Tensor::ones({D}) * 0.8f);
    }
    std::vector<int64_t> tok, tgt;
    for (int64_t i = 0; i < B * T; ++i) tok.push_back(i * 7 % V), tgt.push_back((i * 7 + 7) % V);
    t.loss = [=](const std::vector<Tensor>& p) {
        auto norm = [&](const Tensor& x, const Tensor& w) { return llama ? rms_norm(x, w) : layer_norm(x, w, Tensor()); };
        auto heads = [&](const Tensor& x) { return x.reshape({B, T, H, D / H}).transpose(1, 2); };
        Tensor h = embedding(p[0], tok).reshape({B, T, D});
        for (int l = 0; l < layers; ++l) {
            const Tensor* w = &p[size_t(1 + 9 * l)];
            const Tensor n = norm(h, w[7]);
            Tensor q = heads(linear(n, w[0])), k = heads(linear(n, w[1]));
            const Tensor v = heads(linear(n, w[2]));
            if (llama) q = rotary(q), k = rotary(k);
            const AttentionOptions opt{.causal = true};
            const Tensor a = tiled ? attention(q, k, v, opt) : attention_reference(q, k, v, opt);
            h = h + linear(a.transpose(1, 2).reshape({B, T, D}), w[3]);
            const Tensor m = norm(h, w[8]);
            h = h + (llama ? linear(silu(linear(m, w[4])) * linear(m, w[6]), w[5]) : linear(gelu(linear(m, w[4])), w[5]) * w[6]);
        }
        return cross_entropy(linear(h, p[0]).reshape({B * T, V}), tgt);
    };
    return t;
}

Task make(const std::string& m) {
    if (m.rfind("mlp", 0) == 0) return mlp(std::atoi(m.c_str() + 3));
    if (m == "cnn") return cnn();
    if (m == "resnet") return resnet();
    if (m == "unet") return unet();
    if (m == "inception") return inception();
    if (m == "gpt2l") return transformer(2, false, true);
    if (m == "gpt4l") return transformer(4, false, true);
    if (m == "gpt2l-ref") return transformer(2, false, false);
    if (m == "llama2l") return transformer(2, true, true);
    if (m == "llama4l") return transformer(4, true, true);
    throw Error(std::string() + "unknown model " + m);
}

// Inputs: the parameters, then (for hvp and train) one tensor per parameter.
MultiFn<float> derivative(const Task& t, const std::string& kind) {
    const size_t P = t.params.size();
    const auto leaves = [P](const std::vector<Tensor>& in) {
        std::vector<Tensor> p;
        for (size_t i = 0; i < P; ++i) p.push_back(in[i].detach()), p.back().requires_grad_(true);
        return p;
    };
    if (kind == "forward") return [t](const std::vector<Tensor>& in) { return std::vector<Tensor>{t.loss(in)}; };
    if (kind == "grad")
        return [t, leaves](const std::vector<Tensor>& in) {
            const auto p = leaves(in);
            return grad<float>({t.loss(p)}, p);
        };
    if (kind == "train")  // SGD with momentum
        return [t, leaves, P](const std::vector<Tensor>& in) {
            const auto p = leaves(in);
            const auto g = grad<float>({t.loss(p)}, p);
            NoGradGuard ng;
            std::vector<Tensor> out;
            for (size_t i = 0; i < P; ++i) {
                const Tensor m = in[P + i] * 0.9f + g[i];
                out.push_back(in[i] - m * 0.01f);
                out.push_back(m);
            }
            return out;
        };
    if (kind == "hvp-fr")
        return [t, leaves, P](const std::vector<Tensor>& in) {
            auto p = leaves(in);
            ForwardAD fwd;
            std::vector<Tensor> duals, out;
            for (size_t i = 0; i < P; ++i) duals.push_back(make_dual(p[i], in[P + i]));
            for (auto& g : grad<float>({t.loss(duals)}, p)) out.push_back(tangent_of(g).detach());
            return out;
        };
    if (kind == "hvp-rr")
        return [t, leaves, P](const std::vector<Tensor>& in) {
            const auto p = leaves(in);
            const auto g = grad<float>({t.loss(p)}, p, {}, {.create_graph = true});
            return grad<float>(g, p, {in.begin() + int64_t(P), in.end()});
        };
    throw Error(std::string() + "unknown derivative " + kind);
}

int64_t measured_peak(const Compiled<float>& f, const std::vector<Tensor>& in) {
    Allocator* a = default_allocator();
    f(in);
    const auto before = allocator_stats(a).bytes_in_use;
    reset_allocator_stats(a);
    const auto out = f(in);
    return int64_t(allocator_stats(a).peak_bytes_in_use - before);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "usage: %s MODEL KIND FUSE(0|1) [max_states]\n", argv[0]), 2;
    try {
        const std::string model = argv[1], kind = argv[2];
        const bool fuse = std::atoi(argv[3]) != 0;
        const int64_t budget = argc > 4 ? std::atoll(argv[4]) : 2'000'000;
        manual_seed(1);
        const Task t = make(model);
        std::vector<Tensor> in = t.params;
        if (kind == "hvp-fr" || kind == "hvp-rr" || kind == "train")
            for (auto& p : t.params) in.push_back(Tensor::randn(p.shape()));
        const auto f = derivative(t, kind);
        const auto prog = compile(f, in, {.fuse = fuse, .plan_memory = false});
        const ScheduleProblem& p = prog.memory_problem();
        const int64_t program = schedule_peak(p, program_order(p)), greedy = schedule_peak(p, greedy_order(p)),
                      beam = schedule_peak(p, beam_order(p, 32));
        const auto t0 = std::chrono::steady_clock::now();
        const ExactResult r = min_peak_order(p, {.max_states = budget});
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // The same search without the dominance rule, on a tenth of the budget.
        const ExactResult plain = min_peak_order(p, {.max_states = budget / 10, .dominance = false});
        const auto best = compile(f, in, {.fuse = fuse, .plan_memory = false, .order = r.order});
        const auto planned = compile(f, in, {.fuse = fuse, .order = r.order});
        int64_t kept = 0;
        for (size_t b = 0; b < p.keep.size(); ++b) kept += p.keep[b] ? p.buffer_bytes[b] : 0;
        std::printf("%s,%s,%d,%zu,%lld,%lld,%lld,%lld,%lld,%d,%lld,%.3f,%lld,%d,%lld,%lld,%lld,%lld\n", model.c_str(), kind.c_str(), int(fuse),
                    p.ops.size(), (long long)program, (long long)greedy, (long long)beam, (long long)r.peak, (long long)r.lower_bound,
                    int(r.optimal), (long long)r.states, secs, (long long)plain.states, int(plain.optimal),
                    (long long)measured_peak(prog, in), (long long)measured_peak(best, in), (long long)planned.stats().arena_bytes, (long long)kept);
    } catch (const std::exception& e) {
        return std::fprintf(stderr, "%s %s: %s\n", argv[1], argv[2], e.what()), 1;
    }
}
