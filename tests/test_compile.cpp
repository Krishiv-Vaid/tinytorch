// The graph compiler against eager execution: every op, its gradient and its
// Hessian-vector product, random elementwise programs, whole training steps.
#include <cmath>
#include <limits>

#include "op_table.h"

namespace {

std::vector<CompileOptions> option_sets() {
    return {
        {.fold = false, .cse = false, .simplify = false, .fuse = false, .plan_memory = false},
        {.fuse = false},
        {},
        {.schedule = ScheduleKind::Greedy},
        {.schedule = ScheduleKind::MinPeak, .schedule_states = 200},
    };
}

double worst(const std::vector<TensorD>& a, const std::vector<TensorD>& b) {
    REQUIRE(a.size() == b.size());
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, max_abs_diff(a[i], b[i]) / std::max(1.0, abs(b[i]).max().item()));
    return m;
}

bool same_bits(const Tensor& a, const Tensor& b) {
    const auto x = a.to_vector(), y = b.to_vector();
    if (a.shape() != b.shape()) return false;
    for (size_t i = 0; i < x.size(); ++i)
        if (!(x[i] == y[i] || (std::isnan(x[i]) && std::isnan(y[i])))) return false;
    return true;
}

}  // namespace

TEST_CASE("compile: every op, its gradient and its Hessian-vector product match eager execution") {
    manual_seed(31);
    for (const OpCase& c : op_table()) {
        CAPTURE(c.name);
        if (!c.compiles) {
            CHECK_THROWS_AS(compile<double>([&](const auto& in) { return std::vector<TensorD>{c.f(in[0])}; }, {case_input(c)}), Error);
            continue;
        }
        const TensorD w = TensorD::randn({c.f(case_input(c)).numel()});
        const TensorFn<double> L = [&](const TensorD& x) {
            const TensorD y = c.f(x);
            return sum(mul(sin(y), w.reshape(y.shape())));
        };
        const MultiFn<double> value = [&](const auto& in) { return std::vector<TensorD>{c.f(in[0])}; };
        const MultiFn<double> second = [&](const auto& in) {
            return std::vector<TensorD>{vjp(L, in[0], TensorD::scalar(1.0)).second, hvp(L, in[0], in[1]).second,
                                        hvp(L, in[0], in[1], HvpMode::ReverseOverReverse).second};
        };
        const std::vector<TensorD> example{case_input(c), TensorD::randn({c.n})}, other{case_input(c), TensorD::randn({c.n})};
        if (!c.compiles_backward) CHECK_THROWS_AS(compile(second, example), Error);
        for (size_t o = 0; o < option_sets().size(); ++o) {
            CAPTURE(o);
            const auto opt = option_sets()[o];
            const auto f = compile(value, {example[0]}, opt);
            CHECK(worst(f({other[0]}), value({other[0]})) < 1e-13);
            if (!c.compiles_backward) continue;
            const auto g = compile(second, example, opt);
            CHECK(worst(g(other), second(other)) < 1e-11);
            CHECK(worst(g(other), second(other)) < 1e-11);  // the arena is reused between calls
        }
    }
}

TEST_CASE("compile: random elementwise programs are bit-identical to eager") {
    std::mt19937_64 rng(7);
    auto pick = [&](int n) { return int(rng() % uint64_t(n)); };
    for (int trial = 0; trial < 60; ++trial) {
        CAPTURE(trial);
        manual_seed(uint64_t(trial));
        const int64_t A = 1 + pick(7), B = 1 + pick(40), C = 1 + pick(60);
        std::vector<Tensor> in{Tensor::randn({A, B, C}), Tensor::randn({B, C}), Tensor::randn({A, 1, C}), Tensor::randn({A, B, 1}),
                               Tensor::randn({}), Tensor::randn({C, B, A})};
        if (trial % 4 == 0) in[0].data()[0] = std::numeric_limits<float>::quiet_NaN(), in[1].data()[0] = -std::numeric_limits<float>::infinity();
        // The program is drawn first so that every run performs the same one.
        struct Step {
            int op, a, b, c;
            float s;
        };
        std::vector<Step> steps;
        const int len = 5 + pick(70);
        for (int i = 0; i < len; ++i) steps.push_back({pick(27), pick(6 + i), pick(6 + i), pick(6 + i), float(pick(9) - 4) * 0.5f});
        const MultiFn<float> f = [&](const std::vector<Tensor>& x) {
            std::vector<Tensor> v{x[0], x[1].slice(0, 0, B), x[2], x[3], x[4], x[5].permute({2, 1, 0})};
            for (auto& s : steps) {
                const Tensor &a = v[size_t(s.a)], &b = v[size_t(s.b)], &c = v[size_t(s.c)];
                switch (s.op) {
                    case 0: v.push_back(a + b); break;
                    case 1: v.push_back(a - b); break;
                    case 2: case 3: v.push_back(a * b); break;
                    case 4: v.push_back(a / b); break;
                    case 5: v.push_back(maximum(a, b)); break;
                    case 6: v.push_back(minimum(a, b)); break;
                    case 7: v.push_back(where(a, b, c)); break;
                    case 8: v.push_back(a + s.s); break;
                    case 9: v.push_back(a * s.s); break;
                    case 10: v.push_back(s.s - a); break;
                    case 11: v.push_back(s.s / a); break;
                    case 12: v.push_back(-a); break;
                    case 13: v.push_back(exp(clamp(a, -3.0f, 3.0f))); break;
                    case 14: v.push_back(sqrt(abs(a))); break;
                    case 15: v.push_back(square(tanh(a))); break;
                    case 16: v.push_back(sin(a)); break;
                    case 17: v.push_back(cos(a)); break;
                    case 18: v.push_back(relu(a)); break;
                    case 19: v.push_back(leaky_relu(a, 0.2f)); break;
                    case 20: v.push_back(gelu(a)); break;
                    case 21: v.push_back(silu(a)); break;
                    case 22: v.push_back(sigmoid(a)); break;
                    case 23: v.push_back(log(abs(a))); break;
                    case 24: v.push_back(pow(abs(a), 1.5f)); break;
                    case 25: v.push_back(sum(a, {-1}, true) * 0.1f); break;  // breaks the groups up
                    default: v.push_back((a.dim() ? a.unsqueeze(0) : a) * 1.0f + 0.0f); break;
                }
                if (v.back().dim() > 3) v.back() = v.back().dim() == 4 && v.back().size(0) == 1 ? v.back().select(0, 0) : v.back() ;
            }
            return std::vector<Tensor>{v.back(), v[v.size() / 2], v[v.size() - 2]};
        };
        const auto want = f(in);
        for (auto opt : option_sets()) {
            opt.verify = false;  // NaN inputs
            const auto g = compile(f, in, opt);
            for (int rep = 0; rep < 2; ++rep) {
                const auto got = g(in);
                for (size_t i = 0; i < want.size(); ++i) CHECK(same_bits(got[i], want[i]));
            }
        }
    }
}

TEST_CASE("compile: passes do what they say") {
    const Tensor x = Tensor::randn({64, 64}), y = Tensor::randn({64, 64});
    const auto run = [&](const MultiFn<float>& f, CompileOptions o = {}) { return compile<float>(f, {x, y}, o).stats(); };
    // Dead code: b is never used.
    CHECK(run([](const auto& i) { const Tensor b = exp(i[1]); return std::vector<Tensor>{i[0] * 2.0f}; }).live_ops == 1);
    // Common subexpressions.
    CHECK(run([](const auto& i) { return std::vector<Tensor>{matmul(i[0], i[1]) + matmul(i[0], i[1])}; }).merged == 1);
    // Constants fold, neutral elements vanish.
    auto s = run([](const auto& i) {
        const Tensor one = Tensor::ones({64, 64}) * 0.5f + 0.5f;
        return std::vector<Tensor>{-(-(i[0] * one)) + Tensor::zeros({64, 1})};
    });
    CHECK(s.folded == 2);
    CHECK(s.instructions == 0);
    // Six elementwise ops become one loop without intermediate tensors.
    s = run([](const auto& i) { return std::vector<Tensor>{sigmoid(i[0] * i[1] + 1.0f) * tanh(i[0]) - i[1]}; });
    CHECK(s.instructions == 1);
    CHECK(s.fused_ops == 6);
    CHECK(s.arena_bytes == 0);
    // a -> matmul(a) -> b with b also reading a: fusing a and b would be a cycle.
    s = run([](const auto& i) { const Tensor a = i[0] * 2.0f; return std::vector<Tensor>{a + matmul(a, i[1])}; });
    CHECK(s.instructions == 3);
    // A chain of matmuls needs two buffers however long it is.
    s = run([](const auto& i) { Tensor h = i[0]; for (int k = 0; k < 10; ++k) h = matmul(h, i[1]); return std::vector<Tensor>{h}; });
    CHECK(s.total_bytes == 10 * 64 * 64 * 4);
    CHECK(s.arena_bytes == 2 * 64 * 64 * 4);
}

TEST_CASE("compile: refuses what it cannot represent") {
    const std::vector<Tensor> in{Tensor::randn({8})};
    auto c = [&](auto f) { return compile<float>([f](const std::vector<Tensor>& i) { return std::vector<Tensor>{f(i[0])}; }, in); };
    CHECK_THROWS_AS(c([](const Tensor& x) { return x * x.sum().item(); }), Error);           // value frozen into the graph
    CHECK_THROWS_AS(c([](const Tensor& x) { return x + Tensor::randn({8}); }), Error);       // unknown source
    CHECK_THROWS_AS(c([](const Tensor& x) { return dropout(x, 0.5f, true); }), Error);
    CHECK_THROWS_AS(c([](const Tensor& x) { Tensor y = x * 2.0f; y.add_(x); return y; }), Error);
    CHECK_THROWS_AS(c([](const Tensor& x) { return x.to<double>().to<float>(); }), Error);
    CHECK_THROWS_AS(c([&](const Tensor& x) { return c([](const Tensor& y) { return y; })({x})[0]; }), Error);  // nested
    // Tracing stops cleanly after a failure.
    const auto ok = c([](const Tensor& x) { return x * 2.0f; });
    CHECK_THROWS_AS(ok({Tensor::randn({9})}), Error);
    CHECK_THROWS_AS(ok({}), Error);
}

TEST_CASE("compile: captured tensors are constants, and changing one is caught") {
    Tensor w = Tensor::full({4}, 3.0f);
    const auto f = compile<float>([&](const auto& i) { return std::vector<Tensor>{i[0] * w, i[0], i[0].reshape({2, 2})}; }, {Tensor::ones({4})});
    const Tensor x = Tensor::from({1, 2, 3, 4}, {4});
    auto r = f({x});
    CHECK_VEC(r[0], {3, 6, 9, 12});
    r[1].fill_(0);  // outputs never alias inputs
    r[2].fill_(0);
    CHECK_VEC(x, {1, 2, 3, 4});
    w.fill_(5.0f);
    CHECK_THROWS_AS(f({x}), Error);
}

TEST_CASE("compile: a transformer training step with momentum follows eager training") {
    manual_seed(41);
    nn::TransformerConfig cfg{.vocab_size = 17, .dim = 16, .layers = 2, .heads = 4, .kv_heads = 2, .hidden = 24, .max_len = 12};
    cfg.rms_norm = cfg.swiglu = cfg.rotary = true;
    cfg.bias = false;
    nn::TransformerLM model(cfg);
    std::vector<int64_t> tok, tgt;
    for (int i = 0; i < 24; ++i) tok.push_back(i * 5 % 17), tgt.push_back((i * 5 + 5) % 17);
    const auto params = model.parameters();
    const size_t P = params.size();
    // state = parameters followed by momentum buffers; returns the new state and the loss.
    const MultiFn<float> step = [&](const std::vector<Tensor>& state) {
        nn::ParameterSwap swap(model, {state.begin(), state.begin() + int64_t(P)});
        const Tensor loss = model.loss(tok, tgt, 2);
        const auto g = grad<float>({loss}, model.parameters());
        NoGradGuard ng;
        std::vector<Tensor> next, momentum;
        for (size_t i = 0; i < P; ++i) {
            momentum.push_back(state[P + i] * 0.9f + g[i]);
            next.push_back(state[i] - momentum.back() * 0.05f);
        }
        next.insert(next.end(), momentum.begin(), momentum.end());
        next.push_back(loss.detach());
        return next;
    };
    std::vector<Tensor> eager;
    for (auto& p : params) eager.push_back(p.detach().clone());
    for (auto& p : params) eager.push_back(Tensor::zeros(p.shape()));
    std::vector<Tensor> compiled = eager;
    const auto fast = compile(step, eager, {.schedule = ScheduleKind::MinPeak, .schedule_states = 100});
    CHECK(fast.stats().fused_groups > 0);
    CHECK(fast.stats().arena_bytes < fast.stats().total_bytes);
    float first = 0, last_e = 0, last_c = 0;
    for (int it = 0; it < 15; ++it) {
        eager = step(eager);
        compiled = fast(compiled);
        last_e = eager.back().item(), last_c = compiled.back().item();
        if (it == 0) first = last_e;
        eager.pop_back();
        compiled.pop_back();
        CHECK(last_c == doctest::Approx(last_e).epsilon(1e-4));
    }
    CHECK(last_e < 0.7f * first);
    CHECK(model.parameters()[0].requires_grad());  // the swap restored the module
}

TEST_CASE("the backward engine runs multi-root graphs in the same order every time") {
    // Double backward starts from one root per parameter. The order used to follow
    // node addresses, so it changed between otherwise identical runs.
    manual_seed(4);
    std::vector<Tensor> in;
    for (int i = 0; i < 6; ++i) in.push_back(Tensor::randn({5, 5}));
    const MultiFn<float> hvp = [](const std::vector<Tensor>& a) {
        std::vector<Tensor> p;
        for (size_t i = 0; i < 3; ++i) p.push_back(a[i].detach()), p.back().requires_grad_(true);
        const Tensor loss = square(tanh(tanh(p[0].matmul(p[1])).matmul(p[2]))).sum();
        return grad<float>(grad<float>({loss}, p, {}, {.create_graph = true}), p, {a[3], a[4], a[5]});
    };
    const std::string ir = compile(hvp, in, {.fuse = false}).ir();
    std::vector<std::vector<float>> want;
    for (auto& t : hvp(in)) want.push_back(t.to_vector());
    std::vector<Tensor> clutter;  // moves the heap around
    for (int r = 0; r < 10; ++r) {
        for (int k = 0; k <= r; ++k) clutter.push_back(Tensor::zeros({k + 1}));
        CHECK(compile(hvp, in, {.fuse = false}).ir() == ir);
        const auto got = hvp(in);
        for (size_t i = 0; i < got.size(); ++i) CHECK(got[i].to_vector() == want[i]);
    }

    // Leaf hooks fire in graph order too.
    std::vector<int> first;
    for (int r = 0; r < 5; ++r) {
        std::vector<int> fired;
        std::vector<Tensor> x;
        Tensor y = Tensor::zeros({2});
        for (int i = 0; i < 12; ++i) {
            x.push_back(Tensor::ones({2}, true));
            x.back().register_hook([&fired, i](const Tensor& g) { fired.push_back(i); return g; });
            y = y + x.back() * float(i);
            clutter.push_back(Tensor::zeros({r + i + 1}));
        }
        y.sum().backward();
        CHECK(fired.size() == 12);
        if (r == 0) first = fired;
        CHECK(fired == first);
    }
}
