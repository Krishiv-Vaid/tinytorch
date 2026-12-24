// The serving engine against generate(), its page accounting under pressure, and
// speculative decoding.
#include <cmath>

#include "helpers.h"

using namespace tt::nn;

namespace {

std::shared_ptr<TransformerLM> tiny(bool llama, int64_t layers = 2, uint64_t seed = 5) {
    manual_seed(seed);
    TransformerConfig c{.vocab_size = 29, .dim = 16, .layers = layers, .heads = 4, .hidden = 32, .max_len = 96};
    if (llama) {
        c.kv_heads = 2;
        c.rms_norm = c.swiglu = c.rotary = true;
        c.bias = false;
        c.tie_embeddings = false;
    }
    auto m = std::make_shared<TransformerLM>(c);
    NoGradGuard ng;
    for (auto& p : m->parameters()) p.mul_(6.0f);  // spread the logits so that greedy choices are not near-ties
    return m;
}

std::vector<int64_t> prompt(int64_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> p;
    for (int64_t i = 0; i < n; ++i) p.push_back(int64_t(rng() % 29));
    return p;
}

}  // namespace

TEST_CASE("engine: continuous batching reproduces one-at-a-time generation") {
    for (bool llama : {false, true}) {
        const auto m = tiny(llama);
        std::vector<std::vector<int64_t>> want;
        std::vector<SamplingOptions> opts;
        std::vector<std::vector<int64_t>> prompts;
        for (int i = 0; i < 12; ++i) {
            prompts.push_back(prompt(1 + (i * 7) % 40, uint64_t(i)));
            SamplingOptions o{.max_new_tokens = 5 + i, .seed = uint64_t(100 + i)};
            if (i % 3 == 1) o.temperature = 0.8, o.top_k = 10;
            if (i % 3 == 2) o.stop = {3, 4, 5};
            opts.push_back(o);
            want.push_back(generate(*m, {prompts.back()}, o)[0]);
        }
        // Different page sizes, budgets and pool sizes change the schedule, never the result.
        for (const EngineOptions& eo : {EngineOptions{}, EngineOptions{.page_size = 4, .pages = 16, .max_batch_tokens = 9},
                                        EngineOptions{.page_size = 7, .pages = 9, .max_batch_tokens = 64, .prefix_cache = false},
                                        EngineOptions{.page_size = 1, .pages = 56, .max_batch_tokens = 5, .max_running = 3}}) {
            CAPTURE(eo.page_size);
            Engine e(*m, eo);
            std::map<int64_t, std::vector<int64_t>> got;
            for (size_t i = 0; i < prompts.size(); ++i) {
                CHECK(e.submit(prompts[i], opts[i]) == int64_t(i));
                for (auto& ev : e.step())  // requests arrive while others run
                    if (auto& v = got[ev.request]; ev.token >= 0) v.push_back(ev.token);
            }
            for (auto& [id, v] : e.run()) got[id].insert(got[id].end(), v.begin(), v.end());
            for (size_t i = 0; i < prompts.size(); ++i) {
                CAPTURE(i);
                CHECK(got[int64_t(i)] == want[i]);
            }
            CHECK(e.pool().referenced() == 0);  // no page leaks
            if (eo.pages == 9) CHECK(e.stats().preemptions > 0);
        }
    }
}

TEST_CASE("engine: shared prefixes are computed once") {
    const auto m = tiny(true);
    const auto system = prompt(40, 1);
    std::vector<std::vector<int64_t>> prompts;
    for (int i = 0; i < 6; ++i) {
        auto p = system;
        p.push_back(i);
        prompts.push_back(p);
    }
    const SamplingOptions o{.max_new_tokens = 4};
    Engine e(*m, {.page_size = 8, .pages = 64});
    e.submit(prompts[0], o);
    e.run();
    for (size_t i = 1; i < prompts.size(); ++i) e.submit(prompts[i], o);
    const auto got = e.run();
    CHECK(e.stats().reused_tokens == 5 * 40);
    CHECK(e.stats().computed_tokens == 41 + 3 + 5 * (1 + 3));
    for (size_t i = 1; i < prompts.size(); ++i) CHECK(got.at(int64_t(i)) == generate(*m, {prompts[i]}, o)[0]);
    // The same prompt again still computes its last page, whose logits are needed.
    e.submit(system, o);
    e.run();
    CHECK(e.stats().reused_tokens == 5 * 40 + 32);
}

TEST_CASE("engine: page pool bookkeeping") {
    PagePool p(3, 2, 1, 1, 1, true);
    const int a = *p.acquire(), b = *p.acquire();
    p.index(a, -1, {1, 2});
    p.index(b, a, {3, 4});
    CHECK_FALSE(p.find(-1, {3, 4}).has_value());  // same tokens, different prefix
    p.release(b);
    p.release(a);
    CHECK(p.available() == 3);
    CHECK(p.find(-1, {1, 2}) == a);
    CHECK(p.find(a, {3, 4}) == b);
    CHECK(p.references(a) == 1);
    p.release(b);
    const int c = *p.acquire(), d = *p.acquire();  // the free one, then b is evicted
    CHECK(c != a);
    CHECK(d == b);
    CHECK(p.evictions() == 1);
    CHECK_FALSE(p.find(a, {3, 4}).has_value());
    CHECK_FALSE(p.acquire().has_value());
    p.release(c);
    CHECK_THROWS_AS(p.release(c), Error);
    CHECK_THROWS_AS(p.index(d, -1, {1}), Error);
}

TEST_CASE("engine: cancelling, limits and invalid requests") {
    const auto m = tiny(false);
    Engine e(*m, {.page_size = 4, .pages = 8});
    CHECK_THROWS_AS(e.submit({}), Error);
    CHECK_THROWS_AS(e.submit({29}), Error);
    CHECK_THROWS_AS(e.submit(prompt(30, 1), {.max_new_tokens = 10}), Error);  // 39 positions, 32 in the pool
    const int64_t a = e.submit(prompt(5, 1), {.max_new_tokens = 20}), b = e.submit(prompt(5, 2), {.max_new_tokens = 20});
    e.step();
    e.cancel(a);
    e.cancel(12345);
    const auto got = e.run();
    CHECK(got.at(a).empty());
    CHECK(got.at(b).size() == 19);
    CHECK(e.idle());
    CHECK(e.step().empty());
}

TEST_CASE("speculative decoding: greedy output is the target's, with fewer target calls") {
    for (bool llama : {false, true}) {
        const auto target = tiny(llama), other = tiny(llama, 1, 77);
        const auto p = prompt(9, 3);
        const SamplingOptions o{.max_new_tokens = 40};
        const auto want = generate(*target, {p}, o)[0];
        SpeculativeStats st;
        CHECK(generate_speculative(*target, *target, p, 4, o, &st) == want);  // a perfect draft
        CHECK(st.accepted == st.proposed);
        CHECK(st.target_calls == 8);
        CHECK(generate_speculative(*target, *other, p, 3, o, &st) == want);   // a bad one
        CHECK(st.target_calls <= 40);
        // Up to the position limit of the model.
        const SamplingOptions all{.max_new_tokens = 1000};
        CHECK(generate_speculative(*target, *other, p, 5, all) == generate(*target, {p}, all)[0]);
    }
}

TEST_CASE("speculative decoding: accepted and corrected tokens follow the target distribution") {
    const std::vector<double> p{0.5, 0.2, 0.0, 0.3}, q{0.1, 0.6, 0.2, 0.1};
    std::mt19937_64 rng(1);
    std::discrete_distribution<int> from_q(q.begin(), q.end());
    std::vector<double> count(4, 0);
    const int n = 200000;
    int accepted = 0;
    for (int i = 0; i < n; ++i) {
        const auto [ok, t] = speculative_accept(p, q, from_q(rng), rng);
        count[size_t(t)] += 1.0 / n;
        accepted += ok;
    }
    for (size_t i = 0; i < 4; ++i) CHECK(std::abs(count[i] - p[i]) < 5 * std::sqrt(p[i] * (1 - p[i]) / n) + 1e-9);
    CHECK(std::abs(double(accepted) / n - 0.4) < 0.01);  // sum of min(p, q)

    // Whole pipeline: two sampled tokens, joint frequencies against plain sampling.
    const auto target = tiny(true), draft = tiny(true, 1, 9);
    SamplingOptions o{.max_new_tokens = 2, .temperature = 1.5, .top_k = 3};
    std::map<std::vector<int64_t>, double> a, b;
    const int runs = 4000;
    for (int i = 0; i < runs; ++i) {
        o.seed = uint64_t(i);
        a[generate_speculative(*target, *draft, {1, 2, 3}, 2, o)] += 1.0 / runs;
        o.seed = uint64_t(i) + 1000000;
        b[generate(*target, {{1, 2, 3}}, o)[0]] += 1.0 / runs;
    }
    CHECK(b.size() > 3);
    for (auto& [seq, f] : b) CHECK(std::abs(a[seq] - f) < 5 * std::sqrt(2 * f / runs));
}

TEST_CASE("token_distribution is what sample_token draws from") {
    const std::vector<float> l{1.0f, 0.5f, -0.3f, 2.0f, 0.0f};
    std::mt19937_64 rng(2);
    for (const SamplingOptions& o : {SamplingOptions{.temperature = 1.0}, SamplingOptions{.temperature = 0.7, .top_k = 3},
                                     SamplingOptions{.temperature = 1.0, .top_p = 0.8, .repetition_penalty = 1.3}, SamplingOptions{}}) {
        const auto p = token_distribution(l.data(), 5, {3, 2}, o);
        std::vector<double> count(5, 0);
        const int n = 40000;
        for (int i = 0; i < n; ++i) count[size_t(sample_token(l.data(), 5, {3, 2}, o, rng))] += 1.0 / n;
        for (size_t i = 0; i < 5; ++i) CHECK(std::abs(count[i] - p[i]) < 5 * std::sqrt(p[i] * (1 - p[i]) / n) + 1e-9);
    }
}
