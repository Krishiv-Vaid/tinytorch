// Serving a set of requests that share a system prompt, four ways, and speculative
// decoding with an int8 copy of the model as the draft.
//
//   bench_serving MODEL_DIR [--threads N] [--requests R] [--shared S] [--reps K]
//
// Strategies are interleaved, so a slow period of the machine hits all of them.
// Every strategy must produce the same tokens as one-at-a-time generation; the
// table reports how many requests did.

#include <numeric>

#include "bench_common.h"

using namespace tt;
using clk = std::chrono::steady_clock;

namespace {
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
Stats sorted(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {std::move(v)};
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: bench_serving MODEL_DIR [--threads N] [--requests R] [--shared S] [--reps K]\n"), 2;
    int threads = num_threads(), reps = 3;
    int64_t requests = 12, shared = 128;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--threads") threads = std::stoi(v);
        else if (k == "--requests") requests = std::stoll(v);
        else if (k == "--shared") shared = std::stoll(v);
        else if (k == "--reps") reps = std::stoi(v);
        else return std::fprintf(stderr, "unknown option %s\n", k.c_str()), 2;
    }
    set_num_threads(threads);
    auto model = nn::load_pretrained(argv[1]);
    const int64_t V = model->config().vocab_size;
    std::vector<std::vector<int64_t>> prompts;
    std::vector<int64_t> lengths;
    int64_t total = 0;
    for (int64_t r = 0; r < requests; ++r) {
        std::vector<int64_t> p;
        for (int64_t i = 0; i < shared; ++i) p.push_back((i * 7919 + 13) % V);
        for (int64_t i = 0; i < 4 + r * 5 % 29; ++i) p.push_back((i * 104729 + r * 31 + 5) % V);
        prompts.push_back(p);
        lengths.push_back(8 + r * 11 % 33);  // 8 to 40 new tokens
        total += lengths.back();
    }
    std::printf("%s: %lld requests, prompts of %lld shared + 4 to 32 own tokens, 8 to 40 new tokens (%lld in all), greedy; %d threads, %d runs.\n\n%s\n",
                argv[1], (long long)requests, (long long)shared, (long long)total, threads, reps, environment().c_str());

    using Outputs = std::vector<std::vector<int64_t>>;
    nn::EngineStats plain_stats, prefix_stats;
    auto engine = [&](bool prefix, nn::EngineStats& stats) {
        nn::Engine e(*model, {.pages = 512, .max_batch_tokens = 128, .prefix_cache = prefix});
        for (size_t r = 0; r < prompts.size(); ++r) e.submit(prompts[r], {.max_new_tokens = lengths[r]});
        Outputs out(prompts.size());
        for (auto& [id, v] : e.run()) out[size_t(id)] = v;
        stats = e.stats();
        return out;
    };
    const std::vector<std::pair<const char*, std::function<Outputs()>>> ways{
        {"one at a time", [&] {
             Outputs out;
             for (size_t r = 0; r < prompts.size(); ++r) out.push_back(nn::generate(*model, {prompts[r]}, {.max_new_tokens = lengths[r]})[0]);
             return out;
         }},
        {"static batch (padded, waits for the longest)", [&] {
             Outputs out = nn::generate(*model, prompts, {.max_new_tokens = *std::max_element(lengths.begin(), lengths.end())});
             for (size_t r = 0; r < out.size(); ++r) out[r].resize(size_t(lengths[r]));
             return out;
         }},
        {"engine", [&] { return engine(false, plain_stats); }},
        {"engine + prefix cache", [&] { return engine(true, prefix_stats); }},
    };
    std::vector<std::vector<double>> times(ways.size());
    std::vector<Outputs> outs(ways.size());
    for (int rep = 0; rep < reps; ++rep)
        for (size_t w = 0; w < ways.size(); ++w) {
            const auto t0 = clk::now();
            outs[w] = ways[w].second();
            times[w].push_back(since(t0));
        }
    std::printf("| strategy | total s, median (min-max) | new tokens/s | speedup | outputs identical to one at a time |\n|---|---:|---:|---:|---:|\n");
    const double base = sorted(times[0]).median();
    for (size_t w = 0; w < ways.size(); ++w) {
        const Stats s = sorted(times[w]);
        int same = 0;
        for (size_t r = 0; r < prompts.size(); ++r) same += outs[w][r] == outs[0][r];
        std::printf("| %s | %.2f (%.2f-%.2f) | %.1f | %.2fx | %d/%lld |\n", ways[w].first, s.median(), s.min(), s.samples.back(), double(total) / s.median(),
                    base / s.median(), same, (long long)requests);
    }
    std::printf("\nRows through the model: %lld without, %lld with the prefix cache (%lld positions reused). Peak pages: %lld and %lld of 16 positions.\n",
                (long long)plain_stats.computed_tokens, (long long)prefix_stats.computed_tokens, (long long)prefix_stats.reused_tokens,
                (long long)plain_stats.peak_pages, (long long)prefix_stats.peak_pages);

    // The draft must be cheaper than the target and agree with it often.
    auto draft = nn::load_pretrained(argv[1]);
    draft->quantize_int8();
    const nn::SamplingOptions opt{.max_new_tokens = 48};
    const std::vector<int64_t> prompt(prompts[0].begin(), prompts[0].begin() + 32);
    std::vector<int64_t> want;
    std::vector<int> ks{0, 2, 4, 8};
    std::vector<std::vector<double>> t(ks.size());
    std::vector<nn::SpeculativeStats> st(ks.size());
    std::vector<char> same(ks.size(), 1);
    for (int rep = 0; rep < reps; ++rep)
        for (size_t i = 0; i < ks.size(); ++i) {
            const auto t0 = clk::now();
            const auto got = ks[i] ? nn::generate_speculative(*model, *draft, prompt, ks[i], opt, &st[i]) : nn::generate(*model, {prompt}, opt)[0];
            t[i].push_back(since(t0));
            if (!ks[i]) want = got;
            same[i] = same[i] && got == want;
        }
    std::printf("\nSpeculative decoding, float32 target, int8 copy as draft, %lld new tokens, greedy:\n\n"
                "| proposals per step | tokens/s, median | target calls | accepted | same output |\n|---|---:|---:|---:|---|\n", (long long)opt.max_new_tokens);
    for (size_t i = 0; i < ks.size(); ++i) {
        const double rate = double(want.size()) / sorted(t[i]).median();
        if (!ks[i]) std::printf("| none | %.1f | %zu | | |\n", rate, want.size());
        else std::printf("| %d | %.1f | %lld | %lld/%lld | %s |\n", ks[i], rate, (long long)st[i].target_calls, (long long)st[i].accepted, (long long)st[i].proposed,
                         same[i] ? "yes" : "no");
    }
}
