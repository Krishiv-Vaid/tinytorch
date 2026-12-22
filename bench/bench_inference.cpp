// Autoregressive inference: prefill throughput, time to first token and decode
// speed, for float32 and int8 weights, on a pretrained checkpoint.
//
//   bench_inference MODEL_DIR [--threads N] [--prompt-tokens P] [--tokens N] [--batch B] [--csv FILE]

#include <cstring>

#include "bench_common.h"

using namespace tt;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: bench_inference MODEL_DIR [--threads N] [--prompt-tokens P] [--tokens N] [--batch B] [--csv FILE]\n");
        return 2;
    }
    int threads = num_threads();
    int64_t prompt_len = 128, tokens = 64, batch = 1;
    std::string csv_path;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--threads") threads = std::stoi(v);
        else if (k == "--prompt-tokens") prompt_len = std::stoll(v);
        else if (k == "--tokens") tokens = std::stoll(v);
        else if (k == "--batch") batch = std::stoll(v);
        else if (k == "--csv") csv_path = v;
    }
    set_num_threads(threads);
    auto model = nn::load_pretrained(argv[1]);
    const auto& c = model->config();
    std::printf("%s: %lld parameters; batch %lld, prompt %lld tokens, %lld generated; %d thread%s. Median of 5 runs.\n\n%s\n", argv[1],
                (long long)model->num_parameters(), (long long)batch, (long long)prompt_len, (long long)tokens, threads, threads == 1 ? "" : "s",
                environment().c_str());
    std::printf("| weights | weight MiB | prefill tokens/s | time to first token ms | decode tokens/s | ms per token (p95) | KV cache MiB |\n"
                "|---|---:|---:|---:|---:|---:|---:|\n");
    std::FILE* csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
    if (csv) std::fprintf(csv, "weights,threads,batch,prompt,tokens,prefill_tok_s,ttft_ms,decode_tok_s,token_ms_median,token_ms_p95\n");
    std::vector<std::vector<int64_t>> prompts(static_cast<size_t>(batch));
    for (int64_t b = 0; b < batch; ++b)
        for (int64_t i = 0; i < prompt_len; ++i) prompts[size_t(b)].push_back((i * 7919 + b * 31) % c.vocab_size);
    for (int q = 0; q < 2; ++q) {
        if (q == 1) model->quantize_int8();
        int64_t weight_bytes = 0;
        for (auto& b : model->blocks)
            for (auto& l : {b->attn->wq, b->attn->wk, b->attn->wv, b->attn->wo, b->mlp->up, b->mlp->gate, b->mlp->down})
                if (l) weight_bytes += q ? l->qweight->bytes() : l->weight.numel() * 4;
        weight_bytes += q && model->tied_head_q ? model->tied_head_q->bytes() : model->token_embedding.numel() * 4;
        std::vector<double> ttft, decode, per_token;
        int64_t kv = 0;
        for (int rep = 0; rep < 6; ++rep) {
            auto t0 = clk::now(), last = t0;
            clk::time_point first;
            int64_t n = 0;
            std::vector<double> gaps;
            nn::generate(*model, prompts, {.max_new_tokens = tokens}, [&](size_t row, int64_t) {
                if (row != 0) return true;
                const auto now = clk::now();
                if (n++ == 0) first = now;
                else gaps.push_back(std::chrono::duration<double>(now - last).count());
                last = now;
                return true;
            });
            kv = model->make_cache(batch, prompt_len + tokens).bytes();
            if (rep == 0) continue;  // warm-up
            ttft.push_back(std::chrono::duration<double>(first - t0).count());
            decode.push_back(double(n - 1) / std::chrono::duration<double>(last - first).count());
            per_token.insert(per_token.end(), gaps.begin(), gaps.end());
        }
        auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::sort(per_token.begin(), per_token.end());
        const double p95 = per_token[size_t(0.95 * double(per_token.size() - 1))];
        const double tt_ms = median(ttft) * 1e3, dec = median(decode) * double(batch);
        std::printf("| %s | %.0f | %.0f | %.1f | %.1f | %.1f (%.1f) | %.1f |\n", q ? "int8" : "float32", double(weight_bytes) / (1 << 20),
                    double(batch * prompt_len) / median(ttft), tt_ms, dec, median(per_token) * 1e3, p95 * 1e3, double(kv) / (1 << 20));
        std::fflush(stdout);
        if (csv)
            std::fprintf(csv, "%s,%d,%lld,%lld,%lld,%.1f,%.2f,%.2f,%.3f,%.3f\n", q ? "int8" : "float32", threads, (long long)batch,
                         (long long)prompt_len, (long long)tokens, double(batch * prompt_len) / median(ttft), tt_ms, dec,
                         median(per_token) * 1e3, p95 * 1e3);
    }
    if (csv) std::fclose(csv);
}
