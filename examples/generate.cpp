// Text generation with a pretrained GPT-2 or Llama checkpoint (Hugging Face layout).
//
//   generate MODEL_DIR [--prompt TEXT] [--tokens N] [--temperature T] [--top-k K]
//            [--top-p P] [--repetition-penalty R] [--seed S] [--threads N] [--int8]
//
// Streams tokens as they are produced, then reports prefill and decode speed.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "tinytorch/tinytorch.h"

using namespace tt;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: generate MODEL_DIR [--prompt TEXT] [--tokens N] [--temperature T] [--top-k K] [--top-p P]\n"
                             "                [--repetition-penalty R] [--seed S] [--threads N] [--int8]\n");
        return 2;
    }
    const std::string dir = argv[1];
    std::string prompt = "Once upon a time";
    nn::SamplingOptions opt{.max_new_tokens = 64};
    bool int8 = false;
    for (int i = 2; i < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--int8") {
            int8 = true;
            --i;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value\n", k.c_str());
            return 2;
        }
        const std::string v = argv[i + 1];
        if (k == "--prompt") prompt = v;
        else if (k == "--tokens") opt.max_new_tokens = std::stoll(v);
        else if (k == "--temperature") opt.temperature = std::stod(v);
        else if (k == "--top-k") opt.top_k = std::stoll(v);
        else if (k == "--top-p") opt.top_p = std::stod(v);
        else if (k == "--repetition-penalty") opt.repetition_penalty = std::stod(v);
        else if (k == "--seed") opt.seed = std::stoull(v);
        else if (k == "--threads") set_num_threads(std::stoi(v));
        else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    try {
        auto t0 = clk::now();
        auto model = nn::load_pretrained(dir);
        const Tokenizer tok = Tokenizer::load(dir);
        if (int8) model->quantize_int8();
        const double load_s = std::chrono::duration<double>(clk::now() - t0).count();
        std::vector<int64_t> ids = tok.encode(prompt);
        // Llama-family vocabularies (SentencePiece) are not byte-level BPE.
        if (ids.empty()) ids.push_back(0);
        for (const char* eos : {"<|endoftext|>", "</s>", "<|im_end|>"})
            if (tok.special_id(eos) >= 0) opt.stop.push_back(tok.special_id(eos));
        std::fprintf(stderr, "%s: %lld parameters (%s), loaded in %.2f s; prompt %zu tokens; %d threads\n", dir.c_str(),
                     (long long)model->num_parameters(), int8 ? "int8 weights" : "float32", load_s, ids.size(), num_threads());
        std::printf("%s", prompt.c_str());
        std::fflush(stdout);
        clk::time_point first;
        int64_t n = 0;
        t0 = clk::now();
        nn::generate(*model, {ids}, opt, [&](size_t, int64_t t) {
            if (n++ == 0) first = clk::now();
            std::printf("%s", tok.token_bytes(t).c_str());
            std::fflush(stdout);
            return true;
        });
        const auto end = clk::now();
        const double ttft = std::chrono::duration<double>(first - t0).count();
        const double decode = std::chrono::duration<double>(end - first).count();
        std::printf("\n");
        std::fprintf(stderr, "time to first token %.1f ms (%.0f prompt tokens/s); %lld more tokens at %.1f tokens/s\n", ttft * 1e3,
                     double(ids.size()) / ttft, (long long)(n - 1), n > 1 ? double(n - 1) / decode : 0.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
