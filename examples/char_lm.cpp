// Trains a small character-level GPT on a text file and samples from it.
//
//   char_lm [--data FILE] [--steps N] [--batch B] [--context T] [--dim D] [--layers L]
//           [--heads H] [--lr LR] [--threads N] [--log FILE.csv] [--save FILE.safetensors]
//
// Without --data it trains on its own source code. Holds out the last 10% of
// the text and reports validation loss in nats per character.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>

#include "tinytorch/tinytorch.h"

using namespace tt;

int main(int argc, char** argv) {
    std::string data = __FILE__, log_path, save_path;
    int64_t steps = 2000, batch = 32, context = 128, dim = 192, layers = 4, heads = 6;
    double lr = 2e-3;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--data") data = v;
        else if (k == "--steps") steps = std::stoll(v);
        else if (k == "--batch") batch = std::stoll(v);
        else if (k == "--context") context = std::stoll(v);
        else if (k == "--dim") dim = std::stoll(v);
        else if (k == "--layers") layers = std::stoll(v);
        else if (k == "--heads") heads = std::stoll(v);
        else if (k == "--lr") lr = std::stod(v);
        else if (k == "--threads") set_num_threads(std::stoi(v));
        else if (k == "--log") log_path = v;
        else if (k == "--save") save_path = v;
    }
    std::ifstream f(data, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", data.c_str());
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    std::map<unsigned char, int64_t> vocab;
    for (unsigned char c : text) vocab.emplace(c, 0);
    std::string chars;
    for (auto& [c, id] : vocab) id = int64_t(chars.size()), chars += char(c);
    std::vector<int64_t> ids;
    for (unsigned char c : text) ids.push_back(vocab[c]);
    const int64_t split = int64_t(ids.size()) * 9 / 10;
    if (split <= context + 1 || int64_t(ids.size()) - split <= context + 1) {
        std::fprintf(stderr, "text too short for context %lld\n", (long long)context);
        return 1;
    }

    manual_seed(1337);
    nn::TransformerConfig cfg{.vocab_size = int64_t(chars.size()), .dim = dim, .layers = layers, .heads = heads, .max_len = context};
    nn::TransformerLM model(cfg);
    optim::AdamW opt(model.parameters(), {.lr = lr, .beta2 = 0.99, .weight_decay = 0.1});
    optim::CosineLR sched(opt, steps, lr / 10, std::min<int64_t>(100, steps / 10));
    std::printf("%zu characters (%lld for training), vocabulary %zu, %lld parameters, %d threads\n", text.size(), (long long)split,
                chars.size(), (long long)model.num_parameters(), num_threads());

    std::mt19937_64 rng(1);
    auto batch_of = [&](int64_t lo, int64_t hi, std::vector<int64_t>& x, std::vector<int64_t>& y) {
        x.clear(), y.clear();
        std::uniform_int_distribution<int64_t> pick(lo, hi - context - 1);
        for (int64_t b = 0; b < batch; ++b) {
            const int64_t s = pick(rng);
            x.insert(x.end(), ids.begin() + s, ids.begin() + s + context);
            y.insert(y.end(), ids.begin() + s + 1, ids.begin() + s + context + 1);
        }
    };
    auto evaluate = [&] {
        NoGradGuard ng;
        model.eval();
        double total = 0;
        std::vector<int64_t> x, y;
        std::mt19937_64 keep = rng;
        rng.seed(42);  // the same validation batches every time
        for (int i = 0; i < 8; ++i) {
            batch_of(split, int64_t(ids.size()), x, y);
            total += model.loss(x, y, batch).item();
        }
        rng = keep;
        model.train();
        return total / 8;
    };

    std::ofstream log;
    if (!log_path.empty()) log.open(log_path), log << "step,seconds,train_loss,val_loss,lr\n";
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> x, y;
    double smooth = 0;
    for (int64_t s = 1; s <= steps; ++s) {
        batch_of(0, split, x, y);
        double loss;
        {
            ArenaScope arena;  // activations of this step come from one bump-allocated block
            opt.zero_grad();
            const Tensor l = model.loss(x, y, batch);
            l.backward();
            optim::clip_grad_norm(opt.params(), 1.0);
            opt.step();
            loss = l.item();
        }
        sched.step();
        smooth = s == 1 ? loss : 0.95 * smooth + 0.05 * loss;
        if (s % 100 == 0 || s == steps) {
            const double val = evaluate();
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("step %5lld  train %.3f  val %.3f  (%.2f s/step)\n", (long long)s, smooth, val, secs / double(s));
            std::fflush(stdout);
            if (log.is_open()) log << s << ',' << secs << ',' << smooth << ',' << val << ',' << opt.lr() << '\n' << std::flush;
        }
    }
    if (!save_path.empty()) save_safetensors(save_path, model.named_parameters(), {{"chars", chars}});

    const std::string prompt = text.substr(size_t(split), 32);
    std::vector<int64_t> p;
    for (unsigned char c : prompt) p.push_back(vocab[c]);
    const auto out = nn::generate(model, {p}, {.max_new_tokens = 400, .temperature = 0.8, .top_k = 20, .seed = 7})[0];
    std::printf("\n--- sample (temperature 0.8) ---\n%s", prompt.c_str());
    for (int64_t t : out) std::printf("%c", chars[size_t(t)]);
    std::printf("\n");
}
