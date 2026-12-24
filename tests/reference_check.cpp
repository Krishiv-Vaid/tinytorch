// Compares TinyTorch with PyTorch results written by tools/make_reference.py.
//   reference_check MODEL_DIR...
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>

#include "tinytorch/tinytorch.h"

using namespace tt;

namespace {
int failures = 0, checks = 0;
void report(const char* what, bool ok, const std::string& detail) {
    std::printf("  %-34s %s  %s\n", what, ok ? "ok  " : "FAIL", detail.c_str());
    failures += !ok;
    ++checks;
}
std::vector<int64_t> ints(const Tensor& t) {
    std::vector<int64_t> r;
    for (float v : t.to_vector()) r.push_back(int64_t(v));
    return r;
}
std::string num(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2e", v);
    return b;
}
// max |a - b| / max |b|
double rel_error(const Tensor& a, const Tensor& b) {
    return double(max_abs_diff(a, b)) / std::max(1e-30, double(b.abs().max().item()));
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) {
        std::fprintf(stderr, "usage: reference_check MODEL_DIR...\nno model directory given: nothing was checked\n");
        return 2;
    }
    for (int a = 1; a < argc; ++a) {
        const std::string dir = argv[a];
        std::printf("%s\n", dir.c_str());
        const SafeTensors ref(dir + "/reference.safetensors");
        if (std::filesystem::exists(dir + "/merges.txt")) {
            const Tokenizer tok = Tokenizer::load(dir);
            int n = 0, bad = 0;
            for (; ref.contains("text." + std::to_string(n)); ++n) {
                const auto& e = ref.entry("text." + std::to_string(n));
                const std::string text(reinterpret_cast<const char*>(e.data), e.nbytes);
                const auto got = tok.encode(text);
                bad += got != ints(ref.tensor("ids." + std::to_string(n))) || (tok.covers_all_bytes() && tok.decode(got) != text);
            }
            report("tokenizer", n > 0 && bad == 0, std::to_string(n - bad) + "/" + std::to_string(n) + " texts identical");
        }
        auto m = nn::load_pretrained(dir);
        const auto x = ints(ref.tensor("input"));
        const Tensor logits = m->forward(x, 1);
        const Tensor want = ref.tensor("logits");
        const Tensor got = logits.reshape(want.shape());
        report("logits", max_abs_diff(got, want) < 2e-3f, "max abs error " + num(max_abs_diff(got, want)) + ", relative " + num(rel_error(got, want)));
        const int64_t T = int64_t(x.size());
        const Tensor loss = cross_entropy(got.narrow(0, 0, T - 1), std::vector<int64_t>(x.begin() + 1, x.end()));
        const double dl = std::abs(double(loss.item()) - double(ref.tensor("loss").item()));
        report("loss", dl < 1e-4, "error " + num(dl));
        loss.backward();
        std::map<std::string, Tensor> grads;
        const std::string g2 = "transformer.", ll = "model.";
        grads[g2 + "wte.weight"] = grads[ll + "embed_tokens.weight"] = m->token_embedding.grad();
        if (m->position_embedding.defined()) grads[g2 + "wpe.weight"] = m->position_embedding.grad();
        for (size_t i = 0; i < m->blocks.size(); ++i) {
            auto& b = *m->blocks[i];
            const std::string h = g2 + "h." + std::to_string(i) + ".", l = ll + "layers." + std::to_string(i) + ".";
            if (!b.mlp->gate) {
                grads[h + "attn.c_attn.weight"] = cat<float>({b.attn->wq->weight.grad(), b.attn->wk->weight.grad(), b.attn->wv->weight.grad()}, 0).t();
                grads[h + "mlp.c_fc.weight"] = b.mlp->up->weight.grad().t();
                grads[h + "ln_1.weight"] = std::dynamic_pointer_cast<nn::LayerNorm>(b.norm1)->weight.grad();
            } else {
                grads[l + "self_attn.k_proj.weight"] = b.attn->wk->weight.grad();
                grads[l + "mlp.gate_proj.weight"] = b.mlp->gate->weight.grad();
                grads[l + "input_layernorm.weight"] = std::dynamic_pointer_cast<nn::RMSNorm>(b.norm1)->weight.grad();
            }
        }
        if (auto n = std::dynamic_pointer_cast<nn::LayerNorm>(m->norm)) grads[g2 + "ln_f.bias"] = n->bias.grad();
        if (auto n = std::dynamic_pointer_cast<nn::RMSNorm>(m->norm)) grads[ll + "norm.weight"] = n->weight.grad();
        int n_grads = 0;
        for (auto& [name, e] : ref.entries()) {
            if (name.rfind("grad.", 0) != 0) continue;
            const double r = rel_error(grads.at(name.substr(5)), ref.tensor(name));
            ++n_grads;
            report(name.substr(0, 34).c_str(), r < 1e-3, "relative error " + num(r));
        }
        report("reference has gradients", n_grads > 0, std::to_string(n_grads) + " tensors");
        const auto greedy = ints(ref.tensor("greedy"));
        const auto out = nn::generate(*m, {ints(ref.tensor("prompt"))}, {.max_new_tokens = int64_t(greedy.size())})[0];
        const auto same = std::mismatch(greedy.begin(), greedy.end(), out.begin()).first - greedy.begin();
        report("greedy continuation", !greedy.empty() && out == greedy, std::to_string(same) + "/" + std::to_string(greedy.size()) + " tokens identical");
    }
    if (failures) std::printf("%d of %d checks FAILED\n", failures, checks);
    else std::printf("all %d checks passed\n", checks);
    return failures != 0;
}
