#include "tinytorch/transformer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <set>
#include <sstream>

#include "json.h"
#include "tinytorch/autograd.h"
#include "tinytorch/safetensors.h"

namespace tt::nn {

RMSNorm::RMSNorm(int64_t dim, float eps) : dim_(dim), eps_(eps) { weight = register_parameter("weight", Tensor::ones({dim})); }
std::string RMSNorm::name() const { return "RMSNorm(" + std::to_string(dim_) + ")"; }

int64_t KVCache::bytes() const {
    int64_t n = 0;
    for (auto& t : k) n += t.numel();
    for (auto& t : v) n += t.numel();
    return n * int64_t(sizeof(float));
}

namespace {
int64_t kv_heads(const TransformerConfig& c) { return c.kv_heads ? c.kv_heads : c.heads; }
ModulePtr make_norm(const TransformerConfig& c) {
    if (c.rms_norm) return std::make_shared<RMSNorm>(c.dim, float(c.norm_eps));
    return std::make_shared<LayerNorm>(c.dim, float(c.norm_eps));
}
// GPT-2 initialisation: N(0, 0.02), with the layers that write to the residual
// stream scaled down by sqrt(2 * layers) so its variance does not grow with depth.
std::shared_ptr<Linear> make_linear(int64_t in, int64_t out, const TransformerConfig& c, bool residual = false) {
    auto l = std::make_shared<Linear>(in, out, c.bias);
    init::normal_(l->weight, 0.0f, residual ? 0.02f / std::sqrt(2.0f * float(c.layers)) : 0.02f);
    if (l->bias.defined()) init::zeros_(l->bias);
    return l;
}
}  // namespace

SelfAttention::SelfAttention(const TransformerConfig& c)
    : H_(c.heads), Hk_(kv_heads(c)), D_(c.dim / c.heads), rotary_(c.rotary), base_(c.rope_base) {
    TT_CHECK(c.heads > 0 && c.dim % c.heads == 0, "transformer: ", c.heads, " heads do not divide dim ", c.dim);
    TT_CHECK(H_ % Hk_ == 0, "transformer: kv_heads ", Hk_, " does not divide heads ", H_);
    wq = register_module("wq", make_linear(c.dim, H_ * D_, c));
    wk = register_module("wk", make_linear(c.dim, Hk_ * D_, c));
    wv = register_module("wv", make_linear(c.dim, Hk_ * D_, c));
    wo = register_module("wo", make_linear(H_ * D_, c.dim, c, true));
}
std::string SelfAttention::name() const {
    std::ostringstream os;
    os << "SelfAttention(heads=" << H_ << ", kv_heads=" << Hk_ << ", head_dim=" << D_ << (rotary_ ? ", rotary" : "") << ")";
    return os.str();
}

Tensor SelfAttention::forward(const Tensor& x, KVCache* cache, size_t layer, const Tensor& key_mask) {
    const int64_t B = x.size(0), T = x.size(1);
    auto heads = [&](const Tensor& t, int64_t h) { return t.reshape({B, T, h, D_}).transpose(1, 2); };
    Tensor q = heads(wq->forward(x), H_), k = heads(wk->forward(x), Hk_), v = heads(wv->forward(x), Hk_);
    const int64_t past = cache ? cache->length : 0;
    if (rotary_) {
        q = rotary(q, past, base_);
        k = rotary(k, past, base_);
    }
    if (cache) {
        cache->k[layer].narrow(2, past, T).copy_(k);
        cache->v[layer].narrow(2, past, T).copy_(v);
        k = cache->k[layer].narrow(2, 0, past + T);
        v = cache->v[layer].narrow(2, 0, past + T);
    }
    const Tensor o = attention<float>(q, k, v, {.causal = true}, key_mask);
    return wo->forward(o.transpose(1, 2).reshape({B, T, H_ * D_}));
}

MLP::MLP(const TransformerConfig& c) {
    const int64_t h = c.hidden ? c.hidden : 4 * c.dim;
    up = register_module("up", make_linear(c.dim, h, c));
    if (c.swiglu) gate = register_module("gate", make_linear(c.dim, h, c));
    down = register_module("down", make_linear(h, c.dim, c, true));
}
Tensor MLP::forward(const Tensor& x) {
    if (gate) return down->forward(silu(gate->forward(x)) * up->forward(x));
    return down->forward(gelu(up->forward(x)));
}

TransformerBlock::TransformerBlock(const TransformerConfig& c) : dropout_(c.dropout) {
    norm1 = register_module("norm1", make_norm(c));
    attn = register_module("attn", std::make_shared<SelfAttention>(c));
    norm2 = register_module("norm2", make_norm(c));
    mlp = register_module("mlp", std::make_shared<MLP>(c));
}
Tensor TransformerBlock::forward(const Tensor& x, KVCache* cache, size_t layer, const Tensor& key_mask) {
    const Tensor h = x + dropout(attn->forward(norm1->forward(x), cache, layer, key_mask), dropout_, is_training());
    return h + dropout(mlp->forward(norm2->forward(h)), dropout_, is_training());
}

TransformerLM::TransformerLM(const TransformerConfig& c) : cfg_(c) {
    TT_CHECK(c.vocab_size > 0 && c.dim > 0 && c.layers >= 0 && c.max_len > 0, "transformer: sizes must be positive");
    token_embedding = register_parameter("token_embedding", Tensor::empty({c.vocab_size, c.dim}));
    init::normal_(token_embedding, 0.0f, 0.02f);
    if (!c.rotary) {
        position_embedding = register_parameter("position_embedding", Tensor::empty({c.max_len, c.dim}));
        init::normal_(position_embedding, 0.0f, 0.02f);
    }
    for (int64_t i = 0; i < c.layers; ++i)
        blocks.push_back(register_module("blocks." + std::to_string(i), std::make_shared<TransformerBlock>(c)));
    norm = register_module("norm", make_norm(c));
    if (!c.tie_embeddings) {
        TransformerConfig nb = c;
        nb.bias = false;
        head = register_module("head", make_linear(c.dim, c.vocab_size, nb));
    }
}
std::string TransformerLM::name() const {
    std::ostringstream os;
    os << "TransformerLM(vocab=" << cfg_.vocab_size << ", dim=" << cfg_.dim << ", layers=" << cfg_.layers << ")";
    return os.str();
}

Tensor TransformerLM::run(const std::vector<int64_t>& tokens, int64_t B, KVCache* cache, const std::vector<int64_t>& left_pad,
                          bool last_only) {
    TT_CHECK(B > 0 && !tokens.empty() && int64_t(tokens.size()) % B == 0, "transformer: ", tokens.size(),
             " tokens do not form ", B, " equal rows");
    const int64_t T = int64_t(tokens.size()) / B, past = cache ? cache->length : 0;
    TT_CHECK(past + T <= cfg_.max_len, "transformer: ", past + T, " positions exceed max_len ", cfg_.max_len);
    TT_CHECK(left_pad.empty() || int64_t(left_pad.size()) == B, "transformer: need one left_pad per row");
    Tensor mask;
    if (std::any_of(left_pad.begin(), left_pad.end(), [](int64_t p) { return p != 0; })) {
        mask = Tensor::ones({B, past + T});
        for (int64_t b = 0; b < B; ++b) std::fill_n(mask.data() + b * (past + T), std::min(left_pad[size_t(b)], past + T), 0.0f);
    }
    Tensor x = embedding(token_embedding, tokens);
    if (!cfg_.rotary) {
        std::vector<int64_t> pos;
        for (int64_t b = 0; b < B; ++b)
            for (int64_t t = 0; t < T; ++t) pos.push_back(std::max<int64_t>(0, past + t - (left_pad.empty() ? 0 : left_pad[size_t(b)])));
        x = x + embedding(position_embedding, pos);
    }  // RoPE only sees differences of positions, so left padding needs no correction
    x = dropout(x.reshape({B, T, cfg_.dim}), cfg_.dropout, is_training());
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (cfg_.checkpoint && !cache && GradMode::enabled())
            x = tt::checkpoint<float>([b = blocks[i], i](const std::vector<Tensor>& in) { return b->forward(in[0], nullptr, i, {}); }, {x});
        else
            x = blocks[i]->forward(x, cache, i, mask);
    }
    if (cache) cache->length += T;
    if (last_only) x = x.narrow(1, T - 1, 1);
    x = norm->forward(x);
    if (head) return head->forward(x);
    if (tied_head_q && !GradMode::enabled()) return linear_int8(x, *tied_head_q);
    return linear(x, token_embedding);
}

void TransformerLM::quantize_int8() {
    for (auto& b : blocks)
        for (auto& l : {b->attn->wq, b->attn->wk, b->attn->wv, b->attn->wo, b->mlp->up, b->mlp->gate, b->mlp->down})
            if (l) l->quantize_int8();
    if (head) head->quantize_int8();
    else tied_head_q = std::make_shared<Int8Weight>(Int8Weight::quantize(token_embedding));
}

Tensor TransformerLM::forward(const std::vector<int64_t>& tokens, int64_t batch) { return run(tokens, batch, nullptr, {}, false); }
Tensor TransformerLM::forward(const Tensor& tokens) {
    TT_CHECK(tokens.dim() == 2, "transformer: tokens must be [batch, time]");
    std::vector<int64_t> ids;
    for (float v : tokens.to_vector()) ids.push_back(int64_t(std::lround(v)));
    return forward(ids, tokens.size(0));
}
Tensor TransformerLM::loss(const std::vector<int64_t>& tokens, const std::vector<int64_t>& targets, int64_t batch) {
    return cross_entropy(forward(tokens, batch).reshape({-1, cfg_.vocab_size}), targets);
}

KVCache TransformerLM::make_cache(int64_t batch, int64_t capacity) const {
    TT_CHECK(capacity <= cfg_.max_len, "transformer: cache capacity ", capacity, " exceeds max_len ", cfg_.max_len);
    NoArenaGuard no_arena;
    KVCache c;
    c.capacity = capacity;
    for (int64_t i = 0; i < cfg_.layers; ++i) {
        c.k.push_back(Tensor::zeros({batch, kv_heads(cfg_), capacity, cfg_.dim / cfg_.heads}));
        c.v.push_back(Tensor::zeros({batch, kv_heads(cfg_), capacity, cfg_.dim / cfg_.heads}));
    }
    return c;
}

Tensor TransformerLM::step(const std::vector<int64_t>& tokens, int64_t batch, KVCache& cache, const std::vector<int64_t>& left_pad) {
    NoGradGuard ng;
    TT_CHECK(cache.k.size() == blocks.size() && (blocks.empty() || cache.k[0].size(0) == batch), "transformer: cache does not match");
    TT_CHECK(cache.length + int64_t(tokens.size()) / batch <= cache.capacity, "transformer: KV cache is full (", cache.capacity, ")");
    return run(tokens, batch, &cache, left_pad, true).reshape({batch, cfg_.vocab_size});
}

Tensor TransformerLM::step_all(const std::vector<int64_t>& tokens, int64_t batch, KVCache& cache) {
    NoGradGuard ng;
    TT_CHECK(cache.k.size() == blocks.size() && (blocks.empty() || cache.k[0].size(0) == batch), "transformer: cache does not match");
    TT_CHECK(cache.length + int64_t(tokens.size()) / batch <= cache.capacity, "transformer: KV cache is full (", cache.capacity, ")");
    return run(tokens, batch, &cache, {}, false);
}

// ---------------------------------------------------------------- generation

int64_t sample_token(const float* logits, int64_t V, const std::vector<int64_t>& history, const SamplingOptions& opt,
                     std::mt19937_64& rng) {
    TT_CHECK(V > 0, "sample_token: empty vocabulary");
    TT_CHECK(opt.temperature >= 0 && opt.top_p > 0 && opt.top_p <= 1 && opt.top_k >= 0 && opt.repetition_penalty > 0,
             "sample_token: invalid sampling options");
    std::vector<float> l(logits, logits + V);
    if (opt.repetition_penalty != 1.0)
        for (int64_t t : std::set<int64_t>(history.begin(), history.end()))
            if (t >= 0 && t < V) {
                float& x = l[size_t(t)];
                x = float(x > 0 ? x / opt.repetition_penalty : x * opt.repetition_penalty);
            }
    if (opt.temperature == 0.0) return std::max_element(l.begin(), l.end()) - l.begin();

    std::vector<int64_t> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), int64_t(0));
    auto higher = [&](int64_t a, int64_t b) { return l[size_t(a)] != l[size_t(b)] ? l[size_t(a)] > l[size_t(b)] : a < b; };
    size_t keep = opt.top_k > 0 ? size_t(std::min(opt.top_k, V)) : size_t(V);
    std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(keep), idx.end(), higher);
    std::vector<double> p(keep);
    double total = 0;
    for (size_t i = 0; i < keep; ++i) total += p[i] = std::exp((double(l[size_t(idx[i])]) - double(l[size_t(idx[0])])) / opt.temperature);
    if (opt.top_p < 1.0) {
        double acc = 0;
        for (size_t i = 0; i < keep; ++i)
            if ((acc += p[i]) >= opt.top_p * total) {
                keep = i + 1;
                total = acc;
                break;
            }
    }
    double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    for (size_t i = 0; i < keep; ++i)
        if ((u -= p[i]) < 0) return idx[i];
    return idx[keep - 1];
}

std::vector<std::vector<int64_t>> generate(TransformerLM& model, const std::vector<std::vector<int64_t>>& prompts,
                                           const SamplingOptions& opt, const std::function<bool(size_t, int64_t)>& on_token) {
    const size_t B = prompts.size();
    std::vector<std::vector<int64_t>> out(B);
    if (B == 0 || opt.max_new_tokens <= 0) return out;
    size_t longest = 0;
    for (auto& p : prompts) {
        TT_CHECK(!p.empty(), "generate: empty prompt");
        longest = std::max(longest, p.size());
    }
    TT_CHECK(int64_t(longest) <= model.config().max_len, "generate: prompt of ", longest, " tokens exceeds max_len ", model.config().max_len);
    struct EvalMode {
        TransformerLM& m;
        bool was = m.is_training();
        ~EvalMode() { m.train(was); }
    } restore{model};
    model.eval();
    std::vector<int64_t> tokens, pad;
    std::vector<std::vector<int64_t>> history = prompts;
    for (auto& p : prompts) {
        pad.push_back(int64_t(longest - p.size()));
        tokens.insert(tokens.end(), longest - p.size(), p[0]);
        tokens.insert(tokens.end(), p.begin(), p.end());
    }
    // The last token chosen is never fed back, hence the - 1.
    const int64_t steps = std::min(opt.max_new_tokens, model.config().max_len - int64_t(longest) + 1);
    KVCache cache = model.make_cache(int64_t(B), int64_t(longest) + steps - 1);
    std::vector<std::mt19937_64> rng;
    for (size_t b = 0; b < B; ++b) rng.emplace_back(opt.seed + b);
    std::vector<bool> done(B, false);
    size_t active = B;
    for (int64_t s = 0; s < steps && active; ++s) {
        const Tensor logits = model.step(tokens, int64_t(B), cache, pad);
        tokens.assign(B, 0);
        for (size_t b = 0; b < B; ++b) {
            if (done[b]) continue;  // keeps feeding token 0; its output is ignored
            const int64_t t = sample_token(logits.data() + int64_t(b) * logits.size(1), logits.size(1), history[b], opt, rng[b]);
            bool stop = std::find(opt.stop.begin(), opt.stop.end(), t) != opt.stop.end();
            if (!stop) {
                out[b].push_back(t);
                history[b].push_back(t);
                tokens[b] = t;
                stop = on_token && !on_token(b, t);
            }
            if (stop) {
                done[b] = true;
                --active;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------- pretrained weights

namespace {

void assign(Tensor dst, const Tensor& src, const std::string& what) {
    TT_CHECK(dst.shape() == src.shape(), "load_pretrained: ", what, " has shape ", to_string(src.shape()), ", expected ",
             to_string(dst.shape()));
    NoGradGuard ng;
    dst.copy_(src);
}

void require(bool ok, const char* what) { TT_CHECK(ok, "load_pretrained: unsupported configuration: ", what); }

std::string text_or(const json::Value& c, const char* key, const char* def) {
    const json::Value* v = c.find(key);
    return v && v->kind == json::Value::String ? v->string : def;
}

std::shared_ptr<TransformerLM> load_gpt2(const json::Value& c, const SafeTensors& f) {
    TransformerConfig t;
    t.vocab_size = c.at("vocab_size").as_int();
    t.dim = c.at("n_embd").as_int();
    t.layers = c.at("n_layer").as_int();
    t.heads = c.at("n_head").as_int();
    t.hidden = c.get_int("n_inner", 0);
    t.max_len = c.at("n_positions").as_int();
    t.norm_eps = c.get_double("layer_norm_epsilon", 1e-5);
    const std::string act = text_or(c, "activation_function", "gelu_new");
    require(act == "gelu_new" || act == "gelu_pytorch_tanh", "activation_function");
    require(!c.get_bool("scale_attn_by_inverse_layer_idx", false) && c.get_bool("scale_attn_weights", true), "attention scaling");
    auto m = std::make_shared<TransformerLM>(t);
    const std::string pre = f.contains("transformer.wte.weight") ? "transformer." : "";
    assign(m->token_embedding, f.tensor(pre + "wte.weight"), "wte");
    assign(m->position_embedding, f.tensor(pre + "wpe.weight"), "wpe");
    for (int64_t i = 0; i < t.layers; ++i) {
        const std::string p = pre + "h." + std::to_string(i) + ".";
        auto& b = *m->blocks[size_t(i)];
        // GPT-2 stores linear weights as [in, out], and q, k, v in one matrix.
        const Tensor w = f.tensor(p + "attn.c_attn.weight"), bias = f.tensor(p + "attn.c_attn.bias");
        TT_CHECK((w.shape() == Shape{t.dim, 3 * t.dim}) && bias.shape() == Shape{3 * t.dim}, "load_pretrained: bad c_attn shape");
        int64_t part = 0;
        for (auto& l : {b.attn->wq, b.attn->wk, b.attn->wv}) {
            assign(l->weight, w.narrow(1, part * t.dim, t.dim).t(), p + "c_attn.weight");
            assign(l->bias, bias.narrow(0, part * t.dim, t.dim), p + "c_attn.bias");
            ++part;
        }
        auto lin = [&](const std::shared_ptr<Linear>& l, const std::string& n) {
            assign(l->weight, f.tensor(p + n + ".weight").t(), p + n);
            assign(l->bias, f.tensor(p + n + ".bias"), p + n);
        };
        lin(b.attn->wo, "attn.c_proj");
        lin(b.mlp->up, "mlp.c_fc");
        lin(b.mlp->down, "mlp.c_proj");
        for (auto [mod, n] : {std::pair{b.norm1, "ln_1"}, {b.norm2, "ln_2"}}) {
            auto ln = std::dynamic_pointer_cast<LayerNorm>(mod);
            assign(ln->weight, f.tensor(p + n + ".weight"), p + n);
            assign(ln->bias, f.tensor(p + n + ".bias"), p + n);
        }
    }
    auto ln = std::dynamic_pointer_cast<LayerNorm>(m->norm);
    assign(ln->weight, f.tensor(pre + "ln_f.weight"), "ln_f");
    assign(ln->bias, f.tensor(pre + "ln_f.bias"), "ln_f");
    return m;
}

std::shared_ptr<TransformerLM> load_llama(const json::Value& c, const SafeTensors& f) {
    TransformerConfig t;
    t.vocab_size = c.at("vocab_size").as_int();
    t.dim = c.at("hidden_size").as_int();
    t.layers = c.at("num_hidden_layers").as_int();
    t.heads = c.at("num_attention_heads").as_int();
    t.kv_heads = c.get_int("num_key_value_heads", t.heads);
    t.hidden = c.at("intermediate_size").as_int();
    t.max_len = c.at("max_position_embeddings").as_int();
    t.norm_eps = c.get_double("rms_norm_eps", 1e-6);
    t.rope_base = c.get_double("rope_theta", 10000.0);
    t.rms_norm = t.swiglu = t.rotary = true;
    t.bias = false;
    t.tie_embeddings = c.get_bool("tie_word_embeddings", false);
    require(text_or(c, "hidden_act", "silu") == "silu", "hidden_act");
    const json::Value* scaling = c.find("rope_scaling");
    require(!scaling || scaling->kind == json::Value::Null, "rope_scaling");
    require(!c.get_bool("attention_bias", false) && !c.get_bool("mlp_bias", false), "biases");
    require(c.get_int("head_dim", t.dim / t.heads) == t.dim / t.heads, "head_dim");
    auto m = std::make_shared<TransformerLM>(t);
    // A tied matrix may be stored under either of its two names.
    const bool only_head = t.tie_embeddings && !f.contains("model.embed_tokens.weight");
    assign(m->token_embedding, f.tensor(only_head ? "lm_head.weight" : "model.embed_tokens.weight"), "embed_tokens");
    for (int64_t i = 0; i < t.layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        auto& b = *m->blocks[size_t(i)];
        for (auto& [l, n] : std::vector<std::pair<std::shared_ptr<Linear>, std::string>>{
                 {b.attn->wq, "self_attn.q_proj"}, {b.attn->wk, "self_attn.k_proj"}, {b.attn->wv, "self_attn.v_proj"},
                 {b.attn->wo, "self_attn.o_proj"}, {b.mlp->gate, "mlp.gate_proj"}, {b.mlp->up, "mlp.up_proj"}, {b.mlp->down, "mlp.down_proj"}})
            assign(l->weight, f.tensor(p + n + ".weight"), p + n);
        assign(std::dynamic_pointer_cast<RMSNorm>(b.norm1)->weight, f.tensor(p + "input_layernorm.weight"), p + "input_layernorm");
        assign(std::dynamic_pointer_cast<RMSNorm>(b.norm2)->weight, f.tensor(p + "post_attention_layernorm.weight"),
               p + "post_attention_layernorm");
    }
    assign(std::dynamic_pointer_cast<RMSNorm>(m->norm)->weight, f.tensor("model.norm.weight"), "norm");
    if (m->head) assign(m->head->weight, f.tensor("lm_head.weight"), "lm_head");
    return m;
}

}  // namespace

std::shared_ptr<TransformerLM> load_pretrained(const std::string& dir) {
    const std::filesystem::path d(dir);
    const json::Value c = json::parse_file((d / "config.json").string());
    const SafeTensors f((d / "model.safetensors").string());
    const std::string type = c.at("model_type").as_string();
    init::SkipInit no_init;  // every parameter is about to be overwritten
    if (type == "gpt2") return load_gpt2(c, f);
    if (type == "llama") return load_llama(c, f);
    TT_CHECK(false, "load_pretrained: unsupported model_type '", type, "'");
    return nullptr;
}

}  // namespace tt::nn
