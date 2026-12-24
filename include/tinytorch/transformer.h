#pragma once
// Decoder-only transformers: training, KV-cached generation and loading of
// GPT-2 and Llama checkpoints in the Hugging Face layout.

#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "tinytorch/nn.h"

namespace tt::nn {

class RMSNorm : public Module {
public:
    explicit RMSNorm(int64_t dim, float eps = 1e-6f);
    Tensor forward(const Tensor& x) override { return rms_norm(x, weight, eps_); }
    std::string name() const override;
    Tensor weight;

private:
    int64_t dim_;
    float eps_;
};

struct TransformerConfig {
    int64_t vocab_size = 256, dim = 128, layers = 4, heads = 4;
    int64_t kv_heads = 0;    // 0: same as heads; fewer = grouped-query attention
    int64_t hidden = 0;      // MLP width; 0: 4 * dim
    int64_t max_len = 256;   // positions the model may be run on
    bool rms_norm = false;   // RMSNorm instead of LayerNorm
    bool swiglu = false;     // gated SiLU MLP instead of GELU
    bool rotary = false;     // RoPE instead of learned positions
    bool bias = true;        // biases in the linear layers
    bool tie_embeddings = true;
    double norm_eps = 1e-5, rope_base = 10000.0;
    float dropout = 0.0f;
    bool checkpoint = false;  // recompute each block in backward instead of storing it
};

// Keys and values of the tokens processed so far, per layer: [B, kv_heads, capacity, head_dim].
struct KVCache {
    std::vector<Tensor> k, v;
    int64_t length = 0, capacity = 0;
    int64_t bytes() const;
};

class SelfAttention : public Module {
public:
    explicit SelfAttention(const TransformerConfig& c);
    Tensor forward(const Tensor& x) override { return forward(x, nullptr, 0, {}); }
    // x [B, T, dim]. With a cache, x holds the tokens after cache->length.
    Tensor forward(const Tensor& x, KVCache* cache, size_t layer, const Tensor& key_mask);
    std::string name() const override;
    std::shared_ptr<Linear> wq, wk, wv, wo;

private:
    int64_t H_, Hk_, D_;
    bool rotary_;
    double base_;
};

class MLP : public Module {
public:
    explicit MLP(const TransformerConfig& c);
    Tensor forward(const Tensor& x) override;
    std::string name() const override { return gate ? "MLP(SwiGLU)" : "MLP(GELU)"; }
    std::shared_ptr<Linear> up, gate, down;  // gate only for SwiGLU
};

class TransformerBlock : public Module {
public:
    explicit TransformerBlock(const TransformerConfig& c);
    Tensor forward(const Tensor& x) override { return forward(x, nullptr, 0, {}); }
    Tensor forward(const Tensor& x, KVCache* cache, size_t layer, const Tensor& key_mask);
    std::string name() const override { return "TransformerBlock"; }
    ModulePtr norm1, norm2;
    std::shared_ptr<SelfAttention> attn;
    std::shared_ptr<MLP> mlp;

private:
    float dropout_;
};

class TransformerLM : public Module {
public:
    explicit TransformerLM(const TransformerConfig& c);

    // tokens: B rows of equal length, concatenated. Returns logits [B, T, vocab].
    Tensor forward(const std::vector<int64_t>& tokens, int64_t batch);
    Tensor forward(const Tensor& tokens) override;  // [B, T], ids stored as floats
    // Mean next-token cross-entropy; targets has one id per token.
    Tensor loss(const std::vector<int64_t>& tokens, const std::vector<int64_t>& targets, int64_t batch);

    KVCache make_cache(int64_t batch, int64_t capacity) const;
    // Appends tokens to the cache and returns the logits of the last position,
    // [B, vocab]. For prompts of different lengths, pad on the left and pass
    // the pad counts: padded positions are hidden and real ones numbered from 0.
    Tensor step(const std::vector<int64_t>& tokens, int64_t batch, KVCache& cache, const std::vector<int64_t>& left_pad = {});
    // The same, returning the logits after every token given: [B, T, vocab].
    Tensor step_all(const std::vector<int64_t>& tokens, int64_t batch, KVCache& cache);

    // Int8 weights for every linear layer and the output head (inference only;
    // embeddings and norms stay float).
    void quantize_int8();
    const TransformerConfig& config() const { return cfg_; }
    std::string name() const override;
    Tensor token_embedding, position_embedding;  // position_embedding only if !rotary
    std::vector<std::shared_ptr<TransformerBlock>> blocks;
    ModulePtr norm;
    std::shared_ptr<Linear> head;  // null when tied to token_embedding
    std::shared_ptr<const Int8Weight> tied_head_q;

private:
    Tensor run(const std::vector<int64_t>& tokens, int64_t batch, KVCache* cache, const std::vector<int64_t>& left_pad, bool last_only);
    TransformerConfig cfg_;
};

// Reads config.json and model.safetensors from `dir` (model_type gpt2 or llama).
// Rejects configurations it would not compute correctly, such as scaled RoPE.
std::shared_ptr<TransformerLM> load_pretrained(const std::string& dir);

// ---------------------------------------------------------------- generation

struct SamplingOptions {
    int64_t max_new_tokens = 64;
    double temperature = 0.0;         // 0: greedy
    int64_t top_k = 0;                // 0: off
    double top_p = 1.0;               // nucleus sampling: smallest set with this much probability
    double repetition_penalty = 1.0;  // > 1 discourages tokens already in the sequence (CTRL rule)
    uint64_t seed = 0;
    std::vector<int64_t> stop;        // ends a sequence; not included in the output
};

// Picks the next token from one row of logits.
int64_t sample_token(const float* logits, int64_t vocab, const std::vector<int64_t>& history, const SamplingOptions& opt,
                     std::mt19937_64& rng);

// Continues each prompt (lengths may differ). on_token(row, id) streams tokens
// as they are chosen; returning false ends that row. Returns only new tokens.
std::vector<std::vector<int64_t>> generate(TransformerLM& model, const std::vector<std::vector<int64_t>>& prompts,
                                           const SamplingOptions& opt = {},
                                           const std::function<bool(size_t, int64_t)>& on_token = {});

}  // namespace tt::nn
