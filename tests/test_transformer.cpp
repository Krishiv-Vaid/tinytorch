#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

#include "../src/json.h"
#include "helpers.h"

namespace {
nn::TransformerConfig tiny(bool llama) {
    nn::TransformerConfig c{.vocab_size = 50, .dim = 24, .layers = 2, .heads = 4, .max_len = 32};
    if (llama) c.kv_heads = 2, c.hidden = 40, c.rms_norm = c.swiglu = c.rotary = true, c.bias = false, c.tie_embeddings = false;
    return c;
}
std::vector<int64_t> ids(int64_t n, int64_t v, int64_t seed) {
    std::vector<int64_t> r;
    for (int64_t i = 0; i < n; ++i) r.push_back((i * i * 7 + seed * 13 + i) % v);
    return r;
}
std::filesystem::path temp_dir(const char* n) {
    auto d = std::filesystem::temp_directory_path() / n;
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d;
}
}  // namespace

TEST_CASE("transformer: cached steps reproduce the full forward pass") {
    for (bool llama : {false, true}) {
        CAPTURE(llama);
        manual_seed(1);
        nn::TransformerLM m(tiny(llama));
        const auto t = ids(2 * 12, 50, 3);
        NoGradGuard ng;
        const Tensor full = m.forward(t, 2);
        auto cache = m.make_cache(2, 12);
        // Prefill 5 tokens, then 1, 1, 3, 2 at a time.
        int64_t at = 0;
        for (int64_t n : {5, 1, 1, 3, 2}) {
            std::vector<int64_t> part;
            for (int64_t b = 0; b < 2; ++b) part.insert(part.end(), t.begin() + b * 12 + at, t.begin() + b * 12 + at + n);
            const Tensor l = m.step(part, 2, cache);
            at += n;
            CHECK(max_abs_diff(l, full.select(1, at - 1).contiguous()) < 1e-5f);
        }
        CHECK_THROWS_AS(m.step({1, 1}, 2, cache), Error);  // full
    }
}

TEST_CASE("transformer: later tokens cannot influence earlier logits") {
    manual_seed(2);
    nn::TransformerLM m(tiny(true));
    NoGradGuard ng;
    auto t = ids(10, 50, 1);
    const Tensor a = m.forward(t, 1).narrow(1, 0, 7).clone();
    t[7] = 49, t[9] = 0;
    CHECK(max_abs_diff(a, m.forward(t, 1).narrow(1, 0, 7).contiguous()) == 0.0f);
}

TEST_CASE("transformer: checkpointing changes memory, not gradients") {
    auto run = [](bool ckpt) {
        manual_seed(3);
        auto c = tiny(true);
        c.checkpoint = ckpt;
        c.dropout = 0.1f;
        nn::TransformerLM m(c);
        m.loss(ids(20, 50, 1), ids(20, 50, 2), 2).backward();
        std::vector<Tensor> g;
        for (auto& p : m.parameters()) g.push_back(p.grad());
        return g;
    };
    const auto a = run(false), b = run(true);
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) CHECK(max_abs_diff(a[i], b[i]) == 0.0f);
}

TEST_CASE("transformer: overfits a short sequence and generates it back") {
    manual_seed(4);
    nn::TransformerLM m(tiny(false));
    const auto seq = ids(17, 50, 5);
    const std::vector<int64_t> x(seq.begin(), seq.end() - 1), y(seq.begin() + 1, seq.end());
    optim::AdamW opt(m.parameters(), {.lr = 3e-3, .weight_decay = 0.0});
    float loss = 0;
    for (int i = 0; i < 150; ++i) {
        opt.zero_grad();
        const Tensor l = m.loss(x, y, 1);
        l.backward();
        opt.step();
        loss = l.item();
    }
    CHECK(loss < 0.05f);
    const auto out = nn::generate(m, {{seq[0], seq[1], seq[2]}}, {.max_new_tokens = 14});
    CHECK(out[0] == std::vector<int64_t>(seq.begin() + 3, seq.end()));
}

TEST_CASE("generate: batching prompts of different lengths changes nothing") {
    for (bool llama : {false, true}) {
        CAPTURE(llama);
        manual_seed(5);
        nn::TransformerLM m(tiny(llama));
        const std::vector<std::vector<int64_t>> prompts = {ids(3, 50, 1), ids(9, 50, 2), ids(1, 50, 3)};
        const nn::SamplingOptions opt{.max_new_tokens = 8};
        const auto together = nn::generate(m, prompts, opt);
        for (size_t i = 0; i < prompts.size(); ++i) CHECK(together[i] == nn::generate(m, {prompts[i]}, opt)[0]);
    }
}

TEST_CASE("generate: streaming, stop tokens and the context limit") {
    manual_seed(6);
    nn::TransformerLM m(tiny(false));
    const auto p = ids(4, 50, 1);
    const auto all = nn::generate(m, {p}, {.max_new_tokens = 1000})[0];
    CHECK(all.size() == size_t(32 - 4 + 1));
    std::vector<int64_t> seen;
    nn::generate(m, {p}, {.max_new_tokens = 10}, [&](size_t, int64_t t) { seen.push_back(t); return seen.size() < 3; });
    CHECK(seen == std::vector<int64_t>(all.begin(), all.begin() + 3));
    const auto stopped = nn::generate(m, {p}, {.max_new_tokens = 20, .stop = {all[2]}})[0];
    CHECK(stopped == std::vector<int64_t>(all.begin(), std::find(all.begin(), all.end(), all[2])));
}

TEST_CASE("sample_token: distribution, top-k, top-p and repetition penalty") {
    const std::vector<float> l = {std::log(0.5f), std::log(0.3f), std::log(0.15f), std::log(0.05f)};
    std::mt19937_64 rng(1);
    auto freq = [&](nn::SamplingOptions o) {
        std::vector<double> f(4, 0.0);
        for (int i = 0; i < 40000; ++i) f[size_t(nn::sample_token(l.data(), 4, {}, o, rng))] += 1.0 / 40000;
        return f;
    };
    auto f = freq({.temperature = 1.0});
    CHECK(f[0] == doctest::Approx(0.5).epsilon(0.03));
    CHECK(f[3] == doctest::Approx(0.05).epsilon(0.1));
    f = freq({.temperature = 1.0, .top_k = 2});
    CHECK(f[0] == doctest::Approx(0.625).epsilon(0.03));
    CHECK(f[2] + f[3] == 0.0);
    f = freq({.temperature = 1.0, .top_p = 0.79});  // 0.5 + 0.3 covers it
    CHECK(f[2] + f[3] == 0.0);
    f = freq({.temperature = 0.5});  // proportional to p^2
    CHECK(f[0] == doctest::Approx(0.25 / 0.365).epsilon(0.03));
    CHECK(nn::sample_token(l.data(), 4, {0}, {.repetition_penalty = 3.0}, rng) == 1);
    CHECK_THROWS_AS(nn::sample_token(l.data(), 4, {}, {.temperature = -1.0}, rng), Error);
}

TEST_CASE("tokenizer: round trip, merges, special tokens, persistence") {
    const std::string text = "the cat sat on the mat. the cat's hat, the bat's 1234 hats!\n\n  the  end\t";
    const Tokenizer t = Tokenizer::train(text, 300, {"<|end|>"});
    CHECK(t.vocab_size() <= 300);
    CHECK(t.decode(t.encode(text)) == text);
    CHECK(t.encode(" the").size() == 1);
    std::string bytes;
    for (int i = 0; i < 256; ++i) bytes += char(i);
    for (const std::string& s : {std::string(), bytes, std::string("h\xc3\xa9llo \xe4\xb8\x96\xe7\x95\x8c \xf0\x9f\x99\x82 \xff\xc3")})
        CHECK(t.decode(t.encode(s)) == s);
    const int64_t end = t.special_id("<|end|>");
    CHECK(t.encode("a<|end|>b", true)[1] == end);
    for (int64_t id : t.encode("a<|end|>b")) CHECK(id != end);
    const auto dir = temp_dir("tt_tok");
    t.save(dir.string());
    const Tokenizer u = Tokenizer::load(dir.string());
    CHECK(u.encode(text + "<|end|>", true) == t.encode(text + "<|end|>", true));
    CHECK(u.vocab_size() == t.vocab_size());
    // One 200k-character word must not take quadratic time.
    CHECK(t.decode(t.encode(std::string(200000, 'h'))).size() == 200000);
    std::filesystem::remove_all(dir);
}

TEST_CASE("tokenizer: GPT-2 splitting rules") {
    auto split = [](std::string_view s, bool digits = false) {
        std::vector<std::string> r;
        for (auto p : detail::gpt2_split(s, digits)) r.emplace_back(p);
        return r;
    };
    using V = std::vector<std::string>;
    CHECK(split("I'll don't") == V{"I", "'ll", " don", "'t"});
    CHECK(split("a  b") == V{"a", " ", " b"});
    CHECK(split("a\n\nb ") == V{"a", "\n", "\n", "b", " "});
    CHECK(split("x=12, ok!?") == V{"x", "=", "12", ",", " ok", "!?"});
    CHECK(split("a 12", true) == V{"a", " ", "1", "2"});
}

TEST_CASE("dtype: every half value converts exactly and float rounds to nearest even") {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = half_to_float(uint16_t(h));
        const uint16_t back = float_to_half(f);
        bad += std::isnan(f) ? !std::isnan(half_to_float(back)) : back != h;
        const float b = bf16_to_float(uint16_t(h));
        bad += std::isnan(b) ? !std::isnan(bf16_to_float(float_to_bf16(b))) : float_to_bf16(b) != h;
    }
    CHECK(bad == 0);
    CHECK(float_to_half(1.0f + 1.0f / 2048) == float_to_half(1.0f));                    // tie to even
    CHECK(float_to_half(1.0f + 3.0f / 2048) == float_to_half(1.0f) + 2);                // tie to even, up
    CHECK(half_to_float(float_to_half(65519.0f)) == 65504.0f);
    CHECK(std::isinf(half_to_float(float_to_half(65520.0f))));
    CHECK(float_to_half(std::ldexp(1.0f, -25)) == 0);                                   // tie to even
    CHECK(float_to_half(std::ldexp(1.5f, -25)) == 1);
}

TEST_CASE("safetensors: round trip and rejection of malformed files") {
    const auto dir = temp_dir("tt_st");
    const std::string path = (dir / "a.safetensors").string();
    manual_seed(1);
    const Tensor a = Tensor::randn({3, 4}), b = Tensor::randn({5});
    save_safetensors(path, {{"a", a.t()}, {"weird \"name\"\n", b}, {"empty", Tensor::zeros({0, 2})}}, {{"step", "7"}});
    {
        const SafeTensors f(path);
        CHECK(max_abs_diff(f.tensor("a"), a.t()) == 0.0f);
        CHECK(max_abs_diff(f.tensor("weird \"name\"\n"), b) == 0.0f);
        CHECK(f.tensor("empty").shape() == Shape{0, 2});
        CHECK(f.metadata().at("step") == "7");
        CHECK_THROWS_AS(f.tensor("nope"), Error);
    }
    save_safetensors(path, {{"b", b}}, {}, DType::F16);
    CHECK(max_abs_diff(SafeTensors(path).tensor("b"), b) < 2e-3f);

    auto write = [&](const std::string& header, size_t body) {
        std::ofstream o(path, std::ios::binary);
        const uint64_t n = header.size();
        o.write(reinterpret_cast<const char*>(&n), 8);
        o << header << std::string(body, 'x');
    };
    auto rejects = [&](const std::string& h, size_t body) {
        write(h, body);
        CAPTURE(h);
        CHECK_THROWS_AS(SafeTensors{path}, Error);
    };
    write(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", 8);
    CHECK_NOTHROW(SafeTensors{path});
    rejects(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", 7);    // past the end
    rejects(R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", 9);    // trailing bytes
    rejects(R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", 8);    // wrong size
    rejects(R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", 0);  // overflow
    rejects(R"({"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}})", 8);
    rejects(R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}})", 6);
    rejects(R"({"a":{"dtype":"Q9","shape":[1],"data_offsets":[0,4]}})", 4);
    rejects(R"({"a":)", 0);
    rejects("[]", 0);
    std::ofstream(path, std::ios::binary) << "abc";
    CHECK_THROWS_AS(SafeTensors{path}, Error);
    std::ofstream(path, std::ios::binary) << std::string(16, char(0xff));
    CHECK_THROWS_AS(SafeTensors{path}, Error);
    std::filesystem::remove_all(dir);
}

TEST_CASE("json: escapes, numbers and malformed input") {
    const auto v = json::parse(R"( {"a": [1, -2.5e3, true, null], "s": "\u00e9\ud83d\ude00\n\"" } )");
    CHECK(v.at("a").array[1].as_double() == -2500.0);
    CHECK(v.at("s").as_string() == "\xc3\xa9\xf0\x9f\x98\x80\n\"");
    for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "\"\\x\"", "\"\\ud800\"", "1 2", "tru", "\"abc", "nan", "+1"}) {
        CAPTURE(bad);
        CHECK_THROWS_AS(json::parse(bad), Error);
    }
    CHECK_THROWS_AS(json::parse(std::string(100000, '[')), Error);  // no stack overflow
}

TEST_CASE("int8: per-row error bound, both product paths, model integration") {
    manual_seed(11);
    Tensor w = Tensor::randn({67, 130});
    w.select(0, 3).zero_();                    // an all-zero row
    w.select(0, 5).mul_(1000.0f);              // a large row does not hurt the others
    const Int8Weight q = Int8Weight::quantize(w);
    const Tensor d = q.dequantize();
    for (int64_t o = 0; o < 67; ++o)
        CHECK(max_abs_diff(d.select(0, o).contiguous(), w.select(0, o).contiguous()) <= q.scale[size_t(o)] * 0.5f * 1.0001f);
    CHECK(d.select(0, 3).abs().sum().item() == 0.0f);
    const Tensor bias = Tensor::randn({67});
    for (int64_t rows : {1, 3, 4, 5, 40}) {  // vector path for <= 4 rows, blocked gemm above
        const Tensor x = Tensor::randn({rows, 130});
        CHECK(max_abs_diff(linear_int8(x, q, bias), linear(x, d, bias)) < 2e-3f * 1000.0f);
        CHECK(max_abs_diff(linear_int8(x, q), linear(x, d)) < 1e-3f * 1000.0f);
    }
    CHECK_THROWS_AS(linear_int8(Tensor::ones({2, 130}, true), q), Error);
    nn::TransformerLM m(tiny(true));
    NoGradGuard ng;
    const auto t = ids(10, 50, 2);
    const Tensor ref = m.forward(t, 1);
    m.quantize_int8();
    const Tensor got = m.forward(t, 1);
    CHECK(max_abs_diff(got, ref) < 0.05f * ref.abs().max().item());
    CHECK(max_abs_diff(got, ref) > 0.0f);  // the int8 path really ran
}

TEST_CASE("model directories: damaged files are rejected or load, and never crash") {
    // Random edits of every file a model is loaded from. The only acceptable
    // outcomes are a normal load and tt::Error; the sanitizer builds watch the rest.
    manual_seed(2);
    const auto dir = temp_dir("tt_fuzz");
    const int64_t V = 280, D = 8;
    std::vector<std::pair<std::string, Tensor>> w{{"model.embed_tokens.weight", Tensor::randn({V, D})}, {"model.norm.weight", Tensor::ones({D})}};
    const std::string p = "model.layers.0.";
    for (const char* n : {"self_attn.q_proj", "self_attn.o_proj"}) w.emplace_back(p + n + ".weight", Tensor::randn({D, D}));
    for (const char* n : {"self_attn.k_proj", "self_attn.v_proj"}) w.emplace_back(p + n + ".weight", Tensor::randn({D / 2, D}));
    for (const char* n : {"mlp.gate_proj", "mlp.up_proj"}) w.emplace_back(p + n + ".weight", Tensor::randn({12, D}));
    w.emplace_back(p + "mlp.down_proj.weight", Tensor::randn({D, 12}));
    for (const char* n : {"input_layernorm", "post_attention_layernorm"}) w.emplace_back(p + n + ".weight", Tensor::ones({D}));
    save_safetensors((dir / "model.safetensors").string(), w);
    std::ofstream(dir / "config.json") << R"({"model_type":"llama","vocab_size":280,"hidden_size":8,"num_hidden_layers":1,"num_attention_heads":2,)"
                                          R"("num_key_value_heads":1,"intermediate_size":12,"max_position_embeddings":32,"tie_word_embeddings":true})";
    Tokenizer::train("the cat sat on the mat and the hat", V, {"<|end|>"}).save(dir.string());
    auto use = [&] {
        const Tokenizer t = Tokenizer::load(dir.string());
        const auto ids = t.encode("the cat<|end|>", true);
        t.decode(ids);
        const auto m = nn::load_pretrained(dir.string());
        NoGradGuard ng;
        m->forward({1, 2, 3}, 1);
    };
    CHECK_NOTHROW(use());
    std::mt19937_64 rng(3);
    for (const char* name : {"model.safetensors", "config.json", "vocab.json", "merges.txt"}) {
        CAPTURE(name);
        std::string good;
        {
            std::ifstream is(dir / name, std::ios::binary);
            good.assign(std::istreambuf_iterator<char>(is), {});
        }
        REQUIRE(!good.empty());
        const size_t header = std::string(name) == "model.safetensors" ? std::min<size_t>(good.size(), 1200) : good.size();
        int rejected = 0;
        for (int i = 0; i < 250; ++i) {
            std::string bad = good;
            const size_t at = rng() % header;
            if (i % 4 == 0) bad.resize(at);
            else if (i % 4 == 1) bad.erase(at, 1 + rng() % 8);
            else if (i % 4 == 2) bad[at] = char(rng());
            else bad[at] = "0123456789-[]{}\",:"[rng() % 18];
            std::ofstream(dir / name, std::ios::binary) << bad;
            try {
                use();
            } catch (const Error&) {
                ++rejected;
            }
        }
        CHECK(rejected > 25);
        std::ofstream(dir / name, std::ios::binary) << good;
    }
    CHECK_NOTHROW(use());
    std::filesystem::remove_all(dir);
}
