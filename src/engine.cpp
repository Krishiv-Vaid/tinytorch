#include "tinytorch/engine.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>

#include "parallel.h"
#include "tinytorch/gemm.h"
#include "vecmath.h"

namespace tt::nn {

// ---------------------------------------------------------------- pages

PagePool::PagePool(int64_t pages, int64_t page_size, int64_t layers, int64_t heads, int64_t head_dim, bool prefix_cache)
    : page_size_(page_size), layers_(layers), heads_(heads), head_dim_(head_dim), prefix_cache_(prefix_cache) {
    TT_CHECK(pages > 0 && pages < (int64_t(1) << 31) && page_size > 0, "engine: the pool needs at least one page of at least one position");
    pages_.resize(size_t(pages));
    for (int64_t i = pages; i-- > 0;) free_.push_back(int(i));
    NoArenaGuard heap;
    data_ = Tensor::empty({pages, layers, 2, heads, page_size, head_dim});
}

std::optional<int> PagePool::acquire() {
    int p;
    if (!free_.empty()) {
        p = free_.back();
        free_.pop_back();
    } else if (!lru_.empty()) {
        p = lru_.front();
        lru_.pop_front();
        index_.erase(*pages_[size_t(p)].key);
        pages_[size_t(p)].key.reset();
        ++evictions_;
    } else {
        return {};
    }
    pages_[size_t(p)].refs = 1;
    pages_[size_t(p)].uid = next_uid_++;
    return p;
}
void PagePool::retain(int page) {
    Page& p = pages_.at(size_t(page));
    if (p.refs++ == 0) lru_.erase(p.lru);
}
void PagePool::release(int page) {
    Page& p = pages_.at(size_t(page));
    TT_CHECK(p.refs > 0, "engine: page ", page, " released more often than acquired");
    if (--p.refs > 0) return;
    if (p.key) p.lru = lru_.insert(lru_.end(), page);
    else free_.push_back(page);
}
void PagePool::index(int page, int parent, const std::vector<int64_t>& tokens) {
    if (!prefix_cache_) return;
    TT_CHECK(int64_t(tokens.size()) == page_size_, "engine: only full pages can be shared");
    Page& p = pages_.at(size_t(page));
    if (p.key) return;
    auto key = std::pair{uid_of(parent), tokens};
    // Another request may have computed the same page at the same time; then this
    // copy stays private.
    if (index_.emplace(key, page).second) p.key = std::move(key);
}
std::optional<int> PagePool::find(int parent, const std::vector<int64_t>& tokens) {
    const auto it = index_.find({uid_of(parent), tokens});
    if (it == index_.end()) return {};
    retain(it->second);
    return it->second;
}

// ---------------------------------------------------------------- engine

namespace {
int64_t key_heads(const TransformerConfig& c) { return c.kv_heads ? c.kv_heads : c.heads; }
}  // namespace

Engine::Engine(TransformerLM& model, EngineOptions opt)
    : model_(model), opt_(opt),
      pool_(opt.pages, opt.page_size, model.config().layers, key_heads(model.config()), model.config().dim / model.config().heads, opt.prefix_cache) {
    TT_CHECK(opt.max_batch_tokens > 0 && opt.max_running > 0, "engine: batch limits must be positive");
    model.eval();
}

int64_t Engine::submit(std::vector<int64_t> prompt, SamplingOptions opt) {
    TT_CHECK(!prompt.empty(), "engine: empty prompt");
    for (int64_t t : prompt) TT_CHECK(t >= 0 && t < model_.config().vocab_size, "engine: token ", t, " is outside the vocabulary");
    TT_CHECK(opt.max_new_tokens > 0, "engine: max_new_tokens must be positive");
    TT_CHECK(int64_t(prompt.size()) <= model_.config().max_len, "engine: prompt of ", prompt.size(), " tokens exceeds max_len ", model_.config().max_len);
    auto r = std::make_unique<Request>();
    r->opt = std::move(opt);
    // The last token chosen is never fed back, hence the + 1.
    r->opt.max_new_tokens = std::min(r->opt.max_new_tokens, model_.config().max_len - int64_t(prompt.size()) + 1);
    const int64_t longest = int64_t(prompt.size()) + r->opt.max_new_tokens - 1;
    TT_CHECK((longest + opt_.page_size - 1) / opt_.page_size <= opt_.pages, "engine: a request of ", longest, " positions does not fit the pool");
    r->id = next_id_++;
    r->prompt = int64_t(prompt.size());
    r->tokens = std::move(prompt);
    r->rng.seed(r->opt.seed);
    waiting_.push_back(std::move(r));
    return waiting_.back()->id;
}

void Engine::drop(Request& r) {
    // Last page first, so that eviction (oldest first) removes the ends of chains
    // before the prefixes they depend on.
    for (size_t i = r.pages.size(); i-- > 0;) pool_.release(r.pages[i]);
    r.pages.clear();
    r.done = 0;
}

void Engine::cancel(int64_t id) {
    auto match = [&](const std::unique_ptr<Request>& r) { return r->id == id; };
    if (auto it = std::find_if(running_.begin(), running_.end(), match); it != running_.end()) {
        drop(**it);
        running_.erase(it);
    } else if (auto w = std::find_if(waiting_.begin(), waiting_.end(), match); w != waiting_.end()) {
        waiting_.erase(w);
    } else {
        return;
    }
    cancelled_.push_back({id, -1, true});
}

// Pages for positions [0, upto).
bool Engine::reserve(Request& r, int64_t upto) {
    while (int64_t(r.pages.size()) * opt_.page_size < upto) {
        const auto p = pool_.acquire();
        if (!p) return false;
        r.pages.push_back(*p);
    }
    return true;
}

std::vector<Engine::Event> Engine::step() {
    std::vector<Event> events = std::move(cancelled_);
    cancelled_.clear();
    if (idle()) return events;
    std::vector<Segment> batch;
    int64_t budget = opt_.max_batch_tokens;
    auto schedule = [&](Request& r) {
        const int64_t n = std::min(budget, int64_t(r.tokens.size()) - r.done);
        batch.push_back({&r, r.done, n, opt_.max_batch_tokens - budget});
        budget -= n;
    };
    // Running requests, oldest first. If the pool is dry, the youngest one gives
    // its pages back and is recomputed later; the oldest always gets through, so
    // the engine cannot livelock.
    for (size_t i = 0; i < running_.size() && budget > 0; ++i) {
        Request& r = *running_[i];
        const int64_t upto = r.done + std::min(budget, int64_t(r.tokens.size()) - r.done);
        while (!reserve(r, upto)) {
            const bool self = i + 1 == running_.size();
            TT_CHECK(running_.size() > 1, "engine: internal error, a single request exhausted the pool");
            drop(*running_.back());
            waiting_.push_front(std::move(running_.back()));
            running_.pop_back();
            ++stats_.preemptions;
            if (self) break;
        }
        if (i < running_.size()) schedule(r);
    }
    while (!waiting_.empty() && budget > 0 && int64_t(running_.size()) < opt_.max_running) {
        Request& r = *waiting_.front();
        // Longest cached prefix, leaving at least one token whose logits we need.
        const int64_t P = opt_.page_size, before = r.done;
        while (r.done + P < int64_t(r.tokens.size())) {
            const auto p = pool_.find(r.pages.empty() ? -1 : r.pages.back(), {r.tokens.begin() + r.done, r.tokens.begin() + r.done + P});
            if (!p) break;
            r.pages.push_back(*p);
            r.done += P;
        }
        const int64_t reused = r.done - before;
        // Admitting a prompt that does not fit yet would only cause preemption.
        const int64_t need = (int64_t(r.tokens.size()) + P - 1) / P - int64_t(r.pages.size());
        if (need > pool_.available() || !reserve(r, r.done + std::min(budget, int64_t(r.tokens.size()) - r.done))) {
            drop(r);
            break;
        }
        stats_.reused_tokens += reused;
        running_.push_back(std::move(waiting_.front()));
        waiting_.pop_front();
        schedule(*running_.back());
    }
    if (batch.empty()) return events;
    stats_.peak_pages = std::max(stats_.peak_pages, pool_.referenced());

    const Tensor logits = forward(batch);  // one row per request that finished its known tokens
    ++stats_.steps;
    int64_t row = 0;
    std::set<int64_t> finished;
    for (auto& s : batch) {
        Request& r = *s.r;
        stats_.computed_tokens += s.count;
        r.done += s.count;
        for (int64_t p = s.start / opt_.page_size; (p + 1) * opt_.page_size <= r.done; ++p)
            pool_.index(r.pages[size_t(p)], p ? r.pages[size_t(p - 1)] : -1,
                        {r.tokens.begin() + p * opt_.page_size, r.tokens.begin() + (p + 1) * opt_.page_size});
        if (r.done < int64_t(r.tokens.size())) continue;
        const int64_t t = sample_token(logits.data() + row++ * logits.size(1), logits.size(1), r.tokens, r.opt, r.rng);
        const bool stop = std::find(r.opt.stop.begin(), r.opt.stop.end(), t) != r.opt.stop.end();
        if (!stop) r.tokens.push_back(t);
        const bool last = stop || int64_t(r.tokens.size()) - r.prompt >= r.opt.max_new_tokens;
        events.push_back({r.id, stop ? -1 : t, last});
        if (last) finished.insert(r.id);
    }
    std::erase_if(running_, [&](const std::unique_ptr<Request>& r) {
        if (!finished.count(r->id)) return false;
        drop(*r);
        return true;
    });
    stats_.evictions = pool_.evictions();
    return events;
}

std::map<int64_t, std::vector<int64_t>> Engine::run() {
    std::map<int64_t, std::vector<int64_t>> out;
    while (!idle() || !cancelled_.empty())
        for (auto& e : step()) {
            auto& v = out[e.request];
            if (e.token >= 0) v.push_back(e.token);
        }
    return out;
}

Tensor Engine::forward(const std::vector<Segment>& batch) {
    NoGradGuard ng;
    const TransformerConfig& c = model_.config();
    const int64_t H = c.heads, Hk = key_heads(c), D = c.dim / H, P = opt_.page_size;
    std::vector<int64_t> tokens, positions, want;
    for (auto& s : batch) {
        for (int64_t i = 0; i < s.count; ++i) {
            tokens.push_back(s.r->tokens[size_t(s.start + i)]);
            positions.push_back(s.start + i);
        }
        if (s.start + s.count == int64_t(s.r->tokens.size())) want.push_back(s.row + s.count - 1);
    }
    const int64_t N = int64_t(tokens.size());
    Tensor x = embedding(model_.token_embedding, tokens);
    if (!c.rotary) x = x + embedding(model_.position_embedding, positions);
    for (int64_t layer = 0; layer < c.layers; ++layer) {
        TransformerBlock& blk = *model_.blocks[size_t(layer)];
        const Tensor h = blk.norm1->forward(x);
        // [heads, rows, D]
        auto split = [&](const Tensor& t, int64_t heads) { return t.reshape({N, heads, D}).transpose(0, 1).contiguous(); };
        Tensor q = split(blk.attn->wq->forward(h), H), k = split(blk.attn->wk->forward(h), Hk);
        const Tensor v = split(blk.attn->wv->forward(h), Hk);
        if (c.rotary)
            for (Tensor* t : {&q, &k})
                for (auto& s : batch) {
                    Tensor part = t->narrow(1, s.row, s.count);
                    part.copy_(rotary(part, s.start, c.rope_base));
                }
        // Store the new keys and values, then attend: queries of a segment may see
        // the earlier rows of the same segment.
        for (auto& s : batch)
            for (int64_t i = 0; i < s.count; ++i) {
                const int64_t pos = s.start + i, row = s.row + i;
                const int page = s.r->pages[size_t(pos / P)];
                for (int64_t j = 0; j < Hk; ++j) {
                    std::copy_n(k.data() + (j * N + row) * D, D, pool_.keys(page, layer) + (j * P + pos % P) * D);
                    std::copy_n(v.data() + (j * N + row) * D, D, pool_.values(page, layer) + (j * P + pos % P) * D);
                }
            }
        Tensor o = Tensor::zeros({N, H, D});
        const auto& vk = vec::kernels();
        const float scale = float(1.0 / std::sqrt(double(D)));
        int64_t work = 0;  // multiply-adds per head; small steps are not worth waking threads for
        for (auto& s : batch) work += s.count * (s.start + s.count) * D;
        const int64_t grain = std::max<int64_t>(1, 32768 * int64_t(batch.size()) / std::max<int64_t>(work, 1));
        detail::parallel_for(0, int64_t(batch.size()) * H, grain, [&](int64_t u0, int64_t u1) {
            ScratchMark scratch;
            float* score = scratch.arena().allocate_array<float>(size_t(P));
            for (int64_t u = u0; u < u1; ++u) {
                const Segment& s = batch[size_t(u / H)];
                const int64_t head = u % H, kh = head / (H / Hk);
                for (int64_t i = 0; i < s.count; ++i) {
                    const float* qp = q.data() + (head * N + s.row + i) * D;
                    float* op = o.data() + ((s.row + i) * H + head) * D;
                    // Online softmax over the pages (see ops_attention.cpp).
                    float m = -std::numeric_limits<float>::infinity();
                    double l = 0;
                    const int64_t visible = s.start + i + 1;
                    for (int64_t p0 = 0; p0 < visible; p0 += P) {
                        const int64_t n = std::min(P, visible - p0);
                        const int page = s.r->pages[size_t(p0 / P)];
                        const float* kp = pool_.keys(page, layer) + kh * P * D;
                        const float* vp = pool_.values(page, layer) + kh * P * D;
                        int64_t j = 0;
                        for (; j + 4 <= n; j += 4) vk.dot4(D, qp, kp + j * D, D, score + j);
                        for (; j < n; ++j) score[j] = float(vk.dot(D, qp, kp + j * D));
                        vk.scale(n, scale, score);
                        const float mx = vk.max(n, score);
                        if (mx > m) {
                            const float f = std::exp(m - mx);
                            l *= double(f);
                            vk.scale(D, f, op);
                            m = mx;
                        }
                        l += vk.exp_shift_sum(n, score, m, score);
                        for (j = 0; j < n; ++j) vk.axpy(D, score[j], vp + j * D, op);
                    }
                    vk.scale(D, float(1.0 / l), op);
                }
            }
        });
        x = x + blk.attn->wo->forward(o.reshape({N, H * D}));
        x = x + blk.mlp->forward(blk.norm2->forward(x));
    }
    if (want.empty()) return Tensor::zeros({0, c.vocab_size});
    x = model_.norm->forward(embedding(x, want));  // rows that will be sampled
    if (model_.head) return model_.head->forward(x).contiguous();
    if (model_.tied_head_q) return linear_int8(x, *model_.tied_head_q).contiguous();
    return linear(x, model_.token_embedding).contiguous();
}

// ---------------------------------------------------------------- speculative decoding

std::vector<double> token_distribution(const float* logits, int64_t V, const std::vector<int64_t>& history, const SamplingOptions& opt) {
    TT_CHECK(V > 0 && opt.temperature >= 0 && opt.top_p > 0 && opt.top_p <= 1 && opt.top_k >= 0 && opt.repetition_penalty > 0,
             "token_distribution: invalid sampling options");
    std::vector<float> l(logits, logits + V);
    if (opt.repetition_penalty != 1.0)
        for (int64_t t : std::set<int64_t>(history.begin(), history.end()))
            if (t >= 0 && t < V) {
                float& x = l[size_t(t)];
                x = float(x > 0 ? x / opt.repetition_penalty : x * opt.repetition_penalty);
            }
    std::vector<double> p(size_t(V), 0.0);
    if (opt.temperature == 0.0) {
        p[size_t(std::max_element(l.begin(), l.end()) - l.begin())] = 1.0;
        return p;
    }
    std::vector<int64_t> idx(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), int64_t(0));
    std::sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) { return l[size_t(a)] != l[size_t(b)] ? l[size_t(a)] > l[size_t(b)] : a < b; });
    const size_t keep = opt.top_k > 0 ? size_t(std::min(opt.top_k, V)) : size_t(V);
    double total = 0;
    for (size_t i = 0; i < keep; ++i) total += p[size_t(idx[i])] = std::exp((double(l[size_t(idx[i])]) - double(l[size_t(idx[0])])) / opt.temperature);
    double kept = 0;
    size_t i = 0;
    while (i < keep && (i == 0 || kept < opt.top_p * total)) kept += p[size_t(idx[i++])];
    for (; i < keep; ++i) p[size_t(idx[i])] = 0;
    for (double& x : p) x /= kept;
    return p;
}

namespace {
int64_t draw(const std::vector<double>& p, double total, std::mt19937_64& rng) {
    double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    int64_t last = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] <= 0) continue;
        last = int64_t(i);
        if ((u -= p[i]) < 0) break;
    }
    return last;
}
}  // namespace

std::pair<bool, int64_t> speculative_accept(const std::vector<double>& p, const std::vector<double>& q, int64_t x, std::mt19937_64& rng) {
    TT_CHECK(p.size() == q.size() && x >= 0 && size_t(x) < p.size() && q[size_t(x)] > 0, "speculative_accept: the proposal must come from q");
    const double ratio = p[size_t(x)] / q[size_t(x)];
    if (ratio >= 1 || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < ratio) return {true, x};
    std::vector<double> rest(p.size());
    double total = 0;
    for (size_t i = 0; i < p.size(); ++i) total += rest[i] = std::max(0.0, p[i] - q[i]);
    // p == q up to rounding: any residual is noise, and p itself is the answer.
    return {false, total > 0 ? draw(rest, total, rng) : draw(p, 1.0, rng)};
}

std::vector<int64_t> generate_speculative(TransformerLM& target, TransformerLM& draft, const std::vector<int64_t>& prompt, int64_t k,
                                          const SamplingOptions& opt, SpeculativeStats* stats) {
    TT_CHECK(!prompt.empty() && k >= 1, "generate_speculative: need a prompt and k >= 1");
    TT_CHECK(target.config().vocab_size == draft.config().vocab_size, "generate_speculative: the models have different vocabularies");
    struct EvalMode {
        TransformerLM& m;
        bool was = m.is_training();
        explicit EvalMode(TransformerLM& model) : m(model) { m.eval(); }
        ~EvalMode() { m.train(was); }
    } et(target), ed(draft);
    const int64_t V = target.config().vocab_size, limit = std::min(target.config().max_len, draft.config().max_len);
    const int64_t n0 = int64_t(prompt.size()), most = std::min(opt.max_new_tokens, limit - n0 + 1);
    TT_CHECK(n0 <= limit, "generate_speculative: prompt exceeds max_len");
    KVCache ct = target.make_cache(1, limit), cd = draft.make_cache(1, limit);
    std::vector<int64_t> seq = prompt;
    std::mt19937_64 rng(opt.seed);
    SpeculativeStats local;
    SpeculativeStats& st = stats ? *stats : local;
    st = {};
    auto emit = [&](int64_t t) {  // false: stop
        if (std::find(opt.stop.begin(), opt.stop.end(), t) != opt.stop.end()) return false;
        seq.push_back(t);
        return int64_t(seq.size()) - n0 < most;
    };
    while (int64_t(seq.size()) - n0 < most) {
        // Both caches hold a prefix of seq. The draft reads what it is missing and proposes.
        const int64_t len = int64_t(seq.size()), room = std::min(k, std::min(limit - len, most - (len - n0) - 1));
        std::vector<int64_t> guess = seq;
        std::vector<std::vector<double>> q;
        for (int64_t i = 0; i < room; ++i) {
            const Tensor l = draft.step({guess.begin() + cd.length, guess.end()}, 1, cd);
            q.push_back(token_distribution(l.data(), V, guess, opt));
            guess.push_back(draw(q.back(), 1.0, rng));
        }
        const int64_t first = ct.length;
        const Tensor l = target.step_all({guess.begin() + first, guess.end()}, 1, ct);  // logits after each fed token
        ++st.target_calls;
        st.proposed += room;
        bool go = true;
        int64_t i = 0;
        for (; go; ++i) {
            const auto p = token_distribution(l.data() + (len - 1 + i - first) * V, V, seq, opt);
            if (i == room) {  // every guess was right: one more token for free
                go = emit(draw(p, 1.0, rng));
                break;
            }
            const auto [ok, t] = speculative_accept(p, q[size_t(i)], guess[size_t(len + i)], rng);
            st.accepted += ok;
            go = emit(t);
            if (!ok) break;
        }
        if (!go) break;
        // Forget positions computed from rejected guesses.
        const int64_t valid = int64_t(seq.size()) - 1;
        ct.length = std::min(ct.length, valid);
        cd.length = std::min(cd.length, valid);
    }
    return {seq.begin() + n0, seq.end()};
}

}  // namespace tt::nn
