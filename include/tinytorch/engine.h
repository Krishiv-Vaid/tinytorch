#pragma once
// Serving many generation requests at once.
//
// Each step() runs the model on a ragged batch: one new token for every request
// that is generating plus prompt chunks for the ones still being read, all in one
// [rows, dim] matrix without padding. Requests join and leave between steps.
//
// Keys and values live in fixed-size pages owned by a pool. A page is also one
// tile of the online-softmax attention kernel, so sequences are never gathered
// into contiguous memory. Full pages are immutable and indexed by the tokens they
// hold, so requests with a common prefix share them.

#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "tinytorch/transformer.h"

namespace tt::nn {

struct EngineOptions {
    int64_t page_size = 16;         // positions per page
    int64_t pages = 256;            // size of the pool
    int64_t max_batch_tokens = 256; // rows per step: running requests first, then prompt chunks
    int64_t max_running = 64;
    bool prefix_cache = true;
};

struct EngineStats {
    int64_t steps = 0;
    int64_t computed_tokens = 0;   // rows pushed through the model
    int64_t reused_tokens = 0;     // prompt positions found in the prefix cache
    int64_t preemptions = 0;       // requests sent back to the queue because the pool ran dry
    int64_t evictions = 0;         // cached pages dropped to make room
    int64_t peak_pages = 0;        // most pages referenced by running requests at once
};

// Reference-counted pages with a prefix index. Exposed for tests.
class PagePool {
public:
    PagePool(int64_t pages, int64_t page_size, int64_t layers, int64_t heads, int64_t head_dim, bool prefix_cache);

    // A page with reference count 1; evicts the least recently used cached page if
    // none is free. nullopt when every page is referenced.
    std::optional<int> acquire();
    void retain(int page);
    // At zero references an indexed page stays cached; any other becomes free.
    void release(int page);
    // Makes a full page findable as the continuation of `parent` (-1: start of the sequence).
    void index(int page, int parent, const std::vector<int64_t>& tokens);
    // The cached page that continues `parent` with exactly these tokens (retained), or nullopt.
    std::optional<int> find(int parent, const std::vector<int64_t>& tokens);

    int64_t available() const { return int64_t(free_.size() + lru_.size()); }
    int64_t referenced() const { return int64_t(pages_.size()) - available(); }
    int64_t page_size() const { return page_size_; }
    int64_t evictions() const { return evictions_; }
    int references(int page) const { return pages_.at(size_t(page)).refs; }
    // [heads, page_size, head_dim] block of keys or values.
    float* keys(int page, int64_t layer) { return block(page, layer, 0); }
    float* values(int page, int64_t layer) { return block(page, layer, 1); }

private:
    struct Page {
        int refs = 0;
        uint64_t uid = 0;  // names this page's current content; never reused
        std::optional<std::pair<uint64_t, std::vector<int64_t>>> key;
        std::list<int>::iterator lru;
    };
    float* block(int page, int64_t layer, int kind) {
        return data_.data() + ((page * layers_ + layer) * 2 + kind) * heads_ * page_size_ * head_dim_;
    }
    uint64_t uid_of(int page) const { return page < 0 ? 0 : pages_[size_t(page)].uid; }

    int64_t page_size_, layers_, heads_, head_dim_, evictions_ = 0;
    bool prefix_cache_;
    uint64_t next_uid_ = 1;
    std::vector<Page> pages_;
    std::vector<int> free_;
    std::list<int> lru_;  // cached pages nobody references, oldest first
    std::map<std::pair<uint64_t, std::vector<int64_t>>, int> index_;
    Tensor data_;
};

class Engine {
public:
    // The model must outlive the engine and is put into eval mode.
    explicit Engine(TransformerLM& model, EngineOptions opt = {});

    // Queues a request and returns its id. Sampling matches generate() with the
    // same options (seed is used as is). Throws if it could never fit the pool.
    int64_t submit(std::vector<int64_t> prompt, SamplingOptions opt = {});
    void cancel(int64_t id);

    struct Event {
        int64_t request;
        int64_t token;  // -1 with finished: ended without a new token (stop token or cancel)
        bool finished;
    };
    // One pass over the model; returns the tokens it produced. Empty when idle.
    std::vector<Event> step();
    bool idle() const { return waiting_.empty() && running_.empty(); }
    // Runs until idle; new tokens per request id.
    std::map<int64_t, std::vector<int64_t>> run();

    const EngineStats& stats() const { return stats_; }
    const PagePool& pool() const { return pool_; }

private:
    struct Request {
        int64_t id = 0;
        SamplingOptions opt;
        std::vector<int64_t> tokens;  // prompt and everything generated
        int64_t prompt = 0;
        int64_t done = 0;             // positions whose keys and values are stored
        std::vector<int> pages;
        std::mt19937_64 rng;
    };
    struct Segment {
        Request* r;
        int64_t start, count;  // positions [start, start + count)
        int64_t row;           // first row in the batch
    };
    bool reserve(Request& r, int64_t upto);
    void drop(Request& r);
    Tensor forward(const std::vector<Segment>& batch);

    TransformerLM& model_;
    EngineOptions opt_;
    PagePool pool_;
    EngineStats stats_;
    std::deque<std::unique_ptr<Request>> waiting_;
    std::vector<std::unique_ptr<Request>> running_;  // oldest first
    std::vector<Event> cancelled_;
    int64_t next_id_ = 0;
};

// ---------------------------------------------------------------- speculative decoding

struct SpeculativeStats {
    int64_t target_calls = 0, proposed = 0, accepted = 0;
};

// Continues one prompt with `target`, using `draft` (same vocabulary) to guess up
// to `k` tokens that the target then checks in one pass. The output follows the
// target's distribution exactly (Leviathan et al. 2023; Chen et al. 2023); at
// temperature 0 it is the greedy continuation, up to ties and rounding.
std::vector<int64_t> generate_speculative(TransformerLM& target, TransformerLM& draft, const std::vector<int64_t>& prompt, int64_t k,
                                          const SamplingOptions& opt = {}, SpeculativeStats* stats = nullptr);

// The distribution sample_token draws from, as a dense vector (one-hot at temperature 0).
std::vector<double> token_distribution(const float* logits, int64_t vocab, const std::vector<int64_t>& history, const SamplingOptions& opt);

// Given x ~ q, returns {true, x} with probability min(1, p[x] / q[x]), else {false, y}
// with y ~ max(p - q, 0) normalised. Either way the token returned is distributed as p.
std::pair<bool, int64_t> speculative_accept(const std::vector<double>& p, const std::vector<double>& q, int64_t x, std::mt19937_64& rng);

}  // namespace tt::nn
