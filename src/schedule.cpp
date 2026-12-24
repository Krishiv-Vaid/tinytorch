#include "tinytorch/schedule.h"

#include <algorithm>
#include <numeric>
#include <queue>
#include <unordered_set>

#include "tinytorch/error.h"

namespace tt {

namespace {

// Problem data in the form the searches need.
struct Graph {
    const ScheduleProblem& p;
    int n;
    std::vector<std::vector<int>> succ;
    std::vector<int> npred, nread;
    std::vector<int64_t> alloc;  // bytes written by each op

    explicit Graph(const ScheduleProblem& q) : p(q), n(int(q.ops.size())), succ(q.ops.size()), npred(q.ops.size(), 0),
                                               nread(q.buffer_bytes.size(), 0), alloc(q.ops.size(), 0) {
        const int m = int(p.buffer_bytes.size());
        TT_CHECK(p.keep.size() == p.buffer_bytes.size(), "schedule: keep and buffer_bytes differ in length");
        std::vector<int> writer(size_t(m), -1);
        for (int v = 0; v < n; ++v)
            for (int b : p.ops[size_t(v)].writes) {
                TT_CHECK(b >= 0 && b < m && writer[size_t(b)] < 0 && p.buffer_bytes[size_t(b)] >= 0, "schedule: buffer ", b, " is invalid or written twice");
                writer[size_t(b)] = v;
                alloc[size_t(v)] += p.buffer_bytes[size_t(b)];
            }
        for (int v = 0; v < n; ++v) {
            std::vector<int> pre = p.ops[size_t(v)].preds, reads = p.ops[size_t(v)].reads;
            std::sort(reads.begin(), reads.end());
            TT_CHECK(std::adjacent_find(reads.begin(), reads.end()) == reads.end(), "schedule: op ", v, " lists a buffer twice");
            for (int b : reads) {
                TT_CHECK(b >= 0 && b < m && writer[size_t(b)] >= 0, "schedule: op ", v, " reads a buffer nothing writes");
                ++nread[size_t(b)];
                pre.push_back(writer[size_t(b)]);
            }
            std::sort(pre.begin(), pre.end());
            pre.erase(std::unique(pre.begin(), pre.end()), pre.end());
            for (int u : pre) {
                TT_CHECK(u >= 0 && u < v, "schedule: ops must be listed in a valid order");
                succ[size_t(u)].push_back(v);
            }
            npred[size_t(v)] = int(pre.size());
        }
    }
};

// A partial schedule.
struct Sim {
    const Graph* g;
    std::vector<int> pred_left, read_left, ready;
    int64_t live = 0, peak = 0;
    int done = 0;

    explicit Sim(const Graph& gr) : g(&gr), pred_left(gr.npred), read_left(gr.nread) {
        for (int v = 0; v < gr.n; ++v)
            if (pred_left[size_t(v)] == 0) ready.push_back(v);
    }
    int64_t transient(int v) const { return live + g->alloc[size_t(v)]; }
    // Change of live memory if v ran now.
    int64_t delta(int v) const {
        const ScheduleOp& o = g->p.ops[size_t(v)];
        int64_t d = g->alloc[size_t(v)];
        for (int b : o.writes)
            if (g->nread[size_t(b)] == 0 && !g->p.keep[size_t(b)]) d -= g->p.buffer_bytes[size_t(b)];
        for (int b : o.reads)
            if (read_left[size_t(b)] == 1 && !g->p.keep[size_t(b)]) d -= g->p.buffer_bytes[size_t(b)];
        return d;
    }
    void run(int v) {
        const auto it = std::find(ready.begin(), ready.end(), v);
        TT_CHECK(it != ready.end(), "schedule: op ", v, " runs before its predecessors, or twice");
        ready.erase(it);
        peak = std::max(peak, transient(v));
        live += delta(v);
        for (int b : g->p.ops[size_t(v)].reads) --read_left[size_t(b)];
        for (int s : g->succ[size_t(v)])
            if (--pred_left[size_t(s)] == 0) ready.push_back(s);
        ++done;
    }
};

// Safe chains. Let f(A) be the live memory after running the downset A. f is
// submodular: it is a modular term (bytes written by A) minus a supermodular one
// (bytes of buffers whose writer and readers all lie in A). Let C = c1..ck be a
// chain (each ci+1 depends on ci) runnable from state S with
//     (1) every transient of the chain <= K, the peak already paid for, and
//     (2) f(S+C) <= f(S), with every proper nonempty prefix D having f(S+D) > f(S).
// Then some best completion of S starts with C: take any completion s and move C
// to its front. After a prefix P of s the live memory was f(S+P) and becomes
// f(S+P+C) <= f(S+P) + f(S+C) - f(S+(C n P)) <= f(S+P), because C n P is a prefix
// of the chain. So no other op sees more memory than before, and C itself costs
// at most K.
//
// Applies such chains until none is left; appends the ops to `moves`.
void run_safe_chains(Sim& s, int64_t K, std::vector<int>& moves) {
    std::vector<int> chain;
    for (bool found = true; found;) {
        found = false;
        // Single ops first: they need no copy of the state.
        for (size_t i = 0; i < s.ready.size(); ++i) {
            const int v = s.ready[i];
            if (s.transient(v) <= K && s.delta(v) <= 0) {
                s.run(v);
                moves.push_back(v);
                found = true;
                break;
            }
        }
        if (found) continue;
        for (size_t i = 0; i < s.ready.size() && !found; ++i) {
            if (s.transient(s.ready[i]) > K) continue;
            Sim t = s;
            chain.assign(1, s.ready[i]);
            t.run(chain[0]);
            while (t.live > s.live && chain.size() < 256) {
                int next = -1;
                int64_t best = 0;
                for (int u : s.g->succ[size_t(chain.back())])
                    if (t.pred_left[size_t(u)] == 0 && t.transient(u) <= K && (next < 0 || t.delta(u) < best)) next = u, best = t.delta(u);
                if (next < 0) break;
                t.run(next);
                chain.push_back(next);
            }
            if (t.live <= s.live) {
                s = std::move(t);
                moves.insert(moves.end(), chain.begin(), chain.end());
                found = true;
            }
        }
    }
}

// max over ops v of the bytes that are live while v runs in every order: what v
// writes, plus each buffer written by an ancestor (or v's own input) that v or a
// descendant still reads, or that is kept.
int64_t static_bound(const Graph& g) {
    const size_t n = size_t(g.n), words = (n + 63) / 64;
    std::vector<uint64_t> anc(n * words, 0);  // ancestors
    for (size_t u = 0; u < n; ++u)
        for (int v : g.succ[u]) {
            for (size_t w = 0; w < words; ++w) anc[size_t(v) * words + w] |= anc[u * words + w];
            anc[size_t(v) * words + u / 64] |= uint64_t(1) << (u % 64);
        }
    auto is_anc = [&](int a, int v) { return anc[size_t(v) * words + size_t(a) / 64] >> (a % 64) & 1; };
    std::vector<std::vector<int>> readers(g.p.buffer_bytes.size());
    std::vector<int> writer(g.p.buffer_bytes.size(), -1);
    for (int v = 0; v < g.n; ++v) {
        for (int b : g.p.ops[size_t(v)].reads) readers[size_t(b)].push_back(v);
        for (int b : g.p.ops[size_t(v)].writes) writer[size_t(b)] = v;
    }
    int64_t bound = 0;
    for (int v = 0; v < g.n; ++v) {
        int64_t m = g.alloc[size_t(v)];
        for (size_t b = 0; b < writer.size(); ++b) {
            if (writer[b] < 0 || writer[b] == v || !is_anc(writer[b], v)) continue;
            bool live = g.p.keep[b];
            for (size_t i = 0; i < readers[b].size() && !live; ++i) live = readers[b][i] == v || is_anc(v, readers[b][i]);
            if (live) m += g.p.buffer_bytes[b];
        }
        bound = std::max(bound, m);
    }
    return bound;
}

std::vector<int> beam(const Graph& g, int width, int64_t floor) {
    struct Item {
        Sim sim;
        std::vector<int> order;
    };
    // Items at one level may have run different numbers of ops; advance the ones
    // that are behind so that duplicates meet.
    std::vector<Item> level{{Sim(g), {}}};
    auto finish = [&](Item& it) { run_safe_chains(it.sim, std::max(it.sim.peak, floor), it.order); };
    finish(level[0]);
    for (;;) {
        int least = g.n;
        for (auto& it : level) least = std::min(least, it.sim.done);
        if (least == g.n) break;
        std::vector<Item> next;
        for (auto& it : level) {
            if (it.sim.done > least) {
                next.push_back(std::move(it));
                continue;
            }
            for (int v : it.sim.ready) {
                Item c = it;
                c.sim.run(v);
                c.order.push_back(v);
                finish(c);
                next.push_back(std::move(c));
            }
        }
        std::sort(next.begin(), next.end(), [&](const Item& a, const Item& b) {
            const int64_t pa = std::max(a.sim.peak, floor), pb = std::max(b.sim.peak, floor);
            if (pa != pb) return pa < pb;
            if (a.sim.live != b.sim.live) return a.sim.live < b.sim.live;
            return a.sim.done > b.sim.done;
        });
        level.clear();
        std::unordered_set<std::string> seen;
        for (auto& it : next) {
            if (int(level.size()) >= width) break;
            std::string key(size_t(g.n), '0');
            for (int v : it.order) key[size_t(v)] = '1';
            if (seen.insert(std::move(key)).second) level.push_back(std::move(it));
        }
    }
    return level[0].order;
}

}  // namespace

int64_t schedule_peak(const ScheduleProblem& p, const std::vector<int>& order) {
    const Graph g(p);
    TT_CHECK(int(order.size()) == g.n, "schedule: order has ", order.size(), " ops, the graph ", g.n);
    Sim s(g);
    for (int v : order) s.run(v);
    return s.peak;
}

std::vector<int> program_order(const ScheduleProblem& p) {
    std::vector<int> o(p.ops.size());
    std::iota(o.begin(), o.end(), 0);
    return o;
}

std::vector<int> greedy_order(const ScheduleProblem& p) {
    const Graph g(p);
    Sim s(g);
    std::vector<int> order;
    while (!s.ready.empty()) {
        int best = -1;
        for (int v : s.ready) {
            if (best < 0) {
                best = v;
                continue;
            }
            const int64_t dv = s.delta(v), db = s.delta(best), av = g.alloc[size_t(v)], ab = g.alloc[size_t(best)];
            if (dv != db ? dv < db : (av != ab ? av < ab : v < best)) best = v;
        }
        s.run(best);
        order.push_back(best);
    }
    return order;
}

std::vector<int> beam_order(const ScheduleProblem& p, int width) {
    TT_CHECK(width > 0, "beam_order: width must be positive");
    const Graph g(p);
    return beam(g, width, static_bound(g));
}

ExactResult min_peak_order(const ScheduleProblem& p, const ExactOptions& opt) {
    const Graph g(p);
    ExactResult r;
    const int64_t floor = opt.bounds ? static_bound(g) : 0;
    r.order = program_order(p);
    r.peak = schedule_peak(p, r.order);
    if (opt.bounds)
        for (const auto& o : {greedy_order(p), beam(g, 8, floor)})
            if (const int64_t k = schedule_peak(p, o); k < r.peak) r.peak = k, r.order = o;
    r.lower_bound = floor;
    if (g.n == 0 || r.peak == floor) {
        r.lower_bound = r.peak;
        r.optimal = true;
        return r;
    }

    // Dijkstra over downsets with "max" in place of "+": the first time a state is
    // expanded, its key is the smallest peak of any way to reach it, so when the
    // full set comes up its key is the optimum; and whenever we stop, no schedule
    // can beat the smallest key still open.
    const size_t words = (size_t(g.n) + 63) / 64;
    struct Node {
        int64_t key;
        int parent, first, count;  // moves [first, first + count) lead here from parent
        int done;
    };
    std::vector<Node> nodes;
    std::vector<uint64_t> bits;
    std::vector<int> pool;
    struct Hash {
        const std::vector<uint64_t>* bits;
        size_t words;
        size_t operator()(int i) const {
            uint64_t h = 1469598103934665603ull;
            for (size_t w = 0; w < words; ++w) h = (h ^ (*bits)[size_t(i) * words + w]) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
            return size_t(h);
        }
    };
    struct Equal {
        const std::vector<uint64_t>* bits;
        size_t words;
        bool operator()(int a, int b) const {
            return std::equal(bits->begin() + int64_t(size_t(a) * words), bits->begin() + int64_t(size_t(a + 1) * words),
                              bits->begin() + int64_t(size_t(b) * words));
        }
    };
    std::unordered_set<int, Hash, Equal> seen(1024, Hash{&bits, words}, Equal{&bits, words});
    auto worse = [&](int a, int b) {
        const Node &x = nodes[size_t(a)], &y = nodes[size_t(b)];
        return x.key != y.key ? x.key > y.key : x.done < y.done;  // deepest first among equals
    };
    std::priority_queue<int, std::vector<int>, decltype(worse)> open(worse);

    auto add = [&](const Sim& s, int64_t key, int parent, const std::vector<int>& moves) {
        const int id = int(nodes.size());
        bits.resize((size_t(id) + 1) * words, 0);
        if (parent >= 0) std::copy_n(bits.begin() + int64_t(size_t(parent) * words), words, bits.begin() + int64_t(size_t(id) * words));
        for (int v : moves) bits[size_t(id) * words + size_t(v) / 64] |= uint64_t(1) << (v % 64);
        nodes.push_back({key, parent, int(pool.size()), int(moves.size()), s.done});
        const auto [it, fresh] = seen.insert(id);
        if (!fresh) {
            if (nodes[size_t(*it)].key <= key) {  // reached before at no greater cost
                nodes.pop_back();
                bits.resize(size_t(id) * words);
                return;
            }
            seen.erase(it);
            seen.insert(id);
        }
        pool.insert(pool.end(), moves.begin(), moves.end());
        open.push(id);
    };

    std::vector<int> moves;
    {
        Sim s(g);
        if (opt.dominance) run_safe_chains(s, floor, moves);
        add(s, std::max(floor, s.peak), -1, moves);
    }
    while (!open.empty()) {
        const int id = open.top();
        const Node nd = nodes[size_t(id)];
        if (nd.key >= r.peak && opt.bounds) break;  // the incumbent is optimal
        open.pop();
        if (const auto it = seen.find(id); it == seen.end() || *it != id) continue;  // superseded by a cheaper path
        r.lower_bound = std::max(r.lower_bound, nd.key);
        std::vector<int> path;
        for (int i = id; i >= 0; i = nodes[size_t(i)].parent) path.push_back(i);
        Sim s(g);
        std::vector<int> order;
        for (size_t i = path.size(); i-- > 0;)
            for (int j = 0; j < nodes[size_t(path[i])].count; ++j) {
                const int v = pool[size_t(nodes[size_t(path[i])].first + j)];
                s.run(v);
                order.push_back(v);
            }
        if (nd.done == g.n) {
            r.order = order;
            r.peak = s.peak;
            r.lower_bound = r.peak;
            r.optimal = true;
            return r;
        }
        if (r.states >= opt.max_states) return r;
        ++r.states;
        for (int v : s.ready) {
            const int64_t key = std::max(nd.key, s.transient(v));
            if (opt.bounds && key >= r.peak) continue;
            Sim c = s;
            c.run(v);
            moves.assign(1, v);
            if (opt.dominance) run_safe_chains(c, key, moves);
            add(c, key, id, moves);
        }
    }
    r.lower_bound = r.peak;
    r.optimal = true;
    return r;
}

}  // namespace tt
