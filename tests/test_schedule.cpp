// Peak-memory scheduling: the exact search against brute force, its lower bounds,
// and the safe-chain rule against the search without it.
#include <algorithm>
#include <functional>

#include "helpers.h"

namespace {

ScheduleProblem random_problem(std::mt19937_64& rng, int n, double density) {
    ScheduleProblem p;
    std::uniform_real_distribution<double> u(0, 1);
    for (int v = 0; v < n; ++v) {
        ScheduleOp op;
        op.name = "op" + std::to_string(v);
        for (int b = 0; b < int(p.buffer_bytes.size()); ++b)
            if (u(rng) < density) op.reads.push_back(b);
        if (v > 0 && u(rng) < 0.2) op.preds.push_back(int(rng() % uint64_t(v)));
        for (int k = int(rng() % 8 == 0) + int(rng() % 8 != 1); k > 0; --k) {  // 0, 1 or 2 results
            op.writes.push_back(int(p.buffer_bytes.size()));
            p.buffer_bytes.push_back(int64_t(rng() % 10));
            p.keep.push_back(u(rng) < 0.1);
        }
        p.ops.push_back(op);
    }
    return p;
}

int64_t brute_force(const ScheduleProblem& p) {
    const int n = int(p.ops.size());
    std::vector<int> writer(p.buffer_bytes.size());
    for (int v = 0; v < n; ++v)
        for (int b : p.ops[size_t(v)].writes) writer[size_t(b)] = v;
    int64_t best = INT64_MAX;
    std::vector<int> order;
    std::vector<char> done(size_t(n), 0);
    std::function<void()> go = [&] {
        if (int(order.size()) == n) {
            best = std::min(best, schedule_peak(p, order));
            return;
        }
        for (int v = 0; v < n; ++v) {
            if (done[size_t(v)]) continue;
            bool ok = true;
            for (int u : p.ops[size_t(v)].preds) ok = ok && done[size_t(u)];
            for (int b : p.ops[size_t(v)].reads) ok = ok && done[size_t(writer[size_t(b)])];
            if (!ok) continue;
            done[size_t(v)] = 1;
            order.push_back(v);
            go();
            order.pop_back();
            done[size_t(v)] = 0;
        }
    };
    go();
    return best;
}

}  // namespace

TEST_CASE("schedule: hand-checked example") {
    // a(10) -> b(1); c(10) -> d(1); e reads b and d. Interleaving a and c costs 20,
    // finishing one branch first costs 12.
    ScheduleProblem p;
    p.ops = {{"a", {}, {}, {0}}, {"c", {}, {}, {1}}, {"b", {}, {0}, {2}}, {"d", {}, {1}, {3}}, {"e", {}, {2, 3}, {4}}};
    p.buffer_bytes = {10, 10, 1, 1, 1};
    p.keep = {0, 0, 0, 0, 1};
    CHECK(schedule_peak(p, program_order(p)) == 21);
    const ExactResult r = min_peak_order(p);
    CHECK(r.optimal);
    CHECK(r.peak == 12);
    CHECK(schedule_peak(p, r.order) == 12);
    CHECK_THROWS_AS(schedule_peak(p, {2, 0, 1, 3, 4}), Error);  // b before a
    CHECK_THROWS_AS(schedule_peak(p, {0, 0, 1, 3, 4}), Error);
}

TEST_CASE("schedule: exact search equals brute force with every combination of prunings") {
    std::mt19937_64 rng(3);
    for (int trial = 0; trial < 400; ++trial) {
        CAPTURE(trial);
        const ScheduleProblem p = random_problem(rng, 2 + int(rng() % 7), 0.1 + 0.4 * double(trial % 5) / 4);
        const int64_t want = brute_force(p);
        for (int mode = 0; mode < 4; ++mode) {
            const ExactResult r = min_peak_order(p, {.dominance = (mode & 1) != 0, .bounds = (mode & 2) != 0});
            CHECK(r.optimal);
            CHECK(r.peak == want);
            CHECK(r.lower_bound == want);
            CHECK(schedule_peak(p, r.order) == want);
        }
        for (const auto& o : {greedy_order(p), beam_order(p, 4), program_order(p)}) CHECK(schedule_peak(p, o) >= want);
        const ExactResult cut = min_peak_order(p, {.max_states = 1});
        CHECK(cut.lower_bound <= want);
        CHECK(cut.peak >= want);
        CHECK(schedule_peak(p, cut.order) == cut.peak);
    }
}

TEST_CASE("schedule: larger graphs, with and without the safe-chain rule") {
    std::mt19937_64 rng(4);
    int64_t with = 0, without = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const ScheduleProblem p = random_problem(rng, 18, 0.12);
        const ExactResult a = min_peak_order(p), b = min_peak_order(p, {.dominance = false});
        REQUIRE(a.optimal);
        REQUIRE(b.optimal);
        CHECK(a.peak == b.peak);
        with += a.states;
        without += b.states;
    }
    CHECK(with <= without);
}
