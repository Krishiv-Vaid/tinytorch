#pragma once
// Execution order of a computation graph under a memory objective.
//
// Model. Running op v allocates its output buffers while every live buffer,
// including v's inputs, is still held; afterwards each buffer whose readers have
// all run is freed (graph outputs never are). For an order v1..vn,
//     peak = max_i  live(v1..v(i-1)) + alloc(vi).
// Finding the best order is NP-hard in general (it contains one-shot pebbling),
// but `min_peak_order` solves graphs of practical size exactly, or returns a
// certified lower bound when it runs out of budget. See docs/scheduling.md.

#include <cstdint>
#include <string>
#include <vector>

namespace tt {

struct ScheduleOp {
    std::string name;
    std::vector<int> preds;   // ops that must run first
    std::vector<int> reads;   // buffers
    std::vector<int> writes;  // buffers allocated by this op
};

struct ScheduleProblem {
    std::vector<ScheduleOp> ops;       // listed in a valid order (the program order)
    std::vector<int64_t> buffer_bytes;
    std::vector<char> keep;            // buffer survives the graph (an output)
};

// Peak of `order`; throws if it is not a valid order of all ops.
int64_t schedule_peak(const ScheduleProblem& p, const std::vector<int>& order);
std::vector<int> program_order(const ScheduleProblem& p);
// Always runs the ready op that leaves the least memory live, preferring small
// allocations on ties.
std::vector<int> greedy_order(const ScheduleProblem& p);
// Keeps the `width` best partial schedules per step.
std::vector<int> beam_order(const ScheduleProblem& p, int width = 64);

struct ExactOptions {
    int64_t max_states = 2'000'000;
    bool dominance = true;  // take provably safe moves without branching
    bool bounds = true;     // prune with the per-op lower bound and a heuristic incumbent
};
struct ExactResult {
    std::vector<int> order;    // best order known
    int64_t peak = 0;          // its peak
    int64_t lower_bound = 0;   // no order can do better than this
    bool optimal = false;      // peak == lower_bound
    int64_t states = 0;        // search states expanded
};
ExactResult min_peak_order(const ScheduleProblem& p, const ExactOptions& opt = {});

}  // namespace tt
