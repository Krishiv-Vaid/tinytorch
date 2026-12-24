#pragma once
// Ahead-of-time compilation of tensor functions.
//
//   auto step = compile<float>([&](const std::vector<Tensor>& in) { ... return outs; }, {x, w});
//   std::vector<Tensor> outs = step({x, w});
//
// compile() runs the function once on example inputs, records every op it executes
// (including those of backward passes and tangents, so whole training steps can be
// compiled), optimises the graph and plans all intermediate memory into one arena.
//
// The function is specialised to what it did on the example inputs:
//   * shapes are fixed; calling with others throws;
//   * tensors it captured are constants. Modifying one afterwards makes the next
//     call throw: pass whatever changes (such as parameters) as inputs;
//   * control flow and values read with item() or data() are frozen. A second run
//     on perturbed inputs checks for this at compile time (`verify`).

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "tinytorch/schedule.h"
#include "tinytorch/tensor.h"

namespace tt {

enum class ScheduleKind {
    Program,  // as written
    Greedy,   // least memory after each op
    MinPeak,  // exact search with a budget, falling back to the best order found
};

struct CompileOptions {
    bool fold = true;      // evaluate ops whose inputs are all constants
    bool cse = true;       // merge identical ops
    bool simplify = true;  // x + 0, x * 1, double negation, no-op views, ...
    bool fuse = true;      // evaluate groups of elementwise ops block by block
    bool plan_memory = true;
    ScheduleKind schedule = ScheduleKind::Program;
    int64_t schedule_states = 20'000;  // budget for MinPeak
    // An explicit order instead, as indices into memory_problem().ops of the same
    // function compiled with ScheduleKind::Program.
    std::vector<int> order = {};
    bool verify = true;
};

struct CompileStats {
    int captured_ops = 0;  // recorded while tracing
    int live_ops = 0;      // of those, needed for the outputs
    int folded = 0, merged = 0, simplified = 0;
    int fused_ops = 0, fused_groups = 0;
    int instructions = 0;             // executed per call
    int64_t total_bytes = 0;          // sum of all intermediate buffers
    int64_t live_peak_bytes = 0;      // most bytes live at once under the chosen order
    int64_t arena_bytes = 0;          // arena after offset assignment (outputs excluded)
    int in_place = 0;                 // buffers that take over a dying input
    bool schedule_optimal = false;    // proven, for MinPeak
};

template <class T>
using MultiFn = std::function<std::vector<TensorT<T>>(const std::vector<TensorT<T>>&)>;

struct ProfileEntry {
    std::string name;          // op, with its expression if fused
    Shape shape;               // of the first output
    double microseconds = 0;   // median over the repeats
    int64_t live_bytes = 0;    // intermediate memory in use while it runs (model of schedule.h)
};
// A trace for chrome://tracing or ui.perfetto.dev: ops laid end to end, and a
// counter track with the live memory.
std::string chrome_trace(const std::vector<ProfileEntry>& profile);

template <class T>
class Compiled {
public:
    struct Program;
    Compiled() = default;
    explicit Compiled(std::shared_ptr<Program> p) : p_(std::move(p)) {}
    // Outputs are fresh tensors without history. Calls from several threads are serialised.
    std::vector<TensorT<T>> operator()(const std::vector<TensorT<T>>& inputs) const;
    const CompileStats& stats() const;
    std::string ir() const;   // one line per instruction
    std::string dot() const;  // Graphviz
    // Runs the program `repeats` times and times every instruction.
    std::vector<ProfileEntry> profile(const std::vector<TensorT<T>>& inputs, int repeats = 5) const;
    // The program as a scheduling problem over its real buffers.
    const ScheduleProblem& memory_problem() const;

private:
    std::shared_ptr<Program> p_;
};

template <class T>
Compiled<T> compile(const MultiFn<T>& f, const std::vector<TensorT<T>>& example, const CompileOptions& opt = {});

}  // namespace tt
