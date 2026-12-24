// Trace -> passes -> fusion -> schedule -> memory plan -> executor.

#include "tinytorch/compile.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <unordered_map>

#include "fused.h"
#include "instantiate.h"
#include "tinytorch/ops.h"
#include "trace.h"

namespace tt {

using detail::OpCode;
using detail::OpDesc;
using detail::TraceInstr;
using detail::TraceValue;
using detail::ValueKind;

template <class T>
struct Compiled<T>::Program {
    struct Instr {
        TraceInstr<T> op;
        std::vector<int> free_after;                    // values whose last use this is
        std::vector<std::pair<int64_t, int64_t>> slots;  // per output: arena offset (-1: heap), bytes
        std::string note;
    };
    std::vector<TraceValue<T>> values;
    std::vector<Instr> code;
    std::vector<int> inputs, outputs;
    // Every tensor the function captured, including those folded away since.
    std::vector<std::pair<std::weak_ptr<Storage>, uint64_t>> captured;
    CompileStats stats;
    ScheduleProblem problem;
    std::shared_ptr<void> arena;
    int64_t arena_bytes = 0;
    std::mutex mu;
};

namespace {

template <class T>
bool all_constant(const std::vector<TraceValue<T>>& values, const std::vector<int>& ids) {
    return std::all_of(ids.begin(), ids.end(), [&](int i) { return values[size_t(i)].kind == ValueKind::Constant; });
}

// c if every element of t equals c.
template <class T>
std::optional<T> uniform_value(const TensorT<T>& t) {
    if (t.numel() == 0) return {};
    detail::RawScope raw;
    TensorT<T> d = t;
    for (int64_t i = 0; i < d.dim(); ++i)
        if (d.strides()[size_t(i)] == 0) d = d.narrow(i, 0, 1);  // broadcast dims hold one value
    d = d.contiguous();
    const T c = d.data()[0];
    for (int64_t i = 1; i < d.numel(); ++i)
        if (!(d.data()[i] == c)) return {};
    if (c != c) return {};
    return c;
}

// The graph while it is being optimised. Instructions stay in a valid order.
template <class T>
struct Optimizer {
    std::vector<TraceValue<T>> values;
    std::vector<TraceInstr<T>> instrs;
    std::vector<int> outputs;
    CompileStats& stats;

    // rename[v]: the value that replaced v.
    void apply(std::vector<int>& rename) {
        auto root = [&](int v) {
            while (rename[size_t(v)] != v) v = rename[size_t(v)];
            return v;
        };
        for (auto& i : instrs)
            for (int& v : i.in) v = root(v);
        for (int& v : outputs) v = root(v);
    }

    int remove_dead() {
        std::vector<char> live(values.size(), 0);
        for (int v : outputs) live[size_t(v)] = 1;
        std::vector<TraceInstr<T>> kept;
        for (size_t i = instrs.size(); i-- > 0;) {
            auto& ins = instrs[i];
            if (std::none_of(ins.out.begin(), ins.out.end(), [&](int v) { return live[size_t(v)] != 0; })) continue;
            for (int v : ins.in) live[size_t(v)] = 1;
            kept.push_back(std::move(ins));
        }
        std::reverse(kept.begin(), kept.end());
        const int removed = int(instrs.size() - kept.size());
        instrs = std::move(kept);
        return removed;
    }

    void check_known() const {
        auto check = [&](int v) {
            const auto& t = values[size_t(v)];
            TT_CHECK(t.kind != ValueKind::Unknown, "compile: the result depends on a tensor of shape ", to_string(t.shape),
                     t.used_by.empty() ? std::string() : " (used by " + t.used_by + ")",
                     " that was computed outside the traced ops, for example by writing through data(), by randn, or by converting dtype");
        };
        for (auto& i : instrs)
            for (int v : i.in) check(v);
        for (int v : outputs) check(v);
    }

    void fold_constants() {
        std::vector<TraceInstr<T>> kept;
        for (auto& ins : instrs) {
            if (ins.in.empty() || !all_constant(values, ins.in)) {
                kept.push_back(std::move(ins));
                continue;
            }
            std::vector<TensorT<T>> in;
            for (int v : ins.in) in.push_back(values[size_t(v)].constant);
            detail::RawScope raw;
            NoArenaGuard heap;
            const auto r = ins.fn(in);
            for (size_t k = 0; k < r.size(); ++k) {
                auto& v = values[size_t(ins.out[k])];
                v.kind = ValueKind::Constant;
                v.constant = r[k];
                v.own_copy = true;
            }
            ++stats.folded;
        }
        instrs = std::move(kept);
    }

    void merge_equal() {
        std::map<std::pair<std::string, std::vector<int>>, std::vector<int>> seen;
        std::vector<int> rename(values.size());
        for (size_t i = 0; i < rename.size(); ++i) rename[i] = int(i);
        std::vector<TraceInstr<T>> kept;
        for (auto& ins : instrs) {
            for (int& v : ins.in) v = rename[size_t(v)];
            if (ins.desc.key == "!") {
                kept.push_back(std::move(ins));
                continue;
            }
            std::ostringstream key;
            key << ins.desc.name << '|' << int(ins.desc.code) << '|' << std::hexfloat << ins.desc.s0 << '|' << ins.desc.s1 << '|' << ins.desc.key;
            const auto [it, fresh] = seen.try_emplace({key.str(), ins.in}, ins.out);
            if (fresh) {
                kept.push_back(std::move(ins));
                continue;
            }
            for (size_t k = 0; k < ins.out.size(); ++k) rename[size_t(ins.out[k])] = it->second[k];
            ++stats.merged;
        }
        instrs = std::move(kept);
        apply(rename);
    }

    // Rewrites that never change a finite result, except that x + 0 keeps -0.
    void simplify() {
        std::vector<int> rename(values.size()), producer(values.size(), -1);
        for (size_t i = 0; i < rename.size(); ++i) rename[i] = int(i);
        std::vector<TraceInstr<T>> kept;
        std::unordered_map<int, std::optional<T>> uniform;
        auto constant = [&](int v) -> std::optional<T> {
            if (values[size_t(v)].kind != ValueKind::Constant) return {};
            const auto [it, fresh] = uniform.try_emplace(v);
            if (fresh) it->second = uniform_value(values[size_t(v)].constant);
            return it->second;
        };
        for (auto& ins : instrs) {
            for (int& v : ins.in) v = rename[size_t(v)];
            const int out = ins.out[0];
            const Shape& shape = values[size_t(out)].shape;
            auto same_shape = [&](int v) { return values[size_t(v)].shape == shape; };
            auto previous = [&](int v) { return producer[size_t(v)] < 0 ? nullptr : &kept[size_t(producer[size_t(v)])]; };
            int alias = -1;
            auto to_scalar = [&](OpCode code, const char* name, int x, T c) {
                ins.desc = OpDesc{name, code, double(c)};
                ins.in = {x};
                if (code == OpCode::MulS) ins.fn = [c](const auto& t) { return std::vector<TensorT<T>>{mul_scalar(t[0], c)}; };
                else ins.fn = [c](const auto& t) { return std::vector<TensorT<T>>{add_scalar(t[0], c)}; };
                ++stats.simplified;
            };
            switch (ins.desc.code) {
                case OpCode::Add:
                case OpCode::Mul: {
                    const bool is_add = ins.desc.code == OpCode::Add;
                    for (int side = 0; side < 2 && alias < 0; ++side) {
                        const int x = ins.in[size_t(side)], y = ins.in[size_t(1 - side)];
                        const auto c = constant(y);
                        if (!c || !same_shape(x)) continue;
                        if (*c == (is_add ? T(0) : T(1))) alias = x;
                        else to_scalar(is_add ? OpCode::AddS : OpCode::MulS, is_add ? "add_scalar" : "mul_scalar", x, *c);
                        break;
                    }
                    break;
                }
                case OpCode::Sub:
                    if (const auto c = constant(ins.in[1]); c && *c == T(0) && same_shape(ins.in[0])) alias = ins.in[0];
                    break;
                case OpCode::Div:
                    if (const auto c = constant(ins.in[1]); c && *c == T(1) && same_shape(ins.in[0])) alias = ins.in[0];
                    break;
                case OpCode::AddS:
                    if (ins.desc.s0 == 0) alias = ins.in[0];
                    break;
                case OpCode::MulS:
                    if (ins.desc.s0 == 1) alias = ins.in[0];
                    break;
                case OpCode::Neg:
                    if (auto* p = previous(ins.in[0]); p && p->desc.code == OpCode::Neg) alias = p->in[0];
                    break;
                case OpCode::View: {
                    const std::string name = ins.desc.name;
                    if ((name == "view" || name == "expand") && same_shape(ins.in[0])) alias = ins.in[0];
                    auto* p = previous(ins.in[0]);
                    if (p && name == "transpose" && name == p->desc.name && p->desc.key == ins.desc.key) alias = p->in[0];
                    // A chain of reshapes is one reshape.
                    if (p && alias < 0 && name == "view" && name == p->desc.name) ins.in[0] = p->in[0], ++stats.simplified;
                    break;
                }
                default: break;
            }
            if (alias >= 0) {
                rename[size_t(out)] = alias;
                ++stats.simplified;
                continue;
            }
            for (int v : ins.out) producer[size_t(v)] = int(kept.size());
            kept.push_back(std::move(ins));
        }
        instrs = std::move(kept);
        apply(rename);
    }

    // Merges elementwise ops of one shape into groups. An op joins the group of one
    // of its producers unless that would create a cycle (a path that leaves the
    // group and comes back through the op's other inputs).
    void fuse() {
        const int n = int(instrs.size());
        std::vector<int> group(static_cast<size_t>(n)), producer(values.size(), -1), size(size_t(n), 1);
        std::vector<std::vector<int>> members(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            group[size_t(i)] = i;
            members[size_t(i)] = {i};
            for (int v : instrs[size_t(i)].out) producer[size_t(v)] = i;
        }
        auto can = [&](int i) { return detail::fusible(instrs[size_t(i)].desc.code) && numel(shape_of(i)) > 1; };
        std::vector<int> mark(size_t(n), -1);
        int stamp = 0;
        // True if group `target` is reachable upwards from group `from`.
        auto depends = [&](int from, int target) {
            ++stamp;
            std::vector<int> stack{from};
            mark[size_t(from)] = stamp;
            while (!stack.empty()) {
                const int g = stack.back();
                stack.pop_back();
                if (g == target) return true;
                for (int m : members[size_t(g)])
                    for (int v : instrs[size_t(m)].in) {
                        const int p = producer[size_t(v)];
                        if (p < 0 || mark[size_t(group[size_t(p)])] == stamp) continue;
                        mark[size_t(group[size_t(p)])] = stamp;
                        stack.push_back(group[size_t(p)]);
                    }
            }
            return false;
        };
        for (int i = 0; i < n; ++i) {
            if (!can(i)) continue;
            for (int v : instrs[size_t(i)].in) {
                const int p = producer[size_t(v)];
                if (p < 0) continue;
                const int g = group[size_t(p)], me = group[size_t(i)];
                if (g == me || !can(p) || shape_of(p) != shape_of(i) || size[size_t(g)] + size[size_t(me)] > 48) continue;
                bool cycle = false;  // some input of either group, outside both, depends on the other
                for (int m : members[size_t(me)])
                    for (int u : instrs[size_t(m)].in) {
                        const int q = producer[size_t(u)];
                        if (q >= 0 && group[size_t(q)] != g && group[size_t(q)] != me) cycle = cycle || depends(group[size_t(q)], g);
                    }
                if (cycle) continue;
                for (int m : members[size_t(me)]) group[size_t(m)] = g, members[size_t(g)].push_back(m);
                size[size_t(g)] += size[size_t(me)];
                members[size_t(me)].clear();
            }
        }
        // Order groups topologically, by their last member where there is a choice.
        std::vector<int> indegree(size_t(n), 0);
        std::vector<std::vector<int>> next(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            for (int v : instrs[size_t(i)].in)
                if (const int p = producer[size_t(v)]; p >= 0 && group[size_t(p)] != group[size_t(i)]) {
                    next[size_t(group[size_t(p)])].push_back(group[size_t(i)]);
                    ++indegree[size_t(group[size_t(i)])];
                }
        std::vector<std::vector<int>> readers(values.size());
        for (int i = 0; i < n; ++i)
            for (int v : instrs[size_t(i)].in) readers[size_t(v)].push_back(i);
        std::vector<char> is_output(values.size(), 0);
        for (int v : outputs) is_output[size_t(v)] = 1;
        using Entry = std::pair<int, int>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> ready;
        auto last = [&](int g) { return *std::max_element(members[size_t(g)].begin(), members[size_t(g)].end()); };
        for (int g = 0; g < n; ++g)
            if (!members[size_t(g)].empty() && indegree[size_t(g)] == 0) ready.push({last(g), g});
        std::vector<TraceInstr<T>> result;
        while (!ready.empty()) {
            const int g = ready.top().second;
            ready.pop();
            auto& mem = members[size_t(g)];
            std::sort(mem.begin(), mem.end());
            if (mem.size() == 1) {
                result.push_back(std::move(instrs[size_t(mem[0])]));
            } else {
                std::vector<int> out;
                for (int m : mem) {
                    const int v = instrs[size_t(m)].out[0];
                    bool escapes = is_output[size_t(v)];
                    for (int r : readers[size_t(v)]) escapes = escapes || group[size_t(r)] != g;
                    if (escapes) out.push_back(v);
                }
                result.push_back(lower(mem, out));
                stats.fused_ops += int(mem.size());
                ++stats.fused_groups;
            }
            for (int h : next[size_t(g)])
                if (--indegree[size_t(h)] == 0) ready.push({last(h), h});
        }
        instrs = std::move(result);
    }

    const Shape& shape_of(int i) const { return values[size_t(instrs[size_t(i)].out[0])].shape; }

    // One instruction for the ops `mem` (in order) that defines the values `out`.
    TraceInstr<T> lower(const std::vector<int>& mem, const std::vector<int>& out) const {
        auto prog = std::make_shared<detail::FusedProgram<T>>();
        prog->shape = values[size_t(out[0])].shape;
        std::unordered_map<int, int> slot, uses;
        TraceInstr<T> r;
        std::vector<char> inside(values.size(), 0);
        for (int m : mem) inside[size_t(instrs[size_t(m)].out[0])] = 1;
        for (int m : mem)
            for (int v : instrs[size_t(m)].in) {
                ++uses[v];
                if (!inside[size_t(v)] && slot.try_emplace(v, int(r.in.size())).second) r.in.push_back(v);
            }
        prog->inputs = prog->slots = int(r.in.size());
        std::vector<int> free;  // block buffers whose value is dead
        std::string names;
        for (int m : mem) {
            const auto& ins = instrs[size_t(m)];
            detail::FusedOp<T> op;
            op.code = ins.desc.code;
            op.step = detail::step_kind(ins.desc);
            op.s0 = T(ins.desc.s0);
            op.s1 = T(ins.desc.s1);
            std::vector<int> dying;
            for (size_t k = 0; k < ins.in.size(); ++k) {
                const int v = ins.in[k];
                op.src[k] = slot.at(v);
                if (--uses[v] == 0 && inside[size_t(v)] && std::find(out.begin(), out.end(), v) == out.end()) dying.push_back(slot.at(v));
            }
            const int v = ins.out[0];
            const bool is_out = std::find(out.begin(), out.end(), v) != out.end();
            if (!is_out && !free.empty()) {
                op.dst = free.back();
                free.pop_back();
            } else {
                op.dst = prog->slots++;
            }
            free.insert(free.end(), dying.begin(), dying.end());
            slot[v] = op.dst;
            prog->ops.push_back(op);
            names += (names.empty() ? "" : " ") + std::string(ins.desc.name);
        }
        for (int v : out) prog->outputs.push_back(slot.at(v));
        r.out = out;
        r.desc = OpDesc{"fused", OpCode::Other, 0, 0, names};
        r.fn = [prog](const std::vector<TensorT<T>>& in) { return prog->run(in); };
        return r;
    }
};

// ---------------------------------------------------------------- execution

template <class T>
std::vector<TensorT<T>> execute(typename Compiled<T>::Program& p, const std::vector<TensorT<T>>& inputs,
                                const std::function<void(size_t, const std::vector<TensorT<T>>&, const std::vector<TensorT<T>>&)>& observe = nullptr,
                                std::vector<double>* seconds = nullptr) {
    TT_CHECK(inputs.size() == p.inputs.size(), "compiled function takes ", p.inputs.size(), " inputs, got ", inputs.size());
    std::vector<TensorT<T>> at(p.values.size());
    for (size_t i = 0; i < p.inputs.size(); ++i) {
        const Shape& want = p.values[size_t(p.inputs[i])].shape;
        TT_CHECK(inputs[i].defined() && inputs[i].shape() == want, "compiled function: input ", i, " must have shape ", to_string(want));
        at[size_t(p.inputs[i])] = inputs[i].detach();
    }
    for (auto& [storage, version] : p.captured)
        if (const auto st = storage.lock())
            TT_CHECK(st->version() == version, "compiled function: a tensor captured as a constant was modified in place; pass it as an input instead");
    for (size_t v = 0; v < p.values.size(); ++v)
        if (p.values[v].kind == ValueKind::Constant) at[v] = p.values[v].constant;
    detail::RawScope raw;
    std::vector<TensorT<T>> in;
    auto* base = static_cast<std::byte*>(p.arena.get());
    for (size_t c = 0; c < p.code.size(); ++c) {
        auto& ins = p.code[c];
        in.clear();
        for (int v : ins.op.in) in.push_back(at[size_t(v)]);
        std::vector<detail::StorageSlot> slots;
        if (base)
            for (auto& [offset, bytes] : ins.slots)
                if (offset >= 0) slots.push_back({base + offset, size_t(bytes), false});
        std::vector<TensorT<T>> out;
        const auto start = seconds ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        {
            detail::StorageSlots place(slots, p.arena);
            out = ins.op.fn(in);
        }
        TT_CHECK(out.size() == ins.op.out.size(), "compiled function: ", ins.op.desc.name, " returned ", out.size(), " tensors");
        for (size_t k = 0; k < out.size(); ++k) {
            // An op with internal temporaries of the same size may have put a result
            // into the slot of another one, whose lifetime differs.
            const std::byte* where = out[k].storage()->data();
            const std::byte* mine = base && k < ins.slots.size() && ins.slots[k].first >= 0 ? base + ins.slots[k].first : nullptr;
            bool misplaced = false;
            for (auto& s : slots) misplaced = misplaced || (where == s.data && where != mine);
            if (misplaced) out[k] = out[k].clone();
        }
        if (seconds) seconds->push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        if (observe) observe(c, in, out);
        for (size_t k = 0; k < out.size(); ++k) at[size_t(ins.op.out[k])] = out[k];
        for (int v : ins.free_after) at[size_t(v)] = TensorT<T>();
    }
    // Every result gets memory of its own: not an input, a captured constant or
    // another result, even when the function returned a view of one.
    std::vector<const Storage*> held;
    for (auto& t : inputs) held.push_back(t.storage().get());
    for (auto& v : p.values)
        if (v.kind == ValueKind::Constant) held.push_back(v.constant.storage().get());
    std::vector<TensorT<T>> result;
    for (int v : p.outputs) {
        TensorT<T> t = at[size_t(v)];
        if (std::find(held.begin(), held.end(), t.storage().get()) != held.end()) t = t.clone();
        held.push_back(t.storage().get());
        result.push_back(t.detach());
    }
    return result;
}

// ---------------------------------------------------------------- memory

template <class T>
struct Planner {
    typename Compiled<T>::Program& p;
    struct Buffer {
        uint64_t storage = 0;
        int64_t bytes = 0;
        int def = -1, last = -1;  // instructions
        bool plannable = true;    // false: outlives the call
        int out_index = -1;       // which output of `def`
    };
    std::vector<Buffer> buffers;
    std::vector<int> buffer_of;    // value -> buffer or -1 (input or constant memory)
    std::vector<char> dense;       // value covers its whole buffer in row-major order

    // Runs the program once to see which results share memory with what.
    void observe(const std::vector<TensorT<T>>& example) {
        buffer_of.assign(p.values.size(), -1);
        dense.assign(p.values.size(), 0);
        std::unordered_map<uint64_t, int> by_storage;
        execute<T>(p, example, [&](size_t c, const auto&, const auto& out) {
            for (size_t k = 0; k < out.size(); ++k) {
                const auto& st = *out[k].storage();
                const int v = p.code[c].op.out[k];
                dense[size_t(v)] = out[k].is_contiguous() && out[k].offset() == 0 && size_t(out[k].numel()) * sizeof(T) == st.nbytes();
                // Memory made by this instruction? Inputs and constants are older.
                auto it = by_storage.find(st.id());
                if (it == by_storage.end()) {
                    if (is_external(st.id(), example)) continue;
                    Buffer b;
                    b.storage = st.id();
                    b.bytes = int64_t(st.nbytes());
                    b.def = int(c);
                    b.out_index = int(k);
                    it = by_storage.emplace(st.id(), int(buffers.size())).first;
                    buffers.push_back(b);
                }
                buffer_of[size_t(v)] = it->second;
            }
        });
        for (int v : p.outputs)
            if (const int b = buffer_of[size_t(v)]; b >= 0) buffers[size_t(b)].plannable = false;
    }
    bool is_external(uint64_t id, const std::vector<TensorT<T>>& example) const {
        for (auto& t : example)
            if (t.storage()->id() == id) return true;
        for (auto& v : p.values)
            if (v.kind == ValueKind::Constant && v.constant.storage()->id() == id) return true;
        return false;
    }

    void build_problem() {
        ScheduleProblem& q = p.problem;
        q = {};
        std::vector<int> producer(p.values.size(), -1);
        for (size_t c = 0; c < p.code.size(); ++c) {
            const auto& op = p.code[c].op;
            ScheduleOp s;
            s.name = op.desc.name;
            for (int v : op.in) {
                if (const int u = producer[size_t(v)]; u >= 0) s.preds.push_back(u);
                if (const int b = buffer_of[size_t(v)]; b >= 0 && std::find(s.reads.begin(), s.reads.end(), b) == s.reads.end()) s.reads.push_back(b);
            }
            for (size_t b = 0; b < buffers.size(); ++b)
                if (buffers[b].def == int(c)) s.writes.push_back(int(b));
            for (int v : op.out) producer[size_t(v)] = int(c);
            q.ops.push_back(std::move(s));
        }
        for (auto& b : buffers) q.buffer_bytes.push_back(b.bytes), q.keep.push_back(!b.plannable);
    }

    void reorder(const std::vector<int>& order) {
        std::vector<typename Compiled<T>::Program::Instr> code;
        std::vector<int> pos(order.size());
        for (size_t i = 0; i < order.size(); ++i) {
            pos[size_t(order[i])] = int(i);
            code.push_back(std::move(p.code[size_t(order[i])]));
        }
        p.code = std::move(code);
        for (auto& b : buffers) b.def = pos[size_t(b.def)];
    }

    void liveness() {
        std::vector<int> last(p.values.size(), -1);
        for (auto& b : buffers) b.last = b.def;
        for (size_t c = 0; c < p.code.size(); ++c)
            for (const auto* ids : {&p.code[c].op.in, &p.code[c].op.out})
                for (int v : *ids) {
                    last[size_t(v)] = int(c);
                    if (const int b = buffer_of[size_t(v)]; b >= 0) buffers[size_t(b)].last = int(c);
                }
        for (int v : p.outputs) last[size_t(v)] = -1;
        for (auto& ins : p.code) ins.free_after.clear();
        for (size_t v = 0; v < last.size(); ++v)
            if (last[v] >= 0) p.code[size_t(last[v])].free_after.push_back(int(v));
    }

    void assign_offsets() {
        // A fused group may write its result over an input that dies with it.
        std::vector<int> root(buffers.size());
        for (size_t b = 0; b < root.size(); ++b) root[b] = int(b);
        std::vector<int> end(buffers.size());
        for (size_t b = 0; b < end.size(); ++b) end[b] = buffers[b].last;
        for (size_t c = 0; c < p.code.size(); ++c) {
            const auto& op = p.code[c].op;
            if (std::string(op.desc.name) != "fused") continue;
            std::vector<int> taken;
            for (int v : op.out) {
                const int b = buffer_of[size_t(v)];
                if (b < 0 || !buffers[size_t(b)].plannable) continue;
                for (int u : op.in) {
                    const int a = buffer_of[size_t(u)];
                    if (a < 0 || !buffers[size_t(a)].plannable || !dense[size_t(u)] || buffers[size_t(a)].last != int(c) ||
                        p.values[size_t(u)].shape != p.values[size_t(v)].shape || std::find(taken.begin(), taken.end(), a) != taken.end())
                        continue;
                    // The same buffer may reach the group through a second, differently laid out view.
                    int views = 0;
                    for (int w : op.in) views += buffer_of[size_t(w)] == a;
                    if (views != 1) continue;
                    root[size_t(b)] = root[size_t(a)];
                    end[size_t(root[size_t(a)])] = buffers[size_t(b)].last;
                    taken.push_back(a);
                    ++p.stats.in_place;
                    break;
                }
            }
        }
        // Largest first; each at the lowest offset free for its whole lifetime.
        std::vector<int> order;
        for (size_t b = 0; b < buffers.size(); ++b)
            if (buffers[b].plannable && root[b] == int(b) && buffers[b].bytes > 0) order.push_back(int(b));
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return buffers[size_t(a)].bytes != buffers[size_t(b)].bytes ? buffers[size_t(a)].bytes > buffers[size_t(b)].bytes : a < b;
        });
        std::vector<int64_t> offset(buffers.size(), -1);
        std::vector<int> placed;  // sorted by offset
        for (int b : order) {
            const int64_t need = (buffers[size_t(b)].bytes + 63) / 64 * 64;
            int64_t at = 0;
            for (int o : placed) {
                if (end[size_t(o)] < buffers[size_t(b)].def || end[size_t(b)] < buffers[size_t(o)].def) continue;
                if (offset[size_t(o)] >= at + need) break;
                at = std::max(at, offset[size_t(o)] + (buffers[size_t(o)].bytes + 63) / 64 * 64);
            }
            offset[size_t(b)] = at;
            placed.insert(std::upper_bound(placed.begin(), placed.end(), b, [&](int x, int y) { return offset[size_t(x)] < offset[size_t(y)]; }), b);
            p.arena_bytes = std::max(p.arena_bytes, at + need);
        }
        for (auto& ins : p.code) ins.slots.assign(ins.op.out.size(), {-1, 0});
        for (size_t b = 0; b < buffers.size(); ++b)
            if (buffers[b].plannable && offset[size_t(root[b])] >= 0)
                p.code[size_t(buffers[b].def)].slots[size_t(buffers[b].out_index)] = {offset[size_t(root[b])], buffers[b].bytes};
        p.stats.arena_bytes = p.arena_bytes;
    }
};

template <class T>
bool close(const TensorT<T>& a, const TensorT<T>& b) {
    if (a.shape() != b.shape()) return false;
    const auto x = a.to_vector(), y = b.to_vector();
    double scale = 0;
    for (T v : y)
        if (std::isfinite(v)) scale = std::max(scale, std::abs(double(v)));
    const double tol = (std::is_same_v<T, float> ? 2e-3 : 1e-7) * scale + 1e-30;
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::isfinite(x[i]) != std::isfinite(y[i])) return false;
        if (std::isfinite(x[i]) && std::abs(double(x[i]) - double(y[i])) > tol) return false;
    }
    return true;
}

}  // namespace

template <class T>
Compiled<T> compile(const MultiFn<T>& f, const std::vector<TensorT<T>>& example, const CompileOptions& opt) {
    auto prog = std::make_shared<typename Compiled<T>::Program>();
    detail::Trace<T> trace;
    std::vector<int> outputs;
    {
        detail::TraceScope<T> scope(trace);
        std::vector<TensorT<T>> in;
        for (auto& x : example) {
            TT_CHECK(x.defined(), "compile: undefined example input");
            prog->inputs.push_back(int(trace.values.size()));
            in.push_back(scope.input(x));
        }
        for (auto& t : f(in)) {
            TT_CHECK(t.defined(), "compile: the function returned an undefined tensor");
            outputs.push_back(trace.value_of(t, "return"));
        }
    }
    prog->stats.captured_ops = int(trace.instrs.size());
    Optimizer<T> o{std::move(trace.values), std::move(trace.instrs), std::move(outputs), prog->stats};
    o.remove_dead();
    o.check_known();
    prog->stats.live_ops = int(o.instrs.size());
    {
        std::vector<char> read(o.values.size(), 0);
        for (auto& ins : o.instrs)
            for (int v : ins.in) read[size_t(v)] = 1;
        for (int v : o.outputs) read[size_t(v)] = 1;
        for (size_t v = 0; v < read.size(); ++v)
            if (read[v] && o.values[v].kind == ValueKind::Constant && !o.values[v].own_copy)
                prog->captured.emplace_back(o.values[v].constant.storage(), o.values[v].version);
    }
    for (int round = 0; round < 4; ++round) {  // each pass exposes work for the others
        const int before = prog->stats.folded + prog->stats.merged + prog->stats.simplified;
        if (opt.fold) o.fold_constants();
        if (opt.simplify) o.simplify();
        if (opt.cse) o.merge_equal();
        o.remove_dead();
        if (prog->stats.folded + prog->stats.merged + prog->stats.simplified == before) break;
    }
    if (opt.fuse) o.fuse();

    prog->values = std::move(o.values);
    prog->outputs = std::move(o.outputs);
    for (auto& ins : o.instrs) prog->code.push_back({std::move(ins), {}, {}, {}});
    // Constants nothing uses any more would only hold memory.
    std::vector<char> used(prog->values.size(), 0);
    for (auto& ins : prog->code)
        for (int v : ins.op.in) used[size_t(v)] = 1;
    for (int v : prog->outputs) used[size_t(v)] = 1;
    for (size_t v = 0; v < used.size(); ++v)
        if (!used[v] && prog->values[v].kind == ValueKind::Constant) prog->values[v].kind = ValueKind::Unknown, prog->values[v].constant = {};
    prog->stats.instructions = int(prog->code.size());

    Planner<T> plan{*prog, {}, {}, {}};
    plan.observe(example);
    plan.build_problem();
    for (auto& b : plan.buffers) prog->stats.total_bytes += b.bytes;
    if (opt.schedule != ScheduleKind::Program || !opt.order.empty()) {
        std::vector<int> order = opt.order;
        if (!order.empty()) {
            schedule_peak(prog->problem, order);  // throws if invalid
        } else if (opt.schedule == ScheduleKind::Greedy) {
            order = greedy_order(prog->problem);
        } else {
            const ExactResult r = min_peak_order(prog->problem, {.max_states = opt.schedule_states});
            order = r.order;
            prog->stats.schedule_optimal = r.optimal;
        }
        plan.reorder(order);
        plan.build_problem();
    }
    prog->stats.live_peak_bytes = schedule_peak(prog->problem, program_order(prog->problem));
    plan.liveness();
    if (opt.plan_memory) {
        plan.assign_offsets();
        if (prog->arena_bytes > 0) {
            auto block = std::make_shared<Storage>(default_allocator()->allocate(size_t(prog->arena_bytes)), size_t(prog->arena_bytes),
                                                   default_allocator(), nullptr);
            prog->arena = std::shared_ptr<void>(block, block->data());
        }
    }
    Compiled<T> result(prog);
    if (opt.verify) {
        std::vector<TensorT<T>> probe;
        uint64_t state = 0x9E3779B97F4A7C15ull;  // private generator: compiling must not advance the global one
        for (auto& x : example) {
            detail::RawScope raw;
            TensorT<T> t = x.detach().clone();
            for (int64_t i = 0; i < t.numel(); ++i) {
                state ^= state << 13, state ^= state >> 7, state ^= state << 17;
                const T r = T(double(state >> 11) * 0x1p-53);
                t.data()[i] = t.data()[i] * (T(1) + T(0.02) * r) + T(0.001) * r;
            }
            probe.push_back(t);
        }
        const auto want = f(probe), got = result(probe);
        for (size_t i = 0; i < want.size(); ++i)
            TT_CHECK(close(got[i], want[i]), "compile: output ", i, " differs from the original function on other inputs. The function probably reads "
                     "values (item(), data()), draws random numbers or branches on data; set verify = false to accept its behaviour on the example inputs");
    }
    return result;
}

template <class T>
std::vector<TensorT<T>> Compiled<T>::operator()(const std::vector<TensorT<T>>& inputs) const {
    TT_CHECK(p_, "calling an empty Compiled");
    std::lock_guard<std::mutex> lock(p_->mu);
    return execute<T>(*p_, inputs);
}
template <class T>
const CompileStats& Compiled<T>::stats() const { return p_->stats; }
template <class T>
const ScheduleProblem& Compiled<T>::memory_problem() const { return p_->problem; }

template <class T>
std::vector<ProfileEntry> Compiled<T>::profile(const std::vector<TensorT<T>>& inputs, int repeats) const {
    TT_CHECK(p_, "profiling an empty Compiled");
    TT_CHECK(repeats > 0, "profile: repeats must be positive");
    std::lock_guard<std::mutex> lock(p_->mu);
    std::vector<std::vector<double>> runs(size_t(repeats) + 1);  // the first one warms caches up and is dropped
    for (auto& r : runs) execute<T>(*p_, inputs, nullptr, &r);
    const ScheduleProblem& mem = p_->problem;
    std::vector<int> last(mem.buffer_bytes.size(), -1);
    for (size_t c = 0; c < mem.ops.size(); ++c) {
        for (int b : mem.ops[c].writes) last[size_t(b)] = int(c);
        for (int b : mem.ops[c].reads) last[size_t(b)] = int(c);
    }
    std::vector<ProfileEntry> out;
    int64_t live = 0;
    for (size_t c = 0; c < p_->code.size(); ++c) {
        const auto& op = p_->code[c].op;
        std::vector<double> t;
        for (size_t r = 1; r < runs.size(); ++r) t.push_back(runs[r][c]);
        std::nth_element(t.begin(), t.begin() + std::ptrdiff_t(t.size() / 2), t.end());
        for (int b : mem.ops[c].writes) live += mem.buffer_bytes[size_t(b)];
        std::string name = op.desc.name;
        if (name == "fused") name += "{" + op.desc.key + "}";
        out.push_back({std::move(name), p_->values[size_t(op.out[0])].shape, t[t.size() / 2] * 1e6, live});
        std::vector<int> touched = mem.ops[c].writes;
        touched.insert(touched.end(), mem.ops[c].reads.begin(), mem.ops[c].reads.end());
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
        for (int b : touched)
            if (last[size_t(b)] == int(c) && !mem.keep[size_t(b)]) live -= mem.buffer_bytes[size_t(b)];
    }
    return out;
}

template <class T>
std::string Compiled<T>::ir() const {
    std::ostringstream os;
    auto name = [&](int v) {
        const auto k = p_->values[size_t(v)].kind;
        return (k == ValueKind::Input ? "in" : k == ValueKind::Constant ? "c" : "v") + std::to_string(v);
    };
    for (auto& ins : p_->code) {
        for (size_t k = 0; k < ins.op.out.size(); ++k)
            os << (k ? ", " : "") << name(ins.op.out[k]) << to_string(p_->values[size_t(ins.op.out[k])].shape);
        os << " = " << ins.op.desc.name;
        if (std::string(ins.op.desc.name) == "fused") os << '{' << ins.op.desc.key << '}';
        os << '(';
        for (size_t k = 0; k < ins.op.in.size(); ++k) os << (k ? ", " : "") << name(ins.op.in[k]);
        os << ')';
        for (size_t k = 0; k < ins.slots.size(); ++k)
            if (ins.slots[k].first >= 0) os << " @" << ins.slots[k].first << '+' << ins.slots[k].second;
        os << '\n';
    }
    os << "return";
    for (int v : p_->outputs) os << ' ' << name(v);
    os << '\n';
    return os.str();
}

template <class T>
std::string Compiled<T>::dot() const {
    std::ostringstream os;
    os << "digraph compiled {\n  node [shape=box, fontname=\"monospace\"];\n";
    std::vector<int> producer(p_->values.size(), -1);
    for (size_t c = 0; c < p_->code.size(); ++c) {
        const auto& op = p_->code[c].op;
        os << "  i" << c << " [label=\"" << op.desc.name;
        if (std::string(op.desc.name) == "fused") os << "\\n" << op.desc.key;
        os << "\"];\n";
        for (int v : op.in) {
            if (producer[size_t(v)] >= 0) os << "  i" << producer[size_t(v)] << " -> i" << c;
            else os << "  v" << v << " [style=filled, fillcolor=" << (p_->values[size_t(v)].kind == ValueKind::Input ? "lightblue" : "lightgray")
                    << "];\n  v" << v << " -> i" << c;
            os << " [label=\"" << to_string(p_->values[size_t(v)].shape) << "\"];\n";
        }
        for (int v : op.out) producer[size_t(v)] = int(c);
    }
    os << "}\n";
    return os.str();
}

std::string chrome_trace(const std::vector<ProfileEntry>& profile) {
    auto quoted = [](const std::string& s) {
        std::string q = "\"";
        for (char ch : s) {
            if (ch == '"' || ch == '\\') q += '\\';
            q += static_cast<unsigned char>(ch) < 0x20 ? ' ' : ch;
        }
        return q + "\"";
    };
    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << "{\"traceEvents\":[";
    double at = 0;
    for (size_t i = 0; i < profile.size(); ++i) {
        const auto& e = profile[i];
        os << (i ? ",\n" : "\n") << "{\"name\":" << quoted(e.name) << ",\"ph\":\"X\",\"pid\":1,\"tid\":1,\"ts\":" << at << ",\"dur\":" << e.microseconds
           << ",\"args\":{\"shape\":" << quoted(to_string(e.shape)) << "}},\n{\"name\":\"live memory\",\"ph\":\"C\",\"pid\":1,\"ts\":" << at
           << ",\"args\":{\"bytes\":" << e.live_bytes << "}}";
        at += e.microseconds;
    }
    os << "\n]}\n";
    return os.str();
}

#define TT_INST(T)              \
    template class Compiled<T>; \
    template Compiled<T> compile<T>(const MultiFn<T>&, const std::vector<TensorT<T>>&, const CompileOptions&);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
