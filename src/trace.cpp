#include "trace.h"

#include <atomic>

#include "instantiate.h"
#include "tinytorch/ops.h"

namespace tt::detail {

namespace {
template <class T>
Trace<T>*& active() {
    thread_local Trace<T>* t = nullptr;
    return t;
}
thread_local int t_pause = 0;
thread_local bool t_on = false;
}  // namespace

int& trace_pause_count() { return t_pause; }
bool tracing() { return t_on && t_pause == 0; }

std::string key_of(const std::vector<int64_t>& v) {
    std::string s = "[";
    for (int64_t x : v) s += std::to_string(x) + ",";
    return s + "]";
}

template <class T>
TraceScope<T>::TraceScope(Trace<T>& trace) : trace_(trace) {
    TT_CHECK(!t_on, "graph captures cannot be nested");
    TT_CHECK(ForwardAD::scope_id() == 0, "start the ForwardAD scope inside the captured function, not around it");
    static std::atomic<uint64_t> next{1};
    trace.epoch = next.fetch_add(1, std::memory_order_relaxed);
    trace.first_storage = Storage::next_id();
    active<T>() = &trace;
    t_on = true;
}
template <class T>
TraceScope<T>::~TraceScope() {
    active<T>() = nullptr;
    t_on = false;
}

template <class T>
TensorT<T> TraceScope<T>::input(const TensorT<T>& x) {
    TensorT<T> t(std::make_shared<TensorImpl<T>>(*x.detach().impl_ptr()));
    t.impl_ptr()->trace_epoch = trace_.epoch;
    t.impl_ptr()->trace_value = trace_.values.size();
    TraceValue<T> v;
    v.kind = ValueKind::Input;
    v.shape = x.shape();
    trace_.values.push_back(std::move(v));
    return t;
}

template <class T>
int Trace<T>::value_of(const TensorT<T>& t, const char* consumer) {
    const TensorImpl<T>& impl = *t.impl_ptr();
    if (impl.trace_epoch == epoch) return int(impl.trace_value);
    if (auto it = constants.find(&impl); it != constants.end()) return it->second;
    TraceValue<T> v;
    v.shape = impl.shape;
    v.used_by = consumer;
    if (impl.factory_constant || impl.storage->id() < first_storage) {
        RawScope raw;
        NoArenaGuard heap;
        v.kind = ValueKind::Constant;
        // Older tensors are held by reference (their version is checked on every
        // call); a factory result of this trace is copied, since its owner may reuse it.
        v.own_copy = impl.storage->id() >= first_storage;
        v.constant = v.own_copy ? t.detach().clone() : t.detach();
        v.version = v.constant.storage()->version();
    }
    constants[&impl] = int(values.size());
    keep.push_back(t);
    values.push_back(std::move(v));
    return int(values.size()) - 1;
}

template <class T>
void record_op(OpDesc d, const std::vector<TensorT<T>>& in, const std::vector<TensorT<T>>& out, Replay<T> f) {
    Trace<T>* tr = active<T>();
    if (!tr || !tracing()) return;
    TraceInstr<T> ins;
    for (auto& t : in) ins.in.push_back(tr->value_of(t, d.name));
    for (auto& t : out) {
        TraceValue<T> v;
        v.kind = ValueKind::Op;
        v.shape = t.shape();
        v.instr = int(tr->instrs.size());
        ins.out.push_back(int(tr->values.size()));
        t.impl_ptr()->trace_epoch = tr->epoch;
        t.impl_ptr()->trace_value = tr->values.size();
        t.impl_ptr()->factory_constant = false;
        tr->values.push_back(std::move(v));
    }
    ins.desc = std::move(d);
    ins.fn = std::move(f);
    tr->instrs.push_back(std::move(ins));
}

#define TT_INST(T)                                                                                          \
    template struct Trace<T>;                                                                               \
    template class TraceScope<T>;                                                                           \
    template void record_op<T>(OpDesc, const std::vector<TensorT<T>>&, const std::vector<TensorT<T>>&, Replay<T>);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt::detail
