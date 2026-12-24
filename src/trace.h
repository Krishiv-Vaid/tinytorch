#pragma once
// Internal: the raw recording made while a function runs under capture.
// compile.cpp turns it into an optimised program.

#include <string>
#include <unordered_map>
#include <vector>

#include "op_hooks.h"

namespace tt::detail {

enum class ValueKind {
    Input,
    Constant,  // existed before the capture, or came from a factory function
    Op,
    Unknown,  // computed during the capture by something that is not a traced op
};

template <class T>
struct TraceValue {
    ValueKind kind = ValueKind::Unknown;
    Shape shape;
    TensorT<T> constant;
    uint64_t version = 0;     // of the constant's storage when captured
    bool own_copy = false;    // constant is a private copy
    int instr = -1;           // producer, if Op
    std::string used_by;      // first consumer, for error messages about Unknown
};

template <class T>
struct TraceInstr {
    OpDesc desc;
    std::vector<int> in, out;
    Replay<T> fn;
};

template <class T>
struct Trace {
    uint64_t epoch = 0;          // tags the tensors of this trace
    uint64_t first_storage = 0;  // storages with smaller ids predate the capture
    std::vector<TraceValue<T>> values;
    std::vector<TraceInstr<T>> instrs;
    std::unordered_map<const void*, int> constants;  // TensorImpl -> value
    std::vector<TensorT<T>> keep;                    // keeps those keys from being reused

    int value_of(const TensorT<T>& t, const char* consumer);
};

// Records ops on this thread into `trace` while alive.
template <class T>
class TraceScope {
public:
    explicit TraceScope(Trace<T>& trace);
    ~TraceScope();
    TraceScope(const TraceScope&) = delete;
    TraceScope& operator=(const TraceScope&) = delete;
    // A handle on x that stands for a new input of the trace.
    TensorT<T> input(const TensorT<T>& x);

private:
    Trace<T>& trace_;
};

}  // namespace tt::detail
