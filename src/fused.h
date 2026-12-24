#pragma once
// Internal: a fused group of elementwise ops, evaluated a cache-sized block at a
// time so that intermediates live in registers' worth of L1 instead of tensors.

#include <vector>

#include "op_hooks.h"

namespace tt::detail {

enum class StepKind { None, Abs, Relu, LeakyRelu, Clamp };

template <class T>
struct FusedOp {
    OpCode code = OpCode::Other;
    StepKind step = StepKind::None;
    T s0 = 0, s1 = 0;
    int src[3] = {-1, -1, -1};  // slots
    int dst = -1;               // slot
};

// Slots [0, inputs) are the operands; the rest are block buffers. A buffer may be
// reused once its value is dead.
template <class T>
struct FusedProgram {
    Shape shape;
    int inputs = 0, slots = 0;
    std::vector<FusedOp<T>> ops;
    std::vector<int> outputs;  // slots, each written once and never reused
    std::vector<TensorT<T>> run(const std::vector<TensorT<T>>& in) const;
};

bool fusible(OpCode c);
StepKind step_kind(const OpDesc& d);

// One op over n elements. dst may equal a source exactly, not overlap otherwise.
template <class T>
using BlockKernel = void (*)(const FusedOp<T>& op, int64_t n, const T* a, const T* b, const T* c, T* dst);
template <class T>
BlockKernel<T> block_kernel();

}  // namespace tt::detail
