#include "fused.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "gemm_kernels.h"
#include "instantiate.h"
#include "ops_common.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define TT_FUSED_X86 1
#endif
#if defined(__GNUC__) || defined(__clang__)
#define TT_INLINE inline __attribute__((always_inline))
#else
#define TT_INLINE inline
#endif

namespace tt::detail {

bool fusible(OpCode c) { return c != OpCode::Other && c != OpCode::View && c != OpCode::Sum; }

StepKind step_kind(const OpDesc& d) {
    if (d.code != OpCode::Step) return StepKind::None;
    if (d.key == "abs") return StepKind::Abs;
    if (d.key == "relu") return StepKind::Relu;
    if (d.key == "leaky_relu") return StepKind::LeakyRelu;
    TT_CHECK(d.key == "clamp", "unknown step function ", d.key);
    return StepKind::Clamp;
}

namespace {

// The scalar formulas are those of ops_elementwise.cpp, so that a fused group
// returns the same bits as the ops it replaces (tests/test_compile.cpp checks).
template <class T>
TT_INLINE void run_op(const FusedOp<T>& op, int64_t n, const T* a, const T* b, const T* c, T* y) {
    const T s = op.s0, s1 = op.s1;
#define TT_LOOP(expr) \
    for (int64_t i = 0; i < n; ++i) y[i] = (expr); \
    return
    switch (op.code) {
        case OpCode::Add: TT_LOOP(a[i] + b[i]);
        case OpCode::Sub: TT_LOOP(a[i] - b[i]);
        case OpCode::Mul: TT_LOOP(a[i] * b[i]);
        case OpCode::Div: TT_LOOP(a[i] / b[i]);
        case OpCode::Max: TT_LOOP(((a[i] >= b[i]) | (a[i] != a[i])) ? a[i] : b[i]);
        case OpCode::Min: TT_LOOP(((a[i] <= b[i]) | (a[i] != a[i])) ? a[i] : b[i]);
        case OpCode::Where: TT_LOOP(a[i] != T(0) ? b[i] : c[i]);
        case OpCode::AddS: TT_LOOP(a[i] + s);
        case OpCode::MulS: TT_LOOP(a[i] * s);
        case OpCode::RsubS: TT_LOOP(s - a[i]);
        case OpCode::RdivS: TT_LOOP(s / a[i]);
        case OpCode::ClampS: TT_LOOP(a[i] < s ? s : (a[i] > s1 ? s1 : a[i]));
        case OpCode::Neg: TT_LOOP(-a[i]);
        case OpCode::Sqrt: TT_LOOP(std::sqrt(a[i]));
        case OpCode::Abs: TT_LOOP(std::abs(a[i]));
        case OpCode::Square: TT_LOOP(a[i] * a[i]);
        case OpCode::Relu: TT_LOOP(a[i] > T(0) ? a[i] : T(0));
        case OpCode::LeakyRelu: TT_LOOP(a[i] > T(0) ? a[i] : s * a[i]);
        case OpCode::Step:
            switch (op.step) {
                case StepKind::Abs: TT_LOOP(a[i] > T(0) ? T(1) : (a[i] < T(0) ? T(-1) : T(0)));
                case StepKind::Relu: TT_LOOP(a[i] > T(0) ? T(1) : T(0));
                case StepKind::LeakyRelu: TT_LOOP(a[i] > T(0) ? T(1) : s);
                default: TT_LOOP(((a[i] >= s) & (a[i] <= s1)) ? T(1) : T(0));
            }
        default: return;  // handled by run_math
    }
#undef TT_LOOP
}

// Functions that call libm or the vectorised float kernels. False if not one of them.
template <class T>
bool run_math(const FusedOp<T>& op, int64_t n, const T* x, T* y) {
    if constexpr (std::is_same_v<T, float>) {
        const auto& k = vec::kernels();
        switch (op.code) {
            case OpCode::Exp: k.exp(n, x, y); return true;
            case OpCode::Tanh: k.tanh(n, x, y); return true;
            case OpCode::Sigmoid: k.sigmoid(n, x, y); return true;
            case OpCode::Gelu: k.gelu(n, x, y); return true;
            case OpCode::Silu: k.silu(n, x, y); return true;
            default: break;
        }
    }
    auto each = [&](auto f) {
        for (int64_t i = 0; i < n; ++i) y[i] = f(x[i]);
        return true;
    };
    const T e = op.s0;
    switch (op.code) {
        case OpCode::PowS: return e == T(0) ? each([](T) { return T(1); }) : each([e](T v) { return std::pow(v, e); });
        case OpCode::Log: return each([](T v) { return std::log(v); });
        case OpCode::Sin: return each([](T v) { return std::sin(v); });
        case OpCode::Cos: return each([](T v) { return std::cos(v); });
        case OpCode::Exp: return each([](T v) { return std::exp(v); });
        case OpCode::Tanh: return each([](T v) { return std::tanh(v); });
        case OpCode::Sigmoid:
            return each([](T v) {
                if (v >= T(0)) return T(1) / (T(1) + std::exp(-v));
                const T u = std::exp(v);
                return u / (T(1) + u);
            });
        case OpCode::Silu: return each([](T v) { return v / (T(1) + std::exp(-v)); });
        case OpCode::Gelu:
            return each([](T v) {
                const T u = T(0.7978845608028654) * (v + T(0.044715) * v * v * v);
                return T(0.5) * v * (T(1) + (T(1) - T(2) / (std::exp(T(2) * u) + T(1))));
            });
        default: return false;
    }
}

#define TT_DEFINE(NS, ATTR)                                                                                            \
    namespace NS {                                                                                                     \
    ATTR void f32(const FusedOp<float>& op, int64_t n, const float* a, const float* b, const float* c, float* y) {      \
        run_op(op, n, a, b, c, y);                                                                                     \
    }                                                                                                                  \
    ATTR void f64(const FusedOp<double>& op, int64_t n, const double* a, const double* b, const double* c, double* y) { \
        run_op(op, n, a, b, c, y);                                                                                     \
    }                                                                                                                  \
    }
TT_DEFINE(baseline, )
#if TT_FUSED_X86
TT_DEFINE(avx2, __attribute__((target("avx2"))))
TT_DEFINE(avx512, __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl"))))
#endif

int isa_level() {
#if TT_FUSED_X86
    static const int level = cpu_has_avx512f() && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw") &&
                                     __builtin_cpu_supports("avx512vl")
                                 ? 2
                                 : (cpu_has_avx2_fma() ? 1 : 0);
    return level;
#else
    return 0;
#endif
}

// An operand as the block loop sees it: dims merged where the memory is regular.
template <class T>
struct Operand {
    const T* p = nullptr;
    bool dense = false;  // element i of the block is p[i]
    Shape shape;
    Strides stride;

    Operand(const TensorT<T>& t, const Shape& s) : p(t.data()) {
        const Strides full = broadcast_strides(t.shape(), t.strides(), s);
        for (size_t d = 0; d < s.size(); ++d) {
            if (s[d] == 1) continue;
            if (!shape.empty() && stride.back() == full[d] * s[d]) {
                shape.back() *= s[d];
                stride.back() = full[d];
            } else {
                shape.push_back(s[d]);
                stride.push_back(full[d]);
            }
        }
        dense = shape.empty() || (shape.size() == 1 && stride[0] == 1);
    }
    // Copies elements [b, e) of the broadcast operand into out.
    void gather(int64_t b, int64_t e, T* out) const {
        const size_t nd = shape.size();
        if (nd == 0) return std::fill(out, out + (e - b), *p);
        while (b < e) {
            int64_t rest = b, at = 0;
            const int64_t inner = rest % shape[nd - 1];
            rest /= shape[nd - 1];
            for (size_t d = nd - 1; d-- > 0;) {
                at += rest % shape[d] * stride[d];
                rest /= shape[d];
            }
            const int64_t n = std::min(e - b, shape[nd - 1] - inner), st = stride[nd - 1];
            const T* q = p + at + inner * st;
            if (st == 0) std::fill(out, out + n, *q);
            else if (st == 1) std::copy(q, q + n, out);
            else
                for (int64_t i = 0; i < n; ++i) out[i] = q[i * st];
            out += n;
            b += n;
        }
    }
};

constexpr int64_t kBlockBytes = 2048;  // about 16 live buffers fit in a 32 KiB L1

}  // namespace

template <>
BlockKernel<float> block_kernel<float>() {
#if TT_FUSED_X86
    if (isa_level() == 2) return avx512::f32;
    if (isa_level() == 1) return avx2::f32;
#endif
    return baseline::f32;
}
template <>
BlockKernel<double> block_kernel<double>() {
#if TT_FUSED_X86
    if (isa_level() == 2) return avx512::f64;
    if (isa_level() == 1) return avx2::f64;
#endif
    return baseline::f64;
}

template <class T>
std::vector<TensorT<T>> FusedProgram<T>::run(const std::vector<TensorT<T>>& in) const {
    TT_CHECK(int(in.size()) == inputs, "fused: wrong number of operands");
    std::vector<Operand<T>> operand;
    for (auto& t : in) operand.emplace_back(t, shape);
    std::vector<TensorT<T>> out;
    // Outputs are written straight into their tensor unless the memory planner
    // placed one on top of a dying input, which later ops of the block may still read.
    std::vector<char> direct;
    for (size_t i = 0; i < outputs.size(); ++i) {
        out.push_back(TensorT<T>::empty(shape));
        bool shared = false;
        for (auto& t : in) shared |= t.storage()->data() == out.back().storage()->data();
        direct.push_back(!shared);
    }
    const BlockKernel<T> kernel = block_kernel<T>();
    const int64_t block = kBlockBytes / int64_t(sizeof(T)), n = numel(shape);
    const int64_t blocks = (n + block - 1) / block, grain = std::max<int64_t>(1, 64 / int64_t(ops.size() + 1));
    parallel_for(0, blocks, grain, [&](int64_t b0, int64_t b1) {
        ScratchMark scratch;
        std::vector<T*> buf(static_cast<size_t>(slots));
        std::vector<const T*> at(static_cast<size_t>(slots));
        for (T*& p : buf) p = scratch.arena().template allocate_array<T>(size_t(block));
        for (size_t s = 0; s < operand.size(); ++s)
            if (operand[s].shape.empty()) std::fill_n(buf[s], block, *operand[s].p);
        for (int64_t bl = b0; bl < b1; ++bl) {
            const int64_t b = bl * block, e = std::min(n, b + block);
            for (size_t s = 0; s < size_t(slots); ++s) at[s] = buf[s];
            for (size_t s = 0; s < operand.size(); ++s) {
                if (operand[s].shape.empty()) continue;
                if (operand[s].dense) at[s] = operand[s].p + b;
                else operand[s].gather(b, e, buf[s]);
            }
            for (size_t i = 0; i < out.size(); ++i)
                if (direct[i]) at[size_t(outputs[i])] = out[i].data() + b;
            for (auto& op : ops) {
                T* y = const_cast<T*>(at[size_t(op.dst)]);
                const T* a = at[size_t(op.src[0])];
                if (run_math(op, e - b, a, y)) continue;
                kernel(op, e - b, a, op.src[1] >= 0 ? at[size_t(op.src[1])] : nullptr, op.src[2] >= 0 ? at[size_t(op.src[2])] : nullptr, y);
            }
            for (size_t i = 0; i < out.size(); ++i)
                if (!direct[i]) std::copy_n(buf[size_t(outputs[i])], e - b, out[i].data() + b);
        }
    });
    return out;
}

template struct FusedProgram<float>;
template struct FusedProgram<double>;

}  // namespace tt::detail
