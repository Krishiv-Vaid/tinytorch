#pragma once
// Differentiable operations. Every function records its backward pass when grad
// mode is on and an input requires grad. Binary elementwise ops broadcast with
// NumPy rules; their gradients are summed back to each input's shape.
// All functions are instantiated for TensorT<float> and TensorT<double>.

#include <array>
#include <cstdint>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

#include "tinytorch/tensor.h"

namespace tt {

// ---- elementwise binary (broadcasting)
template <class T> TensorT<T> add(const TensorT<T>& a, const TensorT<T>& b);
template <class T> TensorT<T> sub(const TensorT<T>& a, const TensorT<T>& b);
template <class T> TensorT<T> mul(const TensorT<T>& a, const TensorT<T>& b);
template <class T> TensorT<T> div(const TensorT<T>& a, const TensorT<T>& b);
template <class T> TensorT<T> maximum(const TensorT<T>& a, const TensorT<T>& b);
template <class T> TensorT<T> minimum(const TensorT<T>& a, const TensorT<T>& b);

// ---- tensor-scalar
template <class T> TensorT<T> add_scalar(const TensorT<T>& a, T s);
template <class T> TensorT<T> mul_scalar(const TensorT<T>& a, T s);
template <class T> TensorT<T> rsub_scalar(const TensorT<T>& a, T s);  // s - a
template <class T> TensorT<T> rdiv_scalar(const TensorT<T>& a, T s);  // s / a
template <class T> TensorT<T> pow(const TensorT<T>& a, T exponent);

// ---- elementwise unary
template <class T> TensorT<T> neg(const TensorT<T>& a);
template <class T> TensorT<T> exp(const TensorT<T>& a);
template <class T> TensorT<T> log(const TensorT<T>& a);
template <class T> TensorT<T> sqrt(const TensorT<T>& a);
template <class T> TensorT<T> abs(const TensorT<T>& a);
template <class T> TensorT<T> square(const TensorT<T>& a);
template <class T> TensorT<T> sin(const TensorT<T>& a);
template <class T> TensorT<T> cos(const TensorT<T>& a);
template <class T> TensorT<T> relu(const TensorT<T>& a);
template <class T> TensorT<T> leaky_relu(const TensorT<T>& a, T negative_slope = T(0.01));
template <class T> TensorT<T> gelu(const TensorT<T>& a);  // tanh approximation
template <class T> TensorT<T> silu(const TensorT<T>& a);
template <class T> TensorT<T> sigmoid(const TensorT<T>& a);
template <class T> TensorT<T> tanh(const TensorT<T>& a);
template <class T> TensorT<T> clamp(const TensorT<T>& a, T lo, T hi);

// ---- reductions
template <class T> TensorT<T> sum(const TensorT<T>& a);
template <class T> TensorT<T> sum(const TensorT<T>& a, const std::vector<int64_t>& dims, bool keepdim = false);
template <class T> TensorT<T> mean(const TensorT<T>& a);
template <class T> TensorT<T> mean(const TensorT<T>& a, const std::vector<int64_t>& dims, bool keepdim = false);
// Population variance (divides by N) unless `unbiased`.
template <class T> TensorT<T> var(const TensorT<T>& a, const std::vector<int64_t>& dims, bool keepdim = false, bool unbiased = false);
template <class T> TensorT<T> max(const TensorT<T>& a);
template <class T> TensorT<T> max(const TensorT<T>& a, int64_t dim, bool keepdim = false);
template <class T> TensorT<T> min(const TensorT<T>& a, int64_t dim, bool keepdim = false);
template <class T> TensorT<T> argmax(const TensorT<T>& a, int64_t dim, bool keepdim = false);
// Same as argmax, as exact integers in row-major order of the remaining dims.
template <class T> std::vector<int64_t> argmax_indices(const TensorT<T>& a, int64_t dim);
template <class T> TensorT<T> logsumexp(const TensorT<T>& a, int64_t dim, bool keepdim = false);
// Sums `a` down to `shape` (the inverse of broadcasting `shape` up to a.shape()).
template <class T> TensorT<T> sum_to(const TensorT<T>& a, const Shape& shape);

// ---- joining
template <class T> TensorT<T> cat(const std::vector<TensorT<T>>& tensors, int64_t dim = 0);
template <class T> TensorT<T> stack(const std::vector<TensorT<T>>& tensors, int64_t dim = 0);
// Elementwise select: cond != 0 ? a : b (cond is not differentiated).
template <class T> TensorT<T> where(const TensorT<T>& cond, const TensorT<T>& a, const TensorT<T>& b);

// ---- linear algebra
// NumPy matmul: 1-d x 1-d dot, 2-d x 2-d, and batched with broadcast batch dims.
// Transposed or otherwise strided operands are read in place (no copy).
template <class T> TensorT<T> matmul(const TensorT<T>& a, const TensorT<T>& b);
// x @ weight^T + bias, weight is [out, in].
template <class T> TensorT<T> linear(const TensorT<T>& x, const TensorT<T>& weight, const TensorT<T>& bias = {});

// ---- neural-network functions
template <class T> TensorT<T> softmax(const TensorT<T>& a, int64_t dim);
template <class T> TensorT<T> log_softmax(const TensorT<T>& a, int64_t dim);
// Mean cross-entropy of logits [N, C] against class indices [N].
template <class T> TensorT<T> cross_entropy(const TensorT<T>& logits, const std::vector<int64_t>& targets, T label_smoothing = T(0));
// Mean negative log-likelihood of log-probabilities [N, C].
template <class T> TensorT<T> nll_loss(const TensorT<T>& log_probs, const std::vector<int64_t>& targets);
template <class T> TensorT<T> mse_loss(const TensorT<T>& pred, const TensorT<T>& target);
template <class T> TensorT<T> binary_cross_entropy_with_logits(const TensorT<T>& logits, const TensorT<T>& target);
template <class T> TensorT<T> dropout(const TensorT<T>& a, T p, bool training);
// Normalizes over the last dimension; weight and bias are [D] (optional).
template <class T> TensorT<T> layer_norm(const TensorT<T>& x, const TensorT<T>& weight, const TensorT<T>& bias, T eps = T(1e-5));
// x * weight / sqrt(mean(x^2) + eps) over the last dimension; weight is [D] (optional).
template <class T> TensorT<T> rms_norm(const TensorT<T>& x, const TensorT<T>& weight, T eps = T(1e-6));
// x [N, C, H, W], weight [O, C, kh, kw], bias [O] (optional).
template <class T> TensorT<T> conv2d(const TensorT<T>& x, const TensorT<T>& weight, const TensorT<T>& bias = {}, int64_t stride = 1, int64_t padding = 0);
struct Conv2dOptions {
    std::array<int64_t, 2> stride{1, 1}, padding{0, 0}, dilation{1, 1};  // {height, width}
    int64_t groups = 1;  // weight is [O, C / groups, kh, kw]; groups == C is a depthwise convolution
};
template <class T> TensorT<T> conv2d(const TensorT<T>& x, const TensorT<T>& weight, const TensorT<T>& bias, const Conv2dOptions& opt);
// The adjoints of conv2d in its input (of shape x_shape) and in its weight; y has the
// shape of a conv2d output. Differentiable to any order: see ops_conv.cpp.
template <class T> TensorT<T> conv2d_input_grad(const TensorT<T>& y, const TensorT<T>& weight, const Shape& x_shape, const Conv2dOptions& opt = {});
template <class T> TensorT<T> conv2d_weight_grad(const TensorT<T>& x, const TensorT<T>& y, const Shape& weight_shape, const Conv2dOptions& opt = {});
// Transposed convolution; weight is [in, out / groups, kh, kw] as in PyTorch.
template <class T> TensorT<T> conv_transpose2d(const TensorT<T>& x, const TensorT<T>& weight, const TensorT<T>& bias = {}, const Conv2dOptions& opt = {}, std::array<int64_t, 2> output_padding = {0, 0});
// x [N, C, L], weight [O, C / groups, k].
template <class T> TensorT<T> conv1d(const TensorT<T>& x, const TensorT<T>& weight, const TensorT<T>& bias = {}, int64_t stride = 1, int64_t padding = 0, int64_t dilation = 1, int64_t groups = 1);
template <class T> TensorT<T> max_pool2d(const TensorT<T>& x, int64_t kernel, int64_t stride = 0);
template <class T> TensorT<T> avg_pool2d(const TensorT<T>& x, int64_t kernel, int64_t stride = 0);
// Rows of weight [V, D] for each index; result is [indices.size(), D].
template <class T> TensorT<T> embedding(const TensorT<T>& weight, const std::vector<int64_t>& indices);
// Rotary position embedding of x [..., T, D] (D even). Row t is rotated by angles
// (offset + t) * base^(-2i/D), pairing element i with i + D/2 (the Hugging Face
// Llama layout). Angles are cached per (D, base).
template <class T> TensorT<T> rotary(const TensorT<T>& x, int64_t offset = 0, double base = 10000.0);

struct AttentionOptions {
    // Query i may only attend to keys j <= i + (Tk - Tq), so with a KV cache the
    // queries are the last Tq positions.
    bool causal = false;
    int64_t query_block = 64, key_block = 256;  // tile sizes (results do not depend on them beyond rounding)
};
// Exact scaled dot-product attention softmax(q k^T / sqrt(D)) v.
//   q [B, H, Tq, D]; k, v [B, Hkv, Tk, D] with Hkv dividing H (grouped-query).
//   key_mask [B, Tk] (optional): 0 hides a key. A query that can see no key gets 0.
// The score matrix is never formed: tiles of queries and keys stream through an
// online softmax (running maximum, sum and output per query), so the extra
// memory is O(T), not O(T^2), and backward recomputes each tile of probabilities.
// Follows FlashAttention (Dao et al., 2022), with cache-sized tiles for CPUs.
template <class T> TensorT<T> attention(const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const AttentionOptions& opt = {}, const TensorT<T>& key_mask = {});
// The textbook version, built from matmul and softmax; keeps the T x T matrix.
template <class T> TensorT<T> attention_reference(const TensorT<T>& q, const TensorT<T>& k, const TensorT<T>& v, const AttentionOptions& opt = {}, const TensorT<T>& key_mask = {});
// zeros([rows, D]) with out[indices[i]] += src[i]: the adjoint of embedding.
template <class T> TensorT<T> index_add_rows(const TensorT<T>& src, const std::vector<int64_t>& indices, int64_t rows);

// ---- indexing, layout and ordering (ops_index.cpp). Index lists are row-major int64.
// out[i][j][k] = a[index[i][j][k]][j][k] for dim 0, etc. (torch.gather).
template <class T> TensorT<T> gather(const TensorT<T>& a, int64_t dim, const std::vector<int64_t>& index, const Shape& index_shape);
// zeros(shape) with src added at the positions gather would read.
template <class T> TensorT<T> scatter_add(const Shape& shape, int64_t dim, const std::vector<int64_t>& index, const TensorT<T>& src);
template <class T> TensorT<T> index_select(const TensorT<T>& a, int64_t dim, const std::vector<int64_t>& index);
// 1-d tensor of the elements where mask (same shape) is nonzero, in row-major order.
template <class T> TensorT<T> masked_select(const TensorT<T>& a, const TensorT<T>& mask);
template <class T> TensorT<T> masked_fill(const TensorT<T>& a, const TensorT<T>& mask, T value);
// Constant padding; {before, after} pairs for each dim, first dim first.
template <class T> TensorT<T> pad(const TensorT<T>& a, const std::vector<std::pair<int64_t, int64_t>>& padding, T value = T(0));
template <class T> std::vector<TensorT<T>> split(const TensorT<T>& a, int64_t size, int64_t dim = 0);
template <class T> std::vector<TensorT<T>> chunk(const TensorT<T>& a, int64_t chunks, int64_t dim = 0);
template <class T> TensorT<T> repeat(const TensorT<T>& a, const std::vector<int64_t>& repeats);
template <class T> TensorT<T> cumsum(const TensorT<T>& a, int64_t dim);
template <class T> TensorT<T> tril(const TensorT<T>& a, int64_t diagonal = 0);
template <class T> TensorT<T> triu(const TensorT<T>& a, int64_t diagonal = 0);
template <class T> struct SortResult { TensorT<T> values; std::vector<int64_t> indices; };
// Stable sort along dim; NaNs last in ascending order. Values are differentiable.
template <class T> SortResult<T> sort(const TensorT<T>& a, int64_t dim = -1, bool descending = false);
template <class T> SortResult<T> topk(const TensorT<T>& a, int64_t k, int64_t dim = -1);
// Einstein summation over any number of operands: "bij,bjk->bik", "ii->i", "ij->".
// Pairs are contracted left to right with matmul. No ellipsis.
template <class T> TensorT<T> einsum(const std::string& equation, const std::vector<TensorT<T>>& operands);

// ---- comparison helpers (not differentiable)
template <class T> bool allclose(const TensorT<T>& a, const TensorT<T>& b, double rtol = 1e-5, double atol = 1e-8);
template <class T> T max_abs_diff(const TensorT<T>& a, const TensorT<T>& b);

// ---- operators
template <class T> TensorT<T> operator+(const TensorT<T>& a, const TensorT<T>& b) { return add(a, b); }
template <class T> TensorT<T> operator-(const TensorT<T>& a, const TensorT<T>& b) { return sub(a, b); }
template <class T> TensorT<T> operator*(const TensorT<T>& a, const TensorT<T>& b) { return mul(a, b); }
template <class T> TensorT<T> operator/(const TensorT<T>& a, const TensorT<T>& b) { return div(a, b); }
template <class T> TensorT<T> operator-(const TensorT<T>& a) { return neg(a); }

template <class S>
concept Scalar = std::is_arithmetic_v<S>;

template <class T, Scalar S> TensorT<T> operator+(const TensorT<T>& a, S s) { return add_scalar(a, T(s)); }
template <class T, Scalar S> TensorT<T> operator+(S s, const TensorT<T>& a) { return add_scalar(a, T(s)); }
template <class T, Scalar S> TensorT<T> operator-(const TensorT<T>& a, S s) { return add_scalar(a, T(-s)); }
template <class T, Scalar S> TensorT<T> operator-(S s, const TensorT<T>& a) { return rsub_scalar(a, T(s)); }
template <class T, Scalar S> TensorT<T> operator*(const TensorT<T>& a, S s) { return mul_scalar(a, T(s)); }
template <class T, Scalar S> TensorT<T> operator*(S s, const TensorT<T>& a) { return mul_scalar(a, T(s)); }
template <class T, Scalar S> TensorT<T> operator/(const TensorT<T>& a, S s) { return mul_scalar(a, T(1) / T(s)); }
template <class T, Scalar S> TensorT<T> operator/(S s, const TensorT<T>& a) { return rdiv_scalar(a, T(s)); }

}  // namespace tt
