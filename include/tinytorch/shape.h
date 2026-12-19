#pragma once
// Shapes, strides and broadcasting rules (NumPy semantics).

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace tt {

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>;

// Number of elements (1 for a 0-d shape).
int64_t numel(const Shape& shape);

// Row-major (C order) strides for `shape`, in elements.
Strides contiguous_strides(const Shape& shape);

// True if (shape, strides) describes a dense row-major block.
bool is_contiguous(const Shape& shape, const Strides& strides);

// Result shape of broadcasting a with b; throws tt::Error if incompatible.
Shape broadcast_shapes(const Shape& a, const Shape& b);

// Strides that view a tensor of (shape, strides) as `target` by broadcasting
// (size-1 and missing leading dimensions get stride 0). No data moves.
Strides broadcast_strides(const Shape& shape, const Strides& strides, const Shape& target);

// Wraps negative dims (-1 = last); throws if out of range.
int64_t normalize_dim(int64_t dim, int64_t ndim);

// Strides for viewing (shape, strides) as `new_shape` without copying, or an
// empty optional-like result (returns false) if the memory layout forbids it.
bool view_strides(const Shape& shape, const Strides& strides, const Shape& new_shape, Strides& out);

// Resolves a single -1 entry in a reshape target.
Shape infer_shape(Shape target, int64_t numel);

std::string to_string(const Shape& shape);

}  // namespace tt
