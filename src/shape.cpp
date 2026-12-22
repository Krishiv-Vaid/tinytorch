#include "tinytorch/shape.h"

#include <algorithm>
#include <sstream>

#include "tinytorch/error.h"

namespace tt {

int64_t numel(const Shape& shape) {
    int64_t n = 1;
    for (int64_t s : shape) {
        // Zero wins over overflow: [2^40, 2^40, 0] is a valid empty shape.
        if (s == 0) return 0;
        if (n > 0 && __builtin_mul_overflow(n, s, &n)) n = -1;
    }
    TT_CHECK(n >= 0, "shape ", to_string(shape), " has more than 2^63 - 1 elements or a negative size");
    return n;
}

Strides contiguous_strides(const Shape& shape) {
    Strides st(shape.size());
    int64_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        st[i] = acc;
        // Only an empty shape can overflow here (numel() rejects the others),
        // and its strides are never used to form an address.
        if (__builtin_mul_overflow(acc, std::max<int64_t>(shape[i], 1), &acc)) acc = 0;
    }
    return st;
}

bool is_contiguous(const Shape& shape, const Strides& strides) {
    int64_t expected = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] == 1) continue;  // stride of a size-1 dim is irrelevant
        if (strides[i] != expected) return false;
        expected *= shape[i];
    }
    return true;
}

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    const size_t n = std::max(a.size(), b.size());
    Shape out(n);
    for (size_t i = 0; i < n; ++i) {
        const int64_t da = i < n - a.size() ? 1 : a[i - (n - a.size())];
        const int64_t db = i < n - b.size() ? 1 : b[i - (n - b.size())];
        TT_CHECK(da == db || da == 1 || db == 1, "shapes ", to_string(a), " and ", to_string(b),
                 " cannot be broadcast together");
        out[i] = da == 1 ? db : da;
    }
    return out;
}

Strides broadcast_strides(const Shape& shape, const Strides& strides, const Shape& target) {
    TT_CHECK(shape.size() <= target.size(), "cannot broadcast ", to_string(shape), " to ",
             to_string(target));
    Strides out(target.size(), 0);
    const size_t lead = target.size() - shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
        const int64_t s = shape[i], t = target[lead + i];
        TT_CHECK(s == t || s == 1, "cannot broadcast ", to_string(shape), " to ", to_string(target));
        out[lead + i] = (s == 1 && t != 1) ? 0 : strides[i];
    }
    return out;
}

bool has_internal_overlap(const Shape& shape, const Strides& strides) {
    // Sort dims by |stride|; indices cannot collide if every stride steps past
    // everything the smaller-stride dims can reach. View ops only ever produce
    // layouts for which this sufficient condition is also necessary.
    std::vector<std::pair<int64_t, int64_t>> dims;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == 0) return false;
        if (shape[i] > 1) dims.emplace_back(strides[i] < 0 ? -strides[i] : strides[i], shape[i]);
    }
    std::sort(dims.begin(), dims.end());
    int64_t reach = 0;
    for (auto [st, n] : dims) {
        if (st <= reach) return true;
        reach += st * (n - 1);
    }
    return false;
}

int64_t normalize_dim(int64_t dim, int64_t ndim) {
    const int64_t lo = -std::max<int64_t>(ndim, 1), hi = std::max<int64_t>(ndim, 1) - 1;
    TT_CHECK(dim >= lo && dim <= hi, "dimension ", dim, " out of range for a ", ndim, "-d tensor");
    return dim < 0 ? dim + std::max<int64_t>(ndim, 1) : dim;
}

// Splits the old shape into chunks that are each contiguous in memory and
// matches them against groups of new dims (the algorithm PyTorch uses).
bool view_strides(const Shape& shape, const Strides& strides, const Shape& new_shape, Strides& out) {
    out.assign(new_shape.size(), 0);
    const int64_t n = numel(shape);
    if (n == 0 || shape.empty()) {
        out = contiguous_strides(new_shape);
        return true;
    }
    int64_t view_d = static_cast<int64_t>(new_shape.size()) - 1;
    int64_t chunk_base_stride = strides.back();
    int64_t tensor_numel = 1, view_numel = 1;
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
        tensor_numel *= shape[d];
        if (d == 0 || (shape[d - 1] != 1 && strides[d - 1] != tensor_numel * chunk_base_stride)) {
            while (view_d >= 0 && (view_numel < tensor_numel || new_shape[view_d] == 1)) {
                out[view_d] = view_numel * chunk_base_stride;
                view_numel *= new_shape[view_d];
                --view_d;
            }
            if (view_numel != tensor_numel) return false;
            if (d > 0) {
                chunk_base_stride = strides[d - 1];
                tensor_numel = 1;
                view_numel = 1;
            }
        }
    }
    return view_d == -1;
}

Shape infer_shape(Shape target, int64_t n) {
    int64_t known = 1, infer = -1;
    for (size_t i = 0; i < target.size(); ++i) {
        if (target[i] == -1) {
            TT_CHECK(infer < 0, "only one dimension can be -1 in ", to_string(target));
            infer = static_cast<int64_t>(i);
        } else {
            TT_CHECK(target[i] >= 0, "invalid size ", target[i], " in ", to_string(target));
            TT_CHECK(!__builtin_mul_overflow(known, target[i], &known), "shape ", to_string(target), " overflows");
        }
    }
    if (infer >= 0) {
        TT_CHECK(known != 0 && n % known == 0, "shape ", to_string(target), " is invalid for ", n,
                 " elements");
        target[infer] = n / known;
    }
    TT_CHECK(numel(target) == n, "shape ", to_string(target), " is invalid for ", n, " elements");
    return target;
}

std::string to_string(const Shape& shape) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < shape.size(); ++i) os << (i ? ", " : "") << shape[i];
    os << ']';
    return os.str();
}

}  // namespace tt
