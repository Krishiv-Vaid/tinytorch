// Indexing, ordering and layout ops. Nearly all of them are one gather of flat
// row-major indices (detail::take) whose adjoint is a scatter-add
// (detail::put_add); each is the other's backward pass, so every op here is
// differentiable to any order.

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>

#include "instantiate.h"
#include "ops_common.h"

namespace tt {

namespace detail {

// Dense copy (or alias) of a tensor's values, invisible to autograd, tangents and traces.
template <class T>
static TensorT<T> raw_contiguous(const TensorT<T>& a) {
    RawScope raw;
    return a.detach().contiguous();
}

template <class T>
TensorT<T> take(const TensorT<T>& a, const IndexList& idx, const Shape& out_shape) {
    TT_CHECK(numel(out_shape) == int64_t(idx->size()), "take: index count does not match the output shape");
    const TensorT<T> c = raw_contiguous(a);
    TensorT<T> out = TensorT<T>::empty(out_shape);
    const T* src = c.data();
    T* dst = out.data();
    const int64_t* ix = idx->data();
    parallel_for(0, int64_t(idx->size()), 1 << 15, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) dst[i] = ix[i] < 0 ? T(0) : src[ix[i]];
    });
    linear_rule<T>(out, a, [&](const TensorT<T>& t) { return take(t, idx, out_shape); });
    TT_TRACED(T, ({"take", OpCode::Other, 0, 0, make_key(idx.get(), out_shape)}), ({a}), out,
              [idx, out_shape](const auto& x) { return take(x[0], idx, out_shape); });
    if (any_requires_grad<T>({&a})) {
        Shape in = a.shape();
        set_history<T>(out, "TakeBackward", {&a},
                       [idx, in](const TensorT<T>& g) -> Grads<T> { return {put_add(g, idx, in)}; }, true);
    }
    return out;
}

template <class T>
TensorT<T> put_add(const TensorT<T>& g, const IndexList& idx, const Shape& shape) {
    TT_CHECK(g.numel() == int64_t(idx->size()), "put_add: index count does not match the source");
    const TensorT<T> c = raw_contiguous(g);
    TensorT<T> out = TensorT<T>::zeros(shape);
    for (size_t i = 0; i < idx->size(); ++i)
        if ((*idx)[i] >= 0) out.data()[(*idx)[i]] += c.data()[i];
    out.impl_ptr()->factory_constant = false;
    linear_rule<T>(out, g, [&](const TensorT<T>& t) { return put_add(t, idx, shape); });
    TT_TRACED(T, ({"put_add", OpCode::Other, 0, 0, make_key(idx.get(), shape)}), ({g}), out,
              [idx, shape](const auto& x) { return put_add(x[0], idx, shape); });
    if (any_requires_grad<T>({&g})) {
        Shape gs = g.shape();
        set_history<T>(out, "PutAddBackward", {&g},
                       [idx, gs](const TensorT<T>& gg) -> Grads<T> { return {take(gg, idx, gs)}; }, true);
    }
    return out;
}

}  // namespace detail

namespace {

using detail::IndexList;

// Calls f(flat position, multi-index) for every index of `s` in row-major order.
template <class F>
void for_each_index(const Shape& s, const F& f) {
    const int64_t n = numel(s);
    std::vector<int64_t> id(s.size(), 0);
    for (int64_t i = 0; i < n; ++i) {
        f(i, id);
        for (size_t d = s.size(); d-- > 0;) {
            if (++id[d] < s[d]) break;
            id[d] = 0;
        }
    }
}

IndexList gather_positions(const Shape& s, int64_t dim, const std::vector<int64_t>& index, const Shape& ishape) {
    TT_CHECK(ishape.size() == s.size(), "gather: index has ", ishape.size(), " dims, tensor has ", s.size());
    TT_CHECK(numel(ishape) == int64_t(index.size()), "gather: ", index.size(), " indices for shape ", to_string(ishape));
    for (size_t d = 0; d < s.size(); ++d)
        TT_CHECK(int64_t(d) == dim || ishape[d] <= s[d], "gather: index shape ", to_string(ishape), " exceeds ", to_string(s));
    const Strides st = contiguous_strides(s);
    auto out = std::make_shared<std::vector<int64_t>>(index.size());
    for_each_index(ishape, [&](int64_t i, const std::vector<int64_t>& id) {
        const int64_t v = index[size_t(i)];
        TT_CHECK(v >= 0 && v < s[size_t(dim)], "gather: index ", v, " out of range for size ", s[size_t(dim)]);
        int64_t p = 0;
        for (size_t d = 0; d < s.size(); ++d) p += (int64_t(d) == dim ? v : id[d]) * st[d];
        (*out)[size_t(i)] = p;
    });
    return out;
}

}  // namespace

template <class T>
TensorT<T> gather(const TensorT<T>& a, int64_t dim, const std::vector<int64_t>& index, const Shape& ishape) {
    TT_CHECK(a.dim() > 0, "gather: zero-dimensional input");
    return detail::take(a, gather_positions(a.shape(), normalize_dim(dim, a.dim()), index, ishape), ishape);
}

template <class T>
TensorT<T> scatter_add(const Shape& shape, int64_t dim, const std::vector<int64_t>& index, const TensorT<T>& src) {
    return detail::put_add(src, gather_positions(shape, normalize_dim(dim, int64_t(shape.size())), index, src.shape()), shape);
}

template <class T>
TensorT<T> index_select(const TensorT<T>& a, int64_t dim, const std::vector<int64_t>& index) {
    TT_CHECK(a.dim() > 0, "index_select: zero-dimensional input");
    dim = normalize_dim(dim, a.dim());
    for (int64_t v : index) TT_CHECK(v >= 0 && v < a.size(dim), "index_select: index ", v, " out of range for size ", a.size(dim));
    Shape os = a.shape();
    os[size_t(dim)] = int64_t(index.size());
    const Strides st = contiguous_strides(a.shape());
    auto pos = std::make_shared<std::vector<int64_t>>(size_t(numel(os)));
    for_each_index(os, [&](int64_t i, const std::vector<int64_t>& id) {
        int64_t p = 0;
        for (size_t d = 0; d < os.size(); ++d) p += (int64_t(d) == dim ? index[size_t(id[d])] : id[d]) * st[d];
        (*pos)[size_t(i)] = p;
    });
    return detail::take<T>(a, pos, os);
}

template <class T>
TensorT<T> masked_select(const TensorT<T>& a, const TensorT<T>& mask) {
    TT_CHECK(a.shape() == mask.shape(), "masked_select: shapes ", to_string(a.shape()), " and ", to_string(mask.shape()));
    TT_CHECK(!detail::tracing(), "masked_select has a data-dependent shape and cannot be captured in a graph");
    auto pos = std::make_shared<std::vector<int64_t>>();
    const auto m = mask.to_vector();
    for (size_t i = 0; i < m.size(); ++i)
        if (m[i] != T(0)) pos->push_back(int64_t(i));
    const Shape s{int64_t(pos->size())};
    return detail::take<T>(a, pos, s);
}

template <class T>
TensorT<T> masked_fill(const TensorT<T>& a, const TensorT<T>& mask, T value) {
    return where(mask.detach(), TensorT<T>::scalar(value), a);
}

template <class T>
TensorT<T> pad(const TensorT<T>& a, const std::vector<std::pair<int64_t, int64_t>>& padding, T value) {
    TT_CHECK(int64_t(padding.size()) == a.dim(), "pad: expected ", a.dim(), " {before, after} pairs, got ", padding.size());
    Shape os = a.shape();
    for (size_t d = 0; d < os.size(); ++d) {
        TT_CHECK(padding[d].first >= 0 && padding[d].second >= 0, "pad: negative padding");
        TT_CHECK(!__builtin_add_overflow(os[d], padding[d].first, &os[d]) &&
                     !__builtin_add_overflow(os[d], padding[d].second, &os[d]), "pad: padded size overflows");
    }
    const Strides st = contiguous_strides(a.shape());
    auto pos = std::make_shared<std::vector<int64_t>>(size_t(numel(os)));
    for_each_index(os, [&](int64_t i, const std::vector<int64_t>& id) {
        int64_t p = 0;
        for (size_t d = 0; d < os.size() && p >= 0; ++d) {
            const int64_t k = id[d] - padding[d].first;
            p = k < 0 || k >= a.shape()[d] ? -1 : p + k * st[d];
        }
        (*pos)[size_t(i)] = p;
    });
    TensorT<T> out = detail::take<T>(a, pos, os);
    if (value == T(0)) return out;
    TensorT<T> fill = TensorT<T>::zeros(os);
    for (size_t i = 0; i < pos->size(); ++i)
        if ((*pos)[i] < 0) fill.data()[i] = value;
    return add(out, fill);
}

template <class T>
std::vector<TensorT<T>> split(const TensorT<T>& a, int64_t size, int64_t dim) {
    TT_CHECK(size > 0, "split: size must be positive");
    TT_CHECK(a.dim() > 0, "split: zero-dimensional input");
    dim = normalize_dim(dim, a.dim());
    std::vector<TensorT<T>> out;
    const int64_t n = a.size(dim);
    for (int64_t b = 0; b < n || out.empty(); b += size) out.push_back(a.narrow(dim, b, std::min(size, n - b)));
    return out;
}

template <class T>
std::vector<TensorT<T>> chunk(const TensorT<T>& a, int64_t chunks, int64_t dim) {
    TT_CHECK(chunks > 0, "chunk: need at least one chunk");
    return split(a, std::max<int64_t>(1, (a.size(dim) + chunks - 1) / chunks), dim);
}

template <class T>
TensorT<T> repeat(const TensorT<T>& a, const std::vector<int64_t>& reps) {
    TT_CHECK(int64_t(reps.size()) >= a.dim(), "repeat: need at least ", a.dim(), " repeat counts");
    // [r0, s0, r1, s1, ...] view with every r expanded, then merged pairwise.
    Shape base, wide, out;
    const size_t lead = reps.size() - size_t(a.dim());
    for (size_t d = 0; d < reps.size(); ++d) {
        TT_CHECK(reps[d] >= 0, "repeat: negative count");
        const int64_t s = d < lead ? 1 : a.shape()[d - lead];
        base.insert(base.end(), {1, s});
        wide.insert(wide.end(), {reps[d], s});
        out.push_back(0);
        TT_CHECK(!__builtin_mul_overflow(reps[d], s, &out.back()), "repeat: repeated size overflows");
    }
    return a.reshape(base).expand(wide).reshape(out);
}

template <class T>
static TensorT<T> cumsum_dir(const TensorT<T>& a, int64_t dim, bool reverse) {
    const TensorT<T> c = detail::raw_contiguous(a);
    TensorT<T> out = TensorT<T>::empty(a.shape());
    const int64_t n = a.size(dim), st = out.strides()[size_t(dim)];
    const int64_t outer = n ? a.numel() / (n * st) : 0;
    for (int64_t o = 0; o < outer; ++o)
        for (int64_t j = 0; j < st; ++j) {
            const int64_t base = o * n * st + j;
            double acc = 0;
            for (int64_t k = 0; k < n; ++k) {
                const int64_t p = base + (reverse ? n - 1 - k : k) * st;
                acc += double(c.data()[p]);
                out.data()[p] = T(acc);
            }
        }
    detail::linear_rule<T>(out, a, [&](const TensorT<T>& t) { return cumsum_dir(t, dim, reverse); });
    TT_TRACED(T, ({"cumsum", detail::OpCode::Other, 0, 0, detail::make_key(dim, int(reverse))}), ({a}), out,
              [=](const auto& x) { return cumsum_dir(x[0], dim, reverse); });
    if (any_requires_grad<T>({&a}))
        set_history<T>(out, "CumsumBackward", {&a}, [dim, reverse](const TensorT<T>& g) -> detail::Grads<T> {
            return {cumsum_dir(g, dim, !reverse)};
        }, true);
    return out;
}

template <class T>
TensorT<T> cumsum(const TensorT<T>& a, int64_t dim) {
    TT_CHECK(a.dim() > 0, "cumsum: zero-dimensional input");
    return cumsum_dir(a, normalize_dim(dim, a.dim()), false);
}

template <class T>
static TensorT<T> triangle(const TensorT<T>& a, int64_t diag, bool lower) {
    TT_CHECK(a.dim() >= 2, "tril/triu: need at least 2 dims");
    const int64_t m = a.size(-2), n = a.size(-1);
    TensorT<T> mask = TensorT<T>::zeros({m, n});
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) mask.data()[i * n + j] = (lower ? j - i <= diag : j - i >= diag) ? T(1) : T(0);
    return where(mask, a, TensorT<T>::scalar(T(0)));  // not a product: inf * 0 is NaN
}
template <class T>
TensorT<T> tril(const TensorT<T>& a, int64_t d) { return triangle(a, d, true); }
template <class T>
TensorT<T> triu(const TensorT<T>& a, int64_t d) { return triangle(a, d, false); }

template <class T>
static SortResult<T> sorted(const TensorT<T>& a, int64_t k, int64_t dim, bool desc) {
    TT_CHECK(a.dim() > 0, "sort: zero-dimensional input");
    TT_CHECK(!detail::tracing(), "sort/topk choose indices from data and cannot be captured in a graph");
    dim = normalize_dim(dim, a.dim());
    const int64_t n = a.size(dim);
    TT_CHECK(k >= 0 && k <= n, "topk: k = ", k, " for a dimension of size ", n);
    const TensorT<T> c = detail::raw_contiguous(a);
    const int64_t st = c.strides()[size_t(dim)];
    Shape os = a.shape();
    os[size_t(dim)] = k;
    auto pos = std::make_shared<std::vector<int64_t>>(size_t(numel(os)));
    SortResult<T> r;
    r.indices.resize(pos->size());
    const int64_t outer = n ? a.numel() / (n * st) : 0;
    std::vector<int64_t> perm(static_cast<size_t>(n));
    for (int64_t o = 0; o < outer; ++o)
        for (int64_t j = 0; j < st; ++j) {
            const T* p = c.data() + o * n * st + j;
            std::iota(perm.begin(), perm.end(), int64_t(0));
            // NaN counts as the largest value (as in PyTorch); ties keep input order.
            auto less = [&](int64_t x, int64_t y) {
                const T vx = p[x * st], vy = p[y * st];
                const bool nx = std::isnan(vx), ny = std::isnan(vy);
                if (nx != ny) return desc ? nx : ny;
                if (nx || vx == vy) return x < y;
                return desc ? vx > vy : vx < vy;
            };
            if (k < n) std::partial_sort(perm.begin(), perm.begin() + k, perm.end(), less);
            else std::sort(perm.begin(), perm.end(), less);
            for (int64_t i = 0; i < k; ++i) {
                const size_t q = size_t(o * k * st + i * st + j);
                (*pos)[q] = (p - c.data()) + perm[size_t(i)] * st;
                r.indices[q] = perm[size_t(i)];
            }
        }
    r.values = detail::take<T>(a, pos, os);
    return r;
}

template <class T>
SortResult<T> sort(const TensorT<T>& a, int64_t dim, bool descending) {
    return sorted(a, a.dim() ? a.size(dim) : 0, dim, descending);
}
template <class T>
SortResult<T> topk(const TensorT<T>& a, int64_t k, int64_t dim) { return sorted(a, k, dim, true); }

// ---------------------------------------------------------------- einsum

namespace {

template <class T>
struct Labeled {
    TensorT<T> t;
    std::string labels;  // one per dim
};

// Replaces repeated labels by their diagonal: "ii" -> "i".
template <class T>
Labeled<T> take_diagonals(Labeled<T> x) {
    for (;;) {
        size_t a = 0, b = std::string::npos;
        for (; a < x.labels.size() && b == std::string::npos; ++a) b = x.labels.find(x.labels[a], a + 1);
        if (b == std::string::npos) return x;
        --a;
        const int64_t n = x.t.size(int64_t(a));
        std::vector<int64_t> perm, idx;
        for (size_t d = 0; d < x.labels.size(); ++d)
            if (d != a && d != b) perm.push_back(int64_t(d));
        perm.push_back(int64_t(a));
        perm.push_back(int64_t(b));
        TensorT<T> p = x.t.permute(perm);
        Shape s = p.shape();
        s.resize(s.size() - 2);
        s.push_back(n * n);
        for (int64_t i = 0; i < n; ++i) idx.push_back(i * (n + 1));
        std::string l;
        for (size_t d = 0; d < x.labels.size(); ++d)
            if (d != a && d != b) l += x.labels[d];
        x = {index_select(p.reshape(s), -1, idx), l + x.labels[a]};
    }
}

// Sums out every label of x that is not in `keep`.
template <class T>
Labeled<T> sum_except(const Labeled<T>& x, const std::string& keep) {
    std::vector<int64_t> dims;
    std::string l;
    for (size_t d = 0; d < x.labels.size(); ++d) {
        if (keep.find(x.labels[d]) == std::string::npos) dims.push_back(int64_t(d));
        else l += x.labels[d];
    }
    return {dims.empty() ? x.t : sum(x.t, dims), l};
}

template <class T>
TensorT<T> permute_to(const Labeled<T>& x, const std::string& order) {
    std::vector<int64_t> p;
    for (char c : order) p.push_back(int64_t(x.labels.find(c)));
    return x.t.permute(p);
}

}  // namespace

template <class T>
TensorT<T> einsum(const std::string& eq_in, const std::vector<TensorT<T>>& ops) {
    std::string eq;
    for (char c : eq_in)
        if (c != ' ') eq += c;
    const size_t arrow = eq.find("->");
    const std::string lhs = eq.substr(0, arrow);
    std::vector<std::string> terms(1);
    for (char c : lhs) {
        if (c == ',') terms.emplace_back();
        else {
            TT_CHECK(std::isalpha(static_cast<unsigned char>(c)), "einsum: unexpected '", c, "' in \"", eq_in, "\"");
            terms.back() += c;
        }
    }
    TT_CHECK(terms.size() == ops.size(), "einsum: \"", eq_in, "\" has ", terms.size(), " terms for ", ops.size(), " operands");
    std::map<char, int64_t> size;
    std::map<char, int> count;
    std::vector<Labeled<T>> xs;
    for (size_t i = 0; i < ops.size(); ++i) {
        TT_CHECK(int64_t(terms[i].size()) == ops[i].dim(), "einsum: term \"", terms[i], "\" for a ", ops[i].dim(), "-d tensor");
        for (size_t d = 0; d < terms[i].size(); ++d) {
            auto [it, fresh] = size.try_emplace(terms[i][d], ops[i].shape()[d]);
            TT_CHECK(fresh || it->second == ops[i].shape()[d], "einsum: label '", terms[i][d], "' has sizes ", it->second,
                     " and ", ops[i].shape()[d]);
            ++count[terms[i][d]];
        }
        xs.push_back(take_diagonals<T>({ops[i], terms[i]}));
    }
    std::string out;
    if (arrow != std::string::npos) {
        out = eq.substr(arrow + 2);
        for (size_t i = 0; i < out.size(); ++i)
            TT_CHECK(size.count(out[i]) && out.find(out[i], i + 1) == std::string::npos, "einsum: bad output \"", out, "\"");
    } else {
        for (auto& [c, n] : count)
            if (n == 1) out += c;
    }

    Labeled<T> acc = xs[0];
    for (size_t i = 1; i <= xs.size(); ++i) {
        std::string later = out;
        for (size_t j = i; j < xs.size(); ++j) later += xs[j].labels;
        acc = sum_except(acc, later);
        if (i == xs.size()) break;
        std::string after = out;
        for (size_t j = i + 1; j < xs.size(); ++j) after += xs[j].labels;
        const Labeled<T> y = sum_except(xs[i], after + acc.labels);
        // Split labels into batch (kept, shared), contracted, and free on either side.
        std::string batch, inner, fa, fb;
        for (char c : acc.labels) {
            if (y.labels.find(c) == std::string::npos) fa += c;
            else if (after.find(c) == std::string::npos) inner += c;
            else batch += c;
        }
        for (char c : y.labels)
            if (acc.labels.find(c) == std::string::npos) fb += c;
        auto prod = [&](const std::string& l) {
            int64_t n = 1;
            for (char c : l) n *= size[c];
            return n;
        };
        const int64_t nb = prod(batch), ni = prod(inner), na = prod(fa), nf = prod(fb);
        TensorT<T> r = matmul(permute_to(acc, batch + fa + inner).reshape({nb, na, ni}),
                              permute_to(y, batch + inner + fb).reshape({nb, ni, nf}));
        Shape s;
        const std::string l = batch + fa + fb;
        for (char c : l) s.push_back(size[c]);
        acc = {r.reshape(s), l};
    }
    return permute_to(acc, out);
}

#define TT_INST(T)                                                                                              \
    template TensorT<T> detail::take(const TensorT<T>&, const detail::IndexList&, const Shape&);                \
    template TensorT<T> detail::put_add(const TensorT<T>&, const detail::IndexList&, const Shape&);             \
    template TensorT<T> gather(const TensorT<T>&, int64_t, const std::vector<int64_t>&, const Shape&);          \
    template TensorT<T> scatter_add(const Shape&, int64_t, const std::vector<int64_t>&, const TensorT<T>&);     \
    template TensorT<T> index_select(const TensorT<T>&, int64_t, const std::vector<int64_t>&);                  \
    template TensorT<T> masked_select(const TensorT<T>&, const TensorT<T>&);                                    \
    template TensorT<T> masked_fill(const TensorT<T>&, const TensorT<T>&, T);                                   \
    template TensorT<T> pad(const TensorT<T>&, const std::vector<std::pair<int64_t, int64_t>>&, T);             \
    template std::vector<TensorT<T>> split(const TensorT<T>&, int64_t, int64_t);                                \
    template std::vector<TensorT<T>> chunk(const TensorT<T>&, int64_t, int64_t);                                \
    template TensorT<T> repeat(const TensorT<T>&, const std::vector<int64_t>&);                                 \
    template TensorT<T> cumsum(const TensorT<T>&, int64_t);                                                     \
    template TensorT<T> tril(const TensorT<T>&, int64_t);                                                       \
    template TensorT<T> triu(const TensorT<T>&, int64_t);                                                       \
    template SortResult<T> sort(const TensorT<T>&, int64_t, bool);                                              \
    template SortResult<T> topk(const TensorT<T>&, int64_t, int64_t);                                           \
    template TensorT<T> einsum(const std::string&, const std::vector<TensorT<T>>&);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
