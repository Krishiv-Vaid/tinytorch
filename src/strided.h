#pragma once
// Internal: iteration over N strided operands of the same shape.
//
// Size-1 dimensions are dropped and adjacent dimensions that are contiguous
// with each other in every operand are merged, so a dense tensor becomes one
// flat loop and a transposed view becomes the shortest possible odometer.
// The innermost loop is handed to a callback with its own strides, which can
// specialise for unit-stride (vectorisable) and stride-0 (broadcast) operands.

#include <array>
#include <cstdint>

#include "parallel.h"
#include "tinytorch/error.h"
#include "tinytorch/shape.h"

namespace tt::detail {

inline constexpr int kMaxDims = 16;

template <int N>
struct DimLayout {
    int nd = 0;
    int64_t size[kMaxDims];
    int64_t stride[N][kMaxDims];

    DimLayout(const Shape& shape, const std::array<const int64_t*, N>& strides) {
        TT_CHECK(shape.size() <= static_cast<size_t>(kMaxDims), "tensors are limited to ", kMaxDims,
                 " dimensions");
        for (size_t d = 0; d < shape.size(); ++d) {
            if (shape[d] == 1) continue;
            if (nd > 0) {
                bool merge = true;
                for (int k = 0; k < N; ++k)
                    if (stride[k][nd - 1] != strides[k][d] * shape[d]) merge = false;
                if (merge) {
                    size[nd - 1] *= shape[d];
                    for (int k = 0; k < N; ++k) stride[k][nd - 1] = strides[k][d];
                    continue;
                }
            }
            size[nd] = shape[d];
            for (int k = 0; k < N; ++k) stride[k][nd] = strides[k][d];
            ++nd;
        }
    }
};

// inner(n, ptrs, inner_strides) processes n elements of the innermost dim.
template <int N, class P, class Inner>
void strided_for(const Shape& shape, std::array<P*, N> ptrs, const std::array<const int64_t*, N>& strides,
                 const Inner& inner, int64_t grain = 32768) {
    for (int64_t s : shape)
        if (s == 0) return;
    const DimLayout<N> L(shape, strides);
    if (L.nd == 0) {
        std::array<int64_t, N> s{};
        inner(int64_t(1), ptrs, s);
        return;
    }
    const int last = L.nd - 1;
    const int64_t n_inner = L.size[last];
    std::array<int64_t, N> s_inner;
    for (int k = 0; k < N; ++k) s_inner[k] = L.stride[k][last];
    int64_t n_outer = 1;
    for (int d = 0; d < last; ++d) n_outer *= L.size[d];

    // Work units are (outer index, inner chunk). Splitting the inner dim lets a
    // dense tensor, which coalesces to a single dimension, still use every thread.
    int64_t chunk = n_inner;
    if (n_outer < 4 * int64_t(num_threads()) && n_inner > grain)
        chunk = std::max<int64_t>(grain / 2, (n_inner + 4 * num_threads() - 1) / (4 * num_threads())) / 64 * 64;
    chunk = std::max<int64_t>(1, std::min(chunk, n_inner));
    const int64_t n_chunks = (n_inner + chunk - 1) / chunk;
    const int64_t units = n_outer * n_chunks;
    const int64_t unit_grain = std::max<int64_t>(1, grain / chunk);

    parallel_for(0, units, unit_grain, [&](int64_t b, int64_t e) {
        int64_t idx[kMaxDims];
        std::array<P*, N> p = ptrs;
        int64_t outer = b / n_chunks, c = b % n_chunks;
        int64_t rem = outer;
        for (int d = last - 1; d >= 0; --d) {
            idx[d] = rem % L.size[d];
            rem /= L.size[d];
            for (int k = 0; k < N; ++k) p[k] += idx[d] * L.stride[k][d];
        }
        for (int64_t u = b; u < e; ++u) {
            const int64_t i0 = c * chunk, len = std::min(chunk, n_inner - i0);
            std::array<P*, N> q;
            for (int k = 0; k < N; ++k) q[k] = p[k] + i0 * s_inner[k];
            inner(len, q, s_inner);
            if (++c < n_chunks) continue;
            c = 0;
            for (int d = last - 1; d >= 0; --d) {
                for (int k = 0; k < N; ++k) p[k] += L.stride[k][d];
                if (++idx[d] < L.size[d]) break;
                for (int k = 0; k < N; ++k) p[k] -= L.size[d] * L.stride[k][d];
                idx[d] = 0;
            }
        }
    });
}

// out = f(a), elementwise, out and a with the same shape.
template <class T, class F>
void map1(const Shape& shape, T* out, const int64_t* so, const T* a, const int64_t* sa, F f) {
    strided_for<2, T>(shape, {out, const_cast<T*>(a)}, {so, sa},
                      [&](int64_t n, std::array<T*, 2> p, std::array<int64_t, 2> s) {
                          T* o = p[0];
                          const T* x = p[1];
                          if (s[0] == 1 && s[1] == 1) {
                              for (int64_t i = 0; i < n; ++i) o[i] = f(x[i]);
                          } else {
                              for (int64_t i = 0; i < n; ++i) o[i * s[0]] = f(x[i * s[1]]);
                          }
                      });
}

// out = f(a, b), elementwise; a and b already broadcast to out's shape.
template <class T, class F>
void map2(const Shape& shape, T* out, const int64_t* so, const T* a, const int64_t* sa, const T* b,
          const int64_t* sb, F f) {
    strided_for<3, T>(shape, {out, const_cast<T*>(a), const_cast<T*>(b)}, {so, sa, sb},
                      [&](int64_t n, std::array<T*, 3> p, std::array<int64_t, 3> s) {
                          T* o = p[0];
                          const T* x = p[1];
                          const T* y = p[2];
                          if (s[0] == 1 && s[1] == 1 && s[2] == 1) {
                              for (int64_t i = 0; i < n; ++i) o[i] = f(x[i], y[i]);
                          } else if (s[0] == 1 && s[1] == 1 && s[2] == 0) {
                              const T yv = *y;
                              for (int64_t i = 0; i < n; ++i) o[i] = f(x[i], yv);
                          } else if (s[0] == 1 && s[1] == 0 && s[2] == 1) {
                              const T xv = *x;
                              for (int64_t i = 0; i < n; ++i) o[i] = f(xv, y[i]);
                          } else {
                              for (int64_t i = 0; i < n; ++i) o[i * s[0]] = f(x[i * s[1]], y[i * s[2]]);
                          }
                      });
}

// out = f(a, b, c), elementwise; all broadcast to out's shape.
template <class T, class F>
void map3(const Shape& shape, T* out, const int64_t* so, const T* a, const int64_t* sa, const T* b,
          const int64_t* sb, const T* c, const int64_t* sc, F f) {
    strided_for<4, T>(shape, {out, const_cast<T*>(a), const_cast<T*>(b), const_cast<T*>(c)},
                      {so, sa, sb, sc},
                      [&](int64_t n, std::array<T*, 4> p, std::array<int64_t, 4> s) {
                          if (s[0] == 1 && s[1] == 1 && s[2] == 1 && s[3] == 1) {
                              for (int64_t i = 0; i < n; ++i) p[0][i] = f(p[1][i], p[2][i], p[3][i]);
                          } else {
                              for (int64_t i = 0; i < n; ++i)
                                  p[0][i * s[0]] = f(p[1][i * s[1]], p[2][i * s[2]], p[3][i * s[3]]);
                          }
                      });
}

}  // namespace tt::detail
