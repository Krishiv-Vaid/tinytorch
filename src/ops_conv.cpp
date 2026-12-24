// Convolution as a closed family of bilinear ops. With y = C(x, w),
//
//     <g, C(x, w)> = <X(g, w), x> = <W(x, g), w>
//
// defines the two adjoints X (conv2d_input_grad, a transposed convolution) and W
// (conv2d_weight_grad). Each of the three is linear in both arguments, so every
// derivative of every one of them is again one of the three. Backward, double
// backward, tangents and graph capture all reuse the same three im2col + GEMM
// kernels, at any order.

#include <algorithm>

#include "instantiate.h"
#include "ops_common.h"
#include "tinytorch/gemm.h"

namespace tt {

using detail::Grads;

namespace {

struct Geom {
    int64_t N, C, H, W;     // input
    int64_t O, KH, KW;      // weight [O, C / G, KH, KW]
    int64_t OH, OW, G;      // output [N, O, OH, OW], groups
    int64_t SH, SW, PH, PW, DH, DW;
    int64_t cg() const { return C / G; }
    int64_t og() const { return O / G; }
    int64_t rows() const { return cg() * KH * KW; }  // im2col rows per group
    int64_t cols() const { return OH * OW; }
    // im2col would only copy the input.
    bool pointwise() const { return KH == 1 && KW == 1 && SH == 1 && SW == 1 && PH == 0 && PW == 0; }
};

constexpr int64_t kMaxExtent = int64_t(1) << 31;  // keeps every index product below 2^63

Geom geometry(const Shape& x, const Shape& w, const Conv2dOptions& o, const char* op) {
    TT_CHECK(x.size() == 4, op, ": input must be [N, C, H, W], got ", to_string(x));
    TT_CHECK(w.size() == 4, op, ": weight must be [O, C / groups, kh, kw], got ", to_string(w));
    for (int d = 0; d < 2; ++d)
        TT_CHECK(o.stride[d] >= 1 && o.dilation[d] >= 1 && o.padding[d] >= 0 && o.stride[d] < kMaxExtent &&
                     o.dilation[d] < kMaxExtent && o.padding[d] < kMaxExtent && x[2 + d] < kMaxExtent && w[2 + d] < kMaxExtent,
                 op, ": invalid stride, padding or dilation");
    TT_CHECK(o.groups >= 1 && x[1] % o.groups == 0 && w[0] % o.groups == 0, op, ": ", o.groups, " groups do not divide ", x[1],
             " input and ", w[0], " output channels");
    TT_CHECK(x[1] / o.groups == w[1], op, ": input has ", x[1], " channels in ", o.groups, " group(s), weight expects ", w[1],
             " per group");
    Geom g{x[0], x[1], x[2], x[3], w[0], w[2], w[3], 0, 0, o.groups, o.stride[0], o.stride[1], o.padding[0], o.padding[1],
           o.dilation[0], o.dilation[1]};
    const int64_t eh = g.DH * (g.KH - 1) + 1, ew = g.DW * (g.KW - 1) + 1;  // extent of the dilated kernel
    TT_CHECK(g.KH > 0 && g.KW > 0 && g.H + 2 * g.PH >= eh && g.W + 2 * g.PW >= ew, op, ": kernel larger than padded input");
    g.OH = (g.H + 2 * g.PH - eh) / g.SH + 1;
    g.OW = (g.W + 2 * g.PW - ew) / g.SW + 1;
    return g;
}

// Calls f(row of cols, first input column or -1, oh, ow_lo, ow_hi) for every
// (channel, kernel cell, output row) of one group. Output columns in
// [ow_lo, ow_hi) read input column ow * SW - PW + j * DW; the rest read padding.
template <class F>
void visit_windows(const Geom& g, const F& f) {
    int64_t row = 0;
    for (int64_t c = 0; c < g.cg(); ++c)
        for (int64_t i = 0; i < g.KH; ++i)
            for (int64_t j = 0; j < g.KW; ++j, ++row) {
                const int64_t shift = g.PW - j * g.DW;
                const int64_t lo = std::clamp<int64_t>((shift + g.SW - 1) / g.SW, 0, g.OW);
                const int64_t hi = std::clamp<int64_t>((g.W + shift + g.SW - 1) / g.SW, lo, g.OW);
                for (int64_t oh = 0; oh < g.OH; ++oh) {
                    const int64_t ih = oh * g.SH - g.PH + i * g.DH;
                    const bool in = ih >= 0 && ih < g.H;
                    f(row * g.cols() + oh * g.OW, (c * g.H + ih) * g.W - shift, in ? lo : 0, in ? hi : 0);
                }
            }
}

template <class T>
void im2col(const T* x, const Geom& g, T* cols) {
    visit_windows(g, [&](int64_t at, int64_t base, int64_t lo, int64_t hi) {
        T* r = cols + at;
        std::fill(r, r + lo, T(0));
        if (g.SW == 1) std::copy(x + (base + lo) * (hi > lo), x + (base + hi) * (hi > lo), r + lo);
        else
            for (int64_t ow = lo; ow < hi; ++ow) r[ow] = x[base + ow * g.SW];
        std::fill(r + hi, r + g.OW, T(0));
    });
}
template <class T>
void col2im(const T* cols, const Geom& g, T* x) {
    visit_windows(g, [&](int64_t at, int64_t base, int64_t lo, int64_t hi) {
        for (int64_t ow = lo; ow < hi; ++ow) x[base + ow * g.SW] += cols[at + ow];
    });
}

template <class T>
TensorT<T> dense(const TensorT<T>& t) {
    detail::RawScope raw;
    return t.contiguous();
}

// f(part, image, threads for gemm): one image per thread, or threads inside gemm for few images.
template <class F>
void for_images(const Geom& g, int64_t parts, const F& f) {
    if (parts > 1) {
        detail::parallel_parts(0, g.N, 1, [&](int64_t part, int64_t b, int64_t e) {
            for (int64_t n = b; n < e; ++n) f(part, n, 1);
        });
    } else {
        for (int64_t n = 0; n < g.N; ++n) f(int64_t(0), n, num_threads());
    }
}
int64_t image_parts(const Geom& g) { return g.N >= num_threads() ? std::max(1, num_threads()) : 1; }

template <class T>
TensorT<T> forward_kernel(const TensorT<T>& x_in, const TensorT<T>& w_in, const TensorT<T>& bias, const Geom& g) {
    const TensorT<T> x = dense(x_in), w = dense(w_in), b = bias.defined() ? dense(bias) : bias;
    TensorT<T> out = TensorT<T>::empty({g.N, g.O, g.OH, g.OW});
    const int64_t R = g.rows(), L = g.cols();
    for_images(g, image_parts(g), [&](int64_t, int64_t n, int threads) {
        ScratchMark scratch;
        T* buf = g.pointwise() ? nullptr : scratch.arena().template allocate_array<T>(size_t(R * L));
        for (int64_t k = 0; k < g.G; ++k) {
            const T* xp = x.data() + (n * g.C + k * g.cg()) * g.H * g.W;
            T* o = out.data() + (n * g.O + k * g.og()) * L;
            if (buf) im2col(xp, g, buf);
            if (b.defined())
                for (int64_t c = 0; c < g.og(); ++c) std::fill(o + c * L, o + (c + 1) * L, b.data()[k * g.og() + c]);
            gemm_threads<T>(threads, g.og(), L, R, T(1), w.data() + k * g.og() * R, R, 1, buf ? buf : xp, L, 1,
                            b.defined() ? T(1) : T(0), o, L, 1);
        }
    });
    return out;
}

template <class T>
TensorT<T> input_kernel(const TensorT<T>& y_in, const TensorT<T>& w_in, const Geom& g) {
    const TensorT<T> y = dense(y_in), w = dense(w_in);
    TensorT<T> gx = TensorT<T>::zeros({g.N, g.C, g.H, g.W});
    gx.impl_ptr()->factory_constant = false;
    const int64_t R = g.rows(), L = g.cols();
    for_images(g, image_parts(g), [&](int64_t, int64_t n, int threads) {
        ScratchMark scratch;
        T* buf = g.pointwise() ? nullptr : scratch.arena().template allocate_array<T>(size_t(R * L));
        for (int64_t k = 0; k < g.G; ++k) {
            T* xp = gx.data() + (n * g.C + k * g.cg()) * g.H * g.W;
            gemm_threads<T>(threads, R, L, g.og(), T(1), w.data() + k * g.og() * R, 1, R, y.data() + (n * g.O + k * g.og()) * L, L, 1,
                            T(0), buf ? buf : xp, L, 1);
            if (buf) col2im(buf, g, xp);
        }
    });
    return gx;
}

template <class T>
TensorT<T> weight_kernel(const TensorT<T>& x_in, const TensorT<T>& y_in, const Geom& g) {
    const TensorT<T> x = dense(x_in), y = dense(y_in);
    const int64_t R = g.rows(), L = g.cols(), parts = image_parts(g);
    std::vector<TensorT<T>> acc;
    for (int64_t p = 0; p < parts; ++p) acc.push_back(TensorT<T>::zeros({g.O, g.cg(), g.KH, g.KW}));
    for_images(g, parts, [&](int64_t part, int64_t n, int threads) {
        ScratchMark scratch;
        T* buf = g.pointwise() ? nullptr : scratch.arena().template allocate_array<T>(size_t(R * L));
        for (int64_t k = 0; k < g.G; ++k) {
            const T* xp = x.data() + (n * g.C + k * g.cg()) * g.H * g.W;
            if (buf) im2col(xp, g, buf);
            gemm_threads<T>(threads, g.og(), R, L, T(1), y.data() + (n * g.O + k * g.og()) * L, L, 1, buf ? buf : xp, 1, L, T(1),
                            acc[size_t(part)].data() + k * g.og() * R, R, 1);
        }
    });
    detail::RawScope raw;
    for (size_t p = 1; p < acc.size(); ++p) acc[0].add_(acc[p]);
    acc[0].impl_ptr()->factory_constant = false;
    return acc[0];
}

std::string key(const Conv2dOptions& o, const Shape& extra) {
    return detail::make_key(o.stride[0], o.stride[1], o.padding[0], o.padding[1], o.dilation[0], o.dilation[1], o.groups, extra);
}

}  // namespace

template <class T>
TensorT<T> conv2d(const TensorT<T>& x, const TensorT<T>& w, const TensorT<T>& bias, const Conv2dOptions& o) {
    const Geom g = geometry(x.shape(), w.shape(), o, "conv2d");
    if (bias.defined()) TT_CHECK(bias.shape() == Shape{g.O}, "conv2d: bias must be [", g.O, "]");
    TensorT<T> out = forward_kernel(x, w, bias, g);
    detail::forward_rule<T>(out, {&x, &w, &bias}, [&] {
        const TensorT<T> dx = tangent_of(x), dw = tangent_of(w), db = tangent_of(bias), none;
        return detail::plus(detail::plus(dx.defined() ? conv2d(dx, w, none, o) : dx, dw.defined() ? conv2d(x, dw, none, o) : dw),
                            db.defined() ? db.reshape({g.O, 1, 1}) : db);
    });
    if (detail::tracing()) {
        std::vector<TensorT<T>> in{x, w};
        if (bias.defined()) in.push_back(bias);
        detail::traced<T>({"conv2d", detail::OpCode::Other, 0, 0, key(o, {})}, in, out,
                          [o](const auto& i) { return conv2d(i[0], i[1], i.size() > 2 ? i[2] : TensorT<T>(), o); });
    }
    if (any_requires_grad<T>({&x, &w, &bias})) {
        const bool rx = x.requires_grad(), rw = w.requires_grad(), rb = bias.defined() && bias.requires_grad();
        Saved<T> sx(rw ? x : TensorT<T>()), sw(rx ? w : TensorT<T>());
        const Shape xs = x.shape(), ws = w.shape();
        set_history<T>(out, "Conv2dBackward", {&x, &w, &bias}, [=](const TensorT<T>& gy) -> Grads<T> {
            return {rx ? conv2d_input_grad(gy, sw.get(), xs, o) : TensorT<T>(),
                    rw ? conv2d_weight_grad(sx.get(), gy, ws, o) : TensorT<T>(), rb ? sum(gy, {0, 2, 3}) : TensorT<T>()};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> conv2d_input_grad(const TensorT<T>& y, const TensorT<T>& w, const Shape& xs, const Conv2dOptions& o) {
    const Geom g = geometry(xs, w.shape(), o, "conv2d_input_grad");
    TT_CHECK((y.shape() == Shape{g.N, g.O, g.OH, g.OW}), "conv2d_input_grad: expected an output-shaped tensor ",
             to_string(Shape{g.N, g.O, g.OH, g.OW}), ", got ", to_string(y.shape()));
    TensorT<T> out = input_kernel(y, w, g);
    detail::forward_rule<T>(out, {&y, &w}, [&] {
        const TensorT<T> dy = tangent_of(y), dw = tangent_of(w);
        return detail::plus(dy.defined() ? conv2d_input_grad(dy, w, xs, o) : dy, dw.defined() ? conv2d_input_grad(y, dw, xs, o) : dw);
    });
    TT_TRACED(T, ({"conv2d_input_grad", detail::OpCode::Other, 0, 0, key(o, xs)}), ({y, w}), out,
              [o, xs](const auto& i) { return conv2d_input_grad(i[0], i[1], xs, o); });
    if (any_requires_grad<T>({&y, &w})) {
        const bool ry = y.requires_grad(), rw = w.requires_grad();
        Saved<T> sy(rw ? y : TensorT<T>()), sw(ry ? w : TensorT<T>());
        const Shape ws = w.shape();
        // <u, X(y, w)> = <C(u, w), y> = <W(u, y), w>
        set_history<T>(out, "Conv2dInputGradBackward", {&y, &w}, [=](const TensorT<T>& u) -> Grads<T> {
            return {ry ? conv2d(u, sw.get(), TensorT<T>(), o) : TensorT<T>(), rw ? conv2d_weight_grad(u, sy.get(), ws, o) : TensorT<T>()};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> conv2d_weight_grad(const TensorT<T>& x, const TensorT<T>& y, const Shape& ws, const Conv2dOptions& o) {
    const Geom g = geometry(x.shape(), ws, o, "conv2d_weight_grad");
    TT_CHECK((y.shape() == Shape{g.N, g.O, g.OH, g.OW}), "conv2d_weight_grad: expected an output-shaped tensor ",
             to_string(Shape{g.N, g.O, g.OH, g.OW}), ", got ", to_string(y.shape()));
    TensorT<T> out = weight_kernel(x, y, g);
    detail::forward_rule<T>(out, {&x, &y}, [&] {
        const TensorT<T> dx = tangent_of(x), dy = tangent_of(y);
        return detail::plus(dx.defined() ? conv2d_weight_grad(dx, y, ws, o) : dx, dy.defined() ? conv2d_weight_grad(x, dy, ws, o) : dy);
    });
    TT_TRACED(T, ({"conv2d_weight_grad", detail::OpCode::Other, 0, 0, key(o, ws)}), ({x, y}), out,
              [o, ws](const auto& i) { return conv2d_weight_grad(i[0], i[1], ws, o); });
    if (any_requires_grad<T>({&x, &y})) {
        const bool rx = x.requires_grad(), ry = y.requires_grad();
        Saved<T> sx(ry ? x : TensorT<T>()), sy(rx ? y : TensorT<T>());
        const Shape xs = x.shape();
        // <u, W(x, y)> = <X(y, u), x> = <C(x, u), y>
        set_history<T>(out, "Conv2dWeightGradBackward", {&x, &y}, [=](const TensorT<T>& u) -> Grads<T> {
            return {rx ? conv2d_input_grad(sy.get(), u, xs, o) : TensorT<T>(), ry ? conv2d(sx.get(), u, TensorT<T>(), o) : TensorT<T>()};
        }, true);
    }
    return out;
}

template <class T>
TensorT<T> conv2d(const TensorT<T>& x, const TensorT<T>& w, const TensorT<T>& bias, int64_t stride, int64_t padding) {
    return conv2d(x, w, bias, Conv2dOptions{.stride = {stride, stride}, .padding = {padding, padding}});
}

template <class T>
TensorT<T> conv_transpose2d(const TensorT<T>& x, const TensorT<T>& w, const TensorT<T>& bias, const Conv2dOptions& o,
                            std::array<int64_t, 2> output_padding) {
    TT_CHECK(x.dim() == 4 && w.dim() == 4, "conv_transpose2d: input and weight must be 4-d");
    TT_CHECK(x.size(1) == w.size(0), "conv_transpose2d: input has ", x.size(1), " channels, weight [in, out / groups, kh, kw] has ", w.size(0));
    Shape xs{x.size(0), w.size(1) * o.groups, 0, 0};
    for (int d = 0; d < 2; ++d) {
        TT_CHECK(output_padding[d] >= 0 && output_padding[d] < std::max(o.stride[d], o.dilation[d]),
                 "conv_transpose2d: output_padding must be smaller than stride or dilation");
        TT_CHECK(x.size(2 + d) > 0 && x.size(2 + d) < kMaxExtent && o.stride[d] < kMaxExtent && o.dilation[d] < kMaxExtent &&
                     w.size(2 + d) < kMaxExtent && o.padding[d] < kMaxExtent, "conv_transpose2d: invalid sizes");
        xs[size_t(2 + d)] = (x.size(2 + d) - 1) * o.stride[d] - 2 * o.padding[d] + o.dilation[d] * (w.size(2 + d) - 1) + output_padding[d] + 1;
        TT_CHECK(xs[size_t(2 + d)] > 0, "conv_transpose2d: output would be empty");
    }
    // The adjoint wants an input as large as conv2d would produce from xs. Output
    // padding of a whole stride or more makes that larger than x; the extra
    // positions hold zeros and contribute nothing.
    std::array<int64_t, 2> extra{output_padding[0] / o.stride[0], output_padding[1] / o.stride[1]};
    const TensorT<T> in = extra[0] || extra[1] ? pad(x, {{0, 0}, {0, 0}, {0, extra[0]}, {0, extra[1]}}) : x;
    const TensorT<T> y = conv2d_input_grad(in, w, xs, o);
    return bias.defined() ? add(y, bias.reshape({xs[1], 1, 1})) : y;
}

template <class T>
TensorT<T> conv1d(const TensorT<T>& x, const TensorT<T>& w, const TensorT<T>& bias, int64_t stride, int64_t padding,
                  int64_t dilation, int64_t groups) {
    TT_CHECK(x.dim() == 3 && w.dim() == 3, "conv1d: input must be [N, C, L] and weight [O, C / groups, k]");
    return conv2d(x.unsqueeze(2), w.unsqueeze(2), bias,
                  Conv2dOptions{.stride = {1, stride}, .padding = {0, padding}, .dilation = {1, dilation}, .groups = groups}).squeeze(2);
}

#define TT_INST(T)                                                                                                       \
    template TensorT<T> conv2d(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, const Conv2dOptions&);           \
    template TensorT<T> conv2d(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, int64_t, int64_t);               \
    template TensorT<T> conv2d_input_grad(const TensorT<T>&, const TensorT<T>&, const Shape&, const Conv2dOptions&);     \
    template TensorT<T> conv2d_weight_grad(const TensorT<T>&, const TensorT<T>&, const Shape&, const Conv2dOptions&);    \
    template TensorT<T> conv_transpose2d(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, const Conv2dOptions&,  \
                                         std::array<int64_t, 2>);                                                        \
    template TensorT<T> conv1d(const TensorT<T>&, const TensorT<T>&, const TensorT<T>&, int64_t, int64_t, int64_t, int64_t);
TT_INSTANTIATE(TT_INST)
#undef TT_INST

}  // namespace tt
