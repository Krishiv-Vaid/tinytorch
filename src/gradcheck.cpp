#include "tinytorch/gradcheck.h"

#include <cmath>
#include <limits>
#include <random>
#include <sstream>

#include "tinytorch/ops.h"

namespace tt {

namespace {

double weighted_sum(const TensorD& out, const TensorD& r) {
    const auto o = out.to_vector(), w = r.to_vector();
    double s = 0;
    for (size_t i = 0; i < o.size(); ++i) s += o[i] * w[i];
    return s;
}

// Visits every element of a (possibly strided) tensor as a raw pointer.
template <class F>
void for_each_element(const TensorD& t, F f) {
    const Shape& s = t.shape();
    const int64_t n = t.numel();
    std::vector<int64_t> idx(s.size(), 0);
    for (int64_t k = 0; k < n; ++k) {
        int64_t off = 0;
        for (size_t d = 0; d < s.size(); ++d) off += idx[d] * t.strides()[d];
        f(k, t.data() + off);
        for (size_t d = s.size(); d-- > 0;) {
            if (++idx[d] < s[d]) break;
            idx[d] = 0;
        }
    }
}

}  // namespace

GradcheckResult gradcheck(const GradcheckFn& f, const std::vector<TensorD>& inputs, GradcheckOptions opt) {
    GradcheckResult res;
    for (auto& x : inputs) x.impl_ptr()->grad.reset();

    TensorD out = f(inputs);
    std::mt19937_64 gen(opt.seed);
    std::normal_distribution<double> nd;
    TensorD r = TensorD::empty(out.shape());
    for (int64_t i = 0; i < r.numel(); ++i) r.data()[i] = nd(gen);

    TT_CHECK(out.requires_grad(), "gradcheck: output does not depend on any input that requires grad");
    out.backward(r);

    std::ostringstream fail;
    for (size_t k = 0; k < inputs.size(); ++k) {
        const TensorD& x = inputs[k];
        if (!x.requires_grad()) continue;
        const TensorD g = x.grad();
        const std::vector<double> analytic = g.defined() ? g.to_vector() : std::vector<double>(size_t(x.numel()), 0.0);
        NoGradGuard ng;
        for_each_element(x, [&](int64_t i, double* p) {
            const double orig = *p;
            *p = orig + opt.eps;
            const double lp = weighted_sum(f(inputs), r);
            *p = orig - opt.eps;
            const double lm = weighted_sum(f(inputs), r);
            *p = orig;
            const double numeric = (lp - lm) / (2 * opt.eps);
            const double a = analytic[size_t(i)];
            const double err = std::abs(a - numeric);
            const double rel = err / std::max(1e-12, std::abs(numeric));
            // std::max(x, NaN) returns x, which would hide it from the summary too.
            if (!std::isfinite(err)) res.max_abs_error = std::numeric_limits<double>::infinity();
            else res.max_abs_error = std::max(res.max_abs_error, err);
            if (std::abs(numeric) > opt.atol) res.max_rel_error = std::max(res.max_rel_error, rel);
            ++res.checked;
            // Written as "not within tolerance" and checked for finiteness first: every
            // comparison with NaN is false and inf > inf is false, so the obvious
            // `err > tol` would accept a non-finite numeric derivative.
            const bool within = std::isfinite(a) && std::isfinite(numeric) &&
                                err <= opt.atol + opt.rtol * std::abs(numeric);
            if (!within && res.ok) {
                res.ok = false;
                fail << "input " << k << ", element " << i << ": analytic " << a << ", numeric " << numeric
                     << " (abs error " << err << ")";
            }
        });
    }
    res.message = fail.str();
    if (res.checked == 0 && !opt.allow_empty) {
        res.ok = false;
        res.message = "no partial derivative was compared (every checked input is empty)";
    }
    for (auto& x : inputs) x.impl_ptr()->grad.reset();
    return res;
}

GradcheckResult gradgradcheck(const GradcheckFn& f, const std::vector<TensorD>& inputs, GradcheckOptions opt) {
    std::vector<TensorD> all = inputs;
    std::mt19937_64 gen(opt.seed + 1);
    std::normal_distribution<double> nd;
    TensorD u = TensorD::empty(f(inputs).shape());
    for (int64_t i = 0; i < u.numel(); ++i) u.data()[i] = nd(gen);
    all.push_back(u.requires_grad_());
    const size_t n = inputs.size();
    return gradcheck([&f, n](const std::vector<TensorD>& in) {
        struct EnableGrad {  // gradcheck probes with grad mode off; this function needs it
            bool prev = GradMode::enabled();
            EnableGrad() { GradMode::set_enabled(true); }
            ~EnableGrad() { GradMode::set_enabled(prev); }
        } on;
        const std::vector<TensorD> x(in.begin(), in.begin() + std::ptrdiff_t(n));
        std::vector<TensorD> wrt, flat;
        for (auto& t : x)
            if (t.requires_grad()) wrt.push_back(t);
        for (auto& g : grad<double>({f(x)}, wrt, {in[n]}, {.create_graph = true})) flat.push_back(g.reshape({-1}));
        return cat(flat, 0);
    }, all, opt);
}

}  // namespace tt
