// The vectorised kernels against libm in double precision, for every ISA this CPU has.
#include <cmath>
#include <limits>

#include "../src/vecmath.h"
#include "helpers.h"

namespace {
std::vector<float> grid() {
    std::vector<float> x;
    for (double v = -110; v <= 95; v += 0.0137) x.push_back(float(v));
    for (int e = -40; e <= 3; ++e)
        for (float s : {1.0f, -1.0f, 1.37f, -1.61f}) x.push_back(std::ldexp(s, e));
    return x;
}
double ulps(float got, double want) {
    if (float(want) == got) return 0;
    const float w = float(want);
    const double u = double(std::nextafter(std::abs(w), INFINITY)) - double(std::abs(w));
    return std::abs(double(got) - want) / u;
}
double worst(vec::Unary f, double (*ref)(double), double floor = 0) {
    const auto x = grid();
    std::vector<float> y(x.size());
    f(int64_t(x.size()), x.data(), y.data());
    double w = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double r = ref(double(x[i]));
        if (std::abs(r) < floor) CHECK(std::abs(double(y[i]) - r) <= floor);
        else w = std::max(w, ulps(y[i], r));
    }
    return w;
}
}  // namespace

TEST_CASE("vecmath: accuracy in ulp on every supported ISA") {
    for (int level = 0; level < 3; ++level) {
        const vec::Kernels* k = vec::kernels_for(level);
        if (!k) continue;
        CAPTURE(k->isa);
        CHECK(worst(k->exp, [](double x) { return std::exp(x); }) <= 2.0);
        CHECK(worst(k->tanh, [](double x) { return std::tanh(x); }) <= 3.0);
        CHECK(worst(k->sigmoid, [](double x) { return 1 / (1 + std::exp(-x)); }, 1e-37) <= 4.0);
        CHECK(worst(k->silu, [](double x) { return x / (1 + std::exp(-x)); }, 1e-35) <= 4.0);
        // gelu(x) = x * sigmoid(2u): a relative error of a few ulp in u is
        // multiplied by |2u| in the exponential, so the bound grows with it.
        const auto x = grid();
        std::vector<float> y(x.size());
        k->gelu(int64_t(x.size()), x.data(), y.data());
        int bad = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double v = x[i], u2 = 2 * 0.7978845608028654 * (v + 0.044715 * v * v * v);
            const double want = v / (1 + std::exp(-u2));
            if (std::abs(want) < 1e-35) bad += std::abs(double(y[i]) - want) > 1e-35;
            else bad += ulps(y[i], want) > 4 + 2 * std::abs(std::min(u2, 0.0));
        }
        CHECK(bad == 0);
    }
}

TEST_CASE("vecmath: special values and tails") {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (int level = 0; level < 3; ++level) {
        const vec::Kernels* k = vec::kernels_for(level);
        if (!k) continue;
        CAPTURE(k->isa);
        std::vector<float> x(19, 0.0f), y(19);
        x[0] = inf, x[1] = -inf, x[2] = nan, x[3] = 1e30f, x[4] = -1e30f, x[17] = nan, x[18] = inf;
        k->exp(19, x.data(), y.data());
        CHECK(y[0] == inf);
        CHECK(y[1] == 0.0f);
        CHECK(std::isnan(y[2]));
        CHECK(y[3] == inf);
        CHECK(y[4] == 0.0f);
        CHECK(y[5] == 1.0f);
        CHECK(std::isnan(y[17]));  // tail elements behave like vector ones
        CHECK(y[18] == inf);
        k->tanh(19, x.data(), y.data());
        CHECK(y[0] == 1.0f);
        CHECK(y[1] == -1.0f);
        CHECK(std::isnan(y[2]));
        const std::vector<float> g(19, 1.0f);
        k->gelu_grad(19, g.data(), x.data(), y.data());
        CHECK(y[3] == 1.0f);
        CHECK(std::abs(y[4]) < 1e-30f);
        k->silu_grad(19, g.data(), x.data(), y.data());
        CHECK(y[3] == 1.0f);
        CHECK(std::abs(y[4]) < 1e-30f);
        for (int64_t n : {0, 1, 15, 16, 17, 40}) {
            std::vector<float> v(size_t(n), 0.0f);
            double s = 0, d = 0;
            float m = -inf;
            for (int64_t i = 0; i < n; ++i) {
                v[size_t(i)] = float((i * 37) % 11) - 5.0f;
                s += v[size_t(i)], d += double(v[size_t(i)]) * v[size_t(i)], m = std::max(m, v[size_t(i)]);
            }
            CHECK(k->sum(n, v.data()) == s);
            CHECK(k->dot(n, v.data(), v.data()) == d);
            CHECK(k->max(n, v.data()) == m);
        }
    }
}
