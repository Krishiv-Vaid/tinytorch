#pragma once
#include <vector>

#include "doctest.h"
#include "tinytorch/tinytorch.h"

using namespace tt;

inline std::vector<float> vals(const Tensor& t) { return t.to_vector(); }

#define CHECK_VEC(t, ...)                                                    \
    do {                                                                     \
        const std::vector<float> got_ = (t).to_vector();                     \
        const std::vector<float> want_ = __VA_ARGS__;                        \
        REQUIRE(got_.size() == want_.size());                                \
        for (size_t i_ = 0; i_ < want_.size(); ++i_)                         \
            CHECK(got_[i_] == doctest::Approx(want_[i_]).epsilon(1e-5));     \
    } while (0)
