#include "helpers.h"

TEST_CASE("broadcast_shapes follows NumPy rules") {
    CHECK(broadcast_shapes({3, 1}, {4}) == Shape{3, 4});
    CHECK(broadcast_shapes({2, 1, 5}, {7, 1}) == Shape{2, 7, 5});
    CHECK(broadcast_shapes({}, {2, 3}) == Shape{2, 3});
    CHECK(broadcast_shapes({0, 1}, {1, 3}) == Shape{0, 3});
    CHECK_THROWS_AS(broadcast_shapes({2, 3}, {4, 3}), tt::Error);
}

TEST_CASE("contiguity and strides") {
    CHECK(contiguous_strides({2, 3, 4}) == Strides{12, 4, 1});
    CHECK(is_contiguous({2, 3}, {3, 1}));
    CHECK_FALSE(is_contiguous({2, 3}, {1, 2}));
    CHECK(is_contiguous({1, 3}, {100, 1}));  // stride of a size-1 dim is ignored
}

TEST_CASE("view_strides succeeds only when memory layout allows") {
    Strides out;
    CHECK(view_strides({2, 3, 4}, {12, 4, 1}, {6, 4}, out));
    CHECK(out == Strides{4, 1});
    // Transposed [3, 2] view of a [2, 3] tensor cannot be flattened.
    CHECK_FALSE(view_strides({3, 2}, {1, 3}, {6}, out));
    // ...but splitting a dimension of a strided tensor works.
    CHECK(view_strides({4, 6}, {1, 4}, {4, 2, 3}, out));
    CHECK(out == Strides{1, 12, 4});
}

TEST_CASE("infer_shape resolves -1") {
    CHECK(infer_shape({-1, 4}, 12) == Shape{3, 4});
    CHECK_THROWS_AS(infer_shape({-1, 5}, 12), tt::Error);
    CHECK_THROWS_AS(infer_shape({-1, -1}, 12), tt::Error);
    CHECK(normalize_dim(-1, 3) == 2);
    CHECK_THROWS_AS(normalize_dim(3, 3), tt::Error);
}
