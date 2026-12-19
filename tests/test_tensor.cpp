#include <sstream>

#include "helpers.h"

TEST_CASE("factories") {
    CHECK_VEC(Tensor::arange(0, 5), {0, 1, 2, 3, 4});
    CHECK_VEC(Tensor::linspace(0, 1, 5), {0, 0.25f, 0.5f, 0.75f, 1});
    CHECK_VEC(Tensor::eye(2), {1, 0, 0, 1});
    CHECK(Tensor::zeros({2, 3}).shape() == Shape{2, 3});
    CHECK(Tensor::scalar(3).item() == 3);
    CHECK(Tensor::scalar(3).dim() == 0);
    CHECK_THROWS_AS(Tensor::from({1, 2, 3}, {2, 2}), tt::Error);
    manual_seed(7);
    auto a = Tensor::randn({1000});
    manual_seed(7);
    auto b = Tensor::randn({1000});
    CHECK(a.to_vector() == b.to_vector());
    CHECK(std::abs(a.mean().item()) < 0.1f);
}

TEST_CASE("storage is 64-byte aligned") {
    for (int n : {1, 3, 17, 1000}) {
        auto t = Tensor::empty({n});
        CHECK(reinterpret_cast<uintptr_t>(t.data()) % 64 == 0);
    }
}

TEST_CASE("views share storage and never copy") {
    auto x = Tensor::arange(0, 24).reshape({2, 3, 4});
    auto t = x.transpose(0, 2);
    CHECK(t.shape() == Shape{4, 3, 2});
    CHECK(t.shares_storage(x));
    CHECK_FALSE(t.is_contiguous());
    CHECK(t.at({3, 2, 1}) == x.at({1, 2, 3}));

    auto p = x.permute({1, 2, 0});
    CHECK(p.shape() == Shape{3, 4, 2});
    CHECK(p.at({2, 1, 1}) == x.at({1, 2, 1}));

    auto s = x.slice(2, 1, 4, 2);  // columns 1 and 3
    CHECK(s.shape() == Shape{2, 3, 2});
    CHECK(s.shares_storage(x));
    CHECK(s.at({1, 2, 1}) == x.at({1, 2, 3}));

    auto row = x[1][2];
    CHECK_VEC(row, {20, 21, 22, 23});
    CHECK(row.shares_storage(x));

    auto e = Tensor::from({1, 2, 3}, {3, 1}).expand({3, 4});
    CHECK(e.strides()[1] == 0);
    CHECK_VEC(e, {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3});

    auto u = x.unsqueeze(1);
    CHECK(u.shape() == Shape{2, 1, 3, 4});
    CHECK(u.squeeze(1).shape() == x.shape());
    CHECK(x.narrow(1, 1, 2).shape() == Shape{2, 2, 4});
}

TEST_CASE("writes through a view are visible in the base") {
    auto x = Tensor::zeros({3, 3});
    x.select(1, 1).fill_(5);
    CHECK_VEC(x, {0, 5, 0, 0, 5, 0, 0, 5, 0});
    x.t()[0].copy_(Tensor::from({1, 2, 3}, {3}));  // column 0
    CHECK_VEC(x, {1, 5, 0, 2, 5, 0, 3, 5, 0});
}

TEST_CASE("reshape views when it can and copies when it must") {
    auto x = Tensor::arange(0, 6).reshape({2, 3});
    CHECK(x.reshape({3, 2}).shares_storage(x));
    auto t = x.t();
    CHECK_THROWS_AS(t.view({6}), tt::Error);
    auto r = t.reshape({6});
    CHECK_FALSE(r.shares_storage(x));
    CHECK_VEC(r, {0, 3, 1, 4, 2, 5});
    CHECK(t.contiguous().is_contiguous());
    CHECK(x.contiguous().is_same(x));
    CHECK(x.flatten().shape() == Shape{6});
}

TEST_CASE("element access and conversion") {
    auto x = Tensor::from({1, 2, 3, 4}, {2, 2});
    CHECK(x.at({1, 0}) == 3);
    CHECK(x.at({-1, -1}) == 4);
    CHECK_THROWS_AS(x.at({2, 0}), tt::Error);
    x.set({0, 1}, 9);
    CHECK(x.at({0, 1}) == 9);
    auto d = x.to<double>();
    CHECK(d.at({0, 1}) == 9.0);
}

TEST_CASE("printing") {
    std::ostringstream os;
    os << Tensor::from({1, 2, 3, 4}, {2, 2});
    CHECK(os.str() == "tensor([[1.0000, 2.0000],\n        [3.0000, 4.0000]], shape=[2, 2])");
    auto w = Tensor::ones({2}, true);
    std::ostringstream os2;
    os2 << w * 2;
    CHECK(os2.str() == "tensor([2.0000, 2.0000], grad_fn=<MulScalarBackward>)");
    CHECK(Tensor::zeros({2000}).to_string().find("...") != std::string::npos);
}

TEST_CASE("in-place ops are refused on tensors that require grad") {
    auto w = Tensor::ones({3}, true);
    CHECK_THROWS_AS(w.fill_(2), tt::Error);
    {
        NoGradGuard ng;
        w.fill_(2);
    }
    CHECK_VEC(w, {2, 2, 2});
}
