#include <random>

#include "helpers.h"

namespace {

template <class T>
std::vector<T> random_vec(size_t n, std::mt19937& gen) {
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<T> v(n);
    for (auto& x : v) x = T(d(gen));
    return v;
}

// C = alpha A B + beta C for every combination of operand layouts.
template <class T>
void check_gemm(int64_t M, int64_t N, int64_t K, bool ta, bool tb, T alpha, T beta, int threads, std::mt19937& gen) {
    const auto A = random_vec<T>(size_t(M * K), gen), B = random_vec<T>(size_t(K * N), gen);
    auto C = random_vec<T>(size_t(M * N), gen);
    auto R = C;
    const int64_t rsA = ta ? 1 : K, csA = ta ? M : 1;
    const int64_t rsB = tb ? 1 : N, csB = tb ? K : 1;
    gemm_threads<T>(threads, M, N, K, alpha, A.data(), rsA, csA, B.data(), rsB, csB, beta, C.data(), N, 1);
    gemm_reference<T>(M, N, K, alpha, A.data(), rsA, csA, B.data(), rsB, csB, beta, R.data(), N, 1);
    const double tol = std::is_same_v<T, float> ? 2e-5 * double(K + 8) : 1e-12 * double(K + 8);
    double worst = 0;
    for (size_t i = 0; i < C.size(); ++i) worst = std::max(worst, std::abs(double(C[i]) - double(R[i])));
    INFO("M=" << M << " N=" << N << " K=" << K << " ta=" << ta << " tb=" << tb << " alpha=" << alpha
              << " beta=" << beta << " threads=" << threads << " kernel=" << gemm_kernel_name());
    CHECK(worst <= tol);
}

std::vector<GemmKernel> kernels_to_test() {
    std::vector<GemmKernel> ks = {GemmKernel::Generic};
    if (gemm_kernel_supported(GemmKernel::Avx2)) ks.push_back(GemmKernel::Avx2);
    if (gemm_kernel_supported(GemmKernel::Avx512)) ks.push_back(GemmKernel::Avx512);
    return ks;
}

struct KernelRestore {
    GemmKernel k = gemm_kernel();
    ~KernelRestore() { set_gemm_kernel(k); }
};

}  // namespace

TEST_CASE("gemm matches the reference for every kernel, layout and edge size") {
    KernelRestore restore;
    std::mt19937 gen(42);
    const std::vector<std::tuple<int64_t, int64_t, int64_t>> sizes = {
        {1, 1, 1}, {2, 3, 4}, {7, 13, 5}, {6, 16, 1}, {14, 32, 9}, {17, 33, 65}, {64, 64, 64},
        {100, 1, 300}, {1, 100, 300}, {129, 77, 257}, {200, 300, 520}, {5, 4100, 3}};
    for (GemmKernel k : kernels_to_test()) {
        REQUIRE(set_gemm_kernel(k));
        for (auto [M, N, K] : sizes)
            for (int layout = 0; layout < 4; ++layout) {
                check_gemm<float>(M, N, K, layout & 1, layout & 2, 1.0f, 0.0f, 1, gen);
                check_gemm<double>(M, N, K, layout & 1, layout & 2, 1.0, 0.0, 1, gen);
            }
        check_gemm<float>(67, 45, 300, false, false, 0.5f, 2.0f, 1, gen);
        check_gemm<double>(67, 45, 300, true, false, -1.5, 0.25, 1, gen);
        check_gemm<float>(300, 290, 280, false, true, 1.0f, 1.0f, 4, gen);
        check_gemm<double>(300, 290, 280, true, true, 1.0, 0.0, 4, gen);
        check_gemm<float>(9, 2000, 600, false, false, 1.0f, 0.0f, 4, gen);  // few rows: column split
    }
}

TEST_CASE("gemm beta = 0 ignores NaN in C, K = 0 scales C") {
    std::vector<float> A(4, 1), B(4, 1), C(4, std::numeric_limits<float>::quiet_NaN());
    gemm<float>(2, 2, 2, 1, A.data(), 2, 1, B.data(), 2, 1, 0, C.data(), 2, 1);
    for (float c : C) CHECK(c == 2);
    std::vector<float> D(4, 3);
    gemm<float>(2, 2, 0, 1, A.data(), 0, 1, B.data(), 2, 1, 2, D.data(), 2, 1);
    for (float d : D) CHECK(d == 6);
}

TEST_CASE("gemm writes to a strided C") {
    std::mt19937 gen(5);
    const int64_t M = 37, N = 29, K = 50;
    const auto A = random_vec<float>(size_t(M * K), gen), B = random_vec<float>(size_t(K * N), gen);
    std::vector<float> C(size_t(M * N)), R(size_t(M * N));
    gemm<float>(M, N, K, 1, A.data(), K, 1, B.data(), N, 1, 0, C.data(), 1, M);  // column-major C
    gemm_reference<float>(M, N, K, 1, A.data(), K, 1, B.data(), N, 1, 0, R.data(), 1, M);
    for (size_t i = 0; i < C.size(); ++i) CHECK(C[i] == doctest::Approx(R[i]).epsilon(1e-4));
}

TEST_CASE("kernel selection") {
    KernelRestore restore;
    CHECK(set_gemm_kernel(GemmKernel::Generic));
    CHECK(gemm_kernel() == GemmKernel::Generic);
    CHECK(std::string(gemm_kernel_name()).find("generic") == 0);
    CHECK(set_gemm_kernel(GemmKernel::Auto));
}
