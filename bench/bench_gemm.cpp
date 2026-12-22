// GFLOP/s of TinyTorch's GEMM kernels versus OpenBLAS (sgemm/dgemm),
// single-threaded and with all threads.
//
//   bench_gemm [--threads N] [--double] [--quick] [--csv] [--kernel generic|avx2|avx512]

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bench_common.h"
#include "tinytorch/tinytorch.h"

#ifdef TT_HAVE_OPENBLAS
#include <cblas.h>
extern "C" void openblas_set_num_threads(int);
extern "C" char* openblas_get_corename(void);
#endif

namespace {

struct Shape3 {
    int64_t m, n, k;
    const char* label;
};

template <class T>
double gflops(double seconds, const Shape3& s) {
    return 2.0 * double(s.m) * double(s.n) * double(s.k) / seconds * 1e-9;
}

template <class T>
void run(const std::vector<Shape3>& shapes, int threads, bool csv, const std::string& only) {
    using tt::GemmKernel;
    std::vector<GemmKernel> kernels;
    for (auto [k, name] : {std::pair{GemmKernel::Generic, "generic"}, {GemmKernel::Avx2, "avx2"}, {GemmKernel::Avx512, "avx512"}})
        if (tt::gemm_kernel_supported(k) && (only.empty() || only == name)) kernels.push_back(k);
    const char* type = sizeof(T) == 4 ? "float" : "double";

    if (csv) {
        std::printf("type,threads,shape,m,n,k");
        for (auto k : kernels) std::printf(",%s", tt::gemm_kernel_name(k, sizeof(T) == 8));
#ifdef TT_HAVE_OPENBLAS
        std::printf(",openblas");
#endif
        std::printf("\n");
    } else {
        std::printf("\n%s, %d thread%s, GFLOP/s (higher is better)\n\n| shape | M x N x K |", type, threads,
                    threads == 1 ? "" : "s");
        for (auto k : kernels) std::printf(" %s |", tt::gemm_kernel_name(k, sizeof(T) == 8));
#ifdef TT_HAVE_OPENBLAS
        std::printf(" OpenBLAS | best TinyTorch / OpenBLAS |");
#endif
        std::printf("\n|---|---|");
        for (size_t i = 0; i < kernels.size(); ++i) std::printf("---:|");
#ifdef TT_HAVE_OPENBLAS
        std::printf("---:|---:|");
#endif
        std::printf("\n");
    }

    std::mt19937 gen(1);
    std::uniform_real_distribution<double> d(-1, 1);
    for (const auto& s : shapes) {
        std::vector<T> A(size_t(s.m * s.k)), B(size_t(s.k * s.n)), C(size_t(s.m * s.n));
        for (auto& x : A) x = T(d(gen));
        for (auto& x : B) x = T(d(gen));
        const double secs = s.m * s.n * s.k > (1 << 27) ? 0.6 : 0.25;
        std::vector<double> results;
        for (auto k : kernels) {
            tt::set_gemm_kernel(k);
            const double t = best_time([&] {
                tt::gemm_threads<T>(threads, s.m, s.n, s.k, T(1), A.data(), s.k, 1, B.data(), s.n, 1, T(0), C.data(),
                                    s.n, 1);
            }, secs);
            results.push_back(gflops<T>(t, s));
        }
        tt::set_gemm_kernel(GemmKernel::Auto);
        double best_tt = 0;
        for (double r : results) best_tt = std::max(best_tt, r);
#ifdef TT_HAVE_OPENBLAS
        openblas_set_num_threads(threads);
        const double tb = best_time([&] {
            if constexpr (sizeof(T) == 4)
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(s.m), int(s.n), int(s.k), 1.0f, A.data(),
                            int(s.k), B.data(), int(s.n), 0.0f, C.data(), int(s.n));
            else
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(s.m), int(s.n), int(s.k), 1.0, A.data(),
                            int(s.k), B.data(), int(s.n), 0.0, C.data(), int(s.n));
        }, secs);
        const double blas = gflops<T>(tb, s);
#endif
        if (csv) {
            std::printf("%s,%d,%s,%lld,%lld,%lld", type, threads, s.label, (long long)s.m, (long long)s.n,
                        (long long)s.k);
            for (double r : results) std::printf(",%.1f", r);
#ifdef TT_HAVE_OPENBLAS
            std::printf(",%.1f", blas);
#endif
            std::printf("\n");
        } else {
            std::printf("| %s | %lld x %lld x %lld |", s.label, (long long)s.m, (long long)s.n, (long long)s.k);
            for (double r : results) std::printf(" %.1f |", r);
#ifdef TT_HAVE_OPENBLAS
            std::printf(" %.1f | %.2fx |", blas, best_tt / blas);
#endif
            std::printf("\n");
        }
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int threads = tt::num_threads();
    bool dbl = false, quick = false, csv = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--double")) dbl = true;
        else if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--csv")) csv = true;
        else if (!std::strcmp(argv[i], "--kernel") && i + 1 < argc) only = argv[++i];
    }
    std::vector<Shape3> shapes = {
        {64, 64, 64, "square"},      {128, 128, 128, "square"},   {256, 256, 256, "square"},
        {512, 512, 512, "square"},   {1024, 1024, 1024, "square"}, {2048, 2048, 2048, "square"},
        {256, 1024, 784, "MLP fwd"}, {784, 1024, 256, "MLP dW"},  {64, 3136, 288, "conv im2col"},
        {4096, 64, 4096, "tall-skinny"},
    };
    if (quick) shapes = {{256, 256, 256, "square"}, {1024, 1024, 1024, "square"}};
    if (!csv) {
        std::printf("TinyTorch GEMM benchmark (fastest of repeated runs).\n\n%s\nActive kernel: %s", environment().c_str(), tt::gemm_kernel_name());
#ifdef TT_HAVE_OPENBLAS
        std::printf("; OpenBLAS core: %s", openblas_get_corename());
#endif
        std::printf("\n");
    }
    if (dbl) run<double>(shapes, threads, csv, only);
    else run<float>(shapes, threads, csv, only);
}
