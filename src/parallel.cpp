#include "tinytorch/parallel.h"

#include <atomic>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tt {

namespace {
int default_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
std::atomic<int> g_threads{0};
}  // namespace

int num_threads() {
    const int n = g_threads.load(std::memory_order_relaxed);
    if (n > 0) return n;
    static const int def = default_threads();
    return def;
}

void set_num_threads(int n) {
#ifdef _OPENMP
    g_threads.store(n > 0 ? n : 0, std::memory_order_relaxed);
#else
    (void)n;
#endif
}

}  // namespace tt
