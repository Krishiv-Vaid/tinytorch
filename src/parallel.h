#pragma once
// Internal: parallel_for over an index range.

#include <algorithm>
#include <cstdint>

#include "tinytorch/parallel.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tt::detail {

// Calls f(begin_i, end_i) on disjoint chunks covering [begin, end). Runs
// serially for ranges below `grain` or when already inside a parallel region.
template <class F>
void parallel_for(int64_t begin, int64_t end, int64_t grain, const F& f) {
    const int64_t n = end - begin;
    if (n <= 0) return;
#ifdef _OPENMP
    const int nt_max = num_threads();
    if (nt_max > 1 && n > grain && !omp_in_parallel()) {
        const int64_t nt = std::min<int64_t>(nt_max, (n + grain - 1) / std::max<int64_t>(grain, 1));
        if (nt > 1) {
            const int64_t chunk = (n + nt - 1) / nt;
#pragma omp parallel num_threads(static_cast<int>(nt))
            {
                const int64_t b = begin + omp_get_thread_num() * chunk;
                const int64_t e = std::min(end, b + chunk);
                if (b < e) f(b, e);
            }
            return;
        }
    }
#endif
    (void)grain;
    f(begin, end);
}

inline int thread_id() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

}  // namespace tt::detail
