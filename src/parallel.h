#pragma once
// Internal: parallel_for over an index range.

#include <algorithm>
#include <cstdint>
#include <exception>

#include "tinytorch/parallel.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tt::detail {

// Splits [begin, end) into at most num_threads() parts of at least `grain` and
// calls f(part, begin_i, end_i) once for each. Runs serially (part 0) for short
// ranges and inside another parallel region. `part` is below num_threads(), so
// it can index per-part buffers; the OpenMP thread id cannot, because inside a
// caller's own region it counts the caller's team.
//
// Every part runs whatever team OpenMP delivers: OMP_THREAD_LIMIT, OMP_DYNAMIC
// or a loaded machine can make the team smaller than requested, so parts are
// dealt out round-robin over the actual team instead of assuming part == thread.
// The first exception thrown by f is rethrown on the calling thread.
template <class F>
void parallel_parts(int64_t begin, int64_t end, int64_t grain, const F& f) {
    const int64_t n = end - begin;
    if (n <= 0) return;
#ifdef _OPENMP
    const int nt_max = num_threads();
    grain = std::max<int64_t>(grain, 1);
    if (nt_max > 1 && n > grain && !omp_in_parallel()) {
        const int64_t nt = std::min<int64_t>(nt_max, (n - 1) / grain + 1);
        if (nt > 1) {
            const int64_t chunk = (n + nt - 1) / nt;
            std::exception_ptr error;
            // Always start the full team: libgomp re-forms its thread pool when
            // consecutive regions ask for different team sizes, which costs more
            // than letting the surplus threads return immediately.
#pragma omp parallel num_threads(nt_max)
            {
                const int64_t team = omp_get_num_threads();
                for (int64_t t = omp_get_thread_num(); t < nt; t += team) {
                    const int64_t b = begin + t * chunk;
                    const int64_t e = std::min(end, b + chunk);
                    if (b >= e) continue;
                    try {
                        f(t, b, e);
                    } catch (...) {  // must not leave the parallel region
#pragma omp critical(tt_parallel_error)
                        if (!error) error = std::current_exception();
                    }
                }
            }
            if (error) std::rethrow_exception(error);
            return;
        }
    }
#endif
    (void)grain;
    f(int64_t(0), begin, end);
}

// Calls f(begin_i, end_i) on disjoint chunks covering [begin, end).
template <class F>
void parallel_for(int64_t begin, int64_t end, int64_t grain, const F& f) {
    parallel_parts(begin, end, grain, [&f](int64_t, int64_t b, int64_t e) { f(b, e); });
}

}  // namespace tt::detail
