#pragma once
#include <algorithm>
#include <chrono>
#include <vector>

// Runs f until at least `min_seconds` have passed (and at least `min_reps`
// times) after one warm-up call; returns the fastest single run in seconds.
template <class F>
double best_time(F&& f, double min_seconds = 0.3, int min_reps = 3) {
    using clock = std::chrono::steady_clock;
    f();
    double best = 1e30, total = 0;
    int reps = 0;
    while (total < min_seconds || reps < min_reps) {
        const auto t0 = clock::now();
        f();
        const double dt = std::chrono::duration<double>(clock::now() - t0).count();
        best = std::min(best, dt);
        total += dt;
        ++reps;
    }
    return best;
}
