#pragma once
// Timing statistics and a record of the machine and build, shared by the benchmarks.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "bench_config.h"
#include "tinytorch/tinytorch.h"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/utsname.h>
#endif

struct Stats {
    std::vector<double> samples;  // seconds, sorted
    double min() const { return samples.front(); }
    double median() const { return quantile(0.5); }
    double mean() const { return std::accumulate(samples.begin(), samples.end(), 0.0) / double(samples.size()); }
    double stddev() const {
        if (samples.size() < 2) return 0;
        const double m = mean();
        double s = 0;
        for (double x : samples) s += (x - m) * (x - m);
        return std::sqrt(s / double(samples.size() - 1));
    }
    // Linear interpolation between order statistics.
    double quantile(double q) const {
        const double pos = q * double(samples.size() - 1);
        const size_t lo = size_t(pos), hi = std::min(lo + 1, samples.size() - 1);
        return samples[lo] + (samples[hi] - samples[lo]) * (pos - double(lo));
    }
};

// One warm-up call, then repeated calls until both min_seconds and min_reps are reached.
template <class F>
Stats measure(F&& f, double min_seconds = 0.3, int min_reps = 5, int max_reps = 100000) {
    using clock = std::chrono::steady_clock;
    f();
    Stats st;
    double total = 0;
    while ((total < min_seconds || int(st.samples.size()) < min_reps) && int(st.samples.size()) < max_reps) {
        const auto t0 = clock::now();
        f();
        const double dt = std::chrono::duration<double>(clock::now() - t0).count();
        st.samples.push_back(dt);
        total += dt;
    }
    std::sort(st.samples.begin(), st.samples.end());
    return st;
}

// The fastest run: the least noisy estimate of what the code can do.
template <class F>
double best_time(F&& f, double min_seconds = 0.3, int min_reps = 3) {
    return measure(f, min_seconds, min_reps).min();
}

inline std::string read_first_line(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    std::getline(f, s);
    return s;
}

inline long sysconf_cpus() {
    std::ifstream f("/proc/cpuinfo");
    long n = 0;
    for (std::string line; std::getline(f, line);) n += line.rfind("processor", 0) == 0;
    return n;
}

// Markdown lines describing the machine and the build.
inline std::string environment() {
    std::string cpu = "unknown";
    {
        std::ifstream f("/proc/cpuinfo");
        for (std::string line; std::getline(f, line);)
            if (line.rfind("model name", 0) == 0) {
                cpu = line.substr(line.find(':') + 2);
                break;
            }
    }
    std::string caches;
    for (int i = 0; i < 8; ++i) {
        const std::string d = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(i) + "/";
        const std::string level = read_first_line(d + "level"), type = read_first_line(d + "type"), size = read_first_line(d + "size");
        if (level.empty()) break;
        if (type == "Instruction") continue;
        caches += (caches.empty() ? "" : ", ") + std::string("L") + level + " " + size;
    }
    std::string os = "unknown";
#if defined(__unix__) || defined(__APPLE__)
    struct utsname u {};
    if (uname(&u) == 0) os = std::string(u.sysname) + " " + u.release + " " + u.machine;
#endif
    std::string s;
    s += "- CPU: " + cpu + " (" + std::to_string(std::max(1, int(sysconf_cpus()))) + " logical CPUs" +
         (caches.empty() ? "" : "; per-core " + caches) + ")\n";
    s += "- OS: " + os + "\n";
    s += "- Compiler: " + std::string(__VERSION__) + ", flags: " TT_BENCH_FLAGS "\n";
    s += "- TinyTorch " TINYTORCH_VERSION ", commit " TT_GIT_COMMIT ", GEMM kernel " + std::string(tt::gemm_kernel_name()) + "\n";
    s += "- Threads available: " + std::to_string(tt::num_threads()) + "\n";
    return s;
}

