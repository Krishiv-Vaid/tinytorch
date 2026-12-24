// Collectives with threads as ranks (each has its own sockets), so that the sanitizers
// see all of them. distributed_check runs real processes.
#include <atomic>
#include <filesystem>
#include <mutex>
#include <thread>

#include "helpers.h"
#include "tinytorch/distributed.h"

#if defined(__unix__) || defined(__APPLE__)

using namespace tt::dist;
using namespace std::chrono_literals;

namespace {
// Runs f(group) on `world` ranks and returns each rank's error message ("" if none).
std::vector<std::string> on_ranks(int world, const std::function<void(ProcessGroup&)>& f, std::chrono::milliseconds timeout = 30s) {
    static std::atomic<int> counter{0};
    const auto dir = temp_path("tt_ring" + std::to_string(counter++));
    std::filesystem::create_directories(dir);
    std::vector<std::string> errors(static_cast<size_t>(world));
    std::vector<std::thread> threads;
    for (int r = 0; r < world; ++r)
        threads.emplace_back([&, r] {
            try {
                ProcessGroup g(dir.string(), r, world, timeout);
                f(g);
            } catch (const std::exception& e) {
                errors[size_t(r)] = e.what();
            }
        });
    for (auto& t : threads) t.join();
    CHECK(std::filesystem::is_empty(dir));  // sockets are removed
    std::filesystem::remove_all(dir);
    return errors;
}
void check_no_errors(const std::vector<std::string>& e) {
    for (auto& m : e) CHECK(m == "");
}
}  // namespace

TEST_CASE("distributed: collectives agree with their definition for every world size, length and root") {
    for (int world : {1, 2, 3, 4, 5}) {
        // Shorter than the ring, not divisible by it, empty, and several broadcast blocks
        // and far more than a socket buffer.
        for (size_t n : {size_t(0), size_t(1), size_t(3), size_t(7), size_t(1000), size_t(400'001)}) {
            CAPTURE(world);
            CAPTURE(n);
            std::vector<std::vector<float>> reduced(static_cast<size_t>(world)), cast = reduced, gathered = reduced;
            std::vector<int64_t> sent(static_cast<size_t>(world));
            const int root = world / 2;
            check_no_errors(on_ranks(world, [&](ProcessGroup& g) {
                const size_t r = size_t(g.rank());
                std::vector<float> x(n);
                for (size_t i = 0; i < n; ++i) x[i] = float((i * 7 + r * 13) % 101);  // sums are exact in float
                reduced[r] = cast[r] = x;
                gathered[r].resize(n * size_t(world));
                g.all_reduce(reduced[r]);
                sent[r] = g.payload_bytes_sent();
                g.barrier();
                g.broadcast(cast[r], root);
                g.all_gather(x, gathered[r]);
            }));
            int64_t total = 0;
            for (size_t r = 0; r < size_t(world); ++r) {
                int wrong = 0;
                for (size_t i = 0; i < n; ++i) {
                    float sum = 0;
                    for (size_t q = 0; q < size_t(world); ++q) {
                        const float v = float((i * 7 + q * 13) % 101);
                        sum += v;
                        wrong += gathered[r][q * n + i] != v;
                    }
                    wrong += reduced[r][i] != sum;
                    wrong += cast[r][i] != float((i * 7 + size_t(root) * 13) % 101);
                }
                CHECK(wrong == 0);
                total += sent[r];
            }
            CHECK(total == int64_t(2 * (size_t(world) - 1) * n * sizeof(float)));  // the ring's bandwidth bound
        }
    }
}

TEST_CASE("distributed: all_reduce gives every rank the same bits even when sums round") {
    std::vector<std::vector<float>> out(4);
    check_no_errors(on_ranks(4, [&](ProcessGroup& g) {
        std::vector<float> x(10'007);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 1.7f + float(g.rank())) * std::pow(10.0f, float(g.rank() * 2));
        g.all_reduce(x);
        out[size_t(g.rank())] = x;
    }));
    for (size_t r = 1; r < 4; ++r) CHECK(out[r] == out[0]);
}

TEST_CASE("distributed: mismatched calls, lost ranks and missing ranks raise errors on every rank") {
    SUBCASE("different lengths") {
        const auto e = on_ranks(3, [](ProcessGroup& g) {
            std::vector<float> x(g.rank() == 1 ? 10u : 11u);
            g.all_reduce(x);
        });
        for (auto& m : e) CHECK(m != "");
    }
    SUBCASE("different collectives") {
        const auto e = on_ranks(2, [](ProcessGroup& g) {
            std::vector<float> x(8);
            if (g.rank() == 0) g.all_reduce(x);
            else g.broadcast(x);
        });
        for (auto& m : e) CHECK(m != "");
    }
    SUBCASE("a rank leaves") {
        const auto e = on_ranks(3, [](ProcessGroup& g) {
            if (g.rank() == 2) return;
            std::vector<float> x(500'000);
            for (int i = 0; i < 2; ++i) g.all_reduce(x);
        });
        CHECK(e[0] != "");
        CHECK(e[1] != "");
        CHECK(e[2] == "");
    }
    SUBCASE("a rank hangs") {
        const auto e = on_ranks(2, [](ProcessGroup& g) {
            if (g.rank() == 1) return std::this_thread::sleep_for(600ms);
            g.barrier();
        }, 200ms);
        CHECK(e[0].find("timed out") != std::string::npos);
    }
    SUBCASE("a closed group stays closed") {
        const auto e = on_ranks(2, [](ProcessGroup& g) {
            std::vector<float> x(g.rank() == 0 ? 1u : 2u);
            CHECK_THROWS_AS(g.all_reduce(x), tt::Error);
            g.barrier();
        });
        for (auto& m : e) CHECK(m.find("closed") != std::string::npos);
    }
    SUBCASE("nobody else joins") {
        const auto dir = temp_path("tt_ring_alone");
        std::filesystem::create_directories(dir);
        CHECK_THROWS_AS(ProcessGroup(dir.string(), 0, 2, 50ms), tt::Error);
        CHECK(std::filesystem::is_empty(dir));
        CHECK_THROWS_AS(ProcessGroup(dir.string(), 2, 2, 50ms), tt::Error);
        CHECK_THROWS_AS(ProcessGroup(std::string(200, 'x'), 0, 2, 50ms), tt::Error);
        std::filesystem::remove_all(dir);
    }
}

TEST_CASE("distributed: average_gradients weights ranks and handles unused parameters") {
    struct Three : nn::Module {
        Tensor a, b, c;
        Three() {
            a = register_parameter("a", Tensor::ones({2}));
            b = register_parameter("b", Tensor::ones({3}));
            c = register_parameter("c", Tensor::ones({1}));
        }
        Tensor forward(const Tensor& x) override { return x; }
        std::string name() const override { return "Three"; }
    };
    check_no_errors(on_ranks(2, [&](ProcessGroup& g) {
        Three m;
        m.a.data()[0] = float(g.rank() + 5);
        DataParallel dp(g, m);
        if (m.a.data()[0] != 5.0f) throw std::runtime_error("parameters were not broadcast");
        m.a.set_grad(Tensor::full({2}, g.rank() == 0 ? 1.0f : 5.0f));
        if (g.rank() == 1) m.b.set_grad(Tensor::full({3}, 4.0f));
        dp.average_gradients(g.rank() == 0 ? 3.0 : 1.0);
        if (m.a.grad().to_vector() != std::vector<float>(2, 2.0f)) throw std::runtime_error("wrong weighted mean");
        if (m.b.grad().to_vector() != std::vector<float>(3, 1.0f)) throw std::runtime_error("a missing gradient must count as zero");
        if (m.c.grad().defined()) throw std::runtime_error("no rank had a gradient");
    }));
}

#endif
