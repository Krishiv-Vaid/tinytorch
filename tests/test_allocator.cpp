#include "helpers.h"

TEST_CASE("arena: alignment, mark/release, reset merges chunks") {
    Arena a(4096);
    void* p1 = a.allocate(10);
    void* p2 = a.allocate(100, 256);
    CHECK(reinterpret_cast<uintptr_t>(p1) % 64 == 0);
    CHECK(reinterpret_cast<uintptr_t>(p2) % 256 == 0);
    const auto m = a.mark();
    const size_t used = a.bytes_used();
    a.allocate(3000);
    a.allocate(10000);  // forces a new chunk
    CHECK(a.num_chunks() >= 2);
    a.release(m);
    CHECK(a.bytes_used() == used);
    void* p3 = a.allocate(8);
    CHECK(p3 != nullptr);
    const size_t reserved = a.bytes_reserved();
    a.reset();
    CHECK(a.num_chunks() == 1);
    CHECK(a.bytes_reserved() == reserved);
    CHECK(a.bytes_used() == 0);
    const auto sys = a.system_allocations();
    a.allocate(10000);
    a.allocate(3000);
    CHECK(a.system_allocations() == sys);  // the merged chunk fits a whole round
}

TEST_CASE("caching allocator reuses blocks") {
    Allocator* c = caching_allocator();
    { auto warm = Tensor::empty({1000}); }
    reset_allocator_stats(c);
    for (int i = 0; i < 100; ++i) {
        auto t = Tensor::empty({1000});
        t.fill_(1);
    }
    const auto s = allocator_stats(c);
    CHECK(s.allocations == 100);
    CHECK(s.system_allocations == 0);
}

TEST_CASE("ArenaScope: tensors come from the arena and may outlive the scope") {
    Tensor survivor;
    const size_t pooled_before = arena_pool_size();
    {
        ArenaScope scope(1 << 16);
        auto a = Tensor::ones({100});
        auto b = a * 2;
        CHECK(b.storage()->from_arena());
        CHECK(scope.arena().bytes_used() >= 2 * 100 * sizeof(float));
        survivor = b;
        {
            NoArenaGuard guard;
            CHECK_FALSE(Tensor::ones({4}).storage()->from_arena());
        }
    }
    CHECK_FALSE(Tensor::ones({4}).storage()->from_arena());
    // The arena stays alive while `survivor` uses it...
    CHECK_VEC(survivor.slice(0, 0, 3), {2, 2, 2});
    CHECK(arena_pool_size() <= pooled_before);
    survivor = Tensor();
    // ...and returns to the pool once the last tensor is gone.
    CHECK(arena_pool_size() >= 1);
}

TEST_CASE("ArenaScope training step: parameter grads and optimizer state escape the arena") {
    manual_seed(0);
    nn::Linear layer(8, 4);
    optim::Adam opt(layer.parameters(), {.lr = 1e-2});
    for (int step = 0; step < 3; ++step) {
        ArenaScope scope;
        opt.zero_grad();
        auto loss = square(layer(Tensor::randn({16, 8}))).mean();
        loss.backward();
        opt.step();
        for (auto& p : layer.parameters()) CHECK_FALSE(p.grad().storage()->from_arena());
    }
    opt.zero_grad();
    CHECK(arena_pool_size() >= 1);
}
