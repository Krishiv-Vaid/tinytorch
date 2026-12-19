#include "tinytorch/allocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <mutex>
#include <new>

#include "tinytorch/error.h"

namespace tt {

void* aligned_alloc_bytes(size_t bytes, size_t align) {
    if (bytes == 0) bytes = align;
    return ::operator new(bytes, std::align_val_t(align));
}

void aligned_free_bytes(void* p, size_t align) {
    if (p) ::operator delete(p, std::align_val_t(align));
}

namespace {

struct Counters {
    std::atomic<uint64_t> allocations{0}, system_allocations{0}, bytes_in_use{0}, peak{0};
    void on_alloc(size_t bytes, bool system) {
        allocations.fetch_add(1, std::memory_order_relaxed);
        if (system) system_allocations.fetch_add(1, std::memory_order_relaxed);
        const uint64_t now = bytes_in_use.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        uint64_t p = peak.load(std::memory_order_relaxed);
        while (now > p && !peak.compare_exchange_weak(p, now, std::memory_order_relaxed)) {
        }
    }
    void on_free(size_t bytes) { bytes_in_use.fetch_sub(bytes, std::memory_order_relaxed); }
};

class MallocAllocator final : public Allocator {
public:
    void* allocate(size_t bytes) override {
        counters.on_alloc(bytes, true);
        return aligned_alloc_bytes(bytes);
    }
    void deallocate(void* p, size_t bytes) override {
        counters.on_free(bytes);
        aligned_free_bytes(p);
    }
    const char* name() const override { return "malloc"; }
    Counters counters;
};

// Blocks are rounded up to a power of two (minimum 64 bytes) and kept on one
// free list per size class. Blocks above kMaxCachedBlock bypass the cache.
class CachingAllocator final : public Allocator {
public:
    static constexpr int kMinShift = 6;
    static constexpr int kMaxShift = 30;  // 1 GiB
    static constexpr size_t kCacheLimit = size_t(2) << 30;

    ~CachingAllocator() override { release_all(); }

    static int size_class(size_t bytes) {
        const size_t rounded = std::bit_ceil(std::max<size_t>(bytes, size_t(1) << kMinShift));
        return std::countr_zero(rounded);
    }

    void* allocate(size_t bytes) override {
        const int cls = size_class(bytes);
        if (cls > kMaxShift) {
            counters.on_alloc(bytes, true);
            return aligned_alloc_bytes(bytes);
        }
        const size_t block = size_t(1) << cls;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto& list = free_[cls];
            if (!list.empty()) {
                void* p = list.back();
                list.pop_back();
                cached_ -= block;
                counters.on_alloc(block, false);
                return p;
            }
        }
        counters.on_alloc(block, true);
        return aligned_alloc_bytes(block);
    }

    void deallocate(void* p, size_t bytes) override {
        if (!p) return;
        const int cls = size_class(bytes);
        if (cls > kMaxShift) {
            counters.on_free(bytes);
            aligned_free_bytes(p);
            return;
        }
        const size_t block = size_t(1) << cls;
        counters.on_free(block);
        std::lock_guard<std::mutex> lock(mu_);
        if (cached_ + block > kCacheLimit) {
            aligned_free_bytes(p);
            return;
        }
        free_[cls].push_back(p);
        cached_ += block;
    }

    void release_all() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& list : free_) {
            for (void* p : list) aligned_free_bytes(p);
            list.clear();
        }
        cached_ = 0;
    }

    size_t cached() {
        std::lock_guard<std::mutex> lock(mu_);
        return cached_;
    }

    const char* name() const override { return "caching"; }
    Counters counters;

private:
    std::mutex mu_;
    std::array<std::vector<void*>, kMaxShift + 1> free_;
    size_t cached_ = 0;
};

MallocAllocator& malloc_instance() {
    static MallocAllocator* a = new MallocAllocator();  // leaked: outlives static tensors
    return *a;
}
CachingAllocator& caching_instance() {
    static CachingAllocator* a = new CachingAllocator();
    return *a;
}
std::atomic<Allocator*> g_default{nullptr};

Counters* counters_of(Allocator* a) {
    if (a == &malloc_instance()) return &malloc_instance().counters;
    if (a == &caching_instance()) return &caching_instance().counters;
    return nullptr;
}

}  // namespace

Allocator* malloc_allocator() { return &malloc_instance(); }
Allocator* caching_allocator() { return &caching_instance(); }

Allocator* default_allocator() {
    Allocator* a = g_default.load(std::memory_order_acquire);
    return a ? a : caching_allocator();
}
void set_default_allocator(Allocator* a) { g_default.store(a, std::memory_order_release); }

AllocatorStats allocator_stats(Allocator* a) {
    AllocatorStats s;
    if (Counters* c = counters_of(a)) {
        s.allocations = c->allocations.load();
        s.system_allocations = c->system_allocations.load();
        s.bytes_in_use = c->bytes_in_use.load();
        s.peak_bytes_in_use = c->peak.load();
    }
    if (a == &caching_instance()) s.bytes_cached = caching_instance().cached();
    return s;
}

void reset_allocator_stats(Allocator* a) {
    if (Counters* c = counters_of(a)) {
        c->allocations = 0;
        c->system_allocations = 0;
        c->peak = c->bytes_in_use.load();
    }
}

void empty_cache() { caching_instance().release_all(); }

// ---------------------------------------------------------------- Arena

Arena::Arena(size_t chunk_bytes) : chunk_bytes_(std::max<size_t>(chunk_bytes, 4096)) {}

Arena::~Arena() {
    for (auto& c : chunks_) aligned_free_bytes(c.data);
}

void Arena::add_chunk(size_t min_bytes) {
    const size_t size = std::max(chunk_bytes_, min_bytes);
    chunks_.push_back({static_cast<std::byte*>(aligned_alloc_bytes(size)), size, 0});
    ++system_allocations_;
}

void* Arena::allocate(size_t bytes, size_t align) {
    TT_CHECK(align && (align & (align - 1)) == 0, "arena alignment must be a power of two");
    if (bytes == 0) bytes = 1;
    auto fits = [&](Chunk& c, size_t& off) {
        const auto base = reinterpret_cast<uintptr_t>(c.data);
        off = ((base + c.used + align - 1) & ~(uintptr_t(align) - 1)) - base;
        return off + bytes <= c.size;
    };
    size_t off = 0;
    if (!chunks_.empty() && fits(chunks_[current_], off)) {
        chunks_[current_].used = off + bytes;
    } else {
        // Later chunks are free (everything past `current_` was released).
        size_t i = chunks_.empty() ? 0 : current_ + 1;
        for (; i < chunks_.size(); ++i) {
            chunks_[i].used = 0;
            if (fits(chunks_[i], off)) break;
        }
        if (i == chunks_.size()) {
            add_chunk(bytes + align);
            fits(chunks_.back(), off);
        }
        current_ = i;
        chunks_[current_].used = off + bytes;
    }
    peak_ = std::max(peak_, bytes_used());
    return chunks_[current_].data + off;
}

void Arena::release(Marker m) {
    if (chunks_.empty()) return;
    current_ = m.chunk;
    chunks_[current_].used = m.offset;
    for (size_t i = current_ + 1; i < chunks_.size(); ++i) chunks_[i].used = 0;
}

void Arena::reset() {
    if (chunks_.size() > 1) {
        size_t total = 0;
        for (auto& c : chunks_) {
            total += c.size;
            aligned_free_bytes(c.data);
        }
        chunks_.clear();
        add_chunk(total);
    }
    if (!chunks_.empty()) chunks_[0].used = 0;
    current_ = 0;
}

size_t Arena::bytes_used() const {
    size_t n = 0;
    for (size_t i = 0; i <= current_ && i < chunks_.size(); ++i) n += chunks_[i].used;
    return n;
}

size_t Arena::bytes_reserved() const {
    size_t n = 0;
    for (auto& c : chunks_) n += c.size;
    return n;
}

// ---------------------------------------------------------------- ArenaScope

namespace {

thread_local ArenaScope* t_scope = nullptr;

struct ArenaPool {
    static constexpr size_t kMaxPooled = 4;
    std::mutex mu;
    std::vector<Arena*> arenas;

    Arena* take(size_t chunk_bytes) {
        {
            std::lock_guard<std::mutex> lock(mu);
            if (!arenas.empty()) {
                Arena* a = arenas.back();
                arenas.pop_back();
                return a;
            }
        }
        return new Arena(chunk_bytes);
    }
    void give(Arena* a) {
        a->reset();
        std::lock_guard<std::mutex> lock(mu);
        if (arenas.size() < kMaxPooled) {
            arenas.push_back(a);
            return;
        }
        delete a;
    }
};

ArenaPool& pool() {
    static ArenaPool* p = new ArenaPool();
    return *p;
}

}  // namespace

ArenaScope::ArenaScope(size_t chunk_bytes) : previous_(t_scope) {
    arena_ = std::shared_ptr<Arena>(pool().take(chunk_bytes), [](Arena* a) { pool().give(a); });
    t_scope = this;
}

ArenaScope::~ArenaScope() { t_scope = previous_; }

void* ArenaScope::allocate(size_t bytes, std::shared_ptr<void>& keepalive) {
    ArenaScope* s = t_scope;
    if (!s) return nullptr;
    keepalive = s->arena_;
    return s->arena_->allocate(bytes);
}

bool ArenaScope::active() { return t_scope != nullptr; }

NoArenaGuard::NoArenaGuard() : saved_(t_scope) { t_scope = nullptr; }
NoArenaGuard::~NoArenaGuard() { t_scope = saved_; }

size_t arena_pool_size() {
    std::lock_guard<std::mutex> lock(pool().mu);
    return pool().arenas.size();
}

Arena& scratch_arena() {
    thread_local Arena arena(size_t(4) << 20);
    return arena;
}

}  // namespace tt
