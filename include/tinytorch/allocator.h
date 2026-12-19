#pragma once
// Memory for tensor storage and kernel scratch space.
//
//  * Allocator          - interface used for tensor storage.
//  * malloc_allocator() - aligned operator new/delete, no caching.
//  * caching_allocator()- size-binned free lists (the default): a training loop
//                         that allocates the same shapes every step stops
//                         calling the system allocator after the first step.
//  * Arena              - chunked bump-pointer allocator with mark/release.
//  * ArenaScope         - RAII: tensors created on this thread while a scope is
//                         alive are bump-allocated from a pooled arena. The
//                         arena is recycled once the scope has ended and every
//                         tensor allocated from it has been freed, so a tensor
//                         that outlives its scope is still valid.
//  * scratch_arena()    - per-thread arena for kernel workspaces (GEMM packing,
//                         im2col); pair with ScratchMark.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tt {

inline constexpr size_t kAlignment = 64;  // cache line; also satisfies AVX-512 loads

void* aligned_alloc_bytes(size_t bytes, size_t align = kAlignment);
void aligned_free_bytes(void* p, size_t align = kAlignment);

class Allocator {
public:
    virtual ~Allocator() = default;
    virtual void* allocate(size_t bytes) = 0;
    virtual void deallocate(void* p, size_t bytes) = 0;
    virtual const char* name() const = 0;
};

struct AllocatorStats {
    uint64_t allocations = 0;         // calls to allocate()
    uint64_t system_allocations = 0;  // calls that reached the system allocator
    uint64_t bytes_in_use = 0;
    uint64_t peak_bytes_in_use = 0;
    uint64_t bytes_cached = 0;        // free blocks held for reuse
};

Allocator* malloc_allocator();
Allocator* caching_allocator();

// Allocator used for new tensor storage (outside an ArenaScope).
Allocator* default_allocator();
void set_default_allocator(Allocator* a);

AllocatorStats allocator_stats(Allocator* a);
void reset_allocator_stats(Allocator* a);
// Returns cached free blocks of the caching allocator to the system.
void empty_cache();

class Arena {
public:
    explicit Arena(size_t chunk_bytes = size_t(1) << 20);
    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void* allocate(size_t bytes, size_t align = kAlignment);
    template <class T>
    T* allocate_array(size_t n) {
        return static_cast<T*>(allocate(n * sizeof(T), alignof(T) > kAlignment ? alignof(T) : kAlignment));
    }

    struct Marker {
        size_t chunk = 0;
        size_t offset = 0;
    };
    Marker mark() const { return {current_, chunks_.empty() ? 0 : chunks_[current_].used}; }
    // Frees everything allocated after `m` (LIFO).
    void release(Marker m);
    // Frees everything. If the arena had to grow, its chunks are merged into a
    // single chunk of the combined size so the next round needs no growth.
    void reset();

    size_t bytes_used() const;
    size_t bytes_reserved() const;
    size_t peak_bytes() const { return peak_; }
    size_t num_chunks() const { return chunks_.size(); }
    uint64_t system_allocations() const { return system_allocations_; }

private:
    struct Chunk {
        std::byte* data;
        size_t size;
        size_t used;
    };
    void add_chunk(size_t min_bytes);

    std::vector<Chunk> chunks_;
    size_t current_ = 0;
    size_t chunk_bytes_;
    size_t peak_ = 0;
    uint64_t system_allocations_ = 0;
};

class ArenaScope {
public:
    explicit ArenaScope(size_t chunk_bytes = size_t(8) << 20);
    ~ArenaScope();
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;

    // Allocates `bytes` for tensor storage from the innermost active scope.
    // Returns nullptr when no scope is active. `keepalive` receives a handle
    // that keeps the arena from being recycled.
    static void* allocate(size_t bytes, std::shared_ptr<void>& keepalive);
    static bool active();

    const Arena& arena() const { return *arena_; }

private:
    std::shared_ptr<Arena> arena_;
    ArenaScope* previous_;
    bool suspended_ = false;
    friend class NoArenaGuard;
};

// Temporarily routes allocations to the default allocator inside an ArenaScope
// (used for parameter gradients and optimizer state, which must outlive a step).
class NoArenaGuard {
public:
    NoArenaGuard();
    ~NoArenaGuard();
    NoArenaGuard(const NoArenaGuard&) = delete;
    NoArenaGuard& operator=(const NoArenaGuard&) = delete;

private:
    ArenaScope* saved_;
};

// Number of arenas parked in the pool, waiting for reuse (for tests and stats).
size_t arena_pool_size();

Arena& scratch_arena();

class ScratchMark {
public:
    ScratchMark() : arena_(scratch_arena()), mark_(arena_.mark()) {}
    ~ScratchMark() { arena_.release(mark_); }
    ScratchMark(const ScratchMark&) = delete;
    ScratchMark& operator=(const ScratchMark&) = delete;
    Arena& arena() { return arena_; }

private:
    Arena& arena_;
    Arena::Marker mark_;
};

}  // namespace tt
