#pragma once
// A reference-counted, 64-byte aligned block of bytes that one or more tensor
// views share. The version counter is bumped by every in-place write, so
// autograd can detect a saved tensor that was modified after being saved.

#include <cstddef>
#include <cstdint>
#include <memory>

#include "tinytorch/allocator.h"

namespace tt {

class Storage {
public:
    // Allocates from the active ArenaScope, or else from default_allocator().
    static std::shared_ptr<Storage> create(size_t nbytes);

    Storage(void* data, size_t nbytes, Allocator* alloc, std::shared_ptr<void> keepalive)
        : data_(static_cast<std::byte*>(data)), nbytes_(nbytes), alloc_(alloc),
          keepalive_(std::move(keepalive)), id_(next_id()) {}
    ~Storage();
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    std::byte* data() const { return data_; }
    size_t nbytes() const { return nbytes_; }
    uint64_t version() const { return version_; }
    void bump_version() { ++version_; }
    // Increases with creation order; graph capture uses it to tell tensors that
    // existed before the capture from ones made during it.
    uint64_t id() const { return id_; }
    static uint64_t next_id();
    // True if this block lives in an ArenaScope's arena.
    bool from_arena() const { return alloc_ == nullptr; }

private:
    std::byte* data_;
    size_t nbytes_;
    Allocator* alloc_;                 // null for arena memory (freed with the arena)
    std::shared_ptr<void> keepalive_;  // keeps the owning arena alive
    uint64_t version_ = 0;
    uint64_t id_;
};

}  // namespace tt
