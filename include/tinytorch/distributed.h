#pragma once
// Data-parallel training over several processes on one machine.
//
// The processes form a ring of Unix-domain sockets inside a directory, so nothing
// listens on the network and file permissions decide who can take part. POSIX only.

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "tinytorch/nn.h"
#include "tinytorch/tensor.h"

namespace tt::dist {

// Every rank must call the same collectives with the same sizes in the same order.
// A mismatch, a dead peer or a timeout throws tt::Error and closes this rank's
// connections, so the error reaches the other ranks instead of leaving them waiting.
// Not thread safe.
class ProcessGroup {
public:
    // Blocks until all `world` ranks have joined. `dir` must be the same for all of
    // them, private to the user, and not in use by another group.
    ProcessGroup(const std::string& dir, int rank, int world, std::chrono::milliseconds timeout = std::chrono::seconds(60));
    ~ProcessGroup();
    ProcessGroup(const ProcessGroup&) = delete;
    ProcessGroup& operator=(const ProcessGroup&) = delete;

    int rank() const { return rank_; }
    int world() const { return world_; }

    // Sum over all ranks, by ring reduce-scatter and all-gather. Every rank receives
    // the same bits, because each element is summed in one place and then copied.
    void all_reduce(std::span<float> x);
    void broadcast(std::span<float> x, int root = 0);
    // Rank r's x lands in out[r * x.size() ...].
    void all_gather(std::span<const float> x, std::span<float> out);
    void barrier();

    int64_t payload_bytes_sent() const { return sent_; }  // without headers

private:
    void begin(uint32_t kind, uint64_t count, uint32_t arg);
    // Sends to the next rank and receives from the previous one at the same time;
    // doing one after the other would deadlock once the socket buffers are full.
    void exchange(const void* out, size_t out_bytes, void* in, size_t in_bytes);
    void close_all();

    int rank_, world_, next_ = -1, prev_ = -1;
    std::chrono::milliseconds timeout_;
    uint64_t seq_ = 0;
    int64_t sent_ = 0;
    std::vector<float> scratch_;
};

// Keeps replicas of a model in step. Construction copies rank 0's parameters and
// buffers to every rank; afterwards call average_gradients() between backward() and
// the optimizer step.
class DataParallel {
public:
    DataParallel(ProcessGroup& group, nn::Module& model);
    // Replaces each gradient by the mean over ranks, weighted by `weight`: pass the
    // local batch size when shards differ and the loss is a mean. A parameter without
    // a gradient counts as zero, unless no rank has one, in which case it stays unset.
    void average_gradients(double weight = 1.0);
    // Copies rank 0's buffers (running statistics) to every rank, e.g. before saving.
    void sync_buffers();

private:
    ProcessGroup& group_;
    std::vector<Tensor> params_, buffers_;
    std::vector<float> flat_;
};

// Forks `world` processes that each run f(rank, dir) with a fresh private
// directory, waits for them and returns the number that failed (threw or returned
// nonzero). Call it before the first tensor operation: a forked child must not
// inherit a running OpenMP thread pool.
int launch(int world, const std::function<int(int rank, const std::string& dir)>& f);

}  // namespace tt::dist
