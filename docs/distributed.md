# Data-parallel training

`tinytorch/distributed.h` trains replicas of a model in several processes on one
machine. There is no multi-machine transport.

```cpp
int main() {
    return tt::dist::launch(4, [](int rank, const std::string& dir) {
        tt::set_num_threads(1);
        tt::dist::ProcessGroup group(dir, rank, 4);
        auto model = make_model();
        tt::dist::DataParallel replicas(group, *model);   // rank 0's weights everywhere
        tt::optim::AdamW opt(model->parameters());
        for (auto& [x, y] : shard(rank)) {
            opt.zero_grad();
            cross_entropy((*model)(x), y).backward();
            replicas.average_gradients(double(x.size(0)));  // weight by local batch size
            opt.step();
        }
        return 0;
    });
}
```

`launch` forks, so call it before the first tensor operation: a child must not
inherit a running OpenMP pool. Processes started another way can construct
`ProcessGroup` themselves with a common private directory.

## Communication

Ranks form a ring of Unix-domain sockets. `all_reduce` is a reduce-scatter followed by
an all-gather: the vector is cut into n parts, each part is summed while it travels
around the ring, and then the finished parts travel once more. All ranks together send
2(n-1) times the size of the vector, which the tests check exactly. Each element is
summed in one place and then copied, so all ranks hold identical bits and replicas
cannot drift apart through rounding.

Sending and receiving are interleaved with `poll`. If every rank sent first, all would
block as soon as the socket buffers were full.

## Failures

Each collective starts by comparing a header (operation, length, sequence number,
argument) with the previous rank. A mismatch, a rank that leaves, or a timeout throws
and closes the connections, so the error passes around the ring and every rank
fails instead of waiting for ever. A group is unusable after an error; there is no
recovery or elastic membership.

## What equals what

With a mean loss and weights equal to the shard sizes, the averaged gradient is that of
the whole batch, up to rounding. `tests/distributed_check.cpp` trains with 1 to 4
processes on uneven shards and compares with one process on the full batch.
This does not hold for layers that look across the batch: BatchNorm normalises with
local statistics. Dropout masks differ from a single process as well. Give each rank its own
seed, or all ranks draw the same mask.

Clip gradients after averaging. Rank 0 can save checkpoints for all, after
`sync_buffers()` if the model has running statistics.
