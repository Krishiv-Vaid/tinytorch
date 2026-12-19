# TinyTorch internals

This document explains how the pieces fit together: tensors and views, the
autograd engine, the GEMM, and memory management. File references are to
`include/tinytorch/` (public API) and `src/` (implementation).

## Tensors

A `TensorT<T>` (`tensor.h`) is one `shared_ptr<TensorImpl<T>>`. The impl holds

| field | meaning |
|---|---|
| `storage` | `shared_ptr<Storage>`: a 64-byte aligned byte buffer, shared by every view of it |
| `shape`, `strides` | sizes and element strides per dimension |
| `offset` | element offset of `[0, 0, ...]` into the storage |
| `requires_grad`, `grad`, `grad_fn` | autograd state |

Element `[i0, i1, ...]` lives at `data + offset + sum(i_k * strides[k])`. Every
view operation only computes a new `(shape, strides, offset)` triple over the
same storage:

| op | strides | offset |
|---|---|---|
| `transpose(a, b)` / `permute` | permuted | same |
| `expand` | 0 for broadcast dims | same |
| `slice(d, start, end, step)` | `strides[d] * step` | `+ start * strides[d]` |
| `select(d, i)` | dim removed | `+ i * strides[d]` |
| `unsqueeze(d)` | new dim inserted | same |
| `view` / `reshape` | computed by `view_strides` when the layout allows | same |

`view_strides` (`src/shape.cpp`) splits the old shape into maximal chunks that
are contiguous in memory and checks that the new shape regroups whole chunks;
that is exactly when a reshape needs no copy. `reshape` falls back to a copy
otherwise, `view` throws.

Storage carries a **version counter** that every in-place write increments.
Autograd records the version of each tensor it saves (`Saved<T>`) and refuses
to backpropagate if it changed: the classic "modified by an in-place operation"
error instead of a silently wrong gradient.

### Strided iteration

Every elementwise kernel goes through `strided_for` (`src/strided.h`). Given N
operands with the same shape and their own strides (broadcast operands have
stride 0), it

1. drops size-1 dimensions,
2. merges adjacent dimensions that are contiguous with each other in *every*
   operand (`stride[d-1] == stride[d] * size[d]`),
3. runs an odometer over the outer dimensions (in parallel chunks) and hands the
   innermost dimension to a callback with its strides.

A dense tensor therefore becomes a single flat loop. The callbacks in `map1`,
`map2`, `map3` specialise the inner loop for unit strides (the compiler emits
SIMD) and for a stride-0 operand (a broadcast scalar along the row).

Reductions (`src/ops_reduce.cpp`) pick between two strategies. If the innermost
dimension is reduced, each output element accumulates its block in a register
(in `double`, with four partial sums), and outputs run in parallel. If the
innermost dimension is kept (for example a bias gradient, summing `[N, D]` over
`N`), the input is walked in memory order and each row is added into the output
row, so both streams stay sequential.

## Autograd

Each differentiable op computes its forward result and, if grad mode is on and
any input requires grad, attaches a `FunctionNode` (`set_history`). The node
holds

* one `Edge` per input: either the input's own `grad_fn` (interior node) or the
  input's impl (leaf, whose `.grad` is accumulated), plus the expected gradient
  shape;
* a closure that maps the output gradient to input gradients, capturing exactly
  the tensors it needs as `Saved<T>`.

Ops that need their own output in backward (`exp`, `sigmoid`, `tanh`, `sqrt`,
`softmax`) save a *detached* alias of it; saving the output itself would make the
output own the node that owns the output, a reference cycle.

`backward` (`src/tensor.cpp`) is Kahn's algorithm:

1. DFS (with an explicit stack) from the roots counts, for every reachable node,
   how many edges point at it.
2. Nodes whose count is zero are ready. Running a node calls its closure, checks
   every produced gradient against the edge's expected shape, adds it to the
   pending gradient of the next node (or the leaf's `.grad`), and decrements
   that node's count.
3. Unless `retain_graph`, each node frees its closure after running, so a second
   backward through the same graph is a clear error.

Backward runs in no-grad mode. Leaf gradients are always written as fresh dense
tensors (the gradient handed down may be a stride-0 `expand` view or a handle
the caller still holds), and they and optimizer state are allocated outside any
`ArenaScope`.

Gradients of broadcast inputs are reduced back with `sum_to`, and `sum`'s
backward returns `g.reshape(keepdim_shape).expand(input_shape)`: a stride-0 view,
so the gradient of a reduction costs no memory until something writes it.

Freeing a long graph would recurse once per node through `shared_ptr`
destructors. `Node::~Node` instead hands its last-reference children to a
thread-local work list drained by the outermost destructor, so a 100 000-node
chain is freed iteratively (there is a test for it).

### Gradient checking

`gradcheck` (`src/gradcheck.cpp`) forms `L = sum(f(x) * R)` for a fixed random
`R` (so every output element contributes with a different weight), runs
backward once, then compares each partial derivative with the central
difference `(L(x + eps) - L(x - eps)) / 2 eps` in double precision. Inputs may
be non-contiguous: elements are perturbed through their strides.
`tests/test_gradcheck.cpp` runs it on every differentiable op, on broadcast and
transposed inputs, and on a small MLP and CNN end to end. A deliberately wrong
backward is included to show the checker catches it.

## GEMM

`gemm<T>(M, N, K, alpha, A, rsA, csA, B, rsB, csB, beta, C, rsC, csC)` takes a
row stride and a column stride for every operand, so `matmul(a, b.mT())`,
batched matmul over broadcast batch dims, and the convolution's `W^T @ g` pass
read their operands in place.

The driver (`src/gemm.cpp`) follows the GotoBLAS / BLIS loop structure:

```
for jc in N step NC:                 # B block: KC x NC, lives in L3
  for pc in K step KC:
    pack B[pc:pc+KC, jc:jc+NC] into NR-wide column panels      (parallel)
    each thread, for its tile of C:
      for ic in its rows step MC:    # A block: MC x KC, lives in L2
        pack A[ic:ic+MC, pc:pc+KC] into MR-tall row panels
        for each NR panel, for each MR panel:
          micro-kernel: MR x NR tile of C += A panel . B panel  (registers)
```

Packing turns any operand layout into the exact sequential order the
micro-kernel consumes, zero-pads ragged edges, and makes the kernel's B loads
64-byte aligned. Edge tiles are computed into a stack buffer and copied out.

Micro-kernels (`src/gemm_x86.cpp`) keep the whole C tile in vector registers:

| kernel | tile (float) | accumulators | tile (double) |
|---|---|---|---|
| AVX2 + FMA | 6 x 16 | 12 ymm (+2 B, +1 broadcast of 16) | 6 x 8 |
| AVX-512F | 14 x 32 | 28 zmm (+2 B, +1 broadcast of 32) | 14 x 16 |
| portable C++ | 4 x 8 | compiler-vectorised | 4 x 4 |

Per `k` step a kernel loads two B vectors, then for each row broadcasts one A
value and issues two FMAs. Each kernel function carries its own
`__attribute__((target(...)))`, so the library is built for baseline x86-64 and
picks a kernel at run time from CPUID (`TT_GEMM_KERNEL=generic|avx2|avx512`
overrides it). Blocking sizes were tuned with `bench_gemm`;
`TT_GEMM_BLOCKING=mc,kc,nc` overrides them for tuning on another CPU.

**Threading.** C is split into an `mp x np` grid of thread tiles with
`mp * np = threads`, chosen to minimise the largest tile's area plus the A rows
it must pack (a column split makes threads pack the same rows). Short-wide
problems such as the convolution's `[64 x 3136]` therefore split columns, and
tall-skinny ones split rows. The thread count scales with the work (about
1.5 MFLOP per thread). `matmul` over many small matrices instead runs one
single-threaded GEMM per thread.

## Memory

| allocator | used for | behaviour |
|---|---|---|
| `caching_allocator()` (default) | tensor storage | free lists per power-of-two size class; after the first training step the system allocator is no longer called |
| `malloc_allocator()` | tensor storage, for comparison | aligned `operator new` / `delete` |
| `ArenaScope` | tensor storage inside a scope | bump allocation from a pooled `Arena` |
| `scratch_arena()` + `ScratchMark` | kernel workspaces (packed B) | per-thread arena, LIFO release |

`Arena` (`src/allocator.cpp`) bump-allocates from a list of chunks and supports
`mark()` / `release(marker)`. On `reset()`, if it had to grow, it frees its
chunks and allocates one chunk of the combined size, so from the second round
on a step that allocates the same amount fits in one chunk with no system calls.

`ArenaScope` makes every tensor created on the thread while it is alive come
from one arena. Each such storage holds a `shared_ptr` to the arena; when the
scope has ended **and** the last tensor from it is gone, the arena is reset and
returned to a small pool. A tensor that escapes the scope (returned, stored in a
member) is therefore still valid; it just keeps its arena out of the pool a bit
longer. Leaf gradients and optimizer state use `NoArenaGuard` because they live
across steps.
