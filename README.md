# TinyTorch

A deep learning framework built from scratch in C++20: strided tensors with
broadcasting and zero-copy views, reverse-mode autodiff, neural-network layers
and optimizers, a cache-blocked GEMM with hand-written AVX2/FMA and AVX-512
micro-kernels that keeps pace with OpenBLAS, and an arena allocator. The only
dependency is the C++ standard library (plus OpenMP for threads, if available).

```cpp
#include "tinytorch/tinytorch.h"
using namespace tt;

auto model = std::make_shared<nn::Sequential>(
    std::make_shared<nn::Conv2d>(1, 16, 5, 1, 2), std::make_shared<nn::ReLU>(), std::make_shared<nn::MaxPool2d>(2),
    std::make_shared<nn::Flatten>(), std::make_shared<nn::Linear>(16 * 14 * 14, 10));
optim::AdamW opt(model->parameters(), {.lr = 2e-3});

for (auto& [x, y] : batches) {
    ArenaScope step;  // every intermediate of this step comes from one recycled arena
    opt.zero_grad();
    Tensor loss = cross_entropy((*model)(x), y);
    loss.backward();
    opt.step();
}
```

## Highlights

- **GEMM on par with OpenBLAS.** A BLIS-style GEMM with packing, cache blocking
  and a 2-D thread partition. Against OpenBLAS on shapes from 128 to 2048:
  **0.96–1.05×** single-threaded (0.81× at 2048³) and **0.89–1.36×** on 4
  threads. The AVX2/FMA kernel runs at **0.85–1.03× of OpenBLAS's own AVX2
  kernels** on every shape but one. Numbers and method are
  [below](#performance).
- **Every gradient checked against finite differences.** More than 80 `gradcheck`s
  in double precision cover every differentiable op, broadcast and transposed
  (non-contiguous) inputs, and an MLP and a CNN end to end.
- **It trains real models.** The MNIST CNN reaches **99.31 % test accuracy in 3
  epochs** (about 10 s per epoch on 4 cores). The MLP reaches 98.44 % in 4 seconds.
- **Zero-copy views.** `transpose`, `permute`, `expand`, `slice` with steps,
  `select`, `unsqueeze` and most `reshape`s only change strides, and `matmul`
  reads transposed operands in place.
- **Memory.** The caching allocator (the default) and a per-step `ArenaScope`
  each remove all 105 system allocations a training step would otherwise make.
  Tensors that outlive their arena scope stay valid.
- **Tested hard.** 68 test cases with 10 300 assertions. Clean under AddressSanitizer,
  UndefinedBehaviorSanitizer and LeakSanitizer, and with GCC and Clang at `-Werror`.
  Tested with and without OpenMP, with the portable kernel alone, and on macOS arm64 in CI.

## Build

Requirements: CMake 3.20+ and a C++20 compiler (GCC 11+, Clang 14+). OpenMP is
used if found. OpenBLAS is needed only for the comparison benchmark.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

```bash
./build/examples/quickstart                      # tour of the API
./build/examples/spiral                          # 3-class spiral, ~1 s
python3 tools/download_mnist.py data/mnist        # 11 MB, checksummed
./build/examples/mnist --data data/mnist --model cnn --epochs 3
```

| CMake option | Default | Effect |
|---|---|---|
| `TT_OPENMP` | `ON` | Multithread kernels with OpenMP |
| `TT_NATIVE` | `OFF` | Build everything with `-march=native` (GEMM kernels are chosen at run time either way) |
| `TT_SANITIZE` | empty | Sanitizers, e.g. `address,undefined` |
| `TT_WERROR` | `OFF` | Treat warnings as errors |
| `TT_BUILD_TESTS`, `TT_BUILD_BENCHMARKS`, `TT_BUILD_EXAMPLES` | `ON` | |

Environment: `TT_GEMM_KERNEL=generic|avx2|avx512` forces a micro-kernel,
`TT_GEMM_BLOCKING=mc,kc,nc` overrides the cache blocking, and `OMP_NUM_THREADS`
(or `tt::set_num_threads`) sets the thread count.

To use TinyTorch from another CMake project, call `add_subdirectory(tinytorch)`
and `target_link_libraries(app PRIVATE TinyTorch::tinytorch)`, or `cmake --install` it.

## Features

**Tensors** (`tensor.h`, `shape.h`)
- `TensorT<float>` (`Tensor`) and `TensorT<double>` (`TensorD`): a handle to
  `(storage, shape, strides, offset)`. Storage is 64-byte aligned and shared by views.
- NumPy broadcasting for every binary op; gradients are summed back to each input's shape
- Views: `view`, `reshape` (a view whenever the strides allow, otherwise a copy),
  `flatten`, `transpose`, `t`, `mT`, `permute`, `expand`, `squeeze`, `unsqueeze`,
  `narrow`, `slice(dim, start, end, step)`, `select`, `operator[]`
- Factories: `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `randn`,
  `rand`, `uniform`, `from(vector, shape)`, with a seeded global RNG (`manual_seed`)
- In-place `fill_`, `copy_` (broadcasting), `add_`, `mul_`, `uniform_` and
  `normal_`, refused on tensors that require grad while grad mode is on
- PyTorch-style printing that summarises large tensors

**Autograd**
- Dynamic graph and a backward engine that runs nodes in topological order (Kahn's algorithm)
- Gradient accumulation, multiple roots, `retain_graph`, `detach` and `NoGradGuard`
- Saved-tensor version counters: if backward needs a tensor that was modified in
  place, it raises an error instead of returning a wrong gradient
- Graphs are freed iteratively, so a 100 000-node chain doesn't overflow the stack
- `gradcheck(f, inputs)` compares analytic gradients with central differences

**Operations** (`ops.h`; all differentiable, all instantiated for float and double)
- Elementwise: `+ - * /` (tensor and scalar), `maximum`, `minimum`, `where`,
  `pow`, `exp`, `log`, `sqrt`, `abs`, `square`, `sin`, `cos`, `relu`,
  `leaky_relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `clamp`
- Reductions: `sum`, `mean` and `var` over any dims with `keepdim`; `max`, `min`
  and `argmax` along a dim; `logsumexp`. Float sums accumulate in double.
- `matmul` (dot, matrix-vector, and batched with broadcast batch dims), `linear`
- `softmax`, `log_softmax`, `cross_entropy` (with label smoothing), `nll_loss`,
  `mse_loss`, `binary_cross_entropy_with_logits`, `dropout`, `layer_norm`,
  `conv2d` (stride, padding), `max_pool2d`, `avg_pool2d`, `embedding`, `cat`, `stack`

**nn** (`nn.h`)
- `Module` with named parameters, `train()` / `eval()`, `zero_grad`, a printable
  summary and binary `save` / `load`
- `Linear`, `Conv2d`, `MaxPool2d`, `AvgPool2d`, `LayerNorm`, `Embedding`,
  `Dropout`, `Flatten`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid`, `Sequential`
- Initialisers: Kaiming (uniform and normal), Xavier, uniform and normal.
  `Linear` and `Conv2d` use PyTorch's default initialisation.

**optim** (`optim.h`)
- `SGD` (momentum, dampening, Nesterov, weight decay), `Adam` (optionally AMSGrad)
  and `AdamW` (decoupled weight decay)
- `clip_grad_norm`, `StepLR`, and `CosineLR` with linear warmup

**Performance infrastructure**
- `gemm` takes a row and a column stride per operand, and dispatches at run time
  to AVX-512, AVX2/FMA or portable micro-kernels, threaded with OpenMP
- Elementwise ops, reductions, softmax, layer norm and convolution are multithreaded
- `Arena`, `ArenaScope`, the caching allocator, and per-thread scratch arenas
  for kernel workspaces

## Performance

Measured on a cloud VM: Intel Xeon @ 2.30 GHz (AVX-512), 4 vCPUs, GCC 13.3,
OpenBLAS 0.3.26. Single precision, GFLOP/s (higher is better), best of repeated
runs. The full tables, double precision, and the commands to reproduce them are
in [docs/benchmarks.md](docs/benchmarks.md).

**TinyTorch (AVX-512 kernel) vs OpenBLAS**

| shape | M × N × K | 1 thread | OpenBLAS | ratio | 4 threads | OpenBLAS | ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| square | 128³ | 137 | 143 | 0.96× | 142 | 159 | 0.90× |
| square | 256³ | 171 | 167 | 1.02× | 382 | 351 | 1.09× |
| square | 512³ | 157 | 152 | 1.03× | 522 | 479 | 1.09× |
| square | 1024³ | 148 | 154 | 0.96× | 555 | 592 | 0.94× |
| square | 2048³ | 131 | 161 | 0.81× | 574 | 644 | 0.89× |
| MLP forward | 256 × 1024 × 784 | 137 | 143 | 0.96× | 499 | 537 | 0.93× |
| MLP weight grad | 784 × 1024 × 256 | 163 | 158 | 1.03× | 602 | 544 | 1.11× |
| conv (im2col) | 64 × 3136 × 288 | 100 | 101 | 0.99× | 420 | 452 | 0.93× |
| tall-skinny | 4096 × 64 × 4096 | 105 | 100 | 1.05× | 418 | 307 | 1.36× |

**AVX2/FMA kernel vs OpenBLAS's AVX2 (Haswell) kernels.** This is the
like-for-like comparison for the 6×16 AVX2 kernel: with
`OPENBLAS_CORETYPE=Haswell`, OpenBLAS can't use AVX-512 either.

| shape | 1 thread | OpenBLAS | ratio | 4 threads | OpenBLAS | ratio |
|---|---:|---:|---:|---:|---:|---:|
| 256³ | 113 | 110 | 1.03× | 307 | 285 | 1.08× |
| 1024³ | 110 | 113 | 0.98× | 386 | 411 | 0.94× |
| MLP forward | 94 | 110 | 0.85× | 310 | 386 | 0.80× |
| MLP weight grad | 111 | 109 | 1.02× | 393 | 375 | 1.05× |
| conv (im2col) | 70 | 98 | 0.72× | 373 | 341 | 1.09× |

Where TinyTorch is behind:
- **Tiny matrices.** At 64³, TinyTorch reaches 0.53× of OpenBLAS's AVX-512 build,
  which has dedicated small-matrix kernels that skip packing. TinyTorch skips
  packing only for very small problems (N ≤ 64 and M·N·K ≤ 32³).
- **The largest single-threaded case**, 2048³: 0.81×.

The portable C++ kernel, used on non-x86 CPUs, reaches about 30 GFLOP/s on this machine.

**Allocators** (6-layer MLP with GELU and LayerNorm, Adam, one training step)

| batch × width | malloc | caching (default) | ArenaScope | system allocations per step |
|---|---:|---:|---:|---|
| 32 × 64 | 0.43 ms | 0.39 ms | 0.38 ms | 105 → 0 |
| 64 × 256 | 3.59 ms | 3.23 ms | 3.21 ms | 105 → 0 |
| 256 × 512 | 15.4 ms | 12.8 ms | 12.6 ms | 105 → 0 |

glibc's malloc is already fast. The gain comes from never calling the system
allocator, or touching fresh pages, after the first step.

**MNIST** (`examples/mnist.cpp`, 4 threads, AdamW with a cosine schedule)

| model | parameters | epochs | test accuracy | time per epoch |
|---|---:|---:|---:|---:|
| MLP 784-512-256-10 | 536 K | 3 | 98.44 % | 1.3 s |
| CNN (2 conv + 2 linear) | 215 K | 3 | 99.31 % | ~10 s |

## Correctness

- **Gradients.** `tests/test_gradcheck.cpp` compares the analytic gradient of
  every op with central finite differences (eps = 1e-6, in double), including
  broadcast and transposed inputs and whole networks. One test feeds in a
  deliberately wrong backward to confirm that the checker catches it.
- **GEMM.** Every kernel (portable, AVX2, AVX-512) is checked against a
  reference triple loop in float and double. The cases cover all four transpose
  layouts, ragged edge sizes (1, 7, 13, 17, 33, 129, 257, ...), alpha/beta
  combinations, strided output and multithreading. CTest also reruns the
  GEMM-dependent tests with `TT_GEMM_KERNEL=generic`.
- **Values.** Every op is tested against hand-computed results; the convolution
  is checked against a direct seven-deep loop. Views are tested for storage
  sharing, and optimizers against their update rules (SGD momentum step by
  step, Adam's first step).

## Design

[docs/design.md](docs/design.md) explains the internals:
- how strides make views free, and how strided loops are coalesced
- the autograd engine
- the GEMM loop nest, micro-kernels, packing and thread partitioning
- the allocators

In short, the GEMM computes `C += A·B` in five nested loops around a
micro-kernel that keeps a 14×32 (AVX-512) or 6×16 (AVX2) tile of C in 28 or 12
vector registers. Each `k` step loads two vectors of packed B, then for each
row broadcasts one value of packed A and issues two FMAs. B is packed into
L3-sized panels and A into L2-sized blocks. The kernel is chosen from CPUID at
run time, so one binary runs on any x86-64 CPU.

## Layout

```
include/tinytorch/   public headers (tinytorch.h includes everything)
src/                 tensors and the autograd engine, ops, the GEMM driver and x86
                     kernels, allocators, nn, optim, gradcheck
tests/               doctest suite (68 test cases)
bench/               bench_gemm (vs OpenBLAS), bench_alloc
examples/            quickstart, spiral, mnist
tools/               download_mnist.py
docs/                design.md, benchmarks.md
```

## Limitations

- CPU only; float and double only
- No gradients of gradients (`create_graph`)
- SIMD kernels are x86 only; other CPUs use the portable kernel, about 5× slower
- Convolution has no `groups` or `dilation`, and the `Conv2d` module takes square kernels only

## License

MIT
