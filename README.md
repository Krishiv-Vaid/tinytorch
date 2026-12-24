# TinyTorch

A deep learning framework written from scratch in C++20, with no dependencies
beyond the standard library (OpenMP is used for threads if available).

- Strided tensors; reverse-mode, forward-mode and mixed automatic differentiation to any order
- Hand-written AVX2/AVX-512 GEMM and math kernels; exact attention that needs O(T)
  memory for values, gradients and Hessian-vector products
- GPT-2 and Llama-style transformers that load Hugging Face checkpoints and
  reproduce PyTorch's outputs, served with continuous batching and a paged KV cache
- A graph compiler with fusion, memory planning and provably optimal scheduling
- Python bindings, compared with PyTorch op by op

```cpp
#include "tinytorch/tinytorch.h"
using namespace tt;

auto model = nn::load_pretrained("gpt2");             // config.json + model.safetensors
Tokenizer tok = Tokenizer::load("gpt2");               // vocab.json + merges.txt
model->quantize_int8();                                // optional: int8 weights for decoding
auto out = nn::generate(*model, {tok.encode("The meaning of life is")},
                        {.max_new_tokens = 40, .temperature = 0.8, .top_p = 0.95});
std::cout << tok.decode(out[0]);
```

## What is verified

- **Matches PyTorch on real checkpoints.** For GPT-2 (124M), SmolLM2-135M (Llama
  architecture, grouped-query attention) and stories15M, TinyTorch reproduces
  PyTorch's tokenisation (205/205 test strings), logits (max abs error 3.8e-4),
  loss, parameter gradients (relative error at most 2.2e-4) and 32-token greedy
  continuations exactly. See `tools/make_reference.py` and `tests/reference_check.cpp`.
- **Matches PyTorch op by op.** Values, gradients and second derivatives of
  convolutions (24 settings, plain and transposed), attention, normalisations and
  losses in double precision; layers and optimizers in float32 (`python/tests`).
- **Every derivative checked several ways.** Each differentiable op passes finite
  differences for its gradient, its double backward and its forward-mode rule, and
  the two ways to compute Hessian-vector products must agree.
- **Compiled programs equal eager ones** for every op, its gradient and its
  Hessian-vector product; the scheduler equals brute force on 400 random graphs;
  the serving engine equals one-at-a-time generation.
- **161 test cases, 35,999 assertions**, clean under ASan + UBSan and TSan,
  with GCC and Clang at `-Werror`, and with and without OpenMP.
- **It trains.** MNIST CNN: 99.31% test accuracy in 3 epochs. Character-level
  GPT (1.8M parameters) on Tiny Shakespeare: validation loss 1.55 nats/character
  after 1,500 steps (7.5 minutes on 4 vCPUs; `bench/results/char_lm_shakespeare.txt`).
  These two runs are from version 1.1 and were not repeated for 1.2.

## Feature overview

| area | what is there |
|---|---|
| Tensors | float/double `TensorT<T>`, NumPy broadcasting, zero-copy views, overflow-checked shapes, gather/scatter/index_select/masks/pad/split/repeat/cumsum/sort/topk/einsum |
| Autograd | dynamic graph, `tt::grad` with `create_graph`, any-order derivatives, native forward mode, forward over reverse and the converse, `vjp`/`jvp`/`hvp`/`jacobian`/`hessian`, checkpointing, hooks, anomaly mode, Graphviz export ([docs/autograd.md](docs/autograd.md)) |
| Compiler | capture through autograd, folding, CSE, fusion, in-place reuse, arena planning, exact peak-memory scheduling, per-op profile as a Chrome trace ([docs/compiler.md](docs/compiler.md), [docs/scheduling.md](docs/scheduling.md)) |
| Kernels | BLIS-style GEMM (AVX-512 14x32, AVX2 6x16, portable), vectorised exp/tanh/sigmoid/GELU/SiLU/softmax/norms, run-time CPU dispatch |
| Attention | exact, tiled online-softmax attention (causal, key masks, grouped-query, KV cache); O(T) memory up to second derivatives ([docs/attention.md](docs/attention.md)) |
| nn | Linear, Conv1d/2d (stride, dilation, groups), ConvTranspose2d, pooling, BatchNorm, GroupNorm, LayerNorm, RMSNorm, RNN/GRU/LSTM, Embedding, Dropout, RoPE, SwiGLU, transformer blocks, Sequential, state dicts |
| Optimisation | SGD (momentum, Nesterov), Adam, AdamW, RMSprop, Adagrad, Lion, EMA, gradient clipping, step, warmup-cosine and plateau schedules, parameter groups, checkpoints that resume bit for bit |
| Distributed | data parallelism over processes on one machine, ring all-reduce ([docs/distributed.md](docs/distributed.md)) |
| Inference | KV cache, greedy/temperature/top-k/top-p/repetition penalty, batched prompts of different lengths, streaming, int8 weight-only quantisation; serving engine with continuous batching, chunked prefill, paged KV cache and prefix sharing; speculative decoding ([docs/serving.md](docs/serving.md)) |
| Python | tensors, autograd, layers, optimizers, compiler, generation and serving; NumPy views ([docs/python.md](docs/python.md)) |
| I/O | safetensors (memory-mapped, validated, atomic writes), byte-level BPE tokenizer (train/load/save), half/bfloat16 conversion |
| Memory | caching allocator (default), arenas with safe escape, allocation statistics |

What is *not* there (GPU backends, training across several machines, tensor and
pipeline parallelism, half-precision tensors, int4, an HTTP server and others) is listed in
[ROADMAP.md](ROADMAP.md) together with the reasons.

## Build

Requirements: CMake 3.20+, a C++20 compiler (GCC 11+, Clang 14+). OpenMP is
used if found; OpenBLAS only for the GEMM comparison benchmark.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| CMake option | default | effect |
|---|---|---|
| `TT_OPENMP` | `ON` | multithread kernels with OpenMP |
| `TT_NATIVE` | `OFF` | `-march=native` for everything (kernels are chosen at run time either way) |
| `TT_SANITIZE` | empty | e.g. `address,undefined` |
| `TT_WERROR` | `OFF` | warnings are errors |
| `TT_BUILD_TESTS`, `TT_BUILD_BENCHMARKS`, `TT_BUILD_EXAMPLES`, `TT_BUILD_RESEARCH` | `ON` | |
| `TT_BUILD_PYTHON` | `OFF` | the Python module (needs pybind11); or `pip install .` |

Installed with `cmake --install`, it is found by `find_package(TinyTorch)` and
linked as `TinyTorch::tinytorch`.

## Examples

```bash
./build/examples/quickstart                                   # tour of the API
./build/examples/spiral                                       # 3-class spiral, ~1 s
python3 tools/download_mnist.py data/mnist && ./build/examples/mnist --data data/mnist --model cnn --epochs 3
./build/examples/char_lm --data input.txt --steps 1500        # character-level GPT
./build/examples/generate path/to/gpt2 --prompt "Hello" --tokens 64 --temperature 0.8 --int8
```

`generate` needs a Hugging Face model directory (`config.json`,
`model.safetensors`, `vocab.json`, `merges.txt`), for example GPT-2 or SmolLM2.
Sharded checkpoints and SentencePiece tokenizers are not supported.

## Performance

Measured on 4-vCPU cloud VMs (Intel Xeon, AVX-512); raw output with the machine,
build and commit is in `bench/results/`. The tables are generated from those files.
Shared VMs are noisy: repeated runs of one binary have differed by up to 30%,
so compare numbers within a table, not across tables.

**Attention**, forward + backward, 4 threads, against the textbook version built
from matmul and softmax (`attention_4t.md`, which also has forward only):

<!-- table attention -->
| B x H x T x d | causal | tiled ms | textbook ms | speedup | tiled peak MiB | textbook peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 4 x 8 x 256 x 64 | yes | 8.2 | 17.5 | 2.1x | 8 | 29 |
| 4 x 8 x 256 x 64 | no | 12.0 | 15.4 | 1.3x | 8 | 29 |
| 2 x 8 x 1024 x 64 | yes | 55.6 | 97.7 | 1.8x | 16 | 208 |
| 2 x 8 x 1024 x 64 | no | 98.7 | 110.3 | 1.1x | 16 | 208 |
| 1 x 8 x 2048 x 64 | yes | 73.8 | 202.6 | 2.7x | 16 | 408 |
| 1 x 8 x 2048 x 64 | no | 132.9 | 188.5 | 1.4x | 16 | 408 |
| 1 x 4 x 4096 x 64 | yes | 132.0 | 421.7 | 3.2x | 16 | 840 |
| 1 x 4 x 4096 x 64 | no | 266.4 | 391.2 | 1.5x | 16 | 840 |
| 1 x 8 x 1024 x 128 | yes | 30.2 | 57.5 | 1.9x | 16 | 108 |
| 1 x 8 x 1024 x 128 | no | 54.8 | 52.6 | 1.0x | 16 | 108 |
<!-- end -->

**Compiled programs** against eager execution, 4 threads (`compile_4t.md`):

<!-- table compile -->
| workload | variant | ms | speedup | memory MiB | ops | compile ms |
|---|---|---:|---:|---:|---:|---:|
| 12 elementwise ops, 1M floats | eager | 1.61 (1.50-1.88) | 1.00x | 16.00 | 12 |  |
| 12 elementwise ops, 1M floats | compiled, no fusion | 1.59 (1.47-2.02) | 1.01x | 12.00 | 12 | 27 |
| 12 elementwise ops, 1M floats | compiled | 0.81 (0.75-0.91) | 1.99x | 4.00 | 1 | 22 |
| 12 elementwise ops, 1M floats | compiled, min-peak order | 0.79 (0.73-0.93) | 2.03x | 4.00 | 1 | 22 |
| MLP training step (4 x 256, batch 128) | eager | 1.24 (1.18-1.42) | 1.00x | 2.38 | 49 |  |
| MLP training step (4 x 256, batch 128) | compiled, no fusion | 1.35 (1.29-1.49) | 0.92x | 2.25 | 45 | 9 |
| MLP training step (4 x 256, batch 128) | compiled | 1.08 (1.03-1.16) | 1.15x | 2.25 | 28 | 9 |
| MLP training step (4 x 256, batch 128) | compiled, min-peak order | 1.07 (1.03-1.16) | 1.16x | 2.25 | 28 | 8 |
| transformer block, gradients (B 4, T 128, D 128) | eager | 3.79 (3.23-4.67) | 1.00x | 5.77 | 135 |  |
| transformer block, gradients (B 4, T 128, D 128) | compiled, no fusion | 4.27 (3.70-5.32) | 0.89x | 9.08 | 114 | 23 |
| transformer block, gradients (B 4, T 128, D 128) | compiled | 3.84 (3.31-5.00) | 0.99x | 6.33 | 79 | 19 |
| transformer block, gradients (B 4, T 128, D 128) | compiled, min-peak order | 3.92 (3.31-4.92) | 0.96x | 6.33 | 79 | 19 |
| transformer block, Hessian-vector product | eager | 12.18 (11.81-12.78) | 1.00x | 30.02 | 358 |  |
| transformer block, Hessian-vector product | compiled, no fusion | 9.34 (8.98-10.01) | 1.30x | 19.59 | 264 | 53 |
| transformer block, Hessian-vector product | compiled | 7.99 (7.81-8.41) | 1.52x | 13.85 | 167 | 44 |
| transformer block, Hessian-vector product | compiled, min-peak order | 7.97 (7.86-8.80) | 1.53x | 12.60 | 167 | 46 |
<!-- end -->

Compilation pays off for chains of elementwise ops and for Hessian-vector products. It does
not for transformer gradients, where matmul and attention dominate and the eager backward
pass already uses fused loops; there it also needs more memory.

**Serving** 12 GPT-2 requests that share a 128-token prefix, 4 threads (`serving_gpt2_4t.md`):

<!-- table serving -->
| strategy | total s, median (min-max) | new tokens/s | speedup | outputs identical to one at a time |
|---|---:|---:|---:|---:|
| one at a time | 4.48 (4.36-4.51) | 50.9 | 1.00x | 12/12 |
| static batch (padded, waits for the longest) | 2.41 (2.34-2.48) | 94.6 | 1.86x | 12/12 |
| engine | 2.92 (2.88-2.96) | 78.0 | 1.53x | 12/12 |
| engine + prefix cache | 1.64 (1.60-1.75) | 138.9 | 2.73x | 12/12 |
<!-- end -->

All strategies produced the same tokens. Without the prefix cache the engine is slower
than one padded batch here. All requests arrive together, which suits a static batch,
and the engine computes attention row by row instead of in blocks (the likely reason,
not profiled). Its gain in this test comes from sharing the prefix.

<!-- table speculative -->
| proposals per step | tokens/s, median | target calls | accepted | same output |
|---|---:|---:|---:|---|
| none | 62.3 | 48 | | |
| 2 | 61.7 | 16 | 32/32 | yes |
| 4 | 51.4 | 10 | 38/38 | yes |
| 8 | 60.1 | 6 | 42/42 | yes |
<!-- end -->

Speculative decoding with an int8 copy of GPT-2 as the draft needs up to 8 times
fewer passes of the target, but is **not faster**: the draft costs too much relative to the target.

**Decoding**, tokens/s, prompt 128, 64 new tokens (`inference_*.md`):

<!-- table decoding -->
| model | threads | batch | float32 | int8 weights | prefill float32 | prefill int8 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-2 124M | 1 | 1 | 19.6 | 28.9 | 426.4 | 361.9 |
| GPT-2 124M | 4 | 1 | 62.8 | 129.5 | 950.7 | 1253.7 |
| GPT-2 124M | 4 | 8 | 135.0 | 125.6 | 1787.7 | 1044.1 |
| SmolLM2-135M | 1 | 1 | 16.8 | 24.2 | 332.9 | 291.3 |
| SmolLM2-135M | 4 | 1 | 45.2 | 64.2 | 844.1 | 590.6 |
<!-- end -->

Int8 weights speed up decoding of single sequences. They slow down most prefills and
decoding in batches, where dequantisation outweighs the saved memory traffic.

**Data-parallel training** of a small transformer at a fixed global batch, on 4 vCPUs
(`distributed_4cpu.md`):

<!-- table distributed -->
| processes x threads | step ms | speedup | of it all_reduce and waiting ms |
|---|---:|---:|---:|
| 1 x 1 | 318.0 (299.2-336.4) | 1.00x | 0.0 |
| 1 x 4 | 109.6 (106.6-134.4) | 2.90x | 0.0 |
| 2 x 2 | 107.7 (100.4-135.4) | 2.95x | 6.2 |
| 4 x 1 | 105.1 (97.6-137.6) | 3.03x | 12.4 |
<!-- end -->

Splitting the four cores over processes instead of threads makes no reliable difference
here: the intervals overlap, and shorter runs disagreed about which is faster. The point
of data parallelism on one machine is a correct, tested implementation, not speed.

**Vectorised kernels** (one thread, 2^20 floats, median, vs one libm call per element;
version 1.1): exp 11x, tanh 22x, GELU 32x, GELU backward 23x, SiLU 7x, softmax row 3x
faster (`ops.md`). Accuracy is tested in ulp on every ISA.

**GEMM against OpenBLAS 0.3.26** (`bench/results/gemm_*.md`): 0.88x to 1.26x on 4
threads for shapes from 128 to 2048; on one thread 0.77x to 1.05x in the audit
run (`docs/audit.md`). TinyTorch is clearly slower on small products (0.6x at 64³).

## Research

[research/scheduling](research/scheduling/RESULTS.md) asks how much peak memory
autograd's execution order wastes compared with a provably optimal one, on 120
captured graphs, with hypotheses written down first. Four of the five were refuted. The
search proved optimality for 74 graphs, fewer than predicted. Most solved first-order
gradients were already within a few percent of optimal, with a CNN as the exception
(17.7%). Reverse-over-reverse Hessian-vector products after fusion were up to 53%
above the optimum.

[research/kernel_autotuning](research/kernel_autotuning/README.md) generates 300
AVX2/AVX-512 micro-kernels (register tiles, unrolling, prefetch), prunes them with
an analytical model, verifies and times them, and runs the best inside the GEMM
driver. The result is negative but informative: the hand-written kernels were
within the noise of the best generated ones, micro-kernel speed predicted
whole-GEMM speed poorly, and the continuous part of the cost model added little
beyond the register and latency constraints.

## Documentation

- [docs/audit.md](docs/audit.md): two audits, 25 defects found and fixed
- [docs/autograd.md](docs/autograd.md): engine, higher-order derivatives, functional API, checkpointing
- [docs/attention.md](docs/attention.md): online softmax, memory-efficient first and second derivatives
- [docs/compiler.md](docs/compiler.md), [docs/scheduling.md](docs/scheduling.md): graph compiler; optimal scheduling with a proof of the pruning rule
- [docs/serving.md](docs/serving.md), [docs/python.md](docs/python.md): serving engine; Python
- [docs/design.md](docs/design.md): tensors, GEMM blocking, allocators
- [docs/benchmarks.md](docs/benchmarks.md): GEMM benchmark method
- [ROADMAP.md](ROADMAP.md): status of every area, decisions, next steps
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md)

## API reference (core)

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

## Limitations

- CPU only; tensors are float or double.
- Byte-level BPE only (no SentencePiece); single-file safetensors checkpoints only.
- One development machine: performance elsewhere is unmeasured.
- See [ROADMAP.md](ROADMAP.md) for everything not yet built.

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT. `tests/third_party/doctest.h` is doctest (MIT), by Viktor Kirilov.

