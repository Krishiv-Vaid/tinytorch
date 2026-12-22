# TinyTorch

A deep learning framework written from scratch in C++20, with no dependencies
beyond the standard library (OpenMP is used for threads if available). It has
strided tensors with broadcasting and zero-copy views; reverse-mode autograd with
higher-order derivatives; hand-written AVX2/AVX-512 GEMM and vectorised math
kernels; exact tiled attention; and GPT-2 / Llama-style transformers that load
Hugging Face checkpoints and reproduce PyTorch's outputs.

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
  PyTorch's tokenisation (205/205 test strings), logits (max abs error 3.5e-4),
  loss, parameter gradients (relative error at most 2.2e-4) and 32-token greedy
  continuations exactly. See `tools/make_reference.py` and `tests/reference_check.cpp`.
- **Every gradient checked, twice.** Each differentiable op passes `gradcheck`
  (central finite differences in double precision) and `gradgradcheck` (the same
  check applied to its backward pass), including broadcast and strided inputs.
- **115 test cases, 22,000 assertions**, clean under ASan + UBSan, with GCC and
  Clang at `-Werror`, with and without OpenMP, and on arm64 in CI.
- **It trains.** MNIST CNN: 99.31% test accuracy in 3 epochs. Character-level
  GPT (1.8M parameters) on Tiny Shakespeare: validation loss 1.55 nats/character
  after 1,500 steps (7.5 minutes on 4 vCPUs; `bench/results/char_lm_shakespeare.txt`).

## Feature overview

| area | what is there |
|---|---|
| Tensors | float/double `TensorT<T>`, NumPy broadcasting, zero-copy views, overflow-checked shapes, gather/scatter/index_select/masks/pad/split/repeat/cumsum/sort/topk/einsum |
| Autograd | dynamic graph, `tt::grad` with `create_graph`, any-order derivatives, `vjp`/`jvp`/`hvp`/`jacobian`/`hessian`, checkpointing, hooks, anomaly mode, Graphviz export |
| Kernels | BLIS-style GEMM (AVX-512 14x32, AVX2 6x16, portable), vectorised exp/tanh/sigmoid/GELU/SiLU/softmax/norms, run-time CPU dispatch |
| Attention | exact, tiled online-softmax attention (causal, key masks, grouped-query, KV cache); O(T) memory, forward and backward ([docs/attention.md](docs/attention.md)) |
| nn | Linear, Conv2d, pooling, LayerNorm, RMSNorm, Embedding, Dropout, RoPE, SwiGLU, transformer blocks, Sequential, state dicts |
| Optimisation | SGD (momentum, Nesterov), Adam, AdamW, gradient clipping, step and warmup-cosine schedules |
| Inference | KV cache, greedy/temperature/top-k/top-p/repetition penalty, batched prompts of different lengths, streaming, int8 weight-only quantisation |
| I/O | safetensors (memory-mapped, validated, atomic writes), byte-level BPE tokenizer (train/load/save), half/bfloat16 conversion |
| Memory | caching allocator (default), arenas with safe escape, allocation statistics |

What is *not* there yet (GPU backends, a graph compiler, distributed training,
Python bindings, half-precision tensors and others) is listed in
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
| `TT_BUILD_TESTS`, `TT_BUILD_BENCHMARKS`, `TT_BUILD_EXAMPLES` | `ON` | |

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

All numbers are from one 4-vCPU cloud VM (Intel Xeon, Sapphire Rapids class,
AVX-512) and are in `bench/results/` with the full environment block. Shared
VMs are noisy: repeated runs of the same binary differed by up to 30% in some
periods, so compare numbers within one table rather than across tables.

**Vectorised kernels** (one thread, 2^20 floats, median, vs one libm call per element):
exp 11x, tanh 22x, GELU 32x, GELU backward 23x, SiLU 7x, softmax row 3x faster
(`bench/results/ops.md`). Accuracy is tested in ulp on every ISA.

**Attention** (4 threads, d = 64, forward + backward, `bench/results/attention_4t.md`):

| B x H x T | causal | tiled ms | textbook ms | tiled peak MiB | textbook peak MiB |
|---|---|---:|---:|---:|---:|
| 1 x 8 x 2048 | yes | 75.6 | 246.1 | 16 | 408 |
| 1 x 8 x 2048 | no | 150.9 | 245.2 | 16 | 408 |
| 1 x 4 x 4096 | yes | 166.4 | 537.5 | 16 | 840 |

The tiled version is slower in one measured case: d = 128, non-causal, forward
only (23.8 ms against 18.0 ms).

**Decoding** (median tokens/s, prompt 128, 64 new tokens, `bench/results/inference_*.md`):

| model | threads | float32 | int8 weights |
|---|---:|---:|---:|
| GPT-2 124M | 1 | 17.9 | 31.2 |
| GPT-2 124M | 4 | 56.6 | 87.9 |
| SmolLM2-135M | 1 | 15.0 | 24.2 |
| SmolLM2-135M | 4 | 36.5 | 65.5 |

Int8 speeds up decoding, which is memory-bound, but slows prefill on SmolLM2 by
up to 27% (dequantisation cost), and with batch 8 it gains only 12%.

**GEMM against OpenBLAS 0.3.26** (`bench/results/gemm_*.md`): 0.88x to 1.26x on 4
threads for shapes from 128 to 2048; on one thread 0.77x to 1.05x in the audit
run (`docs/audit.md`). TinyTorch is clearly slower on small products (0.6x at 64³).

## Research

[research/kernel_autotuning](research/kernel_autotuning/README.md) generates 300
AVX2/AVX-512 micro-kernels (register tiles, unrolling, prefetch), prunes them with
an analytical model, verifies and times them, and runs the best inside the GEMM
driver. The result is negative but informative: the hand-written kernels were
within the noise of the best generated ones, micro-kernel speed predicted
whole-GEMM speed poorly, and the continuous part of the cost model added little
beyond the register and latency constraints.

## Documentation

- [docs/audit.md](docs/audit.md): audit of the baseline, with the defects fixed
- [docs/autograd.md](docs/autograd.md): engine, higher-order derivatives, functional API, checkpointing
- [docs/attention.md](docs/attention.md): online softmax and memory-efficient backward, derivations
- [docs/design.md](docs/design.md): tensors, GEMM blocking, allocators
- [docs/benchmarks.md](docs/benchmarks.md): GEMM benchmark method
- [ROADMAP.md](ROADMAP.md): status of every area, decisions, next steps
- [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md)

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
