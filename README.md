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
- **@CASES@ test cases, @ASSERTS@ assertions**, clean under ASan + UBSan and TSan,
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
| Optimisation | SGD (momentum, Nesterov), Adam, AdamW, RMSprop, Adagrad, Lion, EMA, gradient clipping, step, warmup-cosine and plateau schedules, checkpoints that resume bit for bit |
| Inference | KV cache, greedy/temperature/top-k/top-p/repetition penalty, batched prompts of different lengths, streaming, int8 weight-only quantisation; serving engine with continuous batching, chunked prefill, paged KV cache and prefix sharing; speculative decoding ([docs/serving.md](docs/serving.md)) |
| Python | tensors, autograd, layers, optimizers, compiler, generation and serving; NumPy views ([docs/python.md](docs/python.md)) |
| I/O | safetensors (memory-mapped, validated, atomic writes), byte-level BPE tokenizer (train/load/save), half/bfloat16 conversion |
| Memory | caching allocator (default), arenas with safe escape, allocation statistics |

What is *not* there (GPU backends, distributed training, half-precision tensors,
int4, an HTTP server and others) is listed in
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
<!-- end -->

**Compiled programs** against eager execution, 4 threads (`compile_4t.md`):

<!-- table compile -->
<!-- end -->

**Serving** 12 GPT-2 requests that share a 128-token prefix, 4 threads (`serving_gpt2_4t.md`):

<!-- table serving -->
<!-- end -->

@SERVING@

<!-- table speculative -->
<!-- end -->

@SPEC@

**Decoding**, tokens/s, prompt 128, 64 new tokens (`inference_*.md`):

<!-- table decoding -->
<!-- end -->

**Vectorised kernels** (one thread, 2^20 floats, median, vs one libm call per element;
version 1.1): exp 11x, tanh 22x, GELU 32x, GELU backward 23x, SiLU 7x, softmax row 3x
faster (`ops.md`). Accuracy is tested in ulp on every ISA.

**GEMM against OpenBLAS 0.3.26** (`bench/results/gemm_*.md`): 0.88x to 1.26x on 4
threads for shapes from 128 to 2048; on one thread 0.77x to 1.05x in the audit
run (`docs/audit.md`). TinyTorch is clearly slower on small products (0.6x at 64³).

## Research

@RESEARCH@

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

