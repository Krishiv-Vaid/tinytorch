# Development ledger

This file records what has been built and verified, what is left, and why.
Something counts as done only when it works, has tests, and its limitations are
written down. Benchmark numbers come from `bench/results/` and give the machine
and build they were measured on.

Baseline: commit `2c16081` (audit: [docs/audit.md](docs/audit.md)).

## Status by area

Legend: **done** = implemented, tested, documented · **partial** = usable, with
gaps listed · **not started** · **blocked** = needs something this machine lacks.

| area | status | notes |
|---|---|---|
| Audit defects A1 to A11 | done | each has a regression test in `tests/test_audit.cpp` |
| Tensor core (strided views, broadcasting) | done | overflow-checked shapes; in-place writes refused on self-overlapping views |
| Indexing: gather, scatter_add, index_select, masked_select/fill, pad, split/chunk, repeat, cumsum, tril/triu, sort, topk, einsum | done | all differentiable to any order |
| Runtime dtypes (f16, bf16, int types as tensors) | partial | `DType` covers 10 types for I/O; f16/bf16 conversion is exact and round-to-nearest-even; tensors are still float or double |
| Device abstraction / CUDA / HIP | blocked | no GPU on the development machine; nothing GPU-related is claimed |
| Reverse-mode autograd | done | hooks, anomaly mode, `tt::grad` that leaves `.grad` alone |
| Higher-order autograd (`create_graph`) | done | every built-in op is twice differentiable; checked by `gradgradcheck` |
| jvp, vjp, hvp, jacobian, hessian | done | jvp uses the double-vjp construction (no separate forward mode) |
| Gradient checkpointing | done | RNG is rewound so dropout masks repeat; bit-identical gradients in tests |
| Graph visualisation | done | `graph_to_dot` (Graphviz) |
| Vectorised elementwise and row kernels | done | AVX-512, AVX2+FMA, baseline; error bounds in ulp are tested |
| GEMM | done (from baseline) | plus a path for products with 1 to 3 rows (decoding) |
| Persistent thread pool, affinity, NUMA | not started | OpenMP as before |
| ARM NEON / SVE kernels | not started | arm64 uses the portable kernel (CI builds and tests it) |
| Kernel autotuning research (section 8) | done (first study) | 300 generated kernels; negative result: hand-written tiles within noise of the best; see research/kernel_autotuning |
| Arena and caching allocators | done (from baseline) | statistics feed the attention memory test |
| Exact tiled attention (online softmax) | done | causal, key masks, grouped-query, KV-cache offsets; O(T) extra memory |
| RoPE, RMSNorm, SwiGLU | done | |
| Transformer LM (GPT-2 and Llama layouts) | done | matches PyTorch on three checkpoints (below) |
| Byte-level BPE tokenizer | done | identical ids to Hugging Face on 205 texts per vocabulary |
| Safetensors read/write | done | memory-mapped; strict header validation; atomic writes |
| Generation: greedy, temperature, top-k, top-p, repetition penalty, KV cache, batching, streaming, stop tokens | done | batched output equals unbatched output (tested) |
| Int8 weight-only inference | done | per-row scales; 1.9x decode speedup on one thread |
| Int4, activation quantisation, QAT | not started | |
| Mixed precision training, loss scaling | not started | needs half-precision tensors first |
| Paged KV cache, continuous batching, speculative decoding, server | not started | |
| nn layers: Linear, Conv2d, pooling, LayerNorm, RMSNorm, Embedding, Dropout, attention blocks | done | |
| nn layers: BatchNorm, GroupNorm, RNN/LSTM/GRU, Conv1d/3d, transposed conv, MoE | not started | |
| Optimizers: SGD (momentum, Nesterov), Adam, AdamW, clipping, StepLR, warmup+cosine | done (from baseline) | |
| Optimizers: RMSProp, Adagrad, Lion, LAMB, Adafactor, L-BFGS, parameter groups | not started | |
| Graph compiler (section 16) | not started | |
| Distributed training (section 17) | not started | single machine with 4 vCPUs available |
| Python bindings | not started | |
| Profiler, Chrome trace export | not started | |
| Benchmarks with statistics and environment record | done | median, min, max, p95, CSV output |
| CMake package (`find_package(TinyTorch)`) | done | checked with a separate consumer project |
| CI: gcc, clang, ASan+UBSan, no-OpenMP, arm64 | done | ThreadSanitizer and coverage not yet added |

## Verification record

Most recent full run, at the commit that added this file:

| check | result |
|---|---|
| Unit tests, GCC 13 Release | 115 test cases, 22,123 assertions, all pass (about 2 s) |
| CTest (adds a portable-kernel re-run) | 2/2 |
| ASan + UBSan, Debug | 2/2 |
| Clang 18, `-Werror` | 2/2 |
| GCC, `-Werror`, no OpenMP | 2/2 |
| `reference_check` against PyTorch 2.15 / transformers 5.27 | all checks pass (table below) |
| `find_package(TinyTorch)` from an installed tree | builds and runs |

Comparison with PyTorch on real checkpoints (`tools/make_reference.py`, then
`build/tests/reference_check`). Input: 48 tokens; errors are float32 vs float32.

| model | tokenizer | logits max abs error | loss error | gradient rel. error (worst of 5 to 6 tensors) | greedy, 32 tokens |
|---|---|---:|---:|---:|---|
| GPT-2 124M | 205/205 texts identical | 2.4e-4 | 2.9e-6 | 2.2e-4 | identical |
| SmolLM2-135M (Llama, GQA 9/3, bf16 weights) | 205/205 | 3.5e-4 | 3.8e-6 | 2.4e-5 | identical |
| stories15M (Llama) | n/a (SentencePiece vocabulary) | 3.5e-5 | 0 | 1.6e-5 | identical |

## Measured results (bench/results, commit b784ef4 unless noted)

| measurement | result |
|---|---|
| Vectorised kernels vs libm, 1 thread | exp 11x, tanh 22x, GELU 32x, GELU backward 23x, SiLU 7x, softmax 3x |
| Attention, T = 2048, causal, fwd+bwd, 4 threads | 75.6 ms vs 246.1 ms (textbook); peak memory 16 vs 408 MiB |
| Attention, d = 128, non-causal, forward | tiled slower: 23.8 vs 18.0 ms |
| GPT-2 decode, 1 / 4 threads | 17.9 / 56.6 tokens/s (float32), 31.2 / 87.9 (int8) |
| SmolLM2-135M decode, 1 / 4 threads | 15.0 / 36.5 (float32), 24.2 / 65.5 (int8) |
| Int8 prefill, SmolLM2, 1 thread | slower: 210 vs 289 tokens/s |
| Character LM, Tiny Shakespeare, 1.8M params, 1,500 steps | validation 1.547 nats/char, 0.29 s/step on 4 vCPUs |
| GEMM vs OpenBLAS, 4 threads, 128 to 2048 | 0.88x to 1.26x; 0.62x at 64^3 |

## Architectural decisions

- **Typed tensors stay; a runtime dtype exists only at the edges.** `TensorT<float>`
  and `TensorT<double>` keep every kernel monomorphic and let all gradients be
  checked in double. Half, bfloat16 and integer data are converted when files are
  read. Adding half tensors means an erased handle over the typed core. This was
  deferred because nothing that is finished needs it yet.
- **Higher-order autograd through recorded backward passes.** Each backward
  closure has a fast path (fused loops, grad mode off) and, when `create_graph` is
  on, a path written in differentiable ops. Fused ops (layer norm, conv2d,
  attention, RMSNorm) get their double backward by rebuilding the forward from
  primitives and differentiating that (`vjp_by_composition`): slower, but simply
  correct, and only used for second derivatives. Nodes that cannot do this refuse
  `create_graph` instead of returning wrong numbers.
- **Self-referencing saved outputs** (`exp`, `tanh`, softmax, attention) hold a
  detached alias and a weak link to their node, so there is no reference cycle;
  the link is restored only while recording a backward pass.
- **Attention is exact and tiled.** The score matrix is never formed; backward
  recomputes tiles from the saved row maxima and normalisers. The tile sizes
  are fixed defaults (64 queries x 256 keys); tuning them per machine is future
  work.
- **jvp is implemented as two vjps** (the derivative of u -> J^T u). This reuses
  every backward formula but costs about two backward passes. A true
  forward mode (dual numbers per op) would be faster and remains future work.
- **Int8 is weight-only with per-row scales.** Decoding is memory-bound, so a
  quarter of the bytes gives most of the speed. Activations stay float, which
  keeps accuracy close to float32 without calibration.

## Known limitations

- Tensors live on the CPU and hold float or double only.
- `Tokenizer` handles byte-level BPE (GPT-2, SmolLM2, Qwen-style). SentencePiece
  vocabularies (Llama 2) load as models but have no tokenizer; prompts must be ids.
- `load_pretrained` reads a single `model.safetensors` file; sharded checkpoints
  and scaled RoPE (`rope_scaling`) are rejected with an error.
- The global random generator is not thread safe.
- Benchmarks were run on one 4-vCPU cloud VM; numbers on other machines will differ.

## Next steps, in order

1. Extend the autotuning study where it could pay off: per-shape cache blocking
   and edge-tile kernels, measured on a quieter (dedicated) machine.
2. ThreadSanitizer CI job and a coverage report.
3. Remaining nn layers (BatchNorm, GroupNorm, LSTM/GRU, Conv1d) and optimizers
   (Lion, RMSProp, Adagrad, parameter groups), with gradchecks.
4. Half-precision tensor storage and mixed-precision training with loss scaling.
5. A profiler with Chrome-trace export, then graph capture for the compiler work.
6. CUDA backend, once a machine with a GPU is available.
