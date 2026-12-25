# Development ledger

This file records what has been built and verified, what is left, and why.
Something counts as done only when it works, has tests, and its limitations are
written down. Benchmark numbers come from `bench/results/` and give the machine
and build they were measured on.

Baselines: commit `2c16081` for version 1.1, `9aee465` for 1.2 (audits: [docs/audit.md](docs/audit.md)).
"Verified" work was checked by the tests named in the verification record; nobody
outside the project has reviewed it.

## Status by area

Legend: **done** = implemented, tested, documented · **partial** = usable, with
gaps listed · **not started** · **blocked** = needs something this machine lacks.

| area | status | notes |
|---|---|---|
| Audit defects A1 to A11, B1 to B14 | done | each code defect has a regression test |
| Tensor core (strided views, broadcasting) | done | overflow-checked shapes; in-place writes refused on self-overlapping views |
| Indexing: gather, scatter_add, index_select, masked_select/fill, pad, split/chunk, repeat, cumsum, tril/triu, sort, topk, einsum | done | all differentiable to any order |
| Runtime dtypes (f16, bf16, int types as tensors) | partial | `DType` covers 10 types for I/O; f16/bf16 conversion is exact and round-to-nearest-even; tensors are still float or double |
| Device abstraction / CUDA / HIP | blocked | no GPU on the development machine; nothing GPU-related is claimed |
| Reverse-mode autograd | done | hooks, anomaly mode, `tt::grad` that leaves `.grad` alone |
| Higher-order autograd (`create_graph`) | done | every built-in op is twice differentiable; checked by `gradgradcheck` |
| jvp, vjp, hvp, jacobian, hessian | done | jvp is native forward mode; hvp is forward over reverse, with reverse over reverse as an option |
| Forward mode, mixed modes | done | rules checked for every op; scopes do not nest |
| Batched / per-sample gradients (vmap) | not started | |
| Gradient checkpointing | done | RNG is rewound so dropout masks repeat; bit-identical gradients in tests |
| Graph visualisation | done | `graph_to_dot` (Graphviz) |
| Vectorised elementwise and row kernels | done | AVX-512, AVX2+FMA, baseline; error bounds in ulp are tested |
| GEMM | done (from baseline) | plus a path for products with 1 to 3 rows (decoding) |
| Persistent thread pool, affinity, NUMA | not started | OpenMP as before |
| ARM NEON / SVE kernels | not started | arm64 uses the portable kernel (CI builds and tests it) |
| Kernel autotuning research (section 8) | done (first study) | 300 generated kernels; negative result: hand-written tiles within noise of the best; see research/kernel_autotuning |
| Arena and caching allocators | done (from baseline) | statistics feed the attention memory test |
| Exact tiled attention (online softmax) | done | causal, key masks, grouped-query, KV-cache offsets; O(T) extra memory for values, gradients and Hessian-vector products |
| RoPE, RMSNorm, SwiGLU | done | |
| Transformer LM (GPT-2 and Llama layouts) | done | matches PyTorch on three checkpoints (below) |
| Byte-level BPE tokenizer | done | identical ids to Hugging Face on 205 texts per vocabulary |
| Safetensors read/write | done | memory-mapped; strict header validation; atomic writes |
| Generation: greedy, temperature, top-k, top-p, repetition penalty, KV cache, batching, streaming, stop tokens | done | batched output equals unbatched output (tested) |
| Int8 weight-only inference | done | per-row scales; measured in the README |
| Int4, activation quantisation, QAT | not started | |
| Mixed precision training, loss scaling | not started | needs half-precision tensors first |
| Paged KV cache, prefix sharing, continuous batching, chunked prefill, preemption | done | outputs equal one-at-a-time generation |
| Speculative decoding | done | single sequence; no speedup measured with an int8 draft (README) |
| HTTP server | not started | in-process API only |
| nn layers: Linear, Conv2d, pooling, LayerNorm, RMSNorm, Embedding, Dropout, attention blocks | done | |
| nn layers: BatchNorm, GroupNorm, RNN/LSTM/GRU, Conv1d, grouped and dilated Conv2d, ConvTranspose2d | done | match PyTorch |
| nn layers: Conv3d, MoE, adaptive pooling, ALiBi | not started | |
| Optimizers: SGD (momentum, Nesterov), Adam, AdamW, clipping, StepLR, warmup+cosine | done (from baseline) | |
| Optimizers: RMSprop, Adagrad, Lion; EMA; plateau schedule; parameter groups | done | the first two match PyTorch, Lion a reference written from the paper |
| Exact resume (model, optimizer, RNG) | done | bit-identical to an uninterrupted run in tests |
| Optimizers: LAMB, Adafactor, L-BFGS | not started | |
| Graph compiler | done | capture, folding, CSE, fusion, in-place reuse, memory plan; fixed shapes, no code generation |
| Peak-memory scheduling | done | exact search with certificates; 74 of 120 study graphs solved |
| Data-parallel training | done | processes on one machine; equals full-batch training to rounding |
| Multi-machine transport, tensor and pipeline parallelism | not started | |
| Python bindings | partial | no custom modules, tokenizer or safetensors; `pip install .` checked in a clean environment on Linux only |
| Profiler, Chrome trace export | partial | for compiled programs; eager ops are not profiled |
| Benchmarks with statistics and environment record | done | median, min, max, p95, CSV output |
| CMake package (`find_package(TinyTorch)`) | done | checked with a separate consumer project |
| CI: gcc, clang, ASan+UBSan, TSan, no-OpenMP, arm64, Python | done | see the Actions tab |

## Verification record

Version 1.2, GCC 13.3 unless noted:

| check | result |
|---|---|
| Release, `-Werror`: CTest (full suite, generic GEMM kernel, reduced thread limit) | 161 cases, 35,999 assertions, all pass |
| ASan + UBSan, Debug: same CTest | all pass, no reports |
| TSan, OpenMP off, library's own threads: full suite | 160 cases (one needs OpenMP), all pass, no reports |
| Clang 18, GCC without OpenMP, arm64 | all pass in CI |
| Python bindings against PyTorch 2.16 | 114 tests pass |
| Wheel built with `pip`, installed in a clean environment | gradient example correct |

Comparison with PyTorch 2.16 on real checkpoints (`tools/make_reference.py`, then
`build/tests/reference_check`). Input: 48 tokens; errors are float32 vs float32.

| model | tokenizer | logits max abs error | loss error | gradient rel. error (worst of 5 to 6 tensors) | greedy, 32 tokens |
|---|---|---:|---:|---:|---|
| GPT-2 124M | 205/205 texts identical | 3.8e-4 | 0 | 2.2e-4 | identical |
| SmolLM2-135M (Llama, GQA 9/3, bf16 weights) | 205/205 | 3.6e-4 | 5.7e-6 | 2.4e-5 | identical |
| stories15M (Llama) | n/a (SentencePiece vocabulary) | 4.0e-5 | 9.5e-7 | 1.5e-5 | identical |

Measured results are in the README's Performance section, which is generated from
`bench/results/`, and in the two study reports under `research/`.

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
- **Forward mode is a second set of rules, not a second engine.** Each op computes
  its output's tangent inline, and backward closures run unchanged on tensors that
  carry tangents. The old jvp, built from two vjps, stays as an independent check.
- **The compiler replays eager kernels** instead of generating code. Results are
  therefore bit-identical and every op is supported at once; the price is little
  gain where one kernel dominates.
- **Pages are attention tiles.** The serving engine needs no gather step because the
  online softmax already works tile by tile.
- **Double backward of attention has its own kernels**, the one exception to
  `vjp_by_composition`, since composing it needs O(T^2) memory.
- **Int8 is weight-only with per-row scales.** Decoding is memory-bound, so a
  quarter of the bytes gives most of the speed. Activations stay float, which
  keeps accuracy close to float32 without calibration.

## Known limitations

- Tensors live on the CPU and hold float or double only.
- `Tokenizer` handles byte-level BPE (GPT-2, SmolLM2, Qwen-style). SentencePiece
  vocabularies (Llama 2) load as models but have no tokenizer; prompts must be ids.
- `load_pretrained` reads a single `model.safetensors` file; sharded checkpoints
  and scaled RoPE (`rope_scaling`) are rejected with an error.
- The global random generator is not thread safe, and neither is an `Engine`.
- Compiled programs have fixed shapes.
- Compiled transformer gradients are no faster than eager ones and use more memory.
- Without a shared prefix, the serving engine is slower than one padded batch when all
  requests arrive together.
- Fusion can raise the peak memory of reverse-over-reverse programs;
  `ScheduleKind::MinPeak` reduces it.
- arm64 is tested in CI but has not been benchmarked.
- Benchmarks were run on one 4-vCPU cloud VM; numbers on other machines will differ.

## Next steps, in order

1. Per-sample gradients through vmap-style batching rules.
2. Break the symmetry of independent updates in the scheduler, which is where the
   exact search runs out of budget, and reschedule after fusion by default if the
   gain holds up.
3. Overlap gradient communication with the backward pass.
4. Half-precision tensor storage and mixed-precision training with loss scaling.
5. Fuse speculative decoding into the engine, with a draft that is much cheaper than
   its target; an int8 copy is not.
6. Extend the autotuning study where it could pay off: per-shape cache blocking
   and edge-tile kernels, measured on a quieter (dedicated) machine.
7. CUDA backend, once a machine with a GPU is available.
