# Changelog

## 1.2.0 (unreleased)

### Fixed (second audit, docs/audit.md)
- Work of threads that OpenMP did not deliver was skipped, silently (B9).
- Backward from several roots depended on heap addresses (B13).
- `gradcheck` accepted NaN gradients and empty comparisons (B2, B3); `reference_check`
  without arguments passed (B1).
- Out-of-bounds access in nested `conv2d` backward (B11); exceptions in parallel
  kernels terminated the process (B10); overflow in range checks (B4, B5).
- NaN handling in `gelu'` and elsewhere (B6, B7); unversioned attention key mask (B8).
- `conv_transpose2d` with output padding of a stride or more (B14).
- Tables in the README are generated from the raw results (B12).

### Added
- Native forward mode (`ForwardAD`, `make_dual`, `tangent_of`), `jacobian_forward`,
  forward-over-reverse `hvp`.
- Second derivatives of attention in O(T) memory; convolution gradients as
  differentiable ops; stride, padding, dilation per axis and groups; `conv1d`, `conv_transpose2d`.
- Graph compiler (`compile`), peak-memory schedulers (`schedule.h`), per-op profile
  with Chrome trace export.
- `nn::Engine`: continuous batching over a paged, prefix-sharing KV cache.
  `generate_speculative`.
- `BatchNorm`, `GroupNorm`, `Recurrent` (RNN, GRU, LSTM), `Conv1d`, `ConvTranspose2d`;
  module buffers; `RMSprop`, `Adagrad`, `Lion`, `EMA`, `PlateauLR`; `save_checkpoint`.
- Data-parallel training over processes on one machine (`distributed.h`).
- Parameter groups: `Optimizer::configure`, `no_decay_parameters`.
- Python bindings and a wheel build; tests against PyTorch.
- Study of peak-memory scheduling (`research/scheduling`).

### Changed
- `jvp` uses forward mode; the former implementation is `jvp_by_double_vjp`.
- State dicts are written to a temporary file and renamed.

## 1.1.0

### Fixed (audit findings, see docs/audit.md)
- Shape products that overflow `int64` or the address space are rejected (A1).
- In-place writes to self-overlapping views (`expand`) are refused (A2).
- `copy_`/`add_` from a tensor that requires grad into an untracked one is an error (A3).
- Sums over leading dimensions accumulate long runs in double (A4).
- `conv2d` rejects kernels larger than the padded input at any stride (A5).
- `pow(x, 0)` and `gelu` gradients are finite everywhere (A6).
- `tanh` keeps relative accuracy near zero (A7).
- `argmax` refuses dimensions whose indices a float cannot hold; `argmax_indices` returns exact integers (A8).
- Tied parameters are counted and optimised once; passing a parameter twice to an optimizer is an error (A9).
- `Module::load` validates the whole file before changing any parameter (A10).
- `nll_loss` rejects an empty batch (A11).
- `find_package(TinyTorch)` works after `cmake --install` (the package config file was missing).

### Added
- Autograd: `tt::grad` with `create_graph`, `retain_graph` and `allow_unused`;
  second and higher derivatives for every built-in op; `gradgradcheck`;
  `vjp`, `jvp`, `hvp`, `jacobian`, `hessian`; `checkpoint`; gradient hooks;
  `AnomalyGuard`; `graph_to_dot`.
- Ops: `gather`, `scatter_add`, `index_select`, `masked_select`, `masked_fill`,
  `pad`, `split`, `chunk`, `repeat`, `cumsum`, `tril`, `triu`, `sort`, `topk`,
  `einsum`, `index_add_rows`, `rms_norm`, `rotary`, `attention` (tiled, exact),
  `attention_reference`.
- Vectorised float kernels for `exp`, `tanh`, `sigmoid`, `gelu`, `silu`, their
  gradients, softmax, cross-entropy, layer norm and dot products, with run-time
  dispatch to AVX-512, AVX2+FMA or a portable build.
- GEMM path for products with at most 3 rows and contiguous `B` columns.
- Transformers (`transformer.h`): GPT-2 and Llama-style decoder models, KV cache,
  greedy/temperature/top-k/top-p/repetition-penalty sampling, batched and
  streaming generation, `load_pretrained` for Hugging Face checkpoints.
- `Tokenizer`: byte-level BPE training, loading, saving and encoding.
- Safetensors reading (memory-mapped, validated) and writing (atomic).
- `DType` with exact half and bfloat16 conversion.
- Int8 weight-only quantisation (`Int8Weight`, `linear_int8`, `TransformerLM::quantize_int8`).
- Examples: `generate` (pretrained text generation), `char_lm` (character-level GPT training).
- Benchmarks: `bench_attention`, `bench_ops`, `bench_inference`; all benchmarks
  report the machine and build, and the new ones report medians and spread.
- `reference_check` and `tools/make_reference.py`: comparison with PyTorch.
- Documentation: `docs/audit.md`, `docs/autograd.md`, `docs/attention.md`,
  `ROADMAP.md`, `CONTRIBUTING.md`, `CITATION.cff`.

### Changed
- `Module::register_parameter` returns the tensor by value.
- `set_history` takes an optional `twice_differentiable` flag (default false).

## 1.0.0

Initial release: strided tensors, reverse-mode autograd, nn layers, SGD/Adam,
BLIS-style GEMM with AVX2 and AVX-512 kernels, caching and arena allocators.
