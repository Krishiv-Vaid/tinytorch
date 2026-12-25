# API reference

The headers in `include/tinytorch/` carry the exact signatures and semantics; this
page lists what exists. `#include "tinytorch/tinytorch.h"` brings in everything.
`python3 tools/check_api_docs.py` verifies that no public op, layer or optimizer is
missing here.

## Tensors (`tensor.h`, `shape.h`, `random.h`)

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

## Autograd (`tensor.h`, `autograd.h`, `gradcheck.h`)

- Dynamic graph; the backward engine runs nodes in topological order (Kahn's algorithm)
- `backward`, `tt::grad` (leaves `.grad` alone; `create_graph` for higher orders),
  `detach`, `NoGradGuard`, hooks, anomaly mode
- Saved-tensor version counters: if backward needs a tensor that was modified in
  place, it raises an error instead of returning a wrong gradient
- Forward mode: `ForwardAD`, `make_dual`, `tangent_of`
- `vjp`, `jvp`, `jvp_by_double_vjp`, `hvp`, `jacobian`, `jacobian_forward`, `hessian`
- `checkpoint` (recompute instead of store), `graph_to_dot` (Graphviz)
- `gradcheck`, `gradgradcheck`: analytic against central differences

## Operations (`ops.h`)

Instantiated for float and double, and at least twice differentiable unless they
return indices.

- **Arithmetic:** `+ - * /` with tensors and scalars (`add`, `sub`, `mul`, `div`,
  `add_scalar`, `mul_scalar`, `rsub_scalar`, `rdiv_scalar`), `neg`, `pow`, `maximum`, `minimum`, `where`
- **Elementwise:** `exp`, `log`, `sqrt`, `abs`, `square`, `sin`, `cos`, `relu`,
  `leaky_relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `clamp`
- **Reductions:** `sum`, `mean`, `var`, `max`, `min`, `argmax`, `argmax_indices`,
  `logsumexp`, `sum_to`, `cumsum`. Float sums accumulate in double.
- **Linear algebra:** `matmul` (dot, matrix-vector, batched with broadcasting),
  `linear`, `einsum`
- **Normalisation and activation over a dim:** `softmax`, `log_softmax`, `layer_norm`, `rms_norm`
- **Losses:** `cross_entropy` (label smoothing), `nll_loss`, `mse_loss`,
  `binary_cross_entropy_with_logits`
- **Convolution:** `conv1d`, `conv2d` (stride, padding, dilation per axis, groups),
  `conv_transpose2d`, `conv2d_input_grad`, `conv2d_weight_grad`, `max_pool2d`, `avg_pool2d`
- **Attention:** `attention` (tiled, exact), `attention_reference` (textbook), `rotary`
- **Shape and indexing:** `cat`, `stack`, `split`, `chunk`, `repeat`, `pad`, `tril`,
  `triu`, `gather`, `scatter_add`, `index_select`, `index_add_rows`, `masked_select`,
  `masked_fill`, `embedding`, `sort`, `topk`
- **Other:** `dropout`, `allclose`, `max_abs_diff`

## Layers (`nn.h`, `transformer.h`)

- `Module`: named parameters and buffers, `train` / `eval`, `zero_grad`, printable
  summary, `save` / `load`; `save_tensors`, `load_tensors`; `ParameterSwap`, `SkipInit`
- `Linear`, `Conv1d`, `Conv2d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `Embedding`,
  `Dropout`, `Flatten`, `Sequential`, `Recurrent` (RNN, GRU, LSTM)
- `BatchNorm`, `GroupNorm`, `LayerNorm`, `RMSNorm`
- `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid`
- `TransformerLM`, `TransformerBlock`, `SelfAttention`, `MLP`; `load_pretrained`, `generate`
- Initialisers: Kaiming, Xavier, uniform and normal. `Linear` and `Conv2d` start like PyTorch's.

## Training (`optim.h`, `distributed.h`)

- `SGD`, `Adam`, `AdamW`, `RMSprop`, `Adagrad`, `Lion`; per-parameter settings with
  `Optimizer::configure`, `no_decay_parameters`
- `StepLR`, `CosineLR` (warmup), `PlateauLR`, `EMA`, `clip_grad_norm`
- `save_checkpoint`, `load_checkpoint`: model, optimizer and random state
- `dist::launch`, `dist::ProcessGroup`, `dist::DataParallel` ([distributed.md](distributed.md))

## Compiler (`compile.h`, `schedule.h`)

- `compile` returns a `Compiled` program with `CompileStats`, `profile` and `chrome_trace`
  ([compiler.md](compiler.md))
- `min_peak_order`, `beam_order`, `greedy_order`, `program_order`, `schedule_peak`
  ([scheduling.md](scheduling.md))

## Inference (`engine.h`, `quant.h`, `tokenizer.h`, `safetensors.h`)

- `Engine` (continuous batching, `PagePool`, prefix cache), `generate_speculative`
  ([serving.md](serving.md))
- `Int8Weight` and `TransformerLM::quantize_int8`
- `Tokenizer`: byte-level BPE, train, load and save
- `SafeTensors`: memory-mapped reading, atomic writing

## Performance infrastructure (`gemm.h`, `allocator.h`, `parallel.h`)

- `gemm` takes a row and a column stride per operand, and dispatches at run time
  to AVX-512, AVX2/FMA or portable micro-kernels, threaded with OpenMP
- Elementwise ops, reductions, softmax, layer norm and convolution are multithreaded
- `Arena`, `ArenaScope`, the caching allocator, and per-thread scratch arenas
  for kernel workspaces
