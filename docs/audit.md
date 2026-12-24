# Repository audits

Two audits so far. The first covers commit `2c16081`, the second `9aee465`.

# Second audit (baseline `9aee465`)

Every finding was reproduced before it was fixed.

| # | severity | finding | evidence at baseline |
|---|---|---|---|
| B1 | high (false assurance) | `reference_check` without arguments reported success. | exit code 0, nothing checked |
| B2 | high (false assurance) | `gradcheck` accepted NaN and infinite gradients, because comparisons with NaN are false. | a NaN gradient passed |
| B3 | medium (false assurance) | `gradcheck` passed when it had compared nothing. | function of an empty input |
| B4 | medium (memory safety) | Range checks in `slice` and `narrow` could overflow. | sizes near 2^63 |
| B5 | medium | The same in `expand`, `pad` and `arange`, including conversion of NaN to an integer. | undefined behaviour |
| B6 | medium (numerical) | The derivative of `gelu` was NaN for large inputs under `create_graph`. | NaN |
| B7 | low (numerical) | Some ops treated NaN differently depending on the operand order. | asymmetric results |
| B8 | medium | The attention key mask was saved without a version check, so changing it before backward gave a wrong gradient. | no error |
| B9 | **high (silent wrong results)** | When OpenMP delivered fewer threads than requested, the work of the missing threads was never done. | `OMP_THREAD_LIMIT=2`: matmul error 103.8, and 524,288 wrong elements in one elementwise result |
| B10 | high (robustness) | An exception inside a parallel kernel terminated the process. | `std::terminate` |
| B11 | high (memory safety) | `conv2d` backward indexed per-thread buffers with the wrong thread number in nested parallel regions. | out-of-bounds access under ASan |
| B12 | medium (documentation) | The attention table in the README did not match the raw results it cited. | 75.6 / 246.1 ms in the text, 89.0 / 224.0 in the file |
| B13 | medium (reproducibility) | Backward from several roots ran nodes in the order of their addresses, and leaf hooks likewise. Double backward therefore ran, and could round, differently each time. | 14 of 14 captured double-backward graphs changed from run to run |
| B14 | low | `conv_transpose2d` rejected output padding of a stride or more, which is valid with dilation. | found by comparison with PyTorch |

Two problems came from the 1.2 work itself and were found by running it more widely.
The new elementwise fusion code did not compile with `-Werror` on arm64 (unused function;
CI showed it). Tests used fixed paths in the temporary directory, so two suites running at the
same time damaged each other's files; paths are now unique per process.

B1 to B11 have tests in `tests/test_audit2.cpp` and `tests/test_threads.cpp`, B13 in
`tests/test_compile.cpp`, B14 in `tests/op_table.h` and `python/tests`. For B12, the
tables in the README are now generated from the files (`tools/readme_tables.py`)
and CI checks that they match. B13 was found by the scheduling study, B14 by the
PyTorch comparison; neither had been noticed by reading the code.

Also changed: attention's double backward used O(T^2) memory and now uses O(T).
Not changed: the global random generator is still not thread safe.

# First audit (baseline `2c16081`)

This audit was done before the work recorded in `ROADMAP.md` began. It covers the
code as it stood at commit `2c16081` ("ci: test the portable kernel on an arm64
Linux runner").

## Baseline

| item | result |
|---|---|
| Build | GCC 13.3, Release, OpenMP: clean, no warnings |
| Tests | 68 test cases, 10,300 assertions, all passing; CTest 2/2 (also re-runs GEMM-dependent tests on the portable kernel) |
| Size | about 7,200 lines of C++ in `include/`, `src/`, `tests/`, `bench/`, `examples/` |
| Machine | Intel Xeon @ 2.30 GHz (Sapphire Rapids class: AVX-512, AVX-512 BF16/FP16, AMX), 4 vCPUs, 48 KiB L1d and 2 MiB L2 per core, 15 GiB RAM, Ubuntu 24.04, kernel 6.18 |

Baseline single-thread float GEMM (fastest of repeated runs, GFLOP/s):

| shape | generic 4x8 | avx2 6x16 | avx512 14x32 | OpenBLAS 0.3.26 (SkylakeX) |
|---|---:|---:|---:|---:|
| 64³ | 26.3 | 79.2 | 97.4 | 161.8 |
| 256³ | 29.9 | 110.3 | 163.8 | 156.7 |
| 1024³ | 27.0 | 98.9 | 147.6 | 154.7 |
| 2048³ | 26.1 | 81.9 | 121.7 | 154.8 |
| 4096 x 64 x 4096 | 20.6 | 43.6 | 69.2 | 89.5 |

Baseline elementwise kernels (one thread, 512 x 1024 floats): `exp` 0.90 ms,
`tanh` 1.24 ms, `sigmoid` 3.38 ms, `gelu` 2.11 ms, `softmax` 1.98 ms,
`layer_norm` 1.11 ms, `gelu` forward+backward 5.24 ms.

## How the code is put together

- **Tensors.** `TensorT<T>` (float or double) is one `shared_ptr<TensorImpl>`.
  The impl holds a `shared_ptr<Storage>` (a 64-byte aligned block with a version
  counter), shape, strides and offset. Views share storage and change only the
  metadata. Every op is a template explicitly instantiated for float and double.
- **Autograd.** A dynamic tape: each differentiable op attaches a
  `FunctionNode` holding a `std::function` closure; inputs are `Edge`s to nodes or
  to leaf impls. Backward is Kahn's algorithm over the reachable subgraph. Saved
  tensors carry the storage version so in-place modification after saving is
  detected. Node destruction is iterative (no stack overflow on deep graphs).
- **Kernels.** Elementwise ops go through `strided_for`, which drops size-1
  dims, merges contiguous dims and parallelises with OpenMP. GEMM is BLIS-style
  (packing, cache blocking, a 2-D thread grid) with AVX-512, AVX2 and portable
  micro-kernels chosen at run time.
- **Memory.** A caching allocator (power-of-two size classes) is the default.
  `ArenaScope` bump-allocates tensors created in its scope, and keeps the arena
  alive while any of them is still referenced.

## Findings

Each finding was reproduced with a small program against the baseline library
(`numel overflow: 0 storage bytes 0`, and so on). All of them are fixed, and each
has a regression test in `tests/test_audit.cpp` with the same number.

| # | severity | finding | evidence at baseline |
|---|---|---|---|
| A1 | high (memory safety) | `numel` multiplied sizes without an overflow check. `Tensor::empty({2^32, 2^32})` produced a 0-byte storage with a huge shape, so any write was out of bounds. `infer_shape` had the same issue. | `numel({2^32,2^32}) == 0`, storage 0 bytes |
| A2 | high (silent wrong results) | In-place ops (`add_`, `fill_`, `copy_`) were allowed on self-overlapping views such as `expand`, so one memory location received many writes. | `zeros({1}).expand({100}).add_(ones)` gave 100 |
| A3 | medium | `copy_`/`add_` from a tensor that requires grad into an untracked tensor silently cut the graph. | result `requires_grad == false`, no error |
| A4 | medium (numerical) | Sums over a leading dimension accumulated in float, and stalled at 2^24. | `sum(ones({2e7, 2}), {0})` = 16777216 |
| A5 | medium | `conv2d` computed the output size with truncating division, so a kernel larger than the padded input passed the check when stride > 1. | 2x2 input, 3x3 kernel, stride 2: output `[1,1,1,1]` |
| A6 | medium (numerical) | `pow(x, 0)` had gradient `0 * 0^-1 = NaN` at 0; `gelu` gradient was NaN for large inputs (overflow in the cubic term). | both NaN |
| A7 | low (numerical) | `tanh(x) = 1 - 2/(exp(2x)+1)` has only absolute accuracy: `tanh(1e-8)` returned 0, `tanh(1e-4)` had 1.7e-4 relative error. | measured |
| A8 | low | `argmax` stored indices as float, which is inexact above 2^24. | index 16777217 returned as 16777216 |
| A9 | medium | A parameter registered under two names (weight tying) was listed twice, so optimizers updated it twice and `num_parameters` counted it twice. | SGD step applied twice (0.8 instead of 0.9) |
| A10 | medium (robustness) | `Module::load` trusted length fields (a 4 GiB name length was allocated) and modified parameters before the file had been fully validated. | partial loads possible |
| A11 | low | `nll_loss` on an empty batch returned NaN instead of an error. | NaN |

Other observations, which are limitations rather than bugs:

- **No higher-order derivatives.** Backward closures ran with grad mode off,
  and several used raw loops, so `create_graph` could not be offered. (Fixed:
  every built-in op is now twice differentiable and checked by `gradgradcheck`.)
- **Slow transcendental functions.** Elementwise ops called `std::exp`/`std::tanh`
  per element; the compiler cannot vectorise libm calls. (Fixed: vectorised
  kernels, 4 to 17 times faster.)
- **Missing pieces for transformers:** no attention, RoPE, RMSNorm, indexing ops,
  tokenizer, safetensors I/O, or generation. (Added.)
- **Benchmarks** reported only the fastest run and recorded neither the machine
  nor the build. (Fixed: median, spread and an environment block.)
- **The CMake package** exported targets but had no `TinyTorchConfig.cmake`, so
  `find_package(TinyTorch)` could not work after `cmake --install`. (Fixed, and
  checked with a separate consumer project.)
- **Device and dtype abstraction**: tensors are CPU-only and float/double only.
  Half and bfloat16 exist as file formats and conversions, not as tensor dtypes.
  (Not changed; see `ROADMAP.md`.)
- **Threading**: OpenMP regions are started per op; nested regions run serially.
  No persistent pool or affinity control. (Not changed.)
- **Thread safety**: the caching allocator and arena pool are mutex protected;
  grad mode, the arena scope and the scratch arena are thread-local. The global
  random generator is not thread safe. (Documented, not changed.)

## Priorities that followed from the audit

1. Fix A1 to A11 with regression tests (done first, in one commit).
2. Make autograd higher order, since attention backward, gradient penalties and
   Hessian-vector products all need it.
3. Vectorise the transcendental kernels that dominate transformer layers.
4. Build the transformer stack and validate it against PyTorch on real
   checkpoints before claiming it works.
5. Defer device abstraction, CUDA, compiler and distributed work: no GPU is
   available on the development machine, and these need a stable single-device
   core first.
