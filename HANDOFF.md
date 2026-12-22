# Handoff

State at the end of the session that produced commits `08a91be` to the current HEAD
on branch `develop` (based on `main` at `2c16081`).

## Done
Everything marked done in [ROADMAP.md](ROADMAP.md): audit fixes A1 to A11,
higher-order autograd and functional API, indexing ops, vectorised kernels, tiled
attention, transformers with pretrained loading (verified against PyTorch),
tokenizer, safetensors, int8 inference, benchmarks with recorded environments,
and the first kernel-autotuning study (results in `research/kernel_autotuning/`).

## How to verify
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTT_SANITIZE=address,undefined -DTT_BUILD_BENCHMARKS=OFF && cmake --build build-asan -j && ctest --test-dir build-asan
# PyTorch comparison (needs torch, transformers, safetensors, tokenizers and a HF model directory):
python3 tools/make_reference.py MODEL_DIR && ./build/tests/reference_check MODEL_DIR
# Research study (about 3 minutes):
research/kernel_autotuning/run.sh build
```
Last results: 115 test cases / 22,123 assertions pass; CTest 2/2 for GCC
Release, ASan+UBSan, Clang -Werror and GCC -Werror without OpenMP;
`reference_check` passes for GPT-2, SmolLM2-135M and stories15M.

## Known issues
- Benchmark timings on the development VM drift by up to 30% between periods;
  interleave comparisons (as the research harness does) before trusting small differences.
- AVX2 GELU is about 3x slower than AVX-512 GELU (part of its loop is not vectorised).
- Int8 prefill is slower than float32 prefill (per-call dequantisation).

## Next steps
See "Next steps, in order" in ROADMAP.md. The first concrete tasks:
1. ThreadSanitizer CI job (OpenMP needs `OMP_NUM_THREADS` and a TSan-instrumented libgomp, or a build without OpenMP).
2. Cache dequantised int8 blocks across prefill calls, or a fused int8 GEMM micro-kernel.
3. BatchNorm, GroupNorm, LSTM, Conv1d with gradchecks; Lion and RMSProp.
