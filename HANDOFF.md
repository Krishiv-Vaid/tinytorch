# Handoff

State of version 1.2. What exists and how it was checked is in
[ROADMAP.md](ROADMAP.md); defects found and fixed are in [docs/audit.md](docs/audit.md).

## How to verify

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTT_WERROR=ON && cmake --build build -j && ctest --test-dir build
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTT_SANITIZE=address,undefined -DTT_BUILD_BENCHMARKS=OFF && cmake --build build-asan -j && ctest --test-dir build-asan
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Release -DTT_SANITIZE=thread -DTT_OPENMP=OFF -DTT_BUILD_BENCHMARKS=OFF && cmake --build build-tsan -j && ctest --test-dir build-tsan
# Against PyTorch: op by op, then on real checkpoints (a Hugging Face model directory)
pip install . pytest torch transformers safetensors tokenizers && python -m pytest python/tests
python3 tools/make_reference.py MODEL_DIR && ./build/tests/reference_check MODEL_DIR
# Benchmarks and the tables made from them
./build/bench/bench_compile --threads 4 > bench/results/compile_4t.md
./build/bench/bench_serving MODEL_DIR --threads 4 --reps 5 > bench/results/serving_gpt2_4t.md
python3 tools/readme_tables.py --check
# Studies
research/scheduling/run.sh build research/scheduling/results.csv && python3 research/scheduling/analyze.py research/scheduling/results.csv
```

## Not verified

- See the Actions tab for the CI jobs added in 1.2 (TSan, Python).
- arm64 was only run on CI machines and under emulation, never benchmarked.
- MNIST, the character-level model, the GEMM comparison and the kernel microbenchmarks
  were not rerun for 1.2; their numbers are from 1.1.

## Known issues

- Timings on the development VM drift; interleave comparisons.
- Compiled transformer gradients are no faster than eager ones and use more memory.
- The serving engine is slower than one padded batch when all requests arrive
  together and share nothing.
- Fusion can raise the peak memory of reverse-over-reverse programs; use
  `ScheduleKind::MinPeak` for those.

Next steps are listed, in order, in ROADMAP.md.
