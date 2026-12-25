# Contributing

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Before sending a change, also run the sanitizer build:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTT_SANITIZE=address,undefined -DTT_BUILD_BENCHMARKS=OFF
cmake --build build-asan -j && ctest --test-dir build-asan --output-on-failure
```

and, if it touches threads, ThreadSanitizer (OpenMP off, because libgomp is not instrumented):

```bash
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=Release -DTT_SANITIZE=thread -DTT_OPENMP=OFF -DTT_BUILD_BENCHMARKS=OFF
cmake --build build-tsan -j && ctest --test-dir build-tsan --output-on-failure
```

## Rules for changes

- **New differentiable op:** add a case to `tests/op_table.h`. It is then checked in
  forward mode, in both kinds of Hessian-vector product and by the compiler. Add a
  `check(...)` line to `tests/test_gradcheck.cpp` as well. If the op cannot support second
  derivatives, leave `twice_differentiable` false so `create_graph` refuses it.
- **New public name:** add it to `docs/api.md`; `python3 tools/check_api_docs.py` checks.
- **Bug fix:** add a test that fails without the fix.
- **Performance claim:** add or extend a program in `bench/`, run it, and commit
  the output to `bench/results/` together with the environment block it prints.
  Then run `python3 tools/readme_tables.py`; tables are never edited by hand.
  Report the median and the spread, and include cases where the change does not help.
- **Kernels** must keep a portable fallback and must be selected at run time by
  CPU feature, not by compile flags, so one binary runs everywhere.
- **Tolerances** in tests may only be loosened with a written argument for why the
  new bound is still tight (an error analysis, not "it failed").
- Formatting follows `.clang-format`.

## Reference checks against PyTorch

```bash
pip install torch transformers safetensors tokenizers
python tools/make_reference.py path/to/hf_model_dir
./build/tests/reference_check path/to/hf_model_dir
```

## Python

```bash
pip install . pytest torch
python -m pytest python/tests
```

## Studies

State the hypotheses and what would refute them in a commit before the first full
run. Report every configuration, including failed and unfavourable ones.
