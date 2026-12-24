## What changes, and why

## How it was checked

- [ ] `ctest --test-dir build` passes
- [ ] The sanitizer build passes (for changes to kernels, memory or threads)
- [ ] New ops are in `tests/op_table.h`; bug fixes have a test that fails without them
- [ ] Performance claims come with raw output in `bench/results/`
