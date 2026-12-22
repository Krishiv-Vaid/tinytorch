#!/bin/bash
# Generates, compiles and evaluates the kernel space; then analyses the results.
#   research/kernel_autotuning/run.sh [BUILD_DIR]     (default: build, must contain libtinytorch.a)
set -e
here=$(cd "$(dirname "$0")" && pwd)
build=$(cd "${1:-$here/../../build}" && pwd)
out=$here/results
mkdir -p "$out" "$build/autotune"
python3 "$here/gen.py" "$build/autotune/kernels.inc"
start=$(date +%s)
g++ -std=c++20 -O2 -fopenmp -I"$here/../../include" -I"$build/autotune" "$here/harness.cpp" "$build/libtinytorch.a" -o "$build/autotune/harness"
echo "compiled in $(( $(date +%s) - start )) s"
OMP_NUM_THREADS=1 "$build/autotune/harness" "$out/micro.csv" "$out/gemm.csv"
python3 "$here/analyze.py" "$out" > "$out/summary.md"
cat "$out/summary.md"
