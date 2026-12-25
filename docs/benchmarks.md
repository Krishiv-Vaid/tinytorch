# Benchmarks

Raw output of `bench/bench_gemm` and `bench/bench_alloc`, recorded for
version 1.0. The current results are in the README and `bench/results/`.

**Machine:** cloud VM, Intel Xeon @ 2.30 GHz (Skylake-SP class, AVX-512F), 4
vCPUs (1 thread per core), Ubuntu 24.04, GCC 13.3 `-O3`, OpenBLAS 0.3.26
(pthreads build from Ubuntu's `libopenblas-dev`). A shared VM is noisy: repeat
runs of the same shape vary by about 5%.

Each number is the best of repeated runs after a warm-up, operands row-major,
`C = A * B` (beta = 0). "OpenBLAS core: Haswell" means the run set
`OPENBLAS_CORETYPE=Haswell`, which makes OpenBLAS use its AVX2 kernels: the
like-for-like comparison for TinyTorch's AVX2/FMA kernel.

Reproduce:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/bench/bench_gemm --threads 1
OPENBLAS_CORETYPE=Haswell ./build/bench/bench_gemm --threads 1 --kernel avx2
./build/bench/bench_gemm --threads 4
./build/bench/bench_gemm --threads 1 --double
./build/bench/bench_alloc
```

## float, 1 thread, versus OpenBLAS SkylakeX (AVX-512) kernels

GFLOP/s, higher is better.

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 27.0 | 79.5 | 96.6 | 182.2 | 0.53x |
| square | 128 x 128 x 128 | 29.3 | 99.7 | 137.4 | 143.0 | 0.96x |
| square | 256 x 256 x 256 | 31.1 | 113.4 | 171.1 | 167.0 | 1.02x |
| square | 512 x 512 x 512 | 31.2 | 108.6 | 157.0 | 151.8 | 1.03x |
| square | 1024 x 1024 x 1024 | 27.1 | 99.8 | 148.1 | 154.1 | 0.96x |
| square | 2048 x 2048 x 2048 | 25.3 | 90.6 | 130.9 | 161.4 | 0.81x |
| MLP fwd | 256 x 1024 x 784 | 28.2 | 91.9 | 136.8 | 143.2 | 0.96x |
| MLP dW | 784 x 1024 x 256 | 29.7 | 111.4 | 163.2 | 158.1 | 1.03x |
| conv im2col | 64 x 3136 x 288 | 26.1 | 71.1 | 100.1 | 101.3 | 0.99x |
| tall-skinny | 4096 x 64 x 4096 | 24.1 | 76.8 | 105.4 | 100.2 | 1.05x |

## float, 1 thread, AVX2 versus OpenBLAS Haswell (AVX2) kernels

GFLOP/s, higher is better.

| shape | M x N x K | avx2-fma 6x16 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|
| square | 64 x 64 x 64 | 82.9 | 96.5 | 0.86x |
| square | 128 x 128 x 128 | 99.5 | 102.3 | 0.97x |
| square | 256 x 256 x 256 | 112.5 | 109.5 | 1.03x |
| square | 512 x 512 x 512 | 109.2 | 114.5 | 0.95x |
| square | 1024 x 1024 x 1024 | 110.1 | 112.6 | 0.98x |
| square | 2048 x 2048 x 2048 | 95.0 | 110.2 | 0.86x |
| MLP fwd | 256 x 1024 x 784 | 94.0 | 110.2 | 0.85x |
| MLP dW | 784 x 1024 x 256 | 111.1 | 108.9 | 1.02x |
| conv im2col | 64 x 3136 x 288 | 69.8 | 97.6 | 0.72x |
| tall-skinny | 4096 x 64 x 4096 | 77.5 | 76.5 | 1.01x |

## float, 4 threads, versus OpenBLAS SkylakeX kernels

GFLOP/s, higher is better.

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 26.4 | 79.7 | 96.8 | 181.6 | 0.53x |
| square | 128 x 128 x 128 | 47.8 | 125.8 | 142.4 | 158.5 | 0.90x |
| square | 256 x 256 x 256 | 108.5 | 292.1 | 381.7 | 351.3 | 1.09x |
| square | 512 x 512 x 512 | 115.2 | 365.0 | 522.3 | 478.6 | 1.09x |
| square | 1024 x 1024 x 1024 | 114.7 | 389.4 | 554.6 | 591.6 | 0.94x |
| square | 2048 x 2048 x 2048 | 101.7 | 378.3 | 574.0 | 643.6 | 0.89x |
| MLP fwd | 256 x 1024 x 784 | 107.7 | 304.6 | 498.7 | 536.8 | 0.93x |
| MLP dW | 784 x 1024 x 256 | 116.2 | 393.8 | 602.2 | 543.5 | 1.11x |
| conv im2col | 64 x 3136 x 288 | 76.1 | 372.2 | 420.2 | 452.3 | 0.93x |
| tall-skinny | 4096 x 64 x 4096 | 99.6 | 322.5 | 417.7 | 307.0 | 1.36x |

## float, 4 threads, AVX2 versus OpenBLAS Haswell kernels

GFLOP/s, higher is better.

| shape | M x N x K | avx2-fma 6x16 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|
| square | 64 x 64 x 64 | 81.3 | 98.7 | 0.82x |
| square | 128 x 128 x 128 | 132.0 | 143.0 | 0.92x |
| square | 256 x 256 x 256 | 306.9 | 285.0 | 1.08x |
| square | 512 x 512 x 512 | 363.8 | 369.7 | 0.98x |
| square | 1024 x 1024 x 1024 | 385.9 | 410.5 | 0.94x |
| square | 2048 x 2048 x 2048 | 390.6 | 432.0 | 0.90x |
| MLP fwd | 256 x 1024 x 784 | 310.3 | 386.4 | 0.80x |
| MLP dW | 784 x 1024 x 256 | 392.8 | 374.7 | 1.05x |
| conv im2col | 64 x 3136 x 288 | 372.6 | 340.6 | 1.09x |
| tall-skinny | 4096 x 64 x 4096 | 323.3 | 210.7 | 1.53x |

## double, 1 thread, versus OpenBLAS SkylakeX kernels

GFLOP/s, higher is better.

| shape | M x N x K | generic 4x4 | avx2-fma 6x8 | avx512f 14x16 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 13.4 | 46.3 | 60.7 | 95.1 | 0.64x |
| square | 128 x 128 x 128 | 14.9 | 54.4 | 79.6 | 65.6 | 1.21x |
| square | 256 x 256 x 256 | 15.2 | 57.8 | 90.0 | 73.7 | 1.22x |
| square | 512 x 512 x 512 | 14.9 | 54.4 | 86.8 | 71.0 | 1.22x |
| square | 1024 x 1024 x 1024 | 14.5 | 50.5 | 71.9 | 73.1 | 0.98x |
| square | 2048 x 2048 x 2048 | 13.7 | 44.1 | 63.4 | 77.1 | 0.82x |
| MLP fwd | 256 x 1024 x 784 | 13.1 | 48.8 | 73.9 | 71.3 | 1.04x |
| MLP dW | 784 x 1024 x 256 | 14.1 | 51.9 | 77.8 | 73.1 | 1.06x |
| conv im2col | 64 x 3136 x 288 | 12.0 | 33.9 | 49.3 | 63.7 | 0.77x |
| tall-skinny | 4096 x 64 x 4096 | 13.0 | 40.3 | 52.5 | 39.1 | 1.34x |

## Allocators: one training step

MLP 64 -> 6 x (GELU, LayerNorm, Linear) -> 10, Adam, 200 steps per measurement

| batch x width | allocator | ms / step | system allocations / step |
|---|---|---:|---:|
| 32 x 64 | malloc (aligned new/delete) | 0.426 | 105.00 |
| 32 x 64 | caching (default) | 0.388 | 0.00 |
| 32 x 64 | ArenaScope per step | 0.383 | 0.00 |
| 64 x 256 | malloc (aligned new/delete) | 3.592 | 105.00 |
| 64 x 256 | caching (default) | 3.226 | 0.00 |
| 64 x 256 | ArenaScope per step | 3.211 | 0.00 |
| 256 x 512 | malloc (aligned new/delete) | 15.358 | 105.00 |
| 256 x 512 | caching (default) | 12.796 | 0.00 |
| 256 x 512 | ArenaScope per step | 12.561 | 0.00 |
