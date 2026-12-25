TinyTorch GEMM benchmark (fastest of repeated runs).

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 2d08163, GEMM kernel avx512f 14x32
- Threads available: 4

Active kernel: avx512f 14x32; OpenBLAS core: Cooperlake

float, 1 thread, GFLOP/s (higher is better)

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 21.2 | 67.0 | 81.0 | 130.5 | 0.62x |
| square | 128 x 128 x 128 | 24.5 | 82.1 | 110.8 | 109.6 | 1.01x |
| square | 256 x 256 x 256 | 24.4 | 91.8 | 127.7 | 125.2 | 1.02x |
| square | 512 x 512 x 512 | 22.3 | 81.1 | 126.0 | 117.4 | 1.07x |
| square | 1024 x 1024 x 1024 | 20.1 | 73.2 | 116.8 | 114.4 | 1.02x |
| square | 2048 x 2048 x 2048 | 19.8 | 70.5 | 105.5 | 119.7 | 0.88x |
| MLP fwd | 256 x 1024 x 784 | 22.0 | 76.1 | 115.2 | 115.2 | 1.00x |
| MLP dW | 784 x 1024 x 256 | 23.0 | 88.1 | 132.3 | 122.6 | 1.08x |
| conv im2col | 64 x 3136 x 288 | 19.8 | 60.7 | 87.0 | 94.6 | 0.92x |
| tall-skinny | 4096 x 64 x 4096 | 18.8 | 59.9 | 75.0 | 74.1 | 1.01x |
