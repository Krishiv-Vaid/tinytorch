TinyTorch GEMM benchmark (fastest of repeated runs).

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit b784ef4, GEMM kernel avx512f 14x32
- Threads available: 4

Active kernel: avx512f 14x32; OpenBLAS core: SkylakeX

float, 4 threads, GFLOP/s (higher is better)

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 26.3 | 78.9 | 99.3 | 161.3 | 0.62x |
| square | 128 x 128 x 128 | 46.3 | 122.3 | 134.7 | 142.5 | 0.95x |
| square | 256 x 256 x 256 | 72.6 | 276.8 | 348.8 | 302.0 | 1.16x |
| square | 512 x 512 x 512 | 77.3 | 269.2 | 411.8 | 405.9 | 1.01x |
| square | 1024 x 1024 x 1024 | 76.6 | 283.7 | 399.6 | 416.2 | 0.96x |
| square | 2048 x 2048 x 2048 | 62.3 | 199.4 | 292.1 | 307.2 | 0.95x |
| MLP fwd | 256 x 1024 x 784 | 56.6 | 174.2 | 242.7 | 251.0 | 0.97x |
| MLP dW | 784 x 1024 x 256 | 59.3 | 203.3 | 290.1 | 269.5 | 1.08x |
| conv im2col | 64 x 3136 x 288 | 42.3 | 139.0 | 172.9 | 195.6 | 0.88x |
| tall-skinny | 4096 x 64 x 4096 | 56.7 | 158.9 | 186.3 | 147.4 | 1.26x |
