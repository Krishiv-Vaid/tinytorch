TinyTorch GEMM benchmark (fastest of repeated runs).

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 2d08163, GEMM kernel avx512f 14x32
- Threads available: 4

Active kernel: avx512f 14x32; OpenBLAS core: Cooperlake

float, 4 threads, GFLOP/s (higher is better)

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 22.2 | 67.1 | 81.1 | 130.5 | 0.62x |
| square | 128 x 128 x 128 | 40.7 | 110.2 | 142.3 | 138.3 | 1.03x |
| square | 256 x 256 x 256 | 62.6 | 214.7 | 292.7 | 240.8 | 1.22x |
| square | 512 x 512 x 512 | 45.0 | 128.4 | 240.9 | 263.5 | 0.91x |
| square | 1024 x 1024 x 1024 | 55.4 | 217.3 | 220.3 | 302.1 | 0.73x |
| square | 2048 x 2048 x 2048 | 47.1 | 152.7 | 244.2 | 244.0 | 1.00x |
| MLP fwd | 256 x 1024 x 784 | 46.1 | 164.5 | 223.5 | 222.8 | 1.00x |
| MLP dW | 784 x 1024 x 256 | 48.4 | 179.1 | 264.7 | 235.4 | 1.12x |
| conv im2col | 64 x 3136 x 288 | 42.0 | 144.7 | 185.5 | 188.2 | 0.99x |
| tall-skinny | 4096 x 64 x 4096 | 49.0 | 159.1 | 206.9 | 158.8 | 1.30x |
