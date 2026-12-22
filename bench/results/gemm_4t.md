TinyTorch GEMM benchmark (fastest of repeated runs).

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit 5190f40, GEMM kernel avx512f 14x32
- Threads available: 4

Active kernel: avx512f 14x32; OpenBLAS core: SkylakeX

float, 4 threads, GFLOP/s (higher is better)

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 26.3 | 78.7 | 96.5 | 160.9 | 0.60x |
| square | 128 x 128 x 128 | 18.4 | 0.5 | 0.5 | 129.3 | 0.14x |
| square | 256 x 256 x 256 | 4.0 | 4.1 | 4.1 | 194.0 | 0.02x |
| square | 512 x 512 x 512 | 11.2 | 11.2 | 11.2 | 219.9 | 0.05x |
| square | 1024 x 1024 x 1024 | 58.7 | 67.0 | 47.3 | 303.7 | 0.22x |
| square | 2048 x 2048 x 2048 | 39.2 | 129.0 | 140.1 | 317.6 | 0.44x |
| MLP fwd | 256 x 1024 x 784 | 81.3 | 229.9 | 341.3 | 377.3 | 0.90x |
| MLP dW | 784 x 1024 x 256 | 80.1 | 279.0 | 411.6 | 390.7 | 1.05x |
| conv im2col | 64 x 3136 x 288 | 65.8 | 241.8 | 300.5 | 331.4 | 0.91x |
| tall-skinny | 4096 x 64 x 4096 | 63.6 | 206.5 | 278.2 | 222.5 | 1.25x |
