TinyTorch GEMM benchmark (fastest of repeated runs).

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit 5190f40, GEMM kernel avx512f 14x32
- Threads available: 4

Active kernel: avx512f 14x32; OpenBLAS core: SkylakeX

float, 1 thread, GFLOP/s (higher is better)

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 26.3 | 79.0 | 95.1 | 161.5 | 0.59x |
| square | 128 x 128 x 128 | 29.2 | 96.8 | 132.0 | 135.0 | 0.98x |
| square | 256 x 256 x 256 | 30.1 | 109.9 | 161.4 | 148.3 | 1.09x |
| square | 512 x 512 x 512 | 29.2 | 106.4 | 156.8 | 118.3 | 1.33x |
| square | 1024 x 1024 x 1024 | 22.0 | 70.9 | 153.7 | 155.3 | 0.99x |
| square | 2048 x 2048 x 2048 | 17.6 | 39.3 | 65.5 | 77.2 | 0.85x |
| MLP fwd | 256 x 1024 x 784 | 21.6 | 59.6 | 82.5 | 91.7 | 0.90x |
| MLP dW | 784 x 1024 x 256 | 17.8 | 63.2 | 100.6 | 99.5 | 1.01x |
| conv im2col | 64 x 3136 x 288 | 14.5 | 47.3 | 65.0 | 72.3 | 0.90x |
| tall-skinny | 4096 x 64 x 4096 | 16.9 | 39.2 | 54.2 | 63.9 | 0.85x |
