TinyTorch GEMM benchmark (fastest of repeated runs).

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit b784ef4, GEMM kernel avx512f 14x32
- Threads available: 4

Active kernel: avx512f 14x32; OpenBLAS core: SkylakeX

float, 1 thread, GFLOP/s (higher is better)

| shape | M x N x K | generic 4x8 | avx2-fma 6x16 | avx512f 14x32 | OpenBLAS | best TinyTorch / OpenBLAS |
|---|---|---:|---:|---:|---:|---:|
| square | 64 x 64 x 64 | 26.3 | 78.2 | 96.2 | 161.9 | 0.59x |
| square | 128 x 128 x 128 | 29.2 | 99.4 | 134.4 | 134.8 | 1.00x |
| square | 256 x 256 x 256 | 30.2 | 110.1 | 163.4 | 132.4 | 1.23x |
| square | 512 x 512 x 512 | 16.0 | 68.9 | 100.3 | 100.0 | 1.00x |
| square | 1024 x 1024 x 1024 | 15.3 | 63.2 | 137.6 | 100.0 | 1.38x |
| square | 2048 x 2048 x 2048 | 19.5 | 66.2 | 137.5 | 147.1 | 0.93x |
| MLP fwd | 256 x 1024 x 784 | 28.5 | 91.3 | 136.4 | 92.6 | 1.47x |
| MLP dW | 784 x 1024 x 256 | 17.3 | 67.9 | 169.5 | 157.4 | 1.08x |
| conv im2col | 64 x 3136 x 288 | 27.4 | 78.4 | 109.5 | 112.2 | 0.98x |
| tall-skinny | 4096 x 64 x 4096 | 24.3 | 77.7 | 98.6 | 104.6 | 0.94x |
