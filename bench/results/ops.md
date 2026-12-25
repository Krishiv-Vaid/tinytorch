Vectorised kernels on 1048576 floats (4 MiB), 1 thread; median time per call.

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 2d08163, GEMM kernel avx512f 14x32
- Threads available: 1

| kernel | baseline us | avx2_fma us | avx512 us | std:: scalar us | speedup vs std:: |
|---|---:|---:|---:|---:|---:|
| exp | 1621.4 | 755.1 | 653.7 | 5333.1 | 8.2x |
| tanh | 4124.7 | 1618.2 | 995.1 | 24186.4 | 24.3x |
| sigmoid | 2937.8 | 1265.8 | 744.0 | 6328.8 | 8.5x |
| gelu | 5441.0 | 3695.5 | 1051.9 | 26088.7 | 24.8x |
| gelu backward | 8387.0 | 6408.0 | 1340.2 | 25993.2 | 19.4x |
| silu | 2894.3 | 1249.9 | 747.1 | 6269.7 | 8.4x |
| softmax row (exp+sum) | 3942.2 | 1909.0 | 1415.3 | 8006.2 | 5.7x |
| sum (double acc.) | 480.9 | 282.6 | 272.5 | 965.8 | 3.5x |
