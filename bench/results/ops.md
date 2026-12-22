Vectorised kernels on 1048576 floats (4 MiB), 1 thread; median time per call.

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit b784ef4, GEMM kernel avx512f 14x32
- Threads available: 1

| kernel | baseline us | avx2_fma us | avx512 us | std:: scalar us | speedup vs std:: |
|---|---:|---:|---:|---:|---:|
| exp | 1494.6 | 593.9 | 406.7 | 4534.3 | 11.1x |
| tanh | 4460.1 | 1847.8 | 1095.8 | 24213.8 | 22.1x |
| sigmoid | 2903.1 | 1219.4 | 760.2 | 2489.4 | 3.3x |
| gelu | 2393.7 | 1792.2 | 582.7 | 18702.1 | 32.1x |
| gelu backward | 4990.6 | 3117.0 | 823.8 | 19195.8 | 23.3x |
| silu | 1835.1 | 725.9 | 631.6 | 4342.6 | 6.9x |
| softmax row (exp+sum) | 2878.5 | 1668.7 | 1296.5 | 3852.2 | 3.0x |
| sum (double acc.) | 316.0 | 274.1 | 241.6 | 724.9 | 3.0x |
