Vectorised kernels on 1048576 floats (4 MiB), 1 thread; median time per call.

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit 5190f40, GEMM kernel avx512f 14x32
- Threads available: 1

| kernel | baseline us | avx2_fma us | avx512 us | std:: scalar us | speedup vs std:: |
|---|---:|---:|---:|---:|---:|
| exp | 6218.1 | 938.7 | 568.1 | 3491.5 | 6.1x |
| tanh | 6249.4 | 4725.6 | 890.8 | 17910.2 | 20.1x |
| sigmoid | 5539.6 | 1056.1 | 796.4 | 6350.9 | 8.0x |
| gelu | 11504.5 | 2808.2 | 823.4 | 24709.1 | 30.0x |
| gelu backward | 12625.1 | 3412.8 | 988.8 | 25188.5 | 25.5x |
| silu | 8469.6 | 1187.5 | 627.7 | 4395.2 | 7.0x |
| softmax row (exp+sum) | 5942.2 | 1242.6 | 959.8 | 5756.9 | 6.0x |
| sum (double acc.) | 257.1 | 174.7 | 176.0 | 574.7 | 3.3x |
