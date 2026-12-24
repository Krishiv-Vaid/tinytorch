Compiled programs against eager execution, 4 threads. Median of 40 interleaved runs (5th-95th percentile).

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 24f3be8, GEMM kernel avx512f 14x32
- Threads available: 4

Memory is what a call needs beyond its inputs: for compiled programs the arena, which they keep, plus the outputs.

| workload | variant | ms | speedup | memory MiB | ops | compile ms |
|---|---|---:|---:|---:|---:|---:|
| 12 elementwise ops, 1M floats | eager | 1.61 (1.50-1.88) | 1.00x | 16.00 | 12 |  |
| 12 elementwise ops, 1M floats | compiled, no fusion | 1.59 (1.47-2.02) | 1.01x | 12.00 | 12 | 27 |
| 12 elementwise ops, 1M floats | compiled | 0.81 (0.75-0.91) | 1.99x | 4.00 | 1 | 22 |
| 12 elementwise ops, 1M floats | compiled, min-peak order | 0.79 (0.73-0.93) | 2.03x | 4.00 | 1 | 22 |
| MLP training step (4 x 256, batch 128) | eager | 1.24 (1.18-1.42) | 1.00x | 2.38 | 49 |  |
| MLP training step (4 x 256, batch 128) | compiled, no fusion | 1.35 (1.29-1.49) | 0.92x | 2.25 | 45 | 9 |
| MLP training step (4 x 256, batch 128) | compiled | 1.08 (1.03-1.16) | 1.15x | 2.25 | 28 | 9 |
| MLP training step (4 x 256, batch 128) | compiled, min-peak order | 1.07 (1.03-1.16) | 1.16x | 2.25 | 28 | 8 |
| transformer block, gradients (B 4, T 128, D 128) | eager | 3.79 (3.23-4.67) | 1.00x | 5.77 | 135 |  |
| transformer block, gradients (B 4, T 128, D 128) | compiled, no fusion | 4.27 (3.70-5.32) | 0.89x | 9.08 | 114 | 23 |
| transformer block, gradients (B 4, T 128, D 128) | compiled | 3.84 (3.31-5.00) | 0.99x | 6.33 | 79 | 19 |
| transformer block, gradients (B 4, T 128, D 128) | compiled, min-peak order | 3.92 (3.31-4.92) | 0.96x | 6.33 | 79 | 19 |
| transformer block, Hessian-vector product | eager | 12.18 (11.81-12.78) | 1.00x | 30.02 | 358 |  |
| transformer block, Hessian-vector product | compiled, no fusion | 9.34 (8.98-10.01) | 1.30x | 19.59 | 264 | 53 |
| transformer block, Hessian-vector product | compiled | 7.99 (7.81-8.41) | 1.52x | 13.85 | 167 | 44 |
| transformer block, Hessian-vector product | compiled, min-peak order | 7.97 (7.86-8.80) | 1.53x | 12.60 | 167 | 46 |
