Data-parallel training on one machine, global batch 32 x 64 tokens, transformer with 4 layers of width 192. Median of 100 steps (5th-95th percentile), rank 0.

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 5b4ce88, GEMM kernel avx512f 14x32
- Threads available: 4

| processes x threads | step ms | speedup | of it all_reduce and waiting ms |
|---|---:|---:|---:|
| 1 x 1 | 318.0 (299.2-336.4) | 1.00x | 0.0 |
| 1 x 4 | 109.6 (106.6-134.4) | 2.90x | 0.0 |
| 2 x 2 | 107.7 (100.4-135.4) | 2.95x | 6.2 |
| 4 x 1 | 105.1 (97.6-137.6) | 3.03x | 12.4 |

| all_reduce, 4 processes | ms | MB/s of input per rank |
|---|---:|---:|
| 1 KiB | 0.116 | 9 |
| 64 KiB | 0.142 | 462 |
| 4096 KiB | 2.475 | 1695 |
| 32768 KiB | 23.961 | 1400 |
