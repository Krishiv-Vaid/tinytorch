# Kernel autotuning results

300 generated kernels evaluated; 300 passed verification.

## Micro-kernel throughput (kc = 256, panels in cache, 1 thread)

| ISA | kernels | best kernel | best GFLOP/s | model's top pick (measured) | Spearman, model | Spearman, model v2 (post hoc) | spilling tiles: median / feasible median |
|---|---:|---|---:|---|---:|---:|---:|
| avx2 | 108 | 4x16 u1 p0 | 108.2 | 6x16 u4 p0 (81.3, 75%) | 0.73 | 0.65 | 0.91 |
| avx512 | 192 | 14x32 u1 p0 | 198.1 | 14x32 u4 p0 (160.5, 81%) | 0.46 | 0.39 | 1.16 |

## Search cost: evaluations until a kernel within 2% of the best is found

| ISA | exhaustive | ordered by the model (v2, post hoc) | random (median / 90th pct.) | analytic pruning, then random (space; median / 90th pct.) |
|---|---:|---:|---:|---:|
| avx2 | 108 | 25 (v2: 33) | 32 / 73 | 52; 16 / 36 |
| avx512 | 192 | 53 (v2: 95) | 95 / 173 | 148; 74 / 133 |

## Whole GEMM in TinyTorch's driver (1 thread, GFLOP/s)

Candidates: the 8 fastest micro-kernels and the model's top 3 per ISA. Selection uses only the training shapes (MLP fwd, square 512); the other shapes test generalisation.

**avx2**

| kernel | tile | square 128 | square 1024 | square 2048 | conv im2col | tall-skinny | MLP dW | geo. mean (test) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| selected on training shapes (gen64) | 4x16 | 55.1 | 53.5 | 54.0 | 60.3 | 54.5 | 66.0 | 57.1 |
| fastest micro-kernel (gen64) | 4x16 | 55.1 | 53.5 | 54.0 | 60.3 | 54.5 | 66.0 | 57.1 |
| hand-written (handwritten) | 6x16 | 87.5 | 67.5 | 82.7 | 57.5 | 52.1 | 69.1 | 68.3 |
| best generated kernel per shape (oracle) | | 60.9 | 91.7 | 77.0 | 60.9 | 54.5 | 96.2 | 71.8 |

**avx512**

| kernel | tile | square 128 | square 1024 | square 2048 | conv im2col | tall-skinny | MLP dW | geo. mean (test) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| selected on training shapes (gen226) | 13x32 | 116.5 | 95.9 | 106.0 | 64.5 | 75.8 | 97.4 | 90.9 |
| fastest micro-kernel (gen228) | 14x32 | 119.0 | 97.8 | 130.6 | 66.6 | 77.0 | 103.0 | 96.4 |
| hand-written (handwritten) | 14x32 | 102.4 | 101.1 | 128.5 | 97.1 | 86.8 | 102.7 | 102.4 |
| best generated kernel per shape (oracle) | | 119.0 | 100.7 | 130.6 | 99.3 | 83.9 | 110.9 | 106.3 |

