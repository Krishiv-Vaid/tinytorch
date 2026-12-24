GPT-2 124M: 124439808 parameters; batch 8, prompt 128 tokens, 64 generated; 4 threads. Median of 5 runs.

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 04523b4, GEMM kernel avx512f 14x32
- Threads available: 4

| weights | weight MiB | prefill tokens/s | time to first token ms | decode tokens/s | ms per token (p95) | KV cache MiB |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 471 | 1788 | 572.8 | 135.0 | 59.9 (74.1) | 108.0 |
| int8 | 118 | 1044 | 980.7 | 125.6 | 64.0 (75.6) | 108.0 |
