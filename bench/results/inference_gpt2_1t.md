GPT-2 124M: 124439808 parameters; batch 1, prompt 128 tokens, 64 generated; 1 thread. Median of 5 runs.

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 04523b4, GEMM kernel avx512f 14x32
- Threads available: 1

| weights | weight MiB | prefill tokens/s | time to first token ms | decode tokens/s | ms per token (p95) | KV cache MiB |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 471 | 426 | 300.2 | 19.6 | 50.3 (52.9) | 13.5 |
| int8 | 118 | 362 | 353.7 | 28.9 | 34.6 (36.3) | 13.5 |
