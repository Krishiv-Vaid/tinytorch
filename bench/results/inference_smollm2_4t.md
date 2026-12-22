/tmp/claude-0/s/852944304189/scratchpad/models/smol: 134515008 parameters; batch 1, prompt 128 tokens, 64 generated; 4 threads. Median of 5 runs.

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit b784ef4, GEMM kernel avx512f 14x32
- Threads available: 4

| weights | weight MiB | prefill tokens/s | time to first token ms | decode tokens/s | ms per token (p95) | KV cache MiB |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 513 | 744 | 172.1 | 36.5 | 27.1 (31.0) | 8.4 |
| int8 | 129 | 678 | 188.7 | 65.5 | 15.4 (19.5) | 8.4 |
