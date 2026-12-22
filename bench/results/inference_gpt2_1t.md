/tmp/claude-0/s/852944304189/scratchpad/models/gpt2: 124439808 parameters; batch 1, prompt 128 tokens, 64 generated; 1 thread. Median of 5 runs.

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 516096K)
- OS: Linux 6.18.44-fc-v4990 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.0.0, commit 5190f40, GEMM kernel avx512f 14x32
- Threads available: 1

| weights | weight MiB | prefill tokens/s | time to first token ms | decode tokens/s | ms per token (p95) | KV cache MiB |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 471 | 323 | 396.8 | 17.6 | 62.6 (66.0) | 13.5 |
| int8 | 118 | 212 | 603.1 | 24.0 | 41.4 (44.3) | 13.5 |
