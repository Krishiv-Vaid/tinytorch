GPT-2 124M: 12 requests, prompts of 128 shared + 4 to 32 own tokens, 8 to 40 new tokens (228 in all), greedy; 4 threads, 5 runs.

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (4 logical CPUs; per-core L1 48K, L2 2048K, L3 266240K)
- OS: Linux 6.18.44-fc-v5705 x86_64
- Compiler: 13.3.0, flags: -O3 -DNDEBUG (Release)
- TinyTorch 1.2.0, commit 24f3be8, GEMM kernel avx512f 14x32
- Threads available: 4

| strategy | total s, median (min-max) | new tokens/s | speedup | outputs identical to one at a time |
|---|---:|---:|---:|---:|
| one at a time | 4.48 (4.36-4.51) | 50.9 | 1.00x | 12/12 |
| static batch (padded, waits for the longest) | 2.41 (2.34-2.48) | 94.6 | 1.86x | 12/12 |
| engine | 2.92 (2.88-2.96) | 78.0 | 1.53x | 12/12 |
| engine + prefix cache | 1.64 (1.60-1.75) | 138.9 | 2.73x | 12/12 |

Rows through the model: 1956 without, 548 with the prefix cache (1408 positions reused). Peak pages: 100 and 31 of 16 positions.

Speculative decoding, float32 target, int8 copy as draft, 48 new tokens, greedy:

| proposals per step | tokens/s, median | target calls | accepted | same output |
|---|---:|---:|---:|---|
| none | 62.3 | 48 | | |
| 2 | 61.7 | 16 | 32/32 | yes |
| 4 | 51.4 | 10 | 38/38 | yes |
| 8 | 60.1 | 6 | 42/42 | yes |
