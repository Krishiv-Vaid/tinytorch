# Generated GEMM micro-kernels: analytical pruning versus empirical search

## Question

TinyTorch's GEMM uses two hand-written micro-kernels (AVX2 6x16, AVX-512 14x32).
Can a generator that enumerates register tiles, unroll factors and prefetch
distances, prunes them with a simple analytical model, and measures what is left
(a) find kernels at least as fast as the hand-written ones, and (b) find them with
far fewer measurements than exhaustive or random search?

## Related work (what is not new here)

- **ATLAS** (Whaley and Dongarra, 1998; Whaley, Petitet and Dongarra, 2001) generated
  BLAS kernels and chose parameters by empirical search on the target machine.
- **BLIS** (Van Zee and van de Geijn, 2015) reduced the problem to one
  hand-written micro-kernel per architecture. Low, Igual, Smith and Quintana-Ortí
  (2016, "Analytical modeling is enough for high-performance BLIS", ACM TOMS)
  derive register tile and cache block sizes from latency, throughput and cache
  parameters, without search. The register and latency constraints used below are theirs.
- **TVM** (Chen et al., 2018) and **Ansor** (Zheng et al., 2020) search
  schedule spaces for tensor programs and guide the search with learned cost models.
- **Triton** (Tillet, Kung and Cox, 2019) autotunes block sizes over a list of
  configurations given by the programmer.
- **CUTLASS** (NVIDIA) templates GPU GEMM by tile shape at compile time and leaves
  selection to profiling.
- **OpenTuner** (Ansel et al., 2014) provides general ensemble search for program autotuning.

Generating micro-kernels, pruning by register pressure and measuring what is left
are all established techniques. This study only reports how well a deliberately
simple cost model ranks kernels on one modern x86 core, how much measurement it
saves, and whether the hand-written kernels were good choices. It claims no
algorithmic novelty.

## Method

**Space** (`gen.py`). For AVX2 (8 lanes, 16 registers) and AVX-512 (16 lanes, 32
registers): tile heights MR in 1..16, 18, 20, 24, 28, 30; tile widths of 1 to 4
vectors; k-loop unroll 1 or 4; B-panel prefetch none or 512 bytes ahead. Tiles
that need more registers than the ISA has are excluded, except a few within six
registers of the limit, which are kept as controls for the model. That gives 300 kernels.
Every kernel is written out as straight-line intrinsics, with no loops over rows
or vectors left for the compiler.

**Cost model.** Per k step, a tile with A = MR x NV accumulators needs A FMAs
(2 ports), MR + NV loads (2 ports, broadcasts from memory), and at least the FMA
latency (4 cycles), because each accumulator is a dependency chain:

    cycles/step = max(A / 2, (MR + NV) / 2, 4) + 2 * spilled registers + 1 / unroll

Predicted efficiency is (A / 2) / cycles, discounted by the cost of loading and
storing the C tile once per kc = 256 steps. The model has no free parameters
fitted to measurements.

**Measurements** (`harness.cpp`). Each kernel is first checked against a double
precision reference for kc in {1, 3, 4, 5, 257} (every unroll remainder) with
alpha = 1.5 and beta = 0.5. Then:

1. *Micro-kernel throughput*: kc = 256, both packed panels in cache, median of
   7 timings of 64 calls each.
2. *Whole products*: the 8 fastest micro-kernels per ISA and the model's top 3 run
   inside TinyTorch's real GEMM driver (through a research hook in
   `src/gemm_kernels.h`), with the hand-written kernels' blocking rule, on 8
   shapes. Kernels are selected on 2 "training" shapes and judged on the other 6.

All runs use one thread. `run.sh` reproduces everything; `analyze.py` writes `results/summary.md`.

## Results

See [results/summary.md](results/summary.md) for the generated tables and
`results/*.csv` for raw data. The discussion below refers to those numbers.

Two complete runs were made (the second with interleaved whole-product
timings, after the first showed drift). Both are summarised here; `results/` holds the second.

**Correctness.** All 300 generated kernels matched the double-precision
reference to within 1e-6 of the natural rounding scale, in both runs.

**Whole products: the hand-written kernels were not beaten.** In the interleaved
run (geometric mean over the 6 test shapes, GFLOP/s, one thread):

| ISA | hand-written | selected on training shapes | fastest micro-kernel | best generated kernel per shape (oracle) |
|---|---:|---:|---:|---:|
| AVX-512 | 102.4 (14x32) | 90.9 (13x32) | 96.4 (14x32) | 106.3 |
| AVX2 | 68.3 (6x16) | 57.1 (4x16) | 57.1 (4x16) | 71.8 |

Even a perfect per-shape choice among the generated kernels would gain only
4 to 5% over the hand-written tile, about the noise level. The hand-written
14x32 and 6x16 tiles are the ones the analytical rules of Low et al. (2016) give.
This study confirms that conclusion; it does not improve on it.

**Micro-kernel speed is a poor proxy.** Choosing the kernel with the highest
micro-kernel throughput gave whole-product speed 6% (AVX-512) and 16% (AVX2) below
the hand-written kernels. With kc = 256 the micro benchmark keeps both panels in
L1 and ignores packing cost and edge tiles, which differ by tile shape.

**The cost model ranks kernels only moderately, and unreliably on AVX-512.**
Spearman correlation between predicted and measured micro-kernel throughput
(feasible tiles): AVX2 0.70 and 0.73 in the two runs; AVX-512 0.04 and 0.46. The
fastest AVX-512 micro-kernel also changed between identical runs (24x16 at 178
GFLOP/s, then 14x32 at 198), so on this shared VM single-kernel timings of tens of
milliseconds do not support fine rankings. A post-hoc revision of the model
(3 load ports, an L1 footprint penalty) did *not* improve the correlation
(0.65 and 0.39), so the gap is not explained by those two effects. It is reported as
a negative result.

**Search cost.** Evaluations needed before a kernel within 2% of the best
micro-kernel is found (second run; random search simulated from the
exhaustive data, 5,000 orders):

| ISA | exhaustive | in model order | random, median (90th pct.) | pruned by register/latency rules, then random |
|---|---:|---:|---:|---:|
| AVX2 | 108 | 25 | 32 (73) | 16 (36) of 52 |
| AVX-512 | 192 | 53 | 95 (173) | 74 (133) of 148 |

The two hard constraints (enough registers, at least 8 independent accumulators
to cover FMA latency) are the useful part of the model: they halve the space
without removing the best kernel. The continuous score adds little beyond
that, and on AVX-512 ordering by it is only about as good as random search over
the pruned space. Tiles that spill a few registers ran at 0.75 to 1.16 of the
median feasible tile: on this core, a little spilling to L1 costs much less than
the model's two memory operations per spilled register.

**Conclusion.** For a single-precision GEMM micro-kernel on this core, analytical
register-tile rules already find a kernel within noise of anything the
generate-and-measure search found. Where search could plausibly pay off is in
per-shape selection (the oracle column) and in the dimensions not explored here
(cache blocking per shape, edge-tile kernels, packing). Those would need a quieter
machine or many more repetitions to measure gains of a few percent.

## Limitations

- One machine (a 4-vCPU cloud VM, Sapphire Rapids class). "Generalisation to other
  hardware" was not tested: the AVX2 half of the study is the same core with
  narrower vectors, not a different microarchitecture. Cloud VMs share cores, so
  timings carry noise of several percent; differences below about 5% are not significant.
- Only the register-tile level is searched. Cache blocking follows a fixed
  rule, and threading is not studied.
- The cost model knows nothing about the front end, instruction scheduling or
  memory-operand micro-fusion; its port counts are those of Intel cores since Skylake.
- Random search is simulated from the exhaustive measurements (5,000 random
  orders), not re-run.
