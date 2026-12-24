# Peak-memory scheduling: results

The hypotheses were fixed before the study ([HYPOTHESES.md](HYPOTHESES.md)). **Four
of the five are refuted; the fifth is met only because its criterion was badly
chosen.** What the data do support is narrower: autograd's order is optimal or close
to it for most first-order graphs that could be solved, and the largest proven waste
is in reverse-over-reverse Hessian-vector products after elementwise fusion, whose
program order needs up to 53% more memory than the optimum.

## Verdicts

| | outcome |
|---|---|
| H1: first-order gradients of sequential models within 5% of optimal | **Refuted.** A better order exists for 3 of 18 graphs: the CNN without fusion (17.7%, proven), and the fused MLPs with 4 and 8 layers (10.7% and 5.7%, proven). The search left 5 more undecided. Every transformer gradient that was solved is within 5%. |
| H2: median gap above 15% for Hessian-vector products | **Met as written, not supported in substance.** The median gap to the certified lower bound is 42.1%, but that is mostly the looseness of the bound: only 19 of 48 graphs were solved. The median is 7.6% among those, and 5.9% against the best order known for all 48. The criterion should not have used the lower bound of unsolved graphs. |
| H3: at least 80% solved within 2 million states | **Refuted.** 74 of 120 (61.7%). |
| H4: safe chains save a factor of 10 in the median | **Refuted by the stated criterion**, with a caveat. The median ratio is at least 8.1. It is a lower bound, because the search without the rule had only a tenth of the budget and 19 of 44 runs exhausted it. 29 of 44 either exhausted it or needed 10 times the states. |
| H5: the model predicts the measured peak within 5% | **Refuted** for the CNN: 5 of 240 programs are off by more, the worst by 10.1%. The median error is below 0.1%. All five are CNN gradients or training steps; temporaries inside the convolution kernels are the likely cause, which was not isolated. |

## Summary

"Best found" is the lowest peak from any method. "Solved" means proven optimal.

| derivative | fused | graphs | solved | gap to best found: median (max) | gap to lower bound: median (max) | greedy vs best found: median (max) | beam 32 vs best found: median (max) |
|---|---|---:|---:|---:|---:|---:|---:|
| forward | no | 12 | 12 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) |
| forward | yes | 12 | 12 | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) |
| grad | no | 12 | 7 | 0.0% (17.7%) | 14.8% (58.3%) | 6.9% (17.7%) | 0.8% (8.2%) |
| grad | yes | 12 | 11 | 1.9% (10.7%) | 1.9% (10.7%) | 0.0% (0.0%) | 0.0% (0.0%) |
| train | no | 12 | 3 | 0.0% (12.6%) | 46.7% (291.1%) | 14.6% (34.2%) | 5.7% (31.0%) |
| train | yes | 12 | 10 | 0.1% (8.2%) | 1.4% (101.5%) | 1.0% (6.9%) | 0.0% (0.3%) |
| hvp-fr | no | 12 | 1 | 17.1% (81.2%) | 159.9% (352.1%) | 15.0% (63.2%) | 0.1% (25.5%) |
| hvp-fr | yes | 12 | 11 | 6.1% (18.4%) | 6.1% (34.4%) | 3.4% (12.8%) | 0.0% (5.3%) |
| hvp-rr | no | 12 | 1 | 1.1% (11.8%) | 174.0% (367.0%) | 10.4% (23.5%) | 7.9% (21.7%) |
| hvp-rr | yes | 12 | 6 | 6.2% (53.1%) | 24.6% (53.1%) | 9.2% (51.9%) | 0.0% (24.0%) |

- **Fusion makes the problem easy.** 50 of 60 fused graphs were solved, against 24 of
  60 without fusion, because it removes the many small elementwise ops whose order
  hardly matters but multiplies the number of states.
- **The unsolved cases have a common shape:** many independent update steps (`train`)
  or tangent streams. The search spends its budget on permutations of equivalent work.
  Exploiting that symmetry is the obvious next step.
- **Cheap heuristics are a poor substitute in general.** Greedy is worse than program
  order on several graphs, by up to 34% above the best for training steps. On fused
  graphs, beam search of width 32 is at the best known order in the median but was
  once 24% off.
- **A lower peak does not always mean a smaller arena.** The arena also depends on
  in-place reuse and fragmentation, which the model ignores, and can end up below
  or above the scheduled peak.

## Exploratory: fusion changes the peak

This was not a hypothesis; it was noticed in the data. Fusing elementwise ops changes
the peak memory of program order in both directions:

| derivative | median change | range |
|---|---:|---:|
| forward | +0.0% | +0.0% to +0.0% |
| grad | -3.8% | -27.6% to +10.7% |
| train | -3.8% | -27.6% to +3.6% |
| hvp-fr | -23.8% | -60.9% to +25.9% |
| hvp-rr | +26.5% | -2.6% to +57.0% |

For reverse over reverse, fusion usually makes program order worse: a fused group
runs at one point, so it needs all its inputs at once and produces all its outputs
at once. A compiler that fuses for speed should reschedule afterwards.

## Method and disclosures

- One process per graph (`study.cpp`), single-threaded kernels, 2 million states,
  a tenth of that for the search without safe chains. Three processes ran at a time on
  the machine used for `bench/results`; run times in the table are therefore only indicative.
- After the hypotheses were committed and before the full run, a few graphs (mlp4, gpt2l,
  unet) were run to test the program. Those results were seen; the hypotheses were
  not changed.
- **A first full run was aborted.** All reverse-over-reverse graphs run until then had failed,
  because two captures of the same function listed the ops in different orders. The
  cause was a real defect in the autograd engine (docs/audit.md, B13). No result table
  of that run was looked at. The data here come from one binary built after the fix
  (commit `09b62d6`).
- The exact search is seeded with a beam of width 8. In several unsolved graphs the
  separate beam of width 32 found a better order than the search returned, so gaps
  are reported against the best order from any method. This was decided after seeing the data.
- Models are small (widths of 16 to 128) and synthetic. Shapes determine the graph and the
  ratios between buffer sizes, so other widths may behave differently.
- The compiler can only reorder ops. It does not recompute or spill.

## Reproduction

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target scheduling_study
JOBS=3 research/scheduling/run.sh build research/scheduling/results.csv    # about half an hour; allow 2 GB per job
python3 research/scheduling/analyze.py research/scheduling/results.csv
```

Related work is listed in [docs/scheduling.md](../../docs/scheduling.md). No algorithmic
novelty is claimed.

## Data

Every graph (KiB; `=` marks a proven optimum, otherwise the lower bound follows `>=`):

| model | derivative | fused | ops | program | greedy | beam 32 | exact search | | states | s | states without the rule | measured, program | measured, exact | arena, exact |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| mlp4 | forward | no | 11 | 64 | 64 | 64 | 64 | = | 0 | 0.0 | 0 | 64 | 64 | 64 |
| mlp4 | forward | yes | 10 | 64 | 64 | 64 | 64 | = | 0 | 0.0 | 0 | 64 | 64 | 64 |
| mlp4 | grad | no | 34 | 290 | 290 | 290 | 290 | = | 636 | 0.0 | 3314 | 290 | 290 | 160 |
| mlp4 | grad | yes | 26 | 321 | 290 | 290 | 290 | = | 121 | 0.0 | 1517 | 321 | 290 | 288 |
| mlp4 | train | no | 66 | 580 | 580 | 580 | 578 | = | 1312335 | 12.0 | 200000+ | 580 | 578 | 256 |
| mlp4 | train | yes | 34 | 580 | 580 | 580 | 578 | = | 2749 | 0.0 | 24408 | 580 | 578 | 288 |
| mlp4 | hvp-fr | no | 120 | 576 | 480 | 480 | 480 | = | 47837 | 0.2 | 200000+ | 576 | 480 | 480 |
| mlp4 | hvp-fr | yes | 83 | 640 | 576 | 576 | 576 | = | 166 | 0.0 | 17910 | 640 | 576 | 576 |
| mlp4 | hvp-rr | no | 106 | 608 | 576 | 544 | 544 | = | 56613 | 0.2 | 200000+ | 608 | 544 | 544 |
| mlp4 | hvp-rr | yes | 69 | 896 | 864 | 672 | 672 | = | 166 | 0.0 | 8680 | 896 | 672 | 672 |
| mlp8 | forward | no | 19 | 64 | 64 | 64 | 64 | = | 0 | 0.0 | 0 | 64 | 64 | 64 |
| mlp8 | forward | yes | 18 | 64 | 64 | 64 | 64 | = | 0 | 0.0 | 0 | 64 | 64 | 64 |
| mlp8 | grad | no | 70 | 548 | 548 | 548 | 548 | = | 105703 | 0.9 | 200000+ | 548 | 548 | 288 |
| mlp8 | grad | yes | 54 | 579 | 548 | 548 | 548 | = | 8769 | 0.0 | 200000+ | 579 | 548 | 544 |
| mlp8 | train | no | 134 | 1096 | 1096 | 1096 | 1096 | >= 322 | 2000000 | 30.7 | 200000+ | 1096 | 1096 | 580 |
| mlp8 | train | yes | 70 | 1096 | 1096 | 1096 | 1096 | >= 673 | 2000000 | 30.7 | 200000+ | 1096 | 1096 | 580 |
| mlp8 | hvp-fr | no | 256 | 960 | 864 | 1024 | 864 | >= 544 | 2000000 | 21.4 | 200000+ | 960 | 864 | 896 |
| mlp8 | hvp-fr | yes | 175 | 1152 | 1088 | 1088 | 1088 | = | 206 | 0.0 | 200000+ | 1152 | 1088 | 1088 |
| mlp8 | hvp-rr | no | 230 | 1248 | 1216 | 1152 | 1184 | >= 544 | 2000000 | 33.4 | 200000+ | 1248 | 1184 | 1216 |
| mlp8 | hvp-rr | yes | 149 | 1920 | 1888 | 1312 | 1312 | = | 206 | 0.0 | 200000+ | 1920 | 1312 | 1312 |
| mlp16 | forward | no | 35 | 64 | 64 | 64 | 64 | = | 0 | 0.0 | 0 | 64 | 64 | 64 |
| mlp16 | forward | yes | 34 | 64 | 64 | 64 | 64 | = | 0 | 0.0 | 0 | 64 | 64 | 64 |
| mlp16 | grad | no | 142 | 1064 | 1064 | 1064 | 1064 | >= 672 | 2000000 | 22.3 | 200000+ | 1064 | 1064 | 544 |
| mlp16 | grad | yes | 110 | 1095 | 1064 | 1064 | 1064 | >= 1056 | 2000000 | 92.6 | 200000+ | 1095 | 1064 | 1056 |
| mlp16 | train | no | 270 | 2128 | 2128 | 2128 | 2128 | >= 544 | 2000000 | 113.4 | 200000+ | 2128 | 2128 | 1096 |
| mlp16 | train | yes | 142 | 2128 | 2128 | 2128 | 2128 | >= 1056 | 2000000 | 130.6 | 200000+ | 2128 | 2128 | 1096 |
| mlp16 | hvp-fr | no | 528 | 1728 | 1632 | 2048 | 1632 | >= 1056 | 2000000 | 52.1 | 200000+ | 1728 | 1632 | 1664 |
| mlp16 | hvp-fr | yes | 359 | 2176 | 2112 | 2112 | 2112 | = | 286 | 0.0 | 200000+ | 2176 | 2112 | 2112 |
| mlp16 | hvp-rr | no | 478 | 2528 | 2496 | 2400 | 2496 | >= 1056 | 2000000 | 80.1 | 200000+ | 2528 | 2496 | 2496 |
| mlp16 | hvp-rr | yes | 309 | 3968 | 3936 | 2592 | 2592 | = | 286 | 0.0 | 200000+ | 3968 | 2592 | 2592 |
| cnn | forward | no | 19 | 1024 | 1024 | 1024 | 1024 | = | 0 | 0.0 | 0 | 1024 | 1024 | 1024 |
| cnn | forward | yes | 19 | 1024 | 1024 | 1024 | 1024 | = | 0 | 0.0 | 0 | 1024 | 1024 | 1024 |
| cnn | grad | no | 158 | 4368 | 4368 | 3984 | 3712 | = | 22549 | 0.2 | 200000+ | 4580 | 3712 | 3712 |
| cnn | grad | yes | 55 | 3162 | 3162 | 3162 | 3162 | = | 27 | 0.0 | 128 | 3396 | 3394 | 3042 |
| cnn | train | no | 186 | 4368 | 4652 | 4268 | 4268 | >= 3656 | 2000000 | 36.1 | 200000+ | 4580 | 4698 | 3723 |
| cnn | train | yes | 62 | 3162 | 3381 | 3162 | 3162 | = | 60 | 0.0 | 298 | 3396 | 3394 | 3058 |
| cnn | hvp-fr | no | 422 | 18818 | 17170 | 17669 | 17170 | >= 4162 | 2000000 | 53.8 | 200000+ | 18820 | 17284 | 17408 |
| cnn | hvp-fr | yes | 156 | 7365 | 7365 | 6853 | 6531 | = | 35 | 0.0 | 268 | 7366 | 6531 | 6144 |
| cnn | hvp-rr | no | 407 | 20035 | 22158 | 22149 | 20035 | >= 4290 | 2000000 | 55.7 | 200000+ | 20035 | 20035 | 20035 |
| cnn | hvp-rr | yes | 142 | 19523 | 20101 | 19342 | 18252 | = | 42351 | 0.6 | 200000+ | 19523 | 18259 | 17740 |
| resnet | forward | no | 22 | 384 | 384 | 384 | 384 | = | 0 | 0.0 | 0 | 384 | 384 | 384 |
| resnet | forward | yes | 22 | 384 | 384 | 384 | 384 | = | 0 | 0.0 | 0 | 384 | 384 | 384 |
| resnet | grad | no | 81 | 2058 | 2058 | 1920 | 1920 | = | 39 | 0.0 | 5160 | 2066 | 1920 | 1920 |
| resnet | grad | yes | 54 | 1920 | 1920 | 1920 | 1920 | = | 0 | 0.0 | 0 | 1938 | 1938 | 1920 |
| resnet | train | no | 121 | 2058 | 2132 | 1976 | 1920 | = | 40971 | 0.2 | 200000+ | 2066 | 1920 | 1920 |
| resnet | train | yes | 64 | 1920 | 1920 | 1920 | 1920 | = | 0 | 0.0 | 0 | 1938 | 1938 | 1920 |
| resnet | hvp-fr | no | 277 | 6283 | 6272 | 3842 | 3970 | >= 2562 | 2000000 | 27.6 | 200000+ | 6290 | 3971 | 4152 |
| resnet | hvp-fr | yes | 173 | 4226 | 4226 | 3970 | 3970 | = | 41 | 0.0 | 314 | 4227 | 3970 | 3714 |
| resnet | hvp-rr | no | 241 | 6146 | 6018 | 6530 | 6018 | >= 2688 | 2000000 | 26.0 | 200000+ | 6146 | 6019 | 6018 |
| resnet | hvp-rr | yes | 138 | 7179 | 8203 | 7938 | 6402 | = | 948193 | 19.8 | 200000+ | 7186 | 6402 | 6146 |
| unet | forward | no | 25 | 256 | 256 | 256 | 256 | = | 0 | 0.0 | 0 | 256 | 256 | 288 |
| unet | forward | yes | 24 | 256 | 256 | 256 | 256 | = | 0 | 0.0 | 0 | 256 | 256 | 288 |
| unet | grad | no | 96 | 1161 | 1161 | 1032 | 1032 | = | 28 | 0.0 | 65463 | 1162 | 1032 | 1032 |
| unet | grad | yes | 64 | 969 | 905 | 905 | 905 | = | 19 | 0.0 | 25 | 970 | 906 | 840 |
| unet | train | no | 132 | 1161 | 1219 | 1119 | 1032 | = | 23266 | 0.2 | 200000+ | 1162 | 1032 | 1032 |
| unet | train | yes | 73 | 969 | 906 | 905 | 905 | = | 21 | 0.0 | 27 | 970 | 906 | 841 |
| unet | hvp-fr | no | 301 | 3856 | 2889 | 2128 | 2888 | >= 1160 | 2000000 | 37.6 | 200000+ | 3856 | 2888 | 3192 |
| unet | hvp-fr | yes | 193 | 2320 | 2320 | 2128 | 2128 | = | 0 | 0.0 | 0 | 2320 | 2128 | 1749 |
| unet | hvp-rr | no | 278 | 3832 | 4416 | 4352 | 3832 | >= 1096 | 2000000 | 40.2 | 200000+ | 3832 | 3832 | 3832 |
| unet | hvp-rr | yes | 169 | 4056 | 4416 | 4224 | 3768 | = | 351682 | 6.6 | 200000+ | 4056 | 3768 | 3576 |
| inception | forward | no | 30 | 256 | 256 | 256 | 256 | = | 0 | 0.0 | 0 | 256 | 256 | 288 |
| inception | forward | yes | 30 | 256 | 256 | 256 | 256 | = | 0 | 0.0 | 0 | 256 | 256 | 288 |
| inception | grad | no | 123 | 1345 | 1217 | 1184 | 1184 | = | 2082 | 0.0 | 200000+ | 1346 | 1184 | 1248 |
| inception | grad | yes | 75 | 1281 | 1184 | 1184 | 1184 | = | 0 | 0.0 | 0 | 1282 | 1184 | 1184 |
| inception | train | no | 183 | 1345 | 1240 | 1195 | 1201 | >= 800 | 2000000 | 35.5 | 200000+ | 1346 | 1206 | 1265 |
| inception | train | yes | 90 | 1281 | 1184 | 1184 | 1184 | = | 0 | 0.0 | 0 | 1282 | 1184 | 1184 |
| inception | hvp-fr | no | 414 | 3905 | 3008 | 2401 | 2944 | >= 1184 | 2000000 | 45.4 | 200000+ | 3905 | 2944 | 3072 |
| inception | hvp-fr | yes | 247 | 2881 | 2433 | 2561 | 2433 | >= 2144 | 2000000 | 38.1 | 200000+ | 2882 | 2434 | 2336 |
| inception | hvp-rr | no | 366 | 3654 | 4512 | 4448 | 3654 | >= 1312 | 2000000 | 39.0 | 200000+ | 3656 | 3656 | 3655 |
| inception | hvp-rr | yes | 196 | 4896 | 5024 | 4640 | 4896 | >= 3552 | 2000000 | 31.6 | 200000+ | 4896 | 4896 | 4839 |
| gpt2l | forward | no | 97 | 288 | 288 | 288 | 288 | = | 0 | 0.0 | 0 | 288 | 288 | 288 |
| gpt2l | forward | yes | 79 | 288 | 288 | 288 | 288 | = | 0 | 0.0 | 0 | 288 | 288 | 288 |
| gpt2l | grad | no | 322 | 1882 | 2012 | 1916 | 1882 | >= 1596 | 2000000 | 28.1 | 200000+ | 1898 | 1898 | 1818 |
| gpt2l | grad | yes | 217 | 1662 | 1630 | 1630 | 1630 | = | 44 | 0.0 | 294 | 1678 | 1646 | 1535 |
| gpt2l | train | no | 398 | 1882 | 2414 | 2286 | 1882 | >= 1162 | 2000000 | 55.6 | 200000+ | 1898 | 1898 | 1882 |
| gpt2l | train | yes | 235 | 1662 | 1695 | 1630 | 1630 | = | 50 | 0.0 | 344 | 1678 | 1646 | 1535 |
| gpt2l | hvp-fr | no | 874 | 4962 | 5060 | 4182 | 4244 | >= 1808 | 2000000 | 64.9 | 200000+ | 4978 | 4339 | 4374 |
| gpt2l | hvp-fr | yes | 533 | 3738 | 3738 | 3513 | 3513 | = | 69 | 0.0 | 776 | 3832 | 3576 | 3258 |
| gpt2l | hvp-rr | no | 942 | 5587 | 5812 | 5274 | 5562 | >= 1900 | 2000000 | 74.7 | 200000+ | 5777 | 5720 | 5562 |
| gpt2l | hvp-rr | yes | 607 | 6746 | 6746 | 6490 | 6490 | >= 5529 | 2000000 | 57.8 | 200000+ | 6889 | 6632 | 6410 |
| gpt4l | forward | no | 189 | 288 | 288 | 288 | 288 | = | 0 | 0.0 | 0 | 288 | 288 | 288 |
| gpt4l | forward | yes | 153 | 288 | 288 | 288 | 288 | = | 0 | 0.0 | 0 | 288 | 288 | 288 |
| gpt4l | grad | no | 630 | 3172 | 3432 | 3432 | 3172 | >= 2068 | 2000000 | 62.9 | 200000+ | 3188 | 3188 | 3108 |
| gpt4l | grad | yes | 419 | 3084 | 3052 | 3052 | 3052 | = | 84 | 0.0 | 476 | 3100 | 3068 | 2957 |
| gpt4l | train | no | 778 | 3172 | 4220 | 4156 | 3172 | >= 2068 | 2000000 | 68.4 | 200000+ | 3188 | 3188 | 3172 |
| gpt4l | train | yes | 455 | 3084 | 3117 | 3052 | 3052 | = | 90 | 0.0 | 526 | 3100 | 3068 | 2957 |
| gpt4l | hvp-fr | no | 1720 | 9460 | 9432 | 11660 | 9432 | >= 3360 | 2000000 | 76.2 | 200000+ | 9476 | 9447 | 9495 |
| gpt4l | hvp-fr | yes | 1037 | 6578 | 6578 | 6353 | 6353 | = | 129 | 0.0 | 1280 | 6672 | 6416 | 6098 |
| gpt4l | hvp-rr | no | 1858 | 10149 | 11530 | 12014 | 10149 | >= 3320 | 2000000 | 75.8 | 200000+ | 10339 | 10339 | 10165 |
| gpt4l | hvp-rr | yes | 1189 | 13106 | 13106 | 12722 | 12850 | >= 10737 | 2000000 | 71.6 | 200000+ | 13249 | 12992 | 12770 |
| gpt2l-ref | forward | no | 109 | 320 | 320 | 320 | 320 | = | 9 | 0.0 | 97 | 320 | 320 | 320 |
| gpt2l-ref | forward | yes | 89 | 320 | 320 | 320 | 320 | = | 9 | 0.0 | 93 | 320 | 320 | 320 |
| gpt2l-ref | grad | no | 364 | 2066 | 2196 | 2100 | 2066 | >= 1780 | 2000000 | 27.0 | 200000+ | 2082 | 2082 | 2002 |
| gpt2l-ref | grad | yes | 251 | 1846 | 1814 | 1814 | 1814 | = | 46 | 0.0 | 10102 | 1862 | 1830 | 1719 |
| gpt2l-ref | train | no | 440 | 2066 | 2598 | 2470 | 2066 | >= 1346 | 2000000 | 46.6 | 200000+ | 2082 | 2082 | 2066 |
| gpt2l-ref | train | yes | 269 | 1846 | 1879 | 1814 | 1814 | = | 52 | 0.0 | 13302 | 1862 | 1830 | 1782 |
| gpt2l-ref | hvp-fr | no | 996 | 5334 | 5560 | 4554 | 4522 | >= 1732 | 2000000 | 51.5 | 200000+ | 5350 | 4617 | 4779 |
| gpt2l-ref | hvp-fr | yes | 619 | 4110 | 4110 | 3885 | 3885 | = | 76 | 0.0 | 862 | 4204 | 3948 | 3630 |
| gpt2l-ref | hvp-rr | no | 1020 | 6573 | 7200 | 6434 | 6194 | >= 2084 | 2000000 | 76.1 | 200000+ | 6667 | 6288 | 6194 |
| gpt2l-ref | hvp-rr | yes | 651 | 7890 | 7874 | 7682 | 7714 | >= 6576 | 2000000 | 90.8 | 200000+ | 7985 | 7809 | 7364 |
| llama2l | forward | no | 93 | 416 | 416 | 416 | 416 | = | 0 | 0.0 | 0 | 416 | 416 | 416 |
| llama2l | forward | yes | 76 | 416 | 416 | 416 | 416 | = | 0 | 0.0 | 0 | 416 | 416 | 320 |
| llama2l | grad | no | 285 | 2074 | 2204 | 2108 | 1978 | = | 572045 | 7.9 | 200000+ | 2090 | 1994 | 1914 |
| llama2l | grad | yes | 205 | 2078 | 2078 | 2078 | 2078 | = | 48 | 0.0 | 318 | 2094 | 2094 | 2014 |
| llama2l | train | no | 361 | 2074 | 2734 | 2542 | 2074 | >= 1482 | 2000000 | 79.1 | 200000+ | 2090 | 2090 | 2074 |
| llama2l | train | yes | 223 | 2078 | 2142 | 2078 | 2078 | = | 50 | 0.0 | 336 | 2094 | 2094 | 2078 |
| llama2l | hvp-fr | no | 817 | 5090 | 5156 | 4630 | 4758 | >= 2288 | 2000000 | 92.7 | 200000+ | 5106 | 4852 | 4758 |
| llama2l | hvp-fr | yes | 529 | 4184 | 4120 | 3992 | 3992 | = | 363 | 0.0 | 200000+ | 4216 | 4088 | 3962 |
| llama2l | hvp-rr | no | 869 | 5811 | 6132 | 6232 | 5811 | >= 2156 | 2000000 | 113.5 | 200000+ | 6001 | 6001 | 5827 |
| llama2l | hvp-rr | yes | 589 | 7194 | 7194 | 6906 | 6938 | >= 5657 | 2000000 | 92.6 | 200000+ | 7337 | 7080 | 6858 |
| llama4l | forward | no | 181 | 416 | 416 | 416 | 416 | = | 0 | 0.0 | 0 | 416 | 416 | 416 |
| llama4l | forward | yes | 146 | 416 | 416 | 416 | 416 | = | 0 | 0.0 | 0 | 416 | 416 | 320 |
| llama4l | grad | no | 557 | 3812 | 4072 | 3976 | 3812 | >= 2836 | 2000000 | 80.8 | 200000+ | 3828 | 3828 | 3684 |
| llama4l | grad | yes | 397 | 3948 | 3948 | 3948 | 3948 | = | 90 | 0.0 | 572 | 3964 | 3964 | 3884 |
| llama4l | train | no | 705 | 3812 | 5114 | 4986 | 3812 | >= 2836 | 2000000 | 60.3 | 200000+ | 3828 | 3828 | 3812 |
| llama4l | train | yes | 433 | 3948 | 4012 | 3948 | 3948 | = | 92 | 0.0 | 590 | 3964 | 3964 | 3948 |
| llama4l | hvp-fr | no | 1603 | 9716 | 9912 | 8362 | 9716 | >= 4288 | 2000000 | 61.1 | 200000+ | 9732 | 9732 | 9716 |
| llama4l | hvp-fr | yes | 1027 | 7920 | 7856 | 7728 | 7728 | = | 641 | 0.0 | 200000+ | 7952 | 7824 | 7698 |
| llama4l | hvp-rr | no | 1709 | 10501 | 11914 | 11984 | 10501 | >= 4024 | 2000000 | 68.7 | 200000+ | 10691 | 10691 | 10517 |
| llama4l | hvp-rr | yes | 1151 | 14002 | 14002 | 13618 | 13746 | >= 10993 | 2000000 | 69.5 | 200000+ | 14145 | 13888 | 13666 |
