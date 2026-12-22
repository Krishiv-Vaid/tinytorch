#!/usr/bin/env python3
"""Summarises results/micro.csv and results/gemm.csv as Markdown (stdout)."""
import csv
import math
import random
import statistics
import sys
from collections import defaultdict

out = sys.argv[1]
micro = list(csv.DictReader(open(f"{out}/micro.csv")))
gemm = list(csv.DictReader(open(f"{out}/gemm.csv")))
for r in micro:
    for k in ("mr", "nr", "unroll", "prefetch", "registers", "feasible", "verified"):
        r[k] = int(r[k])
    r["model"], r["model_v2"], r["gflops"] = float(r["model"]), float(r["model_v2"]), float(r["gflops"])


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):  # average ranks for ties
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def name(r):
    return f'{r["mr"]}x{r["nr"]} u{r["unroll"]} p{r["prefetch"]}'


print("# Kernel autotuning results\n")
print(f"{len(micro)} generated kernels evaluated; {sum(r['verified'] for r in micro)} passed verification.\n")
print("## Micro-kernel throughput (kc = 256, panels in cache, 1 thread)\n")
print("| ISA | kernels | best kernel | best GFLOP/s | model's top pick (measured) | Spearman, model | Spearman, model v2 (post hoc) | spilling tiles: median / feasible median |")
print("|---|---:|---|---:|---|---:|---:|---:|")
search = {}
for isa in ("avx2", "avx512"):
    rs = [r for r in micro if r["isa"] == isa and r["verified"]]
    if not rs:
        continue
    best = max(rs, key=lambda r: r["gflops"])
    top = max(rs, key=lambda r: r["model"])
    feas = [r for r in rs if r["feasible"]]
    sp = spearman([r["model"] for r in feas], [r["gflops"] for r in feas])
    sp2 = spearman([r["model_v2"] for r in feas], [r["gflops"] for r in feas])
    spill = [r["gflops"] for r in rs if not r["feasible"]]
    ratio = statistics.median(spill) / statistics.median(r["gflops"] for r in feas) if spill else float("nan")
    print(f"| {isa} | {len(rs)} | {name(best)} | {best['gflops']:.1f} | {name(top)} ({top['gflops']:.1f}, {top['gflops'] / best['gflops']:.0%}) | {sp:.2f} | {sp2:.2f} | {ratio:.2f} |")

    # Evaluations until a kernel within 2% of the best is found.
    target = 0.98 * best["gflops"]
    by_model = sorted(rs, key=lambda r: -r["model"])
    model_evals = next(i + 1 for i, r in enumerate(by_model) if r["gflops"] >= target)
    model2_evals = next(i + 1 for i, r in enumerate(sorted(rs, key=lambda r: -r["model_v2"])) if r["gflops"] >= target)
    pruned = [r for r in rs if r["feasible"] and r["mr"] * r["nr"] // (16 if isa == "avx512" else 8) >= 8]
    rng = random.Random(0)
    rand = []
    for _ in range(5000):
        order = rs[:]
        rng.shuffle(order)
        rand.append(next(i + 1 for i, r in enumerate(order) if r["gflops"] >= target))
    rand_pruned = []
    for _ in range(5000):
        order = pruned[:]
        rng.shuffle(order)
        hit = next((i + 1 for i, r in enumerate(order) if r["gflops"] >= target), None)
        rand_pruned.append(hit if hit else len(pruned) + 1)
    search[isa] = (len(rs), f"{model_evals} (v2: {model2_evals})", statistics.median(rand), sorted(rand)[int(0.9 * len(rand))], len(pruned),
                   statistics.median(rand_pruned), sorted(rand_pruned)[int(0.9 * len(rand_pruned))],
                   any(r["gflops"] >= target for r in pruned))

print("\n## Search cost: evaluations until a kernel within 2% of the best is found\n")
print("| ISA | exhaustive | ordered by the model (v2, post hoc) | random (median / 90th pct.) | analytic pruning, then random (space; median / 90th pct.) |")
print("|---|---:|---:|---:|---:|")
for isa, (n, m, rmed, r90, npr, pmed, p90, ok) in search.items():
    note = "" if ok else " (best excluded by pruning)"
    print(f"| {isa} | {n} | {m} | {rmed:.0f} / {r90:.0f} | {npr}; {pmed:.0f} / {p90:.0f}{note} |")

# Whole products.
table = defaultdict(dict)
meta = {}
for r in gemm:
    table[(r["kernel"], r["isa"])][r["shape"]] = float(r["gflops"])
    meta[(r["kernel"], r["isa"])] = (int(r["mr"]), int(r["nr"]))
train = sorted({r["shape"] for r in gemm if r["train"] == "1"})
test = [s for s in dict.fromkeys(r["shape"] for r in gemm) if s not in train]


def gmean(v):
    return math.exp(statistics.mean(math.log(x) for x in v))


print("\n## Whole GEMM in TinyTorch's driver (1 thread, GFLOP/s)\n")
print("Candidates: the 8 fastest micro-kernels and the model's top 3 per ISA. "
      f"Selection uses only the training shapes ({', '.join(train)}); the other shapes test generalisation.\n")
for isa in ("avx2", "avx512"):
    keys = [k for k in table if k[1] == isa]
    if not keys:
        continue
    hand = ("handwritten", isa)
    gen = [k for k in keys if k[0] != "handwritten"]
    pick = max(gen, key=lambda k: gmean([table[k][s] for s in train]))
    micro_best = max(gen, key=lambda k: next(float(r["gflops"]) for r in micro if f'gen{r["id"]}' == k[0]))
    rows = [("selected on training shapes", pick), ("fastest micro-kernel", micro_best), ("hand-written", hand)]
    print(f"**{isa}**\n")
    print("| kernel | tile | " + " | ".join(test) + " | geo. mean (test) |")
    print("|---|---|" + "---:|" * (len(test) + 1))
    for label, k in rows:
        if k not in table:
            continue
        v = [table[k][s] for s in test]
        print(f"| {label} ({k[0]}) | {meta[k][0]}x{meta[k][1]} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {gmean(v):.1f} |")
    oracle = [max(table[k][s] for k in gen) for s in test]
    print("| best generated kernel per shape (oracle) | | " + " | ".join(f"{x:.1f}" for x in oracle) + f" | {gmean(oracle):.1f} |\n")
