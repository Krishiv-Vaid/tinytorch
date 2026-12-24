#!/usr/bin/env python3
"""Tables and hypothesis checks for results.csv, printed as Markdown.

  python3 research/scheduling/analyze.py research/scheduling/results.csv
Standard library only.
"""
import csv
import statistics as st
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k, v in r.items():
        if k not in ("model", "derivative"):
            r[k] = float(v) if k == "seconds" else int(v)
    # The exact search starts from a beam of width 8, so when it runs out of budget
    # the separate beam of width 32 may hold the better order.
    r["known"] = min(r["best"], r["beam32"], r["greedy"], r["program"])
MODELS = ["mlp4", "mlp8", "mlp16", "cnn", "resnet", "unet", "inception", "gpt2l", "gpt4l", "gpt2l-ref", "llama2l", "llama4l"]
KINDS = ["forward", "grad", "train", "hvp-fr", "hvp-rr"]
rows.sort(key=lambda r: (MODELS.index(r["model"]), KINDS.index(r["derivative"]), r["fused"]))
missing = [(m, k, f) for m in MODELS for k in KINDS for f in (0, 1)
           if not any((r["model"], r["derivative"], r["fused"]) == (m, k, f) for r in rows)]


def pct(x):
    return f"{100 * x:.1f}%"


def gap(r, order="program", ref="lower_bound"):
    return r[order] / r[ref] - 1


print(f"{len(rows)} graphs; missing: {missing or 'none'}.\n")

seq = [r for r in rows if r["derivative"] == "grad" and r["model"] not in ("resnet", "unet", "inception")]
over = [r for r in seq if gap(r) > 0.05]
sure = [r for r in over if gap(r, ref="known") > 0.05]
print(f"**H1** {len(over)} of {len(seq)} sequential first-order graphs have a gap above 5% to the lower bound; "
      f"for {len(sure)} of them a better order was actually found: "
      + (", ".join(f"{r['model']}{' fused' if r['fused'] else ''} {pct(gap(r, ref='best'))}" for r in sure) or "none") + ".")
hvp = [r for r in rows if r["derivative"].startswith("hvp")]
print(f"**H2** median HVP gap to the lower bound {pct(st.median(map(gap, hvp)))}; to the best order found {pct(st.median(gap(r, ref='best') for r in hvp))} "
      f"({len(hvp)} graphs, {sum(r['optimal'] for r in hvp)} solved; median among the solved {pct(st.median(gap(r) for r in hvp if r['optimal']))}).")
print(f"**H3** {sum(r['optimal'] for r in rows)} of {len(rows)} solved ({pct(sum(r['optimal'] for r in rows) / len(rows))}).")
# "Need a search at all": more than one state per op, with or without the rule.
need = [r for r in rows if max(r["states"], r["states_no_dominance"]) > r["ops"]]
ratio = [r["states_no_dominance"] / max(1, r["states"]) for r in need if r["optimal"]]
exhausted = [r for r in need if r["optimal"] and not r["optimal_no_dominance"]]
print(f"**H4** {len(need)} graphs need a search. Of the {len(ratio)} solved with the rule, {len(exhausted)} ran out of (a tenth of) the budget without it; "
      f"median ratio of states at least {st.median(ratio):.1f}; "
      f"{sum(q >= 10 or not r['optimal_no_dominance'] for q, r in zip(ratio, [r for r in need if r['optimal']]))} of {len(ratio)} have a ratio of 10 or ran out.")
err = [(abs(r["measured_" + o] / r[o] - 1), r["model"], r["derivative"], r["fused"], o) for r in rows for o in ("program", "best")]
bad = [e for e in err if e[0] > 0.05]
print(f"**H5** model vs measured peak: median error {pct(st.median(e[0] for e in err))}, worst {pct(max(err)[0])} ({' '.join(map(str, max(err)[1:]))}); "
      f"{len(bad)} of {len(err)} above 5%.\n")

print("| derivative | fused | graphs | solved | gap to best found: median (max) | gap to lower bound: median (max) | greedy vs best found: median (max) | beam 32 vs best found: median (max) |\n"
      "|---|---|---:|---:|---:|---:|---:|---:|")
for k in KINDS:
    for f in (0, 1):
        g = [r for r in rows if r["derivative"] == k and r["fused"] == f]
        if not g:
            continue
        cell = lambda *a: "{} ({})".format(*(pct(h([gap(r, *a) for r in g])) for h in (st.median, max)))  # noqa: E731
        print(f"| {k} | {'yes' if f else 'no'} | {len(g)} | {sum(r['optimal'] for r in g)} | {cell('program', 'known')} | {cell()} | {cell('greedy', 'known')} | {cell('beam32', 'known')} |")

print("\nEffect of fusion on the peak of program order (exploratory):\n")
print("| derivative | median change | range |\n|---|---:|---:|")
for k in KINDS:
    pairs = {}
    for r in rows:
        if r["derivative"] == k:
            pairs.setdefault(r["model"], {})[r["fused"]] = r["program"]
    ch = [p[1] / p[0] - 1 for p in pairs.values()]
    print(f"| {k} | {100 * st.median(ch):+.1f}% | {100 * min(ch):+.1f}% to {100 * max(ch):+.1f}% |")

print("\nEvery graph (KiB; `=` marks a proven optimum, otherwise the lower bound follows `>=`):\n")
print("| model | derivative | fused | ops | program | greedy | beam 32 | exact search | | states | s | states without the rule | measured, program | measured, exact | arena, exact |\n"
      "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
for r in rows:
    kib = lambda c: f"{r[c] / 1024:.0f}"  # noqa: E731
    bound = "=" if r["optimal"] else f">= {kib('lower_bound')}"
    print(f"| {r['model']} | {r['derivative']} | {'yes' if r['fused'] else 'no'} | {r['ops']} | {kib('program')} | {kib('greedy')} | {kib('beam32')} | {kib('best')} | {bound} "
          f"| {r['states']} | {r['seconds']:.1f} | {r['states_no_dominance']}{'' if r['optimal_no_dominance'] else '+'} | {kib('measured_program')} | {kib('measured_best')} | {kib('arena_best')} |")
