#!/usr/bin/env python3
"""Generates the result tables in Markdown files from bench/results.

  python3 tools/readme_tables.py            # rewrite the tables
  python3 tools/readme_tables.py --check    # exit 1 if any is out of date

A table lives between `<!-- table NAME -->` and `<!-- end -->`. Numbers in the
documentation are never typed by hand: they had drifted from the files once
(docs/audit.md, B12).
"""
import csv
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
FILES = ["README.md", "ROADMAP.md"]


def rows(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def attention():
    out = ["| B x H x T x d | causal | tiled ms | textbook ms | speedup | tiled peak MiB | textbook peak MiB |", "|---|---|---:|---:|---:|---:|---:|"]
    pairs = {}
    for r in rows("attention_4t.csv"):
        pairs.setdefault((r["B"], r["H"], r["T"], r["D"], r["causal"]), {})[r["impl"]] = r
    for (b, h, t, d, causal), p in pairs.items():
        a, c = p["tiled"], p["reference"]
        x, y = float(a["train_median_ms"]), float(c["train_median_ms"])
        out.append(f"| {b} x {h} x {t} x {d} | {'yes' if causal == '1' else 'no'} | {x:.1f} | {y:.1f} | {y / x:.1f}x | "
                   f"{float(a['peak_mib']):.0f} | {float(c['peak_mib']):.0f} |")
    return out


def decoding():
    out = ["| model | threads | batch | float32 | int8 weights | prefill float32 | prefill int8 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for f in sorted(RESULTS.glob("inference_*.csv")):
        by = {r["weights"]: r for r in rows(f.name)}
        r = by["float32"]
        model = {"gpt2": "GPT-2 124M", "smollm2": "SmolLM2-135M"}[f.stem.split("_")[1]]
        out.append(f"| {model} | {r['threads']} | {r['batch']} | " + " | ".join(
            f"{float(by[w][c]):.1f}" for c in ("decode_tok_s", "prefill_tok_s") for w in ("float32", "int8")) + " |")
    return out


def copied(name, start):
    """The table whose header begins with `start`, as printed by a benchmark."""
    lines = (RESULTS / name).read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(start))
    j = i
    while j < len(lines) and lines[j].startswith("|"):
        j += 1
    return lines[i:j]


TABLES = {
    "attention": attention,
    "decoding": decoding,
    "compile": lambda: copied("compile_4t.md", "| workload"),
    "serving": lambda: copied("serving_gpt2_4t.md", "| strategy"),
    "distributed": lambda: copied("distributed_4cpu.md", "| processes"),
    "speculative": lambda: copied("serving_gpt2_4t.md", "| proposals"),
}

stale = []
for name in FILES:
    path = ROOT / name
    text = path.read_text()
    new = re.sub(r"(<!-- table (\w+) -->\n).*?(<!-- end -->)", lambda m: m[1] + "\n".join(TABLES[m[2]]()) + "\n" + m[3], text, flags=re.S)
    if new != text:
        stale.append(name)
        if "--check" not in sys.argv[1:]:
            path.write_text(new)
print(("out of date: " if "--check" in sys.argv[1:] else "updated: ") + ", ".join(stale) if stale else "all tables match bench/results")
sys.exit(bool(stale) and "--check" in sys.argv[1:])
