#!/usr/bin/env python3
"""Fails if a public op, layer or optimizer is not mentioned in docs/api.md."""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
include = ROOT / "include" / "tinytorch"
names = set()
for line in (include / "ops.h").read_text().splitlines():
    m = re.match(r"template <class T> .*?\b(\w+)\(const ", line)
    if m and m[1] != "operator":
        names.add(m[1])
for header in ("nn.h", "transformer.h", "optim.h", "engine.h", "safetensors.h", "tokenizer.h"):
    names |= set(re.findall(r"^class (\w+)", (include / header).read_text(), re.M))
names -= {"Optimizer", "LRScheduler"}  # base classes
text = set(re.findall(r"\w+", (ROOT / "docs" / "api.md").read_text()))
missing = sorted(names - text)
print("missing from docs/api.md: " + ", ".join(missing) if missing else f"docs/api.md covers all {len(names)} names")
sys.exit(bool(missing))
