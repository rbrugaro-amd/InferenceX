#!/usr/bin/env python3
"""pd_table.py <label>=<steps.json>@<B>[/<pad>][:mono|:prod] ...: markdown table of median ms per step per category
(pd_steps.py output), one column per argument, plus span / between / period / idle rows. Stdlib only."""
import json, statistics, sys
cols = []; allc = []
for arg in sys.argv[1:]:
    lab, rest = arg.split("=", 1); path, spec = rest.split("@")
    mode = None
    if ":" in spec:
        spec, mode = spec.split(":")
    bs = spec.split("/"); b = [int(x) for x in bs[0].split(",")]
    st = [s for s in json.load(open(path))["steps"] if s["b"] in b and (mode is None or s["mono"] == (mode == "mono"))]
    cats = {}
    for s in st:
        for k in s["cat_ms"]:
            cats.setdefault(k, None)
    med = lambda f: statistics.median(f(s) for s in st)
    row = {k: med(lambda s: s["cat_ms"].get(k, 0)) for k in cats}
    for k in ("span", "idle_in", "between", "between_idle", "period", "n_kernels", "mem_in_ms"):
        row["__" + k] = med(lambda s: s[k])
    regs = {}
    for s in st:
        for k in s["regions"]:
            regs[k] = None
    for k in regs:
        row["__between: " + k] = med(lambda s: s["regions"].get(k, 0))
    row["__n"] = len(st)
    cols.append((lab, row)); [allc.append(k) for k in row if k not in allc]
order = [k for k in allc if not k.startswith("__")]
order.sort(key=lambda k: -max(r.get(k, 0) for _, r in cols))
order += [k for k in allc if k.startswith("__")]
print("| ms per step (median) | " + " | ".join(l for l, _ in cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for k in order:
    print(f"| {k.lstrip('_')} | " + " | ".join(f"{r.get(k, 0):.2f}" for _, r in cols) + " |")
