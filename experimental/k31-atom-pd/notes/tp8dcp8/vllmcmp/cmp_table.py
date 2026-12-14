#!/usr/bin/env python3
"""cmp_table.py [--wall] <label>=<xsteps.json>@<B[,B..]>[:cold|:hot] ...: markdown table of the median ms per step per
category (kernel-duration sums, or with --wall the wall-attributed split) for each selection, plus period / busy /
idle / sync / phase rows and ms per output token (AL 3.363). cold/hot: DSA-indexer sum below/above 2.5 ms (a
>=500K-token request in the batch). Stdlib only."""
import json, statistics, sys
AL = 3.363
key = "wall_ms" if "--wall" in sys.argv else "sum_ms"
cols = []; cats = []
IDX = "DSA indexer (q/k quant, logits, top-k, DCP merge)"
for arg in [a for a in sys.argv[1:] if not a.startswith("--")]:
    lab, rest = arg.split("=", 1); path, spec = rest.rsplit("@", 1); mode = None
    if ":" in spec:
        spec, mode = spec.split(":")
    bs = [int(x) for x in spec.split(",")]
    rows = [r for r in json.load(open(path))["rows"] if r["b"] in bs and r.get("ctx", 0) == 0]
    if mode == "cold":
        rows = [r for r in rows if r["sum_ms"].get(IDX, 0) < 2.5]
    if mode == "hot":
        rows = [r for r in rows if r["sum_ms"].get(IDX, 0) >= 2.5]
    med = lambda f: statistics.median(f(r) for r in rows)
    row = {}
    for r in rows:
        for k in r[key]:
            if k not in cats:
                cats.append(k)
    for k in cats:
        row[k] = med(lambda r: r[key].get(k, 0))
    row["__period"] = med(lambda r: r["period"]); row["__GPU busy"] = med(lambda r: r["busy"]); row["__GPU idle"] = med(lambda r: r["idle"])
    row["__collective sync wait (late rank)"] = med(lambda r: r["sync_ms"])
    row["__busy - sync (compute)"] = med(lambda r: r["busy"] - r["sync_ms"])
    for p in ("prep", "verify", "post", "draft"):
        row["__phase span: " + p] = med(lambda r: r["phase_ms"].get(p, 0))
    row["__kernels a step"] = med(lambda r: r["n_k"])
    b = statistics.median(r["b"] for r in rows)
    row["__compute ms per output token"] = row["__busy - sync (compute)"] / (b * AL)
    row["__steps"] = len(rows); row["__B"] = b
    cols.append((lab, row))
order = sorted(cats, key=lambda k: -max(r.get(k, 0) for _, r in cols))
print(f"| ms per step, median ({key}) | " + " | ".join(l for l, _ in cols) + " |")
print("|---" + "|---:" * len(cols) + "|")
for k in order:
    print(f"| {k} | " + " | ".join(f"{r.get(k, 0):.2f}" for _, r in cols) + " |")
for k in [k for k in cols[0][1] if k.startswith("__")]:
    print(f"| *{k[2:]}* | " + " | ".join((f"{r.get(k, 0):.3f}" if "token" in k else f"{r.get(k, 0):.2f}") for _, r in cols) + " |")
