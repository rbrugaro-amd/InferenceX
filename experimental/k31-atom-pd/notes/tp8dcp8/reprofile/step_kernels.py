#!/usr/bin/env python3
"""step_kernels.py <trace.json.gz> <step_index> [regex]: kernels of one ATOM::run_model step (by launch correlation):
count, total ms, median us per kernel name, largest first (optionally only names matching regex). Stdlib only."""
import gzip, json, sys, re, bisect, collections, statistics
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; k = int(sys.argv[2]); rx = re.compile(sys.argv[3] if len(sys.argv) > 3 else ".")
rt = {e["args"]["correlation"]: e for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
st = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "user_annotation" and e["name"] == "ATOM::run_model")
a, b = st[k]; c = collections.defaultdict(list)
for e in ev:
    if e.get("ph") == "X" and e.get("cat") == "kernel" and rx.search(e["name"]):
        r = rt.get(e.get("args", {}).get("correlation"))
        if r and a <= r["ts"] <= b + 1:
            c[re.sub(r"^void ", "", e["name"])[:100]].append(e["dur"])
for n, v in sorted(c.items(), key=lambda x: -sum(x[1])):
    print(f"{len(v):6d} {sum(v)/1e3:9.2f} ms {statistics.median(v):9.1f} us  {n}")
