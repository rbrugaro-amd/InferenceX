#!/usr/bin/env python3
"""between_steps.py <trace.json.gz> [n_steps]: GPU kernels that run between consecutive ATOM::run_model steps (GPU time
after the last kernel launched by step i and before the first kernel of step i+1: drafter propose, sampling, LM head ...),
mean ms per gap by kernel name, plus the mean idle (no kernel) time in the gap. Stdlib only."""
import gzip, json, sys, re, bisect, collections
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rt = {e["args"]["correlation"]: e for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
st = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "user_annotation" and e["name"] == "ATOM::run_model")
sst = [a for a, _ in st]
ks = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
g0, g1 = {}, {}
for e in ks:
    r = rt.get(e.get("args", {}).get("correlation"))
    if not r: continue
    i = bisect.bisect_right(sst, r["ts"]) - 1
    if i >= 0 and r["ts"] <= st[i][1] + 1:
        g0[i] = min(g0.get(i, e["ts"]), e["ts"]); g1[i] = max(g1.get(i, 0), e["ts"] + e["dur"])
gaps = [(g1[i], g0[i + 1]) for i in sorted(g1) if i + 1 in g0][2:2 + N]
names = collections.Counter(); ann = collections.Counter(); busy = 0.0
for a, b in gaps:
    iv = []
    for e in ks:
        if a <= e["ts"] < b:
            names[re.sub(r"^void ", "", e["name"])[:90]] += e["dur"]; iv.append((e["ts"], min(b, e["ts"] + e["dur"])))
    iv.sort(); ce = a
    for s, en in iv:
        if en > ce: busy += en - max(s, ce); ce = en
n = len(gaps); tot = sum(b - a for a, b in gaps)
print(f"gaps {n}, mean gap {tot / n / 1e3:.2f} ms, kernel-busy {busy / n / 1e3:.2f} ms, idle {(tot - busy) / n / 1e3:.2f} ms")
for k, v in names.most_common(25): print(f"  {v / n / 1e3:7.3f} ms  {k}")
