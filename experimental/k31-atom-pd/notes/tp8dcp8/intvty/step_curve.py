#!/usr/bin/env python3
"""step_curve.py <lo_min> <hi_min> <label>=<req.json>,<steps.json> ...: unprofiled decode step period vs B, one method for
both engines. B(t) = requests of that instance inside their client decode window [first chunk, last chunk] at the step's
time. Steps: ATOM one cluster per step (exact); vLLM clusters of its every-~3-step chunks, periods in 15-60 ms only, and
minutes with > 2 % sub-15 ms periods (instance-assignment errors) dropped. Prints median period per B and the
request-weighted B distribution (the share of request-steps at each B: what a request experiences)."""
import bisect, collections, json, statistics, sys
lo, hi = float(sys.argv[1]) * 60, float(sys.argv[2]) * 60
res = {}
for spec in sys.argv[3:]:
    lab, paths = spec.split("=", 1); rp, sp = paths.split(",")
    R = json.load(open(rp))["rows"]; S = json.load(open(sp))
    by = collections.defaultdict(list)
    for inst, rows in S.items():
        inst = int(inst)
        W = [(r["ch"][0], r["ch"][-1]) for r in R if r["inst"] == inst]
        st = sorted(w[0] for w in W); en = sorted(w[1] for w in W)
        bad = collections.Counter(); tot = collections.Counter()
        for t, _, _, p, _ in rows:
            tot[int(t // 60)] += 1; bad[int(t // 60)] += p < 15
        for t, _, _, p, _ in rows:
            if not (lo <= t < hi) or p > 60 or p < 15 or bad[int(t // 60)] > 0.02 * tot[int(t // 60)]:
                continue
            B = bisect.bisect_right(st, t) - bisect.bisect_right(en, t)
            if B >= 1: by[B].append(p)
    res[lab] = by
labs = list(res)
print("| B | " + " | ".join(f"{l} period ms p50 (n)" for l in labs) + " | " + " | ".join(f"{l} % request-steps" for l in labs) + " |")
print("|---:" + "|---:" * (2 * len(labs)) + "|")
for B in range(1, 27):
    c1 = []; c2 = []
    for l in labs:
        v = res[l].get(B, []); tot = sum(b * len(x) for b, x in res[l].items())
        c1.append(f"{statistics.median(v):.2f} ({len(v)})" if len(v) >= 30 else "")
        c2.append(f"{100 * B * len(v) / tot:.1f}" if v else "")
    print(f"| {B} | " + " | ".join(c1) + " | " + " | ".join(c2) + " |")
for l in labs:
    by = res[l]; n = sum(len(v) for v in by.values())
    rw = sum(B * sum(v) for B, v in by.items()) / sum(B * len(v) for B, v in by.items())
    q = sorted(B for B, v in by.items() for _ in range(B * len(v)))
    print(f"{l}: steps {n}, step-weighted B {sum(B * len(v) for B, v in by.items()) / n:.2f}, request-weighted B mean "
          f"{statistics.mean(q):.2f} p50 {q[len(q) // 2]} p90 {q[9 * len(q) // 10]}, request-weighted period {rw:.2f} ms")
