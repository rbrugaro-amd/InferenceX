#!/usr/bin/env python3
"""step_by_b_client.py <label>=<steps.json>[@t_lo:t_hi minutes] ...: unprofiled step period by B from client-reconstructed
steps (steps_from_chunks.py): median / p90 period per B, share of steps (and of request-steps) per B. Periods > 200 ms
(idle gaps, no requests) are dropped."""
import collections, json, statistics, sys
res = {}
for spec in sys.argv[1:]:
    lab, rest = spec.split("=", 1); path, win = (rest.split("@") + [None])[:2]
    lo, hi = (float(x) * 60 for x in win.split(":")) if win else (0, 1e9)
    by = collections.defaultdict(list); n = 0; rs = collections.Counter()
    for inst, S in json.load(open(path)).items():
        for t, b, bu, per, span in S:
            if lo <= t < hi and per < 200:
                by[bu].append(per); n += 1; rs[bu] += bu
    res[lab] = (by, n, rs)
labs = list(res)
print("| B | " + " | ".join(f"{l} p50 / p90 ms (share of steps, of request-steps)" for l in labs) + " |")
print("|---:" + "|---:" * len(labs) + "|")
for B in range(1, 25):
    cells = []
    for l in labs:
        by, n, rs = res[l]; v = by.get(B, [])
        cells.append(f"{statistics.median(v):.2f} / {sorted(v)[int(.9 * len(v))]:.2f} ({100 * len(v) / n:.1f}%, {100 * rs[B] / sum(rs.values()):.1f}%)" if len(v) >= 20 else "")
    print(f"| {B} | " + " | ".join(cells) + " |")
for l in labs:
    by, n, rs = res[l]
    allp = [p for v in by.values() for p in v]
    rw = sum(B * sum(v) for B, v in by.items()) / sum(B * len(v) for B, v in by.items())
    print(f"{l}: steps {n}, mean period {statistics.mean(allp):.2f} ms, step-weighted mean B {sum(B * len(v) for B, v in by.items()) / n:.2f}, "
          f"request-weighted mean B {sum(B * B * len(v) for B, v in by.items()) / sum(B * len(v) for B, v in by.items()):.2f}, "
          f"request-weighted period {rw:.2f} ms -> /3.36 = {rw / 3.36:.2f} ms ITL")
