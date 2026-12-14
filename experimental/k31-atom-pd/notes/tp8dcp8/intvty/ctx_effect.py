#!/usr/bin/env python3
"""ctx_effect.py <label>=<req.json>,<steps.json> ...: at fixed B, does the batch's context (sum of co-running requests'
ISL + tokens generated so far) or the presence of one very long row (>= 400K) change the unprofiled step period?
Prints per B the median period by batch-context tercile and with / without a >= 400K row, and the fitted slope
(ms per M context tokens) pooled over B = 8..20 (within-B demeaned)."""
import bisect, collections, json, statistics, sys
for spec in sys.argv[1:]:
    lab, p = spec.split("="); rp, sp = p.split(",")
    R = json.load(open(rp))["rows"]; S = json.load(open(sp))
    rowsB = collections.defaultdict(list)
    for inst, steps in S.items():
        mine = [r for r in R if r["inst"] == int(inst)]
        ev = sorted([(r["ch"][0], 1, r) for r in mine] + [(r["ch"][-1], -1, r) for r in mine], key=lambda e: e[0])
        act = set(); j = 0
        bad = collections.Counter(); tot = collections.Counter()
        for t, _, _, pp, _ in steps: tot[int(t // 60)] += 1; bad[int(t // 60)] += pp < 15
        for t, _, _, per, _ in steps:
            while j < len(ev) and ev[j][0] <= t:
                (act.add if ev[j][1] > 0 else act.discard)(id(ev[j][2])); j += 1
            if not (15 <= per <= 60) or bad[int(t // 60)] > 0.02 * tot[int(t // 60)] or t < 300:
                continue
            rowsB[len(act)].append(t)
        # recompute with the request objects for context (second pass, simpler)
    # second pass with contexts
    data = collections.defaultdict(list)
    for inst, steps in S.items():
        mine = [r for r in R if r["inst"] == int(inst)]
        bad = collections.Counter(); tot = collections.Counter()
        for t, _, _, pp, _ in steps: tot[int(t // 60)] += 1; bad[int(t // 60)] += pp < 15
        starts = sorted(mine, key=lambda r: r["ch"][0]); k = 0; act = []
        for t, _, _, per, _ in steps:
            while k < len(starts) and starts[k]["ch"][0] <= t:
                act.append(starts[k]); k += 1
            act = [r for r in act if r["ch"][-1] >= t]
            if not (15 <= per <= 60) or bad[int(t // 60)] > 0.02 * tot[int(t // 60)] or t < 300 or not act:
                continue
            ctx = sum(r["isl"] + (t - r["ch"][0]) / max(1e-3, r["ch"][-1] - r["ch"][0]) * r["osl"] for r in act) / 1e6
            mx = max(r["isl"] for r in act)
            data[len(act)].append((per, ctx, mx))
    print(f"\n{lab}: | B | n | ctx terciles (M) | period p50 low / mid / high ctx | with a >= 400K row: n, p50 | without |")
    xs = []; ys = []
    for B in range(6, 23):
        v = data.get(B, [])
        if len(v) < 300: continue
        v.sort(key=lambda x: x[1]); n = len(v); a, b = v[: n // 3], v[2 * n // 3:]; m = v[n // 3: 2 * n // 3]
        lr = [x[0] for x in v if x[2] >= 400e3]; nr = [x[0] for x in v if x[2] < 400e3]
        print(f"  | {B} | {n} | {v[n//3][1]:.2f} / {v[2*n//3][1]:.2f} | {statistics.median(x[0] for x in a):.2f} / "
              f"{statistics.median(x[0] for x in m):.2f} / {statistics.median(x[0] for x in b):.2f} | "
              f"{len(lr)}, {statistics.median(lr) if lr else float('nan'):.2f} | {statistics.median(nr):.2f} |")
        if 8 <= B <= 20:
            mp = statistics.mean(x[0] for x in v); mc = statistics.mean(x[1] for x in v)
            xs += [x[1] - mc for x in v]; ys += [x[0] - mp for x in v]
    slope = sum(a * b for a, b in zip(xs, ys)) / sum(a * a for a in xs)
    print(f"  within-B slope, B 8..20: {slope:.2f} ms per M context tokens")
