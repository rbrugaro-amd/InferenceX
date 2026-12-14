#!/usr/bin/env python3
"""step_diff.py <a.pkl> <a_steps.json> <selA> <b.pkl> <b_steps.json> <selB> [regex]: median per-step ms and count per kernel
name inside the verify replay for two step selections (sel = "B" or "B:mono"/"B:prod"), and the diff, largest first;
also the grids seen for kernels matching regex. Stdlib only."""
import bisect, collections, json, pickle, re, statistics, sys


def per_kernel(pkl, sj, sel, rx):
    d = pickle.load(open(pkl, "rb")); kern = sorted(d["kern"]); kts = [k[0] for k in kern]
    dec = [x for x in sorted(d["gua"]) if x[4] == 3 and x[2].startswith("decode[")]
    steps = json.load(open(sj))["steps"]
    b, _, mode = sel.partition(":"); b = int(b)
    pick = [s for s in steps if s["b"] == b and (not mode or s["mono"] == (mode == "mono"))]
    tot = collections.defaultdict(list); grids = collections.Counter(); per_dur = collections.defaultdict(list)
    for s in pick:
        a = dec[s["i"]]; lo = bisect.bisect_left(kts, a[0]); hi = bisect.bisect_left(kts, a[0] + a[1])
        c = collections.Counter()
        for k in kern[lo:hi]:
            n = re.sub(r"^void ", "", k[2])[:80]; c[n] += k[1]
            if rx and re.search(rx, k[2]):
                grids[(n[:40], k[6])] += 1; per_dur[n[:40]].append(k[1])
        for n in set(c) | set(tot):
            tot[n].append(c.get(n, 0))
    return {n: statistics.median(v + [0] * (len(pick) - len(v))) / 1e3 for n, v in tot.items()}, grids, per_dur, len(pick)


rx = sys.argv[7] if len(sys.argv) > 7 else None
A, ga, da, na = per_kernel(*sys.argv[1:4], rx); B, gb, db, nb = per_kernel(*sys.argv[4:7], rx)
print("steps", na, nb)
rows = sorted(set(A) | set(B), key=lambda n: -abs(B.get(n, 0) - A.get(n, 0)))
for n in rows[:25]:
    print(f"{A.get(n, 0):8.3f} {B.get(n, 0):8.3f} {B.get(n, 0) - A.get(n, 0):+8.3f}  {n}")
if rx:
    print("grids A:", ga.most_common(8)); print("grids B:", gb.most_common(8))
    for n in set(da) | set(db):
        f = lambda v: (len(v), round(statistics.median(v), 1), round(min(v), 1), round(max(v), 1)) if v else None
        print(" kernel dur us (n, med, min, max)", n, "A", f(da.get(n, [])), "B", f(db.get(n, [])))
