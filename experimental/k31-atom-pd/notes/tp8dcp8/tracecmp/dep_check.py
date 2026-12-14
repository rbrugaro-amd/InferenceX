#!/usr/bin/env python3
"""dep_check.py <extract.pkl> <producer_re>=><consumer_re> ...: for every multi-stream graph launch, pair each consumer
kernel with the latest producer kernel that STARTED before it (by ts, any stream) and count consumers that start before
that producer ENDS (tolerance 1 us). A label slide between streams shows up as such data-dependency violations; a
correctly labelled trace has ~0."""
import bisect, collections, pickle, re, sys
d = pickle.load(open(sys.argv[1], "rb"))
pairs = [tuple(re.compile(x) for x in a.split("=>")) for a in sys.argv[2:]]
g = collections.defaultdict(list)
for k in d["kern"]:
    if k[5] is not None:
        g[k[5]].append(k)
res = collections.Counter(); ex = {}
for v in g.values():
    if len({k[4] for k in v}) < 2:
        continue
    v = sorted(v)
    for pi, (pr, cr) in enumerate(pairs):
        last = None
        for k in v:
            if pr.search(k[2]):
                last = k
            elif cr.search(k[2]) and last is not None:
                res[(pi, "n")] += 1
                gap = k[0] - (last[0] + last[1])
                if gap < -1:
                    res[(pi, "viol")] += 1; ex.setdefault(pi, (last, k, gap))
for pi, a in enumerate(sys.argv[2:]):
    print(f"{a[:80]:80s} consumers {res[(pi,'n')]:7d} violations {res[(pi,'viol')]:6d}")
    if pi in ex:
        p, c, gap = ex[pi]; print(f"    e.g. producer {p[2][:50]} [{p[0]:.1f}+{p[1]:.1f}] consumer {c[2][:50]} at {c[0]:.1f} gap {gap:.1f}")
