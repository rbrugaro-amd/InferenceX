#!/usr/bin/env python3
"""relabel_check.py <extract.pkl> [label]: does a trace show the ROCm 10 multi-stream graph-name bug
(mlperf-endpoints-pd-n7 skill rocm10-graph-relabel)? Works on extract.py pickles (kernel tuples
ts, dur, name, pid, tid=stream, correlation, grid). Reports:
  - graph launches (correlation groups with >1 kernel) by stream count;
  - the skill's consistency metric (graph kernels whose dur is >3x off their name's median);
  - per name: on how many streams it appears inside multi-stream launches (a correctly labelled trace has each
    side-stream kernel name on the side stream only);
  - the names with the widest duration spread (p90/p10)."""
import collections, pickle, statistics, sys
d = pickle.load(open(sys.argv[1], "rb")); lab = sys.argv[2] if len(sys.argv) > 2 else ""
g = collections.defaultdict(list)
for k in d["kern"]:
    if k[5] is not None:
        g[k[5]].append(k)
launch = {c: v for c, v in g.items() if len(v) > 1}
nst = collections.Counter(len({k[4] for k in v}) for v in launch.values())
print(lab, "kernels", len(d["kern"]), "graph launches", len(launch), "by stream count", dict(nst))
durs = collections.defaultdict(list)
for v in launch.values():
    for k in v:
        durs[k[2]].append(k[1])
med = {n: statistics.median(v) for n, v in durs.items()}
tot = sum(len(v) for v in durs.values())
off = sum(1 for n, v in durs.items() for x in v if max(x, med[n]) > 5 and (x > 3 * med[n] or med[n] > 3 * x))
print(f"  graph kernels >3x off their name's median: {off}/{tot} ({100*off/max(tot,1):.2f}%)")
# stream role per name inside multi-stream launches
role = collections.defaultdict(collections.Counter)
for v in launch.values():
    sc = collections.Counter(k[4] for k in v)
    if len(sc) < 2:
        continue
    main = sc.most_common(1)[0][0]
    for k in v:
        role[k[2]]["main" if k[4] == main else "side"] += 1
mixed = [(n, c) for n, c in role.items() if c["main"] and c["side"]]
print(f"  names seen in multi-stream launches: {len(role)}; on BOTH main and side streams: {len(mixed)}")
for n, c in sorted(mixed, key=lambda x: -min(x[1].values()))[:25]:
    print(f"    main {c['main']:7d} side {c['side']:7d}  {n[:100]}")
print("  side-stream-only names:")
for n, c in sorted(role.items(), key=lambda x: -x[1]['side']):
    if c["side"] and not c["main"]:
        print(f"    side {c['side']:7d} med {med[n]:7.1f} us  {n[:100]}")
print("  widest spreads (n>=200, med>=5us): p10 / med / p90 us")
sp = []
for n, v in durs.items():
    if len(v) >= 200 and med[n] >= 5:
        v = sorted(v); p10 = v[len(v)//10]; p90 = v[9*len(v)//10]
        sp.append((p90 / max(p10, 0.1), p10, med[n], p90, len(v), n))
for r in sorted(sp, reverse=True)[:20]:
    print(f"    x{r[0]:5.1f}  {r[1]:7.1f} {r[2]:7.1f} {r[3]:7.1f}  n={r[4]:6d}  {r[5][:90]}")
