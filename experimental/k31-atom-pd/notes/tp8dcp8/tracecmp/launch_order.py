#!/usr/bin/env python3
"""launch_order.py <extract.pkl> <name-regex> [n_launch]: for multi-stream graph launches, (1) how often the records'
file order is their start-time order; (2) one launch's records around the first match of <name-regex>, in file order,
with ts offset / dur / stream. The pickle keeps the trace's file order (extract.py appends as it streams)."""
import collections, pickle, re, sys
d = pickle.load(open(sys.argv[1], "rb")); rx = re.compile(sys.argv[2]); nl = int(sys.argv[3]) if len(sys.argv) > 3 else 0
g = collections.defaultdict(list)
for i, k in enumerate(d["kern"]):
    if k[5] is not None:
        g[k[5]].append(k)
ml = [v for v in g.values() if len(v) > 1 and len({k[4] for k in v}) == 2]
sorted_ts = sum(1 for v in ml if all(v[i][0] <= v[i + 1][0] for i in range(len(v) - 1)))
inv = collections.Counter()
for v in ml:
    inv["pairs"] += len(v) - 1
    inv["file-order ts decreases"] += sum(1 for i in range(len(v) - 1) if v[i][0] > v[i + 1][0])
    # file order sorted by ts per stream?
    for s in {k[4] for k in v}:
        vs = [k for k in v if k[4] == s]
        inv["per-stream decreases"] += sum(1 for i in range(len(vs) - 1) if vs[i][0] > vs[i + 1][0])
print(f"multi-stream launches {len(ml)}; file order == start order in {sorted_ts}; {dict(inv)}")
v = sorted(ml, key=lambda v: v[0][0])[nl]
t0 = v[0][0]
hit = next(i for i, k in enumerate(v) if rx.search(k[2]))
main = collections.Counter(k[4] for k in v).most_common(1)[0][0]
for k in v[max(0, hit - 8):hit + 10]:
    print(f"{k[0]-t0:10.1f} {k[1]:7.1f} {'main' if k[4]==main else 'SIDE'} {k[2][:90]}")
