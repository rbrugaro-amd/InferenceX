#!/usr/bin/env python3
"""launch_dump.py <extract.pkl> <launch_idx> <from_regex> <count>: one multi-stream graph launch in FILE order from the
first record matching from_regex: file index, ts offset, dur, stream, name; plus the stream totals of the launch."""
import collections, pickle, re, sys
d = pickle.load(open(sys.argv[1], "rb"))
g = collections.defaultdict(list)
for k in d["kern"]:
    if k[5] is not None:
        g[k[5]].append(k)
ml = sorted([v for v in g.values() if len({k[4] for k in v}) == 2], key=lambda v: v[0][0])
v = ml[int(sys.argv[2])]; t0 = min(k[0] for k in v)
sc = collections.Counter(k[4] for k in v); main = sc.most_common(1)[0][0]
print("records", len(v), "streams", dict(sc))
rx = re.compile(sys.argv[3]); h = next(i for i, k in enumerate(v) if rx.search(k[2]))
for i, k in enumerate(v[h:h + int(sys.argv[4])]):
    print(f"{h+i:5d} {k[0]-t0:9.1f} {k[1]:7.1f} {'main' if k[4]==main else 'SIDE'} {k[2][:95]}")
