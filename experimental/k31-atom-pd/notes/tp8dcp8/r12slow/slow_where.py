#!/usr/bin/env python3
"""slow_where.py <pkl> <slowB> <refB>: per main-stream kernel in slowB windows, slowdown vs the refB median of the same
kernel name; tabulated by step position (decile) and by whether a side-stream kernel overlaps it. Also side-stream
kernels' slowdown. Stdlib only."""
import pickle, re, sys, collections, statistics, bisect
d = pickle.load(open(sys.argv[1], 'rb')); SB, RB = int(sys.argv[2]), int(sys.argv[3]); MAIN = int(sys.argv[4]) if len(sys.argv) > 4 else 10
K = sorted(d['kern']); ts = [k[0] for k in K]
def wins(b):
    for g in d['gua']:
        if g[2].startswith(f'decode[bs={b} '):
            i = bisect.bisect_left(ts, g[0]); j = bisect.bisect_right(ts, g[0] + g[1]); yield g, K[i:j]
ref = collections.defaultdict(list)
for g, ks in wins(RB):
    for k in ks: ref[(k[2], k[4] == MAIN)].append(k[1])
ref = {n: statistics.median(v) for n, v in ref.items()}
byd = collections.defaultdict(list); byov = collections.defaultdict(list); side = []
for g, ks in wins(SB):
    sides = sorted((k[0], k[0] + k[1]) for k in ks if k[4] != MAIN); ss = [s[0] for s in sides]
    t0, T = ks[0][0], ks[-1][0] + ks[-1][1] - ks[0][0]
    for k in ks:
        r = ref.get((k[2], k[4] == MAIN))
        if not r or r < 2: continue
        x = k[1] / r
        if k[4] != MAIN: side.append(x); continue
        byd[int(10 * (k[0] - t0) / T)].append(x)
        i = bisect.bisect_right(ss, k[0] + k[1]); ov = any(s < k[0] + k[1] and e > k[0] for s, e in sides[max(0, i - 8):i])
        byov[ov].append(x)
m = statistics.median
print('main by decile:', ' '.join(f'{dd}:{m(v):.2f}' for dd, v in sorted(byd.items())))
print('main by side-overlap:', {o: (round(m(v), 2), len(v)) for o, v in byov.items()})
print('side kernels:', round(m(side), 2), len(side))
