#!/usr/bin/env python3
"""stream_by_b.py <extract.pkl> [Bs]: per decode window (gua 'decode[bs=..]'): kernels by stream (count, dur sum),
window wall, GPU busy (union), mean concurrency (dur sum / busy), and per-stream median kernel duration of the top
kernels, to compare slow vs normal graph sizes. Stdlib only."""
import pickle, re, sys, collections, statistics
d = pickle.load(open(sys.argv[1], 'rb'))
want = set(int(x) for x in sys.argv[2].split(',')) if len(sys.argv) > 2 else None
K = sorted(d['kern']); ts = [k[0] for k in K]
import bisect
wins = [g for g in d['gua'] if g[2].startswith('decode[bs=')]
agg = collections.defaultdict(lambda: collections.defaultdict(list))
for g in sorted(wins):
    b = int(re.search(r'bs=(\d+)', g[2]).group(1))
    if want and b not in want: continue
    t0, t1 = g[0], g[0] + g[1]
    i = bisect.bisect_left(ts, t0); j = bisect.bisect_right(ts, t1)
    ks = K[i:j]
    if not ks: continue
    bystream = collections.Counter(); durs = collections.Counter()
    for k in ks: bystream[k[4]] += 1; durs[k[4]] += k[1]
    iv = sorted((k[0], k[0] + k[1]) for k in ks); busy = 0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce: busy += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    busy += ce - cs
    a = agg[b]; a['wall'].append(g[1] / 1e3); a['busy'].append(busy / 1e3); a['conc'].append(sum(durs.values()) / busy)
    a['streams'].append(tuple(sorted((s, bystream[s], round(durs[s] / 1e3, 1)) for s in bystream)))
    for k in ks:
        if 'latent_down' in k[2] or 'allreduce_attnres' in k[2] or 'sparse_mla' in k[2]:
            a['k:' + k[2][:40] + f'@s{k[4]}'].append(k[1])
for b in sorted(agg):
    a = agg[b]; m = statistics.median
    print(f"B={b} n={len(a['wall'])} wall {m(a['wall']):.1f} ms busy {m(a['busy']):.1f} conc {m(a['conc']):.2f}")
    print('   streams(id,n,ms):', collections.Counter(a['streams']).most_common(2))
    for k in sorted(x for x in a if x.startswith('k:')): print(f'   {k} med {m(a[k]):.1f} us n={len(a[k])}')
