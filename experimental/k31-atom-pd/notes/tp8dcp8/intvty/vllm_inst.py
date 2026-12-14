#!/usr/bin/env python3
"""vllm_inst.py <req_vllm.json> <out_req.json> <out_steps.json> [win_ms=1.0]: vLLM logs no per-request decode instance and
streams every 10 tokens (~3 steps), so: pool all non-first chunks, cluster arrivals within win_ms (one cluster = one step
of one instance, sometimes two instances by chance), count co-occurrences per request pair, and 2-colour requests
greedily in start order by co-occurrence with already-coloured overlapping requests. Validated by the per-instance step
grid: after colouring, per-instance clusters must be >= ~15 ms apart. Then per instance, B(t) = requests in their decode
window, and step period = gaps between consecutive clusters (gaps of ~2x a neighbour = a step with no chunk, dropped)."""
import collections, json, statistics, sys
D = json.load(open(sys.argv[1])); R = D["rows"]; win = (float(sys.argv[4]) if len(sys.argv) > 4 else 1.0) / 1e3
ev = sorted((t, i) for i, r in enumerate(R) for t in r["ch"][1:])
cl = []; cur = [ev[0]]
for e in ev[1:]:
    if e[0] - cur[-1][0] > win: cl.append(cur); cur = [e]
    else: cur.append(e)
cl.append(cur)
import bisect
# per pair: hits (|dt| < 1 ms: same step) and near misses (1.5..12 ms: impossible on one instance, steps are >= 17 ms)
hit = collections.defaultdict(collections.Counter); near = collections.defaultdict(collections.Counter)
n = len(ev)
for k in range(n):
    t, i = ev[k]; q = k + 1
    while q < n and ev[q][0] - t < 0.012:
        j = ev[q][1]
        if j != i:
            a, b = (i, j) if i < j else (j, i); d = ev[q][0] - t
            if d < 0.001: hit[a][b] += 1
            elif d > 0.0015: near[a][b] += 1
        q += 1
# signed weights: + coincidences (same step), - near misses (impossible on one instance); spin-flip local search
W = collections.defaultdict(dict)
for a in set(hit) | set(near):
    for b in set(hit[a]) | set(near[a]):
        w = hit[a][b] - 2.0 * near[a][b]
        if w: W[a][b] = W[b][a] = w
import random
best = None
for seed in range(6):
    rnd = random.Random(seed); s = {i: rnd.choice((-1, 1)) for i in W}
    for it in range(40):
        ch = 0
        for i in rnd.sample(list(W), len(W)):
            f = sum(w * s[j] for j, w in W[i].items())
            ns = 1 if f > 0 else -1 if f < 0 else s[i]
            if ns != s[i]: s[i] = ns; ch += 1
        if ch == 0: break
    viol = sum(abs(w) for i in W for j, w in W[i].items() if i < j and (w > 0) != (s[i] == s[j]))
    tot = sum(abs(w) for i in W for j, w in W[i].items() if i < j)
    print(f"seed {seed}: iters {it}, violated weight {100 * viol / tot:.2f}%")
    if best is None or viol < best[0]: best = (viol, dict(s))
s = best[1]
# domain flips: components of strong positive edges (w >= 3) with equal spin; flip a whole domain if that lowers the energy
for rnd_ in range(10):
    par = {i: i for i in s}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i in W:
        for j, w in W[i].items():
            if w >= 3 and s[i] == s[j]: par[find(i)] = find(j)
    dom = collections.defaultdict(list)
    for i in s: dom[find(i)].append(i)
    flips = 0
    for d, mem in sorted(dom.items(), key=lambda kv: len(kv[1])):
        ms = set(mem)
        delta = sum(w * s[i] * s[j] for i in mem for j, w in W[i].items() if j not in ms)
        if delta < 0:   # current alignment energy with the outside is negative -> flipping helps
            for i in mem: s[i] = -s[i]
            flips += 1
    viol = sum(abs(w) for i in W for j, w in W[i].items() if i < j and (w > 0) != (s[i] == s[j]))
    print(f"domain round {rnd_}: {len(dom)} domains, flips {flips}, violated {100 * viol / tot:.2f}%")
    if flips == 0: break
lab = {i: (0 if s[i] > 0 else 1) for i in s}
# low-evidence requests (|field| < 3) -> unknown
for i in list(lab):
    if abs(sum(w * s[j] for j, w in W[i].items())) < 3: lab[i] = -1
for i, r in enumerate(R): r["inst"] = lab.get(i, -1)
json.dump(D, open(sys.argv[2], "w"))
out = {}
for inst in (0, 1):
    e2 = sorted(t for i, r in enumerate(R) if r["inst"] == inst for t in r["ch"][1:])
    c2 = []; cur = [e2[0]]
    for t in e2[1:]:
        if t - cur[-1] > 0.006: c2.append(cur); cur = [t]
        else: cur.append(t)
    c2.append(cur)
    tc = [statistics.median(c) for c in c2]
    per = [1e3 * (b - a) for a, b in zip(tc, tc[1:])]
    short = sum(p < 15 for p in per)
    # B(t): requests of this instance whose decode window covers t
    wins = sorted((r["ch"][0], r["ch"][-1]) for r in R if r["inst"] == inst)
    starts = sorted(w[0] for w in wins); ends = sorted(w[1] for w in wins)
    import bisect
    S = []
    for k, (a, p) in enumerate(zip(tc, per)):
        B = bisect.bisect_right(starts, a) - bisect.bisect_right(ends, a)
        S.append((round(a, 4), B, B, round(p, 3), 0))
    out[inst] = S
    print(f"inst {inst}: requests {sum(r['inst'] == inst for r in R)}, clusters {len(c2)}, periods <15 ms {100 * short / len(per):.2f}%,"
          f" period p10/p50/p90 {sorted(per)[len(per)//10]:.1f}/{statistics.median(per):.1f}/{sorted(per)[9*len(per)//10]:.1f}")
print("unassigned", sum(r["inst"] == -1 for r in R))
json.dump(out, open(sys.argv[3], "w"))
