#!/usr/bin/env python3
"""steps_from_chunks.py <req_atom.json> <out.json> [gap_ms=6]: reconstruct every ATOM decode step on each instance from
the client's chunk arrival times (ATOM streams one chunk per decode step: 0.297 chunks/token = 1/3.36). All chunks of one
instance are pooled and split into clusters where consecutive arrivals are > gap_ms apart; a cluster = one step, its size
= B (requests that got a chunk), its period = time to the next cluster. The first chunk of each request (the prefill's
token) is excluded. Unprofiled, every step of the hour. Prints cluster-size sanity and step period by B."""
import collections, json, statistics, sys
R = json.load(open(sys.argv[1]))["rows"]; gap = float(sys.argv[3]) / 1e3 if len(sys.argv) > 3 else 0.006
out = {}
for inst in (0, 1):
    ev = []
    for i, r in enumerate(R):
        if r["inst"] == inst:
            ev += [(t, i) for t in r["ch"][1:]]
    ev.sort()
    steps = []; cur = [ev[0]]
    for e in ev[1:]:
        if e[0] - cur[-1][0] > gap:
            steps.append(cur); cur = [e]
        else:
            cur.append(e)
    steps.append(cur)
    S = []
    for a, b in zip(steps, steps[1:]):
        ta = statistics.median(x[0] for x in a); tb = statistics.median(x[0] for x in b)
        ids = [x[1] for x in a]
        S.append((round(ta, 4), len(a), len(set(ids)), round(1e3 * (tb - ta), 3), round(1e3 * (a[-1][0] - a[0][0]), 3)))
    out[inst] = S
    spans = [s[4] for s in S]; dup = sum(s[1] != s[2] for s in S)
    print(f"inst {inst}: {len(ev)} chunks -> {len(S)} steps; cluster span p50/p99 {statistics.median(spans):.2f}/"
          f"{sorted(spans)[int(.99 * len(spans))]:.2f} ms; clusters with a repeated request {dup} ({100 * dup / len(S):.2f}%)")
json.dump(out, open(sys.argv[2], "w"))
