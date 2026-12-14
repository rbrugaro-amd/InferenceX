#!/usr/bin/env python3
"""dist.py <req_*.json> ...: per-request ITL / interactivity distribution (InferenceX definition: intvty pX = 1 / pX of
per-request aiperf ITL), chunks per token, and per-request decode-time decomposition: ITL x (osl-1) = TT2T + rest."""
import json, statistics, sys

def pct(v, p):
    v = sorted(v); k = (len(v) - 1) * p / 100; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

for path in sys.argv[1:]:
    R = json.load(open(path))["rows"]
    it = [r["itl"] for r in R if r["itl"]]
    osl = [r["osl"] for r in R]
    print(f"== {path.split('/')[-1]} n={len(R)} with ITL {len(it)}")
    print("  ITL ms p10/p25/p50/p75/p90/p95/p99: " + "/".join(f"{pct(it, p):.2f}" for p in (10, 25, 50, 75, 90, 95, 99)),
          f"| intvty p50 {1e3 / pct(it, 50):.1f} p90 {1e3 / pct(it, 90):.2f} | mean ITL {statistics.mean(it):.2f}",
          f"| token-weighted ITL {sum(r['itl'] * (r['osl'] - 1) for r in R if r['itl']) / sum(r['osl'] - 1 for r in R if r['itl']):.2f}")
    ch = sum(len(r["ch"]) for r in R); tok = sum(osl)
    print(f"  chunks/token {ch / tok:.3f}; osl p10/p50/p90 {pct(osl, 10):.0f}/{pct(osl, 50):.0f}/{pct(osl, 90):.0f};",
          f"share osl<50: {100 * sum(o < 50 for o in osl) / len(osl):.1f}% <200: {100 * sum(o < 200 for o in osl) / len(osl):.1f}%")
    # steady part: median inter-chunk gap (step period) and tokens per chunk
    tt2 = [r["tt2t"] for r in R if r["tt2t"] is not None and r["itl"]]
    print(f"  TT2T ms p50/p90 {pct(tt2, 50):.0f}/{pct(tt2, 90):.0f}")
