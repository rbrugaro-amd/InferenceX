"""Summarize AITER_MOE_ROUTING_DUMP captures (one JSON line per fused_moe call, prefill chunks).

usage: python3 analyze_routing.py <dump prefix or dir> [--min-m 1024]
Per token bucket (next power of two of M): calls, experts by 128-row sort blocks, and the share of
experts whose rows fall in (128, 192] (the `_mb2` t192 pair tile covers them in one tile) vs
1-block and >192-row experts (t192 runs them as solo tiles, slower than the plain kernel).
Rule of thumb from the 2026-12-09 node-040 runs: t192 wins at uniform 8192 (≈95% of experts in
(128,192]: -12.8% stage 1) and loses at skew 2.0 (mostly 1-block experts: +31%).
"""
import collections
import glob
import json
import os
import sys

src = sys.argv[1]
min_m = int(sys.argv[sys.argv.index("--min-m") + 1]) if "--min-m" in sys.argv else 1024
files = glob.glob(os.path.join(src, "*.jsonl")) if os.path.isdir(src) else glob.glob(src + "*.jsonl")
agg = collections.defaultdict(lambda: {"calls": 0, "blocks": collections.Counter(), "rows32": collections.Counter()})
for f in files:
    for line in open(f):
        r = json.loads(line)
        if r["M"] < min_m:
            continue
        b = 1 << (r["M"] - 1).bit_length()
        a = agg[b]
        a["calls"] += 1
        for i, n in enumerate(r["blocks_hist"]):
            a["blocks"][i] += n
        for i, n in enumerate(r["rows_hist32"]):
            a["rows32"][i] += n
print(f"{len(files)} files")
for b in sorted(agg):
    a = agg[b]
    active = sum(n for i, n in a["blocks"].items() if i > 0)
    pair = a["rows32"][4] + a["rows32"][5]  # 128..191 rows (128 itself is 1 block; ~exact)
    one = a["blocks"][1]
    big = active - one - pair
    top = sorted(((i, n) for i, n in a["blocks"].items() if i > 0), key=lambda x: x[0])
    print(f"bucket {b}: {a['calls']} calls; active experts/call {active / a['calls']:.0f}; "
          f"1-block {one / active:.1%}, 129-191 rows {pair / active:.1%}, larger {big / active:.1%}; "
          f"blocks/expert hist (blocks:experts per call) {[(i, round(n / a['calls'], 1)) for i, n in top[:12]]}")
print("t192 candidate if '129-191 rows' >~ 80% in the bucket that carries most prefill tokens (8192).")
