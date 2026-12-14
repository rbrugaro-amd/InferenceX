"""Idle gap before each continuation turn vs the cached share (stdlib).

usage: python3 -I gaps.py <profile_export.jsonl> [label]
gap = request_start(turn t) - request_end(turn t-1) of the same conversation.
"""
import json, sys, collections
path = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else path
conv = collections.defaultdict(list)
for line in open(path):
    d = json.loads(line); md, m = d["metadata"], d["metrics"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
        continue
    g = lambda k: (m.get(k) or {}).get("value")
    if g("input_sequence_length") is None:
        continue
    conv[md["conversation_id"]].append((md["turn_index"], md["request_start_ns"], md.get("request_end_ns") or md["request_start_ns"],
                                        g("input_sequence_length"), g("usage_prompt_cache_read_tokens") or 0))
B = [(0, 10), (10, 60), (60, 300), (300, 720), (720, 1560), (1560, 1e9)]
agg = collections.defaultdict(lambda: [0, 0, 0, 0])
for rs in conv.values():
    rs.sort()
    for a, b in zip(rs, rs[1:]):
        if b[0] != a[0] + 1 or b[3] < a[3]:
            continue
        gap = (b[1] - a[2]) / 1e9
        for lo, hi in B:
            if lo <= gap < hi:
                x = agg[(lo, hi)]; x[0] += 1; x[1] += b[3]; x[2] += b[3] - b[4]; x[3] += a[3]
print(f"== {label}")
for k in B:
    n, isl, comp, prev = agg[k]
    if n:
        print(f"  gap {k[0]:>5}-{k[1]:<5.0f}s  turns {n:5d}  prev-ISL {prev/1e6:7.1f}M  client computed {comp/1e6:6.2f}M ({comp/n:8,.0f}/turn)")
