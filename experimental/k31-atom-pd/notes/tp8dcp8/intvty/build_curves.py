#!/usr/bin/env python3
"""build_curves.py <lo_min> <hi_min> <out.json>: median unprofiled period per B for D1b and vLLM (same method as
step_curve.py) + the standalone GPU_MAX_HW_QUEUES=2 + #2604 deltas (TP8_DCP8_R12_GRAPH_SLOWDOWN, arm F vs off-full)."""
import bisect, collections, json, statistics, sys
lo, hi = float(sys.argv[1]) * 60, float(sys.argv[2]) * 60
def curve(rp, sp):
    R = json.load(open(rp))["rows"]; S = json.load(open(sp)); by = collections.defaultdict(list)
    for inst, rows in S.items():
        inst = int(inst); W = [(r["ch"][0], r["ch"][-1]) for r in R if r["inst"] == inst]
        st = sorted(w[0] for w in W); en = sorted(w[1] for w in W)
        bad = collections.Counter(); tot = collections.Counter()
        for t, _, _, p, _ in rows: tot[int(t // 60)] += 1; bad[int(t // 60)] += p < 15
        for t, _, _, p, _ in rows:
            if lo <= t < hi and 15 <= p <= 60 and bad[int(t // 60)] <= 0.02 * tot[int(t // 60)]:
                B = bisect.bisect_right(st, t) - bisect.bisect_right(en, t)
                if B >= 1: by[B].append(p)
    return {B: statistics.median(v) for B, v in by.items() if len(v) >= 30}
# standalone (off full, node 189) -> F (Q=2 + #2604) at B = 3 mod 4
F = {3: 19.76 - 21.41, 7: 24.27 - 26.25, 11: 27.86 - 29.85, 15: 31.45 - 33.77, 19: 34.25 - 36.50, 23: 37.88 - 39.84}
d = "out/"
json.dump(dict(atom=curve(d + "req_d1b.json", d + "steps_d1b.json"), vllm=curve(d + "req_vllm_inst.json", d + "steps_vllm.json"),
               f_delta=F), open(sys.argv[3], "w"), indent=0)
