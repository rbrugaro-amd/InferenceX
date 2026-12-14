import json, sys, statistics as st
from collections import defaultdict
run = sys.argv[1]
recs = []
for line in open(run + "/results/conc_64/aiperf_artifacts/profile_export.jsonl"):
    r = json.loads(line); md, mt = r["metadata"], r["metrics"]
    if "usage_prompt_tokens" not in mt: continue
    recs.append(dict(conv=md["conversation_id"], turn=md["turn_index"], start=md["request_start_ns"]/1e9,
        isl=int(mt["usage_prompt_tokens"]["value"]), osl=int(mt.get("usage_completion_tokens",{}).get("value",0)),
        phase=md["benchmark_phase"], kind=md.get("source_kind")))
prev = {}
byconv = defaultdict(list)
for r in sorted(recs, key=lambda r: r["start"]): byconv[r["conv"]].append(r)
rows = json.load(open(run + "/analysis/ttft_rows.json"))
key = {(round(x["start"], 3), x["isl"]): x for x in rows}
agg = defaultdict(float); n = defaultdict(int)
for conv, lst in byconv.items():
    for i, r in enumerate(lst):
        x = key.get((round(r["start"], 3), r["isl"]))
        if x is None: continue
        if i == 0:
            c = "first_in_conv"
            delta = r["isl"]; prevout = 0
        else:
            p = lst[i-1]
            delta = r["isl"] - p["isl"]; prevout = p["osl"]
            c = "later"
            if delta < 0: c = "later_shrunk"
        n[c] += 1
        agg[c+"_isl"] += r["isl"]; agg[c+"_computed"] += x["computed"]; agg[c+"_delta"] += max(0, delta)
        agg[c+"_prevout"] += prevout
        agg[c+"_excess"] += max(0, x["computed"] - max(0, delta))
        if c == "later" and x["cached"] < 0.5 * (r["isl"] - delta): n["later_bigmiss"] += 1; agg["later_bigmiss_computed"] += x["computed"]; agg["later_bigmiss_excess"] += x["computed"] - delta
        if c == "first_in_conv" and x["cached"] == 0: n["first_zero"] += 1
        agg[c+"_ttft"] += x["ttft"]
for k in sorted(n): print(k, n[k])
for k in sorted(agg): print(k, f"{agg[k]:.4g}")
tot = sum(x["computed"] for x in rows); print("total computed", tot, "isl", sum(x["isl"] for x in rows))
# gap since previous turn end for big misses vs hits
import math
ends = {}
gaps_big, gaps_ok = [], []
recs_by = {}
for line in open(run + "/results/conc_64/aiperf_artifacts/profile_export.jsonl"):
    r = json.loads(line); md = r["metadata"]
    recs_by[(md["conversation_id"], md["turn_index"])] = (md["request_start_ns"]/1e9, md["request_end_ns"]/1e9)
big_detail = []
for conv, lst in byconv.items():
    for i, r in enumerate(lst):
        if i == 0: continue
        x = key.get((round(r["start"], 3), r["isl"]))
        if x is None: continue
        p = lst[i-1]
        pe = recs_by[(conv, p["turn"])][1]
        g = r["start"] - pe
        delta = r["isl"] - p["isl"]
        if delta < 0: continue
        if x["cached"] < 0.5 * p["isl"]:
            gaps_big.append(g); big_detail.append((g, r["isl"], x["cached"], x["computed"], x["ttft"], r["kind"]))
        else: gaps_ok.append(g)
def q(xs, p): xs = sorted(xs); return xs[int(p*(len(xs)-1))]
print("gap big-miss n", len(gaps_big), "p10/p50/p90", q(gaps_big,.1), q(gaps_big,.5), q(gaps_big,.9))
print("gap hit n", len(gaps_ok), "p10/p50/p90/p99", q(gaps_ok,.1), q(gaps_ok,.5), q(gaps_ok,.9), q(gaps_ok,.99))
print("hit-turns with gap>300s:", sum(1 for g in gaps_ok if g > 300), " big-miss with gap>300s:", sum(1 for g in gaps_big if g > 300))
print("big-miss isl mean", st.fmean(b[1] for b in big_detail), "ttft mean", st.fmean(b[4] for b in big_detail), "kinds", {k: sum(1 for b in big_detail if b[5]==k) for k in set(b[5] for b in big_detail)})
print("big-miss with partial cache>0:", sum(1 for b in big_detail if b[2] > 0))
bins = [0, 60, 290, 310, 600, 1200, 1e9]
cnt = defaultdict(lambda: [0, 0, 0.0, 0.0])
for conv, lst in byconv.items():
    for i, r in enumerate(lst):
        if i == 0: continue
        x = key.get((round(r["start"], 3), r["isl"]))
        if x is None: continue
        p = lst[i-1]; g = r["start"] - recs_by[(conv, p["turn"])][1]
        b = next(j for j in range(len(bins)-1) if bins[j] <= g < bins[j+1])
        c = cnt[b]; c[0] += 1; c[1] += x["cached"] < 0.5 * p["isl"]; c[2] += x["computed"]; c[3] += max(0, x["computed"] - max(0, r["isl"] - p["isl"]))
for b in sorted(cnt): print(f"gap {bins[b]}-{bins[b+1]}s: turns {cnt[b][0]} bigmiss {cnt[b][1]} computed {cnt[b][2]/1e6:.1f}M excess {cnt[b][3]/1e6:.1f}M")
