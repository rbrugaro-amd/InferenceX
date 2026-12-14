#!/usr/bin/env python3
"""prefill_summary.py <prefill_cmp.json>: summary tables from prefill_cmp.py rows.
(1) per window: steps, wall, tokens, mean tokens a step, us/token, GPU idle share, share of wall in steps < 4K tokens,
    mean period of steps < 1.5K tokens (the per-step floor).
(2) per category, us per prompt token (wall-attributed) on full steps (>= 7K tokens) for ATOM P/D, ATOM standalone
    (ctx <= 140K) and vLLM (>= 17K tokens), and on small steps (< 4K tokens) for ATOM P/D. Stdlib only."""
import json, statistics, sys, collections
R = json.load(open(sys.argv[1]))
print("| window | steps | wall s | tokens | tok/step | us/token | GPU idle % | wall in steps <4K tok % | mean period of steps <1.5K tok (ms) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
groups = {"ATOM P/D +10/+30/+50": ["P10", "P30", "P50"], "ATOM standalone r4 (level 3)": ["S1", "S2", "S3"], "ATOM standalone r5-all (level 3)": ["R5a", "R5b"], "vLLM P/D": ["V"]}
for lab in list(R) + list(groups):
    rows = sum((R[l]["rows"] for l in groups[lab]), []) if lab in groups else R[lab]["rows"]
    P = sum(r["period"] for r in rows); T = sum(r["tokens"] for r in rows); I = sum(r["idle"] for r in rows)
    sm = [r for r in rows if r["tokens"] < 4096]; tiny = [r["period"] for r in rows if r["tokens"] < 1536]
    print(f"| {lab} | {len(rows)} | {P/1e3:.2f} | {T} | {T/len(rows):.0f} | {1e3*P/T:.1f} | {100*I/P:.1f} | "
          f"{100*sum(r['period'] for r in sm)/P:.0f} | {statistics.mean(tiny) if tiny else float('nan'):.0f} |")
sel = {"ATOM P/D full (>=7K tok)": [r for l in ("P10", "P30", "P50") for r in R[l]["rows"] if r["tokens"] >= 7000],
       "ATOM standalone r4 8K, ctx<=140K": [r for l in ("S1", "S2") for r in R[l]["rows"] if max(r["ctx"]) <= 140e3 and r["period"] < 400],
       "ATOM standalone r5 8K, ctx<=140K": [r for l in ("R5a", "R5b") for r in R[l]["rows"] if r["period"] < 400],
       "vLLM full (>=17K tok)": [r for r in R["V"]["rows"] if r["tokens"] >= 17000],
       "ATOM P/D small (<4K tok)": [r for l in ("P10", "P30", "P50") for r in R[l]["rows"] if r["tokens"] < 4096]}
cats = collections.Counter()
for v in sel.values():
    for r in v:
        for k, x in r["wall_ms"].items():
            cats[k] += x
print()
print("| us per prompt token (wall-attributed) | " + " | ".join(f"{k} (n={len(v)})" for k, v in sel.items()) + " |")
print("|---" + "|---:" * len(sel) + "|")
for c, _ in cats.most_common():
    print(f"| {c} | " + " | ".join(f"{1e3*sum(r['wall_ms'].get(c,0) for r in v)/sum(r['tokens'] for r in v):.2f}" for v in sel.values()) + " |")
for k in ("busy", "idle", "period"):
    print(f"| = {k} | " + " | ".join(f"{1e3*sum(r[k] for r in v)/sum(r['tokens'] for r in v):.2f}" for v in sel.values()) + " |")
print("| mean tokens a step | " + " | ".join(f"{statistics.mean(r['tokens'] for r in v):.0f}" for v in sel.values()) + " |")
print("| mean period ms | " + " | ".join(f"{statistics.mean(r['period'] for r in v):.0f}" for v in sel.values()) + " |")
print("| mean ctx a request (K tok, ATOM) | " + " | ".join(f"{statistics.mean(c for r in v for c in r['ctx'])/1e3:.0f}" if v[0]['ctx'] else "n/a" for v in sel.values()) + " |")
