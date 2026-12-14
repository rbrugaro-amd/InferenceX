"""tl_report.py <k2_bench.json> [hot]: K2 timeline-build stage stamps (rank 0, per launch, per CTA; 100 MHz) -> per rows:
median over launches of each point's CTA median / max (us from the launch's first stamp)."""
import json, statistics as st, sys
d = json.load(open(sys.argv[1])); hot = int(sys.argv[2]) if len(sys.argv) > 2 else 896
NAMES = {0: "start", 1: "o_proj/AR", 2: "early", 13: "attnres->route", 10: "route", 11: "route table", 12: "latq",
         3: "ug", 16: "down", 4: "sdown", 5: "lnorm", 6: "up", 7: "end"}
ORDER = [0, 1, 2, 13, 10, 11, 12, 3, 16, 4, 5, 6, 7]
for r in d["results"]:
    if r.get("hot") != hot or "timeline" not in r: continue
    rows = []
    for tl in r["timeline"]:
        t0 = min(c[0] for c in tl if c[0])
        pts = {}
        for k in ORDER:
            v = [(c[k] - t0) / 100.0 for c in tl if c[k]]
            if v: pts[k] = (st.median(v), max(v), min(v), len(v))
        rows.append(pts)
    print(f"rows {r['rows']} hot {hot} distinct {r['distinct_mean']} timed {r['us_med']} us")
    for k in ORDER:
        vals = [p[k] for p in rows if k in p]
        if not vals: continue
        med = st.median(v[0] for v in vals); mx = st.median(v[1] for v in vals); mn = st.median(v[2] for v in vals)
        print(f"  {k:2d} {NAMES[k]:15s} CTAs {vals[0][3]:3d}  min {mn:7.1f}  med {med:7.1f}  max {mx:7.1f}")
