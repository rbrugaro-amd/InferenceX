"""tl_ranges.py <k2_bench.json> [hot]: per rows, per CTA range, the median (over launches) of the range's median and
max stamp of each timeline point (us from the launch's first stamp)."""
import json, statistics as st, sys
d = json.load(open(sys.argv[1])); hot = int(sys.argv[2]) if len(sys.argv) > 2 else 896
RNG = {'0-55 attn': range(0, 56), '56-159 sgu': range(56, 160), '160-187 rtr': range(160, 188),
       '188-243 lat': range(188, 244), '244-255': range(244, 256)}
PTS = (1, 2, 13, 10, 11, 12, 3, 16, 4, 5, 6, 7)
for r in d['results']:
    if r.get('hot') != hot or 'timeline' not in r: continue
    print(f"rows {r['rows']}  {r['us_med']} us  distinct {r['distinct_mean']}   (median/max of the range)")
    for name, R in RNG.items():
        out = []
        for k in PTS:
            med, mx = [], []
            for tl in r['timeline']:
                t0 = min(c[0] for c in tl if c[0])
                v = [(tl[b][k] - t0) / 100 for b in R if tl[b][k]]
                if v: med.append(st.median(v)); mx.append(max(v))
            out.append(f"{k}:{st.median(med):5.1f}/{st.median(mx):5.1f}" if med else f"{k}:    -      ")
        print(f"  {name:12s}", ' '.join(out))
