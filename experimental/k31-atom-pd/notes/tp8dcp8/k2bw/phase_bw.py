"""phase_bw.py <k2_bench.json> ...: K2's phases from a timeline build (rank 0, median over launches; us from the
launch's first stamp): pre-ug = latent in LDS (point 12, max over CTAs), ug = to the median CTA's ug end (point 3),
down = to the median down end (16), post = to the last CTA's end (7). ug / down TB/s = the union's w13 (+codes) / w2
(+codes) bytes over that phase."""
import json, statistics as st, sys
LAT, RI = 3584, 384
W13 = 2 * RI * LAT // 2 + 2 * RI * LAT // 32
W2 = LAT * RI // 2 + LAT * RI // 32
print(f"{'run':28s} {'hot':>4s} {'rows':>4s} {'U':>6s} {'us':>7s} | {'pre-ug':>6s} {'ug':>6s} {'down':>6s} {'post':>6s} | {'ug TB/s':>7s} {'dn TB/s':>7s}")
for f in sys.argv[1:]:
    d = json.load(open(f)); name = f.split('/')[-2][-28:]
    for r in d['results']:
        if 'timeline' not in r or 'hot' not in r: continue
        ph = []
        for tl in r['timeline']:
            t0 = min(c[0] for c in tl if c[0])
            g = lambda k, fn: fn([(c[k] - t0) / 100 for c in tl if c[k]])
            p12, p3, p16, p7 = g(12, max), g(3, st.median), g(16, st.median), g(7, max)
            ph.append((p12, p3 - p12, p16 - p3, p7 - p16, p7))
        m = [st.median(x[i] for x in ph) for i in range(5)]
        U = r['distinct_mean']
        print(f"{name:28s} {r['hot']:4d} {r['rows']:4d} {U:6.1f} {r['us_med']:7.1f} | {m[0]:6.1f} {m[1]:6.1f} {m[2]:6.1f} {m[3]:6.1f} | "
              f"{U * W13 / m[1] / 1e6:7.2f} {U * W2 / m[2] / 1e6:7.2f}")
