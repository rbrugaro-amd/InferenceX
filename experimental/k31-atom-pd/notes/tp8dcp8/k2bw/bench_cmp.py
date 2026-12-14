"""bench_cmp.py <run_dir> ...: k2_bench.json results side by side: per (hot, rows) the K2 launch median (us), its
p10/p90, the distinct experts, VGPRs / scratch of the build, and the delta against the first run that has that point."""
import json, os, sys
runs = []
for rd in sys.argv[1:]:
    f = os.path.join(rd, "k2_bench.json")
    if os.path.exists(f):
        runs.append((os.path.basename(rd).split("_k2bw-")[-1], [r for r in json.load(open(f))["results"] if "hot" in r]))
base = {}
for name, res in runs:
    for r in res:
        base.setdefault((r["hot"], r["rows"]), (name, r["us_med"]))
print(f"{'run':10s} {'hot':>4s} {'rows':>4s} {'U':>6s} {'us_med':>7s} {'p10':>7s} {'p90':>7s} {'vgpr':>4s} {'scr':>4s}  delta vs")
for name, res in runs:
    for r in sorted(res, key=lambda r: (-r["hot"], r["rows"])):
        b = base[(r["hot"], r["rows"])]
        rs = r.get("res")
        vg = rs[0]["vgpr"] if isinstance(rs, list) and rs else "-"
        sc = rs[0]["scratch"] if isinstance(rs, list) and rs else "-"
        d = "" if b[0] == name else f"{r['us_med'] - b[1]:+7.1f} ({(r['us_med'] / b[1] - 1) * 100:+5.1f}%) vs {b[0]}"
        print(f"{name:10s} {r['hot']:4d} {r['rows']:4d} {r['distinct_mean']:6.1f} {r['us_med']:7.1f} {r['us_p10']:7.1f} {r['us_p90']:7.1f} {vg!s:>4s} {sc!s:>4s}  {d}")
