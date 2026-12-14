#!/usr/bin/env python3
"""per_req.py <lo_min> <hi_min> <label>=<req.json>,<steps.json>,<AL> ...: what puts a request in the slow 10 % (per-request
ITL above the run's p90). Per request (decode window on its instance): mean B over the steps it decoded in, share of its
steps at B >= 17 and at B = 3 (mod 4), mean batch context (sum of ISL of the co-running requests), own ISL / OSL, TT2T
share, instance, start minute. Then: ITL by bins of each factor, the slow-10 % vs the rest, and a step-curve model
ITL_model = (TT2T + sum over its steps of curve(B)) / (osl - 1) with curve = this run's median period per B (R^2)."""
import bisect, collections, json, statistics, sys
lo, hi = float(sys.argv[1]) * 60, float(sys.argv[2]) * 60

def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p / 100 * len(v)))]

for spec in sys.argv[3:]:
    lab, paths = spec.split("=", 1); rp, sp, AL = paths.split(","); AL = float(AL)
    R = json.load(open(rp))["rows"]; S = json.load(open(sp))
    # per-instance step list with B and batch context from the client windows
    curve = collections.defaultdict(list); steps = {}
    for inst, rows in S.items():
        inst = int(inst); mine = [r for r in R if r["inst"] == inst]
        st = sorted((r["ch"][0], k) for k, r in enumerate(mine)); en = sorted((r["ch"][-1], k) for k, r in enumerate(mine))
        T = []; ok = []
        # sweep for B and context sum at each step time
        ev = sorted([(r["ch"][0], 1, r["isl"]) for r in mine] + [(r["ch"][-1], -1, r["isl"]) for r in mine])
        j = 0; B = 0; ctx = 0
        for t, _, _, p, _ in rows:
            while j < len(ev) and ev[j][0] <= t:
                B += ev[j][1]; ctx += ev[j][1] * ev[j][2]; j += 1
            T.append((t, B, ctx, p))
            if 15 <= p <= 60 and B >= 1: curve[B].append(p)
        steps[inst] = T
    cmed = {B: statistics.median(v) for B, v in curve.items() if len(v) >= 30}
    rows = []
    for r in R:
        if r["inst"] not in (0, 1) or not r["itl"] or r["osl"] < 3 or not (lo <= r["t0"] < hi):
            continue
        T = steps[r["inst"]]; ts = [x[0] for x in T]
        a = bisect.bisect_left(ts, r["ch"][1] - 0.002) if len(r["ch"]) > 1 else 0
        b = bisect.bisect_left(ts, r["ch"][-1] - 0.002)
        mine = [x for x in T[a:b] if 15 <= x[3] <= 60] or T[a:a + 1]
        if not mine: continue
        Bs = [x[1] for x in mine]
        pred = (r["tt2t"] + sum((cmed.get(x[1], x[3]) if 15 <= x[3] <= 60 else x[3]) for x in T[a:b])) / (r["osl"] - 1) if b > a else None
        rows.append(dict(itl=r["itl"], B=statistics.mean(Bs), b17=sum(x >= 17 for x in Bs) / len(Bs),
                         b3=sum(x % 4 == 3 for x in Bs) / len(Bs), ctx=statistics.mean(x[2] for x in mine) / 1e6,
                         isl=r["isl"], osl=r["osl"], tt2s=r["tt2t"] / (r["itl"] * (r["osl"] - 1)), inst=r["inst"],
                         minute=int(r["t0"] // 60), pred=pred))
    it = [x["itl"] for x in rows]; p90 = pct(it, 90); p50 = pct(it, 50)
    slow = [x for x in rows if x["itl"] > p90]; rest = [x for x in rows if x["itl"] <= p90]
    print(f"\n### {lab}: {len(rows)} requests (min {sys.argv[1]}-{sys.argv[2]}), ITL p50 {p50:.2f} p90 {p90:.2f} ms")
    print("| factor | slow 10 % mean | rest mean |\n|---|---:|---:|")
    for k, f in (("mean B while decoding", "B"), ("share of its steps at B >= 17", "b17"), ("share at B = 3 mod 4", "b3"),
                 ("batch context (M tokens, sum of co-running ISL)", "ctx"), ("own ISL (K)", "isl"), ("own OSL", "osl"),
                 ("TT2T share of decode time", "tt2s"), ("instance 1 share", "inst")):
        sc = 1e-3 if f == "isl" else 1
        print(f"| {k} | {sc * statistics.mean(x[f] for x in slow):.3f} | {sc * statistics.mean(x[f] for x in rest):.3f} |")
    def table(name, key, edges):
        print(f"\n{name}: | bin | n | ITL p50 | ITL p90 | share in slow 10 % |")
        for a, b in zip(edges, edges[1:]):
            v = [x for x in rows if a <= key(x) < b]
            if len(v) >= 20:
                print(f"  | {a}-{b} | {len(v)} | {statistics.median(x['itl'] for x in v):.2f} | {pct([x['itl'] for x in v], 90):.2f} | {100 * sum(x['itl'] > p90 for x in v) / len(v):.1f} % |")
    table("by mean B", lambda x: x["B"], [0, 6, 9, 11, 13, 15, 16.5, 18, 20, 25])
    table("by own OSL", lambda x: x["osl"], [3, 20, 50, 100, 200, 500, 1000, 2000, 5000, 100000])
    table("by own ISL (K)", lambda x: x["isl"] / 1e3, [0, 20, 50, 100, 200, 400, 800, 2000])
    table("by batch context (M)", lambda x: x["ctx"], [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 10])
    table("by instance", lambda x: x["inst"], [0, 1, 2])
    table("by 5-min bin of start", lambda x: x["minute"], list(range(0, 60, 5)))
    pr = [(x["itl"], x["pred"]) for x in rows if x["pred"]]
    my = statistics.mean(a for a, _ in pr); ss = sum((a - my) ** 2 for a, _ in pr); se = sum((a - b) ** 2 for a, b in pr)
    print(f"\nstep-curve model (period = this run's median at the step's B): R^2 {1 - se / ss:.3f}; model p50/p90 "
          f"{pct([b for _, b in pr], 50):.2f}/{pct([b for _, b in pr], 90):.2f} vs measured {p50:.2f}/{p90:.2f}")
    json.dump(rows, open(f"out/perreq_{lab}.json", "w"))
