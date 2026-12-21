"""rank_split.py <dir with dpN_tp0/ traces>: per DP rank, ms a verify step in the indexer (mqa_logits + radix top-k),
MegaMoE stage kernels (which spin until every rank's tokens arrive, so they absorb the wait for the slowest rank), and
the rest; plus the step wall. A rank with little indexer work waits longer inside MegaMoE."""
import collections, glob, gzip, json, os, re, statistics, sys
md = statistics.median
rows = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], "dp*_tp0")), key=lambda p: int(re.search(r"dp(\d+)", p)[1])):
    f = sorted(glob.glob(d + "/*.json.gz"))[-1]
    ev = [e for e in json.load(gzip.open(f))["traceEvents"] if e.get("cat") == "kernel" and "dur" in e]
    g = collections.defaultdict(list)
    for e in ev: g[(e.get("args") or {}).get("correlation")].append(e)
    big = [v for v in g.values() if len(v) >= 1000]
    vs = collections.Counter(len(v) for v in big).most_common(1)[0][0]
    st = sorted(min(e["ts"] for e in v) for v in big if len(v) == vs)
    t0, t1, n = st[0], st[-1], len(st) - 1
    acc = collections.Counter()
    for e in ev:
        if t0 <= e["ts"] < t1:
            nm = e["name"]
            k = "idx" if re.search(r"mqa_logits|radix_topk", nm) else "moe" if nm.startswith("megamoe") else "rest"
            acc[k] += e["dur"]
    moe = [e["dur"] for e in ev if t0 <= e["ts"] < t1 and e["name"].startswith("megamoe")]
    rows.append((os.path.basename(d), (t1 - t0) / n / 1e3, acc["idx"] / n / 1e3, acc["moe"] / n / 1e3, acc["rest"] / n / 1e3, md(moe), min(moe)))
print(f"{'rank':8s} {'step':>7s} {'indexer':>8s} {'megamoe':>8s} {'rest':>7s}  megamoe/launch p50 / min us")
for r in rows: print(f"{r[0]:8s} {r[1]:7.2f} {r[2]:8.2f} {r[3]:8.2f} {r[4]:7.2f}  {r[5]:7.1f} / {r[6]:6.1f}")
