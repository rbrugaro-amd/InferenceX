#!/usr/bin/env python3
"""attnres_breakdown.py <base_run> <new_run> [...]: plan item #9 A/B, 8K-step table per category, stdlib only.

Uses rowtail_comm/rowtail_breakdown.py's step selection (the run's longest-median-step rank-0 trace = the 136K profile,
steady 8K steps: span within 30% of the median, first two dropped) and its collective regex, and prints the median ms
of every trace_breakdown.py category per arm, plus the delta of each later arm against the first."""
import glob, json, os, statistics, sys, tempfile

sys.path.insert(0, "/shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/rowtail_comm")
sys.argv, _argv = sys.argv[:1], sys.argv[1:]  # rowtail_breakdown runs its table on import; give it nothing
import rowtail_breakdown as rb  # noqa: E402

tb = rb.tb


def steps_of(trace):
    out = tempfile.mktemp(suffix=".json")
    sys.stdout, saved = open(os.devnull, "w"), sys.stdout
    try:
        tb.main(trace, out)
    finally:
        sys.stdout = saved
    res = json.load(open(out))
    os.unlink(out)
    steps = res["steps"][2:]
    if len(steps) < 3:
        return None
    med = statistics.median(s["gpu_span_ms"] for s in steps)
    return [s for s in steps if abs(s["gpu_span_ms"] - med) < 0.3 * med]


def arm(run):
    traces = sorted(glob.glob(f"{run}/solo0/torch_prof/rank_0/*.json.gz") + glob.glob(f"{run}/solo0/torch_prof/*rank0*.json.gz"))
    best = None
    for t in traces:
        st = steps_of(t)
        if st and (best is None or statistics.median(s["gpu_span_ms"] for s in st) > best[0]):
            best = (statistics.median(s["gpu_span_ms"] for s in st), st, t)
    if best is None:
        return None
    _, st, t = best
    cats = sorted({c for s in st for c in s["cat_ms"]})
    row = {"span": statistics.median(s["gpu_span_ms"] for s in st)}
    for c in cats:
        row[c] = statistics.median(s["cat_ms"].get(c, 0.0) for s in st)
    row["Comm (all)"] = statistics.median(sum(v for k, v in s["cat_ms"].items() if k.startswith("Comm")) for s in st)
    return os.path.basename(run.rstrip("/")), len(st), os.path.basename(t), row


arms = [a for a in map(arm, _argv) if a]
if not arms:
    sys.exit("no traces")
keys = ["span", "Comm (all)"] + sorted({k for a in arms for k in a[3] if k not in ("span", "Comm (all)")})
for name, n, t, _ in arms:
    print(f"# {name}: {n} steady steps, {t}")
print(f"{'category (median ms per 8K step)':45s}" + "".join(f"{a[0][-24:]:>26s}" for a in arms) + "   delta vs first")
base = arms[0][3]
for k in keys:
    vals = [a[3].get(k, 0.0) for a in arms]
    d = "  ".join(f"{v - base.get(k, 0.0):+7.1f}" for v in vals[1:])
    print(f"{k[:45]:45s}" + "".join(f"{v:26.1f}" for v in vals) + f"   {d}")
s0 = base["span"]
for a in arms[1:]:
    print(f"{a[0]}: span {100 * (a[3]['span'] / s0 - 1):+.2f}% vs {arms[0][0]}")
