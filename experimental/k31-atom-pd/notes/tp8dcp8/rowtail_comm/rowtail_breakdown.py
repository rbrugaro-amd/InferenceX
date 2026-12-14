#!/usr/bin/env python3
"""rowtail_breakdown.py <run_dir>...: per-arm 8K-step summary of the row-tail A/B (ab_arms.sh) from each run's rank-0
torch-profiler trace (solo0/torch_prof/rank_0/*.json.gz), stdlib only.

Wraps driver/ppbench/trace_breakdown.py, whose collective regex predates the aiter row-tail kernels: it adds the FlyDSL
Lamport RS/AG (`quick_rs_ag_*`, aiter#9522), the QuickReduce reduce-scatter (`QuickReduceScatter`, #8968) and the custom
all-reduce communicator's reduce-scatter / all-gather kernels. Steps are the profile's: GPU span of each
`ATOM::run_model`; the table keeps the steady 8K steps (span within 30% of the median, first two dropped).
Columns: median span ms, comm ms (all collectives, incl. 3 all-reduces of layer 0 and the DCP gathers), and the
per-family comm split. Reference (NCCL, 0420Z solo-graphs): span 396.2 ms short / 418.6 ~115K, row-tail comm ~139 ms."""
import glob, json, os, re, statistics, sys, tempfile

sys.path.insert(0, "/shared_nfs/rbrugaro/infx_k31_atom/driver/ppbench")
import trace_breakdown as tb  # noqa: E402

tb.COMM = re.compile(tb.COMM.pattern + r"|quick_rs_ag|QuickReduceScatter|reduce_scatter|all_gather_reg|all_gather_unreg"
                     r"|cross_device|custom_ar", re.I)
FAMILY = [("fly", r"quick_rs_ag"), ("qr", r"QuickReduceScatter|quick_?reduce|twoshot"), ("ca", r"cross_device|custom|_reg\b|unreg"),
          ("nccl", r"nccl|rccl")]


def summarize(trace):
    out = tempfile.mktemp(suffix=".json")
    sys.stdout, saved = open(os.devnull, "w"), sys.stdout
    try:
        tb.main(trace, out)
    finally:
        sys.stdout = saved
    res = json.load(open(out)); os.unlink(out)
    steps = res["steps"][2:]
    if len(steps) < 3:
        return None
    med = statistics.median(s["gpu_span_ms"] for s in steps)
    steady = [s for s in steps if abs(s["gpu_span_ms"] - med) < 0.3 * med]
    comm = statistics.median(sum(v for k, v in s["cat_ms"].items() if k.startswith("Comm")) for s in steady)
    fam = {}
    for cat, name, t in [(r[0], r[1], r[2]) for r in res["top_kernels"]]:
        if not cat.startswith("Comm"):
            continue
        f = next((f for f, rx in FAMILY if re.search(rx, name, re.I)), "other")
        fam[f] = fam.get(f, 0.0) + t
    tot = sum(fam.values()) or 1.0
    return dict(trace=os.path.basename(trace), steps=len(steady), span_ms=round(med, 1), comm_ms=round(comm, 1),
                comm_family_share={k: round(v / tot, 2) for k, v in sorted(fam.items(), key=lambda x: -x[1])})


def one(run):
    """The run's prefill-profile trace: of its rank-0 traces, the one with the longest median step (the 8K-chunk
    long-prompt profile; warm-up, P1 and decode traces have shorter steps)."""
    traces = sorted(glob.glob(f"{run}/solo0/torch_prof/rank_0/*.json.gz") + glob.glob(f"{run}/solo0/torch_prof/*rank0*.json.gz"))
    best = None
    for t in traces:
        r = summarize(t)
        if r and (best is None or r["span_ms"] > best["span_ms"]):
            best = r
    if best:
        best["run"] = os.path.basename(run.rstrip("/"))
    return best


rows = [r for r in map(one, sys.argv[1:]) if r]
base = next((r for r in rows if "nccl" in r["run"] and "ovl" not in r["run"]), None)
for r in rows:
    d = "" if base is None else f"  {100 * (r['span_ms'] / base['span_ms'] - 1):+.1f}% span vs {base['run']}"
    print(f"{r['run']:60s} steps {r['steps']:3d}  span {r['span_ms']:6.1f} ms  comm {r['comm_ms']:6.1f} ms  {r['comm_family_share']}{d}")
