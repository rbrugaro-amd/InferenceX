#!/usr/bin/env python3
"""cmp_split.py [--sum] <label>=<step_split.json>@<B[,B..]>[:normal|:nostall] ...: markdown table, median ms per step
of step_split.py's blocks (wall-attributed by default, kernel-duration sums with --sum), the idle split, the
rank-wait (sync) time and the per-layer block times, one column per selection.
  :normal   steps with sync < 0.3 ms and no host-paced prep (vLLM profiler stalls dropped)
  :nostall  steps with no host-paced prep; the rank wait stays in 'Comm' and is listed as its own row
'compute step' = busy - sync + in-verify idle + between-step idle. Stdlib only."""
import json, statistics, sys
CATS = ["MoE block", "DSA/MLA attention", "KDA", "Norm / AttnRes / quant", "Dense GEMM", "Comm: TP all-reduce",
        "Comm: fused AR+AttnRes+RMSNorm (vLLM)", "Comm: DCP gathers", "LM head + vocab", "Drafter",
        "Sampling / rejection / prep"]
key = "sum_ms" if "--sum" in sys.argv else "wall_ms"
cols = []
for arg in [a for a in sys.argv[1:] if not a.startswith("--")]:
    lab, rest = arg.split("=", 1); path, spec = rest.rsplit("@", 1); mode = None
    if ":" in spec:
        spec, mode = spec.split(":")
    bs = [int(x) for x in spec.split(",")]
    rows = [r for r in json.load(open(path))["rows"] if r["b"] in bs and r.get("ctx", 0) == 0]
    if mode == "normal":
        rows = [r for r in rows if r["sync_ms"] < 0.3 and not r["host_stall"]]
    elif mode == "nostall":
        rows = [r for r in rows if not r["host_stall"]]
    md = lambda f: statistics.median(f(r) for r in rows)
    c = {k: md(lambda r: r[key].get(k, 0)) for k in CATS}
    c["= GPU busy"] = md(lambda r: r["busy"])
    c["of which rank wait in collectives (sync)"] = md(lambda r: r["sync_ms"])
    c["idle inside the verify forward"] = md(lambda r: r["idle_in_verify"])
    c["idle between steps"] = md(lambda r: r["idle_between"])
    c["period (as traced)"] = md(lambda r: r["period"])
    c["compute step (busy - sync + idle)"] = md(lambda r: r["busy"] - r["sync_ms"] + r["idle_in_verify"] + r["idle_between"])
    c["GPU-busy fraction of the compute step"] = md(lambda r: (r["busy"] - r["sync_ms"]) / (r["busy"] - r["sync_ms"] + r["idle_in_verify"] + r["idle_between"]))
    for lk in ("KDA attn", "KDA moe", "DSA attn", "DSA moe"):
        c["layers: " + lk + " (ms a step)"] = md(lambda r: r["layers"]["ms"].get(lk, 0))
    c["per KDA layer (us)"] = md(lambda r: (r["layers"]["ms"].get("KDA attn", 0) + r["layers"]["ms"].get("KDA moe", 0)) / max(1, r["layers"]["n"].get("KDA", 1))) * 1e3
    c["per DSA layer (us)"] = md(lambda r: (r["layers"]["ms"].get("DSA attn", 0) + r["layers"]["ms"].get("DSA moe", 0)) / max(1, r["layers"]["n"].get("DSA", 1))) * 1e3
    c["steps"] = len(rows)
    cols.append((lab, c))
print(f"| ms per step, median ({'kernel sums' if key == 'sum_ms' else 'wall-attributed'}) | " + " | ".join(l for l, _ in cols) + " |")
print("|---" + "|---:" * len(cols) + "|")
for k in cols[0][1]:
    fmt = (lambda v: f"{v:.0f}") if (k.endswith("(us)") or k == "steps") else (lambda v: f"{v:.2f}")
    print(f"| {k} | " + " | ".join(fmt(c[k]) for _, c in cols) + " |")
