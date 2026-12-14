#!/usr/bin/env python3
"""acc_report.py <run_dir> [...]: per arm / tag, acceptance length, P(accept >= i), conditional per-position rates and
the step p50, from bench/*.json (ATOM run_matrix arms) or <run>/*.json (vllm_bench)."""
import glob, json, os, sys
print(f"{'arm':14s} {'tag':14s} {'AL':>6s} {'lines':>5s}  {'P(acc>=1..4)':30s} {'P(acc i | acc i-1)':30s} {'step':>7s}")
for run in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(run, "arm*", "bench", "*.json"))) or sorted(glob.glob(os.path.join(run, "b*_t*.json")))
    for f in files:
        tag = os.path.basename(f)[:-5]
        if tag in ("pwarm", "dwarm") or tag.startswith("prof"):
            continue
        arm = os.path.basename(os.path.dirname(os.path.dirname(f))).split("_", 1)[-1] if "/bench/" in f else "vllm"
        d = json.load(open(f)); s = d.get("server", {}); c = d.get("client", {}).get("period_ms", {})
        ge = " ".join(f"{x:.3f}" for x in (s.get("accept_ge_i") or []))
        cd = " ".join(f"{x:.3f}" for x in (s.get("accept_cond_i") or []))
        print(f"{arm:14s} {tag:14s} {s.get('al') or 0:6.3f} {s.get('al_lines') or 0:5d}  {ge:30s} {cd:30s} {c.get('p50') or 0:7.2f}")
