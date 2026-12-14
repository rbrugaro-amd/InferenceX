#!/usr/bin/env python3
"""report.py: tables for the standalone decode step-time bench (stdlib only).

  report.py arm <arm_dir>
      One row per measured B (b<B>.json; r<rep>_b<B>.json for repeats): server step p50 / IQR / n, the median engine
      phases, FWD-PROF gpu time, client cluster and chunk-rate steps, AL, TTFT, flags. Writes <arm_dir>/summary.txt
      and summary.json.

  report.py compare [--base ARM] [--src server|client] <run_dir|arm_dir> ...
      ms/step p50 per B per arm, +-ci = 1.58 x IQR / sqrt(n) (the notched-box 95% interval of a median over n steps:
      step-to-step noise only; arm-to-arm restart noise is larger, measure it with a repeated baseline arm), and the
      delta vs the base arm (default: the first arm). '*' marks a delta whose intervals do not overlap.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys


def load(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


def results(arm_dir):
    """{B: [result, ...]} over b<B>.json and r<n>_b<B>.json (profiled runs excluded)."""
    by = {}
    for f in glob.glob(os.path.join(arm_dir, "bench", "*b*.json")):
        m = re.fullmatch(r"(?:r\d+_)?b(\d+)\.json", os.path.basename(f))
        d = load(f) if m else None
        if d and "profiled" not in d.get("flags", []):
            by.setdefault(int(m.group(1)), []).append(d)
    return dict(sorted(by.items()))


def pick(d, src):
    s = (d.get("server" if src == "server" else "client") or {}).get("period_ms") or {}
    return s if s.get("n") else None


def merged(ds, src):
    """Median of the per-run p50s, the widest IQR and the summed n over repeats of one B."""
    ss = [s for s in (pick(d, src) for d in ds) if s]
    if not ss:
        return None
    p50 = sorted(s["p50"] for s in ss)[len(ss) // 2]
    return {"p50": p50, "iqr": max(s["iqr"] for s in ss), "n": sum(s["n"] for s in ss), "reps": len(ss),
            "spread": round(max(s["p50"] for s in ss) - min(s["p50"] for s in ss), 3)}


def arm(arm_dir):
    rows = []
    plan = load(os.path.join(arm_dir, "plan.json")) or {}
    b = plan.get("bench", {})
    gsm = ""
    try:
        gsm = open(os.path.join(arm_dir, "gsm8k.log")).read().strip().splitlines()[-1]
    except Exception:  # noqa: BLE001
        pass
    out = [f"== {os.path.basename(arm_dir.rstrip('/'))}: atom {b.get('atom_src')}, env '{b.get('arm_env')}', "
           f"connector {b.get('connector')}", f"   {gsm}" if gsm else "   gsm8k: not run",
           "   B  srv_p50  srv_iqr  srv_n | sched  fwd  poll  post  gap | gpu_p50 gpuidle | cli_p50 cli_iqr cli_n "
           "rate_ms |   AL  ALn | ttft_max reps flags"]
    for B, ds in results(arm_dir).items():
        for d in ds:
            sv, cl = d.get("server") or {}, d.get("client") or {}
            s, c = sv.get("period_ms") or {}, cl.get("period_ms") or {}
            ph = sv.get("phase_p50_ms") or {}
            fw = sv.get("fwd") or {}
            ttft = max([t for t in d.get("ttft_s", []) if t is not None] or [0])
            out.append(
                f"  {B:2d}  {s.get('p50', float('nan')):7.2f}  {s.get('iqr', float('nan')):7.2f}  {s.get('n', 0):5d} | "
                f"{ph.get('sched_ms', float('nan')):5.1f} {ph.get('fwd_ms', float('nan')):5.1f} "
                f"{ph.get('poll_ms', float('nan')):5.1f} {ph.get('post_ms', float('nan')):5.1f} "
                f"{ph.get('gap_ms', float('nan')):4.1f} | {fw.get('gpu_ms', {}).get('p50', float('nan')):7.2f} "
                f"{fw.get('gpu_idle_before_ms', {}).get('p50', float('nan')):7.2f} | "
                f"{c.get('p50', float('nan')):7.2f} {c.get('iqr', float('nan')):7.2f} {c.get('n', 0):5d} "
                f"{cl.get('rate_step_ms') or float('nan'):7.2f} | {sv.get('al') or float('nan'):4.2f} "
                f"{sv.get('al_lines', 0):4d} | {ttft:7.1f} {len(ds):4d} {'; '.join(d.get('flags', []))}")
            rows.append({"B": B, "server": s, "client": c, "rate_step_ms": cl.get("rate_step_ms"), "al": sv.get("al"),
                         "phases": ph, "gpu_ms": fw.get("gpu_ms"), "flags": d.get("flags", [])})
    text = "\n".join(out)
    open(os.path.join(arm_dir, "summary.txt"), "w").write(text + "\n")
    json.dump({"arm": b.get("arm"), "bench": b, "rows": rows}, open(os.path.join(arm_dir, "summary.json"), "w"), indent=1)
    print(text)


def arm_dirs(paths):
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "plan.json")) and os.path.isdir(os.path.join(p, "bench")):
            out.append(p)
        else:
            out += sorted(d for d in glob.glob(os.path.join(p, "arm*_*")) if os.path.isdir(os.path.join(d, "bench")))
    return out


def compare(a):
    arms = {}
    for d in arm_dirs(a.paths):
        name = ((load(os.path.join(d, "plan.json")) or {}).get("bench") or {}).get("arm") or os.path.basename(d)
        key = name if name not in arms else f"{name}@{os.path.basename(os.path.dirname(d.rstrip('/')))}"
        arms[key] = {B: merged(ds, a.src) for B, ds in results(d).items()}
    if not arms:
        sys.exit("report.py: no arm dirs with results")
    base = a.base or next(iter(arms))
    if base not in arms:
        sys.exit(f"report.py: base arm {base!r} not in {list(arms)}")
    Bs = sorted({B for v in arms.values() for B in v})
    ci = lambda m: 1.58 * m["iqr"] / math.sqrt(m["n"]) if m and m["n"] else float("nan")  # noqa: E731
    print(f"ms/step p50 +- ci ({a.src} source), delta vs {base}")
    print(f"{'B':>3} " + " ".join(f"{n:>24}" for n in arms))
    for B in Bs:
        cells = []
        b0 = arms[base].get(B)
        for n, v in arms.items():
            m = v.get(B)
            if not m:
                cells.append(f"{'-':>24}")
                continue
            cell = f"{m['p50']:6.2f}+-{ci(m):4.2f}"
            if n != base and b0:
                d = m["p50"] - b0["p50"]
                sig = "*" if abs(d) > ci(m) + ci(b0) else " "
                cell += f" {d:+6.2f}({100 * d / b0['p50']:+5.1f}%){sig}"
            if m.get("reps", 1) > 1:
                cell += f" r{m['reps']}~{m['spread']}"
            cells.append(f"{cell:>24}")
        print(f"{B:3d} " + " ".join(cells))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("arm")
    s.add_argument("arm_dir")
    c = sub.add_parser("compare")
    c.add_argument("--base")
    c.add_argument("--src", choices=("server", "client"), default="server")
    c.add_argument("paths", nargs="+")
    a = p.parse_args()
    arm(a.arm_dir) if a.cmd == "arm" else compare(a)


if __name__ == "__main__":
    main()
