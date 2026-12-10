"""analyze.py <run_dir> [<run_dir> ...]: per bench phase, the prefill's [STEP-PROF] / [FWD-PROF] / [PD-SEND-PROF] lines
(ATOM_STEP_PROFILE=1) split by whether the step ran a final chunk. Prints a table and writes <run_dir>/bench/analysis.json.

Step wall = engine step_ms + gap_ms (back-to-back loop time). GPU = TP0 forward GPU time, idle = TP0 GPU idle before the
forward. "after final" = the forward that follows a forward with a final chunk (where an undeferred producer's host
sync shows up)."""
import json, os, re, statistics, sys
from pathlib import Path

KV = re.compile(r"(\w+)=([-\d.]+)")


def parse(log, tag):
    out = []
    for line in open(log, errors="replace"):
        i = line.find(tag)
        if i < 0:
            continue
        out.append({k: float(v) for k, v in KV.findall(line[i + len(tag):])})
    return out


def mean(xs):
    return round(statistics.fmean(xs), 1) if xs else None


def summarize(steps, fwds, sends, t0, t1):
    st = [s for s in steps if t0 <= s["t"] <= t1]
    fw = [f for f in fwds if t0 <= f["t"] <= t1]
    se = [s for s in sends if t0 <= s["t"] <= t1]
    r = {"n_steps": len(st), "wall_s": round(t1 - t0, 1)}
    for name, sel in (("final", [s for s in st if s["final"] > 0]), ("mid", [s for s in st if s["final"] == 0])):
        r[name] = {"n": len(sel), "toks": mean([s["toks"] for s in sel]),
                   "wall_ms": mean([s["step_ms"] + s["gap_ms"] for s in sel])}
        for p in ("sched_ms", "meta_ms", "fwd_ms", "poll_ms", "post_ms", "gap_ms"):
            r[name][p] = mean([s[p] for s in sel])
    prev_final = {f["fwd"] + 1 for f in fw if f["final"] > 0}
    for name, sel in (("fwd_final", [f for f in fw if f["final"] > 0]), ("fwd_mid", [f for f in fw if f["final"] == 0]),
                      ("fwd_after_final", [f for f in fw if f["fwd"] in prev_final]),
                      ("fwd_after_mid", [f for f in fw if f["fwd"] not in prev_final])):
        r[name] = {"n": len(sel), "toks": mean([f["toks"] for f in sel]), "gpu_ms": mean([f["gpu_ms"] for f in sel]),
                   "idle_before_ms": mean([f["gpu_idle_before_ms"] for f in sel]),
                   "host_ms": mean([f["host_ms"] for f in sel])}
        for p in ("gate_ms", "prep_ms", "run_ms", "draft_ms", "post_ms"):
            r[name][p] = mean([f[p] for f in sel if p in f])
    tot = sum(s["step_ms"] + s["gap_ms"] for s in st) / 1000
    r["busy_s"] = round(tot, 1)
    r["toks_per_s"] = round(sum(s["toks"] for s in st) / max(1e-9, tot), 0)
    r["gpu_idle_s"] = round(sum(f["gpu_idle_before_ms"] for f in fw) / 1000, 1)
    r["send"] = {"n": len(se), "total_ms": mean([s["total_ms"] for s in se]), "rdma_ms": mean([s["rdma_ms"] for s in se]),
                 "queued_ms": mean([s["queued_ms"] for s in se])}
    return r


for run in map(Path, sys.argv[1:]):
    log = run / "prefill0" / "server.log"
    steps, fwds, sends = parse(log, "[STEP-PROF]"), parse(log, "[FWD-PROF]"), parse(log, "[PD-SEND-PROF]")
    res = {}
    for ph in ("short", "mid", "long"):
        f = run / "bench" / f"{ph}.json"
        if not f.exists():
            continue
        b = json.load(open(f))
        # Skip the first 30 s of each phase (ramp).
        res[ph] = summarize(steps, fwds, sends, b["start"] + 30, b["end"])
        res[ph]["client"] = {k: b.get(k) for k in ("n_ok", "n_err", "lat_p50", "lat_mean", "computed_tok_s")}
    if not res and steps:
        # A plain run (no bench windows): the whole profiled span, or WINDOW="t0 t1" (time.time()).
        t0, t1 = (float(x) for x in os.environ["WINDOW"].split()) if os.environ.get("WINDOW") else (steps[0]["t"], steps[-1]["t"])
        res["all"] = summarize(steps, fwds, sends, t0, t1)
        res["all"]["client"] = None
    # OUT_DIR keeps a read-only run untouched.
    out = Path(os.environ["OUT_DIR"]) / run.name if os.environ.get("OUT_DIR") else run / "bench"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "analysis.json", "w"), indent=1)
    print(f"== {run.name}")
    for ph, r in res.items():
        print(f"  {ph}: steps={r['n_steps']} tok/s={r['toks_per_s']} gpu_idle={r['gpu_idle_s']}s client={r['client']}")
        for k in ("final", "mid"):
            print(f"    step {k:5s} {r[k]}")
        for k in ("fwd_final", "fwd_mid", "fwd_after_final", "fwd_after_mid"):
            print(f"    {k:15s} {r[k]}")
        print(f"    send {r['send']}")
