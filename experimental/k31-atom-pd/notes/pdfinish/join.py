"""join.py <run_dir> [t0 t1]: join each prefill step's "Scheduled prefill batch" line (done/new per request) with its
[STEP-PROF] and TP0 [FWD-PROF] lines (by order / by token sequence), then compare final-chunk and middle-chunk steps
at matched context. Prints buckets; writes <out>/steps.json (OUT env, default notes/pdfinish/<run>)."""
import json, os, re, statistics, sys
from pathlib import Path

run = Path(sys.argv[1])
t0, t1 = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0, 1e12)
KV = re.compile(r"(\w+)=([-\d.]+)")
SCHED = re.compile(r"Scheduled prefill batch: (\d+) reqs, (\d+) new tokens \(done: \[([^\]]*)\], new: \[([^\]]*)\]\), req_ids: \(([^)]*)\)")
scheds, steps, fwds = [], [], []
for line in open(run / "prefill0" / "server.log", errors="replace"):
    m = SCHED.search(line)
    if m:
        ints = lambda s: [int(x) for x in s.replace(",", " ").split()]
        scheds.append({"done": ints(m.group(3)), "new": ints(m.group(4)), "ids": ints(m.group(5))})
        continue
    for tag, dst in (("[STEP-PROF]", steps), ("[FWD-PROF]", fwds)):
        i = line.find(tag)
        if i >= 0:
            dst.append({k: float(v) for k, v in KV.findall(line[i + len(tag):])})
# The engine logs its schedule line before the step's [STEP-PROF]; both count every forward step from the first.
n = min(len(scheds), len(steps))
off = len(scheds) - len(steps)  # schedule lines logged before profiling began (should be 0)
rows = []
fw_by = {int(f["fwd"]): f for f in fwds}
# Runner forwards may include warm-up/dummy forwards before the first engine step: find the offset matching toks.
best = 0
for o in range(0, 50):
    ok = sum(1 for k in range(min(200, len(steps))) if (f := fw_by.get(k + o)) and f["toks"] == steps[k]["toks"])
    if ok > 190:
        best = o
        break
for k in range(len(steps)):
    s, sc = steps[k], scheds[k + off] if 0 <= k + off < len(scheds) else None
    if sc is None or not (t0 <= s["t"] <= t1):
        continue
    f = fw_by.get(k + best, {})
    ctx_tok = sum(d * w for d, w in zip(sc["done"], sc["new"]))
    rows.append({"t": s["t"], "toks": s["toks"], "final": s["final"], "reqs": s["reqs"], "max_done": max(sc["done"] or [0]),
                 "sum_new_ctx_g": ctx_tok / 1e9, "sum_done_k": sum(sc["done"]) / 1e3,
                 "n_ctx": sum(1 for d in sc["done"] if d > 0), "done": sc["done"], "new": sc["new"], "wall": s["step_ms"] + s["gap_ms"], "gpu": f.get("gpu_ms"),
                 "idle": f.get("gpu_idle_before_ms"), "prep": f.get("prep_ms"), "post": f.get("post_ms"),
                 "host": f.get("host_ms"), "sched": s["sched_ms"]})
out = Path(os.environ.get("OUT", f"/shared_nfs/rbrugaro/infx_k31_atom/notes/pdfinish/{run.name}"))
out.mkdir(parents=True, exist_ok=True)
json.dump(rows, open(out / "steps.json", "w"))
print(f"{run.name}: {len(rows)} steps joined (sched-step offset {off}, fwd offset {best})")


def m(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 1) if xs else "-"


print("bucket(max_done)  kind   n   toks  wall   gpu  idle  prep  post")
for lo, hi in ((0, 32e3), (32e3, 64e3), (64e3, 128e3), (128e3, 192e3), (192e3, 1e9)):
    for kind in ("final", "mid"):
        sel = [r for r in rows if lo <= r["max_done"] < hi and ((r["final"] > 0) == (kind == "final"))
               and r["toks"] >= 7000]
        if sel:
            print(f"{int(lo/1e3):>4}-{int(min(hi,1e9)/1e3):<6}K {kind:5s} {len(sel):4d} {m([r['toks'] for r in sel]):7} "
                  f"{m([r['wall'] for r in sel]):6} {m([r['gpu'] for r in sel]):6} {m([r['idle'] for r in sel]):5} "
                  f"{m([r['prep'] for r in sel]):5} {m([r['post'] for r in sel]):5}")
