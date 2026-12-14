#!/usr/bin/env python3
"""sim.py <req_atom.json> <curve.json>: counterfactual decode replay. Per instance, requests arrive at their real decode
admission (first chunk time) and need their real number of decode steps (ATOM streams one chunk per step, so steps =
chunks - 1). Each step admits FCFS from the queue up to max-num-seqs, then takes curve[B] ms. Open loop: arrivals do not
move when decode is slower or faster (closed-loop feedback would soften queueing; see the note). Outputs per scenario:
per-request ITL p50/p90 -> interactivity, mean / p90 / p99 added TTFT (decode queue wait), mean decode time a request,
request-weighted B, and decode tokens/s per instance while busy.
Curves (curve.json: {"atom": {B: ms}, "vllm": {B: ms}, "f_delta": {B: ms}}, built by build_curves.py):
  atom          D1b unprofiled median period per B (client-reconstructed)
  atom_b3       atom with the standalone GPU_MAX_HW_QUEUES=2 + #2604 deltas (B = 3 mod 4 only)
  vllm          vLLM unprofiled median per B (B <= 16), extended past 16 with +0.85 ms/B
  atom-X        atom minus X ms on every B
  spec k        rows-equivalent: period_k(B) = atom(B (k+1)/5) (interpolated), AL from the golden curve"""
import json, statistics, sys
R = json.load(open(sys.argv[1]))["rows"]; C = json.load(open(sys.argv[2]))
base = {int(k): v for k, v in C["atom"].items()}; vl = {int(k): v for k, v in C["vllm"].items()}
fd = {int(k): v for k, v in C["f_delta"].items()}
GOLD = {3: 3.006, 4: 3.363, 5: 3.671, 6: 3.831}

def interp(cur, x):
    ks = sorted(cur); x = max(ks[0], x)
    if x >= ks[-1]: return cur[ks[-1]] + 0.83 * (x - ks[-1])
    lo = max(k for k in ks if k <= x); hi = min(k for k in ks if k >= x)
    return cur[lo] if lo == hi else cur[lo] + (cur[hi] - cur[lo]) * (x - lo) / (hi - lo)

# smooth "good-size" atom curve: B = 3 mod 4 replaced by the standalone delta
b3 = {B: base[B] + (fd.get(B, 0.0) if B % 4 == 3 else 0.0) for B in base}
vfull = {B: (vl[B] if B in vl and B <= 16 else vl[16] + 0.85 * (B - 16)) for B in range(1, 41)}

def run(curve, cap, AL=3.363, k=4, label="", route="real"):
    out = []; tok = 0; busy = 0.0; rb = []
    if route in ("least", "sticky"):
        return run_joint(curve, cap, label, sticky=(route == "sticky"))
    for inst in (0, 1):
        reqs = sorted((r["ch"][0], max(1, round((len(r["ch"]) - 1) * (3.363 / AL) * 1.0)), r["osl"], i)
                      for i, r in enumerate(R) if r["inst"] == inst and len(r["ch"]) >= 2 and r["osl"] >= 2)
        # steps needed scale with AL: same output tokens, AL tokens a step
        q = []; run_ = []; j = 0; t = reqs[0][0]
        while j < len(reqs) or q or run_:
            while j < len(reqs) and reqs[j][0] <= t:
                q.append(reqs[j]); j += 1
            while q and len(run_) < cap:
                a, n, osl, i = q.pop(0); run_.append([n, 0.0, osl, i, t - a])
            if not run_:
                t = reqs[j][0]; continue
            B = len(run_)
            dt = curve(B) if callable(curve) else interp(curve, B)
            if k != 4: dt = interp(base if curve is base else curve, B * (k + 1) / 5)
            t += dt / 1e3; busy += dt / 1e3; rb.append(B)
            nxt = []
            for x in run_:
                x[0] -= 1; x[1] += dt
                if x[0] <= 0: out.append((x[1] / (x[2] - 1), x[4], x[1] / 1e3))
                else: nxt.append(x)
            tok += B * AL; run_ = nxt
    it = sorted(o[0] for o in out); w = sorted(o[1] for o in out)
    p = lambda v, q_: v[min(len(v) - 1, int(q_ * len(v)))]
    rw = sum(b * b for b in rb) / sum(rb)
    print(f"| {label} | {cap} | {p(it, .5):.2f} | {p(it, .9):.2f} | {1e3 / p(it, .5):.1f} | **{1e3 / p(it, .9):.1f}** | "
          f"{statistics.mean(w):.3f} / {p(w, .9):.2f} / {p(w, .99):.2f} | {statistics.mean(o[2] for o in out):.2f} | {rw:.1f} | {tok / busy:.0f} |")
    return it

def run_joint(curve, cap, label, sticky=False):
    """Both instances stepped together in time; an arriving request goes to the instance with fewer running + queued."""
    reqs = sorted((r["ch"][0], len(r["ch"]) - 1, r["osl"], r.get("conv")) for r in R if r["inst"] in (0, 1) and len(r["ch"]) >= 2 and r["osl"] >= 2)
    home = {}
    st = [dict(t=reqs[0][0], q=[], run=[]) for _ in (0, 1)]; j = 0; out = []; rb = []
    while j < len(reqs) or any(s["q"] or s["run"] for s in st):
        # advance the instance whose next step starts earliest; admit arrivals up to that time first
        k = min((0, 1), key=lambda i: st[i]["t"] if (st[i]["run"] or st[i]["q"]) else 1e18)
        tnext = st[k]["t"] if (st[k]["run"] or st[k]["q"]) else (reqs[j][0] if j < len(reqs) else 1e18)
        while j < len(reqs) and reqs[j][0] <= tnext:
            a, n, osl, cv = reqs[j]; j += 1
            if sticky and cv in home: i = home[cv]
            else: i = min((0, 1), key=lambda i: len(st[i]["run"]) + len(st[i]["q"]))
            home[cv] = i
            if not st[i]["run"] and not st[i]["q"]: st[i]["t"] = max(st[i]["t"], a)
            st[i]["q"].append((a, n, osl))
        k = min((0, 1), key=lambda i: st[i]["t"] if (st[i]["run"] or st[i]["q"]) else 1e18)
        s = st[k]
        if not (s["run"] or s["q"]):
            continue
        while s["q"] and len(s["run"]) < cap:
            a, n, osl = s["q"].pop(0); s["run"].append([n, 0.0, osl, max(0.0, s["t"] - a)])
        B = len(s["run"]); dt = interp(curve, B); s["t"] += dt / 1e3; rb.append(B)
        nxt = []
        for x in s["run"]:
            x[0] -= 1; x[1] += dt
            if x[0] <= 0: out.append((x[1] / (x[2] - 1), x[3], x[1] / 1e3))
            else: nxt.append(x)
        s["run"] = nxt
    it = sorted(o[0] for o in out); w = sorted(o[1] for o in out)
    p = lambda v, q_: v[min(len(v) - 1, int(q_ * len(v)))]
    rw = sum(b * b for b in rb) / sum(rb)
    print(f"| {label} | {cap} | {p(it, .5):.2f} | {p(it, .9):.2f} | {1e3 / p(it, .5):.1f} | **{1e3 / p(it, .9):.1f}** | "
          f"{statistics.mean(w):.3f} / {p(w, .9):.2f} / {p(w, .99):.2f} | {statistics.mean(o[2] for o in out):.2f} | {rw:.1f} | - |")

print("| scenario | max-num-seqs | ITL p50 ms | ITL p90 ms | intvty p50 | intvty p90 | added TTFT mean / p90 / p99 s | decode s/request | req-weighted B | decode tok/s per instance busy |")
print("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
for cap in (24, 20, 18, 16, 14):
    run(base, cap, label="D1b curve")
for cap in (24, 20, 18, 16):
    run(b3, cap, label="D1b + B=3 mod 4 fix (Q=2 + #2604)")
for cap in (24, 16):
    run(vfull, cap, label="vLLM curve (kernel parity)")
for d in (1.0, 2.0):
    cur = {B: v - d for B, v in b3.items()}
    for cap in (24, 16):
        run(cur, cap, label=f"B=3 fix + {d:.0f} ms a step off every B")
for cap in (20, 18):
    run({B: v - 1.0 for B, v in b3.items()}, cap, label="B=3 fix + 1 ms a step off every B")
    run({B: v - 2.0 for B, v in b3.items()}, cap, label="B=3 fix + 2 ms a step off every B")
for cap in (24, 16):
    run(base, cap, label="D1b curve, least-loaded decode routing", route="least")
for cap in (24, 16):
    run(base, cap, label="D1b curve, new sessions least-loaded, later turns sticky", route="sticky")
for k in (3, 5, 6):
    run(base, 24, AL=GOLD[k], k=k, label=f"draft length {k} (AL {GOLD[k]}), rows-equivalent")
