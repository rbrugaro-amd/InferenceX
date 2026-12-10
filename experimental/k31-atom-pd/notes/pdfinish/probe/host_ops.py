"""host_ops.py <trace.json.gz> [min_ms]: per ATOM::forward / run_model annotation of the trace, the CPU-side ops and runtime
calls (any thread) lasting >= min_ms (default 3) that overlap it, plus the first kernel's start relative to the
forward annotation, so a rank that starts its GPU work late shows which host op held it."""
import gzip, json, sys

ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]
min_us = float(sys.argv[2] if len(sys.argv) > 2 else 3) * 1000
X = [e for e in ev if e.get("ph") == "X" and "dur" in e]
fwds = sorted([e for e in X if e.get("cat") == "user_annotation" and e["name"].startswith("ATOM::forward")], key=lambda e: e["ts"])
if not fwds:
    fwds = sorted([e for e in X if e["name"].startswith("ATOM::run_model")], key=lambda e: e["ts"])
kern = sorted([e for e in X if e.get("cat") == "kernel"], key=lambda e: e["ts"])
tid_names = {}
for e in ev:
    if e.get("ph") == "M" and e.get("name") == "thread_name":
        tid_names[(e["pid"], e["tid"])] = e["args"].get("name")
for f in fwds:
    t0, t1 = f["ts"], f["ts"] + f["dur"]
    k = [e for e in kern if t0 <= e["ts"] <= t1 + 2e6]
    print(f"== {f['name'][:90]} host {f['dur']/1e3:.1f} ms; first kernel +{((k[0]['ts']-t0)/1e3 if k else -1):.1f} ms")
    rows = [e for e in X if e.get("cat") in ("cpu_op", "user_annotation", "cuda_runtime", "python_function")
            and e["dur"] >= min_us and e["ts"] < t1 and e["ts"] + e["dur"] > t0 and e is not f]
    for e in sorted(rows, key=lambda e: e["ts"])[:40]:
        th = tid_names.get((e["pid"], e["tid"]), e["tid"])
        print(f"   +{(e['ts']-t0)/1e3:8.1f} {e['dur']/1e3:8.1f} ms  [{e.get('cat')}] {str(th)[:18]:18} {e['name'][:110]}")
