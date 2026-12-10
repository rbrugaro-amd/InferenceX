"""children.py <trace.json.gz> <name_regex> [min_child_ms]: for each matching op, its direct+nested children >= min ms on the
same thread and the largest uninstrumented gaps between consecutive top-level children."""
import gzip, json, re, sys
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; rx = re.compile(sys.argv[2]); mn = float(sys.argv[3] if len(sys.argv) > 3 else 2) * 1000
X = [e for e in ev if e.get("ph") == "X" and "dur" in e and e.get("cat") in ("cpu_op", "user_annotation", "python_function", "cuda_runtime")]
for e in X:
    if not (rx.search(e["name"]) and e.get("cat") == "user_annotation"):
        continue
    t0, t1 = e["ts"], e["ts"] + e["dur"]
    kids = sorted([c for c in X if c["tid"] == e["tid"] and c["ts"] >= t0 and c["ts"] + c["dur"] <= t1 and c is not e], key=lambda c: c["ts"])
    print(f"== {e['name']} {e['dur']/1e3:.1f} ms, {len(kids)} children")
    for c in kids:
        if c["dur"] >= mn:
            print(f"   +{(c['ts']-t0)/1e3:7.1f} {c['dur']/1e3:7.1f} ms {c.get('cat')[:8]} {c['name'][:80]}")
    top, end = [], t0
    for c in kids:
        if c["ts"] >= end:
            top.append(c); end = c["ts"] + c["dur"]
    gaps = sorted(((b["ts"] - (a["ts"] + a["dur"]), a["name"], b["name"], (a["ts"] + a["dur"] - t0)) for a, b in zip(top, top[1:])), reverse=True)[:6]
    for g, a, b, at in gaps:
        print(f"   gap {g/1e3:7.1f} ms at +{at/1e3:.1f} between {a[:40]} -> {b[:40]}")
