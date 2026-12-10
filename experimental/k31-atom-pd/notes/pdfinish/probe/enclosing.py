"""enclosing.py <trace.json.gz> <name_regex> [min_ms]: for CPU ops matching the regex and lasting >= min_ms, the chain of
enclosing CPU ops / annotations on the same thread (outermost first)."""
import gzip, json, re, sys
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; rx = re.compile(sys.argv[2]); mn = float(sys.argv[3] if len(sys.argv) > 3 else 5) * 1000
X = [e for e in ev if e.get("ph") == "X" and "dur" in e and e.get("cat") in ("cpu_op", "user_annotation", "python_function")]
for e in X:
    if rx.search(e["name"]) and e["dur"] >= mn:
        chain = sorted([p for p in X if p["tid"] == e["tid"] and p["ts"] <= e["ts"] and p["ts"] + p["dur"] >= e["ts"] + e["dur"] and p is not e], key=lambda p: p["ts"])
        print(f"{e['name']} {e['dur']/1e3:.1f} ms <- " + " > ".join(p["name"][:60] for p in chain[-8:]))
        kids = sorted([c for c in X if c["tid"] == e["tid"] and c["ts"] >= e["ts"] and c["ts"] + c["dur"] <= e["ts"] + e["dur"] and c is not e], key=lambda c: c["ts"])
        print("    children: " + ", ".join(f"{c['name'][:40]}={c['dur']/1e3:.1f}" for c in kids[:8]))
