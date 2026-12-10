"""window.py <trace.json.gz> <anchor_regex> <from_ms> <to_ms>: every CPU-side event (any thread, any category but kernels)
in [anchor.ts+from, anchor.ts+to] for the LAST anchor match, grouped by thread, with total busy ms per thread."""
import gzip, json, re, sys, collections
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; rx = re.compile(sys.argv[2]); a, b = float(sys.argv[3]) * 1e3, float(sys.argv[4]) * 1e3
names = {(e["pid"], e["tid"]): e["args"].get("name") for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
X = [e for e in ev if e.get("ph") == "X" and "dur" in e and e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset")]
anc = sorted([e for e in X if rx.search(e["name"])], key=lambda e: e["ts"])[-1]
t0, t1 = anc["ts"] + a, anc["ts"] + b
by = collections.defaultdict(list)
for e in X:
    if e["ts"] < t1 and e["ts"] + e["dur"] > t0:
        by[(e["pid"], e["tid"])].append(e)
for k, es in sorted(by.items(), key=lambda kv: -sum(min(e["ts"] + e["dur"], t1) - max(e["ts"], t0) for e in kv[1])):
    es.sort(key=lambda e: e["ts"])
    print(f"== thread {k[1]} {names.get(k)}: {len(es)} events")
    for e in [e for e in es if e["dur"] >= 1000][:15]:
        print(f"   +{(e['ts']-anc['ts'])/1e3:7.1f} {e['dur']/1e3:7.1f} ms {e.get('cat','')[:10]} {e['name'][:90]}")
