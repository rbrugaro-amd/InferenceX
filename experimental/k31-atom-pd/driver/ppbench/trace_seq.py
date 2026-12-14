"""trace_seq.py <trace.json.gz> <step_index> <first> <count> [step_annotation]: kernel sequence (start offset us, dur us,
stream, name) of one step, kernels [first, first+count) in launch order: shows one layer's anatomy."""
import gzip, json, sys, bisect
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; si, a, n = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
name = sys.argv[5] if len(sys.argv) > 5 else "ATOM::run_model"
steps = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "user_annotation" and e["name"] == name)
s0, s1 = steps[si]
rt = {e["args"]["correlation"]: e for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
ks = []
for e in ev:
    if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy"):
        r = rt.get(e.get("args", {}).get("correlation"))
        if r and s0 <= r["ts"] <= s1: ks.append(e)
ks.sort(key=lambda e: e["ts"]); t0 = ks[0]["ts"]
print("step", si, "kernels", len(ks), "span us", round(ks[-1]["ts"] + ks[-1]["dur"] - t0))
prev = t0
for e in ks[a:a + n]:
    print(f"{e['ts']-t0:10.1f} {e['dur']:8.1f} gap{e['ts']-prev:7.1f} s{e['tid']} {e['name'][:110]}"); prev = e["ts"] + e["dur"]
