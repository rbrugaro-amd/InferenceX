"""trace_gap_ops.py <trace.json.gz> <step_index> [min_gap_us]: GPU idle gaps > min_gap_us inside one step, and the CPU ops /
annotations / runtime calls (> 2 ms) that overlap each gap, longest first: what the host was doing while the GPU idled."""
import gzip, json, sys
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; si = int(sys.argv[2]); mg = float(sys.argv[3]) if len(sys.argv) > 3 else 20000
steps = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "user_annotation" and e["name"] == "ATOM::run_model")
s0, s1 = steps[si]; nxt = steps[si + 1][0] if si + 1 < len(steps) else s1 + 1e6
ks = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy") and s0 <= e["ts"] <= nxt)
gaps = []; ce = ks[0][1]
for s, e in ks[1:]:
    if s - ce > mg: gaps.append((ce, s))
    ce = max(ce, e)
print("step", si, "cpu", round((s1 - s0) / 1e3, 1), "ms; gaps >", mg, "us:", [(round(a - s0), round(b - a)) for a, b in gaps])
for a, b in gaps:
    ov = [(min(b, e["ts"] + e["dur"]) - max(a, e["ts"]), e) for e in ev if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation", "cuda_runtime", "python_function")
          and e["ts"] < b and e["ts"] + e["dur"] > a and e["dur"] > 2000]
    ov.sort(key=lambda x: -x[1]["dur"])
    print(f"-- gap at +{(a-s0)/1e3:.1f} ms, {(b-a)/1e3:.1f} ms")
    for o, e in ov[:25]:
        print(f"   {e['dur']/1e3:9.1f} ms (overlap {o/1e3:7.1f}) tid {e['tid']} {e['cat']} {e['name'][:110]}")
