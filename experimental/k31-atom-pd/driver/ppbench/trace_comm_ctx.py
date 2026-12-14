"""trace_comm_ctx.py <trace.json.gz> [kernel_regex]: for kernels matching the regex (default NCCL), the chain of CPU ops
enclosing each launch (innermost 4 names), with count / total ms / median us per chain."""
import gzip, json, sys, re, bisect, collections, statistics
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]; rx = re.compile(sys.argv[2] if len(sys.argv) > 2 else "nccl", re.I)
rt = {e["args"]["correlation"]: e for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})}
ops = collections.defaultdict(list)
for e in ev:
    if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation") and not e["name"].startswith("aten::"):
        ops[e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"]))
for t in ops: ops[t].sort()
st = {t: [s for s, _, _ in v] for t, v in ops.items()}
agg = collections.defaultdict(list)
for e in ev:
    if e.get("ph") == "X" and e.get("cat") == "kernel" and rx.search(e["name"]):
        r = rt.get(e.get("args", {}).get("correlation"))
        if not r: agg[("no-launch",)].append(e["dur"]); continue
        v = ops.get(r["tid"], []); i = bisect.bisect_right(st.get(r["tid"], []), r["ts"]) - 1; enc = []
        j = i
        while j >= 0 and j > i - 3000:
            s, en, n = v[j]
            if s <= r["ts"] <= en: enc.append((s, n[:70]))
            j -= 1
        enc.sort(reverse=True)
        agg[tuple(n for _, n in enc[:4])].append(e["dur"])
for k, d in sorted(agg.items(), key=lambda x: -sum(x[1]))[:25]:
    print(f"{len(d):6d} {sum(d)/1e3:9.1f} ms med {statistics.median(d):7.1f} us  {' < '.join(k)}")
