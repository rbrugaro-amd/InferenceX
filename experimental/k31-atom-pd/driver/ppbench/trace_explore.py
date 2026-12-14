"""trace_explore.py <trace.json.gz>: top GPU kernels (total/count/median, stream), annotation names, stream totals."""
import gzip, json, sys, collections, statistics
d = json.load(gzip.open(sys.argv[1])); ev = d["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
by = collections.defaultdict(list); st = collections.Counter()
for e in k: by[(e["name"][:150], e["tid"])].append(e["dur"]); st[(e["tid"], e["cat"])] += e["dur"]
tot = sum(e["dur"] for e in k); print("kernels", len(k), "total ms", tot / 1e3)
for (n, t), v in sorted(by.items(), key=lambda x: -sum(x[1]))[:110]:
    print(f"{sum(v)/1e3:9.1f} ms {100*sum(v)/tot:5.1f}% n={len(v):6d} med={statistics.median(v):8.1f} tid={t} {n}")
print("streams", {f"{a}:{b}": round(v / 1e3, 1) for (a, b), v in st.items()})
ua = collections.Counter(e["name"][:80] for e in ev if e.get("cat") in ("user_annotation", "gpu_user_annotation"))
print("annotations", ua.most_common(60))
