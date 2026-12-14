"""breakdown_table.py <breakdown.json> <label> <i,j,...> [<i,j,...> ...]: mean ms/step per category over the given step
index groups (from trace_breakdown.py), plus span / busy / idle / kernels."""
import json, sys, collections
d = json.load(open(sys.argv[1])); label = sys.argv[2]; groups = [[int(x) for x in g.split(",")] for g in sys.argv[3:]]
st = {s["i"]: s for s in d["steps"]}
cats = collections.Counter()
for s in d["steps"]:
    for k, v in s["cat_ms"].items(): cats[k] += v
order = [k for k, _ in cats.most_common()]
hdr = "| category | " + " | ".join(f"{label} steps {g[0]}-{g[-1]} ms (%)" for g in groups) + " |"
print(hdr); print("|---" * (len(groups) + 1) + "|")
def mean(g, f): return sum(f(st[i]) for i in g) / len(g)
for k in order:
    print(f"| {k} | " + " | ".join(f"{mean(g, lambda s: s['cat_ms'].get(k, 0)):.1f} ({100*mean(g, lambda s: s['cat_ms'].get(k, 0))/mean(g, lambda s: s['gpu_span_ms']):.1f}%)" for g in groups) + " |")
for f in ("gpu_span_ms", "busy_ms", "idle_ms", "cpu_ms", "n_kernels"):
    print(f"| {f} | " + " | ".join(f"{mean(g, lambda s: s[f]):.1f}" for g in groups) + " |")
