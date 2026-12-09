# prune.py CAND.csv TAG OUT.csv: keep a new 16384-bucket row only if, over the validated real M that reach it (M in (8192, 16384]),
# geomean(base/tuned) >= 1.05 and no M is slower than 0.95x and every output was allclose. M=8192 rows (v1) are kept as is.
import sys, math, pandas as pd
cand, tag, out = sys.argv[1:4]; W = "/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work"
def load(f):
    d = {}
    for l in open(f):
        p = l.split(); M, N, K = map(int, p[1:4]); d[(N, K, M)] = dict(x.split("=", 1) for x in p[4:] if "=" in x)
    return d
b, t = load(f"{W}/val_{tag}_base.txt"), load(f"{W}/val_{tag}_tuned.txt")
c = pd.read_csv(cand); keep = []
for _, r in c.iterrows():
    if r.M != 16384: keep.append(True); continue  # v2 rows (validated in v1/v2) kept as is
    pts = [(m, float(b[(n, k, m)]["us"]) / float(t[(n, k, m)]["us"]), t[(n, k, m)].get("allclose"))
           for (n, k, m) in t if n == r.N and k == r.K and r.M // 2 < m <= r.M]
    if not pts: keep.append(False); print(f"{r.N}x{r.K} b{r.M}: no validated M -> drop"); continue
    gm = math.exp(sum(math.log(x) for _, x, _ in pts) / len(pts)); mn = min(x for _, x, _ in pts)
    ok = gm >= 1.05 and mn >= 0.95 and all(a == "True" for *_, a in pts)
    keep.append(ok)
    print(f"{r.N:6d}x{r.K:<6d} b{r.M:5d} geomean x{gm:.2f} min x{mn:.2f} {'KEEP' if ok else 'drop'}  " + " ".join(f"{m}:{x:.2f}" for m, x, _ in pts))
o = c[keep].sort_values(["N", "K", "M"]); o.to_csv(out, index=False); print("wrote", len(o), "rows to", out)
