# prune_bucket.py CAND.csv BASE.txt TUNED.txt OUT.csv: keep a bucket row (key B) only if over the validated real M with
# next-pow2(M) == B: geomean(base/tuned) >= 1.05, every M >= 0.95x, all allclose, no extra fp32-reference error.
import sys, math, pandas as pd
cand, bt, tt, out = sys.argv[1:5]
def load(f):
    d = {}
    for l in open(f):
        p = l.split(); d[tuple(map(int, p[1:4]))] = dict(x.split("=", 1) for x in p[4:] if "=" in x)
    return d
b, t = load(bt), load(tt); c = pd.read_csv(cand); keep = []
for _, r in c.iterrows():
    pts = [(m, float(b[(m, n, k)]["us"]) / float(t[(m, n, k)]["us"]), t[(m, n, k)].get("allclose") == "True" and float(t[(m, n, k)]["err"]) <= float(b[(m, n, k)]["err"]) + 1e-3)
           for (m, n, k) in t if n == r.N and k == r.K and (1 << (m - 1).bit_length()) == r.M and (m, n, k) in b]
    if not pts: keep.append(False); print(f"{r.N}x{r.K} b{r.M}: not validated -> drop"); continue
    gm = math.exp(sum(math.log(x) for _, x, _ in pts) / len(pts)); mn = min(x for _, x, _ in pts)
    ok = gm >= 1.05 and mn >= 0.95 and all(a for *_, a in pts); keep.append(ok)
    print(f"{r.N:6d}x{r.K:<6d} b{r.M:5d} geomean x{gm:.2f} min x{mn:.2f} {'KEEP' if ok else 'drop'} {r.libtype}  " + " ".join(f"{m}:{x:.2f}{'' if a else '!'}" for m, x, a in pts))
o = c[keep]; o.to_csv(out, index=False); print("wrote", len(o), "rows to", out)
