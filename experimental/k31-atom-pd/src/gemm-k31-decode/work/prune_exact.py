# prune_exact.py CAND.csv BASE.txt TUNED.txt OUT.csv: decode runs CUDA graphs at a fixed M ladder, so each row is judged at its
# own M: keep only if base/tuned >= 1.05 and the output is allclose to the default kernel's (and no fp32-reference error).
import sys, pandas as pd
cand, bt, tt, out = sys.argv[1:5]
def load(f):
    d = {}
    for l in open(f):
        p = l.split(); d[tuple(map(int, p[1:4]))] = dict(x.split("=", 1) for x in p[4:] if "=" in x)
    return d
b, t = load(bt), load(tt); c = pd.read_csv(cand); keep = []
for _, r in c.iterrows():
    k = (int(r.M), int(r.N), int(r.K))
    if k not in t or k not in b: keep.append(False); print(k, "not validated -> drop"); continue
    x = float(b[k]["us"]) / float(t[k]["us"]); ok = x >= 1.05 and t[k].get("allclose") == "True" and float(t[k]["err"]) <= float(b[k]["err"]) + 1e-3
    keep.append(ok)
    print(f"{r.N:6d}x{r.K:<6d} M={r.M:4d} base={float(b[k]['us']):8.2f} tuned={float(t[k]['us']):8.2f} x{x:5.2f} allclose={t[k].get('allclose')} err={t[k]['err']} {'KEEP' if ok else 'drop'} {r.libtype}:{str(r.kernelName)[:60]}")
o = c[keep]; o.to_csv(out, index=False); print("wrote", len(o), "rows to", out)
