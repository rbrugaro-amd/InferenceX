# select_bf16.py OUT.csv PROFILE.csv...: prefill (eager, any M) bf16 rows. aiter pads M (exact, getPaddedM gl0, gl1 = next pow2),
# so each tuning M belongs to bucket B = next pow2 >= M. Per (N,K,B) pick from the full profile the kernel with the smallest
# worst-case regret max_m(us_m/best_m) over the bucket's tuning M; store it under key M=B. torch (= the default) is never kept.
# Keys already in the merged table of this container (prefill image tables) are skipped.
import sys, pandas as pd
from aiter.jit.core import AITER_CONFIGS
out, profs = sys.argv[1], sys.argv[2:]
key = ["gfx", "cu_num", "M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]
have = set(map(tuple, pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE)[key].astype(str).values))
p = pd.concat([pd.read_csv(f) for f in profs], ignore_index=True)
p = p[(p.us > 0) & (p.err_ratio <= 0.05) & (p.libtype != "torch")]
p["B"] = [1 << (int(m) - 1).bit_length() for m in p.M]
ident = ["libtype", "solidx", "splitK", "kernelName"]; rows = []
for (n, k, b), g in p.groupby(["N", "K", "B"]):
    ms = sorted(g.M.unique()); best = g.groupby("M").us.min()
    piv = g.pivot_table(index=ident, columns="M", values="us", aggfunc="min").dropna()
    if piv.empty: continue
    reg = (piv / best[piv.columns]).max(axis=1); kid = reg.idxmin()
    r = g[(g.libtype == kid[0]) & (g.solidx == kid[1]) & (g.splitK == kid[2]) & (g.kernelName == kid[3]) & (g.M == max(ms))].iloc[0].copy()
    r["M"] = b; r = r.drop("B")
    tag = "dup-in-image" if tuple(str(r[c]) for c in key) in have else "cand"
    print(f"{n}x{k} b{b} tunedM={list(map(int,ms))} regret={reg.min():.3f} us={r.us:.2f} {tag} {kid[0]}:{str(kid[3])[:70]}")
    if tag == "cand": rows.append(r)
o = pd.DataFrame(rows); o = o.sort_values(["N", "K", "M"]); o.to_csv(out, index=False); print("wrote", len(o), out)
