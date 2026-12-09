# select.py OUT.csv BUCKET... : per (N,K,bucket) pick, from the FlyDSL profile of the bucket's two tuning M, the kernel with the
# smallest worst-case regret max_m(us_m / best_us_m) over both M (a row must be good across the bucket, not only at one M);
# store it under key M=bucket (the getPaddedM key every M in (bucket/2, bucket] reaches). Skips keys the image already has.
import sys, pandas as pd
W = "/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v2/work"
out, buckets = sys.argv[1], [int(b) for b in sys.argv[2:]]
key = ["gfx", "cu_num", "M", "N", "K", "q_dtype_w"]
img = pd.read_csv("/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/image_merged_bpreshuffle.csv")
have = set(map(tuple, img[key].astype(str).values))
rows = []
for b in buckets:
    try: p = pd.read_csv(f"{W}/profile_b{b}.csv")
    except FileNotFoundError: print("no profile for", b); continue
    p = p[(p.us > 0) & (p.errRatio <= 0.05) & p.kernelName.notna()]
    for (n, k), g in p.groupby(["N", "K"]):
        ms = sorted(g.M.unique()); best = g.groupby("M").us.min()
        piv = g.pivot_table(index=["kernelName", "kernelId", "splitK"], columns="M", values="us", aggfunc="min").dropna()
        if piv.empty: continue
        reg = (piv / best[piv.columns]).max(axis=1)
        kn = reg.idxmin(); r = g[(g.kernelName == kn[0]) & (g.M == max(ms))].iloc[0].copy()
        r["M"] = b
        print(f"b{b:5d} {n:6d}x{k:<6d} tunedM={ms} regret={reg.min():.3f} us@{max(ms)}={r.us:.1f} best={[round(best[m],1) for m in ms]} {kn[0]}")
        if tuple(str(r[c]) for c in key) in have: print("  dup in image, skip"); continue
        rows.append(r)
o = pd.DataFrame(rows).sort_values(["N", "K", "M"]); o.to_csv(out, index=False); print("wrote", len(o), out)
