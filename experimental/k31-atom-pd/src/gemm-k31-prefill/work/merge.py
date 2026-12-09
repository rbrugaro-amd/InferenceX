# merge.py OUT.csv TUNED.csv...: best row per shape key over the ck/cktile and FlyDSL passes; drop keys the image already has.
import sys, os, pandas as pd
out, tuned = sys.argv[1], [t for t in sys.argv[2:] if os.path.exists(t)]
key = ["gfx", "cu_num", "M", "N", "K", "q_dtype_w"]
img = pd.read_csv("/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/image_merged_bpreshuffle.csv")
have = set(map(tuple, img[key].astype(str).values))
df = pd.concat([pd.read_csv(t) for t in tuned], ignore_index=True)
df = df[(df.us > 0) & df.kernelName.notna()]
# RELABEL="8139:8192": rows tuned at a representative non-aligned M are stored under the key aiter pads that bucket to
for a, b in (x.split(":") for x in os.environ.get("RELABEL", "").split(",") if x):
    df.loc[df.M == int(a), "M"] = int(b)
df = df.sort_values("us").drop_duplicates(subset=key, keep="first")
df = df[[tuple(map(str, r)) not in have for r in df[key].values]]
df = df.sort_values(["N", "K", "M"])
df.to_csv(out, index=False)
print(df[["M", "N", "K", "libtype", "us", "kernelName"]].to_string())
print("ck/cktile rows:", int(df.libtype.isin(["ck", "cktile"]).sum()), "-> REBUILD=1" if df.libtype.isin(["ck", "cktile"]).any() else "-> REBUILD=0")
print(f"wrote {len(df)} rows to {out}")
