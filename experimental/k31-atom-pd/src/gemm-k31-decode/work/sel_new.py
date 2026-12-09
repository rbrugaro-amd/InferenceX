# sel_new.py KIND TUNED.csv OUT.csv: tuner winners minus keys already in the merged table aiter will load in this container
# (image tables + whatever is mounted into model_configs/, e.g. the decode's K3 dp16 tables). KIND = bf16 | fp8.
import sys, pandas as pd
from aiter.jit.core import AITER_CONFIGS
kind, tuned, out = sys.argv[1:4]
if kind == "bf16":
    tf = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE; key = ["gfx", "cu_num", "M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"]
else:
    tf = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE; key = ["gfx", "cu_num", "M", "N", "K", "q_dtype_w"]
have = set(map(tuple, pd.read_csv(tf)[key].astype(str).values))
d = pd.read_csv(tuned); d = d[d.us > 0]
d = d.sort_values("us").drop_duplicates(subset=key, keep="first")
dup = [tuple(map(str, r)) in have for r in d[key].values]
print("merged table", tf, "dup keys dropped:", sum(dup))
d = d[[not x for x in dup]].sort_values(["N", "K", "M"]); d.to_csv(out, index=False)
print(d[["M", "N", "K", "libtype", "us", "kernelName"]].to_string()); print("wrote", len(d), out)
