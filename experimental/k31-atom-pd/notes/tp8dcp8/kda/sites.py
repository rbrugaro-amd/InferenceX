#!/usr/bin/env python3
"""sites.py <extract.pkl>: median wall time (us, main stream) of a decoder layer's two TP all-reduce + AttnRes sites in
a decode profile: the MLP site (o_proj's end -> the router's start) and the layer-input site (the latent tail's end ->
the next GEMM's start), each one kernel pair (custom all-reduce + _attn_res_fused) or one fused amd_kernels launch.
Stdlib only."""
import pickle, statistics, sys
d = pickle.load(open(sys.argv[1], "rb"))
k = sorted(x for x in d["kern"] if x[4] == 3)
mlp, inp, fused_mlp, fused_in = [], [], [], []
for i in range(1, len(k) - 2):
    n = k[i][2]
    if "router_fused" in n:  # MLP site ends here; walk back to o_proj's end
        j = i - 1
        names = []
        while j > 0 and ("cross_device_reduce" in k[j][2] or "_attn_res_fused" in k[j][2] or "allreduce_attnres" in k[j][2]):
            names.append(k[j][2]); j -= 1
        if names:
            span = k[i][0] - (k[j][0] + k[j][1])
            (fused_mlp if any("allreduce_attnres" in s for s in names) else mlp).append(span)
    if "latent_tail" in n:  # input site follows
        j = i + 1
        names = []
        while j < len(k) and ("cross_device_reduce" in k[j][2] or "_attn_res_fused" in k[j][2] or "allreduce_attnres" in k[j][2]
                              or "dynamic_per_token_scaled_quant" in k[j][2]):
            names.append(k[j][2]); j += 1
        if names and j < len(k):
            span = k[j][0] - (k[i][0] + k[i][1])
            (fused_in if any("allreduce_attnres" in s for s in names) else inp).append(span)
for lab, v in (("MLP site, AR + AttnRes", mlp), ("MLP site, fused", fused_mlp), ("input site, AR + AttnRes", inp),
               ("input site, fused (+ quant)", fused_in)):
    if v:
        print(f"{lab:30s} n={len(v):5d} median {statistics.median(v):6.1f} us  p25 {statistics.quantiles(v, n=4)[0]:6.1f}"
              f"  p75 {statistics.quantiles(v, n=4)[2]:6.1f}")
