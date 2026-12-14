#!/usr/bin/env python3
"""kda_microbench.py [configs]: the fused KDA verify launch (replayssm_kda_fused_update, `_replayssm_kda_fused_kernel`)
at Kimi-K3.1 TP8 shapes (12 heads x 128, f_a 128, ReplaySSM cache 16, verify window 5), N = 4..24 sequences.
CUDA-graph replay of 40 launches over 4 rotating state sets, median of 7 rounds, us a launch (as
notes/tp8dcp8/kda/kda_bench.py). Each config is an ATOM_K3_KDA_FUSED_LAUNCH string ("" = the tree's default).
Works against any ATOM tree mounted at /app/ATOM/atom (the v1 r5-kda tree ignores the knob)."""
import os, statistics, sys

import torch
import torch.nn.functional as Fn

from atom.model_ops.fla_ops.replayssm import replayssm_kda_fused_update

DEV = "cuda"
HV, D, F, CAP, T_MAX = 12, 128, 128, 16, 5
LP = HV * D
bf16 = {"device": DEV, "dtype": torch.bfloat16}


def inputs(N, seed):
    torch.manual_seed(seed)
    T = N * T_MAX
    slots = 4 * N
    return dict(
        fused=torch.randn(T, 4 * LP + HV + D, **bf16),
        conv=torch.randn(slots, 2 + T_MAX, 3 * LP, **bf16),
        conv_w=torch.randn(3 * LP, 4, device=DEV) * 0.5,
        fb_w=torch.randn(LP, F, **bf16) / 16,
        A_log=torch.randn(HV, device=DEV),
        dt_bias=torch.randn(LP, device=DEV),
        ckpt=torch.randn(slots, HV, D, D, device=DEV) * 0.1,
        buf_k=Fn.normalize(torch.randn(slots, HV, CAP, D, device=DEV), dim=-1).to(torch.bfloat16),
        buf_u=torch.randn(slots, HV, CAP, D, **bf16) * 0.1,
        buf_g=-torch.rand(slots, HV, CAP, D, device=DEV) * 0.1,
        write_pos=torch.randint(0, CAP - T_MAX, (slots,), device=DEV, dtype=torch.int32),
        slot_idx=torch.randperm(slots, device=DEV)[:N].to(torch.int32),
        conv_idx=torch.randperm(slots, device=DEV)[:N].to(torch.int32),
        cu=torch.arange(0, T + 1, T_MAX, device=DEV, dtype=torch.int32),
        acc=torch.randint(1, T_MAX + 1, (N,), device=DEV, dtype=torch.int32),
        o=torch.empty(T, HV, D, **bf16),
    )


def launch(s):
    f = s["fused"]
    replayssm_kda_fused_update(
        f[:, : 3 * LP], f[:, 4 * LP + HV:], f[:, 4 * LP: 4 * LP + HV], s["conv"].transpose(1, 2), s["conv_w"],
        s["fb_w"], s["A_log"], s["dt_bias"], s["ckpt"], s["buf_k"], s["buf_u"], s["buf_g"], s["write_pos"],
        s["slot_idx"], s["cu"], T_MAX, s["conv_idx"], None, s["acc"], o=s["o"], lower_bound=-5.0)


def bench(N):
    sets = [inputs(N, k) for k in range(4)]
    for s in sets:
        launch(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(40):
            launch(sets[i % 4])
    times = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000 / 40)
    return statistics.median(times)


def outputs(N):
    s = inputs(N, 99)
    launch(s)
    torch.cuda.synchronize()
    return s["o"].float().clone()


def compiled_info():
    import triton
    from atom.model_ops.fla_ops import replayssm as R
    k = R._replayssm_kda_fused_kernel
    out = []
    caches = getattr(k, "device_caches", None) or getattr(k, "cache", {})
    for dev_cache in (caches.values() if isinstance(caches, dict) else []):
        c = dev_cache[0] if isinstance(dev_cache, tuple) else dev_cache
        for ck in (c.values() if isinstance(c, dict) else []):
            md = getattr(ck, "metadata", None)
            out.append(dict(n_regs=getattr(ck, "n_regs", None), n_spills=getattr(ck, "n_spills", None),
                            num_warps=getattr(md, "num_warps", None), waves_per_eu=getattr(md, "waves_per_eu", None),
                            shared=getattr(md, "shared", None), scratch=getattr(md, "scratch_size", getattr(md, "private_segment_size", None))))
    return out, triton.__version__


if os.environ.get("KDA_INFO_ONLY"):
    for cfg in (sys.argv[1:] or [""]):
        os.environ["ATOM_K3_KDA_FUSED_LAUNCH"] = cfg
        launch(inputs(12, 0)); torch.cuda.synchronize()
    info, tv = compiled_info()
    print("triton", tv)
    for i in info:
        print(i)
    sys.exit(0)

configs = sys.argv[1:] or [""]
NS = (4, 8, 12, 16, 18, 24)
print("torch", torch.__version__, "hip", torch.version.hip)
ref = {}
for cfg in configs:
    os.environ["ATOM_K3_KDA_FUSED_LAUNCH"] = cfg
    try:
        row = [bench(N) for N in NS]
        out = outputs(12)
        if not ref:
            ref["o"] = out
        diff = float((out - ref["o"]).abs().max())
        print(f"{cfg or 'default':40s} " + " ".join(f"N={N}:{t:6.2f}" for N, t in zip(NS, row)) + f"  maxdiff vs first {diff:.2e}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{cfg:40s} ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)
