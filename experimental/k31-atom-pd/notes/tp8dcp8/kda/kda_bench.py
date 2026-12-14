"""kda_bench.py: single-GPU timing of the fused KDA decode/verify launch (replayssm_kda_fused_update) at Kimi-K3.1 TP8
shapes (12 heads x 128, f_a 128, ReplaySSM cache 16, verify window 5), with and without the output-norm epilogue
(ATOM_KIMI_KDA_ONORM_FUSION) and the value split (ATOM_K3_KDA_FUSED_VSPLIT), against the separate norm launch.
CUDA-graph replay of 40 launches over 4 rotating state sets (larger than the LLC), median of 7 rounds, us a launch.
Run in the image with the tree's atom mounted: python3 kda_bench.py"""
import statistics

import torch
import torch.nn.functional as Fn

from atom.model_ops.fla_ops.replayssm import (
    kda_onorm_counts,
    kda_split_counts,
    replayssm_kda_fused_update,
)
from atom.model_ops.kimi_k3.activations import _rmsnorm_gated_per_token_quant

DEV = "cuda"
HV, D, F, CAP, T_MAX = 12, 128, 128, 16, 5
LP = HV * D
bf16 = {"device": DEV, "dtype": torch.bfloat16}


def inputs(N, seed):
    torch.manual_seed(seed)
    T = N * T_MAX
    slots = 4 * N
    fused = torch.randn(T, 4 * LP + HV + D, **bf16)
    return dict(
        fused=fused,
        conv=torch.randn(slots, 2 + T_MAX, 3 * LP, **bf16),
        conv_w=torch.randn(3 * LP, 4, device=DEV) * 0.5,
        fb_w=torch.randn(LP, F, **bf16) / 16,
        A_log=torch.randn(HV, device=DEV),
        dt_bias=torch.randn(LP, device=DEV),
        ckpt=torch.randn(slots, HV, D, D, device=DEV) * 0.1,
        buf_k=Fn.normalize(torch.randn(slots, HV, CAP, D, device=DEV), dim=-1).to(torch.bfloat16),
        buf_u=torch.randn(slots, HV, CAP, D, **bf16) * 0.1,
        buf_g=-torch.rand(slots, HV, CAP, D, device=DEV) * 0.1,
        # a mix of steps that flush (h > CAP - 2 * T_MAX) and that append
        write_pos=torch.randint(0, CAP - T_MAX, (slots,), device=DEV, dtype=torch.int32),
        slot_idx=torch.randperm(slots, device=DEV)[:N].to(torch.int32),
        conv_idx=torch.randperm(slots, device=DEV)[:N].to(torch.int32),
        cu=torch.arange(0, T + 1, T_MAX, device=DEV, dtype=torch.int32),
        acc=torch.randint(1, T_MAX + 1, (N,), device=DEV, dtype=torch.int32),
        w=torch.rand(D, device=DEV) + 0.5,
        y=torch.empty(T, LP, device=DEV, dtype=torch.float8_e4m3fn),
        ys=torch.empty(T, 1, device=DEV),
        o=torch.empty(T, HV, D, **bf16),
    )


def launch(s, vs, on, sep):
    f = s["fused"]
    onorm = (s["w"], f[:, 3 * LP : 4 * LP], 1e-6, s["y"], s["ys"], kda_onorm_counts(torch.device(DEV))) if on else None
    replayssm_kda_fused_update(
        f[:, : 3 * LP], f[:, 4 * LP + HV :], f[:, 4 * LP : 4 * LP + HV], s["conv"].transpose(1, 2), s["conv_w"],
        s["fb_w"], s["A_log"], s["dt_bias"], s["ckpt"], s["buf_k"], s["buf_u"], s["buf_g"], s["write_pos"],
        s["slot_idx"], s["cu"], T_MAX, s["conv_idx"], None, s["acc"], o=s["o"], lower_bound=-5.0, onorm=onorm,
        vsplit=vs, split_counts=kda_split_counts(torch.device(DEV)) if vs > 1 else None)
    if sep:
        T = f.shape[0]
        _rmsnorm_gated_per_token_quant(s["o"], s["w"], f[:, 3 * LP : 4 * LP].view(T, HV, D), 1e-6, torch.float8_e4m3fn)


def bench(N, vs, on, sep):
    sets = [inputs(N, k) for k in range(4)]
    for s in sets:
        launch(s, vs, on, sep)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(40):
            launch(sets[i % 4], vs, on, sep)
    times = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000 / 40)
    return statistics.median(times)


print("N  | fused + norm launch | VS=1 onorm | VS=2 | VS=2 onorm | VS=4 | VS=4 onorm | VS=8 onorm   (us a launch)")
for N in (4, 8, 16, 21, 24):
    row = [bench(N, 1, False, True), bench(N, 1, True, False), bench(N, 2, False, False), bench(N, 2, True, False),
           bench(N, 4, False, False), bench(N, 4, True, False), bench(N, 8, True, False)]
    print(f"{N:2d} | " + " | ".join(f"{t:6.2f}" for t in row), flush=True)
print("fused alone (VS=1, no norm):", " ".join(f"N={N}: {bench(N, 1, False, False):.2f}" for N in (4, 8, 16, 21)))
