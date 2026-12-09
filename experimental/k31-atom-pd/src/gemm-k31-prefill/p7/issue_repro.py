# Minimal repro (aiter 0f8e5c18d, MI355X gfx950): fp8 per-token a8w8 bpreshuffle GEMM, N=67584 K=7168, default dispatch
# (no tuned row) at M not a multiple of 128 with ceil(M/128)*128*N*2 > 2^31 -> whole output rows near the start are wrong.
# Also: FlyDSL 8-wave kernel raises for M*N*2 >= 2^31.  Run: python3 issue_repro.py
import torch, aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_flydsl
N, K = 67584, 7168
torch.manual_seed(0)
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8); wsh = shuffle_weight(wq, layout=(16, 16)); del w
wref = wq.float() * ws
for M in (15800, 15872, 15887, 16000, 16200, 16300, 16384):
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); xq, xs = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8); del x
    out = aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, dtypes.bf16)          # default path: CK heuristic kernel
    ref = (xq.float() * xs) @ wref.T
    bad = ((out.float() - ref).abs() / (ref.abs() + 1e-2)) > 0.05
    rows = bad.any(1).nonzero().flatten()
    print(f"M={M:5d} M%128={M%128:3d} ceil128(M)*N*2={-(-M//128)*128*N*2:>10d} (2^31={2**31}) bad_frac={bad.float().mean().item():.5f}"
          + (f" bad_rows={len(rows)} [{int(rows[0])}..{int(rows[-1])}]" if len(rows) else ""), flush=True)
    try:
        Y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        gemm_a8w8_bpreshuffle_flydsl(xq, wsh, xs, ws, Y, {"libtype": "flydsl", "kernelId": 1000031, "splitK": 0,
                                                          "kernelName": "flydsl_bpreshuffle_8w_256x256x128_F8_F8_B16_3x4"})
        print("        FlyDSL 8w OK")
    except Exception as e:
        print("        FlyDSL 8w raises:", str(e)[:110])
    del out, ref, bad, Y; torch.cuda.empty_cache()
