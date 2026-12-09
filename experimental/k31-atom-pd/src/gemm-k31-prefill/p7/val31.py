# val31.py: production op with v3_1 mounted, 67584x7168 at M around/above 15888: which kernel, error vs fp32 reference, time; gl0/gl1 map.
import torch, aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.gemm_op_a8w8 import get_GEMM_config_with_quant_type
from aiter.ops.gemm_op_common import get_padded_m
from aiter.jit.core import AITER_CONFIGS
tf = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE
for M in (8200, 9000, 12000, 15000, 15887, 16257): print("padmap", M, "gl0", get_padded_m(M, 49408, 7168, 0), "gl1", get_padded_m(M, 49408, 7168, 1))
N, K = 67584, 7168; torch.manual_seed(0)
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8); wsh = shuffle_weight(wq, layout=(16, 16)); del w; wref = wq.float() * ws
for M in (15000, 15800, 15887, 15888, 15950, 16000, 16100, 16128, 16200, 16256, 16300, 16384):
    c = get_GEMM_config_with_quant_type(M, N, K, dtypes.fp8, tf)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); xq, xs = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8); del x
    try:
        out = aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, dtypes.bf16)
    except Exception as e:
        print(f"M={M} RAISES {str(e)[:120]}", flush=True); continue
    ref = (xq.float() * xs) @ wref.T
    bad = (((out.float() - ref).abs() / (ref.abs() + 1e-2)) > 0.05).float().mean().item()
    f = lambda: aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, dtypes.bf16); f(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    for _ in range(10): f()
    e1.record(); torch.cuda.synchronize()
    print(f"M={M} us={e0.elapsed_time(e1)*100:.0f} badfrac={bad:.5f} kernel={None if c is None else c['kernelName']}", flush=True)
    del out, ref; torch.cuda.empty_cache()
