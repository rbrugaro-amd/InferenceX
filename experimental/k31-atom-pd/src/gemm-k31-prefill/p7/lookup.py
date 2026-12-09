# lookup.py: with the v3 pre-drop table mounted, which row/kernel does the production op pick for 67584x7168 at M 15888..16384, and is it right?
import torch, aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.gemm_op_a8w8 import get_GEMM_config_with_quant_type
from aiter.ops.gemm_op_common import get_padded_m
from aiter.jit.core import AITER_CONFIGS
N, K = 67584, 7168; tf = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE
for M in (15887, 15888, 16000, 16200, 16300, 16384):
    c = get_GEMM_config_with_quant_type(M, N, K, dtypes.fp8, tf)
    print(M, "gl0", get_padded_m(M, N, K, 0), "gl1", get_padded_m(M, N, K, 1), "->", None if c is None else (c["kernelName"], c.get("kernelId")), flush=True)
torch.manual_seed(0)
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8); wsh = shuffle_weight(wq, layout=(16, 16)); del w
for M in (16200, 16300):
    xq, xs = aiter.pertoken_quant(torch.randn(M, K, device="cuda", dtype=torch.bfloat16), quant_dtype=dtypes.fp8)
    try:
        out = aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, dtypes.bf16); torch.cuda.synchronize(); print(M, "production op OK")
    except Exception as e:
        import traceback; print(M, "production op RAISES", type(e).__name__, str(e)[:200]); traceback.print_exc(limit=-4)
