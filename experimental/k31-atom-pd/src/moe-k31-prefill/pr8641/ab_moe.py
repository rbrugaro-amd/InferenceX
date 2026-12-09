# A/B of the production fused_moe for the K3.1 PP8xTP1 prefill MoE (E=896, d=3584, I=3072, top-16, SiTUv2, A4W4).
# One process per config table (AITER_CONFIG_FMOE from the env, unset = image tables / heuristic). Same seed -> same data.
# Saves outputs for a bitwise/allclose compare across variants (compare.py).
import os, sys, json, time, torch
import aiter
from aiter import dtypes, QuantType, ActivationType
from aiter.fused_moe import fused_moe, fused_topk
from aiter.ops.shuffle import shuffle_weight
from aiter.utility import fp4_utils
from aiter.test_common import run_perftest
from aiter.ops.flydsl.moe_common import DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA
tag, odir = sys.argv[1], sys.argv[2]; toks = [int(t) for t in sys.argv[3].split(",")]
iters = int(os.environ.get("AB_ITERS", "30"))
E, D, I, K = 896, 3584, 3072, 16
dev = "cuda"; dt = torch.bfloat16
q = aiter.get_torch_quant(QuantType.per_1x32)
def wq(shape, scale):
    torch.manual_seed(len(shape) * 7 + shape[1])
    w = torch.randn(shape, dtype=dt, device=dev) / scale
    qt, s = q(w, quant_dtype=dtypes.fp4x2); del w; torch.cuda.empty_cache()
    qt = qt.view(shape[0], shape[1], shape[2] // 2)
    qt = shuffle_weight(qt, layout=(16, 16)); s = fp4_utils.e8m0_shuffle(s)
    qt.is_shuffled = True
    return qt, s
t0 = time.time()
w1, w1s = wq((E, 2 * I, D), 10); w2, w2s = wq((E, D, I), 1)
print(f"[{tag}] weights ready {time.time()-t0:.0f}s cfg={os.environ.get('AITER_CONFIG_FMOE','<image>')}", flush=True)
for T in toks:
    torch.manual_seed(1000 + T)
    x = torch.randn((T, D), dtype=dt, device=dev) / 10
    score = torch.randn((T, E), dtype=dt, device=dev)
    tw, ti = fused_topk(x, score, K, True)
    kw = dict(activation=ActivationType.Situv2, quant_type=QuantType.per_1x32, doweight_stage1=False,
              beta=DEFAULT_SITUV2_BETA, linear_beta=DEFAULT_SITUV2_LINEAR_BETA, w1_scale=w1s, w2_scale=w2s, dtype=dt)
    try:
        out, us = run_perftest(fused_moe, x, w1, w2, tw, ti, num_warmup=5, num_iters=iters, **kw)
        out2 = fused_moe(x, w1, w2, tw, ti, **kw)
        det = bool(torch.equal(out, out2))
        torch.save(out.cpu(), f"{odir}/out_{tag}_{T}.pt")
        rec = dict(tag=tag, token=T, us=round(float(us), 1), deterministic=det, finite=bool(torch.isfinite(out).all()))
    except Exception as e:
        rec = dict(tag=tag, token=T, us=-1, error=repr(e)[:400])
    print("RESULT " + json.dumps(rec), flush=True)
