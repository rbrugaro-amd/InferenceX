# repro.py: Kimi-K3.1 dense layer-0 gate_up, fp8 per-token a8w8 bpreshuffle GEMM N=67584 K=7168, at M around 2^31/(2*N) = 15887.8.
# (a) default dispatch (no tuned row): which kernel runs, fraction of outputs > 5% off an fp32 reference, where the bad elements are;
# (b) FlyDSL kernels from our tuned rows at the same M; (c) workaround: split M in two calls.
import sys, torch, pandas as pd, aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle_flydsl
from torch.profiler import profile, ProfilerActivity
N, K = 67584, 7168; dev = "cuda"; LIM = 2**31
torch.manual_seed(0)
w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) / K**0.5
wq, ws = aiter.pertoken_quant(w, quant_dtype=dtypes.fp8); wsh = shuffle_weight(wq, layout=(16, 16)); del w
wref = wq.float() * ws
def check(out, ref):
    bad = ((out.float() - ref).abs() / (ref.abs() + 1e-2)) > 0.05
    nb = int(bad.sum()); s = f"bad={nb} frac={nb/bad.numel():.5f} maxabs={(out.float()-ref).abs().max().item():.3f}"
    if nb:
        idx = bad.flatten().nonzero().flatten(); r = bad.any(1).nonzero().flatten()
        s += (f" first_bad_elem={int(idx[0])} (x2B={int(idx[0])*2} vs 2^31={LIM}) last_bad_elem={int(idx[-1])}"
              f" bad_rows={len(r)} rows[{int(r[0])}..{int(r[-1])}] cols_in_first_bad_row={int(bad[int(r[0])].sum())}")
    return s
def timeit(fn, it=10):
    fn(); torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    for _ in range(it): fn()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) * 1e3 / it
rows = {"fly8w": pd.read_csv("/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv"),
        "fly160x192": pd.read_csv("/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/cand_v3_pruned_before_67584_drop.csv")}
cfg8 = rows["fly8w"].query("N==67584 and K==7168 and M==8192").iloc[0].to_dict()
cfg160 = rows["fly160x192"].query("N==67584 and K==7168 and M==16384").iloc[0].to_dict()
for M in [int(m) for m in sys.argv[1].split(",")]:
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16); xq, xs = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8); del x
    ref = (xq.float() * xs) @ wref.T
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        out = aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, dtypes.bf16); torch.cuda.synchronize()
    kn = [e.key for e in prof.key_averages() if e.device_type.name == "CUDA"]
    us = timeit(lambda: aiter.gemm_a8w8_bpreshuffle(xq, wsh, xs, ws, None, dtypes.bf16))
    print(f"M={M} M*N*2={M*N*2} {'>' if M*N*2 >= LIM else '<'}2^31 DEFAULT us={us:.0f} {check(out, ref)}\n   kernels={kn}", flush=True)
    del out
    h = (M // 2 + 255) // 256 * 256
    f = lambda: torch.cat([aiter.gemm_a8w8_bpreshuffle(xq[:h], wsh, xs[:h], ws, None, dtypes.bf16), aiter.gemm_a8w8_bpreshuffle(xq[h:], wsh, xs[h:], ws, None, dtypes.bf16)])
    o2 = f(); print(f"   SPLIT M={h}+{M-h} (default kernel each, cat) us={timeit(f):.0f} {check(o2, ref)}", flush=True); del o2
    o3 = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
    g = lambda: (aiter.gemm_a8w8_bpreshuffle_out(o3[:h], xq[:h], wsh, xs[:h], ws), aiter.gemm_a8w8_bpreshuffle_out(o3[h:], xq[h:], wsh, xs[h:], ws))
    try: g(); torch.cuda.synchronize(); print(f"   SPLIT into one buffer (gemm_a8w8_bpreshuffle_out on row slices) us={timeit(g):.0f} {check(o3, ref)}", flush=True)
    except Exception as e: print("   SPLIT_out failed:", str(e)[:200])
    for nm, c in (("fly8w " + cfg8["kernelName"], cfg8), ("fly " + cfg160["kernelName"], cfg160)):
        Y = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        try:
            gemm_a8w8_bpreshuffle_flydsl(xq, wsh, xs, ws, Y, c); torch.cuda.synchronize()
            print(f"   FLYDSL {nm} us={timeit(lambda: gemm_a8w8_bpreshuffle_flydsl(xq, wsh, xs, ws, Y, c)):.0f} {check(Y, ref)}", flush=True)
        except Exception as e: print(f"   FLYDSL {nm} RAISES {type(e).__name__}: {str(e)[:200]}", flush=True)
        del Y
    del ref, o3, xq, xs; torch.cuda.empty_cache()
