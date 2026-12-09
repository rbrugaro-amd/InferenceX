# val.py MODE OUTDIR [NK ...]: Kimi-K3.1 PP8xTP1 prefill a8w8_bpreshuffle microbench + output check on one GPU.
# MODE=base: the image as shipped (default kernels for these shapes); saves every output to OUTDIR.
# MODE=tuned: run with the tuned CSV + rebuilt .so mounted; compares every output with the saved base output.
# Per (N,K,M): the production op aiter.gemm_a8w8_bpreshuffle (what ATOM's ptpc_fp8 linear calls), timed by CUDA-graph
# replay (4 x nw calls per replay, 20 replays after 3 warm-up) with nw weight copies rotated so the set exceeds the MALL.
# Inputs are seeded per (M,N,K) so base and tuned see identical data (checked by an input checksum).
import sys, os, torch, aiter
from aiter import dtypes
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.gemm_op_a8w8 import get_GEMM_config_with_quant_type
from aiter.jit.core import AITER_CONFIGS

mode, outdir = sys.argv[1], sys.argv[2]
NK = [tuple(map(int, s.split("x"))) for s in (sys.argv[3:] or
      "49408x7168 12288x7168 7168x12288 7168x6144 4096x1536 18432x1536 67584x7168 7168x33792".split())]
MS = [int(m) for m in os.environ.get("VAL_MS", "16,20,32,50,64,100,128,200,256,300,385,512,700,1024,1500,2048,"
                                     "2177,3000,3584,4096,4881,6825,8084,8139,8189,8192").split(",")]
os.makedirs(outdir, exist_ok=True)
tf = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE
dev = "cuda"
for N, K in NK:
    nw = max(1, min(8, int(2 * 512e6 // (N * K))))
    g = torch.Generator(device=dev); g.manual_seed(N * 7 + K)
    ws = [torch.randn(N, K, device=dev, dtype=torch.bfloat16, generator=g) / K**0.5 for _ in range(nw)]
    wq = [aiter.pertoken_quant(w, quant_dtype=dtypes.fp8) for w in ws]
    wsh = [(shuffle_weight(q, layout=(16, 16)), s) for q, s in wq]
    del ws
    for M in MS:
        if N == 18432 and M <= 384:  # the image already has tuned rows there; not part of this tune
            continue
        cfg = get_GEMM_config_with_quant_type(M, N, K, dtypes.fp8, tf)
        name = "default" if cfg is None else f"{cfg['libtype']}:{str(cfg['kernelName'])[:70]}"
        g.manual_seed(M * 1000003 + N * 7 + K)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
        xq, xs = aiter.pertoken_quant(x, quant_dtype=dtypes.fp8)
        out = aiter.gemm_a8w8_bpreshuffle(xq, wsh[0][0], xs, wsh[0][1], None, dtypes.bf16)
        ref = (xq.float() * xs) @ (wq[0][0].float() * wq[0][1]).T
        err = ((out.float() - ref).abs() / (ref.abs() + 1e-2)).gt(0.05).float().mean().item()
        del ref
        cs = float(xq.float().sum() + xs.sum())
        f = f"{outdir}/{N}x{K}_M{M}.pt"
        cmp = ""
        if mode == "base":
            torch.save({"out": out.cpu(), "cs": cs}, f)
        else:
            b = torch.load(f)
            assert abs(b["cs"] - cs) < 1e-3 * max(1.0, abs(cs)), "input mismatch"
            bo = b["out"].to(dev).float(); o = out.float()
            d = (o - bo).abs()
            ok = torch.allclose(o, bo, rtol=2e-2, atol=2e-2)
            cmp = (f" allclose={ok} maxabs={d.max().item():.4f} meanabs={d.mean().item():.2e}"
                   f" exact={torch.equal(out.cpu(), b['out'])}")
            del bo, o, d, b
        outs = [None] * nw
        for i in range(nw): outs[i] = aiter.gemm_a8w8_bpreshuffle(xq, wsh[i][0], xs, wsh[i][1], None, dtypes.bf16)
        torch.cuda.synchronize(); gr = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            with torch.cuda.graph(gr):
                for r in range(4):
                    for i in range(nw): outs[i] = aiter.gemm_a8w8_bpreshuffle(xq, wsh[i][0], xs, wsh[i][1], None, dtypes.bf16)
        gr.replay(); torch.cuda.synchronize()
        same = torch.equal(outs[0], out)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(3): gr.replay()
        e0.record()
        for _ in range(20): gr.replay()
        e1.record(); torch.cuda.synchronize()
        us = e0.elapsed_time(e1) * 1e3 / (20 * 4 * nw)
        tf_s = 2 * M * N * K / us / 1e6
        print(f"RES {M} {N} {K} us={us:.2f} tflops={tf_s:.0f} err={err:.4f} graph_same={same}{cmp} kernel={name}", flush=True)
        del outs, gr, out, x, xq, xs; torch.cuda.empty_cache()
    del wq, wsh; torch.cuda.empty_cache()
