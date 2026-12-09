# val_bf16.py MODE OUTDIR SHAPES.csv: production bf16 GEMM (aiter tgemm.mm, bf16 in/out, no bias) microbench + output check.
# MODE=base saves outputs; MODE=tuned compares with the saved base output (allclose rtol=atol=2e-2) and an fp32 reference.
# Timing: CUDA-graph replay (4 x nw calls per replay, 20 replays after 3 warm-up), nw weight copies rotated beyond the MALL.
import sys, os, torch, pandas as pd
from aiter.tuned_gemm import tgemm, get_GEMM_A16W16_config
mode, outdir, shp = sys.argv[1:4]; os.makedirs(outdir, exist_ok=True); dev = "cuda"
shapes = pd.read_csv(shp)[["M", "N", "K"]].drop_duplicates().values.tolist()
for M, N, K in shapes:
    cfg = get_GEMM_A16W16_config(M, N, K, False, str(torch.bfloat16), str(torch.bfloat16))
    name = f"{cfg.get('libtype')}:{str(cfg.get('kernelName', cfg.get('solidx')))[:70]}" if cfg else "default"
    nw = max(1, min(8, int(2 * 512e6 // (2 * N * K))))
    g = torch.Generator(device=dev); g.manual_seed(M * 1000003 + N * 7 + K)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16, generator=g)
    ws = [torch.randn(N, K, device=dev, dtype=torch.bfloat16, generator=g) / K**0.5 for _ in range(nw)]
    out = tgemm.mm(x, ws[0])
    ref = x.float() @ ws[0].float().T
    err = ((out.float() - ref).abs() / (ref.abs() + 1e-2)).gt(0.05).float().mean().item(); del ref
    f = f"{outdir}/{N}x{K}_M{M}.pt"; cmp = ""
    if mode == "base":
        torch.save(out.cpu(), f)
    else:
        bo = torch.load(f).to(dev).float(); o = out.float(); d = (o - bo).abs()
        cmp = f" allclose={torch.allclose(o, bo, rtol=2e-2, atol=2e-2)} maxabs={d.max().item():.4f}"
    outs = [tgemm.mm(x, w) for w in ws]
    torch.cuda.synchronize(); gr = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(gr):
            for r in range(4):
                for i in range(nw): outs[i] = tgemm.mm(x, ws[i])
    gr.replay(); torch.cuda.synchronize(); same = torch.equal(outs[0], out)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3): gr.replay()
    e0.record()
    for _ in range(20): gr.replay()
    e1.record(); torch.cuda.synchronize()
    print(f"RES {M} {N} {K} us={e0.elapsed_time(e1)*1e3/(80*nw):.2f} err={err:.4f} graph_same={same}{cmp} kernel={name}", flush=True)
    del ws, outs, gr, out, x; torch.cuda.empty_cache()
