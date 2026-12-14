#!/usr/bin/env python3
"""qprobe.py: reproduce the 1-in-4 slow CUDA graphs on one GPU. Mimics the K3 decode: a Normal alt_stream made at model
build, then (MODE=high) the runner thread moves to a High-priority stream (#2604), then graphs for sizes 24..1 are
captured, each LAYERS x (main GEMM chain + a fork to alt_stream for a side GEMM + join). Prints replay ms per size.
Env: MODE=normal|high, LAYERS (60), PAD_HIGH (n extra High streams made before capture), SIDE_HIGH=1 (alt_stream High),
WARM (replays per graph before timing)."""
import os, torch, time
dev = torch.device('cuda', 0); torch.cuda.set_device(dev)
L = int(os.environ.get('LAYERS', 60)); MODE = os.environ.get('MODE', 'high')
side_prio = -1 if os.environ.get('SIDE_HIGH') == '1' else 0
alt = None if os.environ.get('ALT_LATE') == '1' else torch.cuda.Stream(dev, priority=side_prio)
W1 = torch.randn(7168, 1024, device=dev, dtype=torch.bfloat16) * .01
W2 = torch.randn(1024, 7168, device=dev, dtype=torch.bfloat16) * .01
WS = torch.randn(7168, 2048, device=dev, dtype=torch.bfloat16) * .01
WS2 = torch.randn(2048, 7168, device=dev, dtype=torch.bfloat16) * .01
pads = [torch.cuda.Stream(dev, priority=-1) for _ in range(int(os.environ.get('PAD_HIGH', 0)))]
extra = [torch.cuda.Stream(dev) for _ in range(int(os.environ.get('EXTRA_NORMAL', 0)))]
for e in extra + pads:
    with torch.cuda.stream(e): torch.ones(1, device=dev).add_(1)
if alt is None:
    alt = torch.cuda.Stream(dev, priority=side_prio)
if MODE == 'high':
    hs = torch.cuda.Stream(dev, priority=-1); torch.cuda.synchronize(); torch.cuda.set_stream(hs)
elif MODE == 'cumask':
    import ctypes
    hip = ctypes.CDLL('libamdhip64.so'); ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    words = (ncu + 31) // 32; mask = (ctypes.c_uint32 * words)(*([0xffffffff] * words))
    sp = ctypes.c_void_p(); rc = hip.hipExtStreamCreateWithCUMask(ctypes.byref(sp), ctypes.c_uint32(words), mask)
    assert rc == 0, rc
    hs = torch.cuda.ExternalStream(sp.value, device=dev); torch.cuda.synchronize(); torch.cuda.set_stream(hs)
    print('cumask stream, CUs', ncu)
def body(x):
    for _ in range(L):
        h = x @ W1
        cur = torch.cuda.current_stream()
        alt.wait_stream(cur)
        with torch.cuda.stream(alt):
            s = (x @ WS) @ WS2
        h = torch.relu(h) @ W2
        h = h * 0.5 + x
        cur.wait_stream(alt)
        x = h + s * 0.01
    return x
graphs = {}; ins = {}
pool = None
for b in range(24, 0, -1):
    x = torch.randn(b * 5, 7168, device=dev, dtype=torch.bfloat16); ins[b] = x
    if os.environ.get('NO_EAGER') != '1': body(x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool, stream=torch.cuda.current_stream() if MODE != 'normal' else None):
        y = body(x)
    pool = g.pool(); graphs[b] = (g, y)
torch.cuda.synchronize()
for b in graphs:
    for _ in range(int(os.environ.get('WARM', 3))): graphs[b][0].replay()
torch.cuda.synchronize()
res = {}
for b in sorted(graphs):
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); 
    for _ in range(10): graphs[b][0].replay()
    e1.record(); torch.cuda.synchronize(); res[b] = e0.elapsed_time(e1) / 10
print('MODE', MODE, 'env', {k: v for k, v in os.environ.items() if k.startswith(('GPU_', 'DEBUG_HIP', 'HIP_', 'PAD_', 'SIDE_', 'HSA_'))})
print('ms:', ' '.join(f'{b}:{res[b]:.2f}' for b in sorted(res)))
med = sorted(res.values())[12]
print('slow(>1.5x median):', [b for b in sorted(res) if res[b] > 1.5 * med])
