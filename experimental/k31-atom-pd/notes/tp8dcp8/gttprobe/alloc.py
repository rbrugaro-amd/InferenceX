# alloc.py <gpu> <GiB> <chunk GiB> <hold s> <out json>: pinned (GTT with HSA_USERPTR_FOR_PAGED_MEM=0) host allocation probe.
import json, os, sys, time, torch
gpu, gib, chunk, hold, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
torch.cuda.set_device(gpu); torch.empty(1, device="cuda")
bufs, t = [], []
left = gib
while left > 0:
    c = min(chunk, left); t0 = time.time()
    try:
        bufs.append(torch.empty(int(c * 2**30), dtype=torch.uint8, pin_memory=True))
    except Exception as e:
        t.append({"gib": c, "error": repr(e)[:200]}); break
    bufs[-1][:: 4096].fill_(1)  # touch one byte per page
    t.append({"gib": c, "s": round(time.time() - t0, 2)}); left -= c
# GPU-side read of the first chunk (H2D bandwidth sanity)
t0 = time.time(); d = bufs[0][: 2**30].to(f"cuda:{gpu}", non_blocking=False); torch.cuda.synchronize()
json.dump({"gpu": gpu, "requested": gib, "allocated": sum(x["gib"] for x in t if "s" in x), "chunks": t,
           "h2d_1gib_s": round(time.time() - t0, 3), "pid": os.getpid()}, open(out, "w"))
time.sleep(hold)
