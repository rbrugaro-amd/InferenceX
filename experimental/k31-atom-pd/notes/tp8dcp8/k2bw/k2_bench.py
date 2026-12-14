"""k2_bench.py <out_dir>: Kimi-K3 mono K2 alone on 8 GPUs (TP8), timed, with the routed-weight footprint of real
layers (notes/TP8_DCP8_MONO_K2_BANDWIDTH_2026-12-11.md).

Each rank holds K2B_LAYERS (default 4) layers of random weights at the deployment's shapes and formats (FP8 o_proj /
shared experts, 896 MXFP4 experts: ~2 GB a layer a rank), so the expert stream comes from HBM, not MALL. A "step" is
the runner's: one ``begin_step`` then K2B_PER_STEP launches (tags K2_TAG0 + 1 ..) cycling over the layers. Routing is
K2's own (router GEMV + top-16 on random weights: near-uniform, ~680 distinct experts at 80 rows, which is what real
traffic touches). K2B_HOT=h1,h2,..: also run with the router bias pushing every token's picks into a hot set of h
experts (fewer distinct experts), for the time-vs-experts fit. The distinct count of every launch is read back from
K2's route table (``route`` scratch region).

Env: K2B_ROWS (20,40,60,80), K2B_STEPS (30), K2B_HOT (896), K2B_TL (0; 1: a timeline build's per-CTA stage stamps
too), K2B_NB (2 AttnRes sources). The kernel's own flags (ATOM_K3_MONO_*) are read from the environment as the server
reads them. Writes <out_dir>/k2_bench.json (rank 0) and prints a table.
Run in the nightly image with the tree's atom/ over /app/ATOM/atom (notes/tp8dcp8/k2bw/k2_bench_job.sh).
"""

import json
import os
import statistics
import sys
import time

import torch

TP = 8
K2_TAG0 = 128
CUDA = {"device": "cuda"}
FP8 = torch.float8_e4m3fn


def env_list(name, default):
    return [int(x) for x in os.environ.get(name, default).split(",") if x]


def k2_weights(rank, seed, hot):
    """One layer's K2 operands on this rank (as tests/models/test_kimi_k3_mono_wide_rows_twin.py), the router bias
    pushing every pick into ``hot`` experts when hot < E."""
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
    from atom.models.kimi_k3.mono.layouts import SCALE_GROUP_ALIGN, SCALE_ROW_ALIGN
    from atom.mono.weights.packing import pack_ptpc_fp8

    H, LAT, E = k2b.HIDDEN, k2b.LAT, k2b.E
    same = torch.Generator(**CUDA).manual_seed(seed)
    own = torch.Generator(**CUDA).manual_seed(seed * 100 + rank)

    def randn(g, *shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, **CUDA) * scale).to(dtype)

    def e8m0(g, rows, groups):
        rows = -(-rows // SCALE_ROW_ALIGN) * SCALE_ROW_ALIGN
        groups = -(-groups // SCALE_GROUP_ALIGN) * SCALE_GROUP_ALIGN
        return torch.randint(119, 124, (rows * groups,), generator=g, dtype=torch.uint8, **CUDA)

    def fp4(g, nbytes):
        return torch.randint(0, 256, (nbytes,), generator=g, dtype=torch.uint8, **CUDA)

    def fp8(g, n, k):
        return pack_ptpc_fp8(randn(g, n, k, scale=2.0, dtype=FP8))

    bias = randn(same, E, scale=0.01, dtype=torch.float32)
    if hot < E:
        perm = torch.randperm(E, generator=same, **CUDA)
        bias[perm[:hot]] += 4.0
    return {
        "ares_nw": 1 + randn(same, H, scale=0.1),
        "ares_qk": randn(same, H, scale=0.05),
        "in_nw": 1 + randn(same, H, scale=0.1),
        "w_gate": randn(same, E, H, scale=0.02),
        "bias": bias,
        "w_ld": randn(same, LAT, H, scale=0.02),
        "ln_w": 1 + randn(same, LAT, scale=0.1),
        "w_up": randn(own, k2b.UP_N, LAT, scale=0.02),
        "w_o": fp8(own, H, k1.PROJ),
        "w_o_s": torch.rand(H, generator=own, **CUDA) * 0.002 + 0.001,
        "w_sgu": fp8(own, 2 * k2b.SI, H),
        "w_sgu_s": torch.rand(2 * k2b.SI, generator=own, **CUDA) * 0.002 + 0.001,
        "w_sd": fp8(own, H, k2b.SI),
        "w_sd_s": torch.rand(H, generator=own, **CUDA) * 0.002 + 0.001,
        "w13": fp4(own, E * 2 * k2b.RI * LAT // 2),
        "w13s": e8m0(own, E * 2 * k2b.RI, LAT // 32),
        "w2": fp4(own, E * LAT * k2b.RI // 2),
        "w2s": e8m0(own, E * LAT, k2b.RI // 32),
    }


def expert_bytes():
    """One routed expert's bytes a rank: w13 + w2 (MXFP4) and their e8m0 codes."""
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b

    LAT, RI = k2b.LAT, k2b.RI
    return 2 * RI * LAT // 2 + 2 * RI * LAT // 32 + LAT * RI // 2 + LAT * RI // 32


def fixed_bytes(w):
    """The non-routed weights one launch reads on a rank: o_proj, shared gate/up and down, up, and this rank's
    eighth of the router and the latent down (each rank computes its eighth)."""
    n = lambda k: w[k].numel() * w[k].element_size()
    return n("w_o") + n("w_sgu") + n("w_sd") + n("w_up") + (n("w_gate") + n("w_ld")) // TP


def worker(rank, init, out_dir):
    torch.cuda.set_device(rank)
    import torch.distributed as dist
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    from atom.models.kimi_k3.mono.kernels import layer as k2
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1
    from atom.models.kimi_k3.mono.kernels.stages import moe as k2b
    from atom.mono.runtime.mailboxes import StepMailboxes
    from atom.mono.runtime.peer_memory import PeerBuffer
    from atom.mono.runtime.uncached import uncached_bytes

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=TP)
    group = dist.group.WORLD
    dev = torch.device("cuda", rank)
    rows_list = env_list("K2B_ROWS", "20,40,60,80")
    hots = env_list("K2B_HOT", "896")
    nlayers = int(os.environ.get("K2B_LAYERS", "4"))
    per_step = int(os.environ.get("K2B_PER_STEP", "16"))
    steps = int(os.environ.get("K2B_STEPS", "30"))
    tl_on = os.environ.get("K2B_TL", "0") == "1"
    nb = int(os.environ.get("K2B_NB", "2"))
    try:  # the tree's K2 options from their ATOM_K3_MONO_K2_* switches, as the server derives them
        from atom.models.kimi_k3.mono.build_plan import k2_options
        opts = k2_options()
    except ImportError:
        opts = {}
    keys = {n: k2.K2Build(tokens=n, nblocks=nb, w8=True, **opts) for n in rows_list}
    tkeys = {n: k2.K2Build(tokens=n, nblocks=nb, w8=True, timeline=True, **opts) for n in rows_list} if tl_on else {}
    allk = list(keys.values()) + list(tkeys.values())
    maxr = max(rows_list)
    peers = PeerBuffer(max(k2.peer_bytes(n) for n in rows_list), group, rank, TP, dev,
                       plain_bytes=max(k2.plain_bytes(k) for k in allk))
    scratch = uncached_bytes(-(-max(k2.scratch_bytes(k) for k in allk) // 256) * 256 + 16, dev)
    queue = uncached_bytes(k2b.QUEUE_BYTES, dev)
    mailboxes = StepMailboxes(peers, scratch, queue)
    # a timeline buffer per launch of a step: the timeline step runs back to back like the timed ones (no host sync
    # between launches, so the ranks stay aligned by K2's own hand-offs; launch 0 carries the step's start skew)
    per_step_env = int(os.environ.get("K2B_PER_STEP", "16"))
    tlb = torch.zeros(per_step_env, k2.BLOCKS * k2.TL_POINTS, dtype=torch.int64, device=dev)
    g = torch.Generator(**CUDA).manual_seed(7)
    x = {
        "core": (torch.randn(maxr, k1.PROJ, generator=g, **CUDA) + rank * 0.01).to(torch.bfloat16),
        "prefix": torch.randn(maxr, k1.HIDDEN, generator=g, **CUDA).to(torch.bfloat16),
        "blocks": torch.randn(maxr, nb, k1.HIDDEN, generator=g, **CUDA).to(torch.bfloat16),
    }
    p = torch.Tensor.data_ptr
    out = torch.empty(maxr, k1.HIDDEN, dtype=torch.bfloat16, **CUDA)
    prefix = torch.empty_like(x["prefix"])
    log = (lambda m: print(f"[k2b] {m}", flush=True)) if rank == 0 else (lambda m: None)
    results, launchers = [], {}
    if os.environ.get("K2B_CAL", "0") == "1":
        # HBM read calibration on every rank at once: reductions over a 4 GiB buffer (no MALL reuse)
        buf = torch.empty(1 << 30, dtype=torch.float32, device=dev).uniform_()
        cal = {}
        for name, fn in (("sum_f32", lambda: buf.sum()), ("amax_f32", lambda: buf.amax()),
                         ("sum_i64", lambda: buf.view(torch.int64).sum())):
            fn(); torch.cuda.synchronize(); dist.barrier()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(10):
                fn()
            e1.record(); torch.cuda.synchronize()
            cal[name] = round(buf.numel() * 4 * 10 / (e0.elapsed_time(e1) * 1e-3) / 1e12, 3)
        log(f"HBM read calibration (TB/s, rank 0, 8 GPUs at once): {cal}")
        results.append({"calibration": cal})
        del buf
        torch.cuda.empty_cache()
    for hot in hots:
        W = [k2_weights(rank, 11 + 17 * l + hot, hot) for l in range(nlayers)]
        torch.cuda.synchronize()
        fb = fixed_bytes(W[0])
        for n in rows_list:
            def launch(i, key, tlp=0):
                w = W[i % nlayers]
                tag = K2_TAG0 + 1 + i
                args = k2.ABI.pack({
                    "core": p(x["core"]), "w_o": p(w["w_o"]), "prefix": p(prefix),
                    "blocks": p(x["blocks"]), "blk_sm": x["blocks"].stride(0), "blk_sr": x["blocks"].stride(1),
                    "ares_nw": p(w["ares_nw"]), "ares_qk": p(w["ares_qk"]), "in_nw": p(w["in_nw"]),
                    "w_gate": p(w["w_gate"]), "bias": p(w["bias"]), "w_ld": p(w["w_ld"]),
                    "w_sgu": p(w["w_sgu"]), "w_sd": p(w["w_sd"]), "w_o_s": p(w["w_o_s"]),
                    "w_sgu_s": p(w["w_sgu_s"]), "w_sd_s": p(w["w_sd_s"]), "w13": p(w["w13"]),
                    "w13s": p(w["w13s"]), "w2": p(w["w2"]), "w2s": p(w["w2s"]),
                    "ln_w": p(w["ln_w"]), "w_up": p(w["w_up"]), "out": p(out),
                    "scratch": p(scratch), "plain": p(peers.plain),
                    "queue": p(queue) + k2b.queue_offset(tag), "peers": peers.addresses.data_ptr(),
                    "rank": rank, "layer": tag, "reset": 0, "diag": 0, "tl": tlp,
                })
                _run_compiled(launchers[key], *args, torch.cuda.current_stream())

            def step(key, ev=None, tlp=0, after=None):
                prefix.copy_(x["prefix"])  # K2 updates it in place: every step from the same rows
                mailboxes.begin_step()
                for i in range(per_step):
                    if ev is not None:
                        ev[i][0].record()
                    launch(i, key, p(tlb[i]) if tlp else 0)
                    if ev is not None:
                        ev[i][1].record()
                    if after is not None:
                        after(i)

            key = keys[n]
            t0 = time.time()
            for kk in (key, tkeys.get(n)):
                if kk is not None and kk not in launchers:
                    launchers[kk] = k2.build(kk)
            res = None
            if rank == 0:
                try:
                    from atom.mono.runtime.code_objects import launcher_code_objects
                    from atom.mono.runtime.compile import compile_kernels, kernel_resources
                    from atom.mono.runtime import kernels as rk
                    compile_kernels([(launchers[key], rk.abi(key))])
                    res = [kernel_resources(e) for e in launcher_code_objects(launchers[key])]
                except Exception as e:  # noqa: BLE001
                    res = f"{type(e).__name__}: {e}"
            step(key)
            torch.cuda.synchronize()
            dist.barrier()
            log(f"hot {hot} rows {n}: built + first step {time.time() - t0:.1f}s")
            # the distinct experts of each launch, from its route table (one untimed step)
            off = k2.scratch_layout(key)["route"][0]
            uniq = []

            def read_routes(i):
                torch.cuda.synchronize()
                pr = scratch[off: off + n * 2 * k2b.TOPK * 8].view(torch.int32).view(n, 2 * k2b.TOPK, 2)
                uniq.append(int(pr[:, :k2b.TOPK, 0].clamp(0, k2b.E - 1).unique().numel()))

            step(key, after=read_routes)
            dist.barrier()
            ev = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(per_step)]
            per, tot = [], []
            for s in range(steps):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                step(key, ev)
                e1.record()
                torch.cuda.synchronize()
                per += [ev[i][0].elapsed_time(ev[i][1]) * 1000 for i in range(per_step)]
                tot.append(e0.elapsed_time(e1) * 1000)
            dist.barrier()
            med = statistics.median(per)
            u = statistics.mean(uniq)
            rb = u * expert_bytes()
            rec = {"hot": hot, "rows": n, "opts": opts, "res": res, "us_med": round(med, 2), "us_p10": round(sorted(per)[len(per) // 10], 2),
                   "us_p90": round(sorted(per)[9 * len(per) // 10], 2), "step_us_med": round(statistics.median(tot), 1),
                   "distinct_mean": round(u, 1), "distinct": uniq, "routed_MB": round(rb / 1e6, 1),
                   "fixed_MB": round(fb / 1e6, 1), "routed_TBps": round(rb / (med * 1e-6) / 1e12, 3),
                   "all_TBps": round((rb + fb) / (med * 1e-6) / 1e12, 3)}
            if tl_on:
                tkey = tkeys[n]
                step(tkey, tlp=1)  # build
                torch.cuda.synchronize()
                dist.barrier()
                step(tkey, tlp=1)
                torch.cuda.synchronize()
                # launch 0 holds the step's start skew between ranks: left out
                rec["timeline"] = [tlb[i].view(k2.BLOCKS, k2.TL_POINTS).cpu().tolist() for i in range(1, per_step)]
                dist.barrier()
            if rank == 0:
                log({k: v for k, v in rec.items() if k not in ("distinct", "timeline")})
            results.append(rec)
        del W
        torch.cuda.empty_cache()
    if rank == 0:
        meta = {"env": {k: v for k, v in os.environ.items() if k.startswith(("ATOM_", "K2B_"))},
                "expert_bytes": expert_bytes(), "per_step": per_step, "layers": nlayers, "time": time.time()}
        json.dump({"meta": meta, "results": results}, open(os.path.join(out_dir, "k2_bench.json"), "w"))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    import torch.multiprocessing as mp

    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    store = os.path.join(out_dir, f"store.{os.getpid()}")
    mp.spawn(worker, args=(f"file://{store}", out_dir), nprocs=TP, join=True)
