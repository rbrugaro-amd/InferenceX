"""chain_bench.py <out_dir>: one Kimi-K3.1 latent-MoE decode layer on vLLM's fused chain (Inferact/amd-kernels entries,
`amd_kernels.moe.latent_moe_common` + `gemm.bf16_common`), TP8 on 8 GPUs, CUDA-graph replay, rows FMOE_ROWS.

Per layer, as vLLM's akr_moe.forward runs it (mono off, shared experts forked after the down projection):
  router GEMM + sigmoid/bias top-16 + BM16 sort aux (one launch) -> latent down projection + MXFP4 quant (one launch)
  -> [alt stream: shared experts gate_up -> SiTU-like act -> down, bf16, TP partial]
  -> routed experts (stage 1 + act + stage 2, slot sum) -> join -> latent all-reduce + RMSNorm + this rank's up-projection
     shard, added into the shared partial's columns (one launch) -> the final all-reduce of [M, 7168] (aiter custom AR,
     as ATOM's tensor_model_parallel_all_reduce; vLLM defers it into the next layer's fused AR + AttnRes).
FMOE_LAYERS (4) layers of random weights rotate (the experts alone are 1.9 GB a layer a rank: HBM, not MALL). Routing:
the router's own on request-correlated rows (5 verify rows of a request share a base vector, FMOE_NOISE), so the
distinct experts per step resemble served traffic (375 of 896 at 80 rows on AgentX-like prompts). Prints per rows: the
whole chain per layer and each piece alone (slowest rank, median of rounds), distinct experts.
Run in the nightly image with ext/amd-kernels on PYTHONPATH (notes/tp8dcp8/fmoe/chain_bench_job.sh).
"""

import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

TP, E, H, LAT, TOPK, UPN = 8, 896, 7168, 3584, 16, 896
SI = 768  # shared intermediate a rank
I2 = 768  # routed 2 * intermediate a rank


def worker(rank, port, out_dir):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=TP)
    group = dist.group.WORLD
    dev = torch.device("cuda", rank)
    import amd_kernels.gemm.bf16_common as G
    import amd_kernels.moe.latent_moe_common as L
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    rows_list = [int(r) for r in os.environ.get("FMOE_ROWS", "80,100,120").split(",")]
    nl = int(os.environ.get("FMOE_LAYERS", "4"))
    rounds = int(os.environ.get("FMOE_ROUNDS", "7"))
    noise = float(os.environ.get("FMOE_NOISE", "0.35"))
    ca = CustomAllreduce(group=group, device=dev, max_size=64 * 1024 * 1024)
    comm = L.latent_tail_comm(rank, group, dev, up_rows=UPN, latent=LAT)
    same = torch.Generator(device="cuda").manual_seed(1)
    own = torch.Generator(device="cuda").manual_seed(100 + rank)

    def rn(g, *shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    def u8(g, n, lo=0, hi=256):
        return torch.randint(lo, hi, (n,), generator=g, dtype=torch.uint8, device="cuda")

    layers = []
    for _ in range(nl):
        w = {
            "gate": rn(same, E, H, scale=0.02), "bias": rn(same, E, scale=0.01, dtype=torch.float32),
            "down": rn(same, LAT, H, scale=0.02), "norm": 1 + rn(same, LAT, scale=0.1),
            "up": rn(own, UPN, LAT, scale=0.02), "gu": rn(own, 2 * SI, H, scale=0.02), "sd": rn(own, H, SI, scale=0.02),
        }
        # the routed experts act on the latent (LAT), not the hidden size
        w["moe"] = L.moe_weights(u8(own, E * I2 * LAT // 2).view(E, I2, LAT // 2),
                                 u8(own, E * I2 * (LAT // 32), 118, 124),
                                 u8(own, E * LAT * (I2 // 4)).view(E, LAT, I2 // 4), u8(own, E * LAT * 16, 118, 124))
        layers.append(w)
    torch.cuda.synchronize()
    # one non-default stream for warm-ups, capture and replay (amd_kernels keys its workspaces by stream; a capture
    # stream must not be the legacy default one)
    cur = torch.cuda.Stream()
    alt = torch.cuda.Stream()
    res = []
    torch.cuda.set_stream(cur)
    for m in rows_list:
        reqs = -(-m // 5)
        base = rn(same, reqs, H).repeat_interleave(5, 0)[:m]
        x = (base + noise * rn(same, m, H)).to(torch.bfloat16).contiguous()
        aux = L.router_aux(layers[0]["gate"], m, dev, topk=TOPK, zero_moe_buf=False)
        shared = [torch.zeros(m, H, dtype=torch.bfloat16, device=dev) for _ in range(nl)]

        def shared_fn(l):
            w = layers[l]
            g, u = (x @ w["gu"].t()).chunk(2, -1)
            torch.matmul(F.silu(g) * u, w["sd"].t(), out=shared[l])

        def router(l):
            w = layers[l]
            out = L.router_sigmoid_bias_topk(x, w["gate"], w["bias"], 1.0, topk=TOPK, shuffled=False, aux=aux)
            return out, L.moe_sort_from_aux(aux, weights=w["moe"])

        def down(l):
            return G.bf16_latent_down_mxfp4_quant(x, layers[l]["down"], shuffled=False)

        state = {}

        def chain(l):
            w = layers[l]
            _, sort = router(l)
            codes, scales = down(l)
            alt.wait_stream(cur)
            with torch.cuda.stream(alt):
                shared_fn(l)
            exp = L.mxfp4_moe_experts(codes, scales, w["moe"], sort, reduce=True)
            cur.wait_stream(alt)
            L.allreduce_latent_rmsnorm_up_proj(comm, exp, w["norm"], w["up"], shared[l].narrow(1, rank * UPN, UPN),
                                               None, 1e-6)
            state["out"] = ca.custom_all_reduce(shared[l])

        # pieces alone (the experts with this layer's sort)
        sorts = [router(l)[1] for l in range(nl)]
        qs = [down(l) for l in range(nl)]
        exps = [L.mxfp4_moe_experts(*qs[l], layers[l]["moe"], sorts[l], reduce=True) for l in range(nl)]
        pieces = {
            "chain": chain,
            "router+sort": lambda l: router(l),
            "down+quant": lambda l: down(l),
            "experts": lambda l: L.mxfp4_moe_experts(*qs[l], layers[l]["moe"], sorts[l], reduce=True),
            "shared (bf16, alone)": shared_fn,
            "latent tail": lambda l: L.allreduce_latent_rmsnorm_up_proj(
                comm, exps[l], layers[l]["norm"], layers[l]["up"], shared[l].narrow(1, rank * UPN, UPN), None, 1e-6),
            "final AR": lambda l: ca.custom_all_reduce(shared[l]),
        }
        # distinct experts of the step (rank 0's router output)
        ids = router(0)[0][1]
        uniq = int(torch.unique(ids).numel())
        graphs = {}
        for name, fn in pieces.items():
            for l in range(nl):
                fn(l)
            torch.cuda.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with ca.capture(), torch.cuda.graph(g, stream=cur):
                for l in range(nl):
                    fn(l)
            g.replay()
            torch.cuda.synchronize()
            graphs[name] = g
            dist.barrier()
        times = {k: [] for k in pieces}
        for r in range(rounds):
            for name in list(pieces) if r % 2 == 0 else list(pieces)[::-1]:
                dist.barrier()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(True), torch.cuda.Event(True)
                a.record()
                for _ in range(5):
                    graphs[name].replay()
                b.record()
                b.synchronize()
                times[name].append(a.elapsed_time(b) * 1e3 / (5 * nl))
        every = [None] * TP
        dist.all_gather_object(every, times)
        rec = {"rows": m, "distinct": uniq,
               "us": {k: round(statistics.median(max(v[k][j] for v in every) for j in range(rounds)), 2) for k in pieces}}
        if rank == 0:
            print("[fmoe]", json.dumps(rec), flush=True)
        res.append(rec)
        del graphs
    if rank == 0:
        json.dump(res, open(os.path.join(out_dir, "chain_bench.json"), "w"), indent=1)
    dist.barrier()
    comm.close()
    ca.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    import socket

    import torch.multiprocessing as mp

    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker, args=(port, out_dir), nprocs=TP, join=True)
