"""combine_check.py: torchrun --nproc-per-node 8 combine_check.py -- ATOM_K3_DSA_FUSED_COMBINE's call path
(atom/model_ops/kimi_k3/dsa_combine.py) on 8 GPUs against the amd_kernels package's reference (fp32 math), at the
decode widths (5..120 rows), with ATOM's per-row empty-shard mask (owned_counts == 0) passed as one request a row, and
the output gate. Prints the worst cosine / max error over rows and ranks; exits 1 on a miss."""
import math
import sys
import types

import torch
import torch.distributed as dist

from amd_kernels.attention.dcp8_lse_combine_vup_mla_h12_kv512.reference import combine_reference
from atom.model_ops.kimi_k3 import dsa_combine

dist.init_process_group("nccl")
r = dist.get_rank()
torch.cuda.set_device(r)
dev = torch.device("cuda", r)
cpu = dist.new_group(backend="gloo")
grp = types.SimpleNamespace(world_size=8, rank_in_group=r, cpu_group=cpu)
assert dsa_combine.prepare(grp, 96, 128, 512, 120), "communicator not built"
ok = True
for T in (5, 16, 80, 120):
    g = torch.Generator(device="cpu").manual_seed(1000 + T)  # every rank draws every rank's inputs alike
    xs = [torch.randn(T, 96, 512, generator=g).to(torch.bfloat16).to(dev) for _ in range(8)]
    lses = [(torch.randn(T, 96, generator=g) * 3).to(dev) for _ in range(8)]
    owned = [torch.randint(0, 3, (T,), generator=g, dtype=torch.int32).to(dev) for _ in range(8)]
    w = (torch.randn(96, 512, 128, generator=g) * 0.05).to(torch.bfloat16).to(dev)
    gates = [torch.randn(T, 1536, generator=g).to(torch.bfloat16).to(dev) for _ in range(8)]
    w_t = w.transpose(1, 2).contiguous()  # MLAAttention.W_UV_akr's layout
    for gated in (False, True):
        out = dsa_combine.combine(xs[r], lses[r], w_t, owned[r], gates[r] if gated else None)
        assert out is not None, "fused combine declined"
        torch.cuda.synchronize()
        qsl = [torch.arange(T + 1, dtype=torch.int32, device=dev)] * 8
        ref = combine_reference(xs, lses, w, r, seq_lens=owned, query_start_loc=qsl,
                                gate=gates[r] if gated else None)
        o, f = out.float().reshape(T, -1), ref.float().reshape(T, -1)
        cos = torch.nn.functional.cosine_similarity(o, f, dim=1)
        rowmax = f.abs().amax(1).clamp_min(1e-6)
        err = ((o - f).abs().amax(1) / rowmax).max().item()
        empty = (torch.stack(owned) == 0).all(0)  # rows empty on every rank: zero output
        good = (cos[~empty].min().item() > 0.9999 if (~empty).any() else True) and err <= 2 ** -7 + 1e-6
        good = good and torch.all(o[empty] == 0).item()
        ok &= good
        print(f"rank {r} T={T} gated={gated} min cos {cos[~empty].min().item():.6f} max err/rowmax {err:.2e} "
              f"empty rows {int(empty.sum())} {'OK' if good else 'MISS'}", flush=True)
dist.barrier()
t = torch.tensor([int(ok)], device=dev)
dist.all_reduce(t, op=dist.ReduceOp.MIN)
if r == 0:
    print("combine_check:", "PASS" if t.item() else "FAIL", flush=True)
dist.destroy_process_group()
sys.exit(0 if t.item() else 1)
