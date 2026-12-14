# torchrun --nproc-per-node 8 front_variants.py : time front gather variants per backend at T=8192/16384
import os, torch
from aiter.dist.parallel_state import ensure_model_parallel_initialized, init_distributed_environment, set_custom_all_reduce
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
set_custom_all_reduce(True); init_distributed_environment(8, rank, "env://", rank); ensure_model_parallel_initialized(8, 1)
from aiter.tuned_gemm import tgemm
from atom.distributed import tp_rows
from atom.distributed.tp_row_comm import SITE_MOE_FRONT
dev = torch.device("cuda", rank)
wg = (torch.randn(896, 7168, device=dev) / 85).bfloat16(); wd = (torch.randn(3584, 7168, device=dev) / 85).bfloat16()
wcat = torch.cat([wd, wg]).contiguous()
def t(fn, reps=30):
    for _ in range(5): fn()
    s = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]; e = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for a, b in zip(s, e): a.record(); fn(); b.record()
    torch.cuda.synchronize(); return sorted(a.elapsed_time(b) * 1000 for a, b in zip(s, e))[reps // 2]
for backend in ["nccl", "ca", "fly"]:
    os.environ["ATOM_K3_ROW_TAIL_COMM"] = backend
    for T in [8192, 16384]:
        x = torch.randn(T, 7168, device=dev).bfloat16()
        rows = tp_rows.TpRowShard(T, 8, rank, row_tail=True); mine = rows.shard(x).contiguous()
        mm = lambda a, w: tgemm.mm(a, w, None, otype=torch.bfloat16)
        res = {}
        res["replicated"] = t(lambda: (mm(x, wg), mm(x, wd)))
        res["local_gemms"] = t(lambda: (mm(mine, wg), mm(mine, wd)))
        res["local_merged_gemm"] = t(lambda: mm(mine, wcat))
        cat = torch.cat([mm(mine, wd), mm(mine, wg)], -1)
        res["ag_4480"] = t(lambda: rows.gather(cat, SITE_MOE_FRONT))
        lat, lg = mm(mine, wd), mm(mine, wg)
        res["ag_3584+ag_896"] = t(lambda: (rows.gather(lat, SITE_MOE_FRONT), rows.gather(lg, SITE_MOE_FRONT)))
        full = rows.gather(cat, SITE_MOE_FRONT)
        res["split_copies"] = t(lambda: (full[:, :3584].contiguous(), full[:, 3584:].contiguous()))
        res["A_cat_ag_copy"] = t(lambda: (lambda f: (f[:, 3584:].contiguous(), f[:, :3584].contiguous()))(rows.gather(torch.cat([mm(mine, wd), mm(mine, wg)], -1), SITE_MOE_FRONT)))
        res["B_two_ag"] = t(lambda: (rows.gather(mm(mine, wg), SITE_MOE_FRONT), rows.gather(mm(mine, wd), SITE_MOE_FRONT)))
        res["C_merged_ag_copy"] = t(lambda: (lambda f: (f[:, 3584:].contiguous(), f[:, :3584].contiguous()))(rows.gather(mm(mine, wcat), SITE_MOE_FRONT)))
        res["ag_7168"] = t(lambda: rows.gather(mine, "moe_input"))
        if rank == 0:
            print(backend, T, " ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)
torch.distributed.barrier()
