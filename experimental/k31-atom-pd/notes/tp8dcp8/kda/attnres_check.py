"""attnres_check.py: torchrun --nproc-per-node 8 attnres_check.py -- ATOM_K3_AKR_ATTNRES_AR's call path
(atom/models/kimi_k3/akr_attnres.py SiteFusion on a real ATOM AttnRes site) on 8 GPUs, against what the stock path computes:
the all-reduce of the partials (rank order, fp32, one bf16 rounding) then ATOM's `_attn_res_fused` (apply_attn_res with
add_hidden = the reduced delta, out_norm folded). Decode widths 5..200 rows, 1/4/8 live bank rows, with and without a
prefix, eager and CUDA-graph replay. Prefix out must be bit-identical; the output within a few bf16 ulps (the fused kernel
mixes the bf16-rounded prefix, ATOM's the fp32 sum). Prints the worst cosine / max error per case; exits 1 on a miss."""
import sys
import types

import torch
import torch.distributed as dist
from torch import nn

from amd_kernels.norm import attnres_rmsnorm_common as lib
from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8.reference import attn_res_reference, reduce_reference
from atom.model_ops.attention_residual import AttnRes
from atom.models.kimi_k3 import akr_attnres

H = 7168
dist.init_process_group("nccl")
r = dist.get_rank()
torch.cuda.set_device(r)
dev = torch.device("cuda", r)
cpu = dist.new_group(backend="gloo")
comm = lib.prepare_attnres_comm(r, cpu, dev, hidden=H)
assert not isinstance(comm, str), comm
akr_attnres._comm = lambda device: comm


class W(nn.Module):
    def __init__(self, w, eps=None):
        super().__init__()
        self.weight = nn.Parameter(w, requires_grad=False)
        if eps is not None:
            self.variance_epsilon = eps


g = torch.Generator(device="cpu").manual_seed(7)
norm = W((1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16).to(dev), 1e-6)
proj = W((0.05 * torch.randn(1, H, generator=g)).to(torch.bfloat16).to(dev))
out_norm = W((1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16).to(dev), 1e-6)
ok = True
for nb in (1, 4, 8):
    # layer_idx + 1 (the MLP site's read bound) chosen so num_blocks == nb
    site = AttnRes(proj, norm, out_norm=out_norm, enabled=True, block_size=12, layer_idx=12 * (nb - 1) + 1)
    assert site.num_blocks == nb
    site.process_weights_after_loading()
    layer = types.SimpleNamespace(mlp_attn_res=site, hidden_size=H, layer_idx=nb)
    fusion = akr_attnres.SiteFusion(layer)
    assert fusion.reason is None, fusion.reason
    for M in (5, 16, 80, 120, 200):
        for has_prefix in (True, False):
            gm = torch.Generator(device="cpu").manual_seed(1000 * nb + M)
            parts = [torch.randn(M, H, generator=gm).to(torch.bfloat16).to(dev) for _ in range(8)]
            prefix = (4 * torch.randn(M, H, generator=gm)).to(torch.bfloat16).to(dev)
            bank = (4 * torch.randn(M, 8, H, generator=gm)).to(torch.bfloat16).to(dev)
            delta = reduce_reference(parts)
            # the stock path: AR, then ATOM's AttnRes (its Triton kernel)
            want_y, want_p = site(prefix if has_prefix else None, bank, delta)
            for graph in (False, True):
                pf = prefix.clone() if has_prefix else None
                if graph:
                    out_buf = {}
                    fusion(parts[r], pf.clone() if has_prefix else None, bank)  # warm
                    torch.cuda.synchronize()
                    pin = pf.clone() if has_prefix else None
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        out_buf["v"] = fusion(parts[r], pin, bank)
                    for _ in range(2):
                        if has_prefix:
                            pin.copy_(prefix)
                        gr.replay()
                    got_y, got_p = out_buf["v"]
                else:
                    got = fusion(parts[r], pf, bank)
                    assert got is not None, "fused call declined"
                    got_y, got_p = got
                torch.cuda.synchronize()
                ref_y, ref_u = attn_res_reference(delta, prefix if has_prefix else None, bank, norm.weight,
                                                  proj.weight.squeeze(0), nb, out_norm.weight)
                pexact = torch.equal(got_p, want_p) and torch.equal(got_p, ref_u)
                o, f = got_y.float(), want_y.float()
                cos = torch.nn.functional.cosine_similarity(o, f, dim=1).min().item()
                err = ((o - f).abs().amax(1) / f.abs().amax(1).clamp_min(1e-6)).max().item()
                err_ref = ((o.double() - ref_y).abs().amax(1) / ref_y.abs().amax(1)).max().item()
                err_atom = ((f.double() - ref_y).abs().amax(1) / ref_y.abs().amax(1)).max().item()
                good = pexact and cos > 0.9999 and err <= 2 ** -6
                ok &= good
                if r == 0 or not good:
                    print(f"rank {r} nb={nb} M={M} prefix={has_prefix} graph={graph} prefix-exact={pexact} "
                          f"cos(fused, atom) {cos:.6f} max err/rowmax vs atom {err:.2e}, vs fp64 ref fused {err_ref:.2e} "
                          f"atom {err_atom:.2e} {'OK' if good else 'MISS'}", flush=True)
# ---- ATOM_K3_AKR_ATTNRES_INPUT: the layer-input site on the previous MoE's partial ----
from atom.models.kimi_k3 import akr_moe  # noqa: E402

akr_moe.layer_chain = lambda moe: types.SimpleNamespace(reason=None)
prev = types.SimpleNamespace(block_sparse_moe=types.SimpleNamespace(takes_row_tail=lambda rows: False),
                             _forward_hooks={}, _forward_pre_hooks={})
in_norm_q = W(out_norm.weight.data.clone(), 1e-6)
in_norm_q.use_fused_quant, in_norm_q.params_dtype = True, torch.float8_e4m3fn
from aiter import QuantType  # noqa: E402

in_norm_q.quant_type = QuantType.per_Token
for layer_idx in (13, 24, 84):  # mid-block, closing (bank row 2), closing (row 7)
    for quant in (False, True):
        site = AttnRes(proj, norm, out_norm=in_norm_q if quant else out_norm, enabled=True, block_size=12,
                       layer_idx=layer_idx)
        site.process_weights_after_loading()
        cur = types.SimpleNamespace(self_attention_attn_res=site, hidden_size=H, layer_idx=layer_idx)
        insite = akr_attnres.InputSite(cur, prev)
        closes = layer_idx % 12 == 0
        for M in (5, 80, 120):
            assert insite.defers(M), insite.reason
            gm = torch.Generator(device="cpu").manual_seed(77 * layer_idx + M)
            parts = [torch.randn(M, H, generator=gm).to(torch.bfloat16).to(dev) for _ in range(8)]
            prefix = (4 * torch.randn(M, H, generator=gm)).to(torch.bfloat16).to(dev)
            bank = (4 * torch.randn(M, 8, H, generator=gm)).to(torch.bfloat16).to(dev)
            delta = reduce_reference(parts)
            bank_s, bank_f = bank.clone(), bank.clone()
            want_y, want_p = site(prefix.clone(), bank_s, delta, None, close_block=True)
            got_y, got_p = insite(parts[r], prefix.clone(), bank_f)
            torch.cuda.synchronize()
            cos_stock = err_stock = None
            if quant:
                # both FP8 (fused: quant of the bf16 output; stock: of the fp32 mix) against the stock bf16 mix
                deq = lambda t: t[0].float() * t[1].float()  # noqa: E731
                ref_site = AttnRes(proj, norm, out_norm=out_norm, enabled=True, block_size=12, layer_idx=layer_idx)
                ref_site.process_weights_after_loading()
                ref_y, _ = ref_site(prefix.clone(), bank.clone(), delta, None, close_block=True)
                o, f, sq = deq(got_y), ref_y.float(), deq(want_y)
                cos_stock = torch.nn.functional.cosine_similarity(sq, f, dim=1).min().item()
                err_stock = ((sq - f).abs().amax(1) / f.abs().amax(1)).max().item()
            else:
                o, f = got_y.float(), want_y.float()
            cos = torch.nn.functional.cosine_similarity(o, f, dim=1).min().item()
            err = ((o - f).abs().amax(1) / f.abs().amax(1).clamp_min(1e-6)).max().item()
            if closes:
                pex = got_p is None and want_p is None and torch.equal(bank_f, bank_s)
            else:
                pex = torch.equal(got_p, want_p) and torch.equal(bank_f, bank)
            if quant:  # no worse than the stock FP8 path's own quantization error
                good = pex and cos >= cos_stock - 2e-4 and err <= 1.5 * err_stock + 1e-3
            else:
                good = pex and cos > 0.9999 and err <= 2 ** -6
            ok &= good
            if r == 0 or not good:
                print(f"rank {r} input layer={layer_idx} quant={quant} M={M} prefix/bank exact={pex} cos {cos:.6f} "
                      f"max err/rowmax {err:.2e}"
                      + (f" (stock FP8 vs bf16 mix: cos {cos_stock:.6f} err {err_stock:.2e})" if quant else "")
                      + f" {'OK' if good else 'MISS'}", flush=True)

dist.barrier()
t = torch.tensor([int(ok)], device=dev)
dist.all_reduce(t, op=dist.ReduceOp.MIN)
if r == 0:
    print("attnres_check:", "PASS" if t.item() else "FAIL", flush=True)
comm.close()
dist.destroy_process_group()
sys.exit(0 if t.item() else 1)
