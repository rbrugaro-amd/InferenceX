#!/usr/bin/env python3
"""mla_microbench.py [--bs 4,8,12,16,18,24] [--out out.json]: Kimi-K3.1 TP8/DCP8 sparse MLA decode, one rank, the exact
call shapes of ATOM's decode, three implementations side by side. Runs inside the ATOM v2 image on ONE GPU (mount the
atom-decode tree over /app/ATOM/atom for the FlyDSL path).

Shape: 96 gathered heads (12 local x DCP8), FP8 E4M3 Q [T, 96, 576] with T = B x 5 rows (4 draft + 1 per request;
ATOM's sparse verify runs one row per query token, max_q_len 1), FP8 KV rows of 576 bytes (kv_lora 512 + rope 64,
per-tensor scale 1.0, page size 1 = ATOM's ATOM_MLA_PAGE_SIZE default), this rank's share of each row's DSA top-2048
under DCP8 round-robin: 2048 / 8 = 256 keys a row on average (uniform 224-288 here), at local slots spread over a
100-140K-token context per request (12.5-17.5K local rows per request). 24 layers, each with its own KV cache, so a
step does not re-read one layer's gathered rows from cache.

Paths (per layer call; the per-step plan is timed apart):
  asm     aiter mla_decode_fwd, persistent, AITER_MLA_USE_OPUS unset: ATOM's template whole-row plan (per step:
          get_mla_metadata_v1 on unit placeholders, kv_granularity 2048, max_split_per_batch 1) + per layer
          atom patch_work_kv_ranges + mla_decode_fwd (mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps + kn_mla_reduce_v1_ps).
  opus    the same call with AITER_MLA_USE_OPUS=1 (opus_mla_decode_a8w8_*), if aiter plans it for this shape.
  flydsl  atom.model_ops.kimi_k3.flydsl_sparse_mla.forward (vLLM's many-head kernel, per-tensor 576-byte rows),
          PV fp16 (ATOM_K3_DSA_FLYDSL_MLA=1) and FP8 (=fp8pv, vLLM's run).
All return out [T, 96, 512] bf16 and a natural-log LSE [T, 96] for the DCP combine.

Timing: each path's 24 layer calls captured in one CUDA graph, replayed 50 times after 5 warm replays; us a layer =
replay time / 24. Kernel names of each path from one torch.profiler pass (single stream: the ROCm 10 multi-stream
name bug does not apply). Numerics: every path against an fp32 reference (dequantized Q / KV, exact softmax), and
against each other: max |err| relative to max |ref|, worst-row cosine, max LSE |diff|."""
import argparse
import json
import math
import os
import sys
import time

import torch

H, D, DV = 96, 576, 512
LAYERS = 24
FP8 = torch.float8_e4m3fn
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
SCALE = 1.0 / math.sqrt(192.0)  # K3.1 MLA softmax scale (qk_nope 128 + rope 64)


def make_case(B, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    T = 5 * B
    ctx = [int(100_000 + 40_000 * i / max(1, B - 1)) for i in range(B)]
    local = [c // 8 for c in ctx]
    base = [0]
    for n in local:
        base.append(base[-1] + n)
    nrows = base[-1]
    counts = torch.randint(224, 289, (T,), generator=g, device=dev)
    indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    indptr[1:] = torch.cumsum(counts, 0)
    cl = counts.tolist()
    layers = []
    for _ in range(LAYERS):
        kv = (torch.randn(nrows, D, generator=g, device=dev) * 0.6).to(FP8)
        q = (torch.randn(T, H, D, generator=g, device=dev) * 0.6).to(FP8)
        idx = []
        for t in range(T):
            r = t // 5
            pos = torch.randperm(local[r], generator=g, device=dev)[: cl[t]] + base[r]
            idx.append(pos.sort().values)
        layers.append(dict(q=q, kv=kv, indices=torch.cat(idx).to(torch.int32)))
    return T, indptr, layers


def reference(T, indptr, L):
    q = L["q"].float()
    kv = L["kv"].float()
    ip = indptr.cpu().tolist()
    out = torch.empty(T, H, DV, device=dev)
    lse = torch.empty(T, H, device=dev)
    for t in range(T):
        rows = kv[L["indices"][ip[t]:ip[t + 1]].long()]
        s = (q[t] @ rows.T) * SCALE  # [H, K]
        lse[t] = torch.logsumexp(s, -1)
        out[t] = torch.softmax(s, -1) @ rows[:, :DV]
    return out, lse


def compare(o, l, ro, rl):
    o, ro = o.float(), ro.float()
    err = float((o - ro).abs().max() / ro.abs().max())
    cos = float(torch.nn.functional.cosine_similarity(o.reshape(-1, DV), ro.reshape(-1, DV), dim=1).min())
    if l is None or rl is None:
        return {"max_rel_err": round(err, 5), "min_cos": round(cos, 6), "lse": None}
    l, rl = l.float().reshape(rl.shape[0], -1)[:, : rl.shape[1]], rl.float()
    fin = torch.isfinite(l) & torch.isfinite(rl)
    dl = float((l - rl)[fin].abs().max()) if bool(fin.any()) else float("nan")
    return {"max_rel_err": round(err, 5), "min_cos": round(cos, 6), "lse_max_abs": round(dl, 5),
            "lse_nonfinite": int((~fin).sum()), "lse_sample": [round(float(l[0, 0]), 4), round(float(rl[0, 0]), 4)],
            "lse_shape": list(l.shape)}


class AiterPath:
    """ATOM's persistent sparse DCP decode: template plan per step, patch + mla_decode_fwd per layer."""

    def __init__(self, T, indptr, opus):
        from aiter import get_mla_metadata_info_v1, get_mla_metadata_v1
        from aiter.ops.attention import get_mla_decode_fwd_max_splits

        if opus:
            os.environ["AITER_MLA_USE_OPUS"] = "1"
        else:
            os.environ.pop("AITER_MLA_USE_OPUS", None)
        self.T, self.indptr = T, indptr
        info = get_mla_metadata_info_v1(T, 1, H, FP8, FP8, is_sparse=True, fast_mode=True)
        self.bufs = [torch.empty(s, dtype=dt, device=dev) for s, dt in info]
        groups = get_mla_decode_fwd_max_splits(H, 1, FP8, FP8)
        self.bufs[1] = self.bufs[1][: groups + 1]
        self.cu = torch.arange(T + 1, dtype=torch.int32, device=dev)
        self.last = torch.ones(T, dtype=torch.int32, device=dev)
        self.one = torch.tensor(1.0, dtype=torch.float32, device=dev)
        self.get_md = get_mla_metadata_v1

    def plan(self):
        wmd, wi, wis, ri, rfm, rpm = self.bufs
        self.get_md(self.cu, self.cu, self.last, H, 1, True, wmd, wis, wi, ri, rfm, rpm, page_size=1,
                    kv_granularity=2048, max_seqlen_qo=1, uni_seqlen_qo=1, fast_mode=True, max_split_per_batch=1,
                    dtype_q=FP8, dtype_kv=FP8)

    def layer(self, L, o):
        from aiter.mla import mla_decode_fwd

        from atom.model_ops.sparse_mla_work_plan import patch_work_kv_ranges

        wmd, wi, wis, ri, rfm, rpm = self.bufs
        patch_work_kv_ranges(wis, wi, self.indptr, self.T)
        _, lse = mla_decode_fwd(L["q"], L["kv"].view(-1, 1, 1, D), o, self.cu, self.indptr, L["indices"], self.last, 1,
                                page_size=1, num_kv_splits=16, sm_scale=SCALE, work_meta_data=wmd, work_indptr=wi,
                                work_info_set=wis, reduce_indptr=ri, reduce_final_map=rfm, reduce_partial_map=rpm,
                                q_scale=self.one, kv_scale=self.one, return_lse=True)
        return lse


class FlyPath:
    def __init__(self, T, indptr, mode):
        os.environ["ATOM_K3_DSA_FLYDSL_MLA"] = mode
        from atom.model_ops.kimi_k3 import flydsl_sparse_mla as F

        assert F.warmup(0), "FlyDSL sparse MLA did not build"
        self.F, self.T, self.indptr = F, T, indptr

    def plan(self):
        pass

    def layer(self, L, o):
        why = self.F.call_reason(L["q"], L["kv"], self.indptr, L["indices"], o)
        assert why is None, why
        _, lse = self.F.forward(L["q"], L["kv"], self.indptr, L["indices"], SCALE, output_scale=1.0, out=o,
                                return_lse=True)
        return lse


def run_path(name, make, T, indptr, layers, refs, reps=50):
    res = {"path": name}
    try:
        p = make()
        outs = [torch.empty(T, H, DV, dtype=torch.bfloat16, device=dev) for _ in layers]
        p.plan()
        lses = [p.layer(L, o) for L, o in zip(layers, outs)]
        torch.cuda.synchronize()
        res["vs_fp32"] = [compare(outs[i], lses[i], *refs[i]) for i in range(len(refs))]
        res["first_out"] = outs[0].clone()
        res["first_lse"] = None if lses[0] is None else lses[0].clone()
        # kernel names (one eager pass of one layer, after the plan)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            p.plan(); p.layer(layers[1], outs[1]); torch.cuda.synchronize()
        names = {}
        for e in prof.key_averages():
            if e.device_type == torch.autograd.DeviceType.CUDA or getattr(e, "self_device_time_total", 0) > 0:
                names[e.key[:120]] = round(getattr(e, "device_time_total", 0) / max(1, e.count), 1)
        res["kernels_us_eager"] = names
        # graphs: the per-step plan alone, and the 24 layer calls
        for what, fn in (("plan", lambda: p.plan()),
                         ("layers", lambda: [p.layer(L, o) for L, o in zip(layers, outs)])):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                fn()
            for _ in range(5):
                gr.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(reps):
                gr.replay()
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / reps
            res[f"{what}_us"] = round(1e3 * ms / (LAYERS if what == "layers" else 1), 2)
        res["ms_per_step_24_layers_plus_plan"] = round((res["layers_us"] * LAYERS + res["plan_us"]) / 1e3, 3)
    except Exception as e:  # noqa: BLE001 - reported per path
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", default="4,8,12,16,18,24")
    ap.add_argument("--paths", default="asm,opus,flydsl_fp16pv,flydsl_fp8pv")
    ap.add_argument("--out", default="/tmp/mla_microbench.json")
    a = ap.parse_args()
    report = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cases": []}
    for B in [int(x) for x in a.bs.split(",")]:
        t0 = time.time()
        T, indptr, layers = make_case(B, 1000 + B)
        refs = [reference(T, indptr, layers[i]) for i in range(2)]
        makers = {
            "asm": lambda: AiterPath(T, indptr, False),
            "opus": lambda: AiterPath(T, indptr, True),
            "flydsl_fp16pv": lambda: FlyPath(T, indptr, "1"),
            "flydsl_fp8pv": lambda: FlyPath(T, indptr, "fp8pv"),
        }
        case = {"B": B, "rows": T, "keys_per_row_mean": round(float((indptr[1:] - indptr[:-1]).float().mean()), 1),
                "paths": []}
        for name in a.paths.split(","):
            r = run_path(name, makers[name], T, indptr, layers, refs)
            case["paths"].append(r)
        # cross-path agreement on layer 0
        done = [r for r in case["paths"] if "first_out" in r]
        cross = {}
        for i in range(len(done)):
            for j in range(i + 1, len(done)):
                cross[f"{done[i]['path']}~{done[j]['path']}"] = compare(done[i]["first_out"], done[i]["first_lse"],
                                                                        done[j]["first_out"], done[j]["first_lse"])
        case["cross"] = cross
        for r in case["paths"]:
            r.pop("first_out", None); r.pop("first_lse", None)
        os.environ.pop("AITER_MLA_USE_OPUS", None)
        report["cases"].append(case)
        line = " | ".join(f"{r['path']}: {r.get('layers_us', 'ERR')} us/layer (+plan {r.get('plan_us', '-')} us) "
                          f"err {r.get('vs_fp32', [{}])[0].get('max_rel_err', r.get('error', '')[:60])}"
                          for r in case["paths"])
        print(f"B={B} T={T}: {line}  [{time.time() - t0:.0f} s]", flush=True)
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
