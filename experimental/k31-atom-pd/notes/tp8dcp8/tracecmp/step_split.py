#!/usr/bin/env python3
"""step_split.py <extract.pkl> <atom|vllm> <out.json> [label]

One row per decode iteration, ATOM (R10+/akr MoE chain, production path) and vLLM (model runner V2) the same way,
split into the functional blocks asked for in notes/VLLM_VS_ATOM_R11_DECODE_GAP_2026-12-11.md:

  MoE block        positional: every kernel (any stream) from a layer's fused router to the end of its latent tail
                   (router + sort, latent down + MXFP4 quant, routed experts + slot reduce, shared experts, latent
                   AR + norm + up_proj)
  DSA/MLA attn     indexer (q/k quant, logits, top-k, DCP merge), sparse MLA, LSE combine (+W_UV+gate), W_UK/W_UV
                   BMMs, RoPE + KV write, MLA metadata
  KDA              f/b, conv, recurrence, gated norm, state kernels
  Norm / AttnRes   AttnRes, RMSNorm, per-token quant, embedding, elementwise
  Dense GEMM       every GEMM outside the MoE block (KDA in/o_proj, DSA q_a/q_b/wq_b/g_proj/o_proj, layer-0 MLP)
  Comm             TP all-reduce (incl. vLLM's fused AR+AttnRes+RMSNorm, listed apart too), DCP gathers
  LM head          target LM head + vocab exchange
  Drafter          the DSpark draft pass (ATOM: propose_dspark + draft_kv_ring GPU regions; vLLM: from
                   _prepare_dflash_inputs to the window end)
  Sampling / prep  rejection, sampling, KDA state commit, step prep (everything else outside the verify forward)
  idle             in-verify idle (GPU idle inside the verify forward: launch gaps between graph nodes, joins)
                   and between-step idle (the rest of the period)

Per category: kernel-duration sum and wall-attributed time (each busy instant split evenly across the kernels running
then, so the wall columns add up to GPU busy). sync = collective kernels' time beyond 2x their median at the same B
(waiting for a late rank). host_stall = vLLM prep phase longer than 0.6 ms (host-paced step).
Layer blocks: a layer runs from the end of the previous layer's latent tail to the end of its own; 'attn' part = up to
the router (incl. the previous MoE's final AR, AttnRes, attention, o_proj, AR), 'moe' part = router..latent tail end.
Stdlib only."""
import os, bisect, collections, json, pickle, re, statistics, sys

DRAFT_V = re.compile(r"_prepare_dflash_inputs")
R = lambda s: re.compile(s, re.I)
LMH = R(r"n20480|vocab_gather|gemm_band_stream|_masked_embedding")
FUSED_AR = R(r"^allreduce_attnres_rmsnorm")
COMM = R(r"allreduce|cross_device|lamport|custom_ar|quick_?reduce|reduce_scatter|all_reduce|twoshot|oneshot|"
         r"allgather|all_to_all|all_gather|nccl|rccl|_peer_shard|_pull_ag|_push_rs")
DSA = R(r"mqa_logits|radix_topk|topk_per_row|indexer|_norm_quantize_key|_quantize_query_weights|topk_gather_merge|"
        r"select_kernel|topk_merge|pack_kernel|score_rows|sparse_mla|mla_a8w8|mla_decode|lse_combine|dcp_lse|mla_reduce|"
        r"concat_and_cache_mla|fused_qk_rope|kn_get_mla_metadata|_fused_sigmoid_mul|_patch_work_kv|dcp8_context|"
        r"_batched_gemm_a8w8|W_U|Cijk_Ailk_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x(48|32)")
KDA = R(r"kda_|_kda|causal_conv1d|replayssm|_rmsnorm_gated|recoverssm|commit|compact_conv|mamba")
GEMM = R(r"hgemm|wvSplitK|Cijk_|bf16gemm|bf16_gemm|skinny|gemm_a16w16|gemm_a16_w16|kernel_gemm_0|preshuffle|gemm_xdl|flydsl_bpreshuffle")
MOE_START = R(r"router_fused|router_sigmoid")
MOE_END = R(r"latent_tail")
CATS = ["MoE block", "DSA/MLA attention", "KDA", "Norm / AttnRes / quant", "Dense GEMM", "Comm: TP all-reduce",
        "Comm: fused AR+AttnRes+RMSNorm (vLLM)", "Comm: DCP gathers", "LM head + vocab", "Drafter", "Sampling / rejection / prep"]


def ncat(n):
    if LMH.search(n):
        return "LM head + vocab"
    if FUSED_AR.search(n):
        return "Comm: fused AR+AttnRes+RMSNorm (vLLM)"
    if COMM.search(n):
        return "Comm: DCP gathers" if re.search(r"allgather|all_gather|all_to_all|nccl|rccl|_peer_shard", n, re.I) else "Comm: TP all-reduce"
    if DSA.search(n):
        return "DSA/MLA attention"
    if KDA.search(n):
        return "KDA"
    if GEMM.search(n):
        return "Dense GEMM"
    return "Norm / AttnRes / quant"


def wall_split(iv):
    ev = []
    for s, e, kk in iv:
        if e > s:
            ev.append((s, 1, kk)); ev.append((e, -1, kk))
    ev.sort(key=lambda t: (t[0], t[1]))
    act = collections.Counter(); out = collections.Counter(); busy = 0.0; last = None
    for t, dlt, kk in ev:
        if last is not None and t > last:
            n = sum(act.values())
            if n:
                busy += t - last
                for a, m in act.items():
                    out[a] += (t - last) * m / n
        act[kk] += dlt
        if act[kk] == 0:
            del act[kk]
        last = t
    return out, busy


def union(iv):
    return wall_split([(s, e, 0) for s, e in iv])[1]


def main(pkl, kind, out, label=""):
    d = pickle.load(open(pkl, "rb"))
    kern = sorted(d["kern"]); kts = [x[0] for x in kern]
    if kind == "atom":
        # compute stream: 3 by default; with ATOM_HIGH_PRIORITY_COMPUTE_STREAM (#2604) it is a high-priority stream
        main_s = int(os.environ.get("STEP_MAIN_STREAM", "3"))
        g = sorted(x for x in d["gua"] if x[4] == main_s)
        dec = [x for x in g if x[2].startswith("decode[")]
    else:
        main_s = collections.Counter(x[4] for x in kern).most_common(1)[0][0]
        g = sorted(x for x in d["gua"] if x[4] == main_s)
        dec = [x for x in g if x[2].startswith("execute_context_")]
    rows = []
    for i in range(len(dec) - 1):
        a, nx = dec[i], dec[i + 1]; s0, e0 = a[0], nx[0]
        if kind == "atom":
            m = re.match(r"decode\[bs=(\d+)(?:/(\d+))?", a[2]); b = int(m.group(1)); pad = int(m.group(2) or b); ctx = 0
        else:
            m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", a[2])
            ctx = int(m.group(1)); b = int(m.group(3)); pad = b
        ks = kern[bisect.bisect_left(kts, s0):bisect.bisect_left(kts, e0)]
        if not ks:
            continue
        names = [x[2] for x in ks]
        # ---- phases
        if kind == "atom":
            s1 = a[0] + a[1]
            dr = [(x[0], x[0] + x[1]) for x in g[bisect.bisect_left(g, (s1,)):bisect.bisect_left(g, (e0,))]
                  if re.search(r"propose_dspark|draft_kv_ring", x[2])]
            ph = ["verify" if x[0] < s1 else "draft" if any(p <= x[0] < q for p, q in dr) else "post" for x in ks]
        else:
            iv0 = next((j for j, n in enumerate(names) if "vocab_gather" in n), 0)
            fin = [j for j, n in enumerate(names) if n.startswith("allreduce_attnres_rmsnorm") and "_prefix.kd" in n]
            iend = fin[0] if fin else len(names) - 1
            idr = next((j for j, n in enumerate(names) if DRAFT_V.search(n)), len(names))
            ph = ["prep" if j < iv0 else "verify" if j <= iend else "post" if j < idr else "draft" for j in range(len(names))]
        vidx = [j for j, p in enumerate(ph) if p == "verify"]
        v0 = ks[vidx[0]][0]; v1 = max(ks[j][0] + ks[j][1] for j in vidx)
        if kind == "atom":
            v0 = s0; v1 = max(v1, s0 + a[1])
        # ---- MoE block, positional on the main stream: router start .. latent tail end
        moe_iv = []; rs = None
        for j in vidx:
            x = ks[j]
            if x[4] == main_s and MOE_START.search(x[2]):
                rs = x[0]
            elif x[4] == main_s and MOE_END.search(x[2]) and rs is not None:
                moe_iv.append((rs, x[0] + x[1])); rs = None
        ms = [p for p, _ in moe_iv]

        def in_moe(t):
            k = bisect.bisect_right(ms, t) - 1
            return k >= 0 and t < moe_iv[k][1]
        iv_c = []; sums = collections.Counter(); coll = []
        for x, p in zip(ks, ph):
            if p == "draft":
                c = "Drafter"
            elif p in ("prep", "post"):
                c = "LM head + vocab" if LMH.search(x[2]) and kind == "vllm" and p == "post" else "Sampling / rejection / prep"
            elif in_moe(x[0]):
                c = "MoE block"
            else:
                c = ncat(x[2])
            iv_c.append((x[0], min(x[0] + x[1], e0), c)); sums[c] += x[1]
            if COMM.search(x[2]) or MOE_END.search(x[2]):
                coll.append((x[2], x[1]))
        wall, busy = wall_split(iv_c)
        vbusy = union([(x[0], min(x[0] + x[1], v1)) for x, p in zip(ks, ph) if p == "verify"])
        # ---- layer blocks
        tails = [ks[j] for j in vidx if ks[j][4] == main_s and MOE_END.search(ks[j][2])]
        routers = [ks[j] for j in vidx if ks[j][4] == main_s and MOE_START.search(ks[j][2])]
        layers = []
        for li in range(1, len(tails)):
            L0 = tails[li - 1][0] + tails[li - 1][1]; L1 = tails[li][0] + tails[li][1]
            r = next((y for y in routers if L0 <= y[0] < L1), None)
            if r is None:
                continue
            seg = names[bisect.bisect_left(kts, L0) - bisect.bisect_left(kts, s0):bisect.bisect_left(kts, r[0]) - bisect.bisect_left(kts, s0)]
            sj = " ".join(seg)
            typ = "KDA" if KDA.search(sj) else "DSA" if re.search(r"sparse_mla|mla_a8w8", sj) else "dense"
            layers.append((typ, (r[0] - L0) / 1e3, (L1 - r[0]) / 1e3, L0, r[0], L1))
        lb = collections.defaultdict(float); lc = collections.Counter()
        for typ, at, mo, *_ in layers:
            lb[typ + " attn"] += at; lb[typ + " moe"] += mo; lc[typ] += 1
        phs = {}
        for x, p in zip(ks, ph):
            lo, hi = phs.get(p, (x[0], x[0] + x[1])); phs[p] = (min(lo, x[0]), max(hi, x[0] + x[1]))
        rows.append(dict(i=i, b=b, pad=pad, ctx=ctx, t=round((s0 - dec[0][0]) / 1e6, 3), period=round((e0 - s0) / 1e3, 3),
                         busy=round(busy / 1e3, 3), idle=round((e0 - s0 - busy) / 1e3, 3),
                         verify_span=round((v1 - v0) / 1e3, 3), idle_in_verify=round((v1 - v0 - vbusy) / 1e3, 3),
                         idle_between=round(((e0 - s0) - busy - (v1 - v0 - vbusy)) / 1e3, 3),
                         phase_ms={p: round((v[1] - v[0]) / 1e3, 3) for p, v in phs.items()},
                         sum_ms={k: round(v / 1e3, 4) for k, v in sums.items()},
                         wall_ms={k: round(v / 1e3, 4) for k, v in wall.items()}, n_k=len(ks),
                         layers=dict(n=dict(lc), ms={k: round(v, 4) for k, v in lb.items()},
                                     covered=round(sum(lb.values()), 3)),
                         _coll=coll))
    med = collections.defaultdict(list)
    for r in rows:
        for n, du in r["_coll"]:
            med[(r["b"], n)].append(du)
    medv = {k: statistics.median(v) for k, v in med.items()}
    for r in rows:
        r["sync_ms"] = round(sum(max(0.0, du - 2 * medv[(r["b"], n)]) for n, du in r.pop("_coll")) / 1e3, 3)
        r["host_stall"] = kind == "vllm" and r["phase_ms"].get("prep", 0) > 0.6
    json.dump(dict(label=label, kind=kind, pkl=pkl, rows=rows), open(out, "w"), indent=0)
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["b"], r["ctx"])].append(r)
    print(label, kind, "steps", len(rows))
    for kk in sorted(by):
        v = by[kk]; ok = [r for r in v if r["sync_ms"] < 0.3 and not r["host_stall"]]
        md = lambda f, vv=ok or v: round(statistics.median(f(x) for x in vv), 2)
        print(f" B={kk[0]:2d} ctx={kk[1]} n={len(v):4d} normal={len(ok):4d} period {md(lambda x: x['period'])} busy {md(lambda x: x['busy'])}"
              f" idle_in {md(lambda x: x['idle_in_verify'])} idle_btw {md(lambda x: x['idle_between'])} verify {md(lambda x: x['verify_span'])}"
              f" layers {md(lambda x: x['layers']['covered'])} {v[0]['layers']['n']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
