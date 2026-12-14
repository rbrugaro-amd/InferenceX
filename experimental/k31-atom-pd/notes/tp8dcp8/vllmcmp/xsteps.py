#!/usr/bin/env python3
"""xsteps.py <extract.pkl> <atom|vllm> <out.json> [label]: one row per decode iteration, the same way for an ATOM DSpark
decode trace and a vLLM (model runner V2) DSpark decode trace, with ONE functional category map for both.

Step window: ATOM: the decode[bs=..] GPU annotation on tid 3 to the next one; vLLM: the
execute_context_0(0)_generation_N(5N) GPU annotation on the main stream (the stream with most kernels) to the next one.
Phases inside the window:
  ATOM: 'verify' = the decode[] replay span; 'draft' = propose_dspark + draft_kv_ring GPU regions; 'post' = the rest.
  vLLM: 'prep' up to the first vocab_gather; 'verify' from there to the last target layer's AR (the
        allreduce_attnres_rmsnorm..._prefix kernel without _norm); 'post' = lm_head, rejection, KDA state commit;
        'draft' from _prepare_dflash_inputs_kernel to the window end.
Per step: period, GPU busy (union of every kernel on every stream), GPU idle, per phase span; per category the sum of
kernel durations ('sum') and the wall-attributed time ('wall': each instant of busy time split evenly across the
kernels running then, so 'wall' adds up to busy); 'sync' = the time collective kernels spent beyond 2x the median of
their name at the same B (waiting for a late rank, not moving data). Stdlib only."""
import bisect, collections, json, pickle, re, statistics, sys

CATS = [
    ("Mono K2 (o_proj+AR+AttnRes+MoE+shared, fused)", r"k3_mono_k2"),
    ("Mono K1 (AttnRes+norm+in_proj+conv+KDA, fused)", r"k3_mono_kda|k3_mono_k1"),
    ("Mono other", r"k3_mono|mono_step"),
    ("LM head + vocab exchange", r"n20480|vocab_gather|gemm_band_stream|_masked_embedding"),
    ("Drafter-only kernels (markov, SWA attn, draft MLP)", r"markov|swa_gqa|norm_rope_insert|bf16_mlp_gemm|bf16_linear_n896|reduce_gather_norm|dflash|dspark|unified_attention|_pack_tiles|pack_rows"),
    ("MoE routed experts", r"moe_experts_a4w4|mfma_moe1|gemm2_a4w4|moe_stage|fmoe|megamoe|flydsl_moe|mxmoe|ck_moe"),
    ("MoE router + latent down + quant + sort", r"router_fused|latent_down|moe_sort|fused_mx_quant_moe|topk_reg|biased_grouped_topk|grouped_topk|per_1x32_mx_quant_fp4|moe_sorting"),
    ("MoE latent tail (latent AR+norm+up) / slot reduce / act", r"latent_tail|moe_reduce_slots|moe_reduction|situv2_and_mul|sigmoid_slice_tanh"),
    ("TP all-reduce (incl. fused AR+AttnRes+norm)", r"allreduce_attnres|cross_device_reduce|allreduce_fusion|lamport|custom_ar|quick_?reduce|reduce_scatter|all_reduce|twoshot|oneshot"),
    ("DCP collectives (gather / a2a)", r"allgather_lastdim|allgather_vec|all_to_all|nccl|rccl|all_gather|_peer_shard_q|_pull_ag|_push_rs"),
    ("DSA indexer (q/k quant, logits, top-k, DCP merge)", r"mqa_logits|radix_topk|topk_per_row|indexer|_norm_quantize_key|_quantize_query_weights|topk_gather_merge|select_kernel|topk_merge|score_rows"),
    ("MLA attention (sparse attn, LSE combine, KV write)", r"sparse_mla|mla_a8w8|mla_decode|lse_combine|dcp_lse|mla_reduce|concat_and_cache_mla|fused_qk_rope|kn_get_mla_metadata|_fused_sigmoid_mul|_patch_work_kv|dcp8_context"),
    ("KDA (f/b gemm, conv, recurrence, gated norm, state)", r"kda|causal_conv1d|replayssm|_rmsnorm_gated|recoverssm|commit|compact_conv|mamba"),
    ("AttnRes (standalone)", r"attn_res"),
    ("Dense GEMM fp8", r"a8w8|preshuffle|kernel_gemm_0|flydsl_bpreshuffle|b_preshuffle"),
    ("Dense GEMM bf16", r"hgemm|wvSplitK|Cijk_|bf16gemm|bf16_gemm|skinny|gemm_a16w16"),
]
CRE = [(c, re.compile(r, re.I)) for c, r in CATS]
COLL = re.compile(r"allreduce|cross_device|lamport|allgather|all_to_all|all_gather|latent_tail|_peer_shard|_pull_ag|_push_rs|barrier", re.I)
_cc = {}


def cat(n):
    c = _cc.get(n)
    if c is None:
        c = "Norm / quant / elementwise / misc"
        for cn, rx in CRE:
            if rx.search(n):
                c = cn; break
        _cc[n] = c
    return c


def wall_split(iv):
    """iv: list of (start, end, key). Returns ({key: wall-attributed us}, busy us)."""
    ev = []
    for s, e, kk in iv:
        if e > s:
            ev.append((s, 1, kk)); ev.append((e, -1, kk))
    ev.sort(key=lambda t: (t[0], t[1]))
    act = collections.Counter(); out = collections.Counter(); busy = 0.0; last = None
    for t, d, kk in ev:
        if last is not None and t > last:
            n = sum(act.values())
            if n:
                busy += t - last
                for a, m in act.items():
                    out[a] += (t - last) * m / n
        act[kk] += d
        if act[kk] == 0:
            del act[kk]
        last = t
    return out, busy


def main(pkl, kind, out, label=""):
    d = pickle.load(open(pkl, "rb"))
    kern = sorted(d["kern"]); kts = [x[0] for x in kern]
    if kind == "atom":
        g = sorted(x for x in d["gua"] if x[4] == 3)
        dec = [x for x in g if x[2].startswith("decode[")]
    else:
        main_s = collections.Counter(x[4] for x in kern).most_common(1)[0][0]
        g = sorted(x for x in d["gua"] if x[4] == main_s)
        dec = [x for x in g if x[2].startswith("execute_context_")]
    rows = []
    for i in range(len(dec) - 1):
        a, nx = dec[i], dec[i + 1]; s0, s1, e0 = a[0], a[0] + a[1], nx[0]
        if kind == "atom":
            m = re.match(r"decode\[bs=(\d+)(?:/(\d+))?", a[2]); b = int(m.group(1)); pad = int(m.group(2) or b); ctx = 0
        else:
            m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", a[2])
            ctx = int(m.group(1)); b = int(m.group(3)); pad = b
        ks = kern[bisect.bisect_left(kts, s0):bisect.bisect_left(kts, e0)]
        # phases
        ph = []
        if kind == "atom":
            dr = [(x[0], x[0] + x[1]) for x in g[bisect.bisect_left(g, (s1,)):bisect.bisect_left(g, (e0,))]
                  if re.search(r"propose_dspark|draft_kv_ring", x[2])]
            for x in ks:
                if x[0] < s1:
                    ph.append("verify")
                elif any(p <= x[0] < q for p, q in dr):
                    ph.append("draft")
                else:
                    ph.append("post")
        else:
            names = [x[2] for x in ks]
            iv = next((j for j, n in enumerate(names) if "vocab_gather" in n), 0)
            fin = [j for j, n in enumerate(names) if n.startswith("allreduce_attnres_rmsnorm") and "_prefix.kd" in n]
            iend = fin[0] if fin else len(names) - 1
            idr = next((j for j, n in enumerate(names) if "_prepare_dflash_inputs" in n), len(names))
            for j in range(len(names)):
                ph.append("prep" if j < iv else "verify" if j <= iend else "post" if j < idr else "draft")
        iv_c = []; sums = collections.Counter(); cnt = collections.Counter(); phs = {}
        for x, p in zip(ks, ph):
            c = cat(x[2]) if p in ("verify", "prep", "post") or kind == "atom" and p != "draft" else "Drafter (whole draft pass)"
            if kind == "vllm" and p == "post" and not re.search(r"n20480|all_to_all", x[2]):
                c = "Sampling / rejection / state commit / step prep"
            if kind == "vllm" and p == "prep":
                c = "Sampling / rejection / state commit / step prep"
            if kind == "atom" and p == "post":
                c = "Sampling / rejection / state commit / step prep"
            if kind == "atom" and p == "draft":
                c = "Drafter (whole draft pass)"
            iv_c.append((x[0], min(x[0] + x[1], e0), c)); sums[c] += x[1]; cnt[c] += 1
            lo, hi = phs.get(p, (x[0], x[0] + x[1])); phs[p] = (min(lo, x[0]), max(hi, x[0] + x[1]))
        wall, busy = wall_split(iv_c)
        rows.append(dict(i=i, b=b, pad=pad, ctx=ctx, t=round((s0 - dec[0][0]) / 1e6, 3), period=round((e0 - s0) / 1e3, 3),
                         ann=round(a[1] / 1e3, 3), busy=round(busy / 1e3, 3), idle=round((e0 - s0 - busy) / 1e3, 3),
                         n_k=len(ks), phase_ms={p: round((v[1] - v[0]) / 1e3, 3) for p, v in phs.items()},
                         sum_ms={k: round(v / 1e3, 4) for k, v in sums.items()},
                         wall_ms={k: round(v / 1e3, 4) for k, v in wall.items()}, n=dict(cnt),
                         _coll=[(x[2], x[1]) for x in ks if COLL.search(x[2])]))
    # sync excess on collectives: beyond 2x the median duration of that kernel name at the same B
    med = collections.defaultdict(list)
    for r in rows:
        for n, du in r["_coll"]:
            med[(r["b"], n)].append(du)
    medv = {k: statistics.median(v) for k, v in med.items()}
    for r in rows:
        r["sync_ms"] = round(sum(max(0.0, du - 2 * medv[(r["b"], n)]) for n, du in r.pop("_coll")) / 1e3, 3)
    json.dump(dict(label=label, kind=kind, pkl=pkl, rows=rows), open(out, "w"), indent=0)
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["b"], r["ctx"])].append(r)
    print(label, kind, "steps", len(rows))
    for kk in sorted(by):
        v = by[kk]; md = lambda f: round(statistics.median(f(x) for x in v), 2)
        print(f" B={kk[0]:2d} ctx={kk[1]} n={len(v):4d} period {md(lambda x: x['period'])} busy {md(lambda x: x['busy'])}"
              f" idle {md(lambda x: x['idle'])} sync {md(lambda x: x['sync_ms'])} verify {md(lambda x: x['phase_ms'].get('verify', 0))}"
              f" draft {md(lambda x: x['phase_ms'].get('draft', 0))} kernels {md(lambda x: x['n_k'])}")


if __name__ == "__main__":
    main(*sys.argv[1:])
