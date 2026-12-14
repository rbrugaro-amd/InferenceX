#!/usr/bin/env python3
"""prefill_cmp.py <out.json> <label>=<extract.pkl>:<atom|vllm> ...: one row per prefill step for ATOM and vLLM prefill
traces (pickles from notes/tp8dcp8/pdgap/extract.py), with ONE category map for both (vllmcmp/prefill_steps.py's
prefill categories on top of vllmcmp/xsteps.py's).

Step window
  ATOM: from the step's ATOM::prepare_model GPU annotation (tid 3) to the next one; the forward is the prefill[bs= tok=
        ctx= nctx=] annotation inside it (tokens, requests, context per request, sum of token x context).
  vLLM: execute_context_N(T)_generation_0 GPU annotation on the main stream to the next one (N requests, T tokens; no
        context in the trace).
Per step: period, GPU busy (union over every stream, kernels + memcpy), idle = period - busy, forward span, gap outside
the forward, main-stream busy, side-stream kernel ms, wall-attributed ms per category (busy split evenly over the
kernels running at each instant, so it adds up to busy), kernel-sum ms per category, memcpy ms / GB by direction, and
the P/D-offload work on the GPU (LMCache pack/unpack kernels, DtoH/HtoD copies on side streams).
Prints per-step lines and a summary (per-token us, by token-count bucket). Stdlib only."""
import bisect, collections, json, os, pickle, re, statistics, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vllmcmp"))
import xsteps  # noqa: E402

PRE = [("MoE experts (MegaMoE EP8 / MXFP4 stage1+2)", r"megamoe|moe_experts_a4w4|mfma_moe1|gemm1_a4w4|gemm2_a4w4|moe_stage|fmoe|flydsl_moe|mxmoe|ck_moe|moe2_layout|moe1_"),
       ("Comm: SP/row-tail RS/AG + TP all-reduce", r"_pull_ag_rows|_push_rs_rows|_copy_rows|_sum_slots|allreduce|cross_device|quick_?reduce|QuickReduceScatter|quick_rs_ag|reduce_scatter|twoshot|oneshot|lamport|custom_ar|allgatherv|allgather_vec<__half|allgather_vec<half"),
       ("Comm: symmetric-memory / peer barriers", r"barrier"),
       ("Comm: DCP gathers / context push / ShardQ / a2a", r"nccl|rccl|all_to_all|dcp8_context_push|_peer_shard_q|_peer_unshard|allgather_lastdim|all_gather"),
       ("P/D-offload (LMCache pack/unpack)", r"_pack_chunk_major|_unpack_chunk_major"),
       ("DSA indexer (q/k quant, logits, top-k, DCP merge)", r"score_rows|^k1_0|^k2_0|^k2b_0|^k3_0|_stage_gathered_keys|_quantize_query|mqa_logits|radix_topk|topk_per_row|indexer|_norm_quantize_key|topk_gather_merge|select_kernel|topk_merge|_dsa_|top_k"),
       ("KDA (f/b gemm, conv, recurrence, gated norm, state)", r"kda_prefill|store_cache_checkpoints|kda|causal_conv1d|replayssm|_rmsnorm_gated|chunk_|k1_prepare|k2_c_gluon|k2_ab|_gather_kda_state|_copy_checkpoints|fused_recurrent|mamba")]
PRE = [(c, re.compile(r, re.I)) for c, r in PRE]
_cc = {}


def cat(n):
    c = _cc.get(n)
    if c is None:
        c = None
        for cn, rx in PRE:
            if rx.search(n):
                c = cn; break
        if c is None:
            c = xsteps.cat(n)
            if c.startswith("TP all-reduce"):
                c = PRE[1][0]
            elif c.startswith("DCP collectives"):
                c = PRE[3][0]
            elif c.startswith("MoE routed"):
                c = PRE[0][0]
        _cc[n] = c
    return c


def steps_atom(d):
    g = sorted(x for x in d["gua"] if x[4] == 3)
    prep = [x for x in g if x[2] == "ATOM::prepare_model"]
    fw = [x for x in g if x[2].startswith("prefill[")]
    out = []
    for f in fw:
        j = bisect.bisect_right([p[0] for p in prep], f[0]) - 1
        s0 = prep[j][0] if j >= 0 else f[0]
        m = re.match(r"prefill\[bs=(\d+) tok=(\d+) ctx=(\[[^\]]*\]|\d+) nctx=([\d.]+)M", f[2])
        ctx = json.loads(m.group(3)) if m.group(3).startswith("[") else [int(m.group(3))]
        out.append(dict(s0=s0, f0=f[0], f1=f[0] + f[1], reqs=int(m.group(1)), tokens=int(m.group(2)), ctx=ctx,
                        nctx_M=float(m.group(4))))
    return out


def steps_vllm(d, main_s):
    g = sorted(x for x in d["gua"] if x[4] == main_s and x[2].startswith("execute_context_"))
    out = []
    for x in g:
        m = re.match(r"execute_context_(\d+)\((\d+)\)", x[2])
        out.append(dict(s0=x[0], f0=x[0], f1=x[0] + x[1], reqs=int(m.group(1)), tokens=int(m.group(2)), ctx=[], nctx_M=None))
    return out


def main(out, *specs):
    res = {}
    for spec in specs:
        lab, rest = spec.split("=", 1); pkl, kind = rest.rsplit(":", 1)
        d = pickle.load(open(pkl, "rb"))
        kern = sorted(d["kern"]); kts = [k[0] for k in kern]
        mem = sorted(d["mem"]); mts = [m[0] for m in mem]
        main_s = 3 if kind == "atom" else collections.Counter(x[4] for x in kern).most_common(1)[0][0]
        st = steps_atom(d) if kind == "atom" else steps_vllm(d, main_s)
        end = max(k[0] + k[1] for k in kern)
        rows = []
        for i, s in enumerate(st):
            e0 = st[i + 1]["s0"] if i + 1 < len(st) else None
            if e0 is None:
                continue  # last step: no closing boundary
            ks = kern[bisect.bisect_left(kts, s["s0"]):bisect.bisect_left(kts, e0)]
            ms = mem[bisect.bisect_left(mts, s["s0"]):bisect.bisect_left(mts, e0)]
            iv = [(k[0], min(k[0] + k[1], e0), cat(k[2])) for k in ks]
            iv += [(m[0], min(m[0] + m[1], e0), "Memcpy " + m[2].split()[1]) for m in ms]
            wall, busy = xsteps.wall_split(iv)
            sums = collections.Counter()
            for k in ks:
                sums[cat(k[2])] += k[1]
            for m in ms:
                sums["Memcpy " + m[2].split()[1]] += m[1]
            main_busy = xsteps.wall_split([(k[0], min(k[0] + k[1], e0), 0) for k in ks if k[4] == main_s])[1]
            side = sum(k[1] for k in ks if k[4] != main_s)
            memgb = collections.Counter()
            for m in ms:
                memgb[m[2].split()[1] + ("" if m[4] == main_s else " side")] += (m[6] or 0) / 1e9
            period = e0 - s["s0"]
            r = dict(i=i, reqs=s["reqs"], tokens=s["tokens"], ctx=s["ctx"], nctx_M=s["nctx_M"],
                     period=round(period / 1e3, 2), busy=round(busy / 1e3, 2), idle=round((period - busy) / 1e3, 2),
                     fwd_span=round((s["f1"] - s["f0"]) / 1e3, 2), outside_fwd=round((period - (s["f1"] - s["f0"])) / 1e3, 2),
                     main_busy=round(main_busy / 1e3, 2), side_kernel_ms=round(side / 1e3, 2), n_k=len(ks),
                     us_per_token=round(period / max(1, s["tokens"]), 2),
                     wall_ms={k: round(v / 1e3, 2) for k, v in sorted(wall.items(), key=lambda t: -t[1])},
                     sum_ms={k: round(v / 1e3, 2) for k, v in sorted(sums.items(), key=lambda t: -t[1])},
                     mem_gb={k: round(v, 3) for k, v in memgb.items()})
            rows.append(r)
            print(lab, i, f"reqs={r['reqs']} tok={r['tokens']} ctx={r['ctx'][:6]} period={r['period']} busy={r['busy']} "
                  f"idle={r['idle']} fwd={r['fwd_span']} us/tok={r['us_per_token']}")
        res[lab] = dict(pkl=pkl, kind=kind, rows=rows)
    json.dump(res, open(out, "w"), indent=0)


if __name__ == "__main__":
    main(*sys.argv[1:])
