"""trace_breakdown.py <trace.json.gz> <out.json> [step_annotation]: per-step GPU-time breakdown of an ATOM torch-profiler
trace (stdlib only). A step is one CPU `ATOM::run_model` annotation (or the given name, e.g. a decode step marker);
kernels are tied to the step that launched them (correlation id -> runtime launch ts). Per step: GPU span (first kernel
start to last kernel end), busy (union of kernel intervals, all streams), idle = span - busy (host / launch gaps),
kernel count, ms per category. Collective kernels (NCCL / aiter custom) are split by the enclosing CPU op name."""
import bisect, collections, gzip, json, re, sys

CATS = [  # first match wins
    ("MoE fp4 GEMM (stage1/stage2)", r"gemm1_a4w4|gemm2_a4w4|flydsl_moe|mxmoe|moe2_layout|fmoe|ck_moe|megamoe|mfma_moe|moe1_|moe_stage"),
    ("MoE routing/sort/quant/reduce", r"moe_sorting|moe_sort|fused_mx_quant_moe|topk_reg|moe_reduction|per_1x32_mx_quant_fp4|dynamic_per_group_scaled_quant_kernel<[^>]*fp4|biased_grouped_topk|situv2_and_mul|grouped_topk"),
    ("DSA indexer (logits + top-k + k cache)", r"mqa_logits|radix_topk|topk_per_row|_indexer_|cp_gather_indexer|indexer"),
    ("MLA attention (sparse attn + metadata + rope/cache)", r"dcp_lse|lse_combine|mla_a8w8|mla_decode|opus_mla|kn_get_mla_metadata|kn_mla_reduce|mla_reduce|fused_qk_rope_concat_and_cache_mla|_dcp_sparse|kv_indices_generate|sparse_mla|unified_attention|_fused_sigmoid_mul_fp8"),
    ("KDA (conv1d + chunk kernels + gated norm + state)", r"causal_conv1d|k1_prepare|k2_c_gluon|k2_ab|_rmsnorm_gated|_gather_kda_state|_copy_checkpoints|kda|fused_recurrent|replay|chunk_"),
    ("AttnRes fused", r"_attn_res_fused"),
    ("Dense GEMM a8w8 (fp8)", r"flydsl_bpreshuffle|preshuffle|kernel_gemm_0|_batched_gemm_a8w8|gemm_a8w8|a8w8"),
    ("Dense GEMM bf16", r"hgemm_bf16|bf16gemm|Cijk_|skinny|gemm_a16w16|wvSplitK"),
]
CRE = [(c, re.compile(r, re.I)) for c, r in CATS]
COMM = re.compile(r"nccl|rccl|allreduce|all_reduce|allgather|all_gather|reduce_scatter|cross_device|quick_?reduce|twoshot|oneshot|lamport", re.I)
COMM_OP = re.compile(r"nccl:|c10d|all_reduce|all_gather|reduce_scatter|allreduce|allgather|_all_gather_base|custom_ar|quick", re.I)
_cc = {}


def cat_of(e):
    n = e["name"]
    if e.get("cat") != "kernel":
        return "Memcpy/memset"
    c = _cc.get(n)
    if c is None:
        c = "Norm/quant/elementwise/misc"
        if COMM.search(n):
            c = "COMM"
        else:
            for cn, rx in CRE:
                if rx.search(n):
                    c = cn
                    break
        _cc[n] = c
    return c


def union(iv):
    if not iv:
        return 0.0, []
    iv.sort(); busy = 0.0; gaps = []; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce:
            busy += ce - cs; gaps.append((ce, s)); cs, ce = s, e
        elif e > ce:
            ce = e
    busy += ce - cs
    return busy, gaps


def main(path, out, step_name="ATOM::run_model"):
    ev = json.load(gzip.open(path))["traceEvents"]
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    rt = {}
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") == "cuda_runtime":
            c = e.get("args", {}).get("correlation")
            if c is not None:
                rt[c] = e
    steps = sorted((e["ts"], e["ts"] + e["dur"], e["tid"]) for e in ev if e.get("cat") == "user_annotation" and e["name"] == step_name)
    # collective CPU ops (innermost containing the launch) per tid
    cops = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation") and COMM_OP.search(e["name"]):
            cops[e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"]))
    for t in cops:
        cops[t].sort()
    cstarts = {t: [s for s, _, _ in v] for t, v in cops.items()}

    def comm_name(launch):
        v = cops.get(launch["tid"]); 
        if not v:
            return "?"
        i = bisect.bisect_right(cstarts[launch["tid"]], launch["ts"]) - 1; best = None
        while i >= 0 and i > bisect.bisect_right(cstarts[launch["tid"]], launch["ts"]) - 40:
            s, e, n = v[i]
            if s <= launch["ts"] <= e and (best is None or s >= best[0]):
                best = (s, n)
            i -= 1
        return best[1] if best else "?"

    # drafter: kernels inside the GPU annotations of the DSpark propose / draft-KV passes (decode steps)
    dwin = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation"
                  and (e["name"].startswith("propose_dspark") or e["name"].startswith("draft_kv_ring")))
    dst = [a for a, _ in dwin]
    def in_drafter(ts):
        i = bisect.bisect_right(dst, ts) - 1
        return i >= 0 and ts < dwin[i][1]
    sst = [s for s, _, _ in steps]
    per = collections.defaultdict(list)
    comm_split = collections.Counter(); names = collections.defaultdict(lambda: [0.0, 0])
    for e in kern:
        r = rt.get(e.get("args", {}).get("correlation"))
        c = cat_of(e)
        if dwin and e.get("cat") == "kernel" and in_drafter(e["ts"]):
            c = "Drafter (DSpark propose + draft KV)"
        elif c == "COMM":
            cn = comm_name(r) if r else "?"
            if re.search(r"gather", cn, re.I) or re.search(r"allgather", e["name"], re.I):
                c = "Comm: all-gather (DCP)"
            elif re.search(r"reduce_scatter", cn, re.I):
                c = "Comm: reduce-scatter"
            else:
                c = "Comm: all-reduce (TP)"
            comm_split[(c, cn[:60], e["name"][:60])] += e["dur"]
        e["_c"] = c
        nm = names[(c, re.sub(r"^void ", "", e["name"])[:120])]; nm[0] += e["dur"]; nm[1] += 1
        if r is None:
            continue
        i = bisect.bisect_right(sst, r["ts"]) - 1
        if i >= 0 and r["ts"] <= steps[i][1] + 1:
            per[i].append(e)
    rows = []
    for i, (s, en, _) in enumerate(steps):
        ks = per.get(i)
        if not ks:
            continue
        busy, gaps = union([(k["ts"], k["ts"] + k["dur"]) for k in ks])
        gs = min(k["ts"] for k in ks); ge = max(k["ts"] + k["dur"] for k in ks)
        cat = collections.Counter()
        for k in ks:
            cat[k["_c"]] += k["dur"]
        big = sorted((b - a for a, b in gaps), reverse=True)[:5]
        rows.append(dict(i=i, cpu_ms=round((en - s) / 1e3, 2), gpu_span_ms=round((ge - gs) / 1e3, 2), busy_ms=round(busy / 1e3, 2),
                         idle_ms=round((ge - gs - busy) / 1e3, 2), n_kernels=len(ks), n_gaps_gt20us=sum(1 for a, b in gaps if b - a > 20),
                         biggest_gaps_us=[round(x) for x in big], cat_ms={k: round(v / 1e3, 2) for k, v in cat.most_common()}))
    for j in range(len(rows) - 1):
        rows[j]["period_ms"] = round((steps[rows[j + 1]["i"]][0] - steps[rows[j]["i"]][0]) / 1e3, 2)
    top = sorted(([c, n, round(t / 1e3, 2), k] for (c, n), (t, k) in names.items()), key=lambda x: -x[2])[:80]
    res = dict(path=path, steps=rows, top_kernels=top,
               comm_split=[[a, b, c, round(v / 1e3, 2)] for (a, b, c), v in comm_split.most_common(20)])
    json.dump(res, open(out, "w"), indent=1)
    print("steps", len(rows))
    for r in rows:
        print(r["i"], "span", r["gpu_span_ms"], "busy", r["busy_ms"], "idle", r["idle_ms"], "cpu", r["cpu_ms"], "period", r.get("period_ms"), "k", r["n_kernels"])
    print("comm split:"); [print(" ", x) for x in res["comm_split"]]


if __name__ == "__main__":
    main(*sys.argv[1:])
