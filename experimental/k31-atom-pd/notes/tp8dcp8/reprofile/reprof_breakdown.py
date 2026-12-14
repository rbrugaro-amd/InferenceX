#!/usr/bin/env python3
"""reprof_breakdown.py <trace.json.gz> <out.json>: trace_breakdown.py with the collective regex of
notes/tp8dcp8/rowtail_comm/rowtail_breakdown.py (fly quick_rs_ag, QuickReduceScatter, ca reduce-scatter / gather) plus
a re-split of every collective kernel into the profile note's two rows:
  "Comm: row-tail RS/AG + TP all-reduce"  (MoE row tail, layer-0 / dense all-reduce, everything not DCP)
  "Comm: DCP gathers"                      (nccl:_all_gather_base under the indexer, allgather_vec<half>, allgather_lastdim)
and a "kernel names" dump per category (top 12) so new kernels can be checked for misclassification.
Writes <out.json> (trace_breakdown format, cat_ms re-split) and prints the per-step lines. Stdlib only.
Used by notes/TP8_DCP8_REPROFILE_2026-12-10.md."""
import json, os, re, sys, tempfile, collections

sys.path.insert(0, "/shared_nfs/rbrugaro/infx_k31_atom/driver/ppbench")
import trace_breakdown as tb  # noqa: E402

tb.COMM = re.compile(tb.COMM.pattern + r"|quick_rs_ag|QuickReduceScatter|reduce_scatter|all_gather_reg|all_gather_unreg"
                     r"|cross_device|custom_ar|ReduceScatter|AllGather", re.I)
# mono decode (ATOM_K3_MONO_DCP_PD_DECODE, notes/TP8_DCP8_MONO_DECODE_2026-12-10.md): K2 = o_proj + in-kernel TP all-reduce +
# MLP seam + latent MoE (router, latent down/up, MXFP4 experts, shared experts, reduce), one a layer; K1 = AttnRes mix + norm +
# in_proj GEMV + conv + KDA recurrence + gated norm, one a KDA layer. Checked before every other category.
tb.CATS = [("Mono K2 (o_proj + TP AR + latent MoE + shared)", r"k3_mono_k2"),
           ("Mono K1 (AttnRes + norm + in_proj + conv + KDA + gated norm)", r"k3_mono_kda|k3_mono_k1"),
           ("Mono other", r"k3_mono|mono_step")] + tb.CATS
tb.CRE = [(c, re.compile(r, re.I)) for c, r in tb.CATS]
DCP_K = re.compile(r"allgather_vec<half|allgather_lastdim", re.I)  # bf16 allgather_vec = row-tail gathers (FLY_AG_CA)
DCP_OP = re.compile(r"_all_gather_base", re.I)
DRAFT = "Drafter (DSpark propose + draft KV)"

_orig_cat_of = tb.cat_of


def main(trace, out):
    # run the stock breakdown into a temp file, then re-split the comm rows using comm_split's (cat, op, kernel) triples
    tmp = tempfile.NamedTemporaryFile(suffix=".json", dir=os.path.dirname(os.path.abspath(out)), delete=False).name
    tb.main(trace, tmp)
    res = json.load(open(tmp)); os.unlink(tmp)
    # per-step re-split needs kernel-level info: redo the attribution here (cheap compared with the JSON load)
    import gzip, bisect
    ev = json.load(gzip.open(trace))["traceEvents"]
    rt = {}
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") == "cuda_runtime":
            c = e.get("args", {}).get("correlation")
            if c is not None:
                rt[c] = e
    steps = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "user_annotation" and e["name"] == "ATOM::run_model")
    sst = [s for s, _ in steps]
    ops = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation") and DCP_OP.search(e["name"]):
            ops[e["tid"]].append((e["ts"], e["ts"] + e["dur"]))
    for t in ops:
        ops[t].sort()
    ostart = {t: [a for a, _ in v] for t, v in ops.items()}

    def under_dcp_op(r):
        v = ops.get(r["tid"])
        if not v:
            return False
        i = bisect.bisect_right(ostart[r["tid"]], r["ts"]) - 1
        return i >= 0 and r["ts"] <= v[i][1]
    dwin = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "gpu_user_annotation"
                  and (e["name"].startswith("propose_dspark") or e["name"].startswith("draft_kv_ring")))
    dst = [a for a, _ in dwin]

    def in_drafter(ts):
        j = bisect.bisect_right(dst, ts) - 1
        return j >= 0 and ts < dwin[j][1]
    g0, g1 = {}, {}
    dcp = collections.Counter(); comm_tot = collections.Counter(); names = collections.defaultdict(collections.Counter)
    for e in ev:
        if not (e.get("ph") == "X" and e.get("cat") == "kernel"):
            continue
        c = tb.cat_of(e); nm = re.sub(r"^void ", "", e["name"])[:90]
        r = rt.get(e.get("args", {}).get("correlation"))
        if r is None:
            continue
        i = bisect.bisect_right(sst, r["ts"]) - 1
        if i < 0 or r["ts"] > steps[i][1] + 1:
            continue
        names[c][nm] += e["dur"]
        g0[i] = min(g0.get(i, e["ts"]), e["ts"]); g1[i] = max(g1.get(i, 0), e["ts"] + e["dur"])
        if c == "COMM" and not (dwin and in_drafter(e["ts"])):
            comm_tot[i] += e["dur"]
            if DCP_K.search(e["name"]) or under_dcp_op(r):
                dcp[i] += e["dur"]
    for s in res["steps"]:
        i = s["i"]; cm = s["cat_ms"]
        tot_comm = sum(v for k, v in cm.items() if k.startswith("Comm"))
        for k in [k for k in cm if k.startswith("Comm")]:
            del cm[k]
        d = round(dcp[i] / 1e3, 2)
        cm["Comm: DCP gathers"] = min(d, round(tot_comm, 2))
        cm["Comm: row-tail RS/AG + TP all-reduce"] = round(tot_comm - cm["Comm: DCP gathers"], 2)
    # GPU-side step period (first kernel to next step's first kernel) and the GPU gap between steps
    idx = [s["i"] for s in res["steps"]]
    for a, b in zip(res["steps"], res["steps"][1:]):
        if a["i"] in g0 and b["i"] in g0:
            a["gpu_period_ms"] = round((g0[b["i"]] - g0[a["i"]]) / 1e3, 2)
            a["gpu_gap_after_ms"] = round((g0[b["i"]] - g1[a["i"]]) / 1e3, 2)
    res["kernel_names"] = {c: [[n, round(t / 1e3, 2)] for n, t in v.most_common(12)] for c, v in names.items()}
    json.dump(res, open(out, "w"), indent=1)
    for s in res["steps"]:
        print(s["i"], "span", s["gpu_span_ms"], "busy", s["busy_ms"], "idle", s["idle_ms"], "cpu", s["cpu_ms"], "k", s["n_kernels"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
