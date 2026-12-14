#!/usr/bin/env python3
"""prefill_steps.py <extract.pkl> <out.json>: per prefill step of a vLLM trace (execute_context_N(T)_generation_0 GPU
annotation on the main stream, window to the next step / trace end): tokens T, period, GPU busy, per-category kernel
sums and wall-attributed ms (xsteps.py categories + the SP-prefill ones). Stdlib only."""
import bisect, collections, json, pickle, re, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
import xsteps  # noqa: E402
PRE = [("MoE: MegaMoE EP8 (dispatch + experts + combine, one kernel)", r"megamoe"),
       ("SP row collectives (pull-AG / push-RS / copy / slot sum)", r"_pull_ag_rows|_push_rs_rows|_copy_rows|_sum_slots"),
       ("Symmetric-memory / peer barriers", r"barrier"),
       ("DCP context push of the KV / indexer keys to owners", r"dcp8_context_push"),
       ("MLA ShardQ (peer shard q / unshard out)", r"_peer_shard_q|_peer_unshard"),
       ("DSA indexer (q/k quant, logits, top-k, DCP merge)", r"score_rows|^k1_0|^k2_0|^k2b_0|^k3_0|_stage_gathered_keys|_quantize_query"),
       ("KDA (f/b gemm, conv, recurrence, gated norm, state)", r"kda_prefill|store_cache_checkpoints")]
PRE = [(c, re.compile(r)) for c, r in PRE]


def cat(n):
    for c, rx in PRE:
        if rx.search(n):
            return c
    return xsteps.cat(n)


d = pickle.load(open(sys.argv[1], "rb")); kern = sorted(d["kern"]); kts = [x[0] for x in kern]
main = collections.Counter(x[4] for x in kern).most_common(1)[0][0]
g = sorted(x for x in d["gua"] if x[4] == main and x[2].startswith("execute_context_"))
rows = []
for i, a in enumerate(g):
    e0 = g[i + 1][0] if i + 1 < len(g) else kern[-1][0] + kern[-1][1]
    m = re.match(r"execute_context_(\d+)\((\d+)\)", a[2]); T = int(m.group(2))
    ks = kern[bisect.bisect_left(kts, a[0]):bisect.bisect_left(kts, e0)]
    iv = [(x[0], min(x[0] + x[1], e0), cat(x[2])) for x in ks]
    wall, busy = xsteps.wall_split(iv); sums = collections.Counter()
    for x in ks:
        sums[cat(x[2])] += x[1]
    main_busy = xsteps.wall_split([(x[0], min(x[0] + x[1], e0), 0) for x in ks if x[4] == main])[1]
    rows.append(dict(i=i, reqs=int(m.group(1)), tokens=T, period=round((e0 - a[0]) / 1e3, 2), busy=round(busy / 1e3, 2),
                     main_busy=round(main_busy / 1e3, 2), n_k=len(ks), sum_ms={k: round(v / 1e3, 2) for k, v in sums.items()},
                     wall_ms={k: round(v / 1e3, 2) for k, v in wall.items()}))
    print(i, a[2], "period", rows[-1]["period"], "busy", rows[-1]["busy"], "main-stream busy", rows[-1]["main_busy"],
          "us/token", round(rows[-1]["period"] * 1e3 / T, 1))
json.dump(dict(pkl=sys.argv[1], rows=rows), open(sys.argv[2], "w"), indent=0)
