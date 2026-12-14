#!/usr/bin/env python3
"""rows_csv.py <out.csv> <label>=<step_split.json> ...: every decode iteration as one CSV row (wall-attributed block
ms, idle split, rank wait, busy fraction, layer blocks, flags). Stdlib only."""
import csv, json, sys
CATS = ["MoE block", "DSA/MLA attention", "KDA", "Norm / AttnRes / quant", "Dense GEMM", "Comm: TP all-reduce",
        "Comm: fused AR+AttnRes+RMSNorm (vLLM)", "Comm: DCP gathers", "LM head + vocab", "Drafter", "Sampling / rejection / prep"]
w = csv.writer(open(sys.argv[1], "w", newline=""))
w.writerow(["engine", "step", "t_s", "B", "ctx_reqs", "normal", "period_ms", "busy_ms", "rank_wait_ms", "idle_in_verify_ms",
            "idle_between_ms", "compute_step_ms", "busy_fraction"] + CATS +
           ["KDA attn", "KDA moe", "DSA attn", "DSA moe"])
for arg in sys.argv[2:]:
    lab, p = arg.split("=", 1)
    for r in json.load(open(p))["rows"]:
        comp = r["busy"] - r["sync_ms"] + r["idle_in_verify"] + r["idle_between"]
        w.writerow([lab, r["i"], r["t"], r["b"], r.get("ctx", 0), int(r["sync_ms"] < 0.3 and not r["host_stall"]), r["period"],
                    r["busy"], r["sync_ms"], r["idle_in_verify"], r["idle_between"], round(comp, 3),
                    round((r["busy"] - r["sync_ms"]) / comp, 4)] + [r["wall_ms"].get(c, 0) for c in CATS] +
                   [r["layers"]["ms"].get(k, 0) for k in ("KDA attn", "KDA moe", "DSA attn", "DSA moe")])
