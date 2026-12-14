#!/usr/bin/env python3
"""reprof_table.py <label>=<breakdown.json>@<steps> ...: markdown table, mean ms per step per category in the profile
note's row order (notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md section 1 / 3.2), one column per argument.
<breakdown.json> comes from reprof_breakdown.py. <steps>: comma list / ranges of step indices ("0,1", "12-15"), or
"steady[:N]" = steps whose span is within 15% of the median of all steps with >= N kernels (default 3000; decode: 2000),
"all" = every step. Optional "!x,y" suffix excludes steps (e.g. JIT stalls)."""
import json, statistics, sys

ROWS = [
    ("Mono K2 (o_proj + TP AR + latent MoE + shared), 93/step", ["Mono K2 (o_proj + TP AR + latent MoE + shared)"]),
    ("Mono K1 (AttnRes + norm + in_proj + conv + KDA + gated norm), 69/step", ["Mono K1 (AttnRes + norm + in_proj + conv + KDA + gated norm)"]),
    ("Mono other (step begin)", ["Mono other"]),
    ("Collectives: row-tail RS/AG + TP all-reduce", ["Comm: row-tail RS/AG + TP all-reduce"]),
    ("MoE fp4 GEMM (stage 1 + 2)", ["MoE fp4 GEMM (stage1/stage2)"]),
    ("Dense GEMM fp8", ["Dense GEMM a8w8 (fp8)"]),
    ("Dense GEMM bf16 (router, latent down/up, f_b, qkv_a, ...)", ["Dense GEMM bf16"]),
    ("MLA", ["MLA attention (sparse attn + metadata + rope/cache)"]),
    ("AttnRes fused", ["AttnRes fused"]),
    ("Norm / quant / elementwise / misc (+memcpy)", ["Norm/quant/elementwise/misc", "Memcpy/memset"]),
    ("MoE routing / sort / quant / reduction", ["MoE routing/sort/quant/reduce"]),
    ("KDA", ["KDA (conv1d + chunk kernels + gated norm + state)"]),
    ("DSA indexer", ["DSA indexer (logits + top-k + k cache)"]),
    ("DCP collectives (indexer gathers, LSE)", ["Comm: DCP gathers"]),
    ("Drafter (DSpark propose + draft KV, in-step)", ["Drafter (DSpark propose + draft KV)"]),
]


def pick(steps, spec):
    excl = set()
    if "!" in spec:
        spec, ex = spec.split("!"); excl = {int(x) for x in ex.split(",")}
    by = {s["i"]: s for s in steps}
    if spec.startswith("steady"):
        mink = int(spec.split(":")[1]) if ":" in spec else 3000
        c = [s for s in steps if s["n_kernels"] >= mink and s["i"] not in excl]
        med = statistics.median(s["gpu_span_ms"] for s in c)
        return [s for s in c if abs(s["gpu_span_ms"] - med) <= 0.15 * med]
    if spec == "all":
        return [s for s in steps if s["i"] not in excl]
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += [by[i] for i in range(int(a), int(b or a) + 1) if i in by and i not in excl]
    return out


cols = []
for arg in sys.argv[1:]:
    label, rest = arg.split("=", 1); path, _, spec = rest.partition("@"); spec = spec or "all"
    d = json.load(open(path)); st = pick(d["steps"], spec)
    cols.append((label, st))
def m(st, f): return sum(f(s) for s in st) / len(st)
print("| ms per step | " + " | ".join(f"{l} (n={len(st)})" for l, st in cols) + " |")
print("|---" * (len(cols) + 1) + "|")
known = {k for _, ks in ROWS for k in ks}
for name, ks in ROWS:
    vals = [m(st, lambda s: sum(s["cat_ms"].get(k, 0) for k in ks)) for _, st in cols]
    if max(vals) < 0.005:
        continue
    print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
other = [m(st, lambda s: sum(v for k, v in s["cat_ms"].items() if k not in known)) for _, st in cols]
if max(other) > 0.005:
    print("| (other) | " + " | ".join(f"{v:.2f}" for v in other) + " |")
for f, n in (("gpu_span_ms", "**GPU span**"), ("busy_ms", "busy"), ("idle_ms", "GPU idle inside the step"), ("cpu_ms", "CPU time of run_model"),
             ("period_ms", "CPU period (run_model start to next start)"),
             ("gpu_period_ms", "GPU period (first kernel to next step's first kernel)"), ("gpu_gap_after_ms", "GPU idle between this and the next step"), ("n_kernels", "kernels per step")):
    vals = []
    for _, st in cols:
        v = [s[f] for s in st if s.get(f) is not None]
        vals.append(f"{sum(v) / len(v):.{0 if f == 'n_kernels' else 2}f}" if v else "-")
    print(f"| {n} | " + " | ".join(vals) + " |")
