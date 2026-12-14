"""bench_table.py <run_dir> [<run_dir> ...]: the K2-bandwidth server bench's decode steps (bench/agentx_b*/decode.json,
bench/rand_b*/decode.json): step = 1000 x B / stream chunks a second over the window after every request's first token.
With route-stats snapshots (bench/routes_*.json), the mean distinct experts a K2 launch at that width touched during
each B's run (the delta of the device sums between the snapshots before and after it)."""
import glob, json, os, re, sys


def load(p):
    try: return json.load(open(p))
    except Exception: return None


def routes_delta(rd, tag):
    a, b = load(f"{rd}/bench/routes_pre_{tag}.json"), load(f"{rd}/bench/routes_{tag}.json")
    if not b: return ""
    out = []
    for w, v in sorted(b["widths"].items(), key=lambda kv: int(kv[0])):
        n0 = (a or {}).get("widths", {}).get(w, {}).get("steps", 0)
        if v["steps"] - n0 < 20: continue
        pl0 = (a or {}).get("widths", {}).get(w, {}).get("per_layer", [0] * len(v["per_layer"]))
        tot = [x * v["steps"] - y * n0 for x, y in zip(v["per_layer"], pl0)]
        ran = [t / (v["steps"] - n0) for t in tot if t > 0]
        out.append(f"{w} rows: {sum(ran) / len(ran):.0f} ({v['steps'] - n0} steps)")
    return "; ".join(out)


for rd in sys.argv[1:]:
    print(f"== {os.path.basename(rd)}")
    acc = ""
    try: acc = open(f"{rd}/gsm8k.log").read().strip().splitlines()[-1]
    except Exception: pass
    print(f"   {acc}")
    print("   prompts  B   step_ms  chunks/s  window_s  ttft_max  distinct experts / K2 launch (route stats)")
    for kind in ("agentx", "rand"):
        for f in sorted(glob.glob(f"{rd}/bench/{kind}_b*/decode.json"), key=lambda x: int(re.search(r"_b(\d+)/", x).group(1))):
            d = load(f); B = d["B"]; tag = f"{kind}_b{B}"
            win = min(d.get("first_finish_at", d["prof_window"][0]), d["prof_window"][0]) - d["all_first_at"]
            ttft = max(r["ttft"] or 0 for r in d["reqs"])
            step = d.get("step_ms") or round(1000 * B / max(1e-9, d["chunks_per_s_pre_prof"]), 2)
            print(f"   {kind:7s} {B:3d}  {step:7.2f}  {d['chunks_per_s_pre_prof']:8.1f}  {win:7.1f}  {ttft:7.1f}  {routes_delta(rd, tag)}")
