#!/usr/bin/env python3
"""reconstruct_result.py <run dir> <template result json> [--out PATH] [--check OFFICIAL_JSON]:
rebuild an InferenceX AgentX result JSON from the client's profile_export.jsonl when the aiperf client did not write
its summary (12-21: records_manager hung in post-processing and was stopped). Config fields come from the template
(a result JSON of the same layout) plus this run's plan.json (conc, recipe, image); request_metrics are recomputed
from the profiling-phase records with the aggregate's definitions:
  throughput = profiled input + output tokens / (last request end - first request start), per GPU over all GPUs;
  itl / full_response_itl / ttft / e2el = per-request values (s), mean / p50 / p75 / p90 / p95 / std;
  intvty = 1 / itl (its p90 is 1 / the p90 of itl, as in the official files).
Sections it cannot recompute (server_metrics, cache, qps, tokens.output_expected) are left out, and a warning says
the file is reconstructed. --check compares the recomputed fields against an official JSON of the same run."""
import argparse, json, math, statistics
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path); ap.add_argument("template", type=Path)
ap.add_argument("--out", type=Path); ap.add_argument("--check", type=Path)
a = ap.parse_args()


def pct(v, p):  # linear interpolation, numpy's default
    v = sorted(v); k = (len(v) - 1) * p / 100; f = math.floor(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def stats(v, r=5):
    return {"mean": round(statistics.fmean(v), r), "p50": round(pct(v, 50), r), "p75": round(pct(v, 75), r),
            "p90": round(pct(v, 90), r), "p95": round(pct(v, 95), r), "std": round(statistics.pstdev(v), r)}


recs = []; counts = {"warmup": 0, "profiling": 0, "errors": 0, "cancelled": 0}
jsonl = next((a.run_dir / "results").glob("conc_*/aiperf_artifacts/profile_export.jsonl"))
for line in open(jsonl):
    d = json.loads(line); md = d["metadata"]
    ph = md.get("benchmark_phase"); counts[ph] = counts.get(ph, 0) + 1
    if d.get("error"): counts["errors"] += 1
    if md.get("was_cancelled"): counts["cancelled"] += 1
    if ph != "profiling" or md.get("was_cancelled") or d.get("error"): continue
    m = d["metrics"]; g = lambda k: (m[k]["value"] if isinstance(m.get(k), dict) else m.get(k))
    recs.append(dict(start=md["request_start_ns"], end=md["request_end_ns"], isl=g("input_sequence_length"),
                     osl=g("output_sequence_length"), ttft=g("time_to_first_token"), lat=g("request_latency"),
                     itl=g("inter_token_latency"), fitl=g("full_response_inter_token_latency")))
dur = (max(r["end"] for r in recs) - min(r["start"] for r in recs)) / 1e9
tin = sum(r["isl"] for r in recs); tout = sum(r["osl"] for r in recs)
s = lambda key: [r[key] / 1e3 for r in recs if r[key] is not None]  # ms -> s
# ITL is undefined for single-token responses (recorded as 0): leave those out.
itl, fitl = [x for x in s("itl") if x > 0], [x for x in s("fitl") if x > 0]
it = stats(itl)
intvty = {"mean": round(statistics.fmean(1 / x for x in itl), 5), "p50": round(1 / pct(itl, 50), 5),
          "p75": round(1 / pct(itl, 75), 5), "p90": round(1 / pct(itl, 90), 5), "p95": round(1 / pct(itl, 95), 5)}

T = json.loads(a.template.read_text())
plan = json.loads((a.run_dir / "plan.json").read_text())
gpus = T["num_prefill_gpu"] + T["num_decode_gpu"]
out = {k: v for k, v in T.items() if k not in ("request_metrics", "server_metrics")}
out.update(conc=int(plan["conc"]), image=plan["image"],
           num_requests_total=counts["warmup"] + counts["profiling"], num_requests_successful=len(recs),
           request_accounting={"records_total": counts["warmup"] + counts["profiling"], "records_profiled": len(recs),
                               "records_dropped_total": counts["warmup"], "records_warmup_dropped": counts["warmup"],
                               "records_error_dropped": counts["errors"], "error_categories": {}},
           reconstructed=True,
           warnings=[f"reconstructed from {jsonl.name} by notes/c264/reconstruct_result.py: the aiperf client hung in "
                     "post-processing and wrote no summary; config fields from " + a.template.name])
out["request_metrics"] = {
    "latency": {"ttft": stats(s("ttft")), "e2el": stats(s("lat")), "itl": it, "full_response_itl": stats(fitl),
                "intvty": intvty},
    "tokens": {"input": {"total": tin, "mean": round(tin / len(recs), 5)},
               "output_actual": {"total": tout, "mean": round(tout / len(recs), 5)}},
    "throughput": {"input": {"tokens_per_second": round(tin / dur, 5)}, "output": {"tokens_per_second": round(tout / dur, 5)},
                   "total": {"tokens_per_second": round((tin + tout) / dur, 5)}, "duration_seconds": round(dur, 5),
                   "per_gpu": {"total_tput_tps": round((tin + tout) / dur / gpus, 5),
                               "output_tput_tps": round(tout / dur / gpus, 5), "input_tput_tps": round(tin / dur / gpus, 5)}},
}
rm = out["request_metrics"]
print(f"{a.run_dir.name}: {len(recs)} profiled, {counts['errors']} errors, {counts['cancelled']} cancelled, "
      f"duration {dur:.2f} s; tok/s/GPU {rm['throughput']['per_gpu']['total_tput_tps']:.2f}, "
      f"P90 intvty {intvty['p90']:.2f}, TTFT mean {rm['latency']['ttft']['mean']:.2f} s")
if a.check:
    O = json.loads(a.check.read_text())["request_metrics"]
    for path in (("throughput", "per_gpu", "total_tput_tps"), ("throughput", "duration_seconds"),
                 ("latency", "itl", "p90"), ("latency", "full_response_itl", "p90"), ("latency", "intvty", "p90"),
                 ("latency", "ttft", "mean"), ("latency", "ttft", "p90")):
        x, y = rm, O
        for k in path: x, y = x[k], y[k]
        print(f"  check {'.'.join(path):34s} recon {x:14.5f} official {y:14.5f} diff {abs(x - y) / abs(y):.4%}")
if a.out:
    a.out.write_text(json.dumps(out, indent=2)); print("wrote", a.out)
