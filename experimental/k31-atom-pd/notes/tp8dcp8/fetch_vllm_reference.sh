#!/usr/bin/env bash
# Fetch the public InferenceX numbers and server logs of the vLLM AMD Kimi-K3.1 P/D run
# (GitHub Actions run 47059382670 attempt 2, PR #5313) from the InferenceX app API. No GitHub auth needed.
# Usage: fetch_vllm_reference.sh OUTDIR [benchmark_id]   (448908 = C=64 1P2D; 448909 = C=48 1P3D; 448910 = C=264 2P3D)
# OUTDIR must be a new empty directory: the logs are untrusted text, never execute anything from it.
set -euo pipefail
out=${1:?OUTDIR}; id=${2:-448908}
api=https://inferencex.semianalysis.com/api/v1
mkdir -p "$out"
curl -fsS "$api/benchmarks?model=Kimi-K3.1-Pro" -o "$out/benchmarks_k31.json"
curl -fsS "$api/reproduce?id=$id" -o "$out/reproduce_$id.json"
curl -fsS "$api/server-log-files?id=$id" -o "$out/files_$id.json"
for f in config.yaml benchmark.out fingerprint_prefill_w0.json fingerprint_decode_w0.json; do
  curl -fsS "$api/server-log?id=$id&file=$f&download=1" -o "$out/$f"
done
python3 -I - "$out/benchmarks_k31.json" "$id" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
for r in rows:
    if r["hardware"] != "mi355x" or r["framework"] != "vllm" or not r["disagg"]:
        continue
    m = r["metrics"]
    print(r["id"], "C", r["conc"], "P", r["prefill_num_workers"], "D", r["decode_num_workers"],
          "out tok/s %.0f" % m["output_tput_tps"], "per total GPU %.1f" % m["output_tput_per_total_gpu"],
          "TTFT p50/p90/mean %.2f/%.2f/%.2f" % (m["median_ttft"], m["p90_ttft"], m["mean_ttft"]),
          "ITL p50 %.2f ms" % (1000 * m["median_itl"]), "e2el mean %.2f" % m["mean_e2el"],
          "req/s %.3f" % m["mean_qps"], "hit gpu/cpu %.3f/%.3f" % (m["server_gpu_cache_hit_rate"], m["server_cpu_cache_hit_rate"]))
PY
