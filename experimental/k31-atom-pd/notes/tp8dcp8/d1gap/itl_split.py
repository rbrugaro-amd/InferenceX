#!/usr/bin/env python3
"""itl_split.py <label>=<profile_export.jsonl>[@<minutes>] ...: the per-request decode time split into the first gap
(time_to_second_token: KV handoff + decode admission, in ATOM P/D) and the steady part ((latency - TTFT - TT2T) /
(osl - 2)); and stream stalls: share of decode time in inter-chunk gaps > 100 ms. Measured phase only. Stdlib only."""
import json, statistics, sys
for spec in sys.argv[1:]:
    lab, rest = spec.split("=", 1); path, mins = (rest.split("@") + [None])[:2]
    R = []
    for line in open(path):
        r = json.loads(line); md = r["metadata"]; m = r["metrics"]
        if md.get("benchmark_phase") == "warmup" or md.get("was_cancelled") or "time_to_second_token" not in m:
            continue
        osl = m["output_sequence_length"]["value"]
        if osl < 3:
            continue
        ic = m.get("inter_chunk_latency", {}).get("value") or []
        R.append((md["request_start_ns"], m["time_to_first_token"]["value"], m["time_to_second_token"]["value"],
                  m["request_latency"]["value"], osl, sum(x for x in ic if x > 100), sum(ic), len(ic)))
    R.sort(); t0 = R[0][0]
    if mins:
        R = [r for r in R if r[0] - t0 < float(mins) * 60e9]
    tt2 = [r[2] for r in R]; dec = [r[3] - r[1] for r in R]
    steady = [(r[3] - r[1] - r[2]) / (r[4] - 2) for r in R]
    toks = sum(r[4] - 1 for r in R)
    print(f"{lab}: n={len(R)} TT2T mean {statistics.mean(tt2):.0f} ms p50 {statistics.median(tt2):.0f} p90 "
          f"{sorted(tt2)[int(.9 * len(tt2))]:.0f} | decode/request {statistics.mean(dec) / 1e3:.2f} s of which TT2T "
          f"{100 * sum(tt2) / sum(dec):.1f}% | ITL all {sum(dec) / toks:.2f} ms, steady (tokens 3..) "
          f"{sum(r[3] - r[1] - r[2] for r in R) / sum(r[4] - 2 for r in R):.2f} ms | chunk gaps >100 ms: "
          f"{100 * sum(r[5] for r in R) / max(1, sum(r[6] for r in R)):.1f}% of chunk time | chunks/token "
          f"{sum(r[7] for r in R) / toks:.2f}")
