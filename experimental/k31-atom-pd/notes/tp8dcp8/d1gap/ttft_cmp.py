#!/usr/bin/env python3
"""ttft_cmp.py <label>=<profile_export.jsonl>[@<minutes>] ...: per-request TTFT and decode split of aiperf exports,
measured phase only (benchmark_phase != warmup, not cancelled), optionally only requests starting within the first
<minutes> of the measured phase. Per run: TTFT mean / p50 / p90 / p99, share of the TTFT sum from requests with
TTFT >= 5 s and >= 20 s, TTFT by input-length bucket and by turn (0 = first turn of a session, cold prefix), the decode
time per request (latency - TTFT), output tokens and the inter-token time. Streams the file. Stdlib only."""
import json, statistics, sys

BK = [0, 8e3, 32e3, 64e3, 128e3, 256e3, 1e9]


def pct(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]


def load(path, minutes):
    recs = []
    for line in open(path):
        r = json.loads(line); md = r["metadata"]; m = r["metrics"]
        if md.get("benchmark_phase") == "warmup" or md.get("was_cancelled") or "time_to_first_token" not in m:
            continue
        recs.append((md["request_start_ns"], m["time_to_first_token"]["value"] / 1e3, m["request_latency"]["value"] / 1e3,
                     m["output_sequence_length"]["value"], m["input_sequence_length"]["value"], md.get("turn_index", -1)))
    recs.sort(); t0 = recs[0][0]
    if minutes:
        recs = [r for r in recs if r[0] - t0 < minutes * 60e9]
    return recs


def main(*specs):
    for spec in specs:
        lab, rest = spec.split("=", 1)
        path, mins = (rest.split("@") + [None])[:2]
        R = load(path, float(mins) if mins else None)
        tt = [r[1] for r in R]; S = sum(tt)
        dec = [r[2] - r[1] for r in R if r[3] > 1]; osl = [r[3] for r in R]
        itl = [(r[2] - r[1]) / (r[3] - 1) for r in R if r[3] > 1]
        print(f"== {lab}: n={len(R)} TTFT mean {statistics.mean(tt):.2f} p50 {pct(tt, .5):.2f} p90 {pct(tt, .9):.2f} "
              f"p99 {pct(tt, .99):.2f} s | share of TTFT sum from >=5 s {100 * sum(t for t in tt if t >= 5) / S:.0f}% "
              f">=20 s {100 * sum(t for t in tt if t >= 20) / S:.0f}% | mean TTFT without >=20 s "
              f"{statistics.mean([t for t in tt if t < 20]):.2f}")
        print(f"   decode per request {statistics.mean(dec):.2f} s, out tokens {statistics.mean(osl):.0f}, "
              f"ITL mean {1e3 * statistics.mean(itl):.2f} ms (token-weighted {1e3 * sum(dec) / sum(o - 1 for o in osl if o > 1):.2f})")
        for lo, hi in zip(BK, BK[1:]):
            v = [r[1] for r in R if lo <= r[4] < hi]
            if v:
                print(f"   ISL {lo / 1e3:>4.0f}-{hi / 1e3:<5.0f}K n={len(v):5d} TTFT mean {statistics.mean(v):6.2f} p50 {pct(v, .5):5.2f} p90 {pct(v, .9):6.2f}")
        for name, f in (("turn 0", lambda r: r[5] == 0), ("turn >0", lambda r: r[5] > 0)):
            v = [r[1] for r in R if f(r)]
            if v:
                print(f"   {name:8s} n={len(v):5d} TTFT mean {statistics.mean(v):6.2f} p50 {pct(v, .5):5.2f} p90 {pct(v, .9):6.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
