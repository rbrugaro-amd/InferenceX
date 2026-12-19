"""readout.py <run dir> [minutes]: 2P1D EP readout. Client: chart numbers over the scored window, TTFT / ITL by
10-min bin. Servers: per decode DP engine Running / Waiting (occupancy vs max-num-seqs), per prefill prompt
throughput, Running / Waiting and prefix-cache hit rate, by 10-min bin of the scored phase."""
import json, re, sys, glob, os, statistics as st, datetime as dt
run = sys.argv[1]; mins = float(sys.argv[2]) if len(sys.argv) > 2 else None
P = glob.glob(f"{run}/results/conc_*/aiperf_artifacts/profile_export.jsonl")[0]
R = []
for l in open(P):
    d = json.loads(l); m = d["metadata"]; x = d.get("metrics", {})
    if m.get("benchmark_phase") != "profiling" or "error" in x or not m.get("request_end_ns"): continue
    R.append((m["request_start_ns"], m["request_end_ns"], x))
t0 = min(r[0] for r in R); t1 = t0 + mins * 60e9 if mins else max(r[1] for r in R)
W = [r for r in R if r[1] <= t1]; win = (t1 - t0) / 1e9
g = lambda r, k: r[2][k]["value"]
tok = sum(g(r, "input_sequence_length") + g(r, "output_sequence_length") for r in W)
itl = sorted(g(r, "inter_token_latency") for r in W if "inter_token_latency" in r[2])
tt = sorted(g(r, "time_to_first_token") / 1e3 for r in W)
q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]
print(f"window {win/60:.1f} min, {len(W)} requests: {tok/win/32:.0f} tok/s/GPU, P90 intvty {1000/q(itl,.9):.2f}, "
      f"ITL mean {st.mean(itl):.2f} / p90 {q(itl,.9):.2f} ms, TTFT mean {st.mean(tt):.2f} / p90 {q(tt,.9):.2f} s")
print("\n10-min bins (by request start): n, TTFT mean, ITL p90, tok/s/GPU of requests ending in the bin")
for b in range(int(win // 600) + 1):
    lo, hi = t0 + b * 600e9, t0 + (b + 1) * 600e9
    S = [r for r in W if lo <= r[0] < hi]; E = [r for r in W if lo <= r[1] < hi]
    if not S: continue
    i = sorted(g(r, "inter_token_latency") for r in S if "inter_token_latency" in r[2])
    et = sum(g(r, "input_sequence_length") + g(r, "output_sequence_length") for r in E)
    print(f"  {b*10:3d}-{b*10+10:3d} min  n {len(S):5d}  TTFT {st.mean(g(r,'time_to_first_token')/1e3 for r in S):5.2f} s"
          f"  ITL p90 {q(i,.9) if i else 0:5.2f} ms  {et/min(600,(t1-lo)/1e9)/32:7.0f}")
day = dt.datetime.fromtimestamp(t0 / 1e9, dt.timezone.utc).date()
def sec(t): h, m, s = map(int, t.split(":")); return dt.datetime(day.year, day.month, day.day, h, m, s, tzinfo=dt.timezone.utc).timestamp()
pat = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\] Engine (\d+): Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs.*?Prefix cache hit rate: ([\d.]+)%")
for role in ("decode0", "decode1", "prefill0", "prefill1"):
    f = f"{run}/{role}/server.log"
    if not os.path.exists(f): continue
    rows = []
    for l in open(f, errors="replace"):
        m = pat.match(l)
        if m and t0 / 1e9 <= sec(m.group(1)) <= t1 / 1e9:
            rows.append((sec(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)), int(m.group(6)), float(m.group(7))))
    if not rows: print(f"\n{role}: no engine stats in window"); continue
    eng = sorted({r[1] for r in rows})
    print(f"\n{role}: {len(eng)} engine(s), {len(rows)} samples")
    for b in range(int(win // 600) + 1):
        lo = t0 / 1e9 + b * 600; B = [r for r in rows if lo <= r[0] < lo + 600]
        if not B: continue
        run_ = [r[4] for r in B]; wait = [r[5] for r in B]
        line = f"  {b*10:3d}-{b*10+10:3d} min  running mean {st.mean(run_):5.1f} max {max(run_):3d}  waiting mean {st.mean(wait):5.1f} max {max(wait):3d}"
        if role.startswith("prefill"): line += f"  prompt tok/s mean {st.mean(r[2] for r in B):8.0f}  hit {st.mean(r[6] for r in B):5.1f}%"
        else: line += f"  gen tok/s/engine {st.mean(r[3] for r in B):6.0f}  frac(waiting>0) {sum(w>0 for w in wait)/len(wait):.2f}"
        print(line)
