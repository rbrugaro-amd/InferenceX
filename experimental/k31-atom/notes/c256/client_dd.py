"""client_dd.py <profile_export.jsonl>: client-side decomposition of a C=N agentx run (profiling phase only):
in-flight occupancy, per-request time split (TTFT vs decode), inter-turn client gaps, TTFT vs uncached tokens."""
import json, sys, statistics as st, collections
recs = []
for line in open(sys.argv[1]):
    d = json.loads(line); md, m = d["metadata"], d["metrics"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"): continue
    g = lambda k: (m[k]["value"] if isinstance(m.get(k), dict) else m.get(k))
    recs.append(dict(conv=md["conversation_id"], turn=md["turn_index"], issued=md["credit_issued_ns"] / 1e9,
                     start=md["request_start_ns"] / 1e9, end=md["request_end_ns"] / 1e9, ttft=(g("time_to_first_token") or 0) / 1e3,
                     lat=(g("request_latency") or 0) / 1e3, isl=g("input_sequence_length") or 0, osl=g("output_sequence_length") or 0,
                     cached=g("usage_prompt_cache_read_tokens") or 0, kind=md.get("source_kind"), sess=md.get("session_num")))
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
def show(n, v, u=""): print(f"  {n:34s} n={len(v):6d} mean {st.mean(v):9.2f} p50 {q(v,.5):9.2f} p90 {q(v,.9):9.2f} p99 {q(v,.99):9.2f} {u}")
t0 = min(r["start"] for r in recs); t1 = max(r["end"] for r in recs); T = t1 - t0
print(f"profiling requests {len(recs)}  window {T:.0f} s  req/s {len(recs)/T:.2f}")
# in-flight occupancy (time-weighted), and split into 'in prefill' (start..start+ttft) vs 'in decode'
ev = []
for r in recs:
    ev += [(r["start"], 1, 0), (r["start"] + r["ttft"], -1, 0), (r["start"] + r["ttft"], 1, 1), (r["end"], -1, 1)]
ev.sort(); cur = [0, 0]; last = t0; acc = [0.0, 0.0]
for t, d, k in ev:
    acc[0] += cur[0] * (t - last); acc[1] += cur[1] * (t - last); last = t; cur[k] += d
print(f"time-avg in flight {sum(acc)/T:.1f}  (waiting for first token {acc[0]/T:.1f}, decoding {acc[1]/T:.1f})")
show("TTFT s", [r["ttft"] for r in recs]); show("decode time (lat-TTFT) s", [r["lat"] - r["ttft"] for r in recs])
show("request latency s", [r["lat"] for r in recs])
show("ISL", [r["isl"] for r in recs]); show("cached (usage) tok", [r["cached"] for r in recs])
show("uncached tok (ISL-cached)", [r["isl"] - r["cached"] for r in recs]); show("OSL", [r["osl"] for r in recs])
dec = [(r["lat"] - r["ttft"]) / (r["osl"] - 1) * 1e3 for r in recs if r["osl"] > 8]
show("per-request mean ITL ms (osl>8)", dec)
I = sum(r["isl"] for r in recs); O = sum(r["osl"] for r in recs); C = sum(r["cached"] for r in recs)
print(f"tokens: input {I/T:,.0f}/s (cached {C/I:.1%}, uncached {(I-C)/T:,.0f}/s)  output {O/T:,.0f}/s  total/GPU(32) {(I+O)/T/32:,.0f}")
# client gaps between consecutive turns of one conversation (issued of next - end of prev)
bc = collections.defaultdict(list)
for r in recs: bc[r["conv"]].append(r)
gaps = []
for v in bc.values():
    v.sort(key=lambda r: r["turn"])
    gaps += [b["start"] - a["end"] for a, b in zip(v, v[1:]) if b["turn"] == a["turn"] + 1]
if gaps: show("inter-turn gap (next start - prev end) s", gaps)
print(f"source kinds {collections.Counter(r['kind'] for r in recs).most_common()}")
# TTFT vs uncached tokens buckets
B = [0, 1000, 4000, 16000, 64000, 1e9]
for lo, hi in zip(B, B[1:]):
    v = [r for r in recs if lo <= r["isl"] - r["cached"] < hi]
    if v: print(f"  uncached [{lo:>6.0f},{hi:>8.0f}) n={len(v):5d} share {len(v)/len(recs):5.1%} TTFT mean {st.mean(r['ttft'] for r in v):6.2f} p50 {q([r['ttft'] for r in v],.5):6.2f} p90 {q([r['ttft'] for r in v],.9):6.2f}  ISL mean {st.mean(r['isl'] for r in v):8.0f}")
# per 10-min bin
print("per 10-min bin: req/s  in(tok/s)  out(tok/s)  TTFT mean  ITLreq p50  uncached/s")
for b in range(int(T // 600) + 1):
    v = [r for r in recs if t0 + b * 600 <= r["start"] < t0 + (b + 1) * 600]
    if not v: continue
    w = min(600, T - b * 600)
    dd = [(r["lat"] - r["ttft"]) / (r["osl"] - 1) * 1e3 for r in v if r["osl"] > 8]
    print(f"  bin{b} {len(v)/w:6.2f} {sum(r['isl'] for r in v)/w:9,.0f} {sum(r['osl'] for r in v)/w:7,.0f} {st.mean(r['ttft'] for r in v):7.2f} {q(dd,.5):7.2f} {sum(r['isl']-r['cached'] for r in v)/w:9,.0f}")
