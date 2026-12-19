"""ttft_join.py <run dir>: per-request TTFT decomposition for a 2P1D ATOM run by joining the client records with the
prefill and decode server logs on prompt length (request ids are per-instance counters). Log timestamps have 1 s
resolution, so components are accurate as means/percentiles over many requests, not per request."""
import json, re, sys, glob, bisect, statistics as st, collections, datetime as dt
R = sys.argv[1]
def sec(t): h, m, s = t.split(":"); v = int(h) * 3600 + int(m) * 60 + int(s); return v + 86400 if v < 12 * 3600 else v
ts = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\]")
def parse_prefill(f):
    arr, first, last, hit = {}, {}, {}, {}
    for line in open(f, errors="replace"):
        m = ts.match(line)
        if not m: continue
        t = sec(m.group(1))
        if (m2 := re.search(r"Request (\d+) arrived, input tokens: (\d+)", line)): arr[m2.group(1)] = (t, int(m2.group(2)))
        elif "Scheduled prefill batch" in line and (m2 := re.search(r"done: \[([^\]]*)\], new: \[([^\]]*)\]\), req_ids: \(([^)]*)\)", line)):
            done = [int(x) for x in m2.group(1).split(",")]; ids = re.findall(r"\d+", m2.group(3))
            for r, d in zip(ids, done):
                if r not in first: first[r] = t; hit[r] = d
                last[r] = t
    return [dict(inst=f.split("/")[-2], t_arr=v[0], isl=v[1], t_first=first.get(r), t_last=last.get(r), hit=hit.get(r)) for r, v in arr.items()]
def parse_decode(f):
    # 4 API server processes interleave their lines, so arrivals are taken on their own (not paired with "add rank").
    out = []
    for line in open(f, errors="replace"):
        m = ts.match(line)
        if m and (m2 := re.search(r"Request (\d+) arrived, input tokens: (\d+)", line)):
            out.append(dict(t_arr=sec(m.group(1)), isl=int(m2.group(2))))
    return out
P = [x for f in sorted(glob.glob(f"{R}/prefill*/server.log")) for x in parse_prefill(f)]
D = parse_decode(f"{R}/decode0/server.log")
byisl_p = collections.defaultdict(list); byisl_d = collections.defaultdict(list)
for p in P: byisl_p[p["isl"]].append(p)
for d in D: byisl_d[d["isl"]].append(d)
recs = []
for line in open(glob.glob(f"{R}/results/conc_*/aiperf_artifacts/profile_export.jsonl")[0]):
    j = json.loads(line); md, m = j["metadata"], j["metrics"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"): continue
    g = lambda k: (m[k]["value"] if isinstance(m.get(k), dict) else m.get(k))
    st_ = dt.datetime.fromtimestamp(md["request_start_ns"] / 1e9, dt.timezone.utc)
    s = st_.hour * 3600 + st_.minute * 60 + st_.second + st_.microsecond / 1e6; s = s + 86400 if s < 12 * 3600 else s
    recs.append(dict(start=s, ttft=(g("time_to_first_token") or 0) / 1e3, isl=g("input_sequence_length"), cached=g("usage_prompt_cache_read_tokens") or 0))
J = []; used = set()
for r in recs:
    c = [p for p in byisl_p.get(r["isl"], []) if -1.5 <= p["t_arr"] - r["start"] <= 30 and id(p) not in used and p["t_first"] is not None]
    if not c: continue
    p = min(c, key=lambda p: p["t_arr"] - r["start"]); used.add(id(p))
    fe = r["start"] + r["ttft"]
    # Early handoff (ATOM_PD_EARLY_HANDOFF, default on): P answers the router when it first schedules the prefill, so D
    # receives the request at prefill start and the KV arrives chunk by chunk.
    c2 = [d for d in byisl_d.get(r["isl"], []) if p["t_first"] - 1.5 <= d["t_arr"] <= fe + 1.5 and id(d) not in used]
    if not c2: continue
    d = min(c2, key=lambda d: d["t_arr"]); used.add(id(d))
    J.append(dict(r=r, p=p, d=d))
print(f"joined {len(J)} of {len(recs)} profiling requests")
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
def show(n, v): print(f"  {n:44s} mean {st.mean(v):6.2f} p50 {q(v,.5):6.2f} p90 {q(v,.9):6.2f} p99 {q(v,.99):6.2f}")
comp = [("client start -> prefill arrive", lambda x: x["p"]["t_arr"] - x["r"]["start"]),
        ("prefill queue (arrive -> 1st sched)", lambda x: x["p"]["t_first"] - x["p"]["t_arr"]),
        ("1st sched -> decode arrive (router hop)", lambda x: x["d"]["t_arr"] - x["p"]["t_first"]),
        ("prefill sched span (1st -> last chunk)", lambda x: x["p"]["t_last"] - x["p"]["t_first"]),
        ("last chunk sched -> first token", lambda x: x["r"]["start"] + x["r"]["ttft"] - x["p"]["t_last"]),
        ("TTFT (client)", lambda x: x["r"]["ttft"])]
for n, f in comp: show(n, [f(x) for x in J])
print("  prefill-side hit (done at 1st sched)/ISL:", f"{sum(x['p']['hit'] for x in J)/sum(x['r']['isl'] for x in J):.1%}",
      " client cached/ISL:", f"{sum(x['r']['cached'] for x in J)/sum(x['r']['isl'] for x in J):.1%}")
print("by prefill instance:")
for inst in sorted({x["p"]["inst"] for x in J}):
    v = [x for x in J if x["p"]["inst"] == inst]
    print(f" {inst}: n={len(v)} uncached-at-prefill tok {sum(x['r']['isl']-x['p']['hit'] for x in v):,}")
    for n, f in comp[1:5]: show(n, [f(x) for x in v])
print("by uncached-at-prefill tokens (mean s): pre-arrive queue hop span last->1st-token TTFT")
for lo, hi in [(0, 1024), (1024, 4096), (4096, 8192), (8192, 32768), (32768, 1 << 30)]:
    v = [x for x in J if lo <= x["r"]["isl"] - x["p"]["hit"] < hi]
    if v: print(f"  [{lo:>6},{hi:>10}) n={len(v):5d} " + " ".join(f"{st.mean(f(x) for x in v):7.2f}" for n, f in comp))
print("by 10-min bin (mean s): pre-arrive queue hop span last->1st-token TTFT")
t0 = min(x["r"]["start"] for x in J)
for b in range(7):
    v = [x for x in J if t0 + b * 600 <= x["r"]["start"] < t0 + (b + 1) * 600]
    if v: print(f"  bin{b} n={len(v):5d} " + " ".join(f"{st.mean(f(x) for x in v):7.2f}" for n, f in comp))
