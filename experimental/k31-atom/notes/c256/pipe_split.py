"""pipe_split.py <run dir>: split 'last prefill chunk scheduled -> client first token' into the PP pipeline part (until
the last stage's LMCache save for the request, OFFLOAD-SAVE-PROF rank 7) and the tail (KV transfer completion, D
admission, first decode step, streaming). Joins like ttft_join.py; 1 s log resolution, read means over many requests."""
import json, re, sys, glob, collections, statistics as st, datetime as dt
R = sys.argv[1]
def sec(t): h, m, s = t.split(":"); v = int(h) * 3600 + int(m) * 60 + int(s); return v + 86400 if v < 12 * 3600 else v
P = []
for f in sorted(glob.glob(f"{R}/prefill*/server.log")):
    arr, first, last, save = {}, {}, {}, collections.defaultdict(dict)
    for line in open(f, errors="replace"):
        m = re.match(r"\[atom (\d\d:\d\d:\d\d)\] (.*)", line)
        if not m: continue
        t = sec(m[1]); b = m[2]
        if (x := re.match(r"Request (\d+) arrived, input tokens: (\d+)", b)): arr[x[1]] = (t, int(x[2]))
        elif b.startswith("Scheduled prefill batch") and (x := re.search(r"done: \[([^\]]*)\].*req_ids: \(([^)]*)\)", b)):
            for r, d in zip(re.findall(r"\d+", x[2]), x[1].split(",")):
                first.setdefault(r, (t, int(d))); last[r] = t
        elif (x := re.match(r"\[OFFLOAD-SAVE-PROF\] rank=(\d+) req=(\d+) .*total_ms=([\d.]+)", b)):
            save[x[2]][int(x[1])] = t  # last save per rank (the final chunk's)
    for r, (t, isl) in arr.items():
        if r in first and 7 in save.get(r, {}) and 0 in save.get(r, {}):
            P.append(dict(t_arr=t, isl=isl, t_first=first[r][0], hit=first[r][1], t_last=last[r], s0=save[r][0], s7=save[r][7]))
by = collections.defaultdict(list)
for p in P: by[p["isl"]].append(p)
J = []; used = set()
for line in open(glob.glob(f"{R}/results/conc_*/aiperf_artifacts/profile_export.jsonl")[0]):
    j = json.loads(line); md, m = j["metadata"], j["metrics"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"): continue
    g = lambda k: (m[k]["value"] if isinstance(m.get(k), dict) else m.get(k))
    s_ = dt.datetime.fromtimestamp(md["request_start_ns"] / 1e9, dt.timezone.utc)
    s = s_.hour * 3600 + s_.minute * 60 + s_.second + s_.microsecond / 1e6; s = s + 86400 if s < 12 * 3600 else s
    c = [p for p in by.get(g("input_sequence_length"), []) if -1.5 <= p["t_arr"] - s <= 30 and id(p) not in used]
    if not c: continue
    p = min(c, key=lambda p: p["t_arr"] - s); used.add(id(p))
    J.append((p, s + g("time_to_first_token") / 1e3, g("input_sequence_length") - p["hit"]))
def q(v, f): v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
def show(n, v): print(f"  {n:46s} mean {st.mean(v):6.2f} p50 {q(v,.5):6.2f} p90 {q(v,.9):6.2f} p99 {q(v,.99):6.2f}")
print(f"{R.split('/')[-1]}: joined {len(J)}")
show("last chunk sched -> stage 0 save", [p["s0"] - p["t_last"] for p, fe, u in J])
show("stage 0 save -> stage 7 save (7 hops)", [p["s7"] - p["s0"] for p, fe, u in J])
show("last chunk sched -> stage 7 save (pipeline)", [p["s7"] - p["t_last"] for p, fe, u in J])
show("stage 7 save -> client first token (tail)", [fe - p["s7"] for p, fe, u in J])
print("  by uncached tokens: pipeline / tail means")
for lo, hi in [(0, 1024), (1024, 4096), (4096, 8192), (8192, 1 << 30)]:
    v = [(p, fe) for p, fe, u in J if lo <= u < hi]
    if v: print(f"   [{lo:>5},{hi:>10}) n={len(v):5d}  {st.mean(p['s7'] - p['t_last'] for p, fe in v):6.2f}  {st.mean(fe - p['s7'] for p, fe in v):6.2f}")
