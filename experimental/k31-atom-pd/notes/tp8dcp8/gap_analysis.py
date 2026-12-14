#!/usr/bin/env python3
"""TP8/DCP8 1P2D C=64 gap analysis: per-request TTFT decomposition, prefill step/duty/cache
statistics and decode batch/step statistics from the ATOM server logs + aiperf records, plus the
same engine-level statistics from the public vLLM logs (benchmark id 448908).

Usage: python3 -I gap_analysis.py RUN_DIR VLLM_LOG_DIR OUT_DIR
Read-only on RUN_DIR / VLLM_LOG_DIR; writes summary.json + charts into OUT_DIR.
Server log timestamps are second-resolution ([atom HH:MM:SS]); component times are therefore +-1 s.
"""
import bisect, datetime as dt, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

run, vdir, out = (Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
DAY = dt.datetime(2026, 12, 10, tzinfo=dt.timezone.utc)
T0 = (DAY + dt.timedelta(hours=2, minutes=16, seconds=2)).timestamp()  # profiling phase start
T1 = T0 + 3600


def ts(hms, day=DAY):
    h, m, s = (int(x) for x in hms.split(":"))
    return (day + dt.timedelta(hours=h, minutes=m, seconds=s)).timestamp()


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    f = int(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)


def summ(xs):
    return {"n": len(xs), "mean": st.fmean(xs) if xs else None, "p50": pct(xs, .5), "p90": pct(xs, .9), "p99": pct(xs, .99)}


R_T = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\] ")
R_ARR = re.compile(r"Request (\d+) arrived, input tokens: (\d+), pending requests: (\d+)")
R_SCH = re.compile(r"Scheduled prefill batch: (\d+) reqs, (\d+) new tokens \(done: \[([\d, ]*)\], new: \[([\d, ]*)\]\), req_ids: \(([\d, ]*)\)")
R_ENG = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs.*?GPU KV cache usage: ([\d.]+)%(?:, Prefix cache hit rate: ([\d.]+)%)?")
R_SEND = re.compile(r"Engine Core: output send (\d+) reqs")
R_LOAD = re.compile(r"\[OFFLOAD-LOAD-PROF\] rank=0 req=(\d+) hbm=(\d+) lmc=(\d+) retrieved=(\d+).*total_ms=([\d.]+)")
R_SWAIT = re.compile(r"state load waited (\d+)ms")
R_TIERS = re.compile(r"\[Cache Tiers\] HBM-served \(KV prefix resident\): ([\d.]+)% \((\d+)/(\d+)\), lmcache-served \(CPU tier\): ([\d.]+)% \((\d+)/(\d+)\)")
R_CSI = re.compile(r"\[Cache Stats Interval\] Reqs: (\d+), Cached/Reusable: (\d+)/(\d+), Hit: ([\d.]+)%, Compressed-hit: ([\d.]+)%, Lost-to-checkpoint: ([\d.]+)%.*Unreachable: ([\d.]+)% of (\d+)")
R_LMFAIL = re.compile(r"^\S*\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+\] LMCache WARNING:.*Failed to allocate memory block")
R_MTP = re.compile(r"\[MTP Stats Interval\] Average toks/fwd: ([\d.]+)")
R_BP = re.compile(r"PD backpressure: parked=(\d+), waiting=(\d+), running=(\d+), resident=(\d+)/(\d+)")


def parse_atom(path):
    d = defaultdict(list)
    d["arr"] = {}
    for line in open(path, errors="replace"):
        m = R_T.match(line)
        if m:
            t = ts(m.group(1))
            body = line[m.end():]
            if (a := R_ARR.search(body)):
                d["arr"][int(a.group(1))] = (t, int(a.group(2)), int(a.group(3)))
            elif (a := R_SCH.search(body)):
                done = [int(x) for x in a.group(3).split(",") if x.strip()]
                new = [int(x) for x in a.group(4).split(",") if x.strip()]
                ids = [int(x) for x in a.group(5).split(",") if x.strip()]
                d["steps"].append((t, list(zip(ids, done, new))))
            elif (a := R_ENG.search(body)):
                d["eng"].append((t, float(a.group(1)), float(a.group(2)), int(a.group(3)), int(a.group(4)), float(a.group(5)), float(a.group(6) or "nan")))
            elif (a := R_SEND.search(body)):
                d["send"].append((t, int(a.group(1))))
            elif (a := R_LOAD.search(body)):
                d["load"].append((t, int(a.group(1)), int(a.group(3)), float(a.group(5))))
            elif (a := R_TIERS.search(body)):
                d["tiers"].append((t,) + tuple(float(x) for x in a.groups()))
            elif (a := R_CSI.search(body)):
                d["csi"].append((t,) + tuple(float(x) for x in a.groups()))
            elif (a := R_MTP.search(body)):
                d["mtp"].append((t, float(a.group(1))))
            elif (a := R_BP.search(body)):
                d["bp"].append((t,) + tuple(int(x) for x in a.groups()))
            continue
        if (a := R_SWAIT.search(line)):
            m2 = re.search(r"(\d\d:\d\d:\d\d)\]", line)
            d["swait"].append((ts(m2.group(1)), int(a.group(1))))
        elif (a := R_LMFAIL.match(line)):
            d["lmfail"].append(dt.datetime.strptime(a.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp())
    return d


snap = run / "final_snapshot"
P = parse_atom(snap / "prefill0/server.log")
D = [parse_atom(snap / f"decode{i}/server.log") for i in (0, 1)]
res = {}

# ---------------- client records (profiling phase) ----------------
recs = []
for line in open(run / "results/conc_64/aiperf_artifacts/profile_export.jsonl"):
    r = json.loads(line)
    md, mt = r["metadata"], r["metrics"]
    if md.get("benchmark_phase") != "profiling" or "time_to_first_token" not in mt:
        continue
    recs.append({"start": md["request_start_ns"] / 1e9, "ttft": mt["time_to_first_token"]["value"] / 1e3,
                 "isl": int(mt["usage_prompt_tokens"]["value"]), "osl": mt["output_sequence_length"]["value"],
                 "itl": mt.get("inter_token_latency", {}).get("value"), "turn": md.get("turn_index"),
                 "kind": md.get("source_kind"), "conv": md.get("conversation_id")})
recs.sort(key=lambda r: r["start"])
res["client"] = {"n": len(recs), "ttft": summ([r["ttft"] for r in recs])}

# ---------------- prefill per-request timeline ----------------
steps = P["steps"]
step_t = [s[0] for s in steps]
first_sched, last_sched, cached0, computed, nchunks = {}, {}, {}, defaultdict(int), defaultdict(int)
for i, (t, items) in enumerate(steps):
    for rid, done, new in items:
        if rid not in first_sched:
            first_sched[rid] = (t, i)
            cached0[rid] = done
        last_sched[rid] = (t, i)
        computed[rid] += new
        nchunks[rid] += 1


def step_end(i):
    """End of step i ~ the next schedule line (the engine schedules the next batch right after)."""
    return step_t[i + 1] if i + 1 < len(steps) else step_t[i] + 1


by_isl = defaultdict(list)
for rid, (t, isl, _) in P["arr"].items():
    by_isl[isl].append((t, rid))
dec_by_isl = defaultdict(list)
for k, dd in enumerate(D):
    for rid, (t, isl, _) in dd["arr"].items():
        dec_by_isl[isl].append((t, k, rid))
used_p, used_d = set(), set()
rows = []
for r in recs:
    cands = sorted(c for c in by_isl.get(r["isl"], []) if c[1] not in used_p and r["start"] - 3 <= c[0] <= r["start"] + 30)
    if not cands:
        continue
    tp, rid = cands[0]
    used_p.add(rid)
    if rid not in first_sched:
        continue
    tfs, ifs = first_sched[rid]
    tls, ils = last_sched[rid]
    tend = step_end(ils)
    dc = sorted(c for c in dec_by_isl.get(r["isl"], []) if (c[1], c[2]) not in used_d and c[0] >= tls - 1)
    if not dc:
        continue
    td, k, drid = dc[0]
    used_d.add((k, drid))
    tft = r["start"] + r["ttft"]
    rows.append({"start": r["start"], "ttft": r["ttft"], "isl": r["isl"], "turn": r["turn"], "kind": r["kind"],
                 "router_to_prefill": tp + .5 - r["start"], "prefill_queue": tfs - tp, "prefill_compute": tend - tfs,
                 "handoff": td - tend, "decode_first_token": tft - (td + .5), "cached": cached0[rid],
                 "computed": computed[rid], "chunks": nchunks[rid], "decode": k})
res["join"] = {"matched": len(rows), "of": len(recs)}
comps = ["router_to_prefill", "prefill_queue", "prefill_compute", "handoff", "decode_first_token"]
res["ttft_components"] = {c: summ([x[c] for x in rows]) for c in comps + ["ttft"]}
srt = sorted(rows, key=lambda x: x["ttft"])
bands = {"p40-60": (0.4, 0.6), "p85-95": (0.85, 0.95), "all": (0, 1)}
res["ttft_bands"] = {}
for b, (lo, hi) in bands.items():
    sub = srt[int(lo * len(srt)):max(int(hi * len(srt)), int(lo * len(srt)) + 1)]
    res["ttft_bands"][b] = {c: st.fmean(x[c] for x in sub) for c in comps + ["ttft", "computed", "cached", "isl", "chunks"]}
# share of TTFT from the queue
res["queue_share_of_mean_ttft"] = sum(x["prefill_queue"] for x in rows) / sum(x["ttft"] for x in rows)
# per-request computed tokens by class
cls = defaultdict(list)
for x in rows:
    c = "first_turn" if x["turn"] == 0 else "later_turn"
    cls[c].append(x)
res["computed_by_class"] = {c: {"n": len(v), "computed_mean": st.fmean(x["computed"] for x in v),
                               "isl_mean": st.fmean(x["isl"] for x in v),
                               "computed_frac": sum(x["computed"] for x in v) / sum(x["isl"] for x in v),
                               "ttft_mean": st.fmean(x["ttft"] for x in v)} for c, v in cls.items()}

# ---------------- prefill steps, duty cycle, step time ----------------
win = [(i, s) for i, s in enumerate(steps) if T0 <= s[0] < T1]
tok_win = sum(sum(n for _, _, n in s[1]) for _, s in win)
eng_win = [e for e in P["eng"] if T0 <= e[0] < T1]
res["prefill"] = {
    "steps_in_hour": len(win), "tokens_computed_in_hour": tok_win, "avg_tok_s_hour": tok_win / 3600,
    "tokens_per_step_mean": tok_win / max(1, len(win)), "mean_step_s": 3600 / max(1, len(win)),
    "reqs_per_step_mean": st.fmean(len(s[1]) for _, s in win),
    "engine_running_mean": st.fmean(e[3] for e in eng_win), "engine_waiting_mean": st.fmean(e[4] for e in eng_win),
    "engine_waiting_p90": pct([e[4] for e in eng_win], .9), "engine_waiting_max": max(e[4] for e in eng_win),
    "engine_prompt_tps_mean": st.fmean(e[1] for e in eng_win),
    "engine_samples_waiting0": sum(1 for e in eng_win if e[4] == 0) / len(eng_win),
}
# duty: seconds of the hour in which no step was scheduled while work was waiting
gaps = [(step_t[i + 1] - step_t[i]) for i, _ in win if i + 1 < len(steps)]
res["prefill"]["gaps_ge3s"] = sum(1 for g in gaps if g >= 3)
res["prefill"]["gap_seconds_ge3s"] = sum(g for g in gaps if g >= 3)
res["prefill"]["max_gap_s"] = max(gaps)
# step time vs context: bucket by max done in the step; mean(dt) is unbiased for 1 s timestamps
bk = defaultdict(lambda: [0, 0.0, 0])
for i, (t, items) in win:
    if i + 1 >= len(steps):
        continue
    dtt = step_t[i + 1] - t
    if dtt > 5:  # idle gap or stall: excluded from the compute model, counted above
        continue
    ntok = sum(n for _, _, n in items)
    ctx = max(d + n for _, d, n in items)
    key = min(int(ctx / 65536), 12)
    b = bk[key]
    b[0] += 1; b[1] += dtt; b[2] += ntok
res["prefill"]["step_time_by_ctx"] = [{"ctx_lo_K": k * 64, "ctx_hi_K": (k + 1) * 64 if k < 12 else None, "steps": v[0],
                                       "mean_step_s": v[1] / v[0], "tok_per_step": v[2] / v[0], "tok_s": v[2] / v[1] if v[1] else None}
                                      for k, v in sorted(bk.items())]
# least squares: dt = a + b*tokens + c*sum(new*ctx_mid)/1e9  (attention-ish term)
X, Y = [], []
for i, (t, items) in win:
    if i + 1 >= len(steps):
        continue
    dtt = step_t[i + 1] - t
    if dtt > 5:
        continue
    ntok = sum(n for _, _, n in items)
    att = sum(n * (d + n / 2) for _, d, n in items) / 1e9
    X.append((1.0, ntok / 8192, att, len(items))); Y.append(dtt)
try:
    import numpy as np
    A = np.array(X); y = np.array(Y)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res["prefill"]["step_model"] = {"intercept_s": coef[0], "per_8k_tokens_s": coef[1], "per_1e9_tok_ctx_s": coef[2],
                                    "per_req_s": coef[3], "n": len(Y), "mean_att": float(A[:, 2].mean()),
                                    "mean_tok8k": float(A[:, 1].mean()), "mean_reqs": float(A[:, 3].mean()),
                                    "pred_mean_s": float((A @ coef).mean()), "obs_mean_s": float(y.mean())}
except Exception as e:  # numpy missing
    res["prefill"]["step_model"] = str(e)
# chunk-size histogram per step and partial-chunk splitting
res["prefill"]["steps_full_8192"] = sum(1 for _, s in win if sum(n for _, _, n in s[1]) >= 8000) / len(win)
# cache: cached at first schedule vs input (requests first scheduled in the hour)
inh = [rid for rid, (t, i) in first_sched.items() if T0 <= t < T1 and rid in P["arr"]]
inp = sum(P["arr"][r][1] for r in inh); cch = sum(cached0[r] for r in inh); cmp_ = sum(computed[r] for r in inh)
res["prefill"]["cache_hour"] = {"reqs": len(inh), "input": inp, "cached_at_first_sched": cch, "computed": cmp_,
                                "hit": cch / inp, "computed_frac": cmp_ / inp, "computed_per_req": cmp_ / len(inh),
                                "zero_hit_reqs": sum(1 for r in inh if cached0[r] == 0),
                                "zero_hit_tokens": sum(P["arr"][r][1] for r in inh if cached0[r] == 0)}
lw = [l for l in P["load"] if T0 <= l[0] < T1]
res["prefill"]["lmcache_loads_hour"] = {"n": len(lw), "tokens": sum(l[2] for l in lw), "ms": summ([l[3] for l in lw]),
                                        "total_s": sum(l[3] for l in lw) / 1e3}
sw = [s for s in P["swait"] if T0 <= s[0] < T1]
res["prefill"]["state_load_waits_hour"] = {"n": len(sw), "total_s": sum(s[1] for s in sw) / 1e3}
lf = [t for t in P["lmfail"] if T0 <= t < T1]
res["prefill"]["lmcache_alloc_fail_lines_hour"] = len(lf)
res["prefill"]["lmcache_alloc_fail_first"] = dt.datetime.fromtimestamp(min(P["lmfail"]), dt.timezone.utc).isoformat() if P["lmfail"] else None
res["prefill"]["cache_tiers_last"] = P["tiers"][-1] if P["tiers"] else None
csi_w = [c for c in P["csi"] if T0 <= c[0] < T1]
if csi_w:
    res["prefill"]["cache_stats_interval_hour"] = {"hit_mean": st.fmean(c[4] for c in csi_w), "compressed_hit_mean": st.fmean(c[5] for c in csi_w),
                                                   "lost_to_ckpt_mean": st.fmean(c[6] for c in csi_w)}

# ---------------- decode ----------------
res["decode"] = []
for k, dd in enumerate(D):
    ew = [e for e in dd["eng"] if T0 <= e[0] < T1]
    mtp = [m[1] for m in dd["mtp"] if T0 <= m[0] < T1]
    al = st.fmean(mtp) if mtp else 3.363
    act = [e for e in ew if e[3] > 0 and e[2] > 0]
    # step time = running*AL/gen_tps (all running decode every step); per-request ITL = step/AL
    byrun = defaultdict(list)
    for e in act:
        byrun[e[3]].append(e[3] * al / e[2])
    res["decode"].append({
        "engine_samples": len(ew), "running_mean": st.fmean(e[3] for e in ew), "waiting_mean": st.fmean(e[4] for e in ew),
        "running_eq16_frac": sum(1 for e in ew if e[3] >= 16) / len(ew), "gen_tps_mean": st.fmean(e[2] for e in ew),
        "al_mean": al, "kv_pct_max": max(e[5] for e in ew),
        "prefix_hit_mean": st.fmean(e[6] for e in ew if e[6] == e[6]),
        "step_ms_by_running": {r: 1e3 * st.fmean(v) for r, v in sorted(byrun.items()) if len(v) >= 3},
        "step_ms_overall": 1e3 * sum(e[3] * al for e in act) / sum(e[2] for e in act),
    })

# ---------------- vLLM ----------------
RV = re.compile(r"INFO (\d\d-\d\d) (\d\d:\d\d:\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs(?:, Deferred: (\d+) reqs)?.*?GPU KV cache usage: ([\d.]+)%, Prefix cache hit rate: ([\d.]+)%, External prefix cache hit rate: ([\d.]+)%")
RVS = re.compile(r"INFO (\d\d-\d\d) (\d\d:\d\d:\d\d) \[metrics.py:\d+\] SpecDecoding metrics: Mean acceptance length: ([\d.]+)")
VDAY = dt.datetime(2026, 12, 3, tzinfo=dt.timezone.utc)
V0 = ts("17:19:51", VDAY); V1 = V0 + 3600


def parse_v(path):
    e, s = [], []
    for line in open(path, errors="replace"):
        if (a := RV.search(line)):
            t = ts(a.group(2), VDAY)
            if V0 <= t < V1:
                e.append((t, float(a.group(3)), float(a.group(4)), int(a.group(5)), int(a.group(6)), int(a.group(7) or 0), float(a.group(8)), float(a.group(9)), float(a.group(10))))
        elif (a := RVS.search(line)):
            t = ts(a.group(2), VDAY)
            if V0 <= t < V1:
                s.append(float(a.group(3)))
    return e, s


vp, _ = parse_v(vdir / "mia1-p01-g18_prefill_w0.out")
res["vllm_prefill"] = {"samples": len(vp), "prompt_tps_mean": st.fmean(e[1] for e in vp), "running_mean": st.fmean(e[3] for e in vp),
                       "waiting_mean": st.fmean(e[4] for e in vp), "waiting_p90": pct([e[4] for e in vp], .9), "waiting_max": max(e[4] for e in vp),
                       "local_hit_mean": st.fmean(e[7] for e in vp), "external_hit_mean": st.fmean(e[8] for e in vp),
                       "computed_tokens_hour": sum(e[1] * 10 for e in vp),
                       "samples_waiting0": sum(1 for e in vp if e[4] == 0) / len(vp)}
res["vllm_decode"] = []
for f in ("mia1-p01-g19_decode_w0.out", "mia1-p01-g37_decode_w1.out"):
    ev, al = parse_v(vdir / f)
    alm = st.fmean(al) if al else 3.363
    act = [e for e in ev if e[3] > 0 and e[2] > 0]
    byrun = defaultdict(list)
    for e in act:
        byrun[e[3]].append(e[3] * alm / e[2])
    res["vllm_decode"].append({"samples": len(ev), "running_mean": st.fmean(e[3] for e in ev), "waiting_mean": st.fmean(e[4] for e in ev),
                               "deferred_mean": st.fmean(e[5] for e in ev), "running_eq16_frac": sum(1 for e in ev if e[3] >= 16) / len(ev),
                               "gen_tps_mean": st.fmean(e[2] for e in ev), "al_mean": alm,
                               "step_ms_by_running": {r: 1e3 * st.fmean(v) for r, v in sorted(byrun.items()) if len(v) >= 3},
                               "step_ms_overall": 1e3 * sum(e[3] * alm for e in act) / sum(e[2] for e in act)})

json.dump(res, open(out / "summary.json", "w"), indent=1, default=float)
json.dump(rows, open(out / "ttft_rows.json", "w"))

# ---------------- charts ----------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    tm = lambda t: (t - T0) / 60
    ew = [e for e in P["eng"] if T0 - 900 <= e[0] < T1]
    ax[0].plot([tm(e[0]) for e in ew], [e[4] for e in ew], label="prefill waiting", color="#c0392b")
    ax[0].plot([tm(e[0]) for e in ew], [e[3] for e in ew], label="prefill running", color="#2c7fb8")
    ax[0].plot([(e[0] - V0) / 60 for e in vp], [e[4] for e in vp], label="vLLM prefill waiting", color="#999999", lw=1)
    ax[0].set_ylabel("requests"); ax[0].legend(loc="upper left", fontsize=8)
    ax[1].plot([tm(e[0]) for e in ew], [e[1] / 1e3 for e in ew], label="ATOM prefill computed tok/s", color="#2c7fb8")
    ax[1].plot([(e[0] - V0) / 60 for e in vp], [e[1] / 1e3 for e in vp], label="vLLM prefill computed tok/s", color="#999999", lw=1)
    ax[1].set_ylabel("K tok/s"); ax[1].legend(loc="upper left", fontsize=8)
    for k, dd in enumerate(D):
        e2 = [e for e in dd["eng"] if T0 - 900 <= e[0] < T1]
        ax[2].plot([tm(e[0]) for e in e2], [e[3] for e in e2], label=f"ATOM decode{k} running", lw=1)
    ax[2].set_ylabel("running"); ax[2].set_xlabel("minutes from profiling start (ATOM 02:16:02, vLLM 17:19:51)")
    ax[2].legend(loc="upper left", fontsize=8)
    for a in ax:
        a.axvline(0, color="k", lw=.5)
    fig.tight_layout(); fig.savefig(out / "fig1_prefill_queue_timeline.png", dpi=110)
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = [x["ttft"] for x in srt]
    bottom = [0] * len(srt)
    idx = list(range(len(srt)))
    for c, col in zip(comps, ["#bbbbbb", "#c0392b", "#2c7fb8", "#f39c12", "#27ae60"]):
        v = [max(0, x[c]) for x in srt]
        ax.bar(idx, v, bottom=bottom, width=1.0, color=col, label=c, linewidth=0)
        bottom = [b + w for b, w in zip(bottom, v)]
    ax.set_xlabel("requests sorted by TTFT"); ax.set_ylabel("s"); ax.set_yscale("symlog", linthresh=1)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "fig2_ttft_decomposition.png", dpi=110)
except Exception as e:
    print("charts skipped:", e)
print(json.dumps(res, indent=1, default=float))
