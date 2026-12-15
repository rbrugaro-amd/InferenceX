#!/usr/bin/env python3
"""decode_bench.py: client of the standalone decode step-time bench (stdlib only; runs on the node).

  decode_bench.py pwarm  --ep H:P --model M --prompts F --n N --conc C --out J
      Prefill prompts 0..N-1 once (max_tokens 1, temperature 0, C in flight) so the decode runs hit the prefix cache;
      then re-sends prompt 0 to check it is cached.

  decode_bench.py decode --ep H:P --model M --prompts F --b B --log server.log --k K --out J
                         [--settle 2] [--win 12] [--max-tokens 8192] [--temp none] [--gap-ms 6] [--prof-win 0]
      Holds exactly B streamed requests (prompt i for request i, ignore_eos, AgentX's default sampling when
      --temp none) decoding together. The window opens --settle s after every request has its first token and lasts
      --win s; then every stream is closed (the server aborts them), so no request finishes inside the window.
      Step time, from three sources over the window:
        server  [STEP-PROF] lines (ATOM_STEP_PROFILE=1): the period between consecutive engine steps with reqs == B
                (no request arrives inside the window, so all are decode steps; toks histogram kept), plus the phase
                medians; [FWD-PROF] gpu_ms / gpu idle before / host stages (TP rank 0).
        client  stream chunks (ATOM streams one chunk a request a step): chunks pooled over requests and split into
                steps where arrivals are > --gap-ms apart (notes/tp8dcp8/intvty/steps_from_chunks.py); the step =
                the period between cluster medians. And v1's rate: 1000 x B / (chunks a second).
      Acceptance length: the server's [MTP Stats Interval] lines inside the window, AL = 1 + accepted / (drafted / K).
      With --prof-win > 0, /start_profile at the window's start and /stop_profile --prof-win s later (perturbed steps;
      the result is flagged "profiled").
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request

STEP_RX = re.compile(r"\[STEP-PROF\] t=([\d.]+) step=(\d+) reqs=(\d+) toks=(\d+) (.*)")
FWD_RX = re.compile(r"\[FWD-PROF\] t=([\d.]+) fwd=(\d+) reqs=(\d+) toks=(\d+) (.*)")
KV_RX = re.compile(r"(\w+)=([\d.]+)")
HMS_RX = re.compile(r"\[atom (\d\d):(\d\d):(\d\d)\]")
# vLLM: "INFO 12-11 02:32:41 [metrics.py:120] SpecDecoding metrics: Mean acceptance length: 3.19, ... Accepted: 70
# tokens, Drafted: 128 tokens, ..." (container clock = UTC), every ~10 s.
VLLM_SD_RX = re.compile(r"INFO \d\d-\d\d (\d\d):(\d\d):(\d\d) \[metrics.py:\d+\] SpecDecoding metrics: Mean acceptance "
                        r"length: ([\d.]+).*Accepted: (\d+) tokens, Drafted: (\d+) tokens"
                        r"(?:, Per-position acceptance rate: ([\d., ]+?), Avg)?")
ATOM_DIST_RX = re.compile(r"Accepted tokens distribution: (\{.*\})")
MTP_RX = re.compile(r"\[MTP Stats Interval\] Average toks/fwd: ([\d.]+), Accepted/Total Draft tokens: (\d+)/(\d+)")


def post(ep, path, body=None, timeout=3600):
    r = urllib.request.Request(f"http://{ep}{path}", json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout).read()


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return {"n": 0}
    q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) > 1 else [xs[0]] * 3
    return {"n": len(xs), "p25": round(q[0], 3), "p50": round(q[1], 3), "p75": round(q[2], 3),
            "iqr": round(q[2] - q[0], 3), "mean": round(statistics.fmean(xs), 3), "min": round(xs[0], 3),
            "max": round(xs[-1], 3)}


def load_prompts(path):
    return json.load(open(path))["prompts"]


def endpoint(p, **kw):
    """(path, body) for prompt ``p``: a dict {"messages": [...], "tools": [...]?} goes to /v1/chat/completions (the
    server's chat template, as the scored AgentX client), a string / token-id list to /v1/completions."""
    if isinstance(p, dict):
        body = {"messages": p["messages"], **kw}
        if p.get("tools"):
            body["tools"] = p["tools"]
        return "/v1/chat/completions", body
    return "/v1/completions", {"prompt": p, **kw}


def plen(p):
    return sum(len(json.dumps(m.get("content"))) for m in p["messages"]) if isinstance(p, dict) else len(p)


def pwarm(a):
    P = load_prompts(a.prompts)[: a.n]
    lock = threading.Lock()
    rows = []

    def one(i):
        t0 = time.time()
        d = json.loads(post(a.ep, *endpoint(P[i], model=a.model, max_tokens=1, temperature=0)))
        u = d.get("usage") or {}
        r = {"i": i, "prompt_tokens": u.get("prompt_tokens"), "s": round(time.time() - t0, 2),
             "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("num_cached_tokens"))}
        with lock:
            rows.append(r)
        print(r, flush=True)

    t0 = time.time()
    idx = list(range(len(P)))
    threads = []
    sem = threading.Semaphore(a.conc)

    def run(i):
        with sem:
            one(i)

    for i in idx:
        th = threading.Thread(target=run, args=(i,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    dt = time.time() - t0
    toks = sum(plen(p) for p in P)
    check = {}
    t1 = time.time()
    d = json.loads(post(a.ep, *endpoint(P[0], model=a.model, max_tokens=1, temperature=0)))
    u = d.get("usage") or {}
    check = {"s": round(time.time() - t1, 2), "prompt_tokens": u.get("prompt_tokens"),
             "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("num_cached_tokens"))}
    res = {"phase": "pwarm", "n": len(P), "tokens": toks, "seconds": round(dt, 1), "tok_s": round(toks / dt),
           "recheck_prompt0": check, "rows": sorted(rows, key=lambda r: r["i"])}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"pwarm: {len(P)} prompts, {toks} tokens in {dt:.0f} s ({toks / dt:.0f} tok/s); prompt 0 again: {check}")


def tz_offset(lines):
    """Seconds to add to a log line's [atom HH:MM:SS] (as UTC) to get its UTC time of day, from STEP-PROF lines."""
    for line in lines:
        m, s = HMS_RX.search(line), STEP_RX.search(line)
        if m and s:
            hms = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            off = (float(s.group(1)) % 86400 - hms) % 86400
            off = round(off / 900) * 900 % 86400
            return off
    return 0


def server_side(log, offset, w0, w1, B, K):
    with open(log, "rb") as f:
        f.seek(offset)
        lines = f.read().decode("utf-8", "replace").splitlines()
    steps, fwds, other_reqs = [], [], {}
    for line in lines:
        m = STEP_RX.search(line)
        if m:
            t, step, reqs, toks = float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            if w0 <= t <= w1:
                if reqs == B:  # no request arrives inside the window, so every step at B is a decode step
                    steps.append((t, step, toks, dict((k, float(v)) for k, v in KV_RX.findall(m.group(5)))))
                else:
                    other_reqs[f"{reqs}/{toks}"] = other_reqs.get(f"{reqs}/{toks}", 0) + 1
            continue
        m = FWD_RX.search(line)
        if m:
            t, reqs = float(m.group(1)), int(m.group(3))
            if w0 <= t <= w1 and reqs == B:
                fwds.append(dict((k, float(v)) for k, v in KV_RX.findall(m.group(5))))
    periods = [1e3 * (b[0] - a[0]) for a, b in zip(steps, steps[1:]) if b[1] == a[1] + 1]
    phases = {}
    for key in ("sched_ms", "meta_ms", "fwd_ms", "poll_ms", "post_ms", "step_ms", "gap_ms"):
        v = [s[3][key] for s in steps if key in s[3]]
        if v:
            phases[key] = round(statistics.median(v), 2)
    fwd = {}
    for key in ("gpu_ms", "gpu_idle_before_ms", "host_ms", "prep_ms", "run_ms", "draft_ms", "post_ms"):
        v = [f[key] for f in fwds if key in f]
        if v:
            fwd[key] = stats(v)
    toks = {}
    for s in steps:
        toks[s[2]] = toks.get(s[2], 0) + 1
    # Acceptance: [MTP Stats Interval] lines whose [atom HH:MM:SS] falls in the window (1 s resolution).
    tz = tz_offset(lines)
    acc = drafted = n_mtp = 0
    al_lines = []
    hist = {}  # ATOM: accepted-count histogram (steps)
    pos_w = []  # vLLM: (drafted, per-position rates)
    day0 = w0 - (w0 % 86400)
    for line in lines:
        m = MTP_RX.search(line)
        h = HMS_RX.search(line)
        if not (m and h):
            continue
        tod = (int(h.group(1)) * 3600 + int(h.group(2)) * 60 + int(h.group(3)) + tz) % 86400
        t = day0 + tod
        if t < w0 - 43200:
            t += 86400
        if w0 + 1 <= t <= w1 + 1:
            acc += int(m.group(2))
            drafted += int(m.group(3))
            n_mtp += 1
            al_lines.append(float(m.group(1)))
            dm = ATOM_DIST_RX.search(line)
            if dm and K:
                import ast
                dist = ast.literal_eval(dm.group(1))
                steps = int(m.group(3)) / K
                for kk, v in dist.items():
                    hist[int(kk)] = hist.get(int(kk), 0.0) + steps * float(str(v).strip("%")) / 100
    if not n_mtp:  # vLLM's SpecDecoding lines (UTC time of day), interval ending inside the window
        for line in lines:
            m = VLLM_SD_RX.search(line)
            if not m:
                continue
            t = day0 + int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if t < w0 - 43200:
                t += 86400
            if w0 + 9 <= t <= w1 + 1:  # its 10 s interval lies (mostly) inside the window
                acc += int(m.group(5))
                drafted += int(m.group(6))
                n_mtp += 1
                al_lines.append(float(m.group(4)))
                if m.group(7):
                    pos_w.append((int(m.group(6)), [float(x) for x in m.group(7).split(",")]))
    al = round(1 + acc / (drafted / K), 3) if drafted and K else None
    pos = None  # P(at least i drafts accepted), i = 1..K
    if hist:
        tot = sum(hist.values())
        pos = [round(sum(v for k2, v in hist.items() if k2 >= i) / tot, 4) for i in range(1, K + 1)]
    elif pos_w:
        tot = sum(w for w, _ in pos_w)
        pos = [round(sum(w * r[i] for w, r in pos_w if len(r) > i) / tot, 4) for i in range(K)]
    cond = [round(pos[i] / (pos[i - 1] if i else 1.0), 4) for i in range(len(pos))] if pos else None
    return {"period_ms": stats(periods), "phase_p50_ms": phases, "fwd": fwd, "toks_hist": toks,
            "steps_other_batch": other_reqs, "al": al, "al_lines": n_mtp, "accept_ge_i": pos, "accept_cond_i": cond,
            "accept_hist_steps": {str(k2): round(v, 1) for k2, v in sorted(hist.items())}, "al_line_values": al_lines,
            "tz_offset_s": tz, "lines_parsed": len(lines)}


def client_side(ts, w0, w1, B, gap_ms):
    ev = sorted(t for r in ts for t in r[1:] if w0 <= t <= w1)
    per_req = [sum(1 for t in r[1:] if w0 <= t <= w1) for r in ts]
    out = {"chunks": len(ev), "chunks_per_req_min": min(per_req) if per_req else 0,
           "rate_step_ms": round(1e3 * B * (w1 - w0) / len(ev), 3) if ev else None}
    if not ev:
        return out
    clusters, cur = [], [ev[0]]
    for t in ev[1:]:
        if t - cur[-1] > gap_ms / 1e3:
            clusters.append(cur)
            cur = [t]
        else:
            cur.append(t)
    clusters.append(cur)
    clusters = clusters[1:-1]  # partial at both window edges
    meds = [statistics.median(c) for c in clusters]
    periods = [1e3 * (b - a) for a, b in zip(meds, meds[1:])]
    sizes = [len(c) for c in clusters]
    spans = [1e3 * (c[-1] - c[0]) for c in clusters]
    out.update(period_ms=stats(periods), cluster_size=stats(sizes), cluster_span_ms=stats(spans),
               clusters_not_B=sum(1 for s in sizes if s != B))
    return out


def decode(a):
    P = load_prompts(a.prompts)[a.prompt_offset:]
    B = a.b
    if B > len(P):
        sys.exit(f"decode_bench.py: B={B} > {len(P)} prompts")
    stop = threading.Event()
    ts = [[] for _ in range(B)]
    t_sent = [0.0] * B
    ended = [None] * B
    err = [None] * B
    lock = threading.Lock()
    n_first = [0]
    all_first = threading.Event()

    def stream(i):
        path, body = endpoint(P[i], model=a.model, max_tokens=a.max_tokens, ignore_eos=True, stream=True)
        if a.temp != "none":
            body["temperature"] = float(a.temp)
        req = urllib.request.Request(f"http://{a.ep}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t_sent[i] = time.time()
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as f:
                for line in f:
                    if not line.startswith(b"data:"):
                        continue
                    if b"[DONE]" in line:
                        break
                    ts[i].append(time.time())
                    if len(ts[i]) == 1:
                        with lock:
                            n_first[0] += 1
                            if n_first[0] == B:
                                all_first.set()
                    if stop.is_set():
                        break
        except Exception as e:  # noqa: BLE001 -- recorded, the run is flagged
            err[i] = repr(e)[:200]
        ended[i] = time.time()
        if not ts[i]:
            with lock:
                n_first[0] += 1
                if n_first[0] == B:
                    all_first.set()

    log_off = os.path.getsize(a.log) if a.log and os.path.exists(a.log) else 0
    threads = [threading.Thread(target=stream, args=(i,), daemon=True) for i in range(B)]
    t_start = time.time()
    for th in threads:
        th.start()
    if not all_first.wait(a.ttft_timeout):
        stop.set()
        sys.exit(f"decode_bench.py: B={B}: not every request got a first token in {a.ttft_timeout} s")
    t_all = time.time()
    w0 = t_all + a.settle
    prof = {}
    time.sleep(max(0.0, w0 - time.time()))
    if a.prof_win > 0:
        prof["start"] = post(a.ep, "/start_profile").decode()[:200]
        time.sleep(a.prof_win)
        prof["stop_requested_at"] = round(time.time(), 3)
        w1 = time.time()
        prof["stop"] = post(a.ep, "/stop_profile", timeout=1800).decode()[:300]
    else:
        w1 = w0 + a.win
        time.sleep(max(0.0, w1 - time.time()))
    stop.set()
    for th in threads:
        th.join(60)
    time.sleep(a.flush)

    flags = []
    if any(err):
        flags.append("request errors")
    if any(e is not None and e < w1 for e in ended):
        flags.append("a request ended inside the window")
    if prof:
        flags.append("profiled")
    cl = client_side(ts, w0, w1, B, a.gap_ms)
    if cl.get("chunks_per_req_min", 0) == 0:
        flags.append("a request streamed nothing in the window")
    sv = server_side(a.log, log_off, w0, w1, B, a.k) if a.log and os.path.exists(a.log) else {}
    if a.log and not sv.get("period_ms", {}).get("n"):
        flags.append("no [STEP-PROF] decode steps at this B (ATOM_STEP_PROFILE off?)")
    if sv.get("steps_other_batch"):
        flags.append(f"engine steps at another batch/toks in the window: {sv['steps_other_batch']}")
    ttft = [round(r[0] - s, 2) if r else None for r, s in zip(ts, t_sent)]
    res = {"phase": "decode", "B": B, "k": a.k, "settle_s": a.settle, "win_s": round(w1 - w0, 3),
           "window": [round(w0, 3), round(w1, 3)], "all_first_s": round(t_all - t_start, 2), "temperature": a.temp,
           "max_tokens": a.max_tokens, "prompts": a.prompts, "server": sv, "client": cl, "ttft_s": ttft,
           "errors": [e for e in err if e], "profile": prof, "flags": flags,
           "start": time.strftime("%FT%TZ", time.gmtime(t_start))}
    json.dump(res, open(a.out, "w"), indent=1)
    s, c = sv.get("period_ms", {}), cl.get("period_ms", {})
    print(f"B={B}: server step p50 {s.get('p50')} ms (IQR {s.get('iqr')}, n {s.get('n')}), gpu p50 "
          f"{sv.get('fwd', {}).get('gpu_ms', {}).get('p50')} ms; client cluster p50 {c.get('p50')} ms (IQR {c.get('iqr')}, "
          f"n {c.get('n')}), rate {cl.get('rate_step_ms')} ms; AL {sv.get('al')} ({sv.get('al_lines')} lines) cond {sv.get('accept_cond_i')}; "
          f"ttft max {max(t for t in ttft if t is not None) if any(t is not None for t in ttft) else None} s; flags {flags}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("pwarm", "decode"):
        q = sub.add_parser(name)
        q.add_argument("--ep", required=True)
        q.add_argument("--model", required=True)
        q.add_argument("--prompts", required=True)
        q.add_argument("--out", required=True)
    w = sub.choices["pwarm"]
    w.add_argument("--n", type=int, required=True)
    w.add_argument("--conc", type=int, default=4)
    d = sub.choices["decode"]
    d.add_argument("--b", type=int, required=True)
    d.add_argument("--log", required=True, help="the server's log on this host ('' for client-side only)")
    d.add_argument("--k", type=int, required=True, help="num-speculative-tokens")
    d.add_argument("--settle", type=float, default=2.0)
    d.add_argument("--win", type=float, default=12.0)
    d.add_argument("--max-tokens", type=int, default=8192)
    d.add_argument("--temp", default="none")
    d.add_argument("--gap-ms", type=float, default=6.0)
    d.add_argument("--prof-win", type=float, default=0.0)
    d.add_argument("--prompt-offset", type=int, default=0,
                   help="request i takes prompt offset + i (prompts past the warmed ones prefill cold)")
    d.add_argument("--flush", type=float, default=2.0, help="seconds for the server log to catch up after the window")
    d.add_argument("--ttft-timeout", type=float, default=900.0)
    d.add_argument("--timeout", type=float, default=900.0, help="per-read socket timeout")
    a = p.parse_args()
    pwarm(a) if a.cmd == "pwarm" else decode(a)


if __name__ == "__main__":
    main()
