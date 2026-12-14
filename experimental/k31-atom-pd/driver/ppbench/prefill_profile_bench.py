"""prefill_profile_bench.py <host:port> <out_dir> <phase>: AgentX-like long-prompt prefill load for a standalone
prefill server (max_tokens 1, token-id prompts, stdlib only). Phases:
  warm     two fresh prompts (20K, 9K tokens): JIT / first-use warm-up.
  profile  /start_profile, one fresh PROF_CTX-token prompt (default 136K: 17 x 8K chunks, done=0..128K), /stop_profile;
           then, if PROF_REUSE=1, a second capture: the same prompt's first 128K tokens + 16K new (prefix hit, 2 chunks
           at done=128K/136K).
  load     sessions with prefix reuse: each session starts with a fresh 60-120K prompt and grows by 4-16K new tokens
           per turn up to ~200K; LOAD_CONC sessions in flight for LOAD_S seconds. Reports computed (new) prompt tok/s
           assuming the previous turn's tokens are reused, plus the server-reported cached tokens when present.
  decode   DEC_B streamed requests decoding together; the decode step = 1000 x B / stream chunks a second.
           DEC_PROMPTS=<json> (driver/ppbench/agentx_prompts.py): request i takes prompt i (AgentX coding corpus), else
           fresh random ids; DEC_TEMP=none sends no temperature (AgentX's default sampling), else the value (default 0);
           DEC_PROF=0: no profiler window, the chunk rate over DEC_WIN s from 1 s after every request's first token.
  pwarm    DEC_PROMPTS' first DEC_N prompts, max_tokens 1, DEC_CONC at a time: their prefixes cached before the decode
           runs, so a run's requests all start decoding within a few seconds.
Results: <out_dir>/<phase>.json."""
import json, os, random, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

ep, out_dir, phase = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)


def post(path, body=None, timeout=3600):
    r = urllib.request.Request(f"http://{ep}{path}", json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout).read()


def complete(ids):
    t0 = time.time()
    body = {"model": "moonshotai/Kimi-K3.1-Pro", "prompt": ids, "max_tokens": 1, "temperature": 0}
    d = json.loads(post("/v1/completions", body))
    u = d.get("usage", {})
    return {"prompt_tokens": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens",
            u.get("num_cached_tokens")), "s": round(time.time() - t0, 3)}


def fresh(rng, n):
    return [rng.randrange(1000, 150000) for _ in range(n)]


res = {"phase": phase, "start": time.strftime("%FT%TZ", time.gmtime())}
if phase == "warm":
    rng = random.Random(1)
    res["r"] = [complete(fresh(rng, 20000)), complete(fresh(rng, 9000))]
elif phase == "profile":
    rng = random.Random(2)
    ctx = int(os.environ.get("PROF_CTX", "136000"))
    p = fresh(rng, ctx)
    t = time.time(); res["start_profile"] = post("/start_profile").decode()[:200]; res["start_s"] = round(time.time() - t, 2)
    res["req"] = complete(p)
    t = time.time(); res["stop_profile"] = post("/stop_profile", timeout=1800).decode()[:300]; res["stop_s"] = round(time.time() - t, 2)
    if os.environ.get("PROF_REUSE", "1") == "1":
        q = p[:131072] + fresh(rng, 16000)
        time.sleep(5)
        res["start_profile2"] = post("/start_profile").decode()[:200]
        res["req2"] = complete(q)
        res["stop_profile2"] = post("/stop_profile", timeout=1800).decode()[:300]
elif phase == "load":
    conc, dur = int(os.environ.get("LOAD_CONC", "4")), float(os.environ.get("LOAD_S", "420"))
    lock = threading.Lock(); log = []; t_end = time.time() + dur

    def session(i):
        rng = random.Random(100 + i)
        while time.time() < t_end:
            ids = fresh(rng, rng.randrange(60000, 120000)); new = len(ids)
            while time.time() < t_end:
                r = complete(ids); r.update(sess=i, new=new, t=round(time.time(), 2))
                with lock: log.append(r)
                if len(ids) > 200000: break
                add = rng.randrange(4000, 16000); ids = ids + fresh(rng, add); new = add

    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex: list(ex.map(session, range(conc)))
    dt = time.time() - t0
    res.update(conc=conc, seconds=round(dt, 1), requests=len(log), new_tokens=sum(r["new"] for r in log),
               prompt_tokens=sum(r["prompt_tokens"] or 0 for r in log),
               mean_prompt=round(sum(r["prompt_tokens"] or 0 for r in log) / max(1, len(log))), log=log)
    res["new_tok_s"] = round(res["new_tokens"] / dt)
elif phase == "long":
    # one fresh LONG_CTX prompt; profile a window of PROF_WIN s starting PROF_DELAY s after submission
    rng = random.Random(3); ctx = int(os.environ.get("LONG_CTX", "524288"))
    p = fresh(rng, ctx); box = {}
    th = threading.Thread(target=lambda: box.update(r=complete(p))); th.start()
    time.sleep(float(os.environ.get("PROF_DELAY", "20")))
    res["start_profile"] = post("/start_profile").decode()[:120]; time.sleep(float(os.environ.get("PROF_WIN", "5")))
    res["stop_profile"] = post("/stop_profile", timeout=1800).decode()[:200]; th.join(); res["req"] = box.get("r")
elif phase == "p1":
    # many short prompts (P1_CTX tokens) P1_CONC in flight: every step holds finishing requests; profile PROF_WIN s mid-run
    rng = random.Random(4); n, ctx, conc = int(os.environ.get("P1_N", "200")), int(os.environ.get("P1_CTX", "2048")), int(os.environ.get("P1_CONC", "4"))
    prompts = [fresh(rng, ctx) for _ in range(n)]; box = {}
    def prof():
        time.sleep(float(os.environ.get("PROF_DELAY", "8")))
        box["start"] = post("/start_profile").decode()[:120]; time.sleep(float(os.environ.get("PROF_WIN", "6")))
        box["stop"] = post("/stop_profile", timeout=1800).decode()[:200]
    th = threading.Thread(target=prof); th.start(); t0 = time.time()
    with ThreadPoolExecutor(conc) as ex: rs = list(ex.map(complete, prompts))
    dt = time.time() - t0; th.join()
    res.update(n=n, ctx=ctx, conc=conc, seconds=round(dt, 1), prompt_tok_s=round(n * ctx / dt), req_s=round(n / dt, 2),
               lat_p50=sorted(r["s"] for r in rs)[n // 2], prof=box)
elif phase == "pwarm":
    P = json.load(open(os.environ["DEC_PROMPTS"]))["prompts"]
    n, conc = int(os.environ.get("DEC_N", len(P))), int(os.environ.get("DEC_CONC", "4"))
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex: rs = list(ex.map(complete, P[:n]))
    res.update(n=n, seconds=round(time.time() - t0, 1), r=rs)
elif phase == "decode":
    # DEC_B requests of DEC_CTX fresh tokens, DEC_MAX output tokens each (ignore_eos), streamed; once every request has
    # its first token, profile PROF_WIN s of pure decode steps; report per-request ITL from the stream.
    rng = random.Random(5); B, ctx, mx = int(os.environ.get("DEC_B", "4")), int(os.environ.get("DEC_CTX", "100000")), int(os.environ.get("DEC_MAX", "3000"))
    P = json.load(open(os.environ["DEC_PROMPTS"]))["prompts"] if os.environ.get("DEC_PROMPTS") else None
    temp = os.environ.get("DEC_TEMP", "0"); prof = os.environ.get("DEC_PROF", "1") == "1"
    first = threading.Barrier(B + 1); out = [None] * B
    def stream(i):
        body = {"model": "moonshotai/Kimi-K3.1-Pro", "prompt": P[i % len(P)] if P else fresh(random.Random(1000 + i), ctx),
                "max_tokens": mx, "ignore_eos": True, "stream": True}
        if temp != "none": body["temperature"] = float(temp)
        r = urllib.request.Request(f"http://{ep}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time(); ts = []; told = False
        with urllib.request.urlopen(r, timeout=7200) as f:
            for line in f:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    ts.append(time.time())
                    if not told: told = True; first.wait()
        if not told: first.wait()
        out[i] = {"ttft": round(ts[0] - t0, 2) if ts else None, "chunks": len(ts), "dur": round(ts[-1] - ts[0], 2) if ts else None, "ts": ts}
    ths = [threading.Thread(target=stream, args=(i,)) for i in range(B)]; [t.start() for t in ths]
    first.wait(); t_all = time.time()
    if prof:
        time.sleep(float(os.environ.get("PROF_DELAY", "3")))
        res["start_profile"] = post("/start_profile").decode()[:120]; tp0 = time.time(); time.sleep(float(os.environ.get("PROF_WIN", "2")))
        res["stop_profile"] = post("/stop_profile", timeout=1800).decode()[:200]; tp1 = time.time()
    else:
        tp0 = t_all + 1 + float(os.environ.get("DEC_WIN", "10")); tp1 = tp0
    [t.join() for t in ths]
    # stream chunk rate while all B were decoding (before the first finisher), excluding the profiler window
    t_end = min(o["ts"][-1] for o in out if o and o["ts"])
    def rate(a, b): return sum(sum(1 for x in o["ts"] if a <= x < b) for o in out if o) / max(1e-9, b - a)
    a0 = t_all if prof else t_all + 1
    pre = rate(a0, min(tp0, t_end))
    res.update(B=B, ctx=ctx, max_tokens=mx, prompts=os.environ.get("DEC_PROMPTS", "random"), temperature=temp,
               all_first_at=round(t_all, 2), first_finish_at=round(t_end, 2), prof_window=[round(tp0, 2), round(tp1, 2)],
               chunks_per_s_pre_prof=round(pre, 1), step_ms=round(1000 * B / max(1e-9, pre), 2),
               chunks_per_s_post_prof=round(rate(tp1 + 2, t_end), 1),
               reqs=[{k: v for k, v in o.items() if k != "ts"} for o in out if o])
res["end"] = time.strftime("%FT%TZ", time.gmtime())
json.dump(res, open(f"{out_dir}/{phase}.json", "w"), indent=1)
print({k: v for k, v in res.items() if k != "log"})
