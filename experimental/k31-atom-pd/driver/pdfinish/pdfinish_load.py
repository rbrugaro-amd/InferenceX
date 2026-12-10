"""pdfinish_load.py <router host:port> <out_dir> <phase>: P/D load that makes many prefill requests finish per step
(stdlib only; run from the prefill host against the atomesh router, so every request takes the Mooncake hand-off).

Prompts are fresh random-number texts (no prefix reuse unless the phase says so; the atomesh router takes text prompts
only) sized to a target token count with a tokens-per-number ratio calibrated from the server's usage, sent to
/v1/completions with max_tokens=MAX_TOKENS (default 8), temperature 0. Phases:
  warm    4 requests of 2K, then 2 of 9K: first-use JIT and the RDMA endpoints.
  short   SHORT_LEN (2048) tokens, SHORT_CONC (8) in flight, for SHORT_S (240) s: ~4 finishing requests per 8K step.
  mid     MID_LEN (6144) tokens, MID_CONC (4) in flight, for MID_S (240) s: ~1.3 finishing requests per step.
  probe   torch-profiled single/three-request final and middle chunks at ~180K context (see the phase).
  long    sessions with prefix reuse: a fresh 60-120K prompt, then +4-16K per turn up to ~200K; LONG_CONC (4) sessions
          for LONG_S (300) s. Mostly middle chunks with a final chunk every few steps (the AgentX-like mix).
Results: <out_dir>/<phase>.json (per-request latency, prompt/cached tokens, start/end wall times)."""
import json, os, random, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ep, out_dir, phase = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
MODEL = os.environ.get("SERVED_MODEL_NAME", "moonshotai/Kimi-K3.1-Pro")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8"))


# Tokens per random 5-digit number (with its space); refined from every response's usage.
_ratio = {"tok_per_num": 3.0}


def complete(ids, session=None):
    t0 = time.time()
    body = {"model": MODEL, "prompt": " ".join(map(str, ids)), "max_tokens": MAX_TOKENS, "temperature": 0}
    hdr = {"Content-Type": "application/json"}
    if session is not None:
        hdr["X-Session-ID"] = session
    r = urllib.request.Request(f"http://{ep}/v1/completions", json.dumps(body).encode(), hdr)
    try:
        d = json.loads(urllib.request.urlopen(r, timeout=1800).read())
    except Exception as e:  # keep the load going; count it
        return {"err": repr(e)[:200], "t0": round(t0, 3), "s": round(time.time() - t0, 3), "n": len(ids)}
    u = d.get("usage", {}) or {}
    if u.get("prompt_tokens") and len(ids) >= 1000:
        _ratio["tok_per_num"] = 0.8 * _ratio["tok_per_num"] + 0.2 * u["prompt_tokens"] / len(ids)
    return {"n": len(ids), "prompt_tokens": u.get("prompt_tokens"),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("num_cached_tokens")),
            "out": u.get("completion_tokens"), "t0": round(t0, 3), "s": round(time.time() - t0, 3)}


def fresh(rng, n):
    """About `n` prompt tokens of random 5-digit numbers."""
    return [rng.randrange(10000, 100000) for _ in range(max(1, round(n / _ratio["tok_per_num"])))]


def closed_loop(n_tokens, conc, dur, seed):
    log, lock, t_end = [], threading.Lock(), time.time() + dur

    def worker(i):
        rng = random.Random(seed * 1000 + i)
        while time.time() < t_end:
            r = complete(fresh(rng, n_tokens))
            with lock:
                log.append(r)

    with ThreadPoolExecutor(conc) as ex:
        list(ex.map(worker, range(conc)))
    return log


res = {"phase": phase, "start": time.time(), "max_tokens": MAX_TOKENS}
if phase == "warm":
    rng = random.Random(7)
    with ThreadPoolExecutor(4) as ex:
        res["r"] = list(ex.map(lambda _: complete(fresh(rng, 2048)), range(4)))
    res["r"] += [complete(fresh(rng, 9000)), complete(fresh(rng, 9000))]
elif phase == "short":
    res["r"] = closed_loop(int(os.environ.get("SHORT_LEN", "2048")), int(os.environ.get("SHORT_CONC", "8")),
                           float(os.environ.get("SHORT_S", "240")), 11)
elif phase == "mid":
    res["r"] = closed_loop(int(os.environ.get("MID_LEN", "6144")), int(os.environ.get("MID_CONC", "4")),
                           float(os.environ.get("MID_S", "240")), 13)
elif phase == "long":
    conc, dur = int(os.environ.get("LONG_CONC", "4")), float(os.environ.get("LONG_S", "300"))
    log, lock, t_end = [], threading.Lock(), time.time() + dur

    def session(i):
        rng = random.Random(100 + i)
        k = 0
        while time.time() < t_end:
            ids = fresh(rng, rng.randrange(60000, 120000)); k += 1
            while time.time() < t_end and len(ids) < 200000:
                r = complete(ids, session=f"pdf-{i}-{k}"); r["session"] = i
                with lock:
                    log.append(r)
                ids = ids + fresh(rng, rng.randrange(4000, 16000))

    with ThreadPoolExecutor(conc) as ex:
        list(ex.map(session, range(conc)))
    res["r"] = log
elif phase == "probe":
    # Isolates per-request context cost from "final chunk" cost at long context, with the torch profiler on the
    # prefill (PROFILE_EP=<prefill host:port>, server started with ATOM_TORCH_PROFILER_DIR). Three sessions get a
    # PROBE_CTX-token (default 180K) prefix each, then, one case at a time, profiled:
    #   one_final   session 0 + 2.5K new         (1 request, final chunk, 2.5K tokens at ~180K)
    #   three_final sessions 0-2 + 2.5K new each  (3 requests in one step, all final, 7.5K tokens at ~180K)
    #   one_mid     session 1 + 10K new          (8K middle chunk then a 2K final chunk at ~180K)
    #   one_8k_final session 2 + 8K new          (1 request, final chunk, 8K tokens at ~180K)
    prof_ep = os.environ.get("PROFILE_EP")
    ctx = int(os.environ.get("PROBE_CTX", "180000"))
    rngs = [random.Random(500 + i) for i in range(3)]
    sess = [fresh(rngs[i], ctx) for i in range(3)]
    res["r"] = [complete(sess[i], session=f"probe-{i}") for i in range(3)]
    res["cases"] = {}

    def prof(path):
        if prof_ep:
            r = urllib.request.Request(f"http://{prof_ep}{path}", b"{}", {"Content-Type": "application/json"})
            return urllib.request.urlopen(r, timeout=1800).read().decode()[:200]

    def case(name, items):
        time.sleep(2)
        t = time.time()
        res["cases"][name] = {"start_profile": prof("/start_profile"), "t0": t}
        with ThreadPoolExecutor(len(items)) as ex:
            out = list(ex.map(lambda it: complete(it[1], session=f"probe-{it[0]}"), items))
        res["cases"][name].update({"r": out, "t1": time.time(), "stop_profile": prof("/stop_profile")})
        res["r"] += out

    for name, plan in (("one_final", [(0, 2500)]), ("three_final", [(0, 2500), (1, 2500), (2, 2500)]),
                       ("one_mid", [(1, 10000)]), ("one_8k_final", [(2, 8000)])):
        items = []
        for i, n in plan:
            sess[i] = sess[i] + fresh(rngs[i], n)
            items.append((i, sess[i]))
        case(name, items)
else:
    sys.exit(f"unknown phase {phase}")
res["end"] = time.time()
ok = [r for r in res["r"] if "err" not in r]
res["n_ok"], res["n_err"] = len(ok), len(res["r"]) - len(ok)
if ok:
    lat = sorted(r["s"] for r in ok)
    res["lat_p50"], res["lat_mean"] = lat[len(lat) // 2], round(sum(lat) / len(lat), 3)
    new = sum((r.get("prompt_tokens") or r["n"]) - (r.get("cached") or 0) for r in ok)
    res["computed_tok_s"] = round(new / max(1e-9, res["end"] - res["start"]), 1)
json.dump(res, open(f"{out_dir}/{phase}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "r"}))
