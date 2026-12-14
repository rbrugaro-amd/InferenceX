"""longmix_bench.py <host:port> <out.json>: decode step time of a batch that holds one very long request.

Env: MIX_B (default 16) requests in the batch; MIX_SHORT (default 131072) tokens of context for the short ones;
MIX_LONG (default 0 = none, else e.g. 752000) tokens for request 0; MIX_SHORT_MAX (3000) / MIX_LONG_MAX (40000) output
tokens (ignore_eos, temperature 0, streamed); MIX_SEED (0) shifts the prompts; MIX_CORPUS (optional) builds them from a tokenized corpus;
MIX_PROF=1 takes a PROF_WIN-second torch-profiler window 3 s after every request streams (its step time is then not clean).

With MIX_LONG > 0 the long request goes first and the short ones start once it streams, so it is decoding before the
short ones finish their prefill and is still decoding when the window closes. The window: from 2 s after every request
has streamed a chunk to 1 s before the first short request finishes. Each streamed chunk is one decode step of one
request, so step_ms = 1000 * B / (chunks a second over the window), as prefill_profile_bench.py's decode phase reports.
The long request's own ms a step over the same window is reported too. The process exits without waiting for the long
request; closing its stream aborts it on the server.
"""
import json, os, random, sys, threading, time, urllib.request

ep, out = sys.argv[1], sys.argv[2]
B = int(os.environ.get("MIX_B", "16"))
SHORT = int(os.environ.get("MIX_SHORT", "131072"))
LONG = int(os.environ.get("MIX_LONG", "0"))
SMAX = int(os.environ.get("MIX_SHORT_MAX", "3000"))
LMAX = int(os.environ.get("MIX_LONG_MAX", "40000"))
SEED = int(os.environ.get("MIX_SEED", "0"))


CORPUS = json.load(open(os.environ["MIX_CORPUS"])) if os.environ.get("MIX_CORPUS") else None


def prompt(seed, n):
    """Random token ids, or with MIX_CORPUS (tokenize_corpus.py output) the AgentX weka loader's construction: 64-token
    slices of the corpus at random starts (wrapping), so the long prompt is natural text as in the P/D run."""
    rng = random.Random(seed)
    if CORPUS is None:
        return [rng.randrange(1000, 150000) for _ in range(n)]
    out = []
    while len(out) < n:
        s = rng.randrange(len(CORPUS))
        blk = CORPUS[s:s + 64]
        out += blk + CORPUS[: 64 - len(blk)]
    return out[:n]


res = {"corpus": os.environ.get("MIX_CORPUS"), "B": B, "short": SHORT, "long": LONG, "short_max": SMAX, "long_max": LMAX, "start": time.strftime("%FT%TZ", time.gmtime())}
st = [{"ctx": LONG if (LONG and i == 0) else SHORT, "ts": [], "done": False, "t0": None} for i in range(B)]
first = [threading.Event() for _ in range(B)]


def stream(i, mx):
    s = st[i]
    body = {"model": "moonshotai/Kimi-K3.1-Pro", "prompt": prompt(SEED * 1000 + 7000 + i + (500 if s["ctx"] == LONG else 0), s["ctx"]),
            "max_tokens": mx, "temperature": 0, "ignore_eos": True, "stream": True}
    r = urllib.request.Request(f"http://{ep}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    s["t0"] = time.time()
    try:
        with urllib.request.urlopen(r, timeout=7200) as f:
            for line in f:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    s["ts"].append(time.time()); first[i].set()
    except Exception as e:  # noqa: BLE001
        res.setdefault("errors", []).append(f"req {i}: {e!r}")
    s["done"] = True
    first[i].set()


ths = []
s0 = 0
if LONG > 0:
    t = threading.Thread(target=stream, args=(0, LMAX), daemon=True); t.start(); s0 = 1
    first[0].wait()
    res["long_ttft"] = round(st[0]["ts"][0] - st[0]["t0"], 2) if st[0]["ts"] else None
for i in range(s0, B):
    t = threading.Thread(target=stream, args=(i, SMAX), daemon=True); t.start(); ths.append(t)
for e in first:
    e.wait()
t_all = time.time()
if os.environ.get("MIX_PROF") == "1":  # a torch-profiler window (server needs ATOM_TORCH_PROFILER_DIR); slows its steps
    def post(path):
        r = urllib.request.Request(f"http://{ep}{path}", b"{}", {"Content-Type": "application/json"})
        return urllib.request.urlopen(r, timeout=1800).read().decode()[:200]
    time.sleep(3)
    res["start_profile"] = post("/start_profile"); res["prof_t0"] = time.time()
    time.sleep(float(os.environ.get("PROF_WIN", "2")))
    res["stop_profile"] = post("/stop_profile"); res["prof_t1"] = time.time()
[t.join() for t in ths]
t_end = min(s["ts"][-1] for s in st[s0:] if s["ts"])


def rate(sel, a, b):
    return sum(sum(1 for x in list(s["ts"]) if a <= x < b) for s in sel) / max(1e-9, b - a)


a, b = t_all + 2.0, t_end - 1.0
cps = rate(st, a, b)
res.update(window_s=round(b - a, 2), chunks_per_s=round(cps, 1), step_ms=round(1000.0 * B / cps, 2) if cps else None)
if LONG > 0:
    lr = rate(st[:1], a, b)
    res.update(long_step_ms=round(1000.0 / lr, 2) if lr else None, long_done_early=st[0]["done"] and st[0]["ts"][-1] < b)
res["reqs"] = [{"ctx": s["ctx"], "ttft": round(s["ts"][0] - s["t0"], 2) if s["ts"] else None, "chunks": len(s["ts"])} for s in st]
res["end"] = time.strftime("%FT%TZ", time.gmtime())
json.dump(res, open(out, "w"), indent=1)
print({k: v for k, v in res.items() if k != "reqs"}, flush=True)
os._exit(0)
