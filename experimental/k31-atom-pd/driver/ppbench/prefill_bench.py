"""prefill_bench.py <host:port> <out.json> <n> <ctx_tokens> <conc>: prefill throughput of a server: n distinct random
prompts of ~ctx_tokens tokens each (token ids, no shared prefix), max_tokens 1, `conc` in flight. Reports prompt tok/s."""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
ep, out, n, ctx, conc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = random.Random(0)
def one(i):
    ids = [rng.randrange(1000, 150000) for _ in range(ctx)]
    body = {"model": "moonshotai/Kimi-K3.1-Pro", "prompt": ids, "max_tokens": 1, "temperature": 0}
    t0 = time.time()
    r = urllib.request.Request(f"http://{ep}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    u = json.load(urllib.request.urlopen(r, timeout=3600))["usage"]
    return u["prompt_tokens"], time.time() - t0
one_warm = one(-1)
t0 = time.time()
with ThreadPoolExecutor(conc) as ex: res = list(ex.map(one, range(n)))
dt = time.time() - t0
tok = sum(p for p, _ in res)
o = {"n": n, "ctx": ctx, "conc": conc, "seconds": round(dt, 1), "prompt_tokens": tok, "prompt_tok_s": round(tok / dt),
     "req_latency_p50": sorted(l for _, l in res)[n // 2]}
json.dump(o, open(out, "w"), indent=1); print(o)
