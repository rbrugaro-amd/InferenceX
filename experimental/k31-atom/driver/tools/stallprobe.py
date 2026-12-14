# stallprobe.py HOST:PORT LOG OUT: health-gate probe straight at one prefill (:8010) + stall detector on its log.
# Steps (bounds): 4 x ~95-token (30 s each), one ~2-chunk prompt (30 s), 2 rounds of 16 x ~8k tokens (round 2 < 60 s; round 1 < 180 s).
# Stall = a bound exceeded, or the log shows "Timeout occurred for rank" / "Abandoned .* offload save" / 12 consecutive stat lines
# with Running>0 and prompt throughput 0.0. max_tokens=1 (prefill + LMCache save path only).
import json, re, sys, time, random, urllib.request, concurrent.futures as cf
ep, log, out = sys.argv[1], sys.argv[2], sys.argv[3]
res = {'steps': [], 'stall': None}
def req(prompt, timeout):
    body = json.dumps({"model": __import__("os").environ["SERVED_MODEL_NAME"], "prompt": prompt, "max_tokens": 1, "temperature": 0}).encode()
    t = time.time()
    try:
        json.load(urllib.request.urlopen(urllib.request.Request(f"http://{ep}/v1/completions", body, {"Content-Type": "application/json"}), timeout=timeout)); return time.time() - t, None
    except Exception as e:
        return time.time() - t, str(e)[:120]
def logcheck():
    txt = open(log, errors='ignore').read()
    if re.search(r'Timeout occurred for rank', txt): return 'LMCache Timeout occurred for rank'
    if re.search(r'Abandoned .* offload save', txt): return 'Abandoned offload save'
    st = re.findall(r'Avg prompt throughput: ([\d.]+) tokens/s.*?Running: (\d+) reqs', txt)[-12:]
    if len(st) == 12 and all(float(a) == 0.0 and int(b) > 0 for a, b in st): return 'Running>0 at 0 prompt tok/s for 12 stat lines'
    return None
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon".split()
def text(n, seed): r = random.Random(seed); return " ".join(r.choice(words) for _ in range(n))
SC = float(__import__("os").environ.get("STALLPROBE_SCALE", "1"))
plan = [('short', [text(90, i)], 30) for i in range(4)] + [('2chunk', [text(1500, 99)], 30)] + \
       [('r1_16x8k', [text(8000, 1000 + i) for i in range(16)], 180), ('r2_16x8k', [text(8000, 2000 + i) for i in range(16)], 60)]
for name, prompts, bound in [(a, b, c * SC) for a, b, c in plan]:
    t0 = time.time()
    with cf.ThreadPoolExecutor(16) as ex: rs = list(ex.map(lambda p: req(p, bound + 30), prompts))
    dt = time.time() - t0; errs = [e for _, e in rs if e]
    res['steps'].append({'step': name, 'wall_s': round(dt, 1), 'bound_s': bound, 'errors': errs[:3]})
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {name}: {dt:.1f}s (bound {bound}) errors={len(errs)}", flush=True)
    s = logcheck()
    if dt > bound or errs or s:
        res['stall'] = s or f'{name} exceeded {bound}s' if dt > bound else (s or f'{name} errors'); break
if not res['stall']:
    time.sleep(30); res['stall'] = logcheck()
print('RESULT', 'STALL: ' + res['stall'] if res['stall'] else 'PASS', flush=True)
json.dump(res, open(out, 'w'), indent=1)
