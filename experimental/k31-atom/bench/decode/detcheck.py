#!/usr/bin/env python3
"""detcheck.py <ep> <model> <out.json>: T=0 repeatability, (a) on the idle server and (b) inside a batch of 8 other
streaming requests, 5 identical requests each, for a 38-token essay (/v1/completions text) and a ~100K AgentX-like
token-id prompt; 32 tokens each (logprobs off). Reports distinct outputs and the first diverging char. Stdlib only."""
import json, sys, threading, time, urllib.request
ep, model, out = sys.argv[1:4]
ESS = json.load(open("/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/dprof/essay_prompts.json"))["prompts"]
AX = json.load(open("/shared_nfs/rbrugaro/infx_k31_atom/runs/k2bw/agentx_prompts.json"))["prompts"]
def post(body, timeout=1800):
    r = urllib.request.Request(f"http://{ep}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())
def gen(p):
    return post({"model": model, "prompt": p, "max_tokens": 32, "temperature": 0})["choices"][0]["text"]
def div(outs):
    a = outs[0]; d = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) for b in outs[1:]]
    return min(d) if d else None
stop = threading.Event()
def bg(i):
    while not stop.is_set():
        try:
            post({"model": model, "prompt": ESS[8 + i], "max_tokens": 400, "temperature": 1.0, "ignore_eos": True}, timeout=600)
        except Exception:
            time.sleep(1)
res = {}
# The equivalence agent's short chat smoke: first token at T=0, x20, idle (ATOM gave '<|close|>' 16/40 in P/D).
import collections
def chat_first(n=4):
    r = urllib.request.Request(f"http://{ep}/v1/chat/completions", data=json.dumps({"model": model, "messages": [
        {"role": "user", "content": "What is 17*23? Answer with just the number."}], "max_tokens": n, "temperature": 0,
        "skip_special_tokens": False}).encode(), headers={"Content-Type": "application/json"})
    m = json.loads(urllib.request.urlopen(r, timeout=300).read())["choices"][0].get("message") or {}
    return (m.get("reasoning_content") or "") + "‖" + (m.get("content") or "")
firsts = []
for _ in range(20):
    try: firsts.append(chat_first())
    except Exception as e: firsts.append("ERR " + repr(e)[:60])
res["idle/chat17x23_first4_x20"] = {"counts": collections.Counter(firsts).most_common()}
print("idle/chat17x23_first4_x20:", collections.Counter(firsts).most_common(), flush=True)
for mode in ("idle", "loaded"):
    th = []
    if mode == "loaded":
        th = [threading.Thread(target=bg, args=(i,), daemon=True) for i in range(8)]
        [t.start() for t in th]; time.sleep(3)
    for name, p in (("essay0_38tok", ESS[0]), ("ax0_100k", AX[0])):
        outs = []
        try: gen(p)  # warm: every timed request below is a prefix-cache hit
        except Exception: pass
        for _ in range(5):
            try: outs.append(gen(p))
            except Exception as e: outs.append("ERR " + repr(e)[:80])
        r = {"distinct": len(set(outs)), "first_div_char": div(outs), "outs": outs}
        res[f"{mode}/{name}"] = r
        print(f"{mode}/{name}: distinct {r['distinct']} first_div {r['first_div_char']} | {outs[0][:60]!r}", flush=True)
    stop.set()
json.dump(res, open(out, "w"), indent=1)
print("SUMMARY " + " ".join(f"{k}={v.get('distinct', v.get('counts'))}" for k, v in res.items()))

# Once per chain (first arm): the long-context / raw-output text check too.
import os, subprocess
mark = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/textcheck/atom_det_first.json"
if not os.path.exists(mark):
    subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "textcheck.py"), ep, model, mark], check=False)
