#!/usr/bin/env python3
"""lp_probe.py <ep> <model> <out.json>: (1) tokenization check: prompt_tokens of the same raw essay texts on
/v1/completions and as one user message on /v1/chat/completions; (2) target-distribution sharpness: greedy (T=0)
generations of 128 tokens with top-5 logprobs, sequential (B=1), on essays and AgentX conversations, through BOTH
APIs (completions: essay text / AgentX token ids, chat: essay as a user message / AgentX chat messages cut to their
last ~32K tokens). A flatter target (lower top-1 prob at the same argmax) lowers T=1 acceptance without moving
greedy AL or GSM8K. Stdlib only."""
import json, math, statistics, sys, urllib.request
ep, model, out = sys.argv[1:4]
ESS = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/dprof/essay_prompts.json"
AX = "/shared_nfs/rbrugaro/infx_k31_atom/runs/k2bw/agentx_prompts.json"
AXC = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/agentx_real/chat/prompts_b18.json"
def post(path, body):
    r = urllib.request.Request(f"http://{ep}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=900).read())
def cut(msgs, chars=120000):
    keep, n = [], 0
    for m in reversed(msgs):
        keep.append(m); n += len(m["content"])
        if n >= chars: break
    keep = keep[::-1]
    while keep and keep[0]["role"] != "user": keep = keep[1:]
    return keep
ess = json.load(open(ESS))["prompts"][:8]
ax = json.load(open(AX))["prompts"]
axc = json.load(open(AXC))["prompts"]
res = {"tok": [], "gen": []}
for i, p in enumerate(ess[:4]):
    r = {"i": i}
    for api, path, body in (("cmpl", "/v1/completions", {"prompt": p}), ("chat", "/v1/chat/completions", {"messages": [{"role": "user", "content": p}]})):
        try:
            d = post(path, {"model": model, "max_tokens": 1, "temperature": 0, **body})
            r[api] = (d.get("usage") or {}).get("prompt_tokens")
        except Exception as e:
            r[api] = repr(e)[:120]
    res["tok"].append(r); print("tok", r, flush=True)
cases = [("cmpl", "essay%d" % i, {"prompt": p}) for i, p in enumerate(ess)]
cases += [("cmpl", "ax%d_32k" % i, {"prompt": ax[i][-32768:]}) for i in range(4)]
cases += [("chat", "essay%d" % i, {"messages": [{"role": "user", "content": p}]}) for i, p in enumerate(ess)]
cases += [("chat", "axc%d_32k" % i, {"messages": cut(axc[i]["messages"])}) for i in range(1, 5)]
for api, name, body in cases:
    try:
        if api == "cmpl":
            d = post("/v1/completions", {"model": model, "max_tokens": 128, "temperature": 0, "logprobs": 5, "ignore_eos": True, **body})
            lp = d["choices"][0].get("logprobs") or {}
            tl, top = lp.get("token_logprobs") or [], [list((t or {}).values()) for t in (lp.get("top_logprobs") or [])]
            text = d["choices"][0].get("text", "")
        else:
            d = post("/v1/chat/completions", {"model": model, "max_tokens": 128, "temperature": 0, "logprobs": True, "top_logprobs": 5, "ignore_eos": True, **body})
            c = ((d["choices"][0].get("logprobs") or {}).get("content")) or []
            tl, top = [x.get("logprob") for x in c], [[y.get("logprob") for y in (x.get("top_logprobs") or [])] for x in c]
            msg = d["choices"][0].get("message") or {}
            text = (msg.get("reasoning_content") or "") + "|" + (msg.get("content") or "")
        top1 = [max(t) for t in top if t]
        mass5 = [sum(math.exp(v) for v in t) for t in top if t]
        r = dict(api=api, name=name, n=len(tl), prompt_tokens=(d.get("usage") or {}).get("prompt_tokens"),
                 mean_lp=statistics.fmean([x for x in tl if x is not None]) if tl else None,
                 mean_top1_p=statistics.fmean([math.exp(x) for x in top1]) if top1 else None,
                 mean_top5_mass=statistics.fmean(mass5) if mass5 else None, text=text[:160], token_logprobs=tl, top=top)
    except Exception as e:
        r = dict(api=api, name=name, error=repr(e)[:300])
    res["gen"].append(r)
    print(api, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("n", "prompt_tokens", "mean_lp", "mean_top1_p", "mean_top5_mass", "error")}, flush=True)
json.dump(res, open(out, "w"))
for api in ("cmpl", "chat"):
    ok = [r for r in res["gen"] if r.get("api") == api and r.get("mean_top1_p") is not None]
    if ok:
        print("ALL %s mean_lp %.4f top1_p %.4f top5_mass %.4f" % ((api,) + tuple(statistics.fmean([r[k] for r in ok]) for k in ("mean_lp", "mean_top1_p", "mean_top5_mass"))))
# Then the long-context output text and T=0 repeatability check, next to out.
import os, subprocess
subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "textcheck.py"), ep, model,
                out.replace(".json", "_textcheck.json")], check=False)
