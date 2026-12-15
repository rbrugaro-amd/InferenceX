#!/usr/bin/env python3
"""textcheck.py <ep> <model> <out.json>: (1) output text of long requests: T=0, 48 tokens, chat API, for AgentX chat
prompts of ~660K / ~200K / ~125K tokens and the realctx 700K token-id prompt (completions); (2) repeatability: 5 identical
T=0 requests (short essay, ~125K AgentX chat), first 32 tokens compared. Stdlib only."""
import json, sys, urllib.request
ep, model, out = sys.argv[1:4]
AXC = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/agentx_real/chat/prompts_b18.json"
RC = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/realctx/prompts_b18.json"
ESS = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/dprof/essay_prompts.json"
def post(path, body):
    r = urllib.request.Request(f"http://{ep}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=1800).read())
def gen(p, n, **kw):
    if isinstance(p, dict):
        d = post("/v1/chat/completions", {"model": model, "messages": p["messages"], "max_tokens": n, "temperature": 0, **kw})
        m = d["choices"][0].get("message") or {}
        return (m.get("reasoning_content") or "") + "‖" + (m.get("content") or ""), (d.get("usage") or {}).get("prompt_tokens")
    d = post("/v1/completions", {"model": model, "prompt": p, "max_tokens": n, "temperature": 0, **kw})
    return d["choices"][0].get("text", ""), (d.get("usage") or {}).get("prompt_tokens")
axc = json.load(open(AXC))["prompts"]
res = {"long": [], "repeat": []}
lens = []
for i, p in enumerate(axc):
    lens.append((sum(len(m["content"]) for m in p["messages"]), i))
lens.sort()
pick = [lens[-1][1], lens[-2][1], lens[len(lens) // 2][1], lens[0][1]]
cases = [("axc%d" % i, axc[i]) for i in pick] + [("realctx700k", json.load(open(RC))["prompts"][0])]
for name, p in cases:
    try:
        t, n = gen(p, 48)
        r = {"name": name, "prompt_tokens": n, "text": t}
    except Exception as e:
        r = {"name": name, "error": repr(e)[:200]}
    res["long"].append(r); print(json.dumps(r)[:400], flush=True)
for name, i in (("axc_mid_raw", lens[len(lens) // 2][1]), ("axc_short_raw", lens[0][1])):
    try:  # special tokens kept, past EOS: what the bench's ignore_eos streams actually decode
        t, n = gen(axc[i], 64, skip_special_tokens=False, ignore_eos=True)
        r = {"name": name, "prompt_tokens": n, "text": t}
    except Exception as e:
        r = {"name": name, "error": repr(e)[:200]}
    res["long"].append(r); print(json.dumps(r)[:400], flush=True)
ess = json.load(open(ESS))["prompts"][0]
for name, p in (("essay0_cmpl", ess), ("axc_short_chat", axc[lens[0][1]])):
    outs = []
    for _ in range(5):
        try:
            outs.append(gen(p, 32)[0])
        except Exception as e:
            outs.append("ERR " + repr(e)[:100])
    r = {"name": name, "distinct": len(set(outs)), "outs": outs}
    res["repeat"].append(r); print(name, "distinct", len(set(outs)), json.dumps(outs[0])[:200], flush=True)
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
