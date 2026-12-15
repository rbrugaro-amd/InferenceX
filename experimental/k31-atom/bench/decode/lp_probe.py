#!/usr/bin/env python3
"""lp_probe.py <ep> <model> <out.json>: target-distribution sharpness probe. Greedy (T=0) completions with top-5
logprobs on fixed prompts (essays as text; AgentX prompts truncated to 4K / 32K token ids), sequential (B=1).
Records per generated token the chosen logprob and the top-5 logprobs, so two engines can be compared on the same
prompts: a flatter target (lower top-1 prob at the same argmax) lowers T=1 acceptance without moving greedy AL or
GSM8K. Stdlib only."""
import json, math, statistics, sys, urllib.request
ep, model, out = sys.argv[1:4]
ESS = "/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/dprof/essay_prompts.json"
AX = "/shared_nfs/rbrugaro/infx_k31_atom/runs/k2bw/agentx_prompts.json"
def post(body):
    r = urllib.request.Request(f"http://{ep}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
cases = [("essay%d" % i, p) for i, p in enumerate(json.load(open(ESS))["prompts"][:8])]
ax = json.load(open(AX))["prompts"]
cases += [("ax%d_4k" % i, ax[i][-4096:]) for i in range(4)] + [("ax%d_32k" % i, ax[i][-32768:]) for i in range(4)]
res = []
for name, p in cases:
    try:
        d = post({"model": model, "prompt": p, "max_tokens": 128, "temperature": 0, "logprobs": 5, "ignore_eos": True})
        lp = d["choices"][0].get("logprobs") or {}
        tl, top = lp.get("token_logprobs") or [], lp.get("top_logprobs") or []
        top1 = [max(t.values()) if t else None for t in top]
        mass5 = [sum(math.exp(v) for v in t.values()) if t else None for t in top]
        r = dict(name=name, n=len(tl), mean_lp=statistics.fmean([x for x in tl if x is not None]) if tl else None,
                 mean_top1_p=statistics.fmean([math.exp(x) for x in top1 if x is not None]) if top1 else None,
                 mean_top5_mass=statistics.fmean([x for x in mass5 if x is not None]) if mass5 else None,
                 text=d["choices"][0].get("text", "")[:120], token_logprobs=tl, top_logprobs=top)
    except Exception as e:
        r = dict(name=name, error=repr(e)[:300])
    res.append(r)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("n", "mean_lp", "mean_top1_p", "mean_top5_mass", "error")}, flush=True)
json.dump(res, open(out, "w"))
ok = [r for r in res if r.get("mean_top1_p") is not None]
if ok:
    print("ALL mean_lp %.4f top1_p %.4f top5_mass %.4f" % tuple(statistics.fmean([r[k] for r in ok]) for k in ("mean_lp", "mean_top1_p", "mean_top5_mass")))
