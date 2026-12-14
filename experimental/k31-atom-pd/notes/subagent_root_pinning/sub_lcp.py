"""Per subagent: shared 64-token-block prefix of its first inner request with the parent main stream and with earlier siblings."""
import json, sys
def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n
S = dict(subs=0, first_in=0, lcp_prev=0, lcp_anymain=0, lcp_sib=0, best=0, inner_reqs=0, inner_in=0, main_reqs=0, main_in=0, zero=0, traces=0)
hist = []
for line in sys.stdin:
    d = json.loads(line); S["traces"] += 1
    mains = [r for r in d["requests"] if r.get("type") != "subagent" and r.get("hash_ids")]
    S["main_reqs"] += len(mains); S["main_in"] += sum(r["in"] for r in mains)
    sib_firsts = []
    for r in d["requests"]:
        if r.get("type") != "subagent": continue
        inner = [x for x in r["requests"] if x.get("hash_ids")]
        if not inner: continue
        S["inner_reqs"] += len(inner); S["inner_in"] += sum(x["in"] for x in inner)
        f = inner[0]["hash_ids"]; S["subs"] += 1; S["first_in"] += len(f)
        prev = [m for m in mains if m["t"] <= r["t"]]
        lp = lcp(f, prev[-1]["hash_ids"]) if prev else 0
        la = max((lcp(f, m["hash_ids"]) for m in prev[-50:]), default=0)
        ls = max((lcp(f, s) for s in sib_firsts), default=0)
        sib_firsts.append(f)
        S["lcp_prev"] += lp; S["lcp_anymain"] += la; S["lcp_sib"] += ls; S["best"] += max(la, ls)
        if max(la, ls) == 0: S["zero"] += 1
        hist.append((len(f), lp, la, ls))
print(json.dumps(S))
import statistics as st
for name, i in (("lcp_prev", 1), ("lcp_anymain", 2), ("lcp_sib", 3)):
    v = sorted(h[i] * 64 for h in hist)
    print(name, "tokens p50", v[len(v)//2], "p90", v[int(len(v)*.9)], "mean", round(st.mean(v)))
fr = sorted(max(h[2], h[3]) / h[0] for h in hist)
print("best-share fraction of child first ISL p50", round(fr[len(fr)//2], 3), "mean", round(st.mean(fr), 3))
