"""Uncached prompt blocks with ideal per-chain prefix caching: cold subagent first requests vs sharing an earlier sibling's prefix."""
import json, sys
def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n
main_new = sub_cont_new = sub_first_cold = sub_first_sib = 0
for line in sys.stdin:
    d = json.loads(line)
    prev = None; firsts = []
    for r in d["requests"]:
        if r.get("type") == "subagent":
            inner = [x for x in r["requests"] if x.get("hash_ids")]
            if not inner: continue
            f = inner[0]["hash_ids"]
            sub_first_cold += len(f)
            sub_first_sib += len(f) - max((lcp(f, s) for s in firsts), default=0)
            firsts.append(f)
            p = f
            for x in inner[1:]:
                sub_cont_new += len(x["hash_ids"]) - lcp(x["hash_ids"], p); p = x["hash_ids"]
        elif r.get("hash_ids"):
            h = r["hash_ids"]
            main_new += len(h) - (lcp(h, prev) if prev else 0); prev = h
tot_cold = main_new + sub_cont_new + sub_first_cold
tot_sib = main_new + sub_cont_new + sub_first_sib
print(json.dumps(dict(main_new_tok=main_new*64, sub_cont_new_tok=sub_cont_new*64, sub_first_cold_tok=sub_first_cold*64, sub_first_sib_tok=sub_first_sib*64,
                      total_uncached_cold=tot_cold*64, total_uncached_sib=tot_sib*64, saving_frac=round(1 - tot_sib/tot_cold, 4))))
