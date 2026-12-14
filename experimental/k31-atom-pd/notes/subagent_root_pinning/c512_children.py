import json, sys
from collections import defaultdict, Counter
rows = json.load(open(sys.argv[1]))
print("records", len(rows), "matched", sum("prefill" in r for r in rows), Counter(r.get("phase") for r in rows))
sess = {}
for r in rows:
    s = sess.setdefault(r["corr"], dict(root=r["root"] or r["corr"], depth=r["depth"] or 0, pf=Counter(), first=None))
    if "prefill" in r: s["pf"][r["prefill"]] += 1
    if s["first"] is None or r["turn"] < s["first"]["turn"]: s["first"] = r
roots = {c for c, s in sess.items() if s["depth"] == 0}
kids = {c: s for c, s in sess.items() if s["depth"] > 0}
print("sessions", len(sess), "depth0", len(roots), "children", len(kids), "depth hist", Counter(s["depth"] for s in sess.values()))
def home(s): return s["pf"].most_common(1)[0][0] if s["pf"] else None
same = diff = unk = 0
for c, s in kids.items():
    r = sess.get(s["root"])
    if not r or not home(r) or not home(s): unk += 1
    elif home(r) == home(s): same += 1
    else: diff += 1
print(f"children vs root prefill: same {same} diff {diff} unknown {unk}")
# requests and tokens issued by children
creq = [r for r in rows if (r["depth"] or 0) > 0]
print("child requests", len(creq), "of", len(rows), "child ISL tokens", sum(r["isl"] for r in creq), "of", sum(r["isl"] for r in rows))
# trees with children on >1 prefill (any member)
tree = defaultdict(set)
for c, s in sess.items():
    if home(s): tree[s["root"]].add(home(s))
with_kids = {s["root"] for s in kids.values()}
print("trees with children", len(with_kids), "spanning both prefills", sum(1 for t in with_kids if len(tree[t]) > 1))
# first turns of children: cache_read and whether an earlier member of same tree had been on that prefill
by_tree = defaultdict(list)
for r in rows:
    if "prefill" in r: by_tree[(r["root"] or r["corr"])].append(r)
hit = defaultdict(list)
for c, s in kids.items():
    f = s["first"]
    if "prefill" not in f: continue
    earlier = [x for x in by_tree[s["root"]] if x["corr"] != c and (x["depth"] or 0) > 0 and x["start"] < f["start"]]
    if not earlier: key = "no earlier sibling"
    elif any(x["prefill"] == f["prefill"] for x in earlier): key = "earlier sibling on same prefill"
    else: key = "earlier siblings only on other prefill"
    hit[key].append((f["cache_read"] or 0) / max(1, f["isl"]))
for k, v in hit.items():
    v = sorted(v); print(k, "n", len(v), "cache_read/ISL mean", round(sum(v)/len(v), 3), "p50", round(v[len(v)//2], 3))
