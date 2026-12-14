import json, sys
from collections import defaultdict, Counter
rows = json.load(open(sys.argv[1]))
first = {}
for r in rows:
    if r["corr"] not in first or r["start"] < first[r["corr"]]["start"]: first[r["corr"]] = r
c = Counter(); sib = Counter()
groups = defaultdict(list)
for corr, f in first.items():
    if not (f["depth"] or 0): continue
    root = f["root"]
    rf = first.get(root)
    c["parent issued before child" if rf and rf["start"] < f["start"] else "parent not yet seen"] += 1
    groups[root].append(f)
print(c)
# sibling bursts: children of one root whose first requests start within 5 s of each other
sizes = Counter()
for root, fs in groups.items():
    fs.sort(key=lambda x: x["start"]); burst = [fs[0]]
    for f in fs[1:]:
        if f["start"] - burst[-1]["start"] < 5: burst.append(f)
        else: sizes[len(burst)] += 1; burst = [f]
    sizes[len(burst)] += 1
print("sibling burst sizes (children starting within 5 s):", sorted(sizes.items()))
# primer window
t0 = min(r["start"] for r in rows)
early = [f for f in first.values() if (f["depth"] or 0) and f["start"] - t0 < 15]
print("children whose first request was in the 10 s primer ramp:", len(early))
