#!/usr/bin/env python3
"""kern_list.py <extract.pkl> <atom|vllm> <B> [maxsteps]: median ms per step and launches per step of every kernel name
over the steps of batch B (ATOM: decode[bs=B] GPU annotation on tid 3, replay + between-step window; vLLM:
execute_context_0(0)_generation_B GPU annotation on the main stream, window to the next step). Stdlib only."""
import bisect, collections, pickle, re, statistics, sys
pkl, kind, B = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = pickle.load(open(pkl, "rb")); k = sorted(d["kern"]); ks = [x[0] for x in k]
if kind == "atom":
    st = sorted(x for x in d["gua"] if x[4] == 3 and x[2].startswith("decode["))
    sel = lambda x: re.match(r"decode\[bs=(\d+)", x[2]) and int(re.match(r"decode\[bs=(\d+)", x[2]).group(1)) == B and "/" not in x[2].split()[0]
else:
    main = collections.Counter(x[4] for x in d["gua"]).most_common(1)[0][0]
    st = sorted(x for x in d["gua"] if x[4] == main)
    sel = lambda x: x[2] == f"execute_context_0(0)_generation_{B}({5*B})"
per = collections.defaultdict(list); cnt = collections.Counter(); n = 0
for i in range(len(st) - 1):
    if not sel(st[i]):
        continue
    n += 1; c = collections.Counter(); cc = collections.Counter()
    for x in k[bisect.bisect_left(ks, st[i][0]):bisect.bisect_left(ks, st[i + 1][0])]:
        nm = re.sub(r"^void ", "", x[2])[:110]; c[nm] += x[1]; cc[nm] += 1
    for nm in c:
        per[nm].append(c[nm]); cnt[nm] = max(cnt[nm], cc[nm])
print("steps", n)
tot = 0
for nm, v in sorted(per.items(), key=lambda t: -sum(t[1])):
    m = sum(v) / n / 1e3; tot += m
    print(f"{m:8.3f} ms/step  n/step {cnt[nm]:5d}  {nm}")
print("sum", round(tot, 2))
