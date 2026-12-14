#!/usr/bin/env python3
"""dump_step.py <extract.pkl> <atom|vllm> <B> <which: median|index> <out.txt>: every kernel of one decode step window
(start offset ms, duration ms, stream, name). Stdlib only."""
import bisect, collections, pickle, re, sys
pkl, kind, B, which, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
d = pickle.load(open(pkl, "rb")); k = sorted(d["kern"]); ks = [x[0] for x in k]
if kind == "atom":
    st = sorted(x for x in d["gua"] if x[4] == 3 and x[2].startswith("decode["))
    sel = [i for i in range(len(st) - 1) if re.match(rf"decode\[bs={B} ", st[i][2])]
else:
    main = collections.Counter(x[4] for x in k).most_common(1)[0][0]
    st = sorted(x for x in d["gua"] if x[4] == main)
    sel = [i for i in range(len(st) - 1) if st[i][2] == f"execute_context_0(0)_generation_{B}({5*B})"]
per = sorted(sel, key=lambda i: st[i + 1][0] - st[i][0])
i = per[len(per) // 2] if which == "median" else sel[int(which)]
a, n = st[i], st[i + 1]
with open(out, "w") as f:
    f.write(f"# step {i} {a[2]} period {(n[0]-a[0])/1e3:.3f} ms\n")
    for x in k[bisect.bisect_left(ks, a[0]):bisect.bisect_left(ks, n[0])]:
        f.write(f"{(x[0]-a[0])/1e3:9.3f} {x[1]/1e3:7.3f} s{x[4]} {re.sub(r'^void ', '', x[2])[:120]}\n")
print(out)
