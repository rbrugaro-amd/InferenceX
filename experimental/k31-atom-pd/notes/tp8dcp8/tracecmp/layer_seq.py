#!/usr/bin/env python3
"""layer_seq.py <extract.pkl> <atom|vllm> <B> <out.md> [kda_idx=45] [dsa_idx=12] [steps.json from step_split.py]

Median kernel sequence (offset from the layer start / duration, us; stream) of one KDA layer, one DSA layer and the
whole draft pass + between-step work, over the decode steps of batch B. Same layer cut as step_split.py: a layer runs
from the end of the previous layer's latent tail to the end of its own (so it starts with the previous MoE's final
all-reduce and ends with its own latent tail). Steps whose kernel signature differs from the first are skipped.
With a step_split json, vLLM steps with a rank wait or a host-paced prep are skipped. Stdlib only."""
import bisect, collections, json, pickle, re, statistics, sys

pkl, kind, B, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
kda_i = int(sys.argv[5]) if len(sys.argv) > 5 else 45
dsa_i = int(sys.argv[6]) if len(sys.argv) > 6 else 12
skip = set()
if len(sys.argv) > 7:
    for r in json.load(open(sys.argv[7]))["rows"]:
        if r["sync_ms"] >= 0.3 or r.get("host_stall"):
            skip.add(r["i"])
d = pickle.load(open(pkl, "rb")); kern = sorted(d["kern"]); kts = [x[0] for x in kern]
if kind == "atom":
    main = 3
    g = sorted(x for x in d["gua"] if x[4] == 3)
    st = [x for x in g if x[2].startswith("decode[")]
    sel = [i for i in range(len(st) - 1) if re.match(rf"decode\[bs={B} ", st[i][2])]
else:
    main = collections.Counter(x[4] for x in kern).most_common(1)[0][0]
    g = sorted(x for x in d["gua"] if x[4] == main)
    st = [x for x in g if x[2].startswith("execute_context_")]
    sel = [i for i in range(len(st) - 1) if st[i][2] == f"execute_context_0(0)_generation_{B}({5 * B})"]
sel = [i for i in sel if i not in skip]
KDA = re.compile(r"kda_|_kda|replayssm", re.I)
DSA = re.compile(r"sparse_mla|mla_a8w8")
short = lambda n: re.sub(r"\(.*$", "", re.sub(r"^void ", "", n))[:78]
acc = collections.defaultdict(lambda: collections.defaultdict(list)); sig = {}; used = collections.Counter()
for i in sel:
    a, nx = st[i], st[i + 1]
    lo, hi = bisect.bisect_left(kts, a[0]), bisect.bisect_left(kts, nx[0])
    ks = kern[lo:hi]
    if kind == "atom":
        vend = a[0] + a[1]
    else:
        fin = [x for x in ks if x[2].startswith("allreduce_attnres_rmsnorm") and "_prefix.kd" in x[2]]
        vend = fin[0][0] + fin[0][1] if fin else ks[-1][0]
    tails = [x for x in ks if x[4] == main and "latent_tail" in x[2] and x[0] < vend]
    layers = []
    for li in range(1, len(tails)):
        L0 = tails[li - 1][0] + tails[li - 1][1]; L1 = tails[li][0] + tails[li][1]
        seg = ks[bisect.bisect_left(kts, L0) - lo:bisect.bisect_left(kts, L1) - lo]
        nm = " ".join(x[2] for x in seg)
        layers.append(("KDA" if KDA.search(nm) else "DSA" if DSA.search(nm) else "x", L0, seg))
    picks = []
    for typ, want in (("KDA", kda_i), ("DSA", dsa_i)):
        c = [x for x in layers if x[0] == typ]
        if len(c) > want:
            picks.append((typ, c[want][1], c[want][2]))
    # draft pass and between-step work: everything after the verify forward
    post = [x for x in ks if x[0] >= vend]
    if post:
        picks.append(("after verify (sampling, draft, prep of next step)", vend, post))
    for typ, t0, seg in picks:
        s = tuple(short(x[2]) for x in seg)
        sig.setdefault(typ, s)
        if s != sig[typ]:
            continue
        used[typ] += 1
        for p, x in enumerate(seg):
            acc[typ][p].append(((x[0] - t0), x[1], x[4]))
with open(out, "w") as f:
    f.write(f"# {kind} B={B} {pkl}\n")
    for typ, pos in acc.items():
        seq = [(statistics.median(z[0] for z in v), statistics.median(z[1] for z in v), collections.Counter(z[2] for z in v).most_common(1)[0][0], sig[typ][p]) for p, v in sorted(pos.items())]
        span = max(o + du for o, du, *_ in seq)
        f.write(f"\n## {typ}: {len(seq)} kernels, span {span:.0f} us, kernel sum {sum(du for _, du, *_ in seq):.0f} us, steps {used[typ]}\n")
        ms = collections.Counter(z for *_, z, _ in seq).most_common(1)[0][0]
        for o, du, s_, n in seq:
            f.write(f"{o:8.1f} {du:7.1f} {'main' if s_ == ms else 's' + str(s_):>5s} {n}\n")
print(out, dict(used))
