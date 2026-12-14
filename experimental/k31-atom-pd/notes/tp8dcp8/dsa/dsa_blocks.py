"""dsa_blocks.py <extract.pkl> <B>: TP8/DCP8 production decode (mono off), per `decode[bs=B` step (rank 0): the DSA
attention block of each DSA layer and the drafter, median over layers / steps. Stdlib only.

DSA block: from the first main-stream kernel after the `_attn_res_fused` that precedes the layer's `mqa_logits` to the
first main-stream `cross_device_reduce` after it (o_proj's TP all-reduce), wall clock; its kernels by name (all
streams, so a side-stream indexer counts too), median a layer. Drafter: the `draft_kv_ring[` (context K/V write) and
`propose_dspark[` (draft block + Markov) GPU annotations, wall. Also the step's GPU period (decode annotation)."""
import bisect, collections, pickle, re, statistics as st, sys

pkl, B = sys.argv[1], int(sys.argv[2])
d = pickle.load(open(pkl, "rb")); kern = sorted(d["kern"]); kts = [x[0] for x in kern]
gua = sorted(d["gua"])
steps = [x for x in gua if x[4] == 3 and x[2].startswith(f"decode[bs={B} ")]
main = 3
blocks, pieces, per_step, ann = [], collections.defaultdict(list), [], collections.defaultdict(list)
periods = []
for i, s in enumerate(steps):
    nxt = steps[i + 1][0] if i + 1 < len(steps) else None
    if nxt is not None:
        periods.append(nxt - s[0])
    allk = kern[bisect.bisect_left(kts, s[0]):bisect.bisect_left(kts, s[0] + s[1])]
    ks = [x for x in allk if x[4] == main]
    names = [x[2] for x in ks]
    tot, n = 0.0, 0
    for a in (x for x in allk if "mqa_logits" in x[2]):
        p = bisect.bisect_right([x[0] for x in ks], a[0]) - 1
        q = next((j for j in range(p, -1, -1) if "_attn_res_fused" in names[j]), None)
        e = next((j for j in range(p + 1, len(ks)) if "cross_device_reduce" in names[j]), None)
        if q is None or e is None:
            continue
        start, end = ks[q + 1][0], ks[e][0]
        blocks.append(end - start); tot += end - start; n += 1
        lp = collections.defaultdict(float)
        for x in allk:
            if start <= x[0] < end:
                lp[re.sub(r"^void |[<(].*", "", x[2])[:58] + ("" if x[4] == main else f" [s{x[4]}]")] += x[1]
        for k, v in lp.items():
            pieces[k].append(v)
    if n:
        per_step.append((tot, n))
    for g in gua:
        if s[0] <= g[0] < s[0] + s[1] + 5e3 and g[4] == main:
            for tag in ("draft_kv_ring", "draft_kv[", "propose_dspark"):
                if g[2].startswith(tag):
                    ann[tag.rstrip("[")].append(g[1])
if not per_step:
    sys.exit(f"no decode[bs={B} steps with DSA layers")
print(f"B={B} steps {len(per_step)}  DSA layers a step {st.median(n for _, n in per_step)}  DSA blocks a step "
      f"{st.median(t for t, _ in per_step) / 1e3:.2f} ms  per layer median {st.median(blocks):.1f} us  "
      f"step period median {st.median(periods) / 1e3 if periods else float('nan'):.2f} ms")
for k, v in ann.items():
    print(f"  {k:24s} n {len(v):4d}  median {st.median(v) / 1e3:.3f} ms")
nl = len(blocks)
for k, v in sorted(pieces.items(), key=lambda kv: -sum(kv[1])):
    print(f"  {k:66s} {len(v) / max(nl, 1):4.1f}/layer  median {st.median(v):6.1f} us")
