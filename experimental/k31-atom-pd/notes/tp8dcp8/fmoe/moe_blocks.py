"""moe_blocks.py <extract.pkl> <B> [akr]: ATOM production decode, per MoE layer of each `decode[bs=B` step (rank 0 main
stream 3): the MoE block from o_proj to the next layer's AttnRes, and its pieces, median over layers and steps (us).
Production anchors: topk_reg (one a layer) at main index p: o_proj p-5, TP AR p-4, AttnRes p-3, router GEMM p-2, latent
down p-1, sort p+1..p+2, quant+sort p+3, stage 1 p+4, stage 2 p+5, latent AR p+6, norm p+7, up_proj p+8; block end =
the next _attn_res_fused. With `akr`: anchor = the fused router (router_sigmoid / router_e896): o_proj a-3, AR a-2,
AttnRes a-1; the block runs to the next _attn_res_fused; pieces by name. Stdlib only."""
import bisect, collections, pickle, re, statistics as st, sys

pkl, B = sys.argv[1], int(sys.argv[2]); akr = len(sys.argv) > 3 and sys.argv[3] == "akr"
d = pickle.load(open(pkl, "rb")); kern = sorted(d["kern"]); kts = [x[0] for x in kern]
steps = sorted(x for x in d["gua"] if x[4] == 3 and x[2].startswith(f"decode[bs={B} "))
blocks, pieces, per_step = [], collections.defaultdict(list), []
for s in steps:
    ks = [x for x in kern[bisect.bisect_left(kts, s[0]):bisect.bisect_left(kts, s[0] + s[1])] if x[4] == 3]
    names = [x[2] for x in ks]
    tot, n = 0.0, 0
    for p, nm in enumerate(names):
        if akr:
            if not re.search(r"router_sigmoid|router_e896|router_fused", nm):
                continue
            a = p
            start = ks[a - 3][0]
        else:
            if "topk_reg_kernel" not in nm:
                continue
            start = ks[p - 5][0]
        end = next((ks[j][0] for j in range(p + 1, len(ks)) if "_attn_res_fused" in names[j]), None)
        if end is None:
            continue
        blocks.append(end - start); tot += end - start; n += 1
        seg = [x for x in ks if start <= x[0] < end]
        if not akr:
            lab = {p - 5: "o_proj", p - 4: "o_proj AR", p - 3: "AttnRes", p - 2: "router GEMM", p - 1: "latent down",
                   p: "topk", p + 1: "sort P0", p + 2: "sort P23", p + 3: "quant+sort", p + 4: "experts stage 1",
                   p + 5: "experts stage 2", p + 6: "latent AR", p + 7: "norm", p + 8: "up_proj"}
            for j, l in lab.items():
                if j < len(ks):
                    pieces[l].append(ks[j][1])
        else:
            for x in seg:
                pieces[re.sub(r"[<(].*", "", x[2])[:60]].append(x[1])
    if n:
        per_step.append((tot, n))
print(f"steps {len(per_step)}  MoE layers a step {st.median(n for _, n in per_step)}  "
      f"MoE blocks a step {st.median(t for t, _ in per_step) / 1e3:.2f} ms  per layer median {st.median(blocks):.1f} us")
for k, v in sorted(pieces.items(), key=lambda kv: -st.median(kv[1]) * len(kv[1])):
    print(f"  {k:62s} n {len(v):5d}  median {st.median(v):7.1f}")
