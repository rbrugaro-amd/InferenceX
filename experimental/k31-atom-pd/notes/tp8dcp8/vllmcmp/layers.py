#!/usr/bin/env python3
"""layers.py <extract.pkl> <atom|vllm> <B> <out.json> [maxsteps]: split each decode step of batch B into transformer
layers and blocks by wall clock, and record one representative layer's kernel sequence per layer type.

Blocks (start anchors on the main stream; a block runs until the next anchor, so it holds every stream's kernels):
  attn : layer input (AR / AttnRes / norm) -> attention core (KDA: in_proj, f/b, conv, recurrence, gated norm;
         DSA: q_a/kv_a, q_b, indexer, top-k, DCP merge, sparse MLA, LSE combine, W_UV, gate), up to o_proj
  moe  : o_proj -> TP all-reduce -> MLP AttnRes + norm -> router, latent down, routed + shared experts, latent tail
Anchors:
  vLLM : attn = allreduce_attnres_rmsnorm* not followed by router_fused; moe = the main-stream kernel just before an
         allreduce_attnres_rmsnorm* that is followed by router_fused (o_proj).
  ATOM : mono steps: attn = k3_mono_kda_pre (K1) or the _attn_res_fused before the DSA q_a GEMM; moe = k3_mono_k2.
         production steps: attn = _attn_res_fused not followed by the router GEMM; moe = the main-stream kernel two
         before an _attn_res_fused that is followed by the router GEMM (o_proj, then the TP all-reduce).
Layer type: KDA if its attn block holds kda / replayssm / k3_mono_kda, DSA if it holds sparse_mla / mla_a8w8.
Output: per step the block sums by layer type, and the median kernel sequence of one KDA and one DSA layer (layer
index chosen in the middle of the stack; offsets from the layer start; stream; median duration). Stdlib only."""
import bisect, collections, json, pickle, re, statistics, sys

pkl, kind, B, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
maxsteps = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
d = pickle.load(open(pkl, "rb")); kern = sorted(d["kern"]); kts = [x[0] for x in kern]
if kind == "atom":
    main = 3
    st = sorted(x for x in d["gua"] if x[4] == 3 and x[2].startswith("decode["))
    sel = [i for i in range(len(st) - 1) if re.match(rf"decode\[bs={B} ", st[i][2])]
else:
    main = collections.Counter(x[4] for x in kern).most_common(1)[0][0]
    st = sorted(x for x in d["gua"] if x[4] == main)
    sel = [i for i in range(len(st) - 1) if st[i][2] == f"execute_context_0(0)_generation_{B}({5*B})"]
sel = sel[:maxsteps]
AR_V = re.compile(r"^allreduce_attnres_rmsnorm")
ROUTER_A = re.compile(r"hgemm_bf16_t64x32x64x8")
DSA_QA_A = re.compile(r"hgemm_bf16_t96x64x64x4|hgemm_bf16_t128x64x64x4_kst5")


def blocks_of(ks):
    m = [j for j, x in enumerate(ks) if x[4] == main]
    nm = lambda j: ks[j][2]
    anchors = []  # (index into ks, kind)
    mono = any("k3_mono_k2" in x[2] for x in ks)
    for p, j in enumerate(m):
        n = nm(j); nxt = nm(m[p + 1]) if p + 1 < len(m) else ""
        if kind == "vllm":
            if AR_V.search(n) and not n.endswith("_prefix.kd"):
                if "router_fused" in nxt:
                    anchors.append((m[p - 1], "moe"))
                else:
                    anchors.append((j, "attn"))
        elif mono:
            if "k3_mono_kda_pre" in n:
                anchors.append((j, "attn"))
            elif "k3_mono_k2" in n:
                anchors.append((j, "moe"))
            elif "_attn_res_fused" in n and DSA_QA_A.search(nxt):
                anchors.append((j, "attn"))
        else:
            if "_attn_res_fused" in n:
                if ROUTER_A.search(nxt):
                    anchors.append((m[p - 2], "moe"))
                else:
                    anchors.append((j, "attn"))
    anchors.sort()
    layers = []; cur = None
    for a, (j, k) in enumerate(anchors):
        end = ks[anchors[a + 1][0]][0] if a + 1 < len(anchors) else None
        if k == "attn":
            cur = dict(attn=(j, anchors[a + 1][0] if a + 1 < len(anchors) else None, end))
            layers.append(cur)
        elif cur is not None and "moe" not in cur:
            cur["moe"] = (j, anchors[a + 1][0] if a + 1 < len(anchors) else None, end)
    res = []
    for L in layers[1:]:  # the first anchored layer also holds layer 0's dense MLP (and vLLM's step-start rank wait)
        if "moe" not in L or L["moe"][2] is None:
            continue
        a0, a1, _ = L["attn"]; m0, m1, mend = L["moe"]
        names = " ".join(ks[q][2] for q in range(a0, a1))
        typ = "KDA" if re.search(r"kda|replayssm", names) else "DSA" if re.search(r"sparse_mla|mla_a8w8", names) else "other"
        res.append(dict(type=typ, attn_ms=(ks[m0][0] - ks[a0][0]) / 1e3, moe_ms=(mend - ks[m0][0]) / 1e3,
                        attn_k=(a0, m0), moe_k=(m0, m1)))
    return res, mono


steps = []; seqs = collections.defaultdict(lambda: collections.defaultdict(list)); seq_names = {}
for i in sel:
    a, n = st[i], st[i + 1]
    ks = kern[bisect.bisect_left(kts, a[0]):bisect.bisect_left(kts, n[0])]
    L, mono = blocks_of(ks)
    if not L:
        continue
    s = collections.Counter(); c = collections.Counter()
    for x in L:
        s[x["type"] + " attn"] += x["attn_ms"]; s[x["type"] + " moe"] += x["moe_ms"]; c[x["type"]] += 1
    first = ks[L[0]["attn_k"][0]][0]; last_end = first + sum(x["attn_ms"] + x["moe_ms"] for x in L) * 1e3
    steps.append(dict(i=i, mono=mono, n_layers=dict(c), block_ms={k: round(v, 3) for k, v in s.items()},
                      per_layer_ms={t: round((s[t + " attn"] + s[t + " moe"]) / c[t], 4) for t in c},
                      covered_ms=round(sum(s.values()), 3)))
    # representative layers: the KDA layer at index ~45 of the KDA layers, the DSA layer at index ~12 of the DSA layers
    for typ, want in (("KDA", 45), ("DSA", 12)):
        cand = [x for x in L if x["type"] == typ]
        if len(cand) <= want:
            continue
        x = cand[want]; t0 = ks[x["attn_k"][0]][0]
        endk = x["moe_k"][1] if x["moe_k"][1] is not None else len(ks)
        seq = ks[x["attn_k"][0]:endk]
        key = (typ, mono)
        sig = tuple(re.sub(r"^void ", "", y[2])[:90] for y in seq)
        if key not in seq_names:
            seq_names[key] = sig
        if sig == seq_names[key]:
            for p, y in enumerate(seq):
                seqs[key][p].append(((y[0] - t0) / 1e3, y[1] / 1e3, y[4], "attn" if y[0] < ks[x["moe_k"][0]][0] else "moe"))
res = dict(kind=kind, B=B, pkl=pkl, steps=steps, seq={})
for key, pos in seqs.items():
    res["seq"][f"{key[0]}{' mono' if key[1] else ''}"] = [
        dict(name=seq_names[key][p], blk=v[0][3], stream=v[0][2], start=round(statistics.median(z[0] for z in v), 4),
             dur=round(statistics.median(z[1] for z in v), 4), n=len(v)) for p, v in sorted(pos.items())]
json.dump(res, open(out, "w"), indent=0)
print(kind, "B", B, "steps", len(steps))
by = collections.defaultdict(list)
for s in steps:
    by[s["mono"]].append(s)
for mono, v in by.items():
    keys = sorted({k for s in v for k in s["block_ms"]})
    print(f" mono={mono} n={len(v)} layers {v[0]['n_layers']}  covered {statistics.median(s['covered_ms'] for s in v):.2f} ms")
    for k in keys:
        print(f"   {k:10s} {statistics.median(s['block_ms'].get(k, 0) for s in v):7.2f} ms/step")
    for t in v[0]["per_layer_ms"]:
        print(f"   per {t} layer {statistics.median(s['per_layer_ms'][t] for s in v) * 1e3:7.1f} us")
for key, sq in res["seq"].items():
    print(" seq", key, len(sq), "kernels; layer span", round(sq[-1]["start"] + sq[-1]["dur"], 3), "ms")
