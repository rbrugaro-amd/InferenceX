#!/usr/bin/env python3
"""overlap_by_b.py (hipq copy: the decode annotations' stream is found, not fixed at 3; the High launch stream
has another id) <extract.pkl> <atom|vllm>: per decode step, whether each MoE layer's routed-experts kernel ran beside
the shared experts (they start before the main-stream kernels between the latent down and the latent tail end) or
after them (serialized), and the same for the DSA layers' side-stream work; summarised per batch B."""
import bisect, collections, pickle, re, statistics, sys
pkl, kind = sys.argv[1], sys.argv[2]
d = pickle.load(open(pkl, "rb")); kern = sorted(d["kern"]); kts = [x[0] for x in kern]
if kind == "atom":
    ms = collections.Counter(x[4] for x in d["gua"] if x[2].startswith("decode[")).most_common(1)[0][0]  # launch stream
    st = sorted(x for x in d["gua"] if x[4] == ms and x[2].startswith("decode["))
    bof = lambda a: int(re.match(r"decode\[bs=(\d+)", a[2]).group(1))
else:
    ms = collections.Counter(x[4] for x in kern).most_common(1)[0][0]
    st = sorted(x for x in d["gua"] if x[4] == ms and x[2].startswith("execute_context_0(0)"))
    bof = lambda a: int(re.match(r"execute_context_0\(0\)_generation_(\d+)", a[2]).group(1))
res = collections.defaultdict(list)
for i in range(len(st) - 1):
    a, n = st[i], st[i + 1]; b = bof(a)
    ks = kern[bisect.bisect_left(kts, a[0]):bisect.bisect_left(kts, n[0])]
    ser = tot = 0; lat = []; wait = []
    for j, x in enumerate(ks):
        if "bf16_latent_down" not in x[2]:
            continue
        dn_end = x[0] + x[1]
        # experts kernel after this down, and main-stream kernels between down end and the experts start
        ex = next((y for y in ks[j + 1:j + 12] if "moe_experts" in y[2]), None)
        tail = next((y for y in ks[j + 1:j + 14] if "latent_tail" in y[2]), None)
        if ex is None or tail is None:
            continue
        tot += 1
        wait.append(ex[0] - dn_end)
        if ex[0] - dn_end > 6:
            ser += 1
        lat.append(tail[0] + tail[1] - x[0])
    res[b].append((ser, tot, statistics.median(wait) if wait else 0, statistics.median(lat) if lat else 0, (n[0] - a[0]) / 1e3))
print("B steps | layers with experts start >6us after the down ends (serialized) | median wait us | median down->tail end us | period")
for b in sorted(res):
    v = res[b]
    fr = [s / t for s, t, *_ in v if t]
    print(f"B={b:2d} n={len(v):4d} serialized share median {statistics.median(fr):.2f} (min {min(fr):.2f} max {max(fr):.2f})"
          f" wait {statistics.median(x[2] for x in v):6.1f} us  down->tail {statistics.median(x[3] for x in v):6.1f} us  period {statistics.median(x[4] for x in v):6.2f}")
