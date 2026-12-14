#!/usr/bin/env python3
"""join_check.py <extract.pkl>: ATOM akr MoE chain, per MoE layer of every replayed step: does the latent tail (which
reads the routed experts' slot-reduced output) start before the routed branch (moe_experts -> moe_reduce_slots, on its
own replay stream) has finished? Split by which branch finished first: if the shared branch (main stream) finishes
first and the tail then starts before the routed branch ends, the graph's join edge is not holding (or the two queues'
clocks disagree)."""
import bisect, collections, pickle, sys
d = pickle.load(open(sys.argv[1], "rb")); k = sorted(d["kern"])
res = collections.Counter(); early = []
i = 0
while i < len(k):
    x = k[i]
    if "bf16_latent_down" in x[2]:
        win = k[i + 1:i + 16]
        ex = next((y for y in win if "moe_experts" in y[2]), None)
        rd = next((y for y in win if "moe_reduce_slots" in y[2]), None)
        tl = next((y for y in win if "latent_tail" in y[2]), None)
        if ex and tl:
            routed_end = max(ex[0] + ex[1], (rd[0] + rd[1]) if rd else 0)
            shared = [y for y in win if y[4] == tl[4] and x[0] < y[0] < tl[0]]
            shared_end = max((y[0] + y[1] for y in shared), default=x[0] + x[1])
            first = "shared first" if shared_end < ex[0] + ex[1] else "routed first"
            res[first] += 1
            if tl[0] < routed_end - 1:
                res[first + ": tail starts before routed branch ends"] += 1
                early.append(routed_end - tl[0])
    i += 1
for kk, v in sorted(res.items()):
    print(f"{kk:60s} {v}")
if early:
    early.sort(); print("early by (us): median", round(early[len(early) // 2], 1), "max", round(early[-1], 1))
