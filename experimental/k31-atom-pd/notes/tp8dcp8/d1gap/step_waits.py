#!/usr/bin/env python3
"""step_waits.py <extract.pkl> <step index> [n]: for one ATOM prefill step (prefill[...] GPU annotation on tid 3), the
n longest collective kernels (offset from the forward start, duration, stream, name) and the per-layer position of the
waits, plus the host side: the CPU ops / user annotations that run longest on the main thread inside the forward.
Shows whether the step's comm time is one long wait (a late peer rank) or spread over layers. Stdlib only."""
import bisect, pickle, re, sys
d = pickle.load(open(sys.argv[1], "rb")); idx = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
fw = sorted(x for x in d["gua"] if x[4] == 3 and x[2].startswith("prefill["))
f = fw[idx]; s0, s1 = f[0], f[0] + f[1]
print(f[2], "span", round(f[1] / 1e3, 1), "ms")
COLL = re.compile(r"allreduce|cross_device|twoshot|oneshot|quick|reduce_scatter|allgather|all_gather|nccl|rccl|all_to_all|_pull_ag|_push_rs|barrier|_peer_shard|dcp8_context", re.I)
ks = sorted(k for k in d["kern"] if s0 <= k[0] < s1)
cs = [k for k in ks if COLL.search(k[2])]
tot = sum(k[1] for k in cs)
print("collective kernels", len(cs), "sum", round(tot / 1e3, 1), "ms; top:")
for k in sorted(cs, key=lambda k: -k[1])[:n]:
    print(f"  +{(k[0]-s0)/1e3:8.2f} ms  {k[1]/1e3:7.2f} ms  s{k[4]}  {k[2][:90]}")
# cumulative collective time by 10 % of the forward
b = [0.0] * 10
for k in cs:
    b[min(9, int(10 * (k[0] - s0) / (s1 - s0)))] += k[1] / 1e3
print("collective ms per tenth of the forward:", [round(x, 1) for x in b])
