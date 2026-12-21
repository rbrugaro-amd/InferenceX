#!/usr/bin/env python3
"""dp16_decode_trace.py <rank trace.json.gz> [top N]: where a DP16/EP16 ATOM decode step goes (one rank, one profiler
window). Kernels are grouped by launch correlation id: a graph replay is one group (many kernels), eager launches are
groups of one. Steps = replays of the target-verify graph (the most frequent group size over 100 kernels); per step
the wall span from its first kernel start to the next step's start. Per kernel name: launches, total ms a step, p50 us.
Categories by name (rough, first match). Also reports how many kernels run > 3x their name's median (the ROCm 10
multi-stream graph naming bug: if high, names inside graphs are unreliable and per-category numbers must be read as
upper/lower bounds). Stdlib only."""
import collections, gzip, json, re, statistics, sys

f = sys.argv[1]; TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 40
ev = json.load(gzip.open(f) if f.endswith("gz") else open(f))["traceEvents"]
K = [(e["ts"], e["dur"], e.get("name", ""), e.get("tid"), (e.get("args") or {}).get("correlation"))
     for e in ev if e.get("cat") == "kernel" and "dur" in e]
K.sort()
del ev
md = statistics.median
groups = collections.defaultdict(list)
for i, k in enumerate(K):
    groups[k[4]].append(i)
sizes = collections.Counter(len(v) for v in groups.values())
print(f"kernels {len(K):,}; streams {collections.Counter(k[3] for k in K).most_common(6)}")
print("group sizes (kernels per launch) most common:", sizes.most_common(8))
big = [s for s, n in sizes.items() if s >= 100]
if not big:
    sys.exit("no graph replays found")
# the verify graph: the most frequent large group size
vsize = max(big, key=lambda s: (sizes[s], s))
starts = sorted(min(K[i][0] for i in v) for v in groups.values() if len(v) == vsize)
print(f"verify graph: {vsize} kernels, {len(starts)} replays in window {(K[-1][0] + K[-1][1] - K[0][0]) / 1e6:.2f} s")
steps = [(a, b) for a, b in zip(starts, starts[1:])]
span = [(b - a) / 1e3 for a, b in steps]
print(f"step (verify start -> next verify start) ms: p50 {md(span):.2f} mean {statistics.fmean(span):.2f} "
      f"min {min(span):.2f} max {max(span):.2f}")
# kernels inside complete steps
t0, t1 = steps[0][0], steps[-1][1]; n = len(steps)
inside = [k for k in K if t0 <= k[0] < t1]
busy = collections.defaultdict(float); cnt = collections.Counter(); durs = collections.defaultdict(list)
for k in inside:
    busy[k[2]] += k[1]; cnt[k[2]] += 1; durs[k[2]].append(k[1])
off = sum(1 for k in inside if len(durs[k[2]]) >= 5 and k[1] > 3 * md(durs[k[2]]))
print(f"kernels > 3x their name's median: {off / len(inside):.1%} (naming-bug check)")
# GPU busy (union over streams) per step
iv = sorted((k[0], k[0] + k[1]) for k in inside)
u = 0; cs, ce = iv[0]
for s, e in iv[1:]:
    if s > ce: u += ce - cs; cs, ce = s, e
    else: ce = max(ce, e)
u += ce - cs
print(f"per step: wall {(t1 - t0) / n / 1e3:.2f} ms, GPU busy (union of streams) {u / n / 1e3:.2f} ms, "
      f"kernel-sum {sum(busy.values()) / n / 1e3:.2f} ms")
CATS = [
    ("MoE internode dispatch/combine (cco)", r"mega|internode|cco|dispatch|combine|rail|ring"),
    ("MoE experts / grouped GEMM", r"moe|expert|fused_moe|grouped|a4w4|mxfp4|fp4"),
    ("router / top-k gate", r"router|topk_softmax|sigmoid_topk|gate"),
    ("DSA indexer + top-k", r"indexer|mqa_logits|topk_per_row|radix_topk|select_kernel|score_topk"),
    ("sparse MLA", r"mla|sparse_attn|concat_and_cache|rope|kn_get_mla"),
    ("KDA / recurrent", r"kda|replayssm|recoverssm|causal_conv|rmsnorm_gated|ssm"),
    ("collectives (other)", r"allreduce|all_reduce|allgather|all_gather|nccl|rccl|lamport|cross_device"),
    ("dense GEMM", r"gemm|Cijk|wvSplitK|hgemm|matmul|linear"),
    ("sampling / spec", r"sampl|argmax|spec|draft|accept|reject|softmax"),
    ("norm / elementwise / other", r"."),
]
cat_ms = collections.Counter()
for name, b in busy.items():
    for c, p in CATS:
        if re.search(p, name, re.I):
            cat_ms[c] += b; break
print("\ncategory (kernel-sum, ms a step; streams overlap, so the sum can exceed wall):")
for c, _ in CATS:
    if cat_ms[c]: print(f"  {c:40s} {cat_ms[c] / n / 1e3:7.2f}")
print(f"\ntop {TOP} kernel names by time a step:")
for name, b in sorted(busy.items(), key=lambda x: -x[1])[:TOP]:
    print(f"  {b / n / 1e3:7.3f} ms  x{cnt[name] / n:6.1f}/step  p50 {md(durs[name]):8.1f} us  {name[:110]}")
