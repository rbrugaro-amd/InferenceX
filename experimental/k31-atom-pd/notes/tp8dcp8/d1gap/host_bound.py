#!/usr/bin/env python3
"""host_bound.py <extract.pkl> [label]: per ATOM prefill step, host vs GPU. Host = CPU durations of ATOM::prepare_model
and ATOM::run_model on the main thread (the run_model that launched the step); kernels launched in the step; GPU
forward span; collective-kernel time in the forward; non-collective GPU busy in the forward ('compute'). If the host
launch time >= compute, the step is host-paced and rank 0 waits in collectives for the slowest rank's launches.
Stdlib only."""
import bisect, collections, pickle, re, sys
d = pickle.load(open(sys.argv[1], "rb")); lab = sys.argv[2] if len(sys.argv) > 2 else ""
COLL = re.compile(r"allreduce|cross_device|twoshot|oneshot|quick|reduce_scatter|allgather|all_gather|nccl|rccl|all_to_all|_pull_ag|_push_rs|barrier|_peer_shard|dcp8_context", re.I)
fw = sorted(x for x in d["gua"] if x[4] == 3 and x[2].startswith("prefill["))
ua = sorted(d["ua"]); mt = collections.Counter(x[4] for x in ua if x[2] == "ATOM::run_model").most_common(1)[0][0]
rm = [x for x in ua if x[4] == mt and x[2] == "ATOM::run_model"]
fwd = [x for x in ua if x[4] == mt and x[2].startswith("ATOM::forward")]
rt = sorted(d["rt"]); rts = [x[0] for x in rt]
kern = sorted(d["kern"]); kts = [k[0] for k in kern]
print(lab, "step tok reqs | host run_model ms | launches | GPU fwd span | coll ms | compute ms | host-paced?")
for i, f in enumerate(fw):
    s0, s1 = f[0], f[0] + f[1]
    ks = kern[bisect.bisect_left(kts, s0):bisect.bisect_left(kts, s1)]
    coll = sum(k[1] for k in ks if COLL.search(k[2])); busy = sum(k[1] for k in ks if not COLL.search(k[2]))
    # the run_model whose launches produced this forward: the one with most runtime launches correlating to ks
    cor = set(k[5] for k in ks)
    best = None
    for r in rm:
        lo = bisect.bisect_left(rts, r[0]); hi = bisect.bisect_left(rts, r[0] + r[1])
        nl = sum(1 for x in rt[lo:hi] if x[5] in cor)
        if nl and (best is None or nl > best[1]):
            best = (r, nl, hi - lo)
    m = re.match(r"prefill\[bs=(\d+) tok=(\d+)", f[2])
    if best:
        r, nl, nall = best
        hp = "HOST" if r[1] / 1e3 > busy / 1e3 + 20 else "gpu"
        print(f"{lab} {i:2d} {m.group(2):>5} {m.group(1)} | {r[1]/1e3:7.1f} | {nall:5d} | {f[1]/1e3:6.1f} | {coll/1e3:6.1f} | {busy/1e3:6.1f} | {hp}")
