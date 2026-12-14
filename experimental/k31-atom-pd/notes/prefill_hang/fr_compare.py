#!/usr/bin/env python3
"""Compare the NCCL flight-recorder dumps of all TP ranks (torch FR format 2.x, plain pickle; no torch needed).

usage: python3 -I fr_compare.py <dir with nccl_trace_rank_{0..7}> [context=40]
Prints per-rank pg_status, the first divergence (op/size/dtype/order) across ranks, the ops around the first
not-completed collective with their state and top ATOM frame, and the per-forward segmentation (broadcast = step end).
"""
import pickle, sys

d = sys.argv[1]; ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 40
R = []
r = 0
while True:
    try:
        R.append(pickle.load(open(f"{d}/nccl_trace_rank_{r}", "rb"))); r += 1
    except FileNotFoundError:
        break
W = len(R)
idx = [{x["collective_seq_id"]: x for x in t["entries"]} for t in R]
for r, t in enumerate(R):
    print("rank", r, "pg_status", t["pg_status"])
key = lambda x: (x["profiling_name"], x["process_group"], tuple(map(tuple, x["input_sizes"])),
                 tuple(map(tuple, x["output_sizes"])), tuple(x["input_dtypes"]))
common = sorted(set.intersection(*[set(i) for i in idx]))
div = [s for s in common if len({key(idx[r][s]) for r in range(W)}) > 1]
print("seqs compared", common[0], "..", common[-1], "divergent:", div[:5] or "none")
hung = min(s for s in common if any(idx[r][s]["state"] != "completed" for r in range(W)))
def atom_frame(x):
    for f in x["frames"]:
        if "/ATOM/" in f["filename"] or "aiter" in f["filename"]:
            return f"{f['filename'].split('/app/')[-1]}:{f['line']} {f['name']}"
    return ""
for s in range(max(common[0], hung - ctx), min(common[-1], hung + 12) + 1):
    x = idx[0][s]
    states = "".join(idx[r][s]["state"][0] for r in range(W))
    print(f"{s} {x['profiling_name']:24s} in={x['input_sizes']} {x['input_dtypes'][0]:14s} states={states} "
          f"{'<-- first not completed' if s == hung else ''} {atom_frame(x)}")
seg, cur = [], []
for x in R[0]["entries"]:
    cur.append(x)
    if x["profiling_name"] == "nccl:broadcast":
        seg.append(cur); cur = []
seg.append(cur)
for c in seg:
    if c:
        print("segment", c[0]["collective_seq_id"], "-", c[-1]["collective_seq_id"], "ops", len(c),
              "a2a", sum(1 for x in c if x["profiling_name"] == "nccl:all_to_all"))
