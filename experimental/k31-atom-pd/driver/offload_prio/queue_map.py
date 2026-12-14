#!/usr/bin/env python3
"""queue_map.py <kernel_trace.csv>: dispatches per (kernel class, Queue_Id[, Stream_Id]) from a rocprofv3 kernel trace.
Kernel classes: pack = index_select gather (the offload pack), gemm = everything matmul-like, other."""
import collections, csv, sys

rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    sys.exit("empty trace")
qcol = next((c for c in rows[0] if c.lower() in ("queue_id", "queueid", "queue-id")), None)
scol = next((c for c in rows[0] if c.lower() in ("stream_id", "streamid")), None)
kcol = next(c for c in rows[0] if c.lower() in ("kernel_name", "kernelname", "name"))
print(f"columns: queue={qcol} stream={scol} kernel={kcol}; dispatches={len(rows)}")


def klass(name):
    n = name.lower()
    if "indexselect" in n or "index_select" in n:
        return "pack"
    if "cijk" in n or "gemm" in n or "matmul" in n or "hipblaslt" in n:
        return "gemm"
    return "other"


cnt = collections.Counter((klass(r[kcol]), r.get(qcol), r.get(scol) if scol else None) for r in rows)
for (k, q, s), n in sorted(cnt.items(), key=lambda x: (x[0][0], str(x[0][1]), str(x[0][2]))):
    print(f"{k:6s} queue={q} stream={s} dispatches={n}")
pq = {q for (k, q, _), _n in cnt.items() if k == "pack"}
gq = {q for (k, q, _), _n in cnt.items() if k == "gemm"}
print(f"pack queues {sorted(map(str, pq))}; gemm queues {sorted(map(str, gq))}; shared: {sorted(map(str, pq & gq)) or 'none'}")
