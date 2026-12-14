#!/usr/bin/env python3
"""trace_check.py <torch_prof dir>...: per trace file, size and the GPU work it recorded. A usable trace for the
kernel-by-kernel comparison has many "kernel" events with real names (not only CPU ops / runtime calls); a CPU-only
trace (rocprofiler-sdk never registered, see VLLM_ROCM_PROMOTE_TORCH_SYMBOLS) has none. Reads one rank-0 file fully per
directory (the others only by size), prints the top kernels by total time. Run on a node, not the login node."""

import collections
import glob
import gzip
import json
import os
import sys

ok = True
for d in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(d, "**", "*.pt.trace.json*"), recursive=True))
    print(f"== {d}: {len(files)} trace files, {sum(os.path.getsize(f) for f in files) / 2**20:.1f} MiB")
    for f in files:
        print(f"   {os.path.getsize(f) / 2**20:8.1f} MiB  {os.path.relpath(f, d)}")
    if not files:
        ok = False
        continue
    pick = [f for f in files if "rank0" in f or "rank_0" in f or "TP0" in f] or files
    f = pick[0]
    opener = gzip.open if f.endswith(".gz") else open
    with opener(f, "rt") as fh:
        events = json.load(fh).get("traceEvents", [])
    cats = collections.Counter(e.get("cat", "?") for e in events)
    kern = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    by_name = collections.Counter()
    for e in kern:
        by_name[e.get("name", "?")] += e.get("dur", 0)
    span = (max(e["ts"] + e.get("dur", 0) for e in kern) - min(e["ts"] for e in kern)) / 1e6 if kern else 0
    print(f"   {os.path.basename(f)}: {len(events)} events; categories {dict(cats.most_common(8))}")
    print(f"   GPU events {len(kern)} over {span:.1f} s, {len(by_name)} distinct names; top by time:")
    for name, dur in by_name.most_common(15):
        print(f"     {dur / 1e3:10.1f} ms  {name[:150]}")
    if len([e for e in kern if e.get("cat") == "kernel"]) < 100:
        ok = False
print("RESULT", "PASS: GPU kernels with names recorded" if ok else "FAIL: missing traces or no GPU kernel events")
