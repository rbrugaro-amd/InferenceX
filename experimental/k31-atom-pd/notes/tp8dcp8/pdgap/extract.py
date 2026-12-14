#!/usr/bin/env python3
"""extract.py <trace.json.gz> <out.pkl>: streams a torch-profiler trace (one event object per indented block, so
no 600 MB json.load: the login node OOM-killed that) into a compact pickle of kernels, memcpys, runtime launches,
user / gpu annotations and cpu ops. Stdlib only."""
import gzip, json, pickle, sys
out = dict(kern=[], mem=[], rt=[], ua=[], gua=[], cpu=[])
names = {}
def nm(s):
    return names.setdefault(s, s)
buf = None
for line in gzip.open(sys.argv[1], "rt"):
    if buf is None:
        if line.startswith("  {"):
            buf = [line]
        continue
    buf.append(line)
    if line.startswith("  }"):
        s = "".join(buf).strip().rstrip(","); buf = None
        try:
            e = json.loads(s)
        except Exception:
            continue
        if e.get("ph") != "X":
            continue
        c = e.get("cat"); a = e.get("args", {})
        t = (e["ts"], e.get("dur", 0), nm(e["name"]), e.get("pid"), e.get("tid"), a.get("correlation"))
        if c == "kernel":
            out["kern"].append(t + (tuple(a.get("grid") or ()),))
        elif c in ("gpu_memcpy", "gpu_memset"):
            out["mem"].append(t + (a.get("bytes"), c))
        elif c == "cuda_runtime":
            out["rt"].append(t)
        elif c == "user_annotation":
            out["ua"].append(t)
        elif c == "gpu_user_annotation":
            out["gua"].append(t)
        elif c == "cpu_op":
            out["cpu"].append(t[:5])
pickle.dump(out, open(sys.argv[2], "wb"), protocol=4)
print({k: len(v) for k, v in out.items()})
