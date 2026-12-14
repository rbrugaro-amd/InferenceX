"""Window deltas of ATOM prefill cumulative log counters (stdlib only).

usage: python3 -I atom_window.py <server.log> HH:MM:SS HH:MM:SS
Takes the last line at or before each bound for: [OFFLOAD-PERF] (both JSON
dicts), `state checkpoints:` and `[Cache Stats         ]`, and prints the
deltas.
"""
import json, re, sys

log, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
ts_re = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\]")
snap = {"perf": {}, "state": {}, "cache": {}}
at = {t0: None, t1: None}
cur = {"perf": None, "state": None, "cache": None}
first = {"perf": None, "state": None, "cache": None}
taken = {t0: {}, t1: {}}

def parse(line):
    if "[OFFLOAD-PERF]" in line:
        body = line.split("[OFFLOAD-PERF]", 1)[1]
        out = {}
        for part in body.split(" | "):
            out.update(json.loads(part))
        return "perf", out
    if "state checkpoints:" in line:
        body = line.split("state checkpoints:", 1)[1]
        return "state", {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", body)}
    if "[Cache Stats         ]" in line:
        m = re.search(r"Reqs: (\d+), Cached/Reusable: (\d+)/(\d+).*Unreachable: [\d.]+% of (\d+)", line)
        if m:
            r, c, u, f = map(int, m.groups())
            return "cache", {"reqs": r, "cached": c, "reusable": u, "full": f}
    return None, None

with open(log, errors="replace") as f:
    for line in f:
        m = ts_re.match(line)
        if not m:
            continue
        t = m.group(1)
        kind, val = parse(line)
        if kind is None:
            continue
        for bound in (t0, t1):
            if t <= bound:
                taken[bound][kind] = (t, val)

for kind in ("perf", "state", "cache"):
    a, b = taken[t0].get(kind), taken[t1].get(kind)
    if not a or not b:
        print(kind, "missing", a is None, b is None); continue
    print(f"== {kind}: {a[0]} -> {b[0]}")
    for k in b[1]:
        if isinstance(b[1][k], (int, float)) and isinstance(a[1].get(k), (int, float)):
            d = b[1][k] - a[1][k]
            if d:
                print(f"   {k:45s} {d:>14,}")
