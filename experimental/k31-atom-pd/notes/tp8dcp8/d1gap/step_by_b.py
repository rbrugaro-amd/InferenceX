#!/usr/bin/env python3
"""step_by_b.py <AL> <HH:MM> <HH:MM> <label>=<server.log>[,<server.log>] ...: unprofiled decode step time by batch from
10 s Engine lines: step_ms = 1000 x Running x AL / gen_tok_s for samples whose Running did not change from the previous
sample (steady batch), bucketed by Running. AL = mean accepted tokens a step (3.36 both engines here). Stdlib only."""
import collections, re, statistics, sys
RX = re.compile(r"(\d\d):(\d\d):(\d\d).*Engine 000: Avg prompt throughput: [\d.]+ tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs")
AL = float(sys.argv[1]); a = sys.argv[2]; b = sys.argv[3]
res = {}
for spec in sys.argv[4:]:
    lab, paths = spec.split("=", 1); by = collections.defaultdict(list)
    for p in paths.split(","):
        prev = None
        for line in open(p, errors="replace"):
            if "Engine 000" not in line:
                continue
            m = RX.search(line)
            if not m:
                continue
            hm = f"{m.group(1)}:{m.group(2)}"
            if not (a <= hm < b):
                continue
            g = float(m.group(4)); r = int(m.group(5))
            if prev == r and r >= 4 and g > 100:
                by[r].append(1000 * r * AL / g)
            prev = r
    res[lab] = by
labs = list(res)
print("| Running B | " + " | ".join(f"{l} step ms (n)" for l in labs) + " |")
print("|---" + "|---:" * len(labs) + "|")
for B in range(4, 23):
    cells = []
    for l in labs:
        v = res[l].get(B, [])
        cells.append(f"{statistics.median(v):.1f} ({len(v)})" if len(v) >= 3 else "")
    if any(cells):
        print(f"| {B} | " + " | ".join(cells) + " |")
