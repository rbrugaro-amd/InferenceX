#!/usr/bin/env python3
"""engine_lines.py <server.log> <HH:MM:SS from> <HH:MM:SS to> [exclude_from-exclude_to]: steady-state decode rate from the
10 s Engine lines (ATOM or vLLM format): mean generation tok/s, mean Running, the implied verify step
(mean Running x AL 3.363 / mean tok/s), and the per-line implied step at each Running value. Stdlib only."""
import collections, re, statistics, sys
AL = 3.363
log, t0, t1 = sys.argv[1:4]; ex = sys.argv[4].split("-") if len(sys.argv) > 4 else None
rx = re.compile(r"(\d\d:\d\d:\d\d).*Engine 000: .*generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+)")
tp = []; rn = []; wt = []; per = collections.defaultdict(list)
for line in open(log, errors="replace"):
    m = rx.search(line)
    if not m:
        continue
    t = m.group(1)
    if not (t0 <= t <= t1) or (ex and ex[0] <= t <= ex[1]):
        continue
    g, r, w = float(m.group(2)), int(m.group(3)), int(m.group(4))
    tp.append(g); rn.append(r); wt.append(w)
    if g > 100 and r > 0:
        per[r].append(r * AL / g * 1e3)
print(f"{log}: lines {len(tp)}, mean tok/s {statistics.mean(tp):.0f}, mean running {statistics.mean(rn):.2f}, mean waiting {statistics.mean(wt):.2f},"
      f" implied step {statistics.mean(rn) * AL / statistics.mean(tp) * 1e3:.1f} ms; running histogram {sorted(collections.Counter(rn).items())}")
for r in sorted(per):
    if len(per[r]) >= 3:
        print(f"  running {r:2d}: n {len(per[r]):3d}  implied step median {statistics.median(per[r]):.1f} ms")
