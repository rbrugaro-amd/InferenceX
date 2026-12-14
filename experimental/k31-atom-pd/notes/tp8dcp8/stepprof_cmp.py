# stepprof_cmp.py <server.log> <HH:MM start> <HH:MM end>: summarize prefill [STEP-PROF] lines in a wall-clock window.
import re, sys
log, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
pat = re.compile(r"^\[atom (\d\d:\d\d):\d\d\] \[STEP-PROF\] .*?reqs=(\d+) toks=(\d+) final=(\d+) fin=(\d+) .*?fwd_ms=([\d.]+) .*?step_ms=([\d.]+) gap_ms=([\d.]+)")
S = []
for line in open(log, errors="replace"):
    m = pat.match(line)
    if m and t0 <= m.group(1) < t1:
        S.append([m.group(1)] + [float(x) for x in m.groups()[1:]])
n = len(S); toks = sum(s[2] for s in S); step = sum(s[6] for s in S); gap = sum(s[7] for s in S); fwd = sum(s[5] for s in S)
wall = (int(t1[:2]) * 60 + int(t1[3:]) - int(t0[:2]) * 60 - int(t0[3:])) * 60e3
big = [s for s in S if s[2] >= 6000]
print(f"{log.split('/')[0][:40]}: steps {n}, toks {toks:.0f} ({toks / wall * 1e3:.0f}/s), busy {(step) / wall * 100:.1f}% of wall, "
      f"gap {gap / wall * 100:.1f}%, mean toks/step {toks / max(n, 1):.0f}, fwd ms per 1K toks {fwd / toks * 1e3:.2f}, "
      f"big steps (>=6K) {len(big)} fwd/1K {sum(s[5] for s in big) / max(sum(s[2] for s in big), 1) * 1e3:.2f}, "
      f"finishing reqs {sum(s[4] for s in S):.0f}")
