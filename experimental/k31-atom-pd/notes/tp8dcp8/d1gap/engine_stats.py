#!/usr/bin/env python3
"""engine_stats.py <server.log> <HH:MM> <HH:MM> [label]: Engine-line (10 s) stats of one ATOM or vLLM server between two
clock times (same day or wrapping midnight): mean Running / Waiting, gen and prompt tok/s, the share of samples with
Running == 0 (decode idle, waiting for work) and with Running <= 2, and the implied per-request inter-token time
running / gen_tok_s (a decode's ITL including its idle). Stdlib only."""
import re, statistics, sys

RX = re.compile(r"(\d\d):(\d\d):(\d\d)\S*\]? .*Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation "
                r"throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs")


def sec(hm):
    h, m = hm.split(":")
    return int(h) * 3600 + int(m) * 60


def main(path, t0, t1, label=""):
    a, b = sec(t0), sec(t1)
    rows = []
    for line in open(path, errors="replace"):
        if "Engine 000" not in line:
            continue
        m = RX.search(line)
        if not m:
            continue
        t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        ok = a <= t < b if a < b else (t >= a or t < b)
        if ok:
            rows.append(tuple(float(x) for x in m.groups()[3:]))
    if not rows:
        print(label, "no rows"); return
    pr, gen, run, wait = zip(*rows)
    n = len(rows); mr = statistics.mean(run); mg = statistics.mean(gen)
    print(f"{label}: n={n} running {mr:.2f} waiting {statistics.mean(wait):.2f} gen {mg:.0f} tok/s prompt "
          f"{statistics.mean(pr):.0f} tok/s | running==0 {100 * sum(r == 0 for r in run) / n:.1f}% <=2 "
          f"{100 * sum(r <= 2 for r in run) / n:.1f}% | running/gen {1e3 * mr / mg:.2f} ms/token/request")


if __name__ == "__main__":
    main(*sys.argv[1:])
