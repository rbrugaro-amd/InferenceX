#!/usr/bin/env python3
"""seq.py <extract.pkl> <anchor-substring> [nth] [before] [after]: kernel sequence around the nth match of an anchor
kernel (offset us from the anchor, duration us, stream, name). Stdlib only."""
import pickle, sys
d = pickle.load(open(sys.argv[1], "rb")); kern = sorted(d["kern"])
a = sys.argv[2]; nth = int(sys.argv[3]) if len(sys.argv) > 3 else 200
nb = int(sys.argv[4]) if len(sys.argv) > 4 else 12; na = int(sys.argv[5]) if len(sys.argv) > 5 else 30
idx = [i for i, k in enumerate(kern) if a in k[2]]
print(f"{len(idx)} matches of {a!r}; showing #{nth}")
i0 = idx[min(nth, len(idx) - 1)]; t0 = kern[i0][0]
for k in kern[max(0, i0 - nb): i0 + na]:
    print(f"{(k[0]-t0):9.1f} {k[1]:7.1f} s{k[4] if len(k) > 4 else '?'}  {k[2][:150]}")
