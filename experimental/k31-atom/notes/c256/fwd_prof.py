"""fwd_prof.py <prefill server.log> <t0 epoch> <t1 epoch>: per-PP-stage forward profile from [FWD-PROF] (ATOM_STEP_PROFILE=1).
Stage = order of a forward id's lines by t (each of the 8 stages logs every forward once). GPU busy share, host vs
GPU time per forward, GPU time vs batch tokens, final-chunk host prep."""
import re, sys, collections, statistics as st
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
by = collections.defaultdict(list)
pat = re.compile(r"\[FWD-PROF\] t=([\d.]+) fwd=(\d+) reqs=(\d+) toks=(\d+) final=(\d+) .*?prep_ms=([\d.]+) run_ms=([\d.]+).*?host_ms=([\d.]+) gpu_ms=([\d.]+) gpu_idle_before_ms=([\d.]+)")
for line in open(sys.argv[1], errors="replace"):
    m = pat.search(line)
    if m and t0 <= float(m[1]) < t1:
        by[int(m[2])].append(tuple(float(x) for x in m.groups()))
S = collections.defaultdict(list)
for f, v in by.items():
    if len(v) != 8: continue
    for i, x in enumerate(sorted(v)): S[i].append(x)
T = t1 - t0
print(f"forwards with all 8 stages: {len(S[0])} in {T:.0f} s = {len(S[0])/T:.2f}/s")
print("stage  gpu busy  gpu_ms mean  host_ms mean  prep_ms(final) prep_ms(mid)  gpu idle before")
for i in range(8):
    v = S[i]
    fin = [x[5] for x in v if x[4] > 0]; mid = [x[5] for x in v if x[4] == 0]
    print(f"  {i}   {sum(x[8] for x in v)/1000/T:6.1%}   {st.mean(x[8] for x in v):8.1f}   {st.mean(x[7] for x in v):9.1f}   {st.mean(fin) if fin else 0:10.1f}   {st.mean(mid) if mid else 0:8.1f}   {st.mean(x[9] for x in v):8.1f}")
v = [x for i in range(8) for x in S[i]]
for lo, hi in [(0, 1024), (1024, 2048), (2048, 4096), (4096, 7000), (7000, 9000)]:
    w = [x for x in v if lo <= x[3] < hi]
    if w: print(f"  toks [{lo},{hi}) share {len(w)/len(v):5.1%}: gpu_ms {st.mean(x[8] for x in w):6.1f}  host_ms {st.mean(x[7] for x in w):6.1f}")
