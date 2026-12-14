import re, sys, numpy as np, datetime as dt
from collections import defaultdict
L = sys.argv[1]
R_SCH = re.compile(r"^\[atom (\d\d):(\d\d):(\d\d)\] Scheduled prefill batch: (\d+) reqs, (\d+) new tokens \(done: \[([\d, ]*)\], new: \[([\d, ]*)\]")
st = []
for l in open(L, errors="replace"):
    m = R_SCH.match(l)
    if m:
        t = int(m[1])*3600+int(m[2])*60+int(m[3])
        done = [int(x) for x in m[6].split(",")]; new = [int(x) for x in m[7].split(",")]
        st.append((t, done, new))
T0 = 2*3600+16*60+2; T1 = T0+3600
X=[];Y=[];rows=[]
for i in range(len(st)-1):
    t, done, new = st[i]
    if not (T0 <= t < T1): continue
    d = st[i+1][0]-t
    if d > 5: continue
    ntok = sum(new); att = sum(n*(a+n/2) for a, n in zip(done, new))/1e9
    rows.append((d, ntok, att, len(new), max(a+n for a,n in zip(done,new))))
A = np.array([[1, r[2], r[3]] for r in rows if r[1] >= 7900]); y = np.array([r[0] for r in rows if r[1] >= 7900])
c, *_ = np.linalg.lstsq(A, y, rcond=None); print("full steps n", len(y), "fit a + b*att(1e9 tok*ctx) + c*nreq:", c, "mean", y.mean())
# by nreq for full steps with small context
for lo, hi in ((0, 65536), (65536, 262144), (262144, 2_000_000)):
    g = defaultdict(list)
    for r in rows:
        if r[1] >= 7900 and lo <= r[4] < hi: g[r[3]].append(r[0])
    print(f"ctx {lo//1024}-{hi//1024}K", {k: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(g.items()) if len(v) >= 20})
# single-request full steps vs context
g = defaultdict(list)
for r in rows:
    if r[3] == 1 and r[1] >= 8000: g[min(r[4]//131072, 6)].append(r[0])
print("1-req 8K steps by ctx/128K:", {k*128: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(g.items())})
g = defaultdict(list)
for r in rows:
    if r[3] == 1 and r[4] < 262144: g[min(r[1]//1024, 8)].append(r[0])
print("1-req steps ctx<256K by new tokens (K):", {k: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(g.items())})
g = defaultdict(list)
for r in rows:
    if r[4] < 262144: g[(min(r[1]//2048, 4), min(r[3], 4))].append(r[0])
print("ctx<256K by (tok/2K, nreq):", {k: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(g.items()) if len(v) >= 15})
