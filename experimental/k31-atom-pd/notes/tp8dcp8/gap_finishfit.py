import re, sys, numpy as np
from collections import defaultdict
L = sys.argv[1]
R_T = re.compile(r"^\[atom (\d\d):(\d\d):(\d\d)\] (.*)")
R_ARR = re.compile(r"Request (\d+) arrived, input tokens: (\d+)")
R_SCH = re.compile(r"Scheduled prefill batch: (\d+) reqs, (\d+) new tokens \(done: \[([\d, ]*)\], new: \[([\d, ]*)\]\), req_ids: \(([\d, ]*)\)")
isl = {}; st = []
for l in open(L, errors="replace"):
    m = R_T.match(l)
    if not m: continue
    t = int(m[1])*3600+int(m[2])*60+int(m[3]); b = m[4]
    if (a := R_ARR.match(b)): isl[int(a[1])] = int(a[2]); continue
    if (a := R_SCH.match(b)):
        done = [int(x) for x in a[3].split(",")]; new = [int(x) for x in a[4].split(",")]; ids = [int(x) for x in a[5].split(",") if x.strip()]
        st.append((t, ids, done, new))
T0 = 2*3600+16*60+2; T1 = T0+3600
rows = []
for i in range(len(st)-1):
    t, ids, done, new = st[i]
    if not (T0 <= t < T1): continue
    d = st[i+1][0]-t
    if d > 5: continue
    fin = sum(1 for r, a, n in zip(ids, done, new) if a+n >= isl.get(r, 1 << 40) - 1)
    att = sum(n*(a+n/2) for a, n in zip(done, new))/1e9
    rows.append((d, sum(new), att, len(ids), fin, max(a+n for a, n in zip(done, new))))
A = np.array([[1, r[1]/8192, r[2], r[3], r[4]] for r in rows]); y = np.array([r[0] for r in rows])
c, *_ = np.linalg.lstsq(A, y, rcond=None)
print("fit dt = a + b*tok8k + c*att + d*nreq + e*nfinish:", np.round(c, 4), "n", len(y), "mean dt", y.mean())
print("finish-steps share:", np.mean([r[4] > 0 for r in rows]), "mean nfinish/step", np.mean([r[4] for r in rows]))
g = defaultdict(list)
for r in rows: g[(min(r[4], 4), r[1] >= 7900)].append(r[0])
print("dt by (n finishing, full chunk):", {k: (len(v), round(float(np.mean(v)), 3)) for k, v in sorted(g.items())})
tot = sum(y); fin_cost = c[4]*sum(r[4] for r in rows); req_cost = c[3]*sum(r[3] for r in rows)
print(f"sum dt {tot:.0f}s; attributable to finishing requests {fin_cost:.0f}s ({fin_cost/tot:.1%}); per-req-in-batch {req_cost:.0f}s; ctx term {c[2]*sum(r[2] for r in rows):.0f}s; ctx term share {c[2]*sum(r[2] for r in rows)/tot:.1%}")
