# mbt16k_sim.py <server.log> <HH:MM:SS start> <HH:MM:SS end>: replay D1b STEP-PROF steps under a 16K budget (scenarios in NEXT_RUN_PREFILL_2026-12-12.md item 1).
import re, sys
log, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
sp = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\] \[STEP-PROF\] .*?step=(\d+) reqs=(\d+) toks=(\d+) final=(\d+) fin=(\d+) .*?step_ms=([\d.]+) gap_ms=([\d.]+)")
sb = re.compile(r"^\[atom (\d\d:\d\d:\d\d)\] Scheduled prefill batch: (\d+) reqs, (\d+) new tokens \(done: \[([^\]]*)\], new: \[([^\]]*)\]\), req_ids: \(([^)]*)\)")
S = []; last = None; matched = 0
with open(log, "rb") as f:
    for raw in f:
        if b"STEP-PROF" not in raw and b"Scheduled prefill" not in raw:
            continue
        line = raw.decode("utf-8", "replace")
        m = sb.match(line)
        if m:
            ids = [int(x) for x in m.group(6).replace(" ", "").split(",") if x]
            new = [int(x) for x in m.group(5).replace(" ", "").split(",") if x]
            done = [int(x) for x in m.group(4).replace(" ", "").split(",") if x]
            last = (int(m.group(3)), ids, new, done); continue
        m = sp.match(line)
        if not m or not (t0 <= m.group(1) < t1):
            continue
        toks = int(m.group(4)); b = last if last and last[0] == toks else None
        matched += b is not None
        S.append(dict(toks=toks, reqs=int(m.group(3)), fin=int(m.group(6)), ms=float(m.group(7)), gap=float(m.group(8)),
                      ids=set(b[1]) if b else None, new=b[2] if b else None, done=b[3] if b else None))
n = len(S); busy = sum(s["ms"] for s in S) / 1e3; wall = 0
h = lambda x: int(x[:2]) * 3600 + int(x[3:5]) * 60 + int(x[6:])
wall = h(t1) - h(t0)
BB = 7936
bb = [s for s in S if s["toks"] >= BB]
print(f"steps {n} (sched-line matched {matched}), wall {wall}s, busy {busy:.0f}s ({busy / wall * 100:.1f}%), toks {sum(s['toks'] for s in S)}")
for lo, hi in ((0, 1500), (1500, 4096), (4096, 7936), (7936, 99999)):
    g = [s for s in S if lo <= s["toks"] < hi]
    print(f"  toks [{lo},{hi}): {len(g)} steps ({len(g) / n * 100:.1f}%), {sum(s['ms'] for s in g) / 1e3:.0f}s ({sum(s['ms'] for s in g) / 1e3 / busy * 100:.1f}%), mean {sum(s['ms'] for s in g) / max(len(g), 1):.0f} ms, mean toks {sum(s['toks'] for s in g) / max(len(g), 1):.0f}")
# linear fit ms = a + b*toks + c*fin over steps >= 4096 tokens (GPU-bound region)
F = [s for s in S if s["toks"] >= 4096]
X = [(1.0, s["toks"], s["fin"]) for s in F]; Y = [s["ms"] for s in F]
A = [[sum(x[i] * x[j] for x in X) for j in range(3)] for i in range(3)]; v = [sum(x[i] * y for x, y in zip(X, Y)) for i in range(3)]
for i in range(3):  # gauss
    for k in range(i + 1, 3):
        r = A[k][i] / A[i][i]; A[k] = [a - r * b for a, b in zip(A[k], A[i])]; v[k] -= r * v[i]
c = [0.0] * 3
for i in (2, 1, 0):
    c[i] = (v[i] - sum(A[i][j] * c[j] for j in range(i + 1, 3))) / A[i][i]
a, b, cf = c
print(f"fit (toks>=4096, n={len(F)}): ms = {a:.0f} + {b * 1e3:.1f} us/tok * toks + {cf:.0f} * fin")
# budget-bound followed by what?
nxt_cont = sum(1 for i in range(n - 1) if S[i]["toks"] >= BB and S[i]["ids"] is not None and S[i + 1]["ids"] is not None and S[i + 1]["ids"] <= S[i]["ids"] and S[i + 1]["gap"] < 30)
print(f"budget-bound steps {len(bb)} ({len(bb) / n * 100:.1f}%); next step a pure continuation: {nxt_cont}")

fullS=[x for x in S if x["toks"]>=BB]
af=sum(x["fin"] for x in fullS)/len(fullS); am=sum(x["ms"] for x in fullS)/len(fullS); at=sum(x["toks"] for x in fullS)/len(fullS)
FIN=47.0
m8=(am-FIN*af)/at
print(f"full steps: mean {am:.0f} ms, {at:.0f} tok, fin {af:.2f}; per-token m8 = {m8*1e3:.1f} us/tok (after {FIN:.0f} ms/fin)")
def sim(mode, cap, ratio):
    groups=[]; G=None
    for x in S:
        ok = G is not None and x["gap"] < 30 and G["T"] + x["toks"] <= cap
        if ok and mode != "B":
            ok = G["lastBB"]
            if ok and mode == "L":
                ok = x["ids"] is not None and G["lastids"] is not None and x["ids"] <= G["lastids"]
        if ok:
            G["T"]+=x["toks"]; G["fin"]+=x["fin"]; G["k"]+=1; G["lastBB"]=x["toks"]>=BB; G["lastids"]=x["ids"]
        else:
            G=dict(T=x["toks"],fin=x["fin"],k=1,ms=x["ms"],lastBB=x["toks"]>=BB,lastids=x["ids"]); groups.append(G)
    new=sum(g["ms"] if g["k"]==1 else max(300.0, m8*ratio*g["T"]) + FIN*g["fin"] for g in groups)/1e3
    return len(groups), new, sum(1 for g in groups if g["T"]>=12000), sum(g["T"] for g in groups if g["k"]>1)
for cap in (16384, 18432):
  for mode in ("L","E","B"):
    for ratio in (1.0, 0.9, 0.8):
        g,new,big,mt=sim(mode,cap,ratio); sv=busy-new
        print(f"cap {cap} {mode} per-tok x{ratio}: steps {n}->{g} ({(n-g)/n*100:.0f}% fewer, {big}>=12K), busy {busy:.0f}->{new:.0f}s, saved {sv:.0f}s = {sv/busy*100:.1f}% busy, {sv*3600/wall:.0f}s/h")
