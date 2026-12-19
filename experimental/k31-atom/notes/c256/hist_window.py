"""hist_window.py <metrics dir> <role> <HHMMSS from> <HHMMSS to>: diff two /metrics snapshots taken by scrape_c384.sh
and print each atom histogram (summed over labels) for that window: count, mean, approx p50/p90/p99 from buckets,
plus counter deltas for PD admission / LMCache / preemptions."""
import gzip, re, sys, glob, collections, os
d, role, a, b = sys.argv[1:5]
def snap(t):
    f = min(glob.glob(f"{d}/*_{role}.prom.gz"), key=lambda p: abs(int(os.path.basename(p)[:6]) - int(t)))
    S = collections.defaultdict(float)
    for line in gzip.open(f, "rt"):
        m = re.match(r"([a-zA-Z_:]+)(\{[^}]*\})? ([0-9.eE+-]+|NaN)$", line.strip())
        if not m or m[3] == "NaN": continue
        lab = dict(re.findall(r'(\w+)="([^"]*)"', m[2] or ""))
        key = (m[1], lab.get("le", ""), lab.get("reason", lab.get("limit", lab.get("state", ""))))
        S[key] += float(m[3])
    return os.path.basename(f)[:6], S
ta, A = snap(a); tb, B = snap(b)
print(f"{role}: window {ta} -> {tb}")
names = sorted({k[0][:-7] for k in B if k[0].endswith("_bucket") and k[0].startswith("atom:")})
for n in names:
    cnt = B[(n + "_count", "", "")] - A[(n + "_count", "", "")]; sm = B[(n + "_sum", "", "")] - A[(n + "_sum", "", "")]
    if cnt <= 0: continue
    bk = sorted(((float(k[1]) if k[1] != "+Inf" else float("inf")), B[k] - A.get(k, 0)) for k in B if k[0] == n + "_bucket")
    def pct(f):
        for le, c in bk:
            if c >= f * cnt: return le
    print(f"  {n:42s} n={cnt:8.0f} mean {sm/cnt:10.3f}  p50<= {pct(.5):<8g} p90<= {pct(.9):<8g} p99<= {pct(.99):<8g}")
for k in sorted(B):
    if any(s in k[0] for s in ("pd_admission_deferred", "preemptions", "lmcache_load", "lmcache_loaded", "requests_finished", "prompt_tokens_total", "generation_tokens_total", "lmcache_saved")) and not k[1]:
        dv = B[k] - A.get(k, 0)
        if dv: print(f"  {k[0]:42s} {k[2]:12s} +{dv:,.0f}")
