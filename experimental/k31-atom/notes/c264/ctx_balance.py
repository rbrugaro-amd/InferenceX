"""ctx_balance.py <metrics dir> <HHMMSS from> <HHMMSS to>: per decode DP rank (decode0's /metrics, ranks 0-7), mean
summed context per real forward (atom:decode_context_tokens) and mean rows (atom:decode_batch_size) over the window,
and the busiest / mean ratio, per window slice of ~5 min."""
import gzip, re, sys, glob, os, collections
d, a, b = sys.argv[1:4]
files = sorted(f for f in glob.glob(f"{d}/*_decode0.prom.gz") if a <= os.path.basename(f)[:6] <= b)
def snap(f):
    S = collections.defaultdict(float)
    for line in gzip.open(f, "rt"):
        m = re.match(r'atom:(decode_context_tokens|decode_batch_size)_(sum|count)\{([^}]*)\} ([0-9.eE+-]+)', line)
        if m:
            r = re.search(r'dp_rank="(\d+)"', m[3])[1]; S[(m[1], m[2], int(r))] += float(m[4])
    return S
step = max(1, len(files) // 6)
for i in range(0, len(files) - step, step):
    A, B = snap(files[i]), snap(files[i + step])
    ranks = sorted({k[2] for k in B})
    ctx = {r: (B[("decode_context_tokens", "sum", r)] - A[("decode_context_tokens", "sum", r)]) / max(1, B[("decode_context_tokens", "count", r)] - A[("decode_context_tokens", "count", r)]) for r in ranks}
    rows = {r: (B[("decode_batch_size", "sum", r)] - A[("decode_batch_size", "sum", r)]) / max(1, B[("decode_batch_size", "count", r)] - A[("decode_batch_size", "count", r)]) for r in ranks}
    m = sum(ctx.values()) / len(ctx)
    print(f"{os.path.basename(files[i])[:6]}-{os.path.basename(files[i+step])[:6]}  ctx/forward (K tok) " + " ".join(f"{ctx[r]/1e3:5.0f}" for r in ranks) + f"  max/mean {max(ctx.values())/m:4.2f}   rows " + " ".join(f"{rows[r]:4.1f}" for r in ranks))
