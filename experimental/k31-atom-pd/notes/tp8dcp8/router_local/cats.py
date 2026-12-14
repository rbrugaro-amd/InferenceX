# cats.py <run_dir>...: median per-category ms of steady 8K steps (rank 0), via rowtail_breakdown's regex patch
import glob, json, os, statistics, sys, tempfile
sys.path.insert(0, "/shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/rowtail_comm")
import rowtail_breakdown as rb  # noqa
tb = rb.tb
runs = {}
for d in sys.argv[1:]:
    tr = sorted(glob.glob(f"{d}/solo0/torch_prof/rank_0/*.json.gz"))[-1]
    out = tempfile.mktemp(suffix=".json")
    so = sys.stdout; sys.stdout = open(os.devnull, "w")
    try: tb.main(tr, out)
    finally: sys.stdout = so
    res = json.load(open(out)); steps = res["steps"][2:]
    med = statistics.median(s["gpu_span_ms"] for s in steps)
    st = [s for s in steps if abs(s["gpu_span_ms"] - med) < 0.3 * med]
    cats = sorted({k for s in st for k in s["cat_ms"]})
    runs[os.path.basename(d)[-28:]] = {"span": statistics.median(s["gpu_span_ms"] for s in st), **{c: statistics.median(s["cat_ms"].get(c, 0) for s in st) for c in cats}}
    runs[os.path.basename(d)[-28:]]["_top"] = res["top_kernels"][:0]
names = list(runs); allc = sorted({c for r in runs.values() for c in r if c != "_top"})
print("category".ljust(40) + "".join(n[-20:].rjust(22) for n in names))
for c in allc:
    print(c[:40].ljust(40) + "".join(f"{runs[n].get(c, 0):22.1f}" for n in names))
