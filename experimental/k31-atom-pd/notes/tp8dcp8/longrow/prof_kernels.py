#!/usr/bin/env python3
"""prof_kernels.py <extract.pkl> [<extract.pkl> ...]: per decode step (GPU `decode[...]` annotation on the compute
stream) the time of the DCP indexer kernels (logits, local top-k, merge), the sparse MLA and the replay span; medians
over the steps of each batch size, hot (indexer logits > HOT_LOGITS_US, default 38 us a layer: a very long request is
in the batch) and cold apart. Stdlib only (pickles from notes/tp8dcp8/pdgap/extract.py)."""
import bisect, collections, pickle, re, statistics, sys

PAT = {
    "topk": re.compile(r"radix_topk_one_block_decode|topk_per_row_decode"),
    "logits": re.compile(r"paged_mqa_logits"),
    "merge": re.compile(r"select_kernel"),
    "mla": re.compile(r"^mla_|mla_a8w8"),
}
for path in sys.argv[1:]:
    d = pickle.load(open(path, "rb"))
    kern = sorted(d["kern"]); kts = [k[0] for k in kern]
    dec = [x for x in sorted(d["gua"]) if x[2].startswith("decode[")]
    main = collections.Counter(x[4] for x in dec).most_common(1)[0][0] if dec else None
    dec = [x for x in dec if x[4] == main]
    by_b = collections.defaultdict(list)
    names = collections.Counter()
    for a in dec:
        m = re.search(r"bs=(\d+)", a[2]); b = int(m.group(1)) if m else -1
        lo = bisect.bisect_left(kts, a[0]); hi = bisect.bisect_left(kts, a[0] + a[1])
        row = {"span_ms": a[1] / 1e3}
        for key, pat in PAT.items():
            ks = [k for k in kern[lo:hi] if pat.search(re.sub(r"^void ", "", k[2]))]
            row[key + "_ms"] = sum(k[1] for k in ks) / 1e3
            row[key + "_n"] = len(ks)
            row[key + "_us_med"] = statistics.median([k[1] for k in ks]) if ks else 0.0
            if key == "topk":
                names.update(k[2][:80] for k in ks)
        # a step holding a very long request: its indexer logits run ~2x (R7: 26 -> 51 us a layer)
        hot = row["logits_us_med"] > float(__import__("os").environ.get("HOT_LOGITS_US", "38"))
        by_b[(b, "hot" if hot else "cold")].append(row)
    print(path)
    print("  top-k kernels:", dict(names))
    for b in sorted(by_b):
        rows = by_b[b]
        med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        print(f"  B={b[0]:2d} {b[1]:4s} steps={len(rows):3d} span {med['span_ms']:.2f} ms | " + " | ".join(
            f"{k} {med[k + '_ms']:.2f} ms ({med[k + '_n']:.0f}x {med[k + '_us_med']:.1f} us)" for k in PAT))
