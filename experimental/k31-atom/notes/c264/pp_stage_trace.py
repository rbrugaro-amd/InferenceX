"""pp_stage_trace.py <dir with ppN_rank_0/>: per PP stage of the prefill (1 s window): GPU busy share (union of
kernels), kernel count, top kernels; host side: top CPU ops / annotations by inclusive time on the busiest thread."""
import collections, glob, gzip, json, os, re, statistics, sys
for d in sorted(glob.glob(os.path.join(sys.argv[1], "pp*_rank_0")), key=lambda p: int(re.search(r"pp(\d+)", p)[1])):
    f = sorted(glob.glob(d + "/*.json.gz"))[-1]
    ev = json.load(gzip.open(f))["traceEvents"]
    K = sorted((e["ts"], e["dur"], e["name"]) for e in ev if e.get("cat") == "kernel" and "dur" in e)
    if not K: print(os.path.basename(d), "no kernels"); continue
    t0 = min(e["ts"] for e in ev if "ts" in e and e.get("ph") == "X"); t1 = max(e["ts"] + e.get("dur", 0) for e in ev if "ts" in e and e.get("ph") == "X")
    u = 0; cs, ce = K[0][0], K[0][0] + K[0][1]
    for s, du, _ in K[1:]:
        if s > ce: u += ce - cs; cs, ce = s, s + du
        else: ce = max(ce, s + du)
    u += ce - cs
    by = collections.Counter(); [by.__setitem__(n, by[n] + du) for _, du, n in K]
    cats = collections.Counter(e.get("cat") for e in ev)
    cpu = collections.Counter(); tidt = collections.Counter()
    for e in ev:
        if e.get("cat") in ("cpu_op", "user_annotation", "python_function") and "dur" in e:
            tidt[e.get("tid")] += e["dur"]
    main = tidt.most_common(1)[0][0] if tidt else None
    for e in ev:
        if e.get("cat") in ("user_annotation",) and "dur" in e:
            cpu[e["name"][:60]] += e["dur"]
    W = (t1 - t0)
    print(f"== {os.path.basename(d)}: window {W/1e3:.0f} ms, GPU busy {u/W:.1%} ({len(K)} kernels), cats {dict(cats.most_common(6))}")
    print("   top kernels ms:", ", ".join(f"{n[:40]} {t/1e3:.1f}" for n, t in by.most_common(5)))
    if cpu: print("   annotations ms:", ", ".join(f"{n} {t/1e3:.1f}" for n, t in cpu.most_common(8)))
