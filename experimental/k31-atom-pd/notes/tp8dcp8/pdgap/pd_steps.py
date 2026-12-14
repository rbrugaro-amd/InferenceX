#!/usr/bin/env python3
"""pd_steps.py <extract.pkl> <out.json> [label]: per decode step of an ATOM DSpark decode trace (pickle from extract.py),
from the GPU-side annotations on the compute stream (tid 3): batch d and padded graph size (decode[bs=d/pad ...]),
mono on/off (any atom::k3_mono_k2 kernel in the replay), GPU span of the verify replay, GPU period (replay start to next
replay start), the between-step GPU regions (draft_kv_ring, propose_dspark, postprocess, prepare_model) and the idle
time, per-category kernel ms inside the replay (all streams; categories as reprof_breakdown.py), and host-side CPU
times (ATOM::prepare_model / run_model / postprocess durations on the main thread). Stdlib only."""
import bisect, collections, json, pickle, re, statistics, sys
sys.path.insert(0, "/shared_nfs/rbrugaro/infx_k31_atom/driver/ppbench")
import trace_breakdown as tb  # noqa: E402

CATS = [("Mono K2", r"k3_mono_k2"), ("Mono K1", r"k3_mono_kda|k3_mono_k1"), ("Mono other", r"k3_mono|mono_step")] + tb.CATS
CRE = [(c, re.compile(r, re.I)) for c, r in CATS]
COMM = re.compile(tb.COMM.pattern + r"|quick_rs_ag|QuickReduceScatter|reduce_scatter|all_gather_reg|all_gather_unreg"
                  r"|cross_device|custom_ar|ReduceScatter|AllGather", re.I)
DCP_K = re.compile(r"allgather_vec<half|allgather_lastdim|nccl|rccl", re.I)
_cc = {}


def cat(n):
    c = _cc.get(n)
    if c is None:
        c = "Norm/quant/elementwise/misc"
        if re.search(r"k3_mono", n):
            c = [cn for cn, rx in CRE[:3] if rx.search(n)][0]
        elif COMM.search(n):
            c = "Comm: DCP gathers" if DCP_K.search(n) else "Comm: TP all-reduce / row tail"
        else:
            for cn, rx in CRE:
                if rx.search(n):
                    c = cn; break
        _cc[n] = c
    return c


def union(iv):
    iv = sorted(iv); busy = 0.0
    if not iv:
        return 0.0
    cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce:
            busy += ce - cs; cs, ce = s, e
        elif e > ce:
            ce = e
    return busy + ce - cs


def main(pkl, out, label=""):
    d = pickle.load(open(pkl, "rb"))
    kern = sorted(d["kern"]); kts = [k[0] for k in kern]
    mem = sorted(d["mem"])
    g3 = sorted(x for x in d["gua"] if x[4] == 3)
    dec = [x for x in g3 if x[2].startswith("decode[")]
    ua = sorted(x for x in d["ua"])
    main_tid = collections.Counter(x[4] for x in ua if x[2] == "ATOM::run_model").most_common(1)[0][0]
    cpu = collections.defaultdict(list)
    for x in ua:
        if x[4] == main_tid and x[2] in ("ATOM::prepare_model", "ATOM::run_model", "ATOM::postprocess") or x[2].startswith("ATOM::forward"):
            cpu[x[2].split(" ")[0]].append(x)
    fwd = cpu["ATOM::forward"]; fst = [x[0] for x in fwd]
    names = collections.defaultdict(collections.Counter)
    steps = []
    for i in range(len(dec) - 1):
        a = dec[i]; nxt = dec[i + 1]; s0, s1 = a[0], a[0] + a[1]
        m = re.match(r"decode\[bs=(\d+)(?:/(\d+))? tok=(\d+)", a[2]); b = int(m.group(1)); pad = int(m.group(2) or b)
        lo = bisect.bisect_left(kts, s0); hi = bisect.bisect_left(kts, nxt[0])
        cm = collections.Counter(); iv_in = []; iv_all = []; mono = False; between = collections.Counter(); n_in = 0
        for k in kern[lo:hi]:
            ke = k[0] + k[1]; iv_all.append((k[0], min(ke, nxt[0])))
            if k[0] < s1:
                c = cat(k[2]); cm[c] += k[1]; iv_in.append((k[0], min(ke, s1))); n_in += 1
                names[c][re.sub(r"^void ", "", k[2])[:90]] += k[1]
                if c == "Mono K2":
                    mono = True
        # between-step regions on tid 3
        for g in g3:
            pass
        reg = [g for g in g3[bisect.bisect_left(g3, (s1,)):bisect.bisect_left(g3, (nxt[0],))] if not g[2].startswith("decode[")]
        for g in reg:
            lab = re.sub(r"\[.*|ATOM::| tokens=.*", "", g[2])
            between[lab] += g[1]
        mems = [x for x in mem[bisect.bisect_left(mem, (s0,)):bisect.bisect_left(mem, (nxt[0],))]]
        mem_in = sum(x[1] for x in mems if x[0] < s1); mem_b = sum(x[1] for x in mems if x[0] >= s1)
        busy_in = union(iv_in); busy_all = union(iv_all + [(x[0], x[0] + x[1]) for x in mems])
        period = nxt[0] - s0
        # host: forward annotation containing this step's launch (CPU clock: nearest forward starting before replay)
        j = bisect.bisect_right(fst, s0) - 1
        st = dict(i=i, b=b, pad=pad, mono=mono, span=round(a[1] / 1e3, 3), period=round(period / 1e3, 3),
                  between=round((nxt[0] - s1) / 1e3, 3), between_idle=round((period - busy_all) / 1e3 - (a[1] - busy_in) / 1e3, 3),
                  idle_in=round((a[1] - busy_in) / 1e3, 3), n_kernels=n_in, mem_in_ms=round(mem_in / 1e3, 3), mem_between_ms=round(mem_b / 1e3, 3),
                  n_mem=len(mems), regions={k: round(v / 1e3, 3) for k, v in between.items()},
                  cat_ms={k: round(v / 1e3, 3) for k, v in cm.most_common()})
        steps.append(st)
    host = {k: [round(x[1] / 1e3, 3) for x in v] for k, v in cpu.items()}
    # host gaps: end of postprocess -> start of next forward (scheduler + connector + output) on the main thread
    pp = cpu["ATOM::postprocess"]; gaps = []
    for x in pp:
        j = bisect.bisect_right(fst, x[0] + x[1])
        if j < len(fwd):
            gaps.append(round((fwd[j][0] - x[0] - x[1]) / 1e3, 3))
    res = dict(label=label, pkl=pkl, steps=steps, host_ms=host, host_gap_post_to_next_fwd_ms=gaps,
               kernel_names={c: [[n, round(t / 1e3, 2)] for n, t in v.most_common(15)] for c, v in names.items()})
    json.dump(res, open(out, "w"), indent=0)
    by = collections.defaultdict(list)
    for s in steps:
        by[(s["b"], s["pad"], s["mono"])].append(s)
    print(label, "steps", len(steps))
    for k in sorted(by):
        v = by[k]; md = lambda f: round(statistics.median(f(s) for s in v), 2)
        print(f" B={k[0]:2d} pad={k[1]:2d} mono={int(k[2])} n={len(v):4d} span {md(lambda s: s['span'])} period {md(lambda s: s['period'])}"
              f" between {md(lambda s: s['between'])} idle_between {md(lambda s: s['between_idle'])} idle_in {md(lambda s: s['idle_in'])} k {md(lambda s: s['n_kernels'])}")
    for k, v in host.items():
        print(" host", k, "median", round(statistics.median(v), 2), "n", len(v))
    if gaps:
        print(" host gap post->next fwd median", round(statistics.median(gaps), 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
