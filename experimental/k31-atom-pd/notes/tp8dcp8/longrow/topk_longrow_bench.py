"""topk_longrow_bench.py: decode top-k on the DCP8 local plane with one long request in the batch.

Shape of `dcp_decode_candidate_exchange_fused`'s call (ATOM, Kimi-K3.1 TP8/DCP8, max_model_len 1M):
  logits [rows, 131072] fp32 (max_model_len / 8), rows = B x 5 verify tokens, k = 2048, stable=True, values=fp32,
  next_n=1, seqLens = each row's LOCAL length (global context / 8).

Scenarios (rows in groups of 5 = one request, all 5 the same local length):
  short     every request uniform in [10K, 32K] local (80K-256K global; R7 decode p50 80K, p90 253K)
  s16       every request 16,384 local (131K global)
  long<X>   `short`, but request 0 at X local (X*8 global), e.g. long94k = the R7 752K request
  full      every row 131,072 (the full buffer the gate bands were fitted on)
  mix<A>k_<B>k  request 0 at A K local keys, the others at B K (e.g. mix64k_16k: one 512K request among 131K ones)

Variants (one per process: some patch module globals before the first build):
  default            aiter.ops.topk.top_k_per_row_decode as ATOM calls it (the gate picks; reported)
  single             the single-launch kernel (#6329) forced, stock parts
  split:E:P          single-launch with part_elements=E and P parts a row (patched), e.g. split:16384:8
  lrs                the long-row split kernel (AITER_TOPK_DECODE_LONG_ROW_SPLIT's) forced; needs the overlay
  adaptive           #5677 forced (indices only, max_row_len=width), then values gathered with torch
Correctness: every variant's indices and values are compared exactly with a stable reference (rank by value desc,
smallest index on ties, output ascending by index; rows shorter than k pad -1 / -inf). Padding past a row's length
holds 1e30, so a kernel that reads it fails the check.

Timing: CUDA graph of CALLS calls, REPS replays, GPU time per call (events), median of 5.

  python3 topk_longrow_bench.py <variant> <out.jsonl> [rows...] [--scen a,b,...]
"""

import json
import os
import statistics
import sys

import torch

WIDTH = 131072
K = 2048
CALLS, REPS = 10, 20
POISON = 1.0e30


def lengths(rows, scen, seed=7):
    g = torch.Generator().manual_seed(seed + rows)
    nreq = rows // 5
    if scen.startswith("mix"):  # mix<A>k_<B>k: request 0 at A K local keys, every other request at B K
        a, b = scen[3:].split("_")
        per = [int(b.rstrip("k")) * 1024] * nreq
        per[0] = min(WIDTH, int(a.rstrip("k")) * 1024)
    elif scen == "s16":
        per = [16384] * nreq
    elif scen == "full":
        per = [WIDTH] * nreq
    else:
        per = torch.randint(10_000, 32_768 + 1, (nreq,), generator=g).tolist()
        if scen.startswith("long"):
            x = scen[4:]
            per[0] = WIDTH if x == "full" else int(x.rstrip("k")) * 1024
    out = []
    for p in per:
        out += [p] * 5
    return out


DIST = os.environ.get("KB_DIST", "randn")


def logits_like(rows):
    """randn: N(0,1). narrowC: C + N(0,1) (a ReLU-weighted head sum has mean >> std). tieC: narrowC rounded to 1/64
    (many exact ties). file:<path.pt>: real rows from a dump (dict with 'logits' [r, w] and 'lens'), tiled."""
    x = torch.randn(rows, WIDTH, dtype=torch.float32, device="cuda")
    if DIST.startswith("narrow"):
        x = x + float(DIST[6:])
    elif DIST.startswith("tie"):
        x = ((x + float(DIST[3:])) * 64).round() / 64
    return x


def make_real(rows, scen):
    """KB_DIST=file:<a.pt[,b.pt...]> (ATOM_DCP_TOPK_DUMP files). scen `real`: the dumps' long rows (>= 65536 local)
    first, then their short rows cycled to `rows`; `realshort`: the short rows only. Every row keeps its own logits
    and length; columns past the length hold the poison."""
    if not hasattr(make_real, "rows"):
        longs, shorts = [], []
        for path in DIST[5:].split(","):
            d = torch.load(path)
            for r in range(d["lens"].numel()):
                n = int(d["lens"][r])
                (longs if n >= 65536 else shorts).append(d["logits"][r, :n].clone())
        make_real.rows = (longs, shorts)
    longs, shorts = make_real.rows
    pick = ([] if scen == "realshort" else longs[:5])
    i = 0
    while len(pick) < rows:
        pick.append(shorts[i % len(shorts)]); i += 1
    pick = pick[:rows]
    x = torch.full((rows, WIDTH), POISON, dtype=torch.float32, device="cuda")
    for r, v in enumerate(pick):
        x[r, : v.numel()] = v.to("cuda")
    lens = [v.numel() for v in pick]
    return x, torch.tensor(lens, dtype=torch.int32, device="cuda"), lens


def make(rows, scen):
    if scen.startswith("real"):
        return make_real(rows, scen)
    lens = lengths(rows, scen)
    torch.manual_seed(1234 + rows)
    x = logits_like(rows)
    col = torch.arange(WIDTH, device="cuda")[None, :]
    L = torch.tensor(lens, dtype=torch.int32, device="cuda")
    x = torch.where(col < L[:, None].long(), x, torch.full_like(x, POISON))
    return x, L, lens


def reference(x, lens):
    """Stable reference: (value desc, index asc), first k, ascending by index."""
    rows = x.shape[0]
    idx = torch.full((rows, K), -1, dtype=torch.int32, device="cuda")
    val = torch.full((rows, K), float("-inf"), dtype=torch.float32, device="cuda")
    for r, n in enumerate(lens):
        v = x[r, :n]
        kk = min(K, n)
        o = torch.sort(v, descending=True, stable=True).indices[:kk]
        o = torch.sort(o).values
        idx[r, :kk] = o.int()
        val[r, :kk] = v[o]
    return idx, val


def setup(variant):
    from aiter.ops import topk as T
    from aiter.ops import topk_decode_gate as G

    if variant == "default":

        def call(x, L, idx, val):
            T.top_k_per_row_decode(x, 1, L, idx, x.shape[0], x.stride(0), x.stride(1), K, stable=True, values=val)

        return call, lambda x, L, idx, val: T.decode_backend_for_call(
            x, 1, L, idx, x.shape[0], x.stride(0), x.stride(1), K, True, val, max_row_len=None
        )

    from aiter.ops.flydsl.topk import topk_per_row as F
    from aiter.ops.flydsl.kernels.topk import topk_per_row_decode as KD

    if variant.startswith("split:"):
        _, e, p = variant.split(":")
        e, p = int(e), int(p)
        KD._part_elements = lambda k, stable, arch: max(e, (k + 3) // 4 * 4)
        KD.topk_per_row_decode_parts = lambda rows, width, k, num_cus, stable, arch: p
        variant = "single"
    if variant == "single":

        def call(x, L, idx, val):
            F._decode_with_backend(x, 1, L, idx, x.shape[0], x.stride(0), x.stride(1), K, True, val,
                                   G.BACKEND_SINGLE, None)

        return call, lambda *a: "single(forced)"
    if variant == "lrs":  # the long-row split kernel forced (overlay src/aiter-topk-longrow; knobs from the env)

        def call(x, L, idx, val):
            F._decode_with_backend(x, 1, L, idx, x.shape[0], x.stride(0), x.stride(1), K, True, val,
                                   G.BACKEND_SINGLE_SPLIT, None)

        return call, lambda *a: "lrs(forced)"
    if variant == "adaptive":

        def call(x, L, idx, val):
            F._decode_with_backend(x, 1, L, idx, x.shape[0], x.stride(0), x.stride(1), K, True, None,
                                   G.BACKEND_ADAPTIVE, WIDTH)
            torch.gather(x, 1, idx.clamp(min=0).long(), out=val)
            val.masked_fill_(idx < 0, float("-inf"))

        return call, lambda *a: "adaptive(forced)+gather"
    raise SystemExit(f"unknown variant {variant}")


PREP = os.environ.get("KB_PREP", "none")
_SRC = {}
_FLUSH = None


def prep(x):
    """What runs before each call, as the server's logits kernel does before its top-k. none: nothing (the plane stays
    in cache from the previous call); copy: the plane rewritten from a copy by another kernel; flush: 1 GiB written
    first (past L2 and MALL), then the plane rewritten; tlb:<GiB>:<KiB>: one byte read every <KiB> KiB over
    <GiB> GiB."""
    global _FLUSH
    if PREP == "none":
        return
    if PREP.startswith("tlb"):
        # tlb:<GiB>:<KiB>: read one byte every <KiB> KiB over <GiB> GiB, past the GPU's TLB reach, before the call (as
        # a step's weight stream does before the indexer); the plane itself stays as it is
        if _FLUSH is None:
            _, gib, kib = (PREP + "::").split(":")[:3]
            gib, kib = int(gib or 64), int(kib or 2048)
            _FLUSH = torch.empty(gib << 30, dtype=torch.uint8, device="cuda").view(-1, kib << 10)
        _FLUSH[:, 0].sum()
        return
    src = _SRC.setdefault(x.data_ptr(), x.clone())
    if PREP == "flush":
        if _FLUSH is None:
            _FLUSH = torch.empty(1 << 28, dtype=torch.float32, device="cuda")
        _FLUSH.fill_(1.0)
    x.copy_(src)


def _graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(CALLS):
            fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        g.replay()
        a.record()
        for _ in range(REPS):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0 / (REPS * CALLS))
    return statistics.median(ts), g


def time_call(call, x, L, idx, val):
    """GPU us a call; with KB_PREP the prep's own time (a graph of the prep alone) is subtracted."""
    both, g = _graph(lambda: (prep(x), call(x, L, idx, val)))
    if PREP == "none":
        return both, g
    alone, g2 = _graph(lambda: prep(x))
    del g2
    return both - alone, g


def main():
    variant, out = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    scens = "short,s16,long48k,long64k,long94k,long112k,longfull".split(",")
    if "--scen" in args:
        i = args.index("--scen")
        scens = args[i + 1].split(",")
        args = args[:i] + args[i + 2:]
    rows_list = [int(a) for a in args] or [60, 80, 120]
    call, backend_of = setup(variant)
    with open(out, "a") as f:
        for rows in rows_list:
            for scen in scens:
                x, L, lens = make(rows, scen)
                ridx, rval = reference(x, lens)
                idx = torch.empty(rows, K, dtype=torch.int32, device="cuda")
                val = torch.empty(rows, K, dtype=torch.float32, device="cuda")
                be = str(backend_of(x, L, idx, val))
                idx.fill_(-7)
                val.fill_(7.0)
                call(x, L, idx, val)
                torch.cuda.synchronize()
                eager_ok = bool(torch.equal(idx, ridx) and torch.equal(val, rval))
                us, g = time_call(call, x, L, idx, val)
                idx.fill_(-7)
                val.fill_(7.0)
                g.replay()
                torch.cuda.synchronize()
                graph_ok = bool(torch.equal(idx, ridx) and torch.equal(val, rval))
                bad_rows = [r for r in range(rows) if not torch.equal(idx[r], ridx[r])][:5]
                rec = dict(variant=sys.argv[1], rows=rows, scen=scen, max_len=max(lens), backend=be,
                           us=round(us, 2), eager_ok=eager_ok, graph_ok=graph_ok, bad_rows=bad_rows,
                           gpu=torch.cuda.get_device_name(), flag=os.environ.get("AITER_TOPK_DECODE_LONG_ROW_SPLIT"), dist=DIST, prep=PREP,
                           knobs="/".join(os.environ.get("AITER_TOPK_DECODE_LONG_ROW_SPLIT_" + n, "") for n in ("PART_ELEMENTS", "MAX_PARTS", "EXTRA_CTAS")))
                print(json.dumps(rec), flush=True)
                f.write(json.dumps(rec) + "\n")
                del g


if __name__ == "__main__":
    main()
