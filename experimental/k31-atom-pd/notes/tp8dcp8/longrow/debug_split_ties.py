"""debug_split_ties.py: the failing unit-test case (k=1024, stable, heavy ties, 80 rows of a 131072 plane, 5 rows of
120000) on the long-row split kernel at several part plans, against the host reference and the one-block kernel.
Prints, per variant, the mismatching rows and what differs (missing / extra indices, their values vs the k-th)."""
import importlib
import os
import sys

import torch

sys.path.insert(0, "/app/aiter-test/op_tests")
T = importlib.import_module("test_topk_per_row_long_row_split")
from aiter.ops import topk_decode_gate as gate  # noqa: E402
from aiter.ops.flydsl.kernels.topk import topk_per_row_decode as KD  # noqa: E402
from aiter.ops.flydsl.topk import topk_per_row as fl  # noqa: E402

k = int(os.environ.get("DBG_K", "1024"))
stable = True
width, rows = 131_072, 80
lens = T._mixed_lens(rows, width, int(os.environ.get("DBG_LONG", "120000")), seed=k)
x, L = T._plane(lens, width, os.environ.get("DBG_TIES", "1") == "1", seed=k)
ridx, rval = T._reference(x, lens, k)


def run(pe, mp, ex=64):
    KD._LONG_ROW_SPLIT_PART_ELEMENTS, KD._LONG_ROW_SPLIT_MAX_PARTS, KD._LONG_ROW_SPLIT_EXTRA_CTAS = pe, mp, ex
    idx = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
    val = torch.full((rows, k), 7.0, device="cuda")
    fl._decode_with_backend(x, 1, L, idx, rows, x.stride(0), x.stride(1), k, stable, val,
                            gate.BACKEND_SINGLE_SPLIT, None)
    torch.cuda.synchronize()
    return idx, val


def report(tag, idx, val):
    bad = [r for r in range(rows) if not torch.equal(idx[r], ridx[r])]
    print(f"{tag}: bad rows {bad[:10]} ({len(bad)})")
    for r in bad[:2]:
        n = lens[r]
        g, w = set(idx[r].tolist()), set(ridx[r].tolist())
        kth = rval[r, : min(k, n)].min().item()
        miss, extra = sorted(w - g)[:8], sorted(g - w)[:8]
        print(f"  row {r} len {n} kth {kth} | missing {len(w - g)} e.g. {miss} vals {[x[r, i].item() for i in miss if i >= 0]}"
              f" | extra {len(g - w)} e.g. {extra} vals {[x[r, i].item() for i in extra if 0 <= i < n]}")
        asc = bool((idx[r, 1:] >= idx[r, :-1]).all())
        print(f"  ascending {asc}; values match own idx {torch.equal(val[r][idx[r] >= 0], x[r, idx[r][idx[r] >= 0].long()])}")


for pe, mp in ((16384, 8), (30000, 8), (16384, 4), (16384, 2), (40000, 8), (24000, 8), (131072, 1)):
    i, v = run(pe, mp)
    report(f"pe={pe} max_parts={mp} parts(long)={max(1, min(mp, lens[0] // max(pe, k)))}", i, v)

# the image's single-launch kernel (#6329) on the same plane: 2 parts of 60000 here
idx = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
val = torch.full((rows, k), 7.0, device="cuda")
fl._decode_with_backend(x, 1, L, idx, rows, x.stride(0), x.stride(1), k, stable, val, gate.BACKEND_SINGLE, None)
torch.cuda.synchronize()
report("stock single-launch (#6329)", idx, val)
