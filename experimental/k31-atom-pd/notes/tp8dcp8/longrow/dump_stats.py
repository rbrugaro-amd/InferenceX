"""dump_stats.py <dump.pt ...>: what the real DCP decode top-k rows look like (ATOM_DCP_TOPK_DUMP files): per row the
length, value range, distinct values, how many keys tie with the k-th largest (k=2048), and the share of exact zeros."""
import sys
import torch

K = 2048
for p in sys.argv[1:]:
    d = torch.load(p)
    x, lens = d["logits"], d["lens"]
    print(p, tuple(x.shape))
    seen = set()
    for r in range(x.shape[0]):
        n = int(lens[r])
        if n in seen and n < 65536:
            continue
        seen.add(n)
        v = x[r, :n].double()
        kth = torch.topk(v, min(K, n)).values[-1].item()
        ties = int((v == kth).sum())
        above = int((v > kth).sum())
        uniq = torch.unique(v).numel()
        print(f"  row {r:3d} len {n:6d} min {v.min():.4g} max {v.max():.4g} mean {v.mean():.4g} std {v.std():.4g} "
              f"distinct {uniq} ({uniq / n:.2%}) kth {kth:.6g} ties@kth {ties} above {above} zeros {(v == 0).float().mean():.2%} "
              f"nonfinite {int((~torch.isfinite(v)).sum())}")
