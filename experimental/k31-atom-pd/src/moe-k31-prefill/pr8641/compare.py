# compare.py odir base_tag tag1,tag2,.. tokens : bitwise / allclose of each variant's output vs base
import sys, torch
odir, base, tags, toks = sys.argv[1], sys.argv[2], sys.argv[3].split(","), [int(t) for t in sys.argv[4].split(",")]
for T in toks:
    try: b = torch.load(f"{odir}/out_{base}_{T}.pt").float()
    except Exception as e: print(f"T={T} no base: {e}"); continue
    for t in tags:
        try: o = torch.load(f"{odir}/out_{t}_{T}.pt").float()
        except Exception: print(f"T={T} {t}: missing"); continue
        d = (o - b).abs(); rel = (d.norm() / b.norm()).item()
        cos = torch.nn.functional.cosine_similarity(o.flatten(), b.flatten(), dim=0).item()
        print(f"T={T} {t:>22}: bitwise_equal={torch.equal(o,b)} frac_diff={(d>0).float().mean().item():.2e} max_abs={d.max().item():.3e} rel_l2={rel:.2e} cos={cos:.8f} allclose(1e-2,1e-2)={torch.allclose(o,b,rtol=1e-2,atol=1e-2)}")
