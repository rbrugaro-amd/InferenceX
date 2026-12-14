"""Compile-only probe of Kimi-K3 mono K1 / K2 builds at wide row counts.

Run inside the nightly image with an ATOM tree's atom/ over /app/ATOM/atom:
  python3 probe_compile.py <out.json> [rows ...]
Prints and writes, per build: VGPRs, SGPRs, LDS, scratch, spills, sha256 of the
code objects (so two trees' builds of one key can be compared byte for byte).
Keys follow the TP8/DCP8 decode deployment (r2b run logs): sl7, fp16 state,
FP8 in_proj with bf16 f_b, ReplaySSM cap 16 / window 5, K2 w8.
"""

import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor


def _keys(rows):
    from atom.models.kimi_k3.mono.kernels import layer as k2
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1

    out = []
    for s in rows:
        qlens = [5] if s % 5 == 0 else []
        if s <= 80 and s % 16 == 0:
            qlens.append(1)
        for qlen in qlens:
            for nb, wi in ((1, -1), (8, -1), (7, 7)):
                out.append(
                    (
                        "k1",
                        dict(
                            tokens=s, qlen=qlen, nblocks=nb, delta=True, state_len=7,
                            write_idx=wi, state16=True, w8=True, fb_bf16=True,
                            replay_cap=16, replay_window=5, **k1.gemv_staging(s),
                        ),
                    )
                )
        for nb in (1, 8):
            out.append(("k2", dict(tokens=s, nblocks=nb, w8=True)))
    return out


def _one(item):
    kind, kw = item
    t0 = time.time()
    try:
        from atom.mono.runtime import kernels
        from atom.mono.runtime.code_objects import launcher_code_objects
        from atom.mono.runtime.compile import compile_kernels, kernel_resources

        if kind == "k1":
            from atom.models.kimi_k3.mono.kernels.attention import kda as k1

            key = k1.KdaPreBuild(**kw)
            refusal = k1.lds_refusal(key)
        else:
            from atom.models.kimi_k3.mono.kernels import layer as k2

            key = k2.K2Build(**kw)
            refusal = ""
        launcher = kernels.launcher(key)
        compile_kernels([(launcher, kernels.abi(key))])
        elfs = launcher_code_objects(launcher)
        res = [kernel_resources(e) for e in elfs]
        sha = hashlib.sha256(b"".join(elfs)).hexdigest()[:16]
        return dict(kind=kind, key=kw, ok=True, res=res, sha=sha, lds_refusal=refusal,
                    secs=round(time.time() - t0, 1))
    except Exception as e:  # noqa: BLE001
        return dict(kind=kind, key=kw, ok=False, err=f"{type(e).__name__}: {e}",
                    tb=traceback.format_exc()[-3000:], secs=round(time.time() - t0, 1))


def main():
    out = sys.argv[1]
    rows = [int(r) for r in sys.argv[2:]] or [60, 64, 65, 70, 75, 80]
    items = _keys(rows)
    with ProcessPoolExecutor(max_workers=24) as pool:
        results = list(pool.map(_one, items))
    for r in results:
        k = r["key"]
        tag = f"{r['kind']} s{k['tokens']} l{k.get('qlen', '-')} nb{k['nblocks']} wi{k.get('write_idx', '-')}"
        if r["ok"]:
            x = r["res"][0]
            print(f"{tag}: vgpr {x['vgpr']} sgpr {x['sgpr']} lds {x['lds']} scratch {x['scratch']} "
                  f"vspill {x.get('vgpr_spill')} sha {r['sha']} {r['secs']}s {r['lds_refusal']}")
        else:
            print(f"{tag}: FAIL {r['err'][:300]}")
    json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
