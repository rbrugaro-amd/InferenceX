# PR draft: ROCm/ATOM: K3 mono K1 reads a bf16 f_b next to an FP8 in_proj

Status 2026-12-10: **READY-after-rebase** (re-test on main first, see below). Nothing pushed or posted.

- Source commit: `509f876c2` on rbrugaro-amd/ATOM `infx/k31-tp8dcp8-decode-r2b` (base `b428fdc90`, our TP8 decode tree
  = `2316b3a7a` + #2980 backport + #3622/#3628/#4226 picks).
- Dry-run onto ROCm/ATOM main `f74a2976a`: applies clean; `ruff F821/F811/F401/F841` clean.
- Main has moved in the same code since our base: #2980 (merged 12-08, the FP8 K1/K2 planes this builds on), #3006
  (merged 12-10, MLA post/prep in K2, on by default) and #4181 (merged 12-10, K1 lean GEMV staging). The cherry-pick is
  textually clean, but K1 changed underneath, so the GPU twin test and a short decode A/B must be re-run on main.
- Rebase checklist: author `Rita Brugarolas <Rita.BrugarolasBrufau@amd.com>` (source: `rbrugaro@<node>`); 3-line ATOM
  header on `tests/models/test_kimi_k3_mono_fb_bf16_twin.py`; black/ruff; `review-pr` self-scan.
- Upstream check (2026-12-10): no PR touches this. #4244 (bf16 in_proj loads) is the opposite mix and its author
  recommends closing it. `recipes/Kimi-K3.md` on main says in_proj and f_b_proj must share one format.
- Independent of `upstream-atom-k3-mono-dcp-pd-decode.md`; file this one first (it is what made mono bind on our config).

---

**Title:** `feat(k3-mono): K1 reads a bf16 f_b next to an FP8 in_proj`

## Why

A deployment that keeps `f_b_proj` out of the online quant (`ptpc_fp8` with `*self_attn.f_b_proj*` in `exclude_layer`)
holds in_proj as per-token FP8 and f_b as bf16. The DP-attention recipes do this, since an unsharded 128 -> 12288 f_b
has no FP8 GEMM config. It is also the format #3628's fused KDA decode needs (`plain_fb`).

K1 has one `w8` flag for both projections, so `bind_kda` refuses the mix at the first eligible step:
`Kimi-K3 mono decode off: layer 1: in_proj and f_b_proj are not both bf16 or both FP8`. The whole decode then stays on
the production path. The wrapper line `mono decode wrapper installed` is still logged at load, which makes this easy to
miss (the runner binds lazily).

## What changed

- `KdaPreBuild.fb_bf16` (build symbol `fb`, default False, so existing builds keep their meaning).
- K1's f_b loads, offset and scale (`fb_loads`, `fb_offset`, `gates_compute`) follow `fb_w8 = w8 and not fb_bf16`.
- `k1_constants` sets `fb_bf16` where in_proj has a row scale and f_b has none.
- `bind_kda` now refuses only an FP8 f_b next to a bf16 in_proj (no K1 build for that mix).
- `recipes/Kimi-K3.md`: the format rule is updated.

No env flag: the change only turns a refusal into a served configuration. Configurations that bound before build the
same K1 as before.

## Tests

- `tests/models/test_kimi_k3_mono_dense_bind.py`: the bind accepts bf16/bf16, FP8/FP8 and FP8/bf16, refuses bf16/FP8.
- `tests/models/test_kimi_k3_mono_build_plan.py`: `fb_bf16` only next to an FP8 in_proj.
- `tests/models/test_kimi_k3_mono_fb_bf16_twin.py` (gfx950): the `fb_bf16` build is bit-equal to the all-FP8 build whose
  f_b plane holds the same E4M3 values with unit scales, for a plain decode and 5- and 8-token verifies; fp16-state twin
  too.
- Results on the source tree (nightly 2026-12-04 image, MI355X): 161 CPU tests (mono dense_bind / build_plan /
  config_refusal / layouts / plan / max_rows, `test_mono_gemv_w8`, `test_mono_plan`), 8 GPU tests; black/ruff clean.

## Performance

Kimi-K3.1, one node, TP8/DCP8 decode with DSpark (4 drafts), 100K-token contexts, real acceptance, decode
`--max-num-batched-tokens 8192`. Step = 1000 x B / streamed chunks per second. Online quant `ptpc_fp8` with f_b excluded.

The "off" arm is the production path (on the source tree its mono was off; without this commit the bind refuses
anyway, so this is what the config ran before). Both arms had the Mooncake consumer built (no transfers); the mono arm
also needs `ATOM_K3_MONO_DCP_PD_DECODE=1` for that (see the DCP guard draft).

| B (rows) | mono off (production) | mono on (this PR) | change |
|---|---|---|---|
| 4 (20) | 22.19 ms | 18.81 ms | -15.2% |
| 8 (40) | 25.86 ms | 23.12 ms | -10.6% |
| 12 (60) | 28.63 ms | 27.27 ms | -4.8% |

- Above 64 rows (B >= 13 with 5 tokens a request) mono declines as before; those steps run #3628's fused KDA path, which
  still finds its bf16 f_b.
- Accuracy: GSM8K 5-shot greedy, 400 questions: 0.9950 with mono on, 0.9875 for the refused arm.
- Torch-profiler check (run `20261210T1651Z_k31-tp8-reprofile-decode-r2b`): -4.7 ms at B=4 and -4.1 ms at B=8 per step
  (GPU period); "mono decode on" on all 8 ranks.

Run dirs: `runs/20261210T0814Z_k31-tp8-d3-mono-solo-off`, `runs/20261210T0833Z_k31-tp8-d3-mono-solo-mono-r2b`.

## Risks

- New K1 variant (one more build per in_proj/f_b format pair). The twin test pins its numerics to the existing FP8 build.
- Measured on our TP8 tree; main's K1 has since gained #4181 and #3006, hence the re-run below.

## Not covered / to do before filing

- Re-run on main (1 node, ~1.5 h): the twin test + mono CPU tests, then the B = 4/8/12 decode A/B
  (`notes/tp8dcp8/validate/d3_mono_solo_decode.sh` with `D3_DECODE_SRC` pointing at the rebased tree).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
