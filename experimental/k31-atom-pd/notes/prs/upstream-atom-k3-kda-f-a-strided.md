# PR draft: ROCm/ATOM — Kimi-K3 KDA: f_b_proj reads the f_a slice of in_proj in place (`ATOM_K3_KDA_F_A_STRIDED`)

- Branch: `rbrugaro-amd/ATOM:upstream/atom-k3-kda-f-a-strided`.
- Head `65e2dc671` (one commit). Base: ROCm/ATOM `main` `5c3ac03ec` (2026-12-09).
- Origin: `585d8f107` on `infx/k31-dspark-ep-decode-d1`. Conflicts resolved against `main`:
  - `main` has no `_split_in_proj` / `ATOM_K3_ROUTED_MXFP4` lines from the deployment tree;
  - an env docs row was added;
  - ruff cleanup in the test (unused unpacked names).
- **Depends on the aiter PR** `rbrugaro-amd/aiter:upstream/aiter-gemm-row-strided-a` ("tgemm: take a row-strided A
  where the backend reads its leading dimension"). Open it first and link it here. The flag is off by default, so
  this PR is safe to merge before the aiter change ships.
- Upstream overlap:
  - ROCm/ATOM#4161 (k3-455-dev branch, not `main`) restores the KDA in_proj split and the f_a **FP8** quant fold. That
    is the quantized `f_b_proj` path. This PR only touches the unquantized (BF16) `f_b_proj` path, which still copies
    on `main` (`f_a.copy_(f_a_view)`).
  - No open PR on `main` changes this copy.
- Not opened. The user decides.

> **Status 2026-12-09: dropped for main (do not open).** We re-timed it on `rocm/atom-dev:nightly_202612071510` (aiter
> `e62e1a7e3`, MI355X GPU 0). `main`'s `kimik3_bf16_tuned_gemm.csv` picks FlyDSL for 12288x128 at most decode M, and
> FlyDSL densifies a non-contiguous A itself, so the copy moves into aiter and the saving is about zero except at
> M = 1. `main`'s tables are also faster than the deployment tables the PR numbers below were taken on.
>
> | M | copy + GEMM us | strided GEMM us | saving us |
> |---|---|---|---|
> | 1 | 3.65 | 2.02 | 1.63 |
> | 2-10 | 3.63-4.38 | 3.72-4.27 | -0.09 to +0.11 |
> | 16-80 | 4.38-5.22 | 4.46-5.36 | -0.14 to +0.16 |
>
> The old deployment tables routed this shape to hipBLASLt, which reads the stride, and that is where the
> 2.2-2.5 us per layer below came from. On main, both main's kimik3 rows and our row-19 rows pick FlyDSL for 12288x128
> at M 1-80 (they tie at 2.3-3.1 us). No hipBLASLt or torch row wins there, so the saving does not come back with our
> tables either.
>
> The aiter guard is not needed on `main`: only skinny misreads a row-strided A there, and N=12288 never takes skinny.
> FlyDSL hgemm makes A contiguous itself. The env comment in the commit says it "needs an aiter whose tgemm densifies
> A". If the PR is revived, reword that comment to say any current aiter works.

---

**Title:** `perf(kimi-k3): KDA f_b_proj reads the f_a slice of in_proj in place (ATOM_K3_KDA_F_A_STRIDED, default off)`

## Why

With an unquantized (BF16) `f_b_proj`, every KDA layer copies the f_a column slice of the fused `in_proj` output to a
dense `[T, head_dim]` buffer before the GEMM. That is one copy kernel per KDA layer per step: 69 per Kimi-K3.1 decode
step.

hipBLASLt, torch and Triton GEMMs read a row-strided A through its leading dimension, so the copy is not needed for
them. aiter's FlyDSL, skinny and ASM BF16 kernels need a dense A, and the companion aiter change makes `tgemm`
densify A itself only for those backends.

## What changed

- `KimiKDAAttention.__init__`: `self.f_a_strided` is set when the flag is on and the f_a quant is not fused into an
  FP8 `f_b_proj`.
- In both in-projection paths (`_project_in` and the decode forward), when `f_a_strided` is set, `f_b_proj` gets
  `f_a_view` itself instead of the dense copy.
- `ATOM_K3_KDA_F_A_STRIDED` is added to `atom/utils/envs.py` (default 0) and documented in
  `docs/environment_variables.md`.

## Flags and defaults

`ATOM_K3_KDA_F_A_STRIDED=0` by default. Turn it on only with an aiter that has the row-strided-A guard in `tgemm`.
With an older aiter, a FlyDSL-tuned row for this shape rejects the view.

## Tests

`tests/models/test_kimi_k3_kda_f_a_strided.py` runs on CPU under `aiter_stub`. It checks that:
- with the flag on, `f_b_proj` receives the in_proj slice in place (same data pointer, fused row stride);
- with the flag off, it receives a dense copy;
- the outputs are equal either way;
- the flag is off by default and never applies with the fused FP8 quant.

Results on this branch, in `rocm/atom-dev:nightly_202612071510` (CPU), with aiter / triton / flydsl uninstalled as in
the CI unit job: **5 passed**. With aiter installed it needs a GPU (`require_gpu_stack`): 5 passed (MI355X).
`black` and `ruff check` are clean.

On the K3.1 deployment tree (ATOM `e0511571f` lineage), the new test plus the neighbouring suites gave 271 passed.
Those suites were attn_res bank / dispatch / strided, norm batch invariance, KDA in_proj split, MoE front merge, row
tail, MegaMoE internode and replayssm strides.

## Performance

- Setup: MI355X, `f_b_proj` 12288x128 BF16 through aiter `tgemm` with the K3.1 decode tuned table (every M took
  hipBLASLt).
- Measurement: inside a CUDA graph, 64 back-to-back calls per graph, median of 5 x 20 replays. Outputs bitwise equal
  at every M.

| M (decode tokens) | copy + GEMM (us) | strided GEMM (us) | saving (us) |
|---|---|---|---|
| 1 | 5.28 | 3.56 | 1.72 |
| 5 | 5.75 | 3.59 | 2.17 |
| 20 | 6.05 | 3.49 | 2.57 |
| 80 | 6.91 | 4.37 | 2.54 |

That is about 2.2-2.5 us per KDA layer, or about 0.15 ms per K3.1 decode step (69 KDA layers). On a DP16 / EP16
decode with DSpark T4 that is about 0.25% of the step.

## Accuracy

Bitwise identical: the same GEMM reads the same values through a leading dimension.

## Risks

- Default off.
- With an aiter that lacks the `tgemm` guard and has a FlyDSL / skinny / ASM row tuned for this shape, the strided A
  is rejected. The env comment and the docs say so.

## Not covered

A served decode A/B with the flag on. The microbench gain is small, about 0.25% per step, and below run-to-run noise
for a 1 h AgentX run.
