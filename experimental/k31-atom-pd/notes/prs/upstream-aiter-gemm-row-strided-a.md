# PR draft: ROCm/aiter, branch `upstream/aiter-gemm-row-strided-a`

> **STATUS: PARKED, NOT PUSHED (2026-12-09).** On main the bug does not reproduce. The full test file, skinny cases
> included, passes 15/15 against the UNPATCHED `tuned_gemm.py` in `rocm/atom-dev:nightly_202612071510` (aiter
> e62e1a7e3; log `scratch/upstream/tools/logs/strided2_base.log`), and also 15/15 with the patch (`strided_pr.log`).
> The skinny kernels' torch-to-`aiter_tensor_t` binding evidently hands them dense rows (or they handle the stride), so
> no backend on main misreads a row-strided A. There is also no known ATOM caller that sends a row-strided A to skinny
> (N <= CU count). The ATOM row-15a re-time showed no gain on main's tables either. The local branch
> `upstream/aiter-gemm-row-strided-a` (804d6994f, in `scratch/upstream/aiter-pr`) is kept only for reference. Do not
> open it. The draft below is historical.


- Fork branch: https://github.com/rbrugaro-amd/aiter/tree/upstream/aiter-gemm-row-strided-a
- Base: ROCm/aiter main 6b029d131. Head: 804d6994f (1 commit).
- Title: `[Bugfix] tgemm: skinny GEMM densifies a row-strided A`. The automation adds the component tag; no kernel change.
- Tracker row 15, the aiter half. This branch replaces `infx/d1-gemm-strided-a` (79c10df41). See "Change from 79c10df41"
  at the end.

---

## Summary

`skinny_gemm` makes a non-contiguous A contiguous before it launches the skinny kernels (`wvSpltK`, `LLMM1`,
`wv_splitk_small_fp16_bf16`). Those kernels take A's data pointer and index it as dense `[M, K]`. Dense inputs are not
touched.

## Motivation

A column slice of a wider activation reaches `tgemm.mm` with its parent's row stride. Examples are one projection's
columns in a fused projection's output, or Kimi-K3 KDA's `f_a` slice of `in_proj` feeding `f_b_proj`. The other
`gemm_a16w16` backends handle that layout:

| backend | row-strided A |
|---|---|
| hipBLASLt (`hipb_mm`) | uses stride(0) as lda |
| torch, Triton | accept strides |
| OPUS | `_opus_reads_layout` checks the layout; it falls back otherwise |
| asm (`gemm_a16w16_asm`) | passes `stride_A0` |
| FlyDSL (`flydsl_hgemm`) | copies a non-contiguous A before launch |
| **skinny** | **ignores the stride: rows past the first are read from the wrong place, with no error** |

`skinny` is the untuned default for small-N shapes on gfx90a/gfx942/gfx950 (`is_skinny_default_shape`: N <= CU count,
M <= 16, with K limits), and it can also come from any tuned `skinny` row.

## Changes

- `aiter/tuned_gemm.py` `skinny_gemm`: `inp = inp.contiguous()` when `inp` is not contiguous. A one-row view is
  contiguous to torch whatever its row stride, and the kernels read only that row, so M=1 is unaffected.
- `op_tests/test_gemm_a16w16_row_strided.py` (new):
  - skinny forced (solidx 0 and 2, M=2/3/4) on a slice: equal to the dense A, bitwise;
  - the untuned skinny default on a small-N slice: equal to the dense A;
  - the tuned backend on the Kimi-K3.1 KDA `f_a` slice (N=12288, K=128, M 1-80): equal to the dense A.
  - It has a `__main__` that runs pytest, because `aiter_test.sh` runs op_tests files as scripts.

## Performance (if applicable)

Not a performance change. A dense A takes the same path as before. A strided A on skinny gets one `[M, K]` copy
(M <= 16).

## Testing

- [x] Unit tests added or updated
- [ ] Performance benchmarks run (not applicable)
- [ ] Tested on MI250X
- [ ] Tested on MI300X
- Tested on MI355X (gfx950). Results are below.

Patched: 15/15 pass. Unpatched main: also 15/15 pass, so there is no regression to fix (see STATUS).

## Documentation

- [x] No documentation change is needed: it is an internal layout fix with no API change.

## Dependencies

- [x] No new third-party dependencies added

## Breaking Changes

None.

## PR Self-Review

### Reviewed revision

804d6994f (update after the automated self-review comment).

### Behavior and intent

Before this change, a skinny-dispatched `tgemm.mm` with a row-strided A returned wrong rows for M > 1 and raised no
error. Now it returns what a dense A gives. Every other backend and every dense input behaves as before.

### Validation and unverified scope

- Validated: `python3 op_tests/test_gemm_a16w16_row_strided.py` on MI355X, against `rocm/atom-dev:nightly_202612071510`
  (aiter e62e1a7e3, whose `tuned_gemm.py` is identical to main 6b029d131 apart from this change). I also ran the same
  test file against the unpatched `tuned_gemm.py`, to show that the skinny cases fail there.
- Neighbour test: `op_tests/test_gemm_a16w16.py -t normal out empty -d bf16 -o bf16`.
- Not validated: gfx90a and gfx942, where the skinny kernels are the same code.

### PR-specific question

(Answer the automated comment's question.)

### Changed op tests

`op_tests/test_gemm_a16w16_row_strided.py` (new). It covers a row-strided A (a slice with a padded leading dimension)
through `tgemm.mm`. Existing a16w16 tests build dense inputs only, so this case is not covered elsewhere. The skinny
cases are the regression test for this fix. The Kimi-K3.1 slice case pins the layout ATOM passes for the KDA `f_a`
projection on every tuned backend.

---

## Notes for the user (not part of the PR text)

- **Change from 79c10df41.** The original commit densified A in `_gemm_a16w16` for every backend outside
  {torch, hipblaslt, triton, opus}, so also for FlyDSL and asm. On main:
  - asm already passes `stride_A0`;
  - `flydsl_hgemm` already copies a non-contiguous A (gemm_kernels.py, every policy);
  so only skinny is wrong. The fix moved into `skinny_gemm`, and the PR text now describes main as it is.
- **Consequence for the ATOM half (row 15a, `ATOM_K3_KDA_F_A_STRIDED`).** f_b_proj (N=12288) never takes skinny
  (N > CU count), so ATOM's change is correct on main without this aiter PR. But where main's kimik3 bf16 table picks
  FlyDSL for 12288x128 (rows at M 16..2048), `flydsl_hgemm` copies the slice itself. On those M, ATOM's in-place read
  only moves the copy into aiter. The saving is real only for M that resolve to hipBLASLt / torch / asm rows. Re-measure
  the ATOM -2.2..-2.5 us per KDA layer on main's tables before opening the ATOM PR.
