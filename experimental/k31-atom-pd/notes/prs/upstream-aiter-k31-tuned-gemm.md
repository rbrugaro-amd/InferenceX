# PR draft: ROCm/aiter, branch `upstream/aiter-k31-tuned-gemm`

- Fork branch: https://github.com/rbrugaro-amd/aiter/tree/upstream/aiter-k31-tuned-gemm
- Base: ROCm/aiter main 6b029d131. Head: cd4f63341 (2 commits; aiter squash-merges, so the PR title becomes the commit).
- Title: `[Config] Kimi-K3.1 gfx950: a8w8 bpreshuffle and BF16 GEMM rows for TP1 prefill and DSpark decode`
- Tracker rows 8 (G9 v3_1 prefill FP8), 19 (decode FP8 4096x1536, drafter BF16) and 20 (prefill BF16 12288x128).

---

## Summary

Adds tuned gfx950 (256 CU) rows to the Kimi-K3 tables for the GEMM shapes Kimi-K3.1 runs at TP1 (PP8 prefill, DP16
decode) and for its DSpark drafter:
- 72 a8w8 bpreshuffle rows in `a8w8_bpreshuffle_tuned_gemm_kimik3.csv`, with matching lines in the untuned list;
- 6 BF16 rows in `kimik3_bf16_tuned_gemm.csv`, 5 new and 1 replaced.

## Motivation

None of these shapes has a row on main, so every call takes the untuned default: the CK heuristic for FP8 and torch for
the drafter's BF16. The FP8 shapes are the seven untuned `gemm_a8w8_bpreshuffle` shapes that the Kimi-K3.1 TP1
prefill logs: 49408x7168, 12288x7168, 7168x12288, 7168x6144, 18432x1536, 4096x1536 and 67584x7168 (the layer-0 dense
gate_up). 4096x1536 also runs on the DP16 decode ladder, M = 5 x batch.
On the PP8 prefill these GEMMs are a large part of each chunk's time. 8K and 16K-token chunks run them at M up to 16384.

It also fixes a silent-corruption case. Without a row, 67584x7168 at a non-128-aligned M above 15872 runs the CK default
past its 2 GiB output limit and returns wrong rows (issue to be filed: same repro as `issue_repro.py`, draft in
`aiter-issue-p7-bpreshuffle-2g.md`). The rows here route M 15873..16384 to the FlyDSL 160x192 kernel, which is correct
there.

## Changes

- `aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik3.csv` / `..._untuned_..._kimik3.csv`: +72 FlyDSL rows,
  as listed in the table after this list. The rows use only the FlyDSL kernel names that `gemm_a8w8_bpreshuffle_flydsl`
  parses on main (`flydsl_bpreshuffle_8w_*` and `flydsl_bpreshuflle_*`).
  - Power-of-two keys 32..8192 (16..8192 where they pay), plus 16384.
  - The decode ladder M = 5/10/20/40/80 for 4096x1536.
  - For 67584x7168, the getPaddedM gl0 keys 16000/16128/16256/16384 with the non-8-wave 160x192 kernel. The 8-wave
    kernels raise for M·N·2 >= 2^31, and the gl1 lookup caps at 8192, so without these keys the M=8192 row would serve
    those M.
- `aiter/configs/model_configs/kimik3_bf16_tuned_gemm.csv` / `kimik3_bf16_untuned_gemm.csv`:
  - DSpark drafter decode, FlyDSL rows: 7168x14336 at M=4, 8192x7168 at M=4 and 8, 28672x7168 at M=4. These used torch
    before.
  - KDA f_b_proj 12288x128: the M=1024 row changes from FlyDSL to hipBLASLt (solidx 439530), and a new M=16384 row uses
    hipBLASLt (solidx 441462).
- Each row's `us` is the tuner time at a representative real M of the row's padded-M bucket (for example 8139 under the
  8192 key, 16200 under 16384), not at the key.
- No key collides with any other table; `test_config_shape_collision` passes.

## Performance (if applicable)

Hardware: MI355X (gfx950, 256 CUs), ROCm 7.2.4. Image `rocm/atom-dev:nightly_202612071510`: aiter e62e1a7e3, which has
the same `gemm_op_a8w8.py`, `tuned_gemm.py` and kimik3 tables as main 6b029d131. One GPU.

Method: the production op, `aiter.gemm_a8w8_bpreshuffle` (per-token FP8 activations, per-channel FP8 weights
`shuffle_weight((16,16))`, bf16 out) or `tgemm.mm` for BF16. Timed by CUDA-graph replay: 20 replays of 4 x nw calls,
with nw weight copies rotated so the set exceeds the MALL. Base = main's tables; tuned = this branch's table file
mounted over main's. Outputs are compared against base and against an fp32 reference.

FP8 a8w8 bpreshuffle, 50 real M per shape (9..16384, plus 5..80 for 4096x1536). A point with no row counts as 1.00:

| N x K | geomean | range on rows kept | M=8139 (us) | M=12000 (us) | M=16200 (us) |
|---|---|---|---|---|---|
| 67584x7168 | 1.39 | 1.00-2.99 | 3961 -> 2683 (1.48x) | 6024 -> 4146 (1.45x) | 7814 -> 6556 (1.19x)* |
| 49408x7168 | 1.52 | 1.08-3.52 | 2904 -> 1993 (1.46x) | 4305 -> 3146 (1.37x) | 5722 -> 3915 (1.46x) |
| 12288x7168 | 1.20 | 1.01-1.45 | 707 -> 489 (1.45x) | 1037 -> 727 (1.43x) | 1391 -> 983 (1.42x) |
| 7168x12288 | 1.25 | 0.98-1.72 | 679 -> 490 (1.39x) | 1026 -> 743 (1.38x) | 1363 -> 947 (1.44x) |
| 7168x6144 | 1.23 | 0.99-1.57 | 361 -> 261 (1.38x) | 523 -> 383 (1.36x) | 715 -> 491 (1.46x) |
| 18432x1536 | 1.26 | 0.96-1.43 | 316 -> 221 (1.43x) | 433 -> 317 (1.37x) | 591 -> 432 (1.37x) |
| 4096x1536 | 1.25 | 1.04-1.79 | 75 -> 53 (1.41x) | 100 -> 73 (1.37x) | 135 -> 100 (1.36x) |

\* At M=16200 the default output itself is wrong: 0.35% of the outputs are more than 5% off fp32, in 57 whole rows. The
tuned output has 0 such outputs. At 15887 the default gets 0.71% wrong and the tuned output is correct (1.44x).

Every tuned output is allclose (2e-2) to the default where the default is correct, and has 0 outputs more than 5% off
the fp32 reference.

Pruning rule: a row is kept only if the measured real M of its bucket have geomean >= 1.05 and none is below 0.95. That
dropped 3 candidate rows: 67584x7168 M=16 (1.04x), 7168x12288 M=512 (min 0.88x at M=512), and 7168x6144 M=512 (min
0.93x). Those buckets keep the default.

BF16 rows (us, main's table -> this branch):

| N x K | M | main | this PR | speedup |
|---|---|---|---|---|
| 7168x14336 | 4 | 38.02 (torch) | 32.03 (FlyDSL) | 1.19x |
| 8192x7168 | 4 | 22.71 (torch) | 18.60 (FlyDSL) | 1.22x |
| 8192x7168 | 8 | 23.47 (torch) | 18.92 (FlyDSL) | 1.24x |
| 28672x7168 | 4 | 64.19 (torch) | 59.74 (FlyDSL) | 1.07x |
| 12288x128 | 700 | 9.48 (FlyDSL M=1024 row) | 8.49 (hipBLASLt) | 1.12x |
| 12288x128 | 1024 | 10.49 (FlyDSL) | 9.64 (hipBLASLt) | 1.09x |
| 12288x128 | 16384 | 113.16 (FlyDSL) | 92.31 (hipBLASLt) | 1.23x |

Every BF16 output is allclose to main's.

<details><summary>FP8 per-bucket results (row key -> measured M, geomean, min)</summary>

| N x K | bucket (row key) | M measured | geomean | min | verdict |
|---|---|---|---|---|---|
| 67584x7168 | 16 | 9 12 16 | 1.04 | 1.03 | DROP |
| 67584x7168 | 32 | 20 25 28 31 | 1.07 | 1.06 | keep |
| 67584x7168 | 64 | 35 49 57 64 | 1.19 | 1.07 | keep |
| 67584x7168 | 128 | 100 115 122 | 1.95 | 1.94 | keep |
| 67584x7168 | 256 | 140 158 190 223 241 | 2.66 | 2.29 | keep |
| 67584x7168 | 512 | 270 302 380 400 439 470 512 | 1.09 | 1.00 | keep |
| 67584x7168 | 1024 | 563 607 702 825 979 | 1.34 | 1.28 | keep |
| 67584x7168 | 2048 | 1114 1217 1536 1789 2048 | 1.41 | 1.30 | keep |
| 67584x7168 | 4096 | 2304 2786 3244 3663 4096 | 1.45 | 1.35 | keep |
| 67584x7168 | 8192 | 6000 8139 10000 12000 14000 15000 | 1.49 | 1.45 | keep |
| 67584x7168 | gl0>15872 | 15887 16200 16384 | 1.23 | 1.09 | keep |
| 49408x7168 | 16 | 9 12 16 | 1.15 | 1.14 | keep |
| 49408x7168 | 32 | 20 25 28 31 | 1.22 | 1.19 | keep |
| 49408x7168 | 64 | 35 49 57 64 | 1.49 | 1.32 | keep |
| 49408x7168 | 128 | 100 115 122 | 2.38 | 2.37 | keep |
| 49408x7168 | 256 | 140 158 190 223 241 | 3.17 | 2.72 | keep |
| 49408x7168 | 512 | 270 302 380 400 439 470 512 | 1.28 | 1.17 | keep |
| 49408x7168 | 1024 | 563 607 702 825 979 | 1.21 | 1.08 | keep |
| 49408x7168 | 2048 | 1114 1217 1536 1789 2048 | 1.43 | 1.29 | keep |
| 49408x7168 | 4096 | 2304 2786 3244 3663 4096 | 1.44 | 1.33 | keep |
| 49408x7168 | 8192 | 6000 8139 10000 12000 14000 15000 15887 16200 | 1.46 | 1.37 | keep |
| 49408x7168 | gl0 16384 | 16384 | 1.39 | 1.39 | keep |
| 12288x7168 | 16 | 9 12 16 | 1.12 | 1.03 | keep |
| 7168x12288 | 16 | 9 12 16 | 1.48 | 1.28 | keep |
| 12288x7168 | 32 | 20 25 28 31 | 1.30 | 1.29 | keep |
| 7168x12288 | 32 | 20 25 28 31 | 1.37 | 1.36 | keep |
| 12288x7168 | 128 | 100 115 122 | 1.13 | 1.09 | keep |
| 7168x12288 | 128 | 100 115 122 | 1.42 | 1.34 | keep |
| 7168x12288 | 256 | 140 158 190 223 241 | 1.48 | 1.27 | keep |
| 12288x7168 | 512 | 270 302 380 400 439 470 512 | 1.11 | 1.03 | keep |
| 7168x12288 | 512 | 270 302 380 400 439 470 512 | 1.10 | 0.88 | DROP |
| 12288x7168 | 1024 | 563 607 702 825 979 | 1.25 | 1.08 | keep |
| 7168x12288 | 1024 | 563 607 702 825 979 | 1.06 | 0.98 | keep |
| 12288x7168 | 2048 | 1114 1217 1536 1789 2048 | 1.23 | 1.01 | keep |
| 7168x12288 | 2048 | 1114 1217 1536 1789 2048 | 1.27 | 1.07 | keep |
| 12288x7168 | 4096 | 2304 2786 3244 3663 4096 | 1.34 | 1.25 | keep |
| 7168x12288 | 4096 | 2304 2786 3244 3663 4096 | 1.29 | 1.14 | keep |
| 12288x7168 | 8192 | 6000 8139 10000 12000 14000 15000 15887 16200 | 1.40 | 1.37 | keep |
| 7168x12288 | 8192 | 6000 8139 10000 12000 14000 15000 15887 16200 | 1.40 | 1.35 | keep |
| 12288x7168 | gl0 16384 | 16384 | 1.31 | 1.31 | keep |
| 7168x12288 | gl0 16384 | 16384 | 1.31 | 1.31 | keep |
| 7168x6144 | 16 | 9 12 16 | 1.46 | 1.26 | keep |
| 7168x6144 | 32 | 20 25 28 31 | 1.32 | 1.28 | keep |
| 7168x6144 | 128 | 100 115 122 | 1.19 | 1.14 | keep |
| 7168x6144 | 256 | 140 158 190 223 241 | 1.40 | 1.16 | keep |
| 7168x6144 | 512 | 270 302 380 400 439 470 512 | 1.09 | 0.93 | DROP |
| 7168x6144 | 1024 | 563 607 702 825 979 | 1.07 | 0.99 | keep |
| 7168x6144 | 2048 | 1114 1217 1536 1789 2048 | 1.26 | 1.06 | keep |
| 7168x6144 | 4096 | 2304 2786 3244 3663 4096 | 1.29 | 1.15 | keep |
| 7168x6144 | 8192 | 6000 8139 10000 12000 14000 15000 15887 16200 | 1.40 | 1.36 | keep |
| 7168x6144 | gl0 16384 | 16384 | 1.33 | 1.33 | keep |
| 18432x1536 | 512 | 400 439 470 512 | 1.38 | 1.30 | keep |
| 18432x1536 | 1024 | 563 607 702 825 979 | 1.06 | 0.96 | keep |
| 18432x1536 | 2048 | 1114 1217 1536 1789 2048 | 1.21 | 1.11 | keep |
| 18432x1536 | 4096 | 2304 2786 3244 3663 4096 | 1.30 | 1.20 | keep |
| 18432x1536 | 8192 | 6000 8139 10000 12000 14000 15000 15887 16200 | 1.36 | 1.31 | keep |
| 18432x1536 | gl0 16384 | 16384 | 1.25 | 1.25 | keep |
| 4096x1536 | 8 | 5 | 1.19 | 1.19 | keep |
| 4096x1536 | 16 | 9 10 12 16 | 1.19 | 1.14 | keep |
| 4096x1536 | 32 | 20 25 28 31 | 1.09 | 1.04 | keep |
| 4096x1536 | 64 | 35 40 49 57 64 | 1.07 | 1.04 | keep |
| 4096x1536 | 128 | 80 100 115 122 128 | 1.27 | 1.24 | keep |
| 4096x1536 | 256 | 140 158 190 223 241 | 1.39 | 1.24 | keep |
| 4096x1536 | 512 | 270 302 380 400 439 470 512 | 1.65 | 1.39 | keep |
| 4096x1536 | 2048 | 1114 1217 1536 1789 2048 | 1.15 | 1.06 | keep |
| 4096x1536 | 4096 | 2304 2786 3244 3663 4096 | 1.27 | 1.16 | keep |
| 4096x1536 | 8192 | 6000 8139 10000 12000 14000 15000 15887 16200 | 1.34 | 1.26 | keep |
| 4096x1536 | gl0 16384 | 16384 | 1.25 | 1.25 | keep |

</details>

## Testing

- [ ] Unit tests added or updated: config only.
- [x] Performance benchmarks run: tables above (MI355X).
- [ ] Tested on MI250X: no; gfx950-only rows.
- [ ] Tested on MI300X: no; gfx950-only rows.
- `python3 -m unittest op_tests.tuning_tests.test_csv_validation op_tests.tuning_tests.test_config_shape_collision
  op_tests.tuning_tests.test_a16w16_tuned_config_lookup` (CPU, `GPU_ARCHS=gfx950`): 89 pass. The 2 errors are the
  GPU-probe tests (`No gfx arch found in rocminfo output`), and unmodified main shows the same 2 in that container.

## Documentation

- [x] No documentation change is needed: tuned-config rows only.

## Dependencies

- [x] No new third-party dependencies added

## Breaking Changes

None. Only gfx950 / 256-CU keys that had no row are added. The exception is BF16 12288x128 M=1024, whose FlyDSL row is
replaced by a faster hipBLASLt one.

## PR Self-Review

### Reviewed revision

cd4f63341 (update after the automated self-review comment).

### Behavior and intent

Kimi-K3.1 TP1 prefill and DP16 decode GEMMs, and the DSpark drafter's decode GEMMs, move from the untuned default to
tuned FlyDSL or hipBLASLt kernels. 67584x7168 at 15873 <= M <= 16384 no longer runs the CK default, which is wrong there.

### Validation and unverified scope

- Validated: the production-op timing and correctness above, on the nightly image (aiter e62e1a7e3), back to back with
  main's tables on one GPU. The CPU tuning tests above.
- Not verified:
  - other hipBLASLt builds: the two hipBLASLt solidx are those of ROCm 7.2.4's hipBLASLt;
  - an end-to-end serving A/B on this exact branch. Our serving runs used the same rows from an overlay on aiter
    0f8e5c18d (Kimi-K3.1 PP8 prefill, 1.3-1.5x on these GEMMs at 8K/16K chunks);
  - `--run_config` through each tuner.

### PR-specific question

(Answer the automated comment's question.)

### Changed op tests

None.

---

## Notes for the user (not part of the PR text)

- Dropped from the original tables after the re-time on main:
  - prefill BF16 12288x128 at M 16..512 and lm_head M=1: main has since gained K3.1 rows (#8245); ours tie or lose
    (0.89-1.05x);
  - decode BF16 7168x6144 M=4/8: main has the same kernel;
  - decode BF16 12288x128 M=5/20/40/80: tie with main's FlyDSL rows;
  - decode BF16 28672x7168 M=64: hipBLASLt solidx 21856 fails with HIPBLAS_STATUS_INTERNAL_ERROR on this image;
  - FP8 decode 4096x1536 M=128: duplicate key with the prefill row.
- For the ATOM f_a question (row 15): for 12288x128 at M 1-80, main's kimik3 rows are FlyDSL and so are ours (2.3-3.1 us,
  tie). No hipBLASLt or torch row wins there.
- Raw logs: `scratch/upstream/tools/logs/` (`a8w8*_{base,tuned}_*.log`, `bf16b_*.log`); scripts `retime_aiter*.sh`,
  `summ_a8w8.py`, `bucket_a8w8.py`.
