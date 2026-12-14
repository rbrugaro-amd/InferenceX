# PR draft: ROCm/aiter, branch `upstream/aiter-k31-tuned-moe`

- Fork branch: https://github.com/rbrugaro-amd/aiter/tree/upstream/aiter-k31-tuned-moe
- Base: ROCm/aiter main 6b029d131. Head: 3ad4d27d5 (1 commit).
- Title: `[Config] Kimi-K3.1 gfx950: A4W4 MXFP4 MoE rows for TP1 prefill (E=896, inter_dim=3072)`
- Tracker rows 10 (offsite tune) and 16 (stage-2 `_sp801`). Row 9 (`_ps` from #8641) is not included: it needs #8641.
  See `aiter-8641-comment.md`.

---

## Summary

Adds four tuned rows to `kimik3_a4w4_tuned_fmoe.csv`, plus the untuned list, for the Kimi-K3.1 MoE at TP1: model_dim
3584, inter_dim 3072, 896 experts, top-16, SiTUv2, A4W4 per_1x32, gfx950 / 256 CUs, at the 2048, 4096, 8192 and 16384
token buckets.

## Motivation

Kimi-K3.1 with TP1 experts (PP8xTP1 prefill, `AITER_SITUV2_A4W4=1`) has no tuned row at inter_dim 3072 / E=896. Main's
Kimi-K3 rows are for inter_dim 384 (TP8) and for E=56, so every prefill chunk takes the heuristic MXMOE fallback.

## Changes

| token | block_m | stage 1 | stage 2 |
|---|---|---|---|
| 2048 | 64 | `flydsl_mxmoe_g1_a4w4_64x256x256_nt_situv2_xcd2` | `flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x256_atomic_nt_sbm64` |
| 4096 | 128 | `flydsl_mxmoe_g1_a4w4_128x256x256_situv2` | `flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_nt_sbm128` |
| 8192 | 128 | `flydsl_mxmoe_g1_a4w4_128x256x256_situv2` | `flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128_sp801` |
| 16384 | 128 | same as 8192 | same as 8192 |

- The rows come from the 2-stage tuner (`--mxfp4-flydsl`, staged search of BM 64/128, xcd 1-6, stage-2 BK128/256,
  persist, reduce/scatter) on aiter 0f8e5c18d + #8297.
- At 8192/16384 the stage-2 tile order is then switched to `_sp801`. It parses on main (`mxfp4_kname`), and its output is
  bit-identical to the unswitched kernel.
- Every kernel name exists on main.

## Performance (if applicable)

MI355X (gfx950, 256 CUs). Image `rocm/atom-dev:nightly_202612071510` (aiter e62e1a7e3: the same MoE code and kimik3 table
as main 6b029d131). One GPU, `AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1` (as served).

Method: the production `aiter.fused_moe` with random MXFP4 weights. The tables alternate in one process
(`AITER_CONFIG_FMOE` = main's `tuned_fmoe.csv`, or main's plus these rows). Median of 3 x 20 calls.

| tokens | routing | main (fallback), us | this PR, us | change | output md5 vs main |
|---|---|---|---|---|---|
| 1800 | uniform | 2931.9 | 2593.3 | **-11.5%** | differs (64-row tiles; atomic stage 2) |
| 4000 | uniform | 2969.1 | 2932.4 | -1.2% | equal |
| 8139 | uniform | 4763.3 | 4550.7 | **-4.5%** | equal |
| 12000 | uniform | 5114.1 | 4984.1 | -2.5% | equal |
| 16200 | uniform | 6848.8 | 6768.4 | -1.2% | equal |
| 8139 | skewed (logit bias std 2) | 3194.4 | 3142.3 | -1.6% | equal |
| 12000 | skewed | 4348.8 | 4288.4 | -1.4% | equal |

Of the -4.5% at 8139 tokens, the `_sp801` stage 2 accounts for 1.4 points: the same rows without it give -3.1%.

The 2048 row's stage 2 accumulates atomically, so its output is not bit-reproducible run to run. Its tuner error ratio is
1.1%, in line with the other rows (1.2%).

## Testing

- [ ] Unit tests added or updated: config only.
- [x] Performance benchmarks run: the table above.
- [ ] Tested on MI250X / MI300X: no; gfx950 rows.
- `op_tests.tuning_tests.test_csv_validation`, `test_config_shape_collision` and `test_a16w16_tuned_config_lookup` (CPU,
  `GPU_ARCHS=gfx950`): 89 pass. The 2 errors are the same GPU-probe errors as on unmodified main.

## Documentation

- [x] No documentation change is needed: tuned-config rows only.

## Dependencies

- [x] No new third-party dependencies added

## Breaking Changes

None. These are new keys only.

## PR Self-Review

### Reviewed revision

3ad4d27d5

### Behavior and intent

The Kimi-K3.1 TP1 prefill MoE runs tuned kernel pairs instead of the heuristic fallback.

### Validation and unverified scope

- Validated: the production fused_moe A/B above, on the nightly image (main's MoE code), with uniform and skewed routing.
- Not verified:
  - real-model routing in serving on this exact branch. We served the same rows (plus #8641's `_ps`) from an overlay on
    aiter 0f8e5c18d;
  - a model accuracy run with these rows alone.

### PR-specific question

(Answer the automated comment's question.)

### Changed op tests

None.

---

## Notes for the user (not part of the PR text)

- Overlap:
  - #8763 (open, whx-sjtu) edits `kimik3_a4w4_tuned_fmoe.csv` for inter_dim 384 and E=56 rows, with no key overlap. A
    rebase may be needed if it lands first; the conflict is only adjacent lines.
  - #8641 (open draft) adds `_ps`. Once it lands, switch stage 1 of the 8192/16384 rows to `..._situv2_ps` (-6 to -7% more
    at 8K with uniform routing, about -2% with skew).
- Gains are modest except at 2048 tokens. The 8K bucket is what the 8K-chunk prefill hits.
- Logs: `scratch/upstream/tools/logs/moe.log`. Tables: `scratch/upstream/tools/moe_offsite{,_sp801}.csv`.
