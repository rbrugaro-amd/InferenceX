# Results: Kimi-K3.1-Pro prefill MXFP4 fused-MoE tuning, 2026-12-08

Run by Claude Code (model `claude-fable-5-2`) on one 8 x MI355X (gfx950) node. Every number below comes from a log
under `out/`; the file is named next to each table so it can be checked.

## Outcome
- The README's success criterion is **not met**: at 8192 tokens the tuned row beats the heuristic fallback by about
  2-6%, not 10%. The tuner's pick for 8192 is the fallback's own kernel pair without the `_xcd2` suffix on stage 1.
- Porting ROCm/aiter#8641 adds about 4% more at 8192 tokens (6.9% in total against the fallback), with bit-identical
  output. Only its padding skip (`_ps`) helps on this shape.
- Neither closes the gap to the weight-read time. Stage-1 time follows the number of 128-row sort blocks, not the
  number of live rows (see "Where the stage-1 time goes").

## Environment
| item | README | this run (`out/env.txt`, `out/aiter_checkout.txt`) |
|---|---|---|
| image | `rocm/atom-dev:nightly_202611271632` | same, digest `sha256:38767a04...ebe733` |
| ROCm / torch | 7.2.4 / 2.10.0+rocm7.2.4 | 7.2.4 / `2.10.0+rocm7.2.4.lw.git3d3aa833` |
| FlyDSL | 0.5.3 | 0.5.3 |
| aiter | `0f8e5c18` + #8297 | same; the cherry-pick applied without conflicts |

Deviations:
- `env.txt` records the card series as "AMD Radeon Graphics": `rocm-smi` inside the container does not know the
  product name. The host reports AMD Instinct MI355X, gfx950, for all 8 GPUs.
- With one shape per input file the tuner uses one GPU (`tuning 1 shapes across 1 GPUs`) whatever `--mp` says.
- No `profile_b*.csv` exists. `Mxfp4FlydslTuner.post_process` discards its arguments, so `-o2` is never written in
  latency mode. Every screened kernel and validated pair is in `out/tune_b<tokens>.log`.
- `tune.sh` step 4 was wrong and is fixed in this commit: a bare `--run_config` runs the kernels the op picks itself
  and ignores `-o`, so the script re-timed the fallback. That log is kept as `out/ab/fallback_from_tune_sh_step4.log`.
  `out/tuned_run_config.log` is a copy of `out/ab/staged_r1.log`, produced by the corrected command
  (`AITER_CONFIG_FMOE=<merged csv> ... --run_config`), not by the `tune.sh` run recorded in `out/run.log`.
- Another user's idle container (`sleep infinity`) was on the node. `rocm-smi --showpids` listed no GPU process at
  the start, after the tuning run, or after the last measurement.

## 1. Staged tuning (`tune.sh`, README procedure)
All four buckets tuned, no failed shapes; the chosen rows record `err` 1.1-1.2%, under `--errRatio 0.05`.
Source: `out/kimik31_tp1_a4w4_tuned_fmoe.csv`, `out/status.txt`, `out/baseline_run_config.log` (fallback names).

| bucket | fallback stage 1 / stage 2 | tuned stage 1 / stage 2 | tuner us | search time |
|---|---|---|---|---|
| 8192 | `128x256x256_situv2_xcd2` / `t128x256x128_reduce_sbm128` | `128x256x256_situv2` / same | 4470 | 298 s |
| 16384 | `128x256x256_situv2_xcd3` / `t128x256x128_reduce_sbm128` | `128x256x256_situv2` / same | 6621 | 261 s |
| 4096 | `128x256x256_situv2` / `t128x256x128_reduce_sbm128` | same / `t128x256x128_reduce_nt_sbm128` | 3021 | 333 s |
| 2048 | `128x256x256_situv2` / `t128x256x128_reduce_sbm128` | `64x256x256_nt_situv2_xcd2` / `t64x256x256_atomic_nt_sbm64` | 2761 | 203 s |

The staged search screens only the stage-1 variants the tuner's rows-per-expert pruning keeps: 12 of 78 at 8192 and
16384, 21 of 78 at 4096 and 2048. `--mxfp4-search-mode full` would validate 2,592 pairs per bucket; it was not run.

## 2. Production-op timing, fallback against tuned
`gemm_moe_tune.py --mxfp4-flydsl -i val_shapes.csv --run_config`, us per call, three runs each, alternating. Every
tuned log has zero "heuristic MXMOE fallback" lines; every fallback log has eight. All rows report status OK.

Session A, unpatched tree (`out/ab/`), in a second container built the way `tune.sh` builds its own:

| tokens (bucket) | fallback runs | fallback median | staged runs | staged median | change |
|---|---|---|---|---|---|
| 8139 (8192) | 4731, 4734, 4772 | 4734 | 4422, 4444, 4443 | 4443 | -6.1% |
| 8192 (8192) | 4566, 4727, 4773 | 4727 | 4429, 4455, 4455 | 4455 | -5.8% |
| 3500 (4096) | 3230, 2970, 2970 | 2970 | 2909, 2961, 2960 | 2960 | -0.3% |
| 12000 (16384) | 4953, 4963, 4956 | 4956 | 4868, 4914, 4911 | 4911 | -0.9% |
| 1800 (2048) | 2982, 2897, 2954 | 2954 | 2524, 2587, 2605 | 2587 | -12.4% |

Session B, the same container after the #8641 port was applied (`out/port8641/ab/`). "staged + `_ps`" is
`out/port8641/kimik31_tp1_a4w4_tuned_ps_fmoe.csv`: the staged table with `_ps` appended to stage 1 of the 8192 and
16384 rows.

| tokens (bucket) | fallback | staged | staged + `_ps` | staged vs fallback | staged + `_ps` vs fallback |
|---|---|---|---|---|---|
| 8139 (8192) | 4557 | 4455 | 4280 | -2.2% | -6.1% |
| 8192 (8192) | 4543 | 4415 | 4228 | -2.8% | -6.9% |
| 3500 (4096) | 2971 | 2966 | 2968 | -0.2% | -0.1% |
| 12000 (16384) | 4947 | 4904 | 4877 | -0.9% | -1.4% |
| 1800 (2048) | 2952 | 2603 | 2601 | -11.8% | -11.9% |

**Open point: the fallback moved between the sessions, the staged row did not.** At 8139 tokens the fallback took
4731-4772 us in all five runs on the unpatched tree (two in `tune.sh`'s container, three in session A) and
4547-4616 us in the three runs after the port, about 4% less; the staged row stayed within 1% (4443 and 4455).
That is why the staged gain reads 6% in session A and 2-3% in session B. Two explanations fit and neither was
tested: the port changes the code generated for the fallback's `_xcd2` stage-1 kernel although that name carries
no new token, or the node drifted. Re-timing the fallback on the unpatched tree directly after a patched run
would separate them. Against the unpatched fallback of session A, "staged + `_ps`" at 8192 tokens is -10.6%
(4228 against 4727); that comparison crosses the two sessions and is not a like-for-like measurement.

## 3. ROCm/aiter#8641 port
#8641 (`51e45ff31`, a draft, written for MiniMax-M3.1's `_bf16q` stage-1 kernel) is stacked on #8589 (`a66993492`,
the `_bf16q` kernel-name token) and #8590 (MiniMax config rows). Port, on `0f8e5c18` + #8297:
1. cherry-pick #8589; one conflict, `.github/scripts/aiter_test.sh`, resolved to the base's version;
2. cherry-pick #8641; one conflict, `aiter/configs/model_configs/minimax_m3_fp4_tuned_fmoe.csv`, resolved to the
   base's version (those rows come from #8590, which was not ported).

`aiter/ops/flydsl/kernels/mxfp4_gemm1.py` merged without conflicts in both. `patches/0001-*.patch` and
`patches/0002-*.patch` are the two resulting commits; `git am` of both onto the base reproduces the measured tree
with an empty diff. No kernel code was written or changed beyond the two cherry-picks.

`g1_variants.py` (adapted from the PR's `op_tests/test_flydsl_mxmoe_gemm1_bf16q.py` to 896 experts, top-16, hidden
3584, inter 3072, SiTUv2) selects a stage-1 kernel through a one-row table, confirms from the launch arguments that
the tokens reached the kernel, compares against the first name, and times `fused_moe_prepare_stage2`
(sort + stage 1 + quant), 20 calls, three alternating rounds.

Equality: 0 differing bytes in the stage-2 input codes and scales of live rows and 0 in the final `fused_moe`
output, in every case run. `_ps` against the base kernel: uniform routing at 8192 tokens (seeds 0 and 1) and at
8139, 16384, 12000, 4096, 3500, 2048, 1800 tokens (seed 1); skewed routing at 8192, 4096, 16384 tokens (seed 2).
`_ks1`, `_ks2`, `_ks3`, `_ad1` and their combinations with `_ps`: 8192 tokens, seed 0 only. Padding rows are not
compared: they differ between two calls of the same unpatched kernel.

Which token matters, 8192 tokens, uniform routing (`out/port8641/g1_variants_8192_sweep.log`):

| stage-1 kernel suffix | us | vs base |
|---|---|---|
| (base) | 2934 | |
| `_ps` | 2750 | -6.2% |
| `_ks1` | 2979 | +1.6% |
| `_ks2` | 2932 | -0.1% |
| `_ks3` | 3294 | +12.3% |
| `_ad1` | 2929 | -0.2% |
| `_ks2_ad1` | 2927 | -0.2% |
| `_ks2_ad1_ps` | 2750 | -6.3% |

`default_k_stages` already returns 2 for this shape, so `_ks2` names the kernel the base already compiles.

`_ps` across sizes (`g1_variants_buckets.log`, `g1_variants_small.log`, `g1_variants_skewed.log`); "skewed" adds a
per-expert offset of standard deviation 2 to the routing logits:

| tokens | routing | sorted rows | padding | base us | `_ps` us | change |
|---|---|---|---|---|---|---|
| 8192 | uniform | 222,464 | 41.1% | 2945 | 2758 | -6.3% |
| 8139 | uniform | 221,312 | 41.2% | 2933 | 2753 | -6.1% |
| 16384 | uniform | 342,912 | 23.6% | 4291 | 4143 | -3.4% |
| 12000 | uniform | 230,016 | 16.5% | 3212 | 3198 | -0.5% |
| 4096 | uniform | 114,688 | 42.9% | 2059 | 2041 | -0.9% |
| 3500 | uniform | 114,688 | 51.2% | 2064 | 2094 | +1.5% |
| 2048 | uniform | 114,688 | 71.4% | 2059 | 2050 | -0.4% |
| 1800 | uniform | 114,688 | 74.9% | 2063 | 2055 | -0.4% |
| 8192 | skewed | 159,872 | 18.0% | 2030 | 1992 | -1.9% |
| 4096 | skewed | 90,752 | 27.8% | 1254 | 1225 | -2.3% |
| 16384 | skewed | 293,376 | 10.6% | 3558 | 3568 | +0.3% |

At 2048 and 1800 tokens the 64-row kernel the tuner picked (`64x256x256_nt_situv2_xcd2`) takes 1816 and 1808 us,
12% under the 128-row kernel with or without `_ps`. `_xcd2` on the 128-row kernel is 3-5% slower than no suffix at
the six sizes it was measured at (8192, 8139, 16384, 12000, 4096, 3500 tokens, patched tree).

## Where the stage-1 time goes
Measured: stage-1 time depends on the number of sorted rows (128-row blocks), not on how many of them are live.
- 1800, 2048, 3500 and 4096 tokens with uniform routing all sort to 114,688 rows (896 blocks, one per expert) and
  all take 2059-2064 us, with 28,800 to 65,536 live rows.
- 8192 tokens: 222,464 rows (1,738 blocks, 1.94 per expert), 2945 us. 16384 tokens: 342,912 rows (2,679 blocks),
  4291 us.
- With skewed routing 8192 tokens sort to 159,872 rows and take 2030 us.

Inference, not measured: each block of an expert reads that expert's weights again, so the cost at 8192 tokens is
set by the extra blocks per expert, and skipping the arithmetic of padding rows cannot remove it. The stage-1
search space has 16-, 32-, 64- and 128-row tiles only. A stage-1 kernel that covers one expert's rows in one pass
over its weights is the change this data points to; none was written or tested here.

## Not done, and limits
- The full (unpruned) search was not run.
- Routing in every measurement is synthetic. The gain from `_ps` ranged from 6% (uniform) to 2% (skewed) of stage 1
  at 8192 tokens; real prefill routing was not measured.
- Nothing was run in the serving image or in a serving engine. `kimik31_tp1_a4w4_tuned_ps_fmoe.csv` needs an aiter
  that carries both patches; an aiter without them does not know the `_ps` token.
- Stage 2 was not changed or studied.
- `_ps` was not added to the 4096 row: its measured effect there (-0.9%, +1.5%) is within run-to-run spread.

## Reproduce
```bash
bash tune.sh                                   # staged tuning and the corrected fallback / tuned timings
# port and stage-1 variants, in a container started as tune.sh starts it, from /app/aiter-test:
G="git -c user.name=k31-moe-tune -c user.email=k31-moe-tune@localhost"
git checkout -f 0f8e5c18dcb5c95f5ea9078fa1f47feeff6293b0 && git cherry-pick -n 81e98d7a3 && $G commit -m base
$G am /work/patches/*.patch
B=flydsl_mxmoe_g1_a4w4_128x256x256_situv2
python3 /work/g1_variants.py --tokens 8192 --seed 0 --skew 0 --rounds 3 --names $B ${B}_ps
AITER_CONFIG_FMOE=/work/out/port8641/kimik31_tp1_a4w4_tuned_ps_fmoe.csv python3 \
  csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mxfp4-flydsl -i /work/val_shapes.csv --run_config
```
