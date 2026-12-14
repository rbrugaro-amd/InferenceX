# Draft comment for ROCm/aiter#8641 (do not post without the user's OK)

Target: https://github.com/ROCm/aiter/pull/8641 "[FlyDSL] [MoE] [Config] MXMOE GEMM1 _ks2_ad1_ps for MiniMax-M3.1 TP1
prefill: deeper K pipeline, padding skipped" (open, draft; stacked on #8589). Tracker row 9.

---

Kimi-K3.1 TP1 prefill numbers for `_ps` / `_ks2_ad1_ps`, another shape this targets.

**Shape.** Kimi-K3.1 PP8xTP1 prefill MoE: 896 experts, model_dim 3584, inter_dim 3072, top-16, SiTUv2, A4W4 per_1x32
(`AITER_SITUV2_A4W4=1`). At 8192 tokens an expert gets about 146 routed rows on average, so most experts get a second
128-row sort block that is mostly padding. This is the case `_ps` (skip all-padding sub-tiles) is built for.

**Setup.** MI355X (gfx950, 256 CUs). The PR's `mxfp4_gemm1.py`, `mxfp4_gemm_common.py`, `mxfp4_gemm1_kernels.py`,
`mxfp4_kname.py`, `aot/flydsl/mxfp4_moe.py` and `fused_moe.py` (with the #8589 / #9059 stack) applied over aiter 0f8e5c18d
plus the per-expert 4 GiB re-base (#8297). The production `aiter.fused_moe`, one table per process
(`AITER_CONFIG_FMOE`), same seed, so every variant gets the same inputs. Time per call from `run_perftest` over 30 iterations. Only stage 1 changes between
variants; stage 2 is `flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128` in every variant.

fused_moe time (us), uniform routing. The change in brackets is against the same stage-1 tile without the PR's tokens:

| stage-1 kernel (BM 128) | 1800 tok | 3500 tok | 8139 tok | 12000 tok |
|---|---|---|---|---|
| heuristic fallback (`..._situv2_xcdN`, no tuned row) | 2944.6 | 2972.3 | 4698.5 | 5100.6 |
| `flydsl_mxmoe_g1_a4w4_128x256x256_situv2` (no PR tokens) | 2947.0 | 2976.0 | 4600.8 | 5013.2 |
| `..._situv2_ps` | 2929.4 (-0.6%) | 2965.7 (-0.3%) | 4355.8 (**-5.3%**) | 5003.7 (-0.2%) |
| `..._ks2_ad1_ps` | 2929.4 (-0.6%) | 2961.9 (-0.5%) | 4344.9 (**-5.6%**) | 4988.4 (-0.5%) |
| `..._ks3_ad1_ps` | 2925.7 (-0.7%) | 2962.5 (-0.5%) | 4349.5 (-5.5%) | 5017.1 (+0.1%) |
| `..._ks2_ad1` (no `_ps`) | 2944.7 (-0.1%) | 2980.1 (+0.1%) | 4570.0 (-0.7%) | 5020.0 (+0.1%) |

Against the heuristic fallback that Kimi-K3.1 gets today, `_ks2_ad1_ps` is -7.5% at 8139 tokens and -2.2% at 12000.

- **Bitwise:** every variant's output is bitwise equal to the stage-1 kernel without the PR, at all four sizes.
- **Almost all of the gain comes from `_ps`.** `_ks2_ad1` alone gives at most -0.7%. With `_ps`, `ks2`/`ad1` adds up to 0.3%.
- **Second session, public base + #8297, tuned with the PR's tokens in the tuner:** with `_ps` on the 8192 / 16384 rows,
  fused_moe is -6.1 to -6.9% at 8K tokens and -3.4% at 16384. It is about 0 below 8K, where an expert has one sort block.
- **Skewed routing** (logit bias std 2, closer to real routing): the gain at 8139 tokens drops to about -1.9%, because
  fewer experts have a mostly empty block.

**Rows we would add once this lands** (Kimi-K3.1 TP1, A4W4, E=896, inter_dim 3072). They are the same as the rows in our
config PR (`upstream/aiter-k31-tuned-moe`), with stage 1 switched to the `_ps` kernel at 8192 / 16384:
- `8192`, BM128: `flydsl_mxmoe_g1_a4w4_128x256x256_situv2_ps` + `flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128_sp801`
- `16384`, BM128: the same pair.

We can push these as a follow-up after the PR merges, or send them to your branch, whichever you prefer.

---

Internal sources (not for the comment): `src/moe-k31-prefill/pr8641/logs/ab_*.log`, `compare.txt`;
`notes/MOE_PREFILL_OPTIONS_2026-12-08.md` (offsite section, branch rbrugaro/k31-moe-tune-offsite @581b3d8b5);
`notes/MOE_STAGE2_P1_2026-12-09.md`.
