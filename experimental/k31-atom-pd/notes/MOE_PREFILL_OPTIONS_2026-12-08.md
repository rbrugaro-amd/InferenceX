# K3.1 prefill routed MoE (PP8 x TP1, A4W4 MXFP4) on MI355X: code path, tuning state, options (2026-12-08)

Research only. No GPU runs.

## Answer

The routed-MoE GEMMs in the prefill are **untuned** at every token bucket.
- No tuned row in the image's tables matches the prefill shape. aiter therefore falls into its **heuristic "MXMOE fallback"**
  in `fused_moe.py`, `get_2stage_cfgs` (fused_moe.py:5817-5848 at 0f8e5c18d).
- Every prefill step lands in the **8192 bucket**. The profile shows only the `_xcd2` gemm1 variant, and only the 8192
  bucket gets xcd2.
- The heuristic config costs about 4.1 ms per MoE layer per 8K chunk: gemm1 2.66 ms plus gemm2 1.44 ms.
- That is about **2x the HBM floor** for streaming this layer's expert weights. See "Roofline" below.

## 1. Code path and knobs

| layer | what runs | evidence / knob |
|---|---|---|
| ATOM | `Mxfp4MoEMethod` -> `aiter.fused_moe.fused_moe(...)`, gate_mode SEPARATED, SiTUv2 beta 4 / linear_beta 25, `--moe-backend standard`, no EP | `atom/model_ops/moe.py:1548`, `:2586` (ep-main-pp). The Triton MoE path (`ATOM_USE_TRITON_MOE[_A4W4]`) is SwiGLU-only, so it does not apply to SiTUv2. |
| activation dtype | **A4W4**: the activations are quantized to MXFP4 by `per_1x32_mx_quant_fp4_n3584...` | `AITER_SITUV2_A4W4=1` in the prefill env. The default without it is a16w4 (bf16 A). `AITER_SITUV2_A8W4=1` gives a8w4. See `aiter/moev2/policy.py:90-101`. |
| config lookup | key `(gfx950, 256, padded_M, 3584, 3072, 896, 16, Situv2, bf16, fp4x2, fp4x2, per_1x32, g1u1, 0)`, where `padded_M` = next power of two (4097..8192 -> 8192). Tables come from `/tmp/aiter_configs/tuned_fmoe.csv`, which merges `configs/tuned_fmoe.csv` with every `model_configs/*tuned_fmoe*.csv` (`AITER_CONFIG_FMOE` overrides). | `aiter/moev2/shapes.py:get_padded_M`, `jit/core.py:323` |
| kernel family | **FlyDSL "MXMOE" port**, not CK and not asm. Stage 1 is `mxfp4_gemm1.py` (`gemm1_a4w4_port_*`: gate+up GEMM + SiTUv2 + MXFP4 re-quant of the intermediate, `inline_quant=False`). Stage 2 is `mxmoe_dispatcher.mxfp4_moe_gemm2` (`gemm2_a4w4_port_*_reduce`): token-major partials, then `moe_reduction_fp8_bf16_t16_n3584` (fixed-order top-16 sum, fp8 route output because `AITER_FLYDSL_STAGE2_FP8=1`). | Profile kernel names. Log: `using heuristic MXMOE fallback (kn1=..., kn2=...)` |
| fallback heuristic | `bm = 64 if token < 512 else 128`. `xcd = clamp(ceil(ceil(token*topk/E)/bm), 1, 6)`. kn1 = `flydsl_mxmoe_g1_a4w4_{bm}x256x256_situv2[_xcdN]`, kn2 = `flydsl_moe2_layout_afp4_wfp4_bf16_t{bm}x256x128_reduce_sbm{bm}` | `AITER_MXMOE_FALLBACK=1` (default) enables it. `AITER_FLYDSL_FORCE` |

Note on the 4 GiB fix: w1 is 9.9 GB and w2 is 4.9 GB per layer at TP1.
- aiter #8297 (`81e98d7a3`, "re-base each expert's MXFP4 weights past 4 GiB") is upstream **after** 0f8e5c18d.
- Without it, the K3.1 PP8xTP1 GSM8K is 0.023 on A4W4. Our run scored 395/400.
- So the image must carry that fix or an equivalent. Verify with `grep _expert_i32_buffer_tiles /app/aiter-test/aiter/ops/flydsl/kernels/mxfp4_gemm1.py`.
- This matters for any kernel port: port onto the fixed file.
- The native A4W4 stage 2 (`mxfp4_gemm2`) *refuses* W past 4 GiB. Only the layout/reduce stage-2 family can run our w2.

## 2. Tuned vs untuned (logs + image tables)

Logs: prefill0 of `20261208T1018Z...prof-v2`, and the live `20261208T1640Z...g9` run, which is identical.
- 13 buckets were checked: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 and 8192.
- Every one logs `[fused_moe] using 2stage default` and `no tuned FlyDSL config ... using heuristic MXMOE fallback`, 16 times each (2 per PP stage).

| bucket | heuristic kn1 / kn2 |
|---|---|
| 1-256 | `g1_a4w4_64x256x256_situv2` / `t64x256x128_reduce_sbm64` |
| 512-4096 | `g1_a4w4_128x256x256_situv2` / `t128x256x128_reduce_sbm128` |
| **8192 (all prefill chunks)** | `g1_a4w4_128x256x256_situv2_xcd2` / `t128x256x128_reduce_sbm128` |

FlyDSL AOT has no prebuilt entry for `mxfp4_moe_gemm1`, `mxmoe_gemm2` or `moe_reduction`, so they are JIT-traced at warm-up. That is a startup cost only.

Tables in the image (0f8e5c18d) and in upstream main (b50e5d398, 2026-12-08) for E=896 / inter 3072 / gfx950:
- **A4W4: none.**
  - `kimik3_a4w4_tuned_fmoe.csv` covers inter **384** (TP8, E=896) and inter 3072 at **E=56** (EP16 wide-EP), but not E=896 / inter 3072.
  - The asm "fused prefill producer" (#8020) is inter-384 only.
- A8W4: one row, `kimik3_a8w4_tuned_fmoe.csv`, at token 4096. It costs 4.83 ms (us1 3150 + us2 1680) for **4096** tokens, which is much worse than our A4W4 at 8192. Do not switch to A8W4.
- gfx1250 grouped rows for E=896 / inter 3072 exist, but they are irrelevant here.

A tuner exists and covers this kernel family:
- It is `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mxfp4-flydsl`, a coupled (g1, g2) search with `staged` or `full` modes, plus `--fast-scan`, `--run_config`, `--compare` and `--mp`.
- It is in the image, and it is the method used for every kimik3 row.
- Inputs: the untuned CSV and a template are ready in `src/moe-k31-prefill/`. See the experiment below.

## Roofline (why there is headroom)

Per layer at a full 8K chunk: 131,072 (token, expert) rows, about 146 rows per expert.

| | FLOP | weight bytes (fp4 + e8m0) | now | HBM floor (8 TB/s) | FP4 compute floor (~10 PF) |
|---|---|---|---|---|---|
| gemm1 (N=6144, K=3584) | 5.77 TF | ~10.5 GB | 2.66 ms (2.2 PF/s, ~4 TB/s) | ~1.3 ms | 0.58 ms |
| gemm2 (N=3584, K=3072) | 2.89 TF | ~5.2 GB | 1.44 ms (2.0 PF/s, ~3.6 TB/s) | ~0.65 ms | 0.29 ms |

- At about 146 rows per expert, the arithmetic intensity is about 590 FLOP/B, below the ~1250 FLOP/B ridge. **The MoE is weight-bandwidth bound.**
- The knobs that matter are:
  - weight bytes per useful row: tile M, how often each expert's W is re-streamed, and xcd/L2 grouping;
  - padding: with BM=128, 146 rows need 2 M-tiles, so 57% of the computed rows are real; BM=64 gives 76%;
  - the chunk size.
- 70-75% of HBM is a realistic target. That gives about 1.8 + 0.9 ms against 4.1 ms now.

## 3. Upstream (ROCm/aiter, ROCm/ATOM, vLLM/SGLang)

| item | status | what | gain | applicable to our image |
|---|---|---|---|---|
| aiter tuner `--mxfp4-flydsl` (in image) | merged | Coupled MXMOE g1/g2 search | Typically 4-25% over the heuristic on new shapes. MiniMax TP1, the same inter 3072: 4-24% (#9060). GLM-5.3-Flash (#6435) kept rows only when at least 2% faster. | **Yes, as is.** CSV mount only. |
| [aiter #9060](https://github.com/ROCm/aiter/pull/9060) (`9b1c3072e`), MiniMax-M3 TP1 MXFP4 prefill rows, inter 3072 | merged 12-05 | Winner at 4K-32K tokens: `g1 128x256x256 _bf16q` + `moe2_layout ... t128x256x256_reduce_persist_sbm128`. Note the **BK=256 / persist** g2 against our heuristic t128x256x128 non-persist. | -4 to -24% MoE | The `_bf16q` g1 needs #9059 (`81abf61db`, post-image). The persist / BK256 g2 should already be tunable in the image. |
| [aiter #8641](https://github.com/ROCm/aiter/pull/8641) MXMOE GEMM1 `_ks2_ad1_ps` (deeper K pipeline + **skip all-padding sub-tiles**) | open draft, stacked on #8590/#9059 | Targets exactly BM128 / BN256 TP1 prefill with partly empty M-tiles | MiniMax TP1: GEMM1 747->728 us. MoE layer -100 us. E2E PP4xTP1 **+13%** | Medium port: `mxfp4_gemm1.py` + kname tokens, onto a file that has the 4 GiB fix. A good fit for our 146 rows/expert. |
| [aiter #9429](https://github.com/ROCm/aiter/pull/9429) `situv2f` shared-exp SiTUv2 epilogue (A4W4 g1) | open draft (12-08) | 3 transcendentals instead of 6 in the gemm1 epilogue. Default-on, `AITER_MOE_SITUV2_FAST=0` turns it off. | K3 inter 384: 6.5-11.7 us/layer at 8K. At inter 3072, likely tens of us per layer (2-3% of gemm1) | Small port. Low gain. |
| [aiter #9390](https://github.com/ROCm/aiter/pull/9390) Kimi MXMOE stage 1: 1-rcp SiTUv2, `_fp32q` | open draft | Mostly the a8w4/MXFP8 route at inter 384 | -20% `prepare_stage2` at 32K, A8W4 | Low. Wrong activation dtype for us. |
| [aiter #9427](https://github.com/ROCm/aiter/pull/9427) tuner: time the selected GEMM1 epilogue in fast scans | open | Tuner correctness | n/a | Means we should use `staged` search, not `--fast-scan`. |
| ATOM `e818fc840` (#3512) TP MegaMoE + SP-prefill MegaMoE | merged 12-05 | The single-node TP MegaMoE that the vLLM K3.1 path also uses (TP8/DCP8 prefill + mega-MoE + SP; see `VLLM_MUM_DI_VS_ATOM`) | Unknown for us | **No** with PP8. It needs a prefill re-architecture to TP/SP. |
| vLLM / SGLang ROCm | n/a | Both call the same aiter `fused_moe` (vLLM `VLLM_ROCM_USE_AITER_MOE=1`, `--moe-backend aiter`, `AITER_MXFP4_MXFP4` W4A4). The triton_kernels `matmul_ogs` MXFP4 path is SwiGLU (gpt-oss / DSv4) only. | Same tables, same fallback | Nothing extra to borrow. Their K3.1 prefill gain comes from TP+mega-MoE, not a better grouped GEMM. |

## 4. Ranked options

| # | option | effort | expected gain | risk |
|---|---|---|---|---|
| 1 | **Tune the 8192 (+4096, 16384, 2048) buckets with the image's `--mxfp4-flydsl` tuner. Mount the CSV as `model_configs/kimik31_tp1_a4w4_tuned_fmoe.csv` (same mechanism as G9).** Search BM 64 vs 128, xcd 1-6, g2 BK128/256, persist, reduce/scatter. | 1-2 h on one node, no rebuild | 10-25% of the MoE GEMMs, about 0.4-1.0 ms per layer-chunk, or **~2-5% of prefill GPU time**. The roofline allows up to ~1.7x. | Low: CSV-only and reversible. The tuner's routing is uniform, but real routing is skewed, so validate in serving. Keep `AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1` identical in tuning and serving. |
| 2 | **Larger prefill chunk: `--max-num-batched-tokens 16384`.** It doubles rows per expert (~293), which halves the weight bytes per token. Tune the 16384 bucket in #1 at the same time. | Config A/B, plus G9 dense rows at M=16384 | MoE per-token cost **-30-40%**. aiter's own K3 rows: 8192->16384 tokens costs 1.02->1.27 ms, about 1.25x the time for 2x the tokens. That is **~6-8% of prefill GPU** plus better dense GEMM efficiency. | Medium: TTFT per chunk, PP inflight and bubbles, activation memory, the G9 rows keyed at M=8192 would not apply (M lookup pads to 16384), and the admission policy. Needs a full serving A/B. |
| 3 | **Port #8641 `_ks2_ad1_ps` (padding-skip + deeper K pipeline) + #9059 `_bf16q`** into an aiter overlay (`mxfp4_gemm1.py`, `mxfp4_kname.py`). Then re-run the tuner with those names. | 0.5-1.5 days (port + op test + tune) | gemm1 -3-10% on top of #1. MiniMax TP1 saw +13% e2e. | Medium: open drafts, and the 4 GiB re-base must be kept. Overlay drift against the endpoints image. |
| 4 | #9429 `situv2f` epilogue | ~half a day port | ~1-3% of gemm1 | Low-medium: numerical drift is within tolerance; there is a rollback env |
| 5 | MoE aux kernels (routing / sort / quant / `moe_reduction`, 0.9% total) | n/a | <0.5% | Not worth it now |
| 6 | Prefill TP/SP + MegaMoE (ATOM #3512, vLLM-style) instead of PP8 | weeks | Unknown, possibly large | High. It is an architecture change. |

Not candidates:
- A8W4 or a16w4 activations. The only A8W4 row is slower, and switching does not reduce weight bytes.
- The asm prefill producer. It is inter-384 only.
- Triton MoE. It is SwiGLU-only.
- The 2-node MegaMoE. It is decode-only.

## 5. First experiment (one node, < 1 h)

Files: `src/moe-k31-prefill/untuned_k31_tp1_a4w4_fmoe.csv` (4 rows, 8192 first) and `src/moe-k31-prefill/tune_moe.sh`. The
script is a template and has not been run. Check `tune_help.txt` against the flags before trusting them. Steps:
1. On one MI355X node (not a runner queue), run `bash src/moe-k31-prefill/tune_moe.sh`. It does the following:
   - starts `infx-moe-tune` on the G9 prefill image (`sha256:b25115cc...`);
   - checks the 4 GiB fix marker;
   - runs `gemm_moe_tune.py --mxfp4-flydsl --mp 8` (staged search) with `AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1`.
   - Expected time: about 15-40 min. Most of it is FlyDSL JIT of candidates and the 15 GB/layer weight setup. If time is short, cut the CSV to the 8192 row.
2. Accept the 8192 row if its `us` is <= ~3.7 ms against a heuristic of ~4.1 ms (gemm1 2.66 + gemm2 1.44 from the profile; the
   tuner's `--run_config`/`--compare` gives the same-harness baseline) and errRatio passes.
3. Wire it like G9: `-v $W/tuned_k31_tp1_a4w4_fmoe.csv:/app/aiter-test/aiter/configs/model_configs/kimik31_tp1_a4w4_tuned_fmoe.csv:ro`
   on the prefill only.
   - Check the server log. The 8192 key should no longer print `no tuned FlyDSL config`, and the `merge tuned file` line should list the new file.
   - Re-profile: `gemm1_a4w4_port_*` and `gemm2_a4w4_port_*` per-call ms. Run GSM8K.
4. If #1 lands, queue option 2 (16384-token chunk A/B) using the 16384 row from the same tuning run.

## Sources

- Logs: `runs/20261208T1018Z_k31-1p8store-1d16-dspark-c64-realal-prof-v2/prefill0/server.log`, `runs/20261208T1640Z_k31-1p8bal-g9-1d16-dspark-c64/prefill0/server.log` (read-only)
- aiter at 0f8e5c18d (read-only `n7_dev/aiter-ref`): `aiter/fused_moe.py`, `aiter/moev2/{policy,shapes}.py`, `aiter/ops/flydsl/mxfp4_kname.py`, `aiter/configs/model_configs/kimik3_{a4w4,a8w4}_tuned_fmoe.csv`, `csrc/ck_gemm_moe_2stages_codegen/{gemm_moe_tune.py,README.md}`
- Upstream clones: `scratch/upstream/moe-prefill-agent/{aiter,ATOM}` (blobless)
- PRs: [aiter #8297](https://github.com/ROCm/aiter/pull/8297), [#9060](https://github.com/ROCm/aiter/pull/9060), [#8641](https://github.com/ROCm/aiter/pull/8641), [#9429](https://github.com/ROCm/aiter/pull/9429), [#9390](https://github.com/ROCm/aiter/pull/9390), [#9427](https://github.com/ROCm/aiter/pull/9427), [#6435](https://github.com/ROCm/aiter/pull/6435), [ATOM #3512](https://github.com/ROCm/ATOM/pull/3512), [ATOM #226](https://github.com/ROCm/ATOM/pull/226), [vLLM #55934](https://github.com/vllm-project/vllm/pull/55934), [vLLM #62712](https://github.com/vllm-project/vllm/pull/62712)

## Addendum (18:47-18:57Z): partial on-image run on node 040 (p0), cancelled for the offsite tuning

These numbers come from the serving image `infx-k31-atom-prefill:main-pp` with `AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1`. Each is the time of the whole production `fused_moe` op (activation quant, sort, gemm1, gemm2 and reduce), measured with `gemm_moe_tune.py --run_config`. Routing is uniform random.

**4 GiB fix.** The image carries the #8297 fix as an uncommitted patch on 0f8e5c18d. `mxfp4_gemm1.py:162` reads "re-base W per expert". The marker grep in the script looked for a different helper name, so its `0` count is a false negative.

**Untuned baseline (heuristic fallback), us:**

| tokens | 1800 | 3500 | 8139 | 8192 | 12000 |
|---|---|---|---|---|---|
| fallback | 2829 | 2868 | 4572 | 4599 | 5039 |

**8192 bucket, tuned (staged search, ~5 min).**
- The search pruned to 12 of 78 gemm1 candidates (M_est=147).
- Winner: `flydsl_mxmoe_g1_a4w4_128x256x256_situv2` (no xcd swizzle) with the same `t128x256x128_reduce_sbm128` gemm2.
- With the candidate CSV mounted read-only: 8139 tokens 4572 -> **4509** us (-1.4%); 8192 tokens 4599 -> **4509** us (-2.0%). The other sizes are unchanged.
- Accuracy: err 1.2%; run_config reported OK.
- 64x256 and 128x256 gemm1 screened within 1% of each other (2829 / 2857 us). Persist, scatter and BK256 gemm2 were all slower.
- **Conclusion: with the kernels in this image, the heuristic is already within about 2% of the best config.** Tuning alone is not the lever.
- The roofline gap needs kernel work (option 3, #8641 padding-skip / deeper K pipeline) or more rows per expert (option 2).

**Option 2 is supported by this data.**
- 12000 tokens (the 16384 bucket) cost 5.04 ms against 4.57 ms for 8139 tokens. That is 0.42 against 0.56 us per token, **-25% MoE cost per token** at 1.47x the tokens.
- 1800 and 3500 tokens cost the same (~2.85 ms), so the op is at its weight-streaming floor.

Files in `src/moe-k31-prefill/`:
- `tuned_b8192.csv`: one row; that row is also in `cand_kimik31_tp1_a4w4_tuned_fmoe.csv`.
- `logs/`: `val_base.log`, `val_tuned_after_b8192.log`, `tune_b8192.log`.
- `run_p0.sh`: the chained flow. Re-use it to re-time an offsite CSV. Copy the CSV to `cand_kimik31_tp1_a4w4_tuned_fmoe.csv` and run only the `val` step.

The 4096 bucket was cut off at its start, and no `mounts.env` was written.

## Offsite results (branch rbrugaro/k31-moe-tune-offsite @581b3d8b5, RESULTS.md) vs in-cluster (2026-12-08 evening)
| item | in-cluster (serving image, node 040/235) | offsite (public base + #8297) | agree? |
|---|---|---|---|
| tuned 8192 row | default pair minus `_xcd2`; -1.4% @8139, -2.0% @8192 (1 run) | same pick; -2.2 to -6.1% (fallback drifted ~4% between sessions) | yes (2-6%) |
| 16384 / 4096 / 2048 rows | not tuned | 16384: same pair, -0.9% @12000; 4096: stage-2 `_nt`, -0.3%; **2048: 64-row stage 1 + 64-row atomic stage 2, -12% @1800** | new |
| #8641 `_ps` | -7.5% @8139 (best `_ks2_ad1_ps`), bitwise equal; `_ps` gives ~all | staged + `_ps`: -6.1 to -6.9% @8K, bitwise equal; -3.4% @16384, ~0 below 8K; skewed routing only -1.9% | yes |
| mechanism | weight re-reads suspected (2x off bandwidth floor) | measured: stage-1 time tracks the number of 128-row sort blocks (2059 us for 1 block/expert at 1800-4096 tokens, 2945 us at 1.94 blocks/expert @8192), not live rows | consistent; offsite proves it |
Adopt: offsite `kimik31_tp1_a4w4_tuned_ps_fmoe.csv` (copied to src/moe-k31-prefill/offsite/) + our `pr8641/` aiter
overlay (provides the `_ps` token on the serving image's files), after a back-to-back re-time on the serving image.
Gaps: (1) re-time on the serving image back to back with the fallback (offsite's open point); (2) real routing (skew cuts
`_ps` gain to ~2%); (3) the real lever is a stage-1 kernel that covers all of an expert's rows in one pass over its
weights (kernel work, upstream aiter); (4) stage 2 unstudied; (5) full (unpruned) search not run.
