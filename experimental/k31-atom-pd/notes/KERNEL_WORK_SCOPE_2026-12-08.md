# Kernel / tuning work scope after the 12-08 profile and deep dives

Sources: notes/PROFILE_K31_PD_C64_2026-12-08.md (prefill step on pp4 ~251 ms @8K tokens; decode step 63.9 ms),
DSA / MLA / MoE / MegaMoE / prefix-reuse notes of 12-08, untuned-GEMM warnings in
runs/20261208T1640Z_k31-1p8bal-g9-1d16-dspark-c64/{prefill0,decode0}/server.log.
"Share" = share of GPU time (prefill: all stages, long-context window; decode: dp1 step).

## Covered (done or in progress)
| Item | Share | Status |
|---|---|---|
| Prefill dense a8w8 GEMMs (G9 v1-v3) | 22% | done (tables) |
| Prefill DSA indexer: dense HIP logits + sampled top-k | 22-30% (window), 12-14% avg | done (ATOM branch) |
| Prefill sparse MLA: Opus kernel + on-device plan | 5.6% + 1.4 ms/step plan | done |
| Prefill MoE stage 1 (gemm1) | 13.5% | tables + #8641 done; one-pass `_mb2` kernel in progress |
| Prefill reuse: checkpoint demotion, cheap_first | (18.4% -> 4.6% of prompt tokens computed) | done (ATOM branch) |
| Decode MegaMoEInternode | 52.5% | capacity 64 + skip-empty + live-row rail done; overlap/combine in progress |

## Not yet covered — kernel / tuning categories
| # | Item | Side | Share / cost | Kind | Effort | Notes |
|---|---|---|---|---|---|---|
| D1 | **Tiny kernels + graph-node overhead**: ~1,200 kernels <= 8 us per step; per-layer norm/quant/act/top-k chains; ~50 spec-decode bookkeeping kernels at step end | decode | ~11% (~7 ms) | fusion kernels | days-weeks | biggest decode item after MegaMoE; also shrinks CUDA-graph replay |
| D2 | **Decode bf16 GEMMs untuned** ("using torch solution"): 28672x7168, 7168x14336, 8192x7168, 7168x6144 (DSpark drafter dense layers, every step), 12288x128; plus router skinny GEMMs ~1 TB/s | decode | ~6.8% (~4.4 ms) | tuning (bf16 table) + router GEMM+top-k fusion, fp8 lm_head | tuning: hours; fusion: days | tuning part is a quick win like G9 |
| D3 | Decode fp8 a8w8 small-M untuned: 4096x1536 (40 warnings), others at warmup sizes | decode | part of 16% | tuning (G9-decode) | hours | K3.1-new shapes not in the K3 dp16 table |
| D4 | Decode dense a8w8 GEMMs weight-read bound (KDA in_proj, shared experts, o/g proj) | decode | 16% (~10.4 ms) | FP4 weights for those layers (quantization + accuracy validation) | weeks | ~5 ms/step possible |
| D5 | Decode DSA indexer + MLA decode | decode | 7.7% (indexer 5.2%) | fused logits+top-k for decode; check aiter #5525 (decode-only) applicability | days | grows with context/batch |
| P1 | **Prefill MoE stage 2** (gemm2 a4w4 reduce + moe_reduction) and routing/sort/quant kernels | prefill | 7.4% + ~1-2% | kernel analysis like stage 1 (blocks vs rows, CU-side stalls) | days | unstudied so far |
| P2 | Prefill KDA kernels: `_causal_conv1d_fwd` 2.3%, chunk k1/k2 + prepare 2.6% | prefill | ~5.4% | Triton/Gluon config tuning, conv1d fusion into prepare | days | |
| P3 | Fused DSA logits + exact top-k (extend aiter #8010 to k=2048) | prefill (+decode) | indexer remainder after option 1 | HIP kernel | 1-3 weeks | right long-term kernel |
| P4 | Prefill bf16 GEMMs: `bf16gemm_bf16_tn_256x256` 1.8%, `hgemm` 1.5%, 12288x128 untuned (3,232 warnings), lm_head 163840x7168 | prefill | ~3.5% | tuning (bf16 table) | hours | quick |
| P5 | `_attn_res_fused_kernel` | prefill | 2.2% | tuning/kernel | days | |
| P6 | 8-byte HtoD copies stalling the compute stream (pp4/pp6) | prefill | ~1% | engineering (pinned/batched metadata upload) | hours-day | not a kernel |
| P7 | Layer-0 67584x7168 at M > 15,887: FlyDSL overflow, default kernel inaccurate | prefill (16K chunks only) | blocks 16K chunks | aiter bug report / fix | days | only matters for 16K chunks |

## Suggested order
Quick tuning wins on idle GPUs first (D2-tuning, D3, P4: same G9 method, bf16 + fp8 tables, prefill and decode
shapes), then the larger kernel items by share: D1 (decode fusion), P1 (MoE stage 2), D5/P3 (indexer fusion),
P2 (KDA), D4 (FP4 dense, needs accuracy work). All results go in notes/UPSTREAM_TRACKER.md as aiter/ATOM PRs.
