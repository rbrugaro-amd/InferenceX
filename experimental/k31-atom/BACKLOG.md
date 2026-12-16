# Backlog

## FIXED 2026-12-15: aiter FlashKDA segmented scan corrupted long chunked prefills

Root cause: the gfx950 Gluon FlashKDA segmented scan stored the cross-segment state operator `A_seg` in fp8 e4m3 and
`b_seg` in bf16 (aiter #8043, 85f4f667f, unchanged on aiter main). ~21 segments per prefill call, so error grows with
context / chunk size; >= ~550 boundaries garbage. Fix: image patch aiter/0018 (bf16 `A_seg`, fp32 `b_seg`), unit test
included; verified by vLLM teacher-forcing (e.g. ~260K at 8K chunks 0.56 -> 0.89-0.93 argmax share). Prefill speed
unchanged. Upstream PR draft: `/shared_nfs/rbrugaro/infx_k31_atom_v2/notes/CHUNKED_PREFILL_BUG.md` (needs user review
before posting). Workaround without the patch: `CHUNK_DELTA_ATTN_FLASH_KDA_SEG=0`. Open: re-baseline scored C=64 on the
fixed image; greedy first-token nondeterminism (separate, unexplained).

Deferred upgrades and candidate items. Each one names what would close it.

## Deferred component upgrades (v2 image keeps the proven version)

| item | v2 image | candidate | why deferred | close when |
|---|---|---|---|---|
| aiter #9522 (quick RS/AG) | our squash of the earlier PR head | current PR head (draft, stacked on #8509) | head removed the `quick_rs_ag.py` API our ATOM prefill imports | #9522 merges, or we port `tp_row_comm.py` to the new API and A/B it |
| Mooncake #5584 (HIP GEM allocator) | 206d6340 + old #5584 diff, built in the image | upstream main + new #5584 head (48f01a89) | new head reworks the allocator, does not apply to 206d6340, untested | #5584 merges; then build main and A/B the KV transfer |
| libionic | host library mounted at runtime (Spur) | Pensando libionic 54.0-187 as in vLLM's image, no mount | not yet tested on Spur | image boots with ionic devices active and passes a P/D transfer without the mount |
| amd_kernels | b0f594c | b19cc9cc (vLLM image; amd-kernels PR #26 DCP8 context-gather branch, unmerged) | not validated in ATOM | gap analysis shows the DCP8 context gather matters, or PR #26 merges |
| prefill bf16 GEMM row 4096x256x7168 | dropped | hipBLASLt solidx 440194 tuned on ROCm 7.2.4 (x1.16 at that M) | hipBLASLt solution indices are library-version specific | re-tune that shape on the ROCm 10 image (one shape, minutes) |

## Upstream candidates

| item | where | note |
|---|---|---|
| TP8/DCP8 tuned GEMM rows (fp8 N,K = 4096,1536 and 18432,1536; bf16 256,7168) | aiter `model_configs` kimik3 tables | upstream has none of these shapes; same form as aiter #9177 (TP1 rows) |

## Next experiments (from 2026-12-14 runs)

| item | expected | evidence |
|---|---|---|
| Decode step time is the x-axis gap: vLLM 3.5-4.5 ms/step faster at matched B; ROCm 10 image another 2-3% | x gap -14% | RUNS.md bundle1/bundle3; notes/sysgap/BUNDLE1_GAP.md, notes/DECODE_GAP_V2.md |
| Decode GEMM retune on ROCm 10 does not explain the 2-3%: FP8 decode table updated (M=85/90 rows added, 8 replaced; ~0.17 ms/step at B=18); bf16 decode M 5-40/80/85 still untuned; FlyDSL split-K 1280x7168 1.3-2.2x faster but fails accuracy | ~0.01-0.17 ms/step | notes/ROCM10_GEMM_RETUNE.md, tuned-v2/ |
| Decode MoE config lookup always at token=256 (decode M is 5-90): check `_config_shape` | small, both stacks | notes/ROCM10_KERNEL_SHAPES.md |
| FlyDSL sparse MLA (`ATOM_K3_DSA_FLYDSL_MLA`) and FP8 AttnRes input: neutral at real AL in a 20-min A/B; re-measure under golden AL | ±0.5 ms/step | RUNS.md bundle2 check |
| FP4 indexer logits, async scheduling (host gap), KDA verify core (not ported) | -0.5/-0.4/-0.3 ms/step (estimates) | notes/DECODE_GAP_V2.md |
| Sibling first turns arriving in one burst miss the in-flight state image (hold admission briefly) | part of 4.9M excess tokens | notes/TIER_STATE_ALIGNMENT_FIX.md §11 |
| Scored 1P2D hour of the promoted recipe point (bundle3 + 0.95 / 2 GiB reserve) | +KV vs bundle3 | memory check passed only on 1P1D |
| Sparse MLA kernel on TP8/DCP8 decode: ATOM runs the asm `mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps` (recipe sets AITER_MLA_USE_OPUS null); vLLM runs FlyDSL `sparse_mla_fp8ds_mh_gfx950_h96`; ADP16 K3.1 ran aiter opus sparse (`opus_mla_decode_a8w8_32mx4_64nx1_nc`). Endpoints r9's 2.2x flat-row opus (h96 gate) was Kimi-K3 (dense MLA) and declines DSA, so it does not apply to K3.1 | test AITER_MLA_USE_OPUS=1 and ATOM_K3_DSA_FLYDSL_MLA on DCP8 | decode logs; endpoints r9 |
| **Acceptance length deep dive (queued after the decode optimizations):** with real verification on the same node and prompts, ATOM accepts 2.66-2.86 tokens/step vs vLLM 2.99-3.30 (DSpark, 4 spec tokens); scored runs force golden AL so the chart does not see it, but real serving does. Check DSpark draft sampling (probabilistic vs greedy proposal, ATOM_SPEC_LOSSLESS_SAMPLING), verify/accept rule, draft context (window ring, ctx KV, fc over TP), numerics (FP8 paths in the drafter), and per-position acceptance vs vLLM | ~+10-15% tokens/step | notes/DECODE_PROFILE_ROCM10.md §1 |
| RESOLVED 2026-12-16 (root cause: ATOM #4336 defaults HSA_USERPTR_FOR_PAGED_MEM=0 -> GTT host memory the ionic NIC cannot pin; decode sets it to 1, notes/EP_ROCM10_INIT.md). Was: PP8/DP16 on v2: cross-node RCCL (DP group across the two decode nodes) fails at init on the ROCm 10 image (`NCCL error: unhandled system error`). Next: rerun the gate with NCCL_DEBUG=INFO (+ NCCL_DEBUG_SUBSYS=INIT,NET), check NCCL_IB_HCA/NCCL_IB_GID_INDEX reach the decode env, the ionic provider seen by RCCL (host libionic mount), and ringshim3 interception of RCCL allocations | blocks ADP16/EP16 | RUNS.md 20261214T2248Z |
| MoE experts-first capture order `ATOM_K3_AKR_MOE_EXPERTS_FIRST=60` (ATOM infx/v2/decode3 b42c984ce + e29cafaf3, patches triage/decode-patches/decode3/0002-0003): the shared-expert input quant is on the critical path; experts-first from B>=12 measured -0.3..-1.3 ms/step at B=12-18, neutral at B=8. 0003 conflicts with the PP8/DP16 patches (0065-0092) in the image series: rebase onto infx/v2/ep-on-bundle3 + bundle tip, rebuild, GSM8K, then add to the recipe | -0.3..-1.3 ms/step | notes/DECODE_PROFILE_ROCM10.md §15 |
| Prefill device-memory growth under P/D (crash after 37-58 min at gpu-mem 0.95): memlog of run 20261216T0139Z shows torch caching-allocator fragmentation (reserved +6-9.5 GiB, allocated +0.8) plus ~2.4 GiB runtime scratch over 80 min. Next: PYTORCH_HIP_ALLOC_CONF=expandable_segments:True and/or ATOM_TORCH_CAP_HEADROOM_GIB (patch 0101) on the prefill, then drop the 4 GiB reserve | removes the crash, +KV | RUNS.md 20261216T0139Z |
