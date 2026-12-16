# Patches

Applied in file order by `image/Dockerfile`: amd_kernels over b0f594c, aiter over `/app/aiter-test` (641abec0c), then
ATOM over `/app/ATOM` (4677a6122), then the Mooncake diff over the base's Mooncake 206d6340 tree. Sources:
`rbrugaro-amd/aiter` `infx/v2/aiter-rocm10`, `rbrugaro-amd/ATOM` `infx/v2/bundle2-lin` (= `infx/v2/k31-rocm10` +
`infx/v2/tier-state` + `infx/v2/handoff` + `infx/v2/decode`, as `infx/v2/bundle3-lin`; PP8/DP16 on top: `infx/v2/ep-on-bundle3`; aiter PP8/DP16: `infx/v2/aiter-ep`), amd-kernels `infx/v2/akr-decode`. Every behaviour change is behind an env flag unless the row says "always"; the recipe sets the flags.

Upstream status checked 2026-12-14. Candidate = worth proposing upstream (generic, measured or clearly correct).

## aiter (over 641abec0c)

| patches | what | flag | layout | upstream | candidate |
|---|---|---|---|---|---|
| 0001-0002 | HIP QuickReduce reduce-scatter for 8 ranks (gfx950) | used by ATOM row tail | TP8 prefill | ROCm/aiter#8968 open, approved | is upstream PR |
| 0003 | Lamport quick reduce-scatter / all-gather (FlyDSL) | ATOM `ATOM_K3_ROW_TAIL_COMM=fly` | TP8 prefill | squash of ROCm/aiter#9522 earlier head (PR is draft; its head dropped `quick_rs_ag.py`) | is upstream PR; see BACKLOG |
| 0018 | FlashKDA segmented scan keeps the segment transition A in bf16 and b in fp32 (fp8/bf16 since aiter #8043 corrupt long chunked prefills: >= ~32 chunks garbage) | always (gfx950 Gluon route) | prefill | local fix of upstream aiter #8043; not on aiter main | yes: correctness fix, PR draft in notes/CHUNKED_PREFILL_BUG.md |
| 0004-0006 | decode top-k long-row split (multi-CTA rows) | `AITER_TOPK_DECODE_LONG_ROW_SPLIT` | TP8/DCP8 decode | local (follow-up of merged #6329) | yes: bit-identical, helps >500K rows |

## ATOM (over 4677a6122)

| patches | what | flag | layout | upstream | candidate |
|---|---|---|---|---|---|
| 0001-0003 | DSpark window ring through Mooncake P/D; ring as per-request state | always | P/D | local; #4102 (merged) still refuses ring P/D | yes |
| 0004 | per-rank Mooncake HCA name | `ATOM_MOONCAKE_IB_DEVICE_FMT` | P/D on multi-NIC hosts | local (from endpoints overlay) | yes |
| 0005 | GEM-backed KV / per-request state pools (needs Mooncake #5584) | `ATOM_KV_HIP_GEM_POOL` | P/D on these RoCE VFs | local (endpoints 0029) | with Mooncake #5584 |
| 0006 | busy decode interval, shortest-first admission, partial-prefill reserve | `ATOM_SCHED_*` | prefill | port of ROCm/ATOM#4335 (open) at our measured pick | is upstream PR |
| 0007-0008 | dense codec uploads without draining the forward stream | always | offload | port of #4258 | is upstream PR |
| 0009 | skip dense cached-prefix metadata on sparse-only prefill | always | prefill | port of #4323 | is upstream PR |
| 0010-0011 | `OFFLOAD_PROFILE` GPU-event timing of staged transfers | `OFFLOAD_PROFILE` | offload | local | yes (instrumentation) |
| 0012-0016 | TP8 row tail: RS/AG on aiter intranode collectives, local router/latent front, exact CA all-gathers | `ATOM_K3_ROW_TAIL_*` | TP8 prefill | local | after #8968/#9522 land |
| 0013 | row-tail shared-expert overlap (code base for 0014; never enable) | `ATOM_K3_ROW_TAIL_SHARED_OVERLAP` | - | local | no |
| 0017, 0022 | per-step host/GPU profile lines | `ATOM_STEP_PROFILE` | any | local | yes (instrumentation) |
| 0018-0020 | AttnRes mix on local rows | `ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES` | TP8 prefill | local; compare #4418 (open, same idea) | reconcile with #4418 |
| 0021 | deferred producer's held requests are not running decodes | always | P/D prefill | from closed #4379 | yes (fix) |
| 0023-0027 | no host syncs in prefill ReplaySSM park / KDA cu_seqlens | `ATOM_REPLAYSSM_HOST_PREFILL_PARK`, `ATOM_KDA_HOST_CU_SEQLENS` | prefill | local | yes |
| 0028-0029 | quantized / grouped row-tail gathers (exact) | `ATOM_K3_ROW_TAIL_{MOE_INPUT_FP8,ROUTED_WIRE,AG_GROUPED}` | TP8 prefill | local | with the row tail |
| 0030-0031 | queue-aware eviction, drop superseded checkpoints | `ATOM_SCHED_RETAIN_WAITING_PREFIX`, `ATOM_SCHED_DROP_SUPERSEDED_CKPT` | prefill | port of #4372 (open) | is upstream PR |
| 0032 | DSA top-k exchange on the main stream (prefill hang fix) | `ATOM_DCP_INDEX_EXCHANGE_STREAM=0` | TP8/DCP8 prefill | local | yes (deadlock fix) |
| 0033-0034 | amd_kernels latent-MoE decode chain (vLLM's kernel) | `ATOM_K3_AKR_MOE` | TP8 decode | local | yes |
| 0035-0036 | DSA indexer exchange on alt stream; W_UV + DCP LSE combine + gate fused | `ATOM_K3_DSA_INDEXER_STREAM`, `ATOM_K3_DSA_FUSED_COMBINE` | DCP decode | local | yes |
| 0037-0039 | DSpark draft: context fc over TP, fused ctx K/V write, fused q/k norm+RoPE+KV | `ATOM_K3_DSPARK_{FC_TP,CTX_KV_FUSED,QK_FUSED}` | decode | local (FC_TP rides on #4300) | yes; compare #4403 |
| 0040-0041 | o_proj AR + AttnRes + RMSNorm fused; MoE AR deferred into next AttnRes | `ATOM_K3_AKR_ATTNRES_{AR,INPUT}` | TP8 decode | local | yes |
| 0042 | model runner on a high-priority stream | `ATOM_HIGH_PRIORITY_COMPUTE_STREAM` (+`GPU_MAX_HW_QUEUES=2`) | decode | port of #2604 (open) | is upstream PR |
| 0043-0045, 0048 | release superseded CPU state images | `OFFLOAD_STATE_SUPERSEDE` | prefill | local (endpoints k3pd-0104) | after a run; tier-side follow-up to #4372 |
| 0046, 0049 | one `[TIER-LOOKUP]` line per admission with the miss reason | `ATOM_TIER_LOOKUP_LOG` | prefill | local | yes |
| 0047 | state image at the LMCache chunk floor when KV is tiered but no image is usable (sibling forks) | `ATOM_STATE_TIER_DEMAND` | prefill | local | after a run |
| 0050-0054 | early T0 handoff on a deferred producer | `ATOM_PD_EARLY_T0_HANDOFF` | P/D prefill | local; `ATOM_PD_EARLY_HANDOFF` (#3773) needs chunked receive | after a GPU A/B |
| 0055-0057 | early source registration on the workers | `ATOM_PD_EARLY_T0_REGISTER` | P/D prefill | local | with 0050 |

Dropped from the v1 stack (already upstream in 4677a6122): #4102, #4061, #4289, #4352, #2980, #3622, #3628, #4226.
Dropped as dead experiments: stream priority, `DEFER_SYNC_SCHEDULE`, `ANCHOR_TIER_CHUNK`, `BLOCK_VERIFY`, mono decode,
`SWA_GLUON` (upstream #3333 covers it), `ONORM_FUSION`. Full triage: `/shared_nfs/rbrugaro/infx_k31_atom_v2/triage/ATOM_TRIAGE.md`.

| 0058 | DSA decode sparse MLA on vLLM's FlyDSL many-head kernel; keeps the asm path if it does not build | `ATOM_K3_DSA_FLYDSL_MLA=1` or `fp8pv` | DCP decode | port of vLLM's in-tree kernel | after A/B |
| 0059-0060 | input AttnRes writes the KDA in_proj FP8 input (needs amd_kernels 0001; falls back to bf16 + quant) | `ATOM_K3_AKR_ATTNRES_INPUT_FP8` | TP8 decode | local | after A/B |
| 0061, 0063 | supersede keeps each chain's last two state images (siblings and rewritten tails resume from the older one) | `OFFLOAD_STATE_SUPERSEDE_LAG` | prefill | local | with 0043 |
| 0062 | `[TIER-LOOKUP]` carries the server request id | with `ATOM_TIER_LOOKUP_LOG` | prefill | local | with 0046 |
| 0064 | GPU memory held back from the KV budget for post-sizing allocations (RCCL scratch) | `ATOM_KV_EXTRA_RESERVE_GB` | any | local | yes |
| 0065, 0072 | PP mailbox (+ prefix bank) | `ATOM_PP_MAILBOX` | PP8 prefill | port of #3949 | is upstream PR |
| 0066 | per-stage checkpoint store, PP compile factor | `ATOM_PP_STATE_CHECKPOINT_SLOTS` | PP8 prefill | local (endpoints 0103) | yes |
| 0067, 0073, 0075-0077 | PP aux capture for the GQA draft, KV-ready event, P/D from PP with the DSA indexer, ring under PP, drafterless stages | PP only | PP8 prefill | local | yes |
| 0068 | `num_accepted_tokens` copy mode | `ATOM_K3_NUM_ACC_ASYNC` | DP16 decode | local | maybe |
| 0069 | routed MXFP4 | `ATOM_K3_ROUTED_MXFP4` | DP16 decode | local | yes |
| 0070-0071 | state segments; offload pool scale per PP stage | `ATOM_K3_STATE_SEGMENTS`, `ATOM_OFFLOAD_POOL_SCALE` | PP8 prefill | local | yes |
| 0074, 0091 | DEMOTE_FIRST_RESTORE on #3700's LRU (+ test) | `ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE` | PP8 prefill | local | after a run |
| 0078-0080 | dense HIP DSA prefill scoring | `ATOM_DSA_PREFILL_DENSE_HIP` | prefill | ROCm/ATOM#4373 head (ours, open) | is upstream PR |
| 0081-0082 | device sparse-MLA prefill plan | `ATOM_MLA_PREFILL_DEVICE_PLAN` | prefill | local | yes |
| 0083 | conv1d tile | `ATOM_CAUSAL_CONV1D_TILE` | prefill | local | yes |
| 0084 | offload stream priority | `ATOM_OFFLOAD_STREAM_PRIORITY` | prefill | local | after ROCm 10 check |
| 0085 | MegaMoEInternode backend (two-node EP) | `--moe-backend mega` across nodes | DP16/EP16 decode | local | yes |
| 0086 | DP-padded verify gives each request q keys | dense non-DCP verify | DP16 decode | local | yes (fix) |
| 0087-0088 | DP decode load placement | `--dp-decode-ctx-tokens-per-request` | DP16 decode | ROCm/ATOM#4107 head (open) | is upstream PR |
| 0089-0090 | KDA f_a strided; fused ring prep | `ATOM_K3_KDA_F_A_STRIDED`, `ATOM_K3_DSPARK_FUSED_RING_PREP` | decode | local | yes |
| 0092 | opus flat-row MLA decode on aiter `mla_flat` (declines DSA layers, so inert for K3.1) | `ATOM_OPUS_MLA` | dense-MLA decode | ROCm/ATOM#2961 net diff (open) | is upstream PR |
| 0093 | launch options of the fused KDA verify kernel (Triton 3.8 in the ROCm 10 image spills it: 398 VGPRs; `num_warps=8` -> 218) | `ATOM_K3_KDA_FUSED_LAUNCH` | TP8 decode | local | yes |
| 0094 | akr MoE folds the experts' slot sum into the latent tail at <= 64 rows (vLLM's choice) | `ATOM_K3_AKR_MOE_SLOT_FOLD` | TP8 decode | local | yes |
| 0095 | DSpark Markov stage-1 row tile cap | `ATOM_DSPARK_MARKOV_BLOCK_ROW_CAP` | decode | local | yes |
| 0096 | `[STEP-PROF]` reports the batch's summed and largest context length | with `ATOM_STEP_PROFILE` | any | local | yes (instrumentation) |
| 0097 | DCP decode ships only each rank's local top-k candidates to the merge (exact while a rank owns <= k of a row's top-2048; round-robin KV gives ~256) | `ATOM_K3_DSA_DCP_SHIP_K` | DCP decode | local | yes |
| 0098-0099 | MoE captures the routed experts before the shared branch from n rows (shared-expert input quant was on the critical path) | `ATOM_K3_AKR_MOE_EXPERTS_FIRST` | TP8 decode | local | after A/B |
| 0100 | runs every collective on every group and stream before KV sizing, so RCCL scratch is counted | `ATOM_WARMUP_COLLECTIVES` | any | local | yes |
| 0101 | caps torch's caching allocator below the KV budget (port of ROCm/ATOM#4375, also applied after eager warmup) | `ATOM_TORCH_CAP_HEADROOM_GIB` | any | port of #4375 (open) | is upstream PR |

aiter 0007-0017 (PP8 / DP16-EP16): 0007 MegaMoEInternode stale-L1 fix (ROCm/aiter#9157, ours, open); 0008-0012
MegaMoEInternode test options, skip empty experts, live-row rail, deferred reap (`AITER_MEGAMOE_INTERNODE_*`, local);
0013 tgemm row-strided A (local); 0014 MXMOE GEMM1 `_ps` names (port of open #8641); 0015-0017 `mla_flat` helpers
(port of open #9178, needed by ATOM 0092). Triage of the 128 old PP8/DP16 commits:
`/shared_nfs/rbrugaro/infx_k31_atom_v2/triage/EP_TRIAGE.md`.

## amd_kernels (over b0f594c)

| patch | what | upstream | candidate |
|---|---|---|---|
| 0001 | all-reduce + AttnRes + RMSNorm (h7168, 8 ranks): per-token FP8 output (`quant_out`) | local | yes, after A/B |

## Mooncake (over 206d6340)

| patch | what | upstream | candidate |
|---|---|---|---|
| mooncake-206d634-plus-pr5584.as-built.diff | HIP GEM allocator (`HipGemAllocator`) | kvcache-ai/Mooncake#5584 open; new head 48f01a89 reworks it (BACKLOG) | is upstream PR |

## Tuned tables

`tuned/decode/a8w8_bpreshuffle_tuned_gemm_kimik31kdainproj.csv`: FlyDSL rows for the KDA in_proj FP8 GEMM (N padded to 6400, K 7168) at exact M 5..90; the base tables only have power-of-two M, so M 65-90 fell back to a CK row tuned for M=128 (31 us -> 18 us a launch, -1.2 ms/step at B=18).
