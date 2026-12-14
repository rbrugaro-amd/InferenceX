# ATOM vs vLLM, Kimi-K3.1-Pro FP4 AgentX C=64 on 24 MI355X: same topology (1P TP8/DCP8 + 2D TP8/DCP8). Plan (2026-12-10)

This is a desk study. No GPU jobs were run, no runners were touched, and nothing was posted upstream.
Tags: [M] measured (with its source), [R] read in code, config or logs, [I] inferred.
Helper script: `notes/tp8dcp8/fetch_vllm_reference.sh OUTDIR [id]`. It pulls the public numbers and logs from the InferenceX app API, with no GitHub auth.

## TL;DR

1. **What vLLM ran at C=64** [R, M: InferenceX API id 448908, run 47059382670 attempt 2]:
   - Layout: 1P TP8/DCP8 with MegaMoE EP8 intranode, plus 2D TP8/DCP8 with TP8 MoE. That is 24 GPUs on 3 nodes.
   - DSpark K=4 with **synthetic AL 3.363**, UMBP CPU tier on P and D, `vllm-router` kv_aware.
   - Results:
     - **2,740 out tok/s, 114.2 per GPU (24 GPUs)**
     - TTFT p50/p90/mean 1.63/5.85/2.55 s
     - **ITL p50 8.89 ms** (112 tok/s/user)
     - mean e2el 11.1 s; GSM8K 0.9818
   - So yes, it is TP8+DCP8 on both sides; the prefill adds EP8.
2. **Our best C=64 on 24 GPUs** (1P PP8 + 1D DP16/EP16, 12-08 23:17) is **1,952 out tok/s (81.3 per GPU), 29% below vLLM**.
   - TTFT p50 2.98 s, ITL p50 17.8 ms. **Today the claim "ATOM is faster on equal hardware" is not supported.**
   - The gap is decode latency: our DP16 ITL is 2× vLLM's.
   - At C=64 the AgentX client is latency-bound: only ~30 requests are in flight (Little's law). Output tok/s is therefore set by e2el, and each second of mean e2el is worth roughly 3-5% throughput.
3. **ATOM already runs the vLLM topology.**
   - 1P TP8/DCP8 to 2D TP8/DCP8, DSpark, Mooncake P/D: GSM8K 0.9925, AL 4.3 @T4 (runs/20261204T1805Z). The decode ITL was **~9 ms at real AL ~2.95** [M, 12-04 healthy window].
   - Scaled to synthetic AL 3.363, that is **~8 ms [I], on par with vLLM's 8.9 ms**.
   - What is missing or untested for exact parity:
     - a prefill CPU tier that survives load. The fix is LMCache on GTT memory, which is validated on PP8 but not yet on DCP8.
     - a decode CPU tier (refused in ATOM).
     - EP8 MoE on the prefill (code present, untested; MegaMoE is refused under TP attention).
     - TP8 kernel tables.
4. **Expected outcome on the same 24 GPUs.** The pessimistic, base and optimistic cases are worked out in section 5.4.
   - **Pessimistic, ~2.3-2.5K (-10 to -15%):** the CPU tier fails, so the prefill is bound.
   - **Base, ~2.6-2.9K (parity ±5%):** GTT tier works, 12-04 decode speed, minimal tuning.
   - **Optimistic, ~3.0-3.3K (+10 to +20%):** TP8 tables, mono decode lifted under DCP, 24-32 decode seqs, and an FP8 vs BF16 projection advantage.
   - A clear win (≥ +10%) needs the decode-side items (mono under DCP, TP8 decode tables) on top of a stable prefill tier. A run without them is a parity run.
5. **Minimal run set:**
   - 2 single-node days: prefill tier soak + tuning, and decode ITL-vs-batch microbench + tuning.
   - Then 2-3 three-node runs of about 1.5 h each: GSM8K gate + 1 h AgentX C=64; a repeat; one knob variant.
   - Cheap alternative: an 8-GPU aggregated TP8/DCP8 C=48 run against vLLM's single-node point (1,251 tok/s). See section 5, R5.

## 1. What vLLM ran (pinned)

Sources:
- `git show origin/main:inferencex-e2e/configs/amd-master.yaml`, key `kimik3.1-fp4-mi355x-vllm-agentic-disagg-mtp`
- recipe `origin/main:inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/vllm/mi355x-fp4/agentx/disagg-variants.yaml`, `override_1p2d_c64`, from PR #5313 (commit 95e548ee4)
- public server logs of benchmark id 448908: `config.yaml`, `mia1-p01-g18_prefill_w0.out`, `mia1-p01-g19_decode_w0.out`, `benchmark.out`

Copies are in `/tmp/k31plan/vllm_c64_logs` (scratch); re-fetch them with the script above.

| item | prefill (1 × 8 GPU, node g18) | decode (2 × 8 GPU, g19, g37) |
|---|---|---|
| image | `vllm/vllm-openai-rocm:kimi-k31-278c367@sha256:b600bb42…` (vLLM 0.0.0+g278c367a1d20) | same |
| parallelism | TP8, DCP8 (`dcp-comm-backend a2a`, `cp-kv-cache-interleave-size 1`), MoE **EP8 via `moe-backend aiter_mega_moe`**. Log: "AITER MegaMoE: EP8, 112 experts/rank, max_tok_per_rank=4096, main capacity=1024". SP prefill (`VLLM_K3_SP_PREFILL=1`, ShardQ) | TP8, DCP8 (a2a), MoE TP8 (EP1). Log: "Using AITER_MXFP4_BF16 for Kimi-K3 SiTU MXFP4 MoE". LATENT_UP_PROJ_DP / SHARED_EXPERT_DP are ignored on decode |
| max-num-seqs / batched tokens | 48 / 18,432; `scheduling-policy shortest_prefill_first`, `cache-aware-prefill-admission`, `VLLM_PREFILL_ADMISSION_SHARE 0.5` | **16 / 80** (16 × 5); `fcfs`; `watermark 0.02` |
| graphs | FULL_AND_PIECEWISE requested at token sizes 256-4096. The logs show it falls back to effectively eager for the main model (subagent finding) | FULL_AND_PIECEWISE, capture sizes 1..80 (every size) |
| KV / caches | KV fp8, **indexer MXFP4**, KDA state fp32 (`mamba-cache-mode align`, ReplaySSM on decode), block 64, prefix-match-unit 1280. FP8 MLA PV (`VLLM_ROCM_MLA_FP8_KV`, `K31_EXPERIMENT_FP8_PV`) | same |
| KV capacity | 16,286,536 tokens | 37,238,125 tokens per instance |
| spec decode | DSpark `Inferact/Kimi-K3.1-Pro-DSpark`, K=4, probabilistic draft, **`rejection_sample_method: synthetic`, `synthetic_acceptance_length: 3.363`** | same |
| P/D | MoRIIO RDMA WRITE (`use_dmabuf_kv`), producer | MoRIIO consumer |
| CPU tier | **UMBP**: a standalone pool server per node, 1.8 TB DRAM THP prefaulted, master on the head node; `kv_both` + `save_decode_cache` on **both P and D** | same |
| router | `vllm-router` 0.1.17, `kv_aware` (prefill and decode), `kv-aware-session-affinity-ttl-secs 1` | |
| precision of attention projections | BF16. Untuned BF16 warnings appear at M=18432 for 2112×7168, 128×7168, 32×7168, 1536×7168, 2304×1536, 4096×1536 | BF16 |
| client | `agentx profile`, `semianalysis_cc_traces_weka_062126` @23f152f6, C=64, 3600 s, warm-up grace 300 s | |

Published C=64 numbers (API `/api/v1/benchmarks?model=Kimi-K3.1-Pro`, id 448908, ingested to production 12-04) [M]:

| metric | vLLM 1P2D C=64 | ATOM best C=64, different layout (1P PP8 + 1D DP16/EP16, `runs/20261208T2317Z_k31-fullstack-c64-1h`) |
|---|---|---|
| output tok/s (per GPU of 24) | **2,739.8 (114.2)**; 171.2 per decode GPU | 1,952.1 (81.3) |
| total tok/s (per GPU) | 380,104 (15,838) | 251,028 (10,460) |
| requests in 1 h / req/s | 9,956 / 2.74 | 7,119 / 1.97 |
| TTFT p50 / p90 / mean | 1.63 / 5.85 / 2.55 s | 2.98 / 9.57 / 4.55 s |
| ITL p50 (interactivity) | **8.89 ms (112.5 tok/s/user)** | 17.8 ms (56) |
| e2el mean / p50 | 11.14 / 6.59 s | 21.97 / 12.89 s |
| output tokens actual / expected (mean) | 999 / 1,234 | 995 / 1,145 |
| server prefix hit | GPU 42.1% + CPU (UMBP) 56.1% = 98.2% (theoretical 97.1%) | GPU 94.0%, no CPU tier (theoretical 96.8%) |
| GSM8K | 0.9818 (official lm-eval job, real rejection sampling) | 0.9925 (our gate: n=400, different harness) |

Neighbour points from the same run:
- C=48 1P3D (32 GPUs): 1,956 tok/s, ITL 6.1 ms.
- C=264 2P3D (40 GPUs): 7,611 tok/s (190.3/GPU), TTFT p50 4.24 s, ITL 15.9 ms.
- C=16 1P2D: 689 tok/s.

Single-node vLLM agg TP8/DCP8 (8 GPUs, run 3061, same image family `kimi-k31-020490a`): C=48 1,251 tok/s (156/GPU), TTFT p50 0.58 s, ITL 19.8 ms. Per GPU this beats every disagg point below C=264.

What the decode logs show [M, `mia1-p01-g19_decode_w0.out`, steady state]:
- On average 10.9 requests run per decode instance (max 16), with 4.5 waiting ("Deferred", KV fetch in progress), at 1,263 gen tok/s per instance.
- Step time is about 8.9 ms × 3.363 ≈ 30 ms at ~11 requests (55 tokens).

The prefill computes about 14.7K prompt tok/s on average at about 80% local prefix hit, with ~1.7 running and 4.4 waiting.

## 2. ATOM support for this topology

Code refs are to `infx/k31-dspark-ring-pd-nightly1204` (= nightly 73442a39 + ROCm/ATOM#4102 + our ring-P/D, GEM-pool and HCA patches) in `/shared_nfs/rbrugaro/infx_k31_atom/atom`, unless noted. Upstream `main` (12-10) still lacks #4102.

| feature | status | evidence |
|---|---|---|
| DCP8 MLA decode (token interleave 1, LSE merge over mailbox on gfx950, query replication) | **works (GPU)** | config.py:1983, 2910-2960; runs 12-04 |
| DCP + spec decode | works on gfx950 only; interleave > 1 refused | config.py:3046-3082 |
| DCP sparse prefill ("q"/"kv" transport, `ATOM_DCP_SPARSE_PREFILL=auto`) | **works (GPU)** | envs.py:728-745 |
| DSA indexer under DCP (sharded index-K, candidate exchange) | **works (GPU)** | model_ops/indexer/indexer_forward.py:75-92, 319-372, 431 |
| KDA under TP8 (12 of 96 heads per rank, sequence not CP-sharded) | **works (GPU)** | models/kimi_k3/model.py:1139 |
| MoE TP8 (`standard`, FlyDSL MXFP4 2-stage, inter 384) on P and D | **works (GPU)** | run 1805Z logs |
| MoE EP8 inside a TP8 instance (`--enable-expert-parallel`: 112 experts/rank, tokens replicated, all-reduce) | code present, **untested on K3.1** | moe.py:242-248, 310, 358-372; ATOM recipes/Kimi-K3.1.md lists EP as untested |
| MegaMoE (vLLM's prefill MoE) at TP attention | **refused** | config.py:2904-2908 ("moe_backend='mega' needs distinct rows … pass --enable-dp-attention") [R, verified] |
| DSpark (#4102) on P and D under TP8/DCP8 (draft is plain TP; ring in the KDA slot) | **works (GPU)**: GSM8K 0.9925, AL 4.3 @T4 | models/kimi_k3_dspark_gqa.py:36-39; kimi_mla_gdn_attn.py:111-142 |
| P/D TP8/DCP8 to TP8/DCP8 over Mooncake (equal DCP required; KDA slot state per TP rank) | **works (GPU)** | mooncake_connector.py:3812-3817, 3190-3200, 4365-4376 |
| Chunked/streamed P/D, `pd_admission` with DCP | refused (not needed) | mooncake_connector.py:3471; pd_admission.py:73-79 |
| Prefill CPU tier `lmcache_offload` at DCP8 | **runs, stalls under load** with userptr pinned memory. Fixed on 12-04: ring KV crash (`per_request_state`). Candidate fix: GTT (`HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`), 0 stalls on PP8 (`runs/20261209T2124Z_…gtttier-c192`), **not yet run on DCP8** | runs 2002Z/2041Z; notes/CPU_OFFLOAD_OPTIONS_2026-12-09.md |
| `lmcache_mp` standalone server (accepts K3 only at TP8+DCP8) | code present, untested | offload/mp/deployment.py:138-151 |
| Mooncake Store CPU tier | **refused for DCP > 1** | (memory note 12-08; agent ref offload/mooncake_store/config.py:242-247, path differs on N) |
| Decode CPU tier (vLLM `save_decode_cache`) | **refused**: `multi` rejects a P/D consumer with an offload tier. The endpoints `ATOM_KV_HOST_TIER_BLOCKS` exists only on `infx/k31-dspark-ep-decode` and is untested with DCP | kv_transfer/disaggregation/multi/multi_connector.py:119-140 [R, verified] |
| Decode prefix reuse in GPU (suffix-only receive) | works | mooncake_connector.py:539, 785 |
| Kimi-K3 mono decode (+12% at C=64 agg) | **refused** for a DCP decode behind a Mooncake consumer ("mono decode off: KV connector mooncake") | models/kimi_k3/mono/config.py:337-355 [R, verified] |
| Synthetic acceptance `--spec-decode-acceptance-length` | works (GPU) on the PP8/DP16 stack; not yet run on TP8 | config.py:1509, 1599-1634 |
| Indexer cache dtype | fp8 only (vLLM: MXFP4) | README K3.1 deltas |

Capacity [M, 2041Z]:
- Prefill at GMU 0.95 with the GEM pool: 16,407 blocks × 128 per rank, ≈ 2.1M tokens per shard. That is ≈ 16.8M logical with DCP8 [I], comparable to vLLM's 16.3M.
- Decode at GMU 0.90: 18,252 blocks per rank. Its capacity is bound by state slots, not KV.
- Prefill at GMU 0.88 without the GEM pool (1805Z) had only 6.6K blocks, and the prefix cache thrashed. **The GEM pool + GMU 0.95 is mandatory.**

**Branch caveat.** #4102 restructured its ring on 12-09 (`upstream/atom-k31-dspark-ring-pd` @9432e271b), and our ring-P/D patches no longer apply. The known-good TP8 stack is therefore still `nightly1204` (image `rocm/atom-dev:nightly_202612041506` + worktree `src/atom-k31-ring-pd` + `src/mooncake-5584-rocm724`). Use it for the comparison. The re-port takes 1-2 days and is not on the critical path.

## 3. Kernel and tuning gap for TP8/DCP8

Model facts:
- 93 layers: 69 KDA, 24 MLA+DSA, with layer 0 a dense MLP.
- Latent MoE: 896 experts, top-16, inter 3072, with a 3584 latent.
- Shared expert 6144, vocab 163,840.

Stock aiter `model_configs/*kimik3*` is a **TP8** table set (K3 has the same dims), so TP8 is better covered than our TP1 shapes were.

| item | stock coverage at TP8 | gap seen | effort (1 node) |
|---|---|---|---|
| a8w8 attention/KDA GEMMs (6288×7168, 7168×1536, 1536×7168, 2304×1536, 3072×512, 7168×768, layer-0 8448×7168 / 7168×4224) | stock kimik3 a8w8, pow2 M only | G9 showed pow2 rows run 2.5-3× slower at non-aligned M. Re-validate at real prefill chunks (8-18K) and decode M 5-160 | 0.5-1 d |
| indexer wq_b 4096×1536 (fp8, replicated) | **none in stock**; ours covers prefill M 16-16384, decode M 5-128 | 18,280 untuned hits in the 12-04 prefill | 2-3 h to extend the keys |
| decode q_b replicated 18432×1536 (fp8) | none | untuned at M 5-80 on decode | 2 h (or sharded q_b / ShardQ: days) |
| BF16: fused q_a/kv_a 2112×7168 (M > 8192), indexer wk 128×7168 / weights 32×7168, latent 7168×3584 (M > 10240), KDA f_b 1536×128 (M > 8192), drafter 1024×7168 / 7168×1792 / 7168×768 | partial | 256×7168 bf16 untuned at M 2049-14622 (call site unknown, probably drafter/aux) | 3-5 h |
| MoE TP8 (E=896, inter 384) a4w4 | stock kimik3_a4w4 + MegaMoE-TP rows | all keys hit. Decode floor ≈ 26 ms/step from FP4 expert reads at 80 tokens [I]; tuning is worth ≤ 15-20% | 0.5 d (retune at 80/160 tokens; A/B fused vs MegaMoE-TP) |
| MoE EP8 (E=112, inter 3072) a4w4 | **none** (only a8w4 E=112) | n/a, never run | 1 d (seed from our `_ps`/`_sp801`/t192 variants: same per-expert shapes) |
| KDA k1/k2 gluon at 12 heads/rank | fallback configs | "No tuned Triton config" for `k2_c_gluon_packed`, `k2_ab_fused_gluon_packed` | 1-2 d (+ conv1d tile re-sweep for 4608 channels) |
| DSA indexer under DCP: dense HIP logits + local top-k + merge | ours is gated to DCP=1 | stock path | 2-4 d |
| TP8 decode all-reduce (~186 per step) + AR+norm fusion | quick-reduce INT4 on prefill only | vLLM fuses AR + AttnRes | 1-3 d |
| Decode graphs: capture every size up to max seqs × 5 | 12-04 used `[1..16]` | verify whether ATOM capture sizes count requests or tokens; vLLM uses 1..80 | hours |

Which of our optimizations transfer:
- **Transfer as is:**
  - checkpoint demotion and `cheap_first` (scheduler level)
  - offload stream priority
  - GTT pinned memory
  - fused DSpark ring prep (D1 C2; graph capture under DCP needs validation)
  - aiter #8641 MoE padding-skip
  - the 4096×1536 tables
- **Transfer as starting points:**
  - MoE `_ps`/`_sp801`/t192 for EP8 (same per-expert GEMMs)
  - Opus MLA + XCD plan, if we adopt ShardQ prefill; under KV-sharded DCP each row has only ~256 local indices, so re-measure
- **Do not transfer:**
  - G9 TP1 GEMM tables and P4 bf16 TP1 tables
  - MegaMoEInternode v1-v3/shared_in (EP16 with DP attention)
  - PP split, PP-P/D indexer, ring under PP
  - DSA dense HIP and the MLA device plan, as written: both are gated to `dcp_world_size == 1` (upstream/atom-dsa-prefill-dense-hip:aiter_mla.py:3284; k31-dspark-ep-prefill-mla:aiter_mla.py:158)

## 4. Where ATOM can beat vLLM (from vLLM's own logs)

- **Prefill:**
  - vLLM runs attention projections in BF16. ATOM uses ptpc_fp8, excluding fused q_a/kv_a and the indexer projections.
  - vLLM's main model is effectively eager on prefill; ATOM's is eager too, so this is neutral.
  - vLLM's amd_kernels `moe`/`norm`/`overlap` routes are disabled on prefill. Its KDA AKR route is rejected ("using the stock kernels").
  - vLLM JIT-compiles Triton kernels mid-serving.
  - vLLM's advantages: MegaMoE EP8, ShardQ SP prefill, and the UMBP tier with 98% hits.
- **Decode:**
  - vLLM strengths: kdamoe chain on 92/92 layers, AR + AttnRes fusion, indexer multistream, sharded lm_head, fused drafter kernels, graphs at every size.
  - vLLM weaknesses: no `ll_bf16_gemm` (router GEMM stock), drafter `dar` route unsupported, latent/shared-expert DP ignored on decode.
  - Our 12-04 ITL (~9 ms at real AL 2.95, i.e. ~26.5 ms/step) is already in vLLM's range (~30 ms/step at ~11 reqs).
- **Scheduling:**
  - vLLM caps decode at 16 seqs with an average 4.5 waiting per instance.
  - The FP4 expert-read floor is nearly flat in M [I], so running 24-32 seqs per decode costs little ITL and removes queueing. This is a legitimate recipe knob on identical hardware; report it explicitly.
- **Latency is the lever at C=64.** Little's law gives ~30 requests in flight, not 64. Throughput tracks 1/(e2el + inter-turn gap): the gap is ~11-16 s by back-calculation, so each 1 s of mean e2el ≈ 3-5% throughput [I].
  - vLLM's e2el 11.1 s splits into TTFT 2.55 s and ~8.6 s of decode.
  - Cutting ITL 8.9 to 7.5 ms (−1.4 s) and TTFT mean 2.55 to 2.0 s gives about +7-10%.

## 5. Plan

### 5.1 Exact ATOM config (24 GPUs, 3 nodes; matches vLLM's 1P2D)

Base: the 12-04 known-good TP8 config (`runs/20261204T2041Z_nightly-gem-numaunset/plan.json`) + `overrides/nightly-dspark-2decodes.yaml`. Recipe override `override_1p3d_tp8_c48` (InferenceX branch `rbrugaro/kimik31-atom-pd-agentx`), with `decode.nodes: 2` and conc 64. New override file to write at run time: `overrides/nightly-tp8dcp8-1p2d-c64.yaml`.

- **Image profile `nightly1204`:**
  - `rocm/atom-dev:nightly_202612041506`
  - ATOM from worktree `src/atom-k31-ring-pd` (branch `infx/k31-dspark-ring-pd-nightly1204`)
  - Mooncake from `src/mooncake-5584-rocm724`
- **Prefill (1 node, 8 GPU):**
  - Args: `-tp 8 --decode-context-parallel-size 8 --block-size 128 --kv_cache_dtype fp8 --index-cache-dtype fp8 --enable_prefix_caching --state-checkpoint-interval-tokens -1 --method dspark --draft-model …/Kimi-K3.1-Pro-DSpark --num-speculative-tokens 4 --gpu-memory-utilization 0.95 --max-num-seqs 48 --max-num-batched-tokens 16384` (vLLM uses 18,432; ATOM ran 8,192 on 12-04, so test 16K in R1), plus `--enforce-eager`, ptpc_fp8 online quant with the K3.1 exclusions, `--tool-call-parser kimi_k3`.
  - Synthetic AL: `--spec-decode-acceptance-length` golden 3.363, as `driver/render.py --synthetic-al golden` does; drop `ATOM_SPEC_LOSSLESS_SAMPLING`.
  - KV connector `multi[mooncake producer, lmcache_offload]`.
  - Env:
    - `ATOM_KV_HIP_GEM_POOL=1`, `ATOM_MOONCAKE_IB_DEVICE_FMT=ionic_{gpu}`, `MC_GID_INDEX=1`, `MOONCAKE_DISABLE_HIP_DMABUF=0`
    - `ATOM_ENABLE_REPLAYSSM=1`, `ATOM_STATE_CHECKPOINT_DEMAND=1`, `AITER_SITUV2_A4W4=1`, `AITER_FLYDSL_STAGE2_FP8=1`, `ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1`, `AITER_QUICK_REDUCE_QUANTIZATION=INT4`
    - `ATOM_NUMA_BIND=1`, NUMA 0,0,0,0,1,1,1,1
    - **CPU tier:** `LMCACHE_NUMA_MODE` unset, `HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_SVM_FOR_PAGED_MEM=0`, `LMCACHE_MAX_LOCAL_CPU_SIZE=96-160` (GTT; start at 96 = known-good NUMA-0 size), `OFFLOAD_STATE_CPU_SIZE=64-128`, page cache evicted before start (`driver/pagecache.py`), stall watchdog on.
  - Optional, decided in R1: `--enable-expert-parallel` (EP8), checkpoint demotion, cheap_first, offload stream priority.
- **Decode (2 nodes, 2 independent TP8/DCP8 instances):**
  - Args: `-tp 8 --decode-context-parallel-size 8 --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes [covering max-num-seqs] --gpu-memory-utilization 0.90 --max-num-seqs 16` (vLLM parity; variant 24/32) `--max-num-batched-tokens 256`. Same quant, cache and drafter flags, plus the synthetic AL.
  - Env: as the 12-04 decode (`HSA_NO_SCRATCH_RECLAIM=1`, `FLYDSL_RUNTIME_ENABLE_CACHE=1`, `ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=0`, GEM pool, HCA mapping) + `MC_NUM_QP_PER_EP=1` if the prefill uses Store (it does not here).
- **Router:** atomesh `--pd-disaggregation`, `--prefill-policy dp_sticky`, `--decode-policy` cache/session-aware across the 2 decode instances (`dp_sticky` keyed on X-Session-ID, as on 12-04). Client env is identical to vLLM's (`X_SESSION_ID` + `X_DYNAMO_SESSION_ID` from correlation id).
- **Client:** InferenceX AgentX, `cc-traces-weka-062126@23f152f6`, C=64, 3600 s, warm-up grace 300 s (`driver/launch_fullstack.sh` flow: GSM8K gate with real AL, then the 1 h client).

### 5.2 Blockers and effort

| # | blocker | needed for | effort |
|---|---|---|---|
| B1 | Prefill LMCache tier stable at DCP8 (GTT + stream priority; soak ≥ 45 min) | hit rate ≥ 95%, so TTFT stays at vLLM level | 0.5-1 GPU-day (config only if GTT holds) |
| B2 | TP8 GEMM retune: 4096×1536, 18432×1536, BF16 rows, a8w8 non-aligned M | ~5-10% prefill, a few % decode | 1-1.5 d on 1 node |
| B3 | Decode ITL-vs-batch curve at synthetic AL (8/16/24/32 seqs); graph sizes | choose max-num-seqs; confirm ITL ≤ 8.9 ms | 0.5 d on 1 node (`driver/dp_solo_launch.sh`-style solo decode + `ppbench`) |
| B4 | Mono decode behind a Mooncake consumer with DCP (lift the refusal, validate) | +~10% decode [I, from +12% agg] | 1-2 d code + 0.5 d GPU |
| B5 | EP8 prefill (`--enable-expert-parallel`) correctness + speed; E=112 a4w4 table | parity with vLLM's EP8 prefill (optional; TP8 MoE works) | 0.5 d test + 1 d table |
| B6 | Decode CPU tier (vLLM `save_decode_cache`) | only small: decode prefixes still live in decode HBM (37M-token-class pools); skip for the first run | 3-6 d, defer |
| B7 | DSA dense HIP indexer + local top-k merge under DCP | prefill (indexer is ~10-20% of prefill at long context [I]) | 2-4 d, defer |
| B8 | KDA k1/k2 configs at 12 heads/rank | prefill | 1-2 d, defer |
| B9 | #4102 ring re-port (upstream PR hygiene only) | not for the run | 1-2 d, defer |

### 5.3 Minimal run set

| run | nodes | duration | purpose | exit criterion |
|---|---|---|---|---|
| R1 prefill solo | 1 | ~3 h | TP8/DCP8 prefill with GEM pool + GTT LMCache: 45-min synthetic multi-turn soak (ppbench); chunk 8K vs 16K; EP8 on/off; collect untuned-shape list, then retune B2 | 0 abandoned saves / 0 steps > 5 s; prefill tok/s at 16K chunks recorded |
| R2 decode solo | 1 | ~3 h | TP8/DCP8 decode with synthetic AL 3.363: ITL at 8/16/24/32 seqs, ctx 80-140K; decode retune B2; graph sizes | ITL at 11-16 seqs ≤ 8.9 ms (vLLM parity) |
| R3 **comparison run** | 3 | ~1.75 h (load + GSM8K gate + 1 h client) | full 1P2D TP8/DCP8 C=64, max-num-seqs 16 (vLLM parity) | GSM8K ≥ 0.98; no client errors; numbers vs vLLM 2,740 / 1.63 s / 8.9 ms |
| R4 repeat or knob | 3 | ~1.75 h | either a repeat for variance, or decode max-num-seqs 24-32 (and mono if B4 is done) | report both; the parity run stays the headline |
| R5 (optional, cheap) | 1 | ~1.5 h | aggregated TP8/DCP8 C=48 vs vLLM single-node (1,251 tok/s, TTFT p50 0.58 s, ITL 19.8 ms; tokenspeed 1,301) | a same-node, same-GPU-count number with no P/D or CPU-tier blockers |

The live run on nodes 198/235/117 is untouched. R1, R2 and R5 each need one node. R3 and R4 need a 3-node set.

### 5.4 Expected outcome and reasoning

Throughput model [I], calibrated on both runs:
- req/s ≈ 64 / (mean e2el + G), with G ≈ 11-16 s (vLLM C=64: 12.2; our PP8 C=64: 10.6).
- output tok/s ≈ req/s × ~1,000 tokens.
- e2el ≈ TTFT_mean + ~985 × ITL_mean.

| case | assumptions | TTFT mean | ITL | e2el | out tok/s | vs vLLM |
|---|---|---|---|---|---|---|
| pessimistic | CPU tier unusable, so HBM-only hits ~85-90% at 16.8M tokens; prefill queueing | 4-5 s | 9.5 ms | 13.5-14.5 s | 2,300-2,500 | −10 to −15% |
| base | GTT tier holds (≥ 95% hit); 12-04 decode speed at AL 3.363; B2 partly done | 2.5-3.0 s | 8.0-8.5 ms | 10.4-11.4 s | 2,650-2,850 | −3 to +4% |
| optimistic | + B4 mono, decode tables, 24-32 seqs, FP8 projections | 2.0 s | 7.0-7.5 ms | 8.9-9.4 s | 3,000-3,300 | +10 to +20% |

Reasoning:
- The decode ITL evidence (~9 ms at real AL 2.95 on 12-04, with a 16-seq cap and graphs) is the main anchor. It was taken during an 18-minute healthy window at C=48; it is not a 1 h C=64 measurement.
- The prefill CPU tier is the main risk. Without it, the 1P prefill (eager, 13-19K tok/s measured) is likely to become the bottleneck at C=64, as it was on PP8 at C=128.

## 6. Fairness caveats (state them next to any number)

1. **Synthetic AL.** Both sides use golden 3.363 (vLLM: `rejection_sample_method synthetic`, `synthetic_acceptance_length 3.363`; ATOM: `--spec-decode-acceptance-length`).
   - Accuracy must come from a separate real-AL eval. vLLM: lm-eval GSM8K 0.9818. Ours: our gsm8k.py n=400. Run the InferenceX lm-eval on ATOM for a like-for-like accuracy line.
   - Check that both apply the AL per verify step the same way (distribution vs mean). If ATOM draws a per-step AL from the golden distribution and vLLM uses a mean, variance differs; the mean is the same.
2. **Drafter.** Same Inferact DSpark @e4e6e626, K=4.
   - vLLM uses probabilistic draft + block verify (synthetic at run time).
   - ATOM drops lossless sampling under synthetic AL.
   - The drafter KV layouts differ (vLLM: SWA pages in the pool; ATOM: ring in the KDA slot). That is an implementation choice and fair.
3. **CPU tier.** vLLM has UMBP on P and D (1.8 TB/node, decode saves too). ATOM has LMCache on the prefill only (≤ ~1.3 TB/node GTT), and no decode tier. This is a capability difference in vLLM's favour; say so.
4. **Precision.**
   - ATOM converts BF16 attention/shared/latent projections to FP8 (ptpc), except the fused q_a/kv_a and indexer projections. vLLM keeps BF16 but uses FP8 MLA PV and an MXFP4 indexer cache; ATOM's indexer is fp8.
   - Report the GSM8K of each. Precision is not identical in either direction.
5. **Recipe knobs.**
   - max-num-seqs and batched tokens are tunables. If R4 uses 24-32 decode seqs where vLLM used 16, publish R3 (parity) and R4 (tuned) separately.
   - vLLM's own C=48/C=264 points show it tunes these per point (5 / 16 / 96).
6. **Cluster.**
   - vLLM ran on the SemiAnalysis `mi355x-amds` cluster: EPYC 9575F, 3 TiB nodes, bare-metal RDMA, page cache dropped by a host hook, MoRIIO.
   - We run on Spur VMs: ionic VFs, a NUMA-1 NIC registration limit, Mooncake. Same GPU SKU, different host/NIC stack.
   - Our number is a local reproduction, not an official CI result.
7. **Client/trace.** Same corpus revision (23f152f6), C, duration and warm-up. Our client is the InferenceX AgentX client run by our driver (atomesh router, not srtctl).
   - Output tokens actual vs expected: vLLM 999/1,234 (81%); ours 995/1,145 (87% on PP8). Compare output tok/s and latency, not request counts.
8. **Server hit rates are not comparable.** vLLM's 98.2% exceeds the client's theoretical 97.1%: its counter includes external/UMBP lookups and probably the h(N-1) recompute. Use client-side TTFT and throughput only.
9. **Variance.** vLLM published a single run. We should show ≥ 2 runs, or state n=1.

## 7. Bottom line for the node request

- Today we cannot show "ATOM faster" at C=64. Our only C=64 number (PP8 + DP16) is 29% behind, because DP16 decode ITL (17.8 ms) is 2× vLLM's TP8/DCP8 decode.
- The same-topology evidence we do have (12-04 TP8/DCP8 decode ITL ~9 ms at real AL) points to parity, and plausibly a 10-20% win with mono decode under DCP plus TP8 tables.
- The cheapest defensible path:
  - 2 single-node days (R1, R2) to stabilise the prefill tier and measure the decode ITL curve;
  - then one 3-node parity run (R3) and one tuned run (R4).
- R5, aggregated, needs a single node and gives a clean same-node comparison against vLLM's 8-GPU point if 3-node allocations stay scarce.
