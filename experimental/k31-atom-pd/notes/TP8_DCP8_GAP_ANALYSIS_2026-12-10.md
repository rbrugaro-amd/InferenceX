# ATOM vs vLLM on vLLM's layout (1P TP8/DCP8 + 2D TP8/DCP8, C=64, 24 MI355X): gap analysis (2026-12-10)

This is a desk study. No GPU jobs were run, no runners or nodes were touched, and nothing was posted upstream.
Tags: [M] measured (source given), [R] read in code, config or logs, [I] inferred or modelled.

Sources:
- ATOM run `runs/20261210T0146Z_k31-tp8dcp8-1p2d-c64-1h`:
  - image `nightly1204` + `src/atom-k31-ring-pd` @2316b3a7a
  - measured hour 02:16:02-03:16:02, 6,008 profiled requests
- vLLM reference: InferenceX id 448908, measured hour 12-03 17:19:51-18:19:51, 9,956 requests.
  - Its logs were re-fetched into `runs/…/analysis/vllm_ref_448908/` (prefill, both decodes, router, UMBP).
- Scripts: `notes/tp8dcp8/gap_analysis.py`, `gap_recompute.py`, `gap_stepfit.py`, `gap_finishfit.py`. Run them as `python3 -I`; numpy and matplotlib come via `uv run --no-project --with numpy --with matplotlib`.
- Outputs are in `runs/20261210T0146Z_k31-tp8dcp8-1p2d-c64-1h/analysis/`:
  - `summary.json`, `ttft_rows.json` (per-request join)
  - `untuned_gemm_shapes.csv`
  - `fig1_prefill_queue_timeline.png`, `fig2_ttft_decomposition.png`

Resolution caveat: ATOM server logs carry whole-second timestamps, so per-request components are ±1 s. Means are unbiased; p50 values are quantised.

## TL;DR

| | ATOM | vLLM |
|---|---|---|
| out tok/s (per GPU) | 1,695 (70.6) | 2,740 (114.2) |
| req/s | 1.66 | 2.74 |
| TTFT p50 / p90 / mean | 13.7 / 47.0 / 20.7 s | 1.63 / 5.85 / 2.55 s |
| ITL p50 / mean | 10.8 / 10.35 ms | 8.89 / ~8.6 ms |
| e2el mean | 31.1 s | 11.1 s |

1. **The throughput gap is about 87% TTFT and about 13% ITL [I].**
   - The C=64 client is closed loop. A model calibrated on both runs (req/s = 83.5 / (e2el + 19.3 s)) reproduces both points exactly.
   - With it, cutting ATOM's TTFT to vLLM's level alone gives about 2,600 tok/s. Adding ITL parity gives about 2,760.
2. **TTFT is the prefill queue.** Of the 20.7 s mean TTFT, 17.1 s (83%) is waiting in the prefill queue [M].
   - Prefill compute is 1.6 s, the decode side (slot wait + KV load) is 1.9 s, and the router and the P to D hand-off are below 0.1 s and below 1 s.
   - The decode-side part is the same as vLLM's (about 1.5-2 s).
   - vLLM spends about 0.9 s in its prefill. By Little's law, ATOM spends 17.9 s.
3. **The prefill is saturated (busy about 98-100%). It is not blocked.**
   - Steps run back to back: the largest gap is 4 s, and gaps of 3 s or more total 55 s in the hour.
   - The engine reports about 28 requests waiting on average (p90 57, max 81). The queue is empty in only 15% of samples.
   - vLLM's prefill had 0.83 waiting on average and was empty in 73% of samples [M].
   - The two prefills did a similar amount of work: ATOM computed 52.4M tokens in the hour, vLLM 49.4M. But vLLM did it for 1.66× as many requests and with headroom. Its 10 s samples reach a p99 of 42K and a maximum of 78K tok/s; ATOM's plateau is 15-20K.
4. **Three causes make the prefill the bottleneck, ranked:**
   - **(a) Recompute.** ATOM computes 8.8K tokens per request; vLLM computes about 5.0K, and the theoretical figure is 4.1K. Of ATOM's 52.7M computed tokens, 28.3M are above the client's theoretical 96.8% hit, which is about 54% of prefill busy time.
     - The single largest piece: 144 later turns (2.4% of requests) recomputed their whole history. That is 18.3M excess tokens, about 35% of prefill time.
     - Most of them came back after an idle gap of about 300 s. That matches the CPU state tier, which holds 499 entries per rank, about 300 s of history at 1.66 req/s (`OFFLOAD_STATE_CPU_SIZE=16`).
   - **(b) FCFS on a heavy-tailed workload.** 77% of requests need ≤4K computed tokens, which is one chunk, yet they wait 17.1 s, the same as the big ones. The top 1% of requests carry 39% of the prefill tokens.
     - vLLM runs `shortest_prefill_first`. ATOM's `cheap_first` exists only in our PP8 overlay, not in this tree.
   - **(c) Prefill speed.** A full 8K chunk of a single request takes 0.40 s at under 128K of context and 0.56 s at 512-768K, i.e. 21K down to 14.6K tok/s.
     - Steps in which a request finishes take 0.67 s instead of 0.43 s. That per-request overhead costs about 18% of the hour.
     - The context-dependent indexer/attention term is about 7% on average.
     - Untuned GEMMs (the ~926 distinct M of 4096×1536, and more) are ≤1%.
5. **Decode at equal batch is +6-10 ms a step (+25-40%) slower than vLLM.**
   - At 12 running: 36.8 vs 29.8 ms, which is ITL 10.9 vs 8.9 ms.
   - The likely cause is the unfused decode path: "Kimi-K3 mono decode off: KV connector mooncake" [M log]. vLLM runs the fused kdamoe chain on 92/92 layers, AR+AttnRes fusion, the DSA indexer on an aux stream, and fused drafter/sampling kernels.
   - Graphs are not the issue: sizes 1-16 requests are captured, which is M 5-80. The untuned decode GEMMs are <0.5 ms a step [I].
6. **Fixes:**
   - **Config only (this tree):**
     - State tier 16 → 48-64 GB/rank, with LMCache 96 → 64-72 GB/rank to stay within the ~1 TB NUMA-0 GTT budget.
     - `--max-num-batched-tokens 16384`.
     - Expected about 2.2-2.4K tok/s [I].
   - **Code:**
     - Ports from our PP8 branch: state supersede / shared pool, and `cheap_first`, at 0.5-1 d each.
     - The prefill per-request overhead, after the profile below.
     - Mono decode under a Mooncake consumer with DCP.
     - Together these are needed for parity (about 2.6-2.9K) [I].

## 1. TTFT decomposition (measured hour, 6,008/6,008 requests joined)

Join method:
- client record → prefill `Request N arrived` (same prompt tokens, earliest after the client start)
- → first and last `Scheduled prefill batch` line containing N
- → end of the last chunk (the next schedule line)
- → decode `Request M arrived` (same prompt tokens, earliest after it)
- → client first token

[M: `analysis/ttft_rows.json`]

| component | mean | p50 | p90 | p99 |
|---|---|---|---|---|
| router → prefill arrival | 0.07 s | 0.07 | 0.47 | 0.67 |
| **prefill queue (arrival → first schedule)** | **17.13 s** | 9.0 | 44.0 | 104.9 |
| prefill compute (first schedule → last chunk done; 2.2 chunks per request on average) | 1.59 s | 1.0 | 2.0 | 14.0 |
| hand-off (prefill done → decode arrival) | < 0.01 s | 0 | 0 | 1 |
| decode first token (decode arrival → first token: slot wait + KV load 0.108 s mean + first step) | 1.86 s | 0.40 | 6.8 | 15.7 |
| **TTFT** | **20.66 s** | 13.66 | 46.97 | 109.0 |

By TTFT band (means within the band):

| band | TTFT | queue | prefill compute | decode first token | computed tokens |
|---|---|---|---|---|---|
| p40-p60 | 13.8 s | 9.0 (65%) | 1.4 | 3.3 | 6.8K |
| p85-p95 | 47.9 s | 44.8 (94%) | 2.7 | 0.3 | 17.7K |
| all (mean) | 20.7 s | 17.1 (83%) | 1.6 | 1.9 | 8.8K |

- **The queue dominates at p50, p90 and the mean.**
- The decode share is larger mid-distribution. When the prefill releases a burst, the 16-slot decode cap is hit: running = 16 in 22% / 13% of the decode0 / decode1 samples. In the p90 band the decodes are starved and admission is immediate.
- Server-side Prometheus agrees [M, `server_metrics_export.csv` via the dashboard]:
  - prefill0 queue: mean 17.16 s, p50 9.6, p90 49.7
  - prefill local TTFT: mean 18.75 s
  - decode queue: mean 2.2 / 1.3 s
  - KV load: mean 0.108 s
- **FCFS signature.** Requests that compute ≤4K tokens (n=4,636, 77%) wait 17.1 s in the queue. Those that compute over 64K (n=136) wait 19.7 s, about the same.
- **vLLM** (no per-request logs; Little's law on its 10 s engine samples) [I]:
  - prefill system time ≈ (1.56 running + 0.83 waiting) / 2.74 req/s ≈ **0.9 s**
  - decode side ≈ 1.5-2 s: 3.3 waiting per instance, of which 2.4 are "Deferred" (MoRIIO fetch of the full KV; vLLM's decode local prefix hit is 0%, its external hit 100%)
  - **So the decode-side TTFT is at parity, and the whole 18 s TTFT gap is prefill queueing.**

## 2. Prefill

### 2.1 Load, duty cycle, queue

Over the measured hour [M]:
- 6,922 steps, 52.37M computed tokens, i.e. **14.5K tok/s on average at ~100% duty**.
- 7.57K tokens per step (88% of steps are full 8K) and 1.92 requests per step.
- The mean step is 0.520 s.
- Engine 10 s samples: computed tok/s mean 14.5K (max 19.9K); running 1.54; **waiting 28.2 mean, p90 57, max 81**; waiting = 0 in 15% of samples.
- Gaps between schedule lines of 3 s or more: 18 of them, 55 s total (1.5%). The largest is 4 s.
- Offload work inside steps:
  - LMCache loads: 172, 31.2M tokens, 158 ms mean, 27 s total
  - "state load waited … This is TTFT": 221, 23 s total
  - Together about 1.4%.
- **Verdict: compute-bound in the sense of always busy. It is not idle and not blocked on saves or transfers.**
  - 0 transfer failures, 0 abandoned saves.
  - LMCache save cost: p50 10 ms per rank-save.
- `fig1` shows the queue sawtooth (ATOM) against vLLM's near-empty queue. ATOM's prefill tok/s sits at a 15-20K ceiling; vLLM's is demand-following, with spikes to 40-78K.

### 2.2 Step time vs context and batch

From 1-second timestamps; the mean of the gaps between schedule lines is unbiased [M: `gap_stepfit.py`, `gap_finishfit.py`].

Single-request full 8K chunks, by context:

| context | 0-128K | 128-256K | 256-384K | 384-512K | 512-640K | 640K+ |
|---|---|---|---|---|---|---|
| steps | 2,570 | 740 | 348 | 260 | 175 | 79 |
| s per 8K step | 0.400 | 0.436 | 0.460 | 0.488 | 0.560 | 0.557 |
| tok/s | 20.5K | 18.8K | 17.8K | 16.8K | 14.6K | 14.7K |

All full steps, bucketed by the largest context in the step: 0.44 s (<64K) → 0.67-0.75 s (512-768K) → 0.96 s (>768K, n=23).

- **The per-request / finishing-step overhead is the surprise.**
  - Full steps with no finishing request take 0.426 s (n=4,206).
  - Steps in which 1, 2, 3 or 4+ requests finish take 0.59-0.64, 0.62-0.68, 0.58-0.74 and 0.65-0.73 s.
  - A single request's last chunk of under 2K tokens takes 0.57-0.65 s, longer than a full 8K mid-request chunk.
  - 39% of steps contain a finishing request. Their excess over 0.426 s adds up to **about 650 s, ~18% of the hour**.
  - The fit `dt = 0.31 s + 0.036 s × (Σ new×ctx / 1e9) + 0.077 s × n_req` gives:
    - context term 7% of the hour (255 s)
    - about 77 ms per extra request in a batch
  - Candidates [I], to be split by the profile in section 6:
    - first-token sampling and the DSpark draft pass for finishing rows
    - the KDA state-checkpoint store (32.8 MiB per rank)
    - per-sequence metadata and `upload_numpy` pinned staging. There are 42.5K "staged through a fresh pinned block every call" warnings, about 0.5 per step per rank.
    - LMCache lookup/build_meta: 80 s of CPU in the hour from `OFFLOAD-PERF`
    - the per-request save fence (`producer_fenced=1`)
    - Mooncake producer bookkeeping

### 2.3 Tokens computed vs cached

Requests first scheduled in the hour [M]:
- input 766.6M tokens
- cached at first schedule 714.0M (**93.1%**), of which:
  - HBM ≈ 89.1%
  - LMCache-loaded 31.2M (4.1%)
- **computed 52.6M (6.9%) = 8.8K per request**

By turn type [M: `gap_recompute.py`; previous turn of the same conversation, warm-up included]:

| class | turns | input | computed | note |
|---|---|---|---|---|
| first turn of a conversation | 852 | 16.7M | 11.9M (71%) | 687 with zero hit. A shared system prompt across sessions cannot hit: there is no state checkpoint at that boundary (`--state-checkpoint-interval-tokens -1`, demand checkpoints only) |
| later turns | 5,059 | 734.8M | 37.3M | the unavoidable delta (prompt growth since the previous turn) is 16.4M, of which 4.9M are the previous **output** tokens. The decode generated those, and the prefill never saw them: no decode-tier save, unlike vLLM's `save_decode_cache`. **Excess 20.9M** |
| ↳ "big miss" later turns (cached < 50% of the previous prompt) | 144 | 22.3M | 22.2M | **excess 18.3M = 35% of the hour's prefill time.** 110 of them are weka_main. Gap since the previous turn: p50 **300 s**, p90 949 s |
| later turns whose prompt shrank (compaction) | 97 | 17.7M | 3.5M | mostly unavoidable |

Excess recompute by idle gap before the turn:

| gap | <60 s | 60-290 s | 290-310 s | 310-600 s | 600-1200 s | >1200 s |
|---|---|---|---|---|---|---|
| excess tokens | 4.1M | 2.6M | **9.1M** | 4.1M | 1.9M | 2.7M |
| big misses / turns | 59 / 4,654 | 14 / 334 | 37 / 83 | 27 / 56 | 12 / 14 | 14 / 15 |

**Why the CPU tier did not save them** [M, prefill log]:
- **State tier.** "kimi_k3 offload: state tier up, entry=32.78 MiB, **max_state_entries=499**" per rank, from `OFFLOAD_STATE_CPU_SIZE=16`.
  - By the end: 5,694 state stores and **5,211 state hashes evicted**; 336 state loads in total.
  - 499 entries ÷ 1.66 req/s ≈ **300 s of history**, exactly where the misses start.
  - Without the recurrent state, the KV held in LMCache is unusable: `joint kv … no_rung_above_hbm=244`.
  - Our PP8 runs share the state with the KV pool (`ATOM_OFFLOAD_POOL_SCALE=bytes`) and drop superseded states (`OFFLOAD_STATE_SUPERSEDE=1`). Neither exists in this tree; the override nulls them.
- **KV tier.** `LMCACHE_MAX_LOCAL_CPU_SIZE=96` GB/rank. 751.5 GB stored.
  - **Full from 03:01:56**, after which 40.5K "Failed to allocate memory block … no memory is available" warnings follow. New KV was no longer stored in the last 14 min; it looks like LRU eviction did not free space.
- **HBM.** 16,415 blocks per rank (≈16.8M logical tokens, as vLLM's 16.3M); 90,631 blocks evicted. Running KV usage peaked at 51%; the rest is reusable cache.

**Recompute vs vLLM:**
- vLLM computed 49.4M tokens for 9,956 requests (**~5.0K per request**). Its hit is GPU 42.1% + UMBP 56.1%; UMBP is 1.8 TB per node on P and D.
- ATOM computed 52.7M for 6,008 (**8.8K per request**). The theoretical figure is 24.5M (4.1K per request).
- At ATOM's 14.5K tok/s busy rate, the excess above theoretical (28.3M) costs **~1,950 s, 54% of the prefill hour**, and the big misses alone ~1,260 s (35%).
- Client-reported "prompt cache read" is 96.1%, but it comes from the decode, so it is not a prefill hit. The server-wide `gpu_cache_hit_rate` of 0.928 mixes P and D.

### 2.4 Untuned GEMMs (prefill 28,624 lines; every shape is in `analysis/untuned_gemm_shapes.csv`)

aiter logs a shape once per process per new M, so a count is the number of distinct M values × ranks, not a call count. Every listed GEMM runs on every step.

| server | N×K | dtype → route | distinct M | lines | M range | call site [R] | est. share of step time [I] |
|---|---|---|---|---|---|---|---|
| prefill | **4096×1536** | fp8 a8w8 bpreshuffle → default CK config | **926** (119 ≤1K, 437 1-4K, 369 4-8K, 1 = 8192) | 13,208 | 19-8192 | DSA indexer `wq_b` (replicated, 24 MLA layers) | 2×8192×4096×1536×24 = 2.5 TFLOP per step per GPU ≈ 3 ms at ~800 TF/s; ≤0.5% even at 2-3× slower than tuned |
| prefill | **256×7168** | bf16 → "using torch solution:0" (hipBLASLt) | 1,872 (274 1-4K, 513 4-8K, 1,084 > 8192) | 15,416 | 2,053-14,927 | DSpark drafter `write_context_kv` (k,v rows of `qkv_proj`, 5 layers; M = context rows, can exceed the chunk) | ~0.2 TFLOP per step ≈ 0.5 ms; ~0.1% |
| decode ×2 | 18432×1536 | fp8 a8w8 → default CK | 16 | 128 each | 5-80 (graph sizes) | MLA `q_b` with DCP query replication | weight-read 28 MB per layer, about 0.2 ms per step in total; <0.5 ms even if 2× slow |
| decode ×2 | 4096×1536 | fp8 a8w8 → default CK | 17 | 136 each | 5-80, 256 | indexer `wq_b` | negligible |

- **Total for untuned GEMMs: ≤1% of prefill time and ≤1-2% of decode step time.** Tuning is cheap (hours, G9 method) but not a lever here.
- vLLM pads prefill M to 18,432, so it logs only 6 bf16 shapes, all at M=18432: 2112×7168, 2304×1536, 1536×7168, 4096×1536, 128×7168, 32×7168.
- Tuning directories `src/gemm-k31-tp8dcp8-{prefill,decode}` appeared at 03:55, apparently from another session; not touched here.

### 2.5 Stack differences on the prefill [R]

| item | ATOM (this run) | vLLM 448908 | our PP8 prefill stack |
|---|---|---|---|
| chunk / batched tokens | 8,192 | **18,432** (M padded) | 8,192 |
| order / admission | FCFS | **shortest_prefill_first**, cache-aware admission, `PREFILL_ADMISSION_SHARE 0.5` | `cheap_first` (overlay only) |
| attention parallelism | DCP8, KV-sharded sparse prefill | DCP8 + **ShardQ SP prefill** (99.2% of tokens on ShardQ) | PP8 × TP1 |
| MoE | TP8 FlyDSL a4w4 (inter 384 per rank) | **MegaMoE EP8** (112 experts per rank), routed tail on own rows | TP1 + tables |
| graphs | `--enforce-eager` | effectively eager on prefill (dspark_head compiled) | eager |
| attention projections | ptpc FP8 (with exclusions) | BF16 | ptpc FP8 |
| host tier | LMCache 96 GB/rank + state 16 GB/rank (499 entries), GTT | **UMBP 1.8 TB per node, P and D** (decode saves too) | LMCache 96-200 + state 16-128 GB, shared pool, supersede |
| PP8 optimisations | **absent** (grep of `src/atom-k31-ring-pd`): `ATOM_DSA_PREFILL_DENSE_HIP`, `AITER_MLA_USE_OPUS`, `ATOM_MLA_PREFILL_DEVICE_PLAN`, `OFFLOAD_STATE_SUPERSEDE`, `ATOM_OFFLOAD_POOL_SCALE`, `OFFLOAD_SKIP_DRAFT_PAGES`, `ATOM_OFFLOAD_STREAM_PRIORITY`, `ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE`, `ATOM_PREFILL_ORDER`. The G9 / P4 bf16 tables are TP1 shapes and do not apply. The checkpoint-demotion counter is present (3,141 demoted) | n/a | all present (DSA dense HIP and device plan are gated to DCP=1) |
| measured busy prefill rate | 14.5K mean, 19.9K max (10 s) | ≥25K inferred (p90 23.5K, p99 42K, max 78K per 10 s, at ρ≈0.5) | 25.7K mean(active) at C=64, 35.6K at C=128, max 58K |

## 3. Decode

### 3.1 Batch and waiting

| metric (measured hour, 10 s samples) | ATOM d0 / d1 | vLLM d0 / d1 |
|---|---|---|
| running mean (cap 16) | 9.5 / 8.4 | 11.9 / 11.9 |
| share of samples at 16 | 22% / 13% | 28% / 28% |
| waiting mean | 1.8 / 1.0 | 3.3 / 3.3, of which Deferred (KV fetch) 2.35 / 2.5 |
| gen tok/s mean | 921 / 824 | 1,372 / 1,379 |
| acceptance length | 3.363 / 3.363 | 3.355 / 3.355 |
| decode prefix reuse | 94.8% / 94.0% held locally; suffix-only receive 5.7%; KV load 0.108 s mean, p90 0.19 s | local 0%, external 100% (full KV each turn over MoRIIO) |

- ATOM's decodes run smaller and burstier batches because the prefill starves them (`fig1` bottom panel).
- Decode-side TTFT is still ~1.9 s, the same as vLLM's.

### 3.2 Step time at equal batch

Step time = running × AL / gen tok/s, averaged per running value [I from M].

| running | 4 | 8 | 12 | 16 | overall |
|---|---|---|---|---|---|
| ATOM ms/step (d0/d1 mean) | 25.5 | 32.2 | 36.8 | 42.5 | 34.7 (at 9.0 running) |
| vLLM ms/step | 19.5 | 23.0 | 29.8 | 32.9 | 29.0 (at 11.9 running) |
| Δ | +6.0 | +9.2 | +7.0 | +9.6 | |
| ITL = step / AL | 7.6 vs 5.8 | 9.6 vs 6.9 | 10.9 vs 8.9 | 12.6 vs 9.8 | 10.35 vs ~8.6 (client mean) |

- **The ~2 ms ITL gap is all step time at equal batch.** ATOM is slower despite running smaller batches.
- The extrapolated intercept is ~20 vs ~14 ms. The slope is ~1.4 vs ~1.2 ms per request.

Where the extra 6-10 ms per step comes from [R/I]:
1. **Mono decode refused.** "Kimi-K3 mono decode off: KV connector mooncake" on every decode rank [M].
   - Mono gave +12% at C=64 aggregated, i.e. ~4-5 ms of a ~37 ms step [I].
   - vLLM's equivalents are all on [M, `mia1-p01-g19_decode_w0.out`]:
     - "kdamoe: moe chain on 92/92 MoE layers, latent tail kernel on 92 layers, fused all-reduce + AttnRes on"
     - `VLLM_ROCM_DSA_MULTISTREAM` (indexer + DCP score all-gather/merge on an aux stream)
     - fused drafter kernels (q/k norm + RoPE + KV insert on 5 layers, sharded context projection)
     - fused Markov sampling
     - lm_head exchange
2. **The DSA path.** "Sparse DCP persistent attention enabled: rebuilding metadata after each full indexer layer" [M]: 24 metadata rebuilds per step on the main stream, where vLLM overlaps the indexer [I].
3. **TP8 MoE (FlyDSL a4w4, inter 384) on both** sides; the FP4 expert-read floor is similar. Not a differentiator [I].
4. **Graphs are not the cause.** `--cudagraph-capture-sizes [1..16]` count requests, so tokens M = 5..80, matching vLLM's 1..80 [M: decode untuned M values 5, 10 … 80].
5. **Untuned 18432×1536 / 4096×1536 at small M** add <0.5 ms [I].
6. **The drafter is the same model and K.** ATOM uses a ring in the KDA slot; vLLM uses fused kernels. Part of item 1.

## 4. Cache: theoretical vs achieved

| | client theoretical | prefill hit at first schedule | computed per request | computed tokens in the hour |
|---|---|---|---|---|
| ATOM | 96.82% (`results/*conc64.json`) | **93.1%** (HBM ≈89.1% + LMCache 4.1%) | 8.8K | 52.7M (6.9%) |
| vLLM | 97.1% | 98.2% server-reported (GPU 42.1% + UMBP 56.1%; includes external lookups, so not strictly comparable) | ~5.0K | 49.4M (~3.6%) |

- **ATOM recomputed 28.3M tokens above the theoretical figure, ~1,950 s of prefill time (54% of the hour).**
  - 18.3M are big misses after ≥300 s idle: the state tier was too small, and from 03:02 the KV tier was full.
  - ~4.9M are previous-turn outputs: no decode-tier save.
  - Most of the rest are first turns that cannot share a system prompt (no state at that boundary).
- vLLM's computed-per-request is ~1.2× its theoretical figure; ATOM's is 2.15×.

## 5. Ranked causes, contributions and fixes

Throughput model [I]: req/s = 83.5 / (e2el + 19.3 s), fitted to both runs. Output tok/s ≈ req/s × ~1,020.
- Each 1 s of e2el is worth ~2% at ATOM's point and ~3.3% at vLLM's.
- TTFT accounts for 18.1 of the 20.0 s e2el gap; ITL accounts for ~1.8 s.

| # | cause | evidence | share of the gap [I] | fix (config → code) | expected effect [I] |
|---|---|---|---|---|---|
| 1 | **Prefill recompute**: state tier holds 499 entries ≈ 300 s; LMCache full from 03:02 with no eviction; no decode-tier save; no cross-session prompt reuse | §2.3: 28.3M excess tokens, 144 big misses = 35% of prefill time | ~45-50% of the TTFT gap (half of the prefill load) | **Config:** `OFFLOAD_STATE_CPU_SIZE=48-64` (1.5-2K entries ≈ 9-20 min) and `LMCACHE_MAX_LOCAL_CPU_SIZE=64-72` (≤1 TB NUMA 0 total). **Code:** port `OFFLOAD_STATE_SUPERSEDE` + `ATOM_OFFLOAD_POOL_SCALE=bytes` + `OFFLOAD_SKIP_DRAFT_PAGES` (0.5-1 d); fix the LMCache allocation failures at full capacity (0.5 d); decode-tier save (3-6 d, defer); periodic state checkpoint at the system-prompt boundary (`--state-checkpoint-interval-tokens` > 0, test: costs checkpoint slots) | computed per request 8.8K → ~6K (config) → ~5K (ports): −14M to −20M tokens per hour of prefill work |
| 2 | **FCFS order** at ρ≈1 on a heavy-tailed load | §1: ≤4K-token turns wait 17.1 s, like 64K+ turns; the top 1% = 39% of tokens | ~25-30% of the TTFT gap (it sets what small turns see) | **Code:** port `cheap_first` (`ATOM_PREFILL_ORDER=cheap_first ATOM_PREFILL_MAX_BYPASS_S=120`) from `src/overlay-k31-prefill-dspark-full` (0.5 d). Our open-loop model said −7 s mean TTFT at C=64 | p50 TTFT from ~14 s → ~1-2 s even before capacity fixes; mean depends on ρ |
| 3 | **Prefill capacity** ~14.5-21K tok/s vs vLLM ≥25K | §2.2: per-request/finishing-step overhead ~18%; context term ~7%; 8K chunks | ~20-25% of the TTFT gap. Needed for headroom: at vLLM's 2.74 req/s, even 5K per request = 13.7K tok/s, ρ≈0.9 | **Config:** `--max-num-batched-tokens 16384` (vLLM 18,432; amortises per-step cost; check layer-0 dense M>15,887 FlyDSL overflow (P7) under TP8, where N per rank = 8448). **Code:** remove the per-request overhead once profiled (1-3 d); EP8 prefill `--enable-expert-parallel` + E=112 a4w4 table (1.5 d, untested on K3.1); SP / ShardQ prefill (weeks); DSA dense HIP + Opus MLA under DCP (2-4 d, ≤7% here) | +20-35% prefill rate |
| 4 | **Decode step +6-10 ms at equal batch** | §3.2 | ~13% of the throughput gap (ITL 10.35 → 8.6 ms) | **Code:** lift the mono-decode refusal for a Mooncake consumer under DCP (1-2 d + validation); indexer multistream / metadata rebuild; decode tuning of 18432×1536 and 4096×1536 at M 5-80 (hours, small). **Config (after 1-3):** `--max-num-seqs 24` to absorb bursts (report separately from the parity run) | −4-6 ms per step → ITL ~9 ms |
| 5 | Offload in-step waits, idle gaps, `upload_numpy` pinned staging | §2.1: LMCache loads 27 s, state-lane waits 23 s, gaps 55 s, 42.5K staging warnings | ~3% of prefill time | offload stream priority port; CpuGpuBuffer for per-forward uploads (hours) | small |
| 6 | Untuned GEMMs | §2.4 | ≤1% prefill, <0.5 ms decode | 4096×1536 fp8 (M 19-8192 and 5-80), 18432×1536 (5-80), 256×7168 bf16 (2-15K) tables | small |
| n/a | Decode-side admission / KV hand-off | §1, §3.1 | none (parity) | — | — |

Expected outcomes [I, with the model above and ρ-limited prefill]:
- **Config only** (rows 1 and 3 config, this tree): computed ~6.4K per request.
  - The client then pushes req/s up until the prefill saturates again: r_max ≈ 15.5K / 6.4K ≈ 2.4 req/s.
  - FCFS keeps TTFT in the 5-8 s range, so **~2.2-2.4K tok/s (−12 to −20% vs vLLM)**.
- **+ supersede/shared pool + cheap_first ports:** TTFT mean ~3-4 s, **~2.5-2.6K**.
- **+ the per-request prefill overhead removed + mono decode:** **~2.7-2.9K (parity to +5%)**.
- Matching vLLM on the same 24 GPUs needs all three prefill items plus the decode item.

## 6. Proposed one-node GPU profile (prefill alone)

Goal: confirm items 2-3 and apportion the prefill step:
- the 0.40 s single-request 8K step
- the +0.2-0.3 s of finishing / multi-request steps
- the context slope, and the effect of 16K chunks

The cache items (1) are already proven from logs and need no profile.

**Server.** One node; the prefill node of this run's `plan.json`, standalone:
- Same image `nightly1204` + `src/atom-k31-ring-pd` @2316b3a7a.
- Same argv and env (TP8, DCP8, eager, GEM pool, ptpc_fp8, DSpark, synthetic AL) plus `ATOM_TORCH_PROFILER_DIR=<run>/solo0/torch_prof`.
- Build it with `driver/solo_plan.py` (prefill of the P/D plan as a solo server) or a TP8 variant of `driver/ppbench/ppbench_plan.py`. The latter is PP8-specific today: keep argv/env and drop `--kv-transfer-config` except where noted.
- Load: `driver/ppbench/prefill_bench.py`, which sends random distinct prompts of ctx tokens with max_tokens 1. Trigger the profiler with `/start_profile` and `/stop_profile` as in `driver/profile_capture.sh`.
- Run the cases in order, ~2.5-3 h of node time in total (each server start ~6-8 min):

| # | server variant | load (prefill_bench) | profiler window | what it settles |
|---|---|---|---|---|
| P0 | no connector, 8K chunks, prefix caching off | n=4, ctx=131,072, conc=1; then n=2, ctx=524,288, conc=1 (pure mid-request 8K chunks at growing context) | 10 s each (~20 steps), all 8 ranks, `record_shapes` | per-category share of the 0.40-0.56 s step: MoE a4w4 FlyDSL, a8w8 / bf16 GEMMs, KDA chunk kernels + conv1d, DSA indexer logits / top-k, sparse MLA + DCP q/kv transport, TP8 all-reduce (quick-reduce INT4), drafter context-KV, host gaps (eager launch) |
| P1 | same as P0 | n=200, ctx=2,048, conc=4; then n=100, ctx=6,144, conc=2 (every step holds 2-4 finishing requests) | 10 s, ranks 0 + 4; also `py-spy dump` of the engine core during the window | **the +0.2-0.3 s per finishing step**: sampling + DSpark draft for finishing rows, state-checkpoint store (32.8 MiB per rank), per-sequence metadata, `upload_numpy` pinned staging, scheduler CPU time |
| P2 | P1 + `kv-transfer-config` = `lmcache_offload` only (same LMCache/state env, GTT) | same as P1 | 10 s | save / lookup / fence cost per finishing request (`OFFLOAD-SAVE-PROF`, `OFFLOAD-PERF`) vs P1 |
| P3 | P0 with `--max-num-batched-tokens 16384` | as P0 at ctx 131,072 + a 100-question GSM8K check (layer-0 FlyDSL M>15,887 overflow, P7) | 10 s | tok/s gain from 16K chunks; correctness |
| P4 (optional) | P0 + `--enable-expert-parallel` (EP8) | as P0 at ctx 131,072 + GSM8K 100 | 10 s | MoE share under EP8 vs TP8; whether EP8 works on K3.1 |

Exit criteria:
- (a) a category table for P0 at 128K and 512K;
- (b) P1/P2 attribute at least 80% of the finishing-step excess to named ops;
- (c) a P3 tok/s ratio.

Traces are ~0.5-1 GB per rank per 10 s window. Keep ranks 0 and 4 for P1/P2.

If a second node-day frees up, run a decode follow-up:
- Standalone TP8/DCP8 decode in the `driver/dp_solo_launch.sh` style, synthetic AL 3.363, fixed batches of 4/8/12/16 at contexts of 80-140K.
- Take 2 s profiler windows to apportion the +6-10 ms per step (unfused MoE/AR chain, indexer metadata rebuilds, drafter).
- Repeat with mono decode forced on, without a connector, to size item 4 before the code change.
