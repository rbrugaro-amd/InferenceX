# Kimi-K3.1 on ATOM, vLLM's C=64 layout (1P TP8/DCP8 + 2D TP8/DCP8): kernel + system work plan (2026-12-10)

This is a desk plan. No GPU jobs, no runners, no upstream posts. Node 117 is busy until about 05:56 UTC and no other node
is allocated, so every GPU item is in the validation list (section 4), sized in node time.
Tags: [M] measured (source given), [R] read in code, logs or PR text, [I] inferred.

Inputs:
- `notes/TP8_DCP8_GAP_ANALYSIS_2026-12-10.md` ("gap"): log analysis of `runs/20261210T0146Z_k31-tp8dcp8-1p2d-c64-1h`.
- `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md` ("profile"): node 117 traces, GEMM tables.
- `notes/TP8_DCP8_MONO_DECODE_2026-12-10.md` ("mono"): branch `infx/k31-tp8dcp8-mono-decode-pd`.
- `notes/ATOM_TP8_DCP8_VS_VLLM_C64_PLAN_2026-12-10.md` ("vllm plan"): what vLLM ran.
- `notes/UPSTREAM_TRACKER.md` rows 4, 5, 12, 13 and 23: the PP8-stack work that may port.

Baseline (run `20261210T0146Z`, the same 24 GPUs as vLLM) [M gap TL;DR]:

| | ATOM | vLLM 448908 |
|---|---|---|
| out tok/s | 1,695 | 2,740 |
| TTFT p50 / mean | 13.7 / 20.7 s | 1.63 / 2.55 s |
| ITL p50 | 10.8 ms | 8.89 ms |

- The gap is about 87% TTFT and 13% ITL.
- TTFT is 83% prefill queue. The queue comes from three causes:
  - recompute: 8.8K computed tokens per request, against 5.0K for vLLM;
  - FCFS order;
  - prefill speed: 14.5K tok/s at 100% duty.
- Gains below are converted with the gap note's closed-loop model, req/s = 83.5 / (e2el + 19.3 s), out tok/s ≈ 1,020 × req/s.
  Each 1 s of mean e2el is worth about 2% at ATOM's current point.
- At ρ≈1, a prefill-rate gain shows up as a non-linear drop in queue time, so prefill items are quoted as a step-time or
  rate change.

## 0. Upstream snapshot used (fresh, 2026-12-10 ~05:00 UTC)

**ROCm/ATOM**
- `git -c gc.auto=0 fetch origin` in `atom/`: main = `9a59c3c08` (#3006, 12-10).
- Our TP8 tree `src/atom-k31-ring-pd` @`2316b3a7a` sits on main `73442a394` (12-04) plus:
  - #4102 (pre-12-09 head);
  - the ring-P/D, GEM-pool and HCA patches.
- It is **54 commits behind main**.
- PR heads were fetched read-only as `refs/remotes/origin/pr/<n>`: #4209 #4375 #4372 #4335 #4366 #4258 #4061 #4145
  #4144 #4379 #4323 #4324 #4297 #4365 #4161 #3697 #4052 #4349 #4102 #3320 #3329 #2737 #3193 #3511 #4380 #4346 #3766
  #4389 #4373 #4369.
- Open/merged state comes from the GitHub PR list pages (queries: kimi, K3, mono, sequence parallel, row shard, lmcache
  evict, warmup, expert parallel, consumer offload).

**ROCm/aiter**
- The local fetch failed twice ("pack has N unresolved deltas"), so `aiter/` origin/main is stale (`e62e1a7e3`). It was used
  only for `model_configs` contents.
- aiter PR state comes from the GitHub PR list pages (queries: MegaMoE, kimi, indexer/top-k, reduce-scatter/all-gather,
  Kimi-K3 EP8) and PR pages #8968 and #9522.

**Apply checks [M]**
- Method: `git apply --check` in the `src/atom-k31-ring-pd` and `src/atom-k31-ring-pd-mono` worktrees (nothing written).
- A trial stack was also applied to a throw-away `git archive` copy in /tmp, deleted afterwards.
- **These checks are textual only. No test has run.**

| patch | onto | result |
|---|---|---|
| #4335 (shortest-first), #4258 (dense codec upload), #4061 (DCP prefill filter, includes #4323's upload fix), #4324 (sampled top-k), our `737f9282b` (offload stream priority, minus docs) | 2316b3a7a, stacked in this order | **clean** |
| our `f0e5e6b73` (cheap_first), #4366, #4323, #4375, our DSA dense `1adc57412` | 2316b3a7a | clean |
| #3622 (DCP decode plan reuse), #3628 (fused ReplaySSM), #4226 (outputs from main thread), #4180 | mono tree 7f5d7675e, stacked | **clean** |
| #3006 | mono tree | fails (attention_mla.py) |
| #4289 / #4352 (producer defer), #4379, #4372, #3697, our `b79a25533` (demote), `4341db7db` (offload timing), endpoints supersede `94faa536e`, #3329, #4369 | 2316b3a7a | conflicts: port needed |

## 1. Ranked items

Kinds:
- K = kernel or model code;
- S = system: scheduler, cache tiers, P/D path;
- C = config only.

Actions:
- **as-is** = use upstream main or config as it is;
- **cherry-pick** = take an upstream PR;
- **port** = take our branch;
- **new** = implement.

| # | item | kind | expected gain (citation) | effort | risk | upstream status (12-10) | action |
|---|---|---|---|---|---|---|---|
| 1 | **CPU state tier 16 → 48 GB/rank, LMCache 96 → 72 GB/rank** (8 × 120 = 960 GB, within the ~1 TB NUMA-0 GTT budget) | C | Prefill recompute 8.8K → ~6.4K tokens/request [I gap §5]. Root cause: 144 "big miss" turns (2.4%) recomputed 18.3M tokens, **35% of the prefill hour**, after ~300 s idle. That matches 499 state entries ≈ 300 s [M gap §2.3]. Alone about +25-35% out tok/s (~2.1-2.3K) [I] | minutes | low: host memory; check `numastat` NUMA-0 free ≥ 1 TB | `OFFLOAD_STATE_CPU_SIZE` is on main as-is (default 32) | **as-is** (override) |
| 2 | **Shortest-first admission** + partial-prefill reserve | S | ≤4K-token turns (77% of requests) wait 17.1 s, the same as 64K+ turns [M gap §1]. p50 TTFT ~14 → 1-2 s; mean depends on ρ [I gap §5 row 2]. Our replay of the same idea: mean prefill residence 12.9 → 5.7 s (aging 120 s) [tracker row 13]. With #1 and #6: ~2.5-2.6K [I gap §5] | hours (cherry-pick + CPU tests) | low-med: starvation bounded by the age cap | **ROCm/ATOM#4335 open** (12-08, all off by default: `ATOM_SCHED_SHORTEST_FIRST_AGE_S`, `ATOM_SCHED_PARTIAL_RESERVE_TOKENS`); applies cleanly. Same idea as our `cheap_first` (`f0e5e6b73`, also clean); k3-455-dev has `ATOM_PREFILL_ORDER=cached_first` (#4145, open) | **cherry-pick #4335** (fallback: port `cheap_first`) |
| 3 | **Row-tail MoE collectives on aiter's custom reduce-scatter / all-gather instead of NCCL** | K | The 5 serial NCCL RS/AG per MoE layer take **139 ms of a 398-420 ms 8K step (33-35%)**, at ~330 GB/s, nothing overlapped [M profile §1, finding 3]. aiter #8968 measures QR reduce-scatter at TP8, hidden 7168, **1.8-2.3× vs RCCL** (bf16, exact). With the same on the 2 AGs: 139 → ~60-75 ms, **−15 to −19% per step, +18-23% prefill rate** [I] | 1-2 d: ATOM `TpRowShard.scatter/gather` (`atom/distributed/tp_rows.py`, today `use_custom=False`) → aiter custom ops; aiter overlay of the PRs + op microbench | med: aiter JIT on image aiter b1bf2baa; buffer-size limits at 117 MB/collective; INT4 codecs change numerics, so start bf16-exact | **aiter #8968 open** (QR RS, 8 ranks + ragged, gfx950), **aiter #9522 open** (Lamport quick RS + AG: bf16-exact or INT8/6/4; INT4 RS+AG pair 249 vs 790 µs at 16K tokens), aiter #8973 open (QR RS route fold). ATOM: nothing wires them into the K3 row tail (#3587 merged uses NCCL) | **cherry-pick aiter #8968/#9522 + new** ATOM wiring (env-gated) |
| 4 | **K3 mono decode behind the DCP8 Mooncake consumer** (#2980 + connector guard) | K | −2.5 to −4.5 ms/step at ≤12 running (≤64 rows), 0 at 13-16 running (13-22% of samples) [I mono §5]. ITL 10.35 → ~9.3-9.6 ms; **+3-6% out tok/s** while prefill-bound. Upstream TP8/DCP8 agg C=64: +12% (2713 → 3038) [R recipes/Kimi-K3.1.md] | done (branch); GPU validation only | med: #3369-class wedge of the resident grid; first DCP consumer ever served | #2980 **merged** 12-08 (main `a920ea32e`; our backport `910876df8`). The DCP-consumer guard is still refused on main `9a59c3c08` (`_served_connectors`), with **no open PR**. Mono-perf PRs #4365/#4334/#4244/#4181 open, not needed | **port our branch** `infx/k31-tp8dcp8-mono-decode-pd` (7f5d7675e) |
| 5 | **Finishing-step / P/D producer overhead** | S | Steps with a finishing request take 0.59-0.74 s against 0.426 s, **~650 s = 18% of the hour** [M gap §2.2]. Not reproduced without a decode attached: ~10 ms per finishing request standalone [M profile §1.1], so it sits in the producer path (send, fence, state save, schedule while transfers are pending). If fully removed: up to +15-20% prefill capacity [I] | diagnose: 0 extra node-h (inside the next run); fixes 0.5-1 d each | med: root cause unproven | Candidates: <br>• #4258 **open**: dense codec uploads its metadata without draining the forward stream ("a copy thread working on the forward's stream waited for the whole forward step in flight"); clean. <br>• #4289 + #4352 **merged on main**, not in our tree (conflicts); #4379 **open** 12-10 (deferred producer schedules after the forward in flight; V4.1 P/D TTFT p50 −12%). <br>• #3766 open (pre-hashed LMCache saves, GIL after every prefill 82 → 5 ms; MiniMax/dense layouts only). <br>• #4369 open (metrics: `atom:pd_send_phase_seconds`, deferred-free seconds; port needed). <br>• #4346 open (first-write RDMA connect 170-200 ms, once per pair) | **cherry-pick #4258 now**; py-spy + `OFFLOAD_PROFILE` in the next run; then **cherry-pick #4289/#4352/#4379** (port, conflicts) if the dumps point at the schedule/defer path |
| 6 | **State supersede** (free a session's older state image when a deeper one lands) | S | With #1: computed ~6.4K → ~5K per request [I gap §5]. 5,211 of 5,694 state hashes were evicted in the hour [M gap §2.3] | 0.5-1 d (conflict in `block_manager.py`) + CPU tests | low-med | Ours: endpoints patch `94faa536e` (k3pd-0104, `OFFLOAD_STATE_SUPERSEDE`), used on PP8. Upstream: #4372 **open** (`ATOM_SCHED_DROP_SUPERSEDED_CKPT` = the same idea for HBM PAGE checkpoints, plus queue-aware LRU; aimed at lmcache_mp; conflicts). **`ATOM_OFFLOAD_POOL_SCALE` is a PP-stage split and does nothing at TP8: drop it from the list** [R config.py `_pool_scale_mode`] | **port** k3pd-0104 into the TP8 prefill tree; evaluate #4372's `RETAIN_WAITING_PREFIX` later |
| 7 | **Row-shard off** (`ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000`): all-reduce via quick-reduce INT4 + dual-stream shared experts | C | **−5.8% / −5.5% per 8K step** (short / 115K) [M profile §1.3]. Load test 18.9K against 16.4-16.9K tok/s. 4K steps get slower (12.9K vs 13.9K) | minutes | med: INT4 all-reduce on prefill activations, so it needs a real-AL GSM8K gate | main knob, as-is | **as-is**, only after D2 passes; superseded by #3 |
| 8 | **Router gate + latent down-projection on local rows** (prefill) | K | `ReplicatedLinear` bf16 on all 8,192 rows on every rank: 106 + 286 µs/layer = **36 ms/step** [M profile §1]. Compute them on 1/8 of the rows and all-gather the 4,480-wide latent + logits instead of the 7,168-wide normed input: **−6 to −8%** [I profile §4 #2] | 2-3 d | med: bitwise if the sum order is kept | Nothing upstream row-shards them. #3320 merged only into side branch `whx/k31-perf` (one BF16 GEMM for gate + down + shared gate_up: −3 µs/layer, not the replication). #4209 open (k3-455-dev, gfx1250 only). #4261 open: same pattern for Muse Spark ("row-sharded prefill under TP + EP") | **new** |
| 9 | **AttnRes on full rows** → mix on 1/8 of the rows, all-gather after | K | `_attn_res_fused` 26 ms/step (142 µs/layer against 18 µs for the tail's own row-sharded mix): **−4 to −5%** [M/I profile §4 #4] | 1-2 d | low-med | #3587 (merged) row-shards only the tail's mix; nothing else upstream | **new** |
| 10 | **DSA indexer under DCP** | K | Indexer 2.4 → 19 → 62-70 ms/step (short / 115K / 400K) + DCP gather 7.7 → 25 ms: 13-15% + 5% at 400K [M profile §1]. **−3% at 128K, −10% at 400K**; about −4% hour-average (context term 7% of the hour [M gap §2.2]) | cherry-picks: hours; dense HIP on the DCP path: 2-4 d | low (cherry-picks), med (port) | **#4061 open**: DCP sparse-prefill owned-slot filter reads a top-k row as one tile (339 + 176 µs per call at 16K before); includes #4323's `upload_numpy` fix (relevant to the 42.5K pinned-staging warnings [M gap §2.2]); clean. **#4324 open**: sampled stable top-k for bands of ≥320 rows × ≥64K columns, 0.52-0.84× time; under DCP8 a rank's columns reach 64K only past ~512K context; clean. #4373 (ours, open): DCP=1 only. #4375 open: FP4 plane memory, not needed (fp8 index cache). #4384 open: DSv4.1 gfx942 shards the prefill indexer rows across TP4, a pattern for the replicated `wq_b`/logits | **cherry-pick #4061 (+#4324)**; **port** our dense HIP scorer (`infx/k31-dspark-ep-prefill-dsa`) to the DCP path = **new** |
| 11 | **Decode P/D-path overhead + small decode cherry-picks** | K/S | Standalone TP8/DCP8 decode is **2.7-7.6 ms/step faster** than the P/D decode at equal batch, with mono off in both [M profile §3.1]: unexplained. **#4226**: forward results and KV answers leave from the worker's main thread (gpt-oss P99 ITL 5.06 → 3.49 ms). #3622: −0.6 ms/step (24 metadata rebuilds → template patches) [R profile §3.3 #4]. #3628: ~−0.5 ms, only on steps mono declines (>64 rows) | hours | low-med (#4226 touches 32 files) | **#4226, #3622, #3628 merged on main**, not in our tree; all three stack cleanly on the mono tree | **cherry-pick** onto the decode tree |
| 12 | **Hide the shared-expert RS in the row tail** (shared experts + RS on the alt stream, overlapped with router → down → fp4 MoE) | K | **−8 to −10%** per step alone [I profile §4 #1a]; smaller once #3 lands | 1-2 d | med | no upstream for the K3 row tail (the dual-stream path exists only for the non-row-tail path); #2737 open (DCP cached-prefix KV all-gather prefetch on a high-priority stream, a different collective) | **new**, after #3 |
| 13 | **First-use JIT warm-up** for `top_k_per_row_decode` and new indexer buckets | S | Host stalls of 0.47 s at 24K and **3.0 s at 401K** context on the first step of a new bucket, plus +0.46 s on the other ranks [M profile §1, finding 5]. About 1% of the hour, but TTFT spikes on the first long requests | 1 h (driver step: one ≥600K prompt after the Phase B start) | low | none. aiter #9354 open (AOT warm-up) covers MoE shapes only; ATOM #4389 open (top-k row bound) only changes kernel choice | **new** (driver only) |
| 14 | **EP8 MoE on the prefill** (`--enable-expert-parallel` under TP attention: 112 experts/rank, tokens replicated, all-reduce) | C+tables | Unknown. It drops the row tail (all-reduce instead) and runs per-expert GEMMs at inter 3072. Likely similar to #7 (−5%) ± the MoE GEMM change (MoE fp4 is 52 ms/step) [I] | 0.5 d test + 1 d a4w4 E=112 tuning | high: untested on K3.1 (upstream recipe: "expert parallelism ... untested") | aiter main has **no a4w4 E=112 rows** (`kimik3_a4w4_tuned_fmoe.csv`: E=896/i384 and E=56/i3072 only; a8w4 has E=112) [R]. MegaMoE under TP attention is refused on main ("needs distinct rows … --enable-dp-attention") [R config.py]. aiter #9437 open (MegaMoEV2 EP8 tuning, K2.6/V4-Pro a8w4) | **as-is** test (D6), then tune |
| 15 | **SP / ShardQ prefill + MegaMoE EP8 on distinct rows** (vLLM's prefill design: `VLLM_K3_SP_PREFILL=1`, 99.2% of tokens on ShardQ, "AITER MegaMoE: EP8, 112 experts/rank") | K | vLLM's busy prefill rate is ≥25K tok/s against our 14.5K [I gap §2.5]. It removes the replicated work and most collectives at once | weeks | high | ATOM: SP prefill exists **only for MiniMax-M3** (#3511 merged, `models/minimax_m3/sp_prefill.py`), with SP-prefill MegaMoE `ag_rs` (#3512 merged; #4337/#4338 open). Nothing for K3 (no `sequence_parallel` in `models/kimi_k3`). aiter MegaMoeTP PRs (#9512, #9479, #9237) are M3-shaped | **new** (long-term; #3/#8/#9/#12 are its cheap subset) |
| 16 | Periodic state checkpoint at a shared system-prompt boundary (`--state-checkpoint-interval-tokens` > 0) | C | First turns computed 11.9M of 16.7M input; 687 had zero hit [M gap §2.3]. Up to ~−5M tokens/h [I] | minutes + 1 A/B | med: costs checkpoint slots and HBM | flag on main, as-is; #4372 `ATOM_SCHED_ANCHOR_TIER_CHUNK` (open) is related | **as-is**, A/B later |
| 17 | Decode-side save (vLLM `save_decode_cache`) | S | Previous-turn outputs 4.9M tokens (~9% of computed) [M gap §2.3] | 3-6 d+ | high | none for an ATOM P/D consumer (`multi` refuses consumer + offload [R]). UMBP: #4145 open (k3-455-dev, prefill only), #3620 open. Mooncake Store K3 tier: #3470 open; Store refuses DCP > 1 | **new**, defer |
| 18 | FP8 router/latent projections on the decode | C | Replicated bf16 router + latent down/up = **5.65 ms/step at B=16**, read at 1.4-3 TB/s [M profile §3.2]. FP8 halves the bytes: ~−2.5 ms at B=16 [I] | minutes + gate | med-high: the upstream recipe keeps them BF16. Mono K2 bakes the latent weights; #2980 covers in_proj/f_b/o_proj/shared, not latent, so FP8 latent may refuse mono at bind [I] | as-is (drop `*block_sparse_moe.routed_expert_*` from `exclude_layer`) | **as-is**, only for >64-row steps if mono stays; low priority |
| 19 | TP8/DCP8 GEMM tables (`src/gemm-k31-tp8dcp8-{prefill,decode}`) | C | Prefill 0.35 ms/step (0.1%); decode 0.04-0.22 ms/step [M profile §2.3] | ready | low | rows are ours; upstream table PR later (`upstream/aiter-k31-tuned-gemm` family) | **as-is** (`TP8_GEMM=1`) |
| 20 | "LMCache full, no eviction" | — | **Re-checked: not a defect.** In `20261210T0146Z` LMCache "Stored" lines continue after 03:01:56 (8,776 in 03:00-03:10, 6,144 in 03:10-03:16, against ~9K per 10 min before) and retrievals continue. The PP8 C=128 run logged 458K identical "no memory is available" warnings at 94-95% tier hits [M grep]. It is LMCache's allocator warning ahead of LRU eviction | — | — | #3766 open (lazy save policy: store only what HBM evicts; dense/M3 layouts) | none; keep 72 GB |
| 21 | Decode `--max-num-seqs 24` | C | absorbs bursts (16 reached in 13-22% of samples [M gap §1]); report apart from the parity run | minutes | low; with mono (64 rows = 12 requests) wider steps leave mono | as-is | variant run only |
| 22 | 16K prefill chunks | C | **±0** on long prompts (P3) [M profile §1.3] | — | — | — | drop |

## 2. Groups

### (A) Config only, for the next 3-node run

- #1: `OFFLOAD_STATE_CPU_SIZE=48`, `LMCACHE_MAX_LOCAL_CPU_SIZE=72`.
- #19: `TP8_GEMM=1` (TP8 GEMM tables).
- Keep GTT, `HSA_USERPTR_FOR_PAGED_MEM=0`, `HSA_SVM_FOR_PAGED_MEM=0`, the GEM pool and GMU 0.95/0.90, as in
  `nightly-tp8dcp8-1p2d-gtttier-c64.yaml`.
- Diagnostics for #5 (no code):
  - `OFFLOAD_PROFILE=1` (already set);
  - a `py-spy dump --native` of the prefill engine core and rank-0 worker every 10 min from the snapshot loop.
- Gated on validation (D2): #7 row-shard off. Only if its real-AL GSM8K ≥ 0.98 on the solo server.
- Later A/Bs, not in the next run: #16 checkpoint interval, #21 decode 24 seqs.

### (B) Ports and cherry-picks (hours), to make before the run

Two new branches are cut from the trees the last run used, each with its own worktree.

**Prefill: branch `infx/k31-tp8dcp8-prefill-r2` off `2316b3a7a`, worktree `src/atom-k31-tp8-prefill-r2`.**
- #4335 `ce7170c0f`: shortest-first + partial reserve (#2).
- #4258 `2cf25b8ee`, `98193a0fa`: dense codec upload without a drain (#5).
- #4061: the range `47da54aeb..c2eda5cf0`, 22 commits, as one squash with a `cherry picked from` trailer per PR. DCP filter +
  `upload_numpy` (#10).
- #4324 `66fbd2217..9dd784e4c`: optional (#10).
- Ours `737f9282b`: `ATOM_OFFLOAD_STREAM_PRIORITY=high`. Code applies clean; resolve the docs row by hand.
- Ours `4341db7db`: offload GPU-event timing. Port: README/docs/staging conflicts.
- Endpoints `94faa536e`: `OFFLOAD_STATE_SUPERSEDE` (#6). 0.5-1 d, `block_manager.py` conflict. Stage it last, so R2 can
  run without it.
- Run each PR's own CPU tests plus ours on a node (D0).

**Decode: branch `infx/k31-tp8dcp8-decode-r2` off `7f5d7675e` (mono), worktree `src/atom-k31-tp8-decode-r2`.**
- #3622 `82bfd21cc`, #3628 `f689ad198`, #4226 `533f817ed` (#11). Verbatim cherry-picks, clean.

**Later B items (after R2 diagnostics):**
- #4289 `2a226653e` + #4352 `03a8c50c7` + #4379 (`377ef4a27`, `cebbd3bb5`) onto the prefill tree, with conflicts (#5).
  Flags `ATOM_PD_PRODUCER_DEFER_OUTPUT=1` and `ATOM_PD_DEFER_SYNC_SCHEDULE=1`.
- #4369 metrics port (`atom:pd_send_phase_seconds`).

**aiter overlay `src/aiter-qr-rs-ag`** (new dir, for #3, if D1 is scheduled):
- #8968 and #9522 files over image aiter b1bf2baa, with a `mounts.env` in the `src/aiter-*` style.
- Op microbench only; no ATOM wiring yet.

### (C) New code (days)

| item | where | days | gate |
|---|---|---|---|
| #3 ATOM wiring: `TpRowShard.scatter/gather` → aiter QR RS / Lamport AG, env-gated (`ATOM_K3_ROW_TAIL_CUSTOM_COMM`, default off), bf16-exact first | `atom/distributed/tp_rows.py`, envs, tests | 1-2 | D1 microbench ≥ 1.8× on 8192×7168 bf16, then GSM8K |
| #8 router + latent down on local rows; AG of [latent ‖ logits] | `models/kimi_k3/model.py` row tail | 2-3 | bitwise vs current on a 1-node trace; GSM8K |
| #9 AttnRes mix on 1/8 of the rows | same | 1-2 | same |
| #12 shared-expert branch + RS on the alt stream in the row tail | same | 1-2 | after #3 |
| #10 dense HIP indexer scoring + local top-k on the DCP path | port of `infx/k31-dspark-ep-prefill-dsa` (#4373 on main) | 2-4 | recall ≥ 0.99999 as on PP8; 400K step time |
| #13 long-prompt warm-up step after the Phase B start | driver only (new `driver/prewarm_long.py`, called from `arm.sh` when `PREFILL_PREWARM_CTX` is set) | 0.1 | log shows no `top_k_per_row` build in the measured hour |
| #15 K3 SP/ShardQ prefill + MegaMoE on distinct rows | ATOM `models/kimi_k3` + aiter MegaMoeTP K3 shapes | weeks | — |
| #17 decode-side save | ATOM P/D consumer + shared store | 3-6+ | — |

Order of the kernel work: #3, then #8 + #9 (same code region, one branch, separate commits), then #12, then #10.
- Upper bound, stacked [I]: 139 + 36 + 26 ms ≈ 200 of ~400 ms is in scope. Realistically −30 to −40% per step, i.e. 14.5K →
  ~21-24K tok/s.
- That is close to vLLM's ≥25K without SP prefill (#15).

### (D) Needs-GPU validation (node time)

No node is free now. Node 117 is held until ~05:56 UTC by the profiling session and is not planned here.

| # | what | nodes × time | inputs | pass criterion |
|---|---|---|---|---|
| D0 | CPU unit tests in the nightly1204 image: both r2 trees, the PRs' tests (`tests/test_scheduler_waiting_order.py`, `test_prefill_delayer.py`, `test_dense_bulk_block_ids.py`, #4061's DCP filter tests, #3622/#3628/#4226 tests) + mono tests (mono §7 step 0) | 1 × 0.3 h | r2 worktrees | all pass or only pre-existing failures |
| D1 | aiter QR RS / Lamport AG op microbench vs NCCL at 8192 × 7168 bf16 (and 4096, 16384 rows), TP8 | 1 × 1.25 h | `src/aiter-qr-rs-ag` | ≥ 1.8× RS and AG, allclose (bf16 exact) |
| D2 | solo prefill (profile's `solo-graphs` server) with row-shard off: real-AL GSM8K 400 + one 136K trace | 1 × 1.0 h | `ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000` | GSM8K ≥ 0.98 (baseline 0.9925), −5% step reproduced |
| D3 | mono solo decode with the consumer built (mono §7 step 1) on `src/atom-k31-tp8-decode-r2`: GSM8K + B = 4/8/12 step A/B | 1 × 1.5 h | `-r2` override's decode env | wrapper installed, no `mono decode off`, GSM8K ≥ 0.95, −2.5 ms/step or better at B ≤ 12, no hang |
| D4 | **R2, the 3-node run** (section 3): gate (real AL) + 1 h AgentX C=64 | 3 × 2.2 h | section 3 | GSM8K ≥ 0.95, no hang, numbers vs `20261210T0146Z` and vLLM |
| D5 | #3 wired (C) on solo prefill: 136K/400K traces + GSM8K | 1 × 1.0 h | C item #3 | collectives ≤ 75 ms/step; GSM8K ≥ 0.98 |
| D6 | EP8 prefill test (profile P4): `--enable-expert-parallel` + GSM8K 100, then a4w4 E=112 tune | 1 × 1.5 h (+ 1 d tuning) | — | runs; MoE share vs TP8 |
| D7 | #8 + #9 (+ #12) on solo prefill: traces + GSM8K | 1 × 1.0 h | C items | bitwise or GSM8K ≥ 0.98; −10% step or better |
| D8 | #10 DCP dense indexer: 400K/600K steps + recall check | 1 × 1.0 h | C item | −8% at 400K; recall as on PP8 |

**Schedule on the first 3-node allocation** (12-13 node-hours in total):
- 0:00-0:20: D0 on node A. At the same time, D2 runs on node B and D3 on node C.
- 0:20-1:35: D1 on node A.
- At ~1:30 (D3 done; D2 done at 1:00): R2 (D4) on all three, for ~2.2 h. Include #7 only if D2 passed, mono only if D3
  passed.

With one node only: D0 → D3 → D2 → D1, about 4 h, then R2 when three nodes exist.

## 3. Next 3-node run (R2): exact configuration

Base: the same layout and launcher as `20261210T0146Z` (`driver/launch_tp8dcp8.sh`, image `nightly1204`, recipe
`override_1p3d_tp8_c48` with `decode.nodes: 2`, C=64, 3,600 s, synthetic AL 3.363, Phase A real-AL GSM8K gate).

Everything below is a **new file or a new branch/worktree**; the existing override, trees and runs are left unchanged.

1. **New override `overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml`:**

```yaml
# R2: 1P TP8/DCP8 + 2D TP8/DCP8 (vLLM layout), C=64. notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md section 3.
# Prefill tree src/atom-k31-tp8-prefill-r2 (2316b3a7a + #4335 + #4258 + #4061 [+ #4324] + stream priority [+ supersede]);
# decode tree src/atom-k31-tp8-decode-r2 (mono 7f5d7675e + #3622 + #3628 + #4226).
name_suffix: -nightly-tp8dcp8-1p2d-c64-r2
conc: 64
duration: 3600
roles:
  prefill:
    env:
      ATOM_PD_PREBUILD_RAILS: null
      ATOM_OFFLOAD_POOL_SCALE: null          # PP-stage split, no effect at TP8
      OFFLOAD_SKIP_DRAFT_PAGES: null
      ATOM_K3_STATE_SEGMENTS: null
      LMCACHE_NUMA_MODE: null
      HSA_USERPTR_FOR_PAGED_MEM: "0"         # GTT host tier (held the full hour in 0146Z)
      HSA_SVM_FOR_PAGED_MEM: "0"
      LMCACHE_MAX_LOCAL_CPU_SIZE: "72"       # was 96; 8 x (72 + 48) = 960 GB on NUMA 0
      OFFLOAD_STATE_CPU_SIZE: "48"           # was 16 (499 entries ~ 300 s); 48 -> ~1.5K entries
      OFFLOAD_STATE_SUPERSEDE: null          # "1" only if the supersede port is in the prefill tree
      ATOM_SCHED_SHORTEST_FIRST_AGE_S: "120" # ROCm/ATOM#4335
      ATOM_SCHED_PARTIAL_RESERVE_TOKENS: "4096"
      ATOM_OFFLOAD_STREAM_PRIORITY: high
      # ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD: "1000000"   # only if D2 passed (row-shard off, INT4 quick-reduce)
    args:
      gpu-memory-utilization: 0.95
  decode:
    nodes: 2
    env:
      ATOM_KV_HOST_TIER_BLOCKS: null
      ATOM_K3_MONO_DCP_PD_DECODE: "1"        # only if D3 passed; else null and DECODE_ATOM_SRC unset
    args:
      gpu-memory-utilization: 0.90
```

A sibling `…-c64-r2-norowshard.yaml`, identical except the commented line enabled, can be prepared at the same time. Use
it if D2 passes.

2. **New branches and worktrees** (section 2 B):
   - `infx/k31-tp8dcp8-prefill-r2` → `src/atom-k31-tp8-prefill-r2`;
   - `infx/k31-tp8dcp8-decode-r2` → `src/atom-k31-tp8-decode-r2`.

   Push both to the rbrugaro-amd/ATOM fork only.
3. **Driver hook (small, default off):** `PREFILL_ATOM_SRC`, which mirrors the existing `DECODE_ATOM_SRC`.
   - `launch.sh` writes `$RUN_DIR/PREFILL_ATOM_SRC` and records it in `SOURCES` / `IMAGE_LABEL`;
   - `serve.sh` mounts it on prefill nodes instead of `ATOM_SRC_NIGHTLY`.

   Without it the prefill would keep `src/atom-k31-ring-pd`. Optional: `driver/prewarm_long.py` (#13).
4. **Launch** (when three nodes exist):

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
TP8_GEMM=1 MONO=1 \
DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r2 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-prefill-r2 \
OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml RUN_LABEL=k31-tp8dcp8-c64-r2 \
PREFILL="<p>:<ip>" DECODE="<dA>:<ip> <dB>:<ip>" \
setsid nohup bash driver/launch_tp8dcp8.sh > /tmp/k31-tp8-r2.log 2>&1 &
```

   `MONO=1` sets `DECODE_ATOM_SRC` only if unset, so the explicit r2 path wins. `OVERRIDE` is given explicitly.
5. **Checks during the run:**
   - The prefill log shows `ATOM_SCHED_SHORTEST_FIRST_AGE_S` in effect (the PR logs nothing). Verify it from the queue: the
     prefill0 queue p50 should fall well below the last run's 9.6 s in Prometheus.
   - `max_state_entries≈1499` in "kimi_k3 offload: state tier up".
   - Both decodes log `Kimi-K3 mono decode wrapper installed (TP8)` and no `mono decode off`.
   - `docker inspect` shows the `kimik31tp8` GEMM mounts.
   - `[PD-LANDING]` never appears on a decode.
   - py-spy dumps are present for #5.
6. **Stop criteria:** as the mono note says, plus a prefill queue that keeps growing past 100 waiting for 10 min. If the
   gate fails, fall back to `MONO=0` / the plain override.

**Expected R2 result [I]** (gap §5 model, ρ-limited prefill):

| R2 contents | out tok/s | TTFT mean |
|---|---|---|
| #1 + #2 | ~2.2-2.4K | ~5-8 s |
| + supersede (#6) | ~2.5-2.6K | — |
| + mono and decode picks (#4, #11) | +3-6% | — |

- Stated range: **2.3-2.7K against vLLM's 2,740.**
- Parity or better needs the prefill kernel items #3, #8 and #9 (group C) plus #5's fix. The prefill stays at ρ≈1 until it
  reaches ~20K+ tok/s.

## 4. What changed against the input notes

- **New top kernel lever: #3.** The row-tail collectives can use aiter's QR reduce-scatter (#8968) and Lamport AG/RS
  (#9522), both open and measured faster than RCCL at TP8. ATOM's `TpRowShard` passes `use_custom=False` today.
- **`ATOM_OFFLOAD_POOL_SCALE` is PP-only.** The gap note listed it as a TP8 port; it is not.
- **"LMCache full, no eviction" is not supported by the logs.** Stores and retrievals continue after the first warning.
- **Producer-path candidates for the 18% finishing-step overhead** are upstream now: #4258 (open, clean), #4289/#4352 (main)
  and #4379 (open, 12-10).
- **Cheap decode picks are merged on main and stack cleanly on the mono tree:** #3622, #3628 and #4226.
- **EP8 prefill has no a4w4 E=112 aiter rows,** and MegaMoE is refused at TP attention on main. vLLM's EP8 prefill depends
  on its SP/ShardQ rows, which ATOM has for MiniMax-M3 only (#3511/#3512).
- **No upstream PR lifts the mono DCP-consumer guard.** Our branch remains the only path.

## Status (2026-12-10, group B done at the desk; D0 unit tests PASS on all three trees, 06:56 UTC)

Everything below is new (branches, worktrees, dirs, files). `src/atom-k31-ring-pd`, `src/atom-k31-ring-pd-mono`, the
existing overrides/overlays and the PP8/ADP16 setup are untouched; the driver changes are opt-in and default to the
previous behaviour. Python was checked with black/ruff and `py_compile` at the desk; D0 (below) then ran the unit tests.

### ATOM prefill: `infx/k31-tp8dcp8-prefill-r2` @`b5c3ab699` (off `2316b3a7a`), worktree `src/atom-k31-tp8-prefill-r2`

Pushed to rbrugaro-amd/ATOM (new branch). Branch-side worktree: `scratch/atom-k31-tp8-prefill-r2`.

| commit | what | how |
|---|---|---|
| `d0b4c695e` | #4335 shortest-first admission + partial-prefill reserve + busy decode interval (whx-sjtu) | cherry-pick, clean |
| `0a80970fb`, `bc3618275` | #4258 dense codec uploads without draining the forward stream (Yi) | cherry-picks, clean |
| `34c55ccfd` | #4061 DCP sparse-prefill owned-slot filter, one tile a top-k row (whx-sjtu) | squash of `git diff 47da54aeb c2eda5cf0` (20 commits + 2 main merges), author kept, one `cherry picked from` per commit; clean |
| `f14725a7c` | #4323 skip dense cached-prefix metadata on sparse-only prefill; pinned uploads filled with numpy (whx-sjtu) | cherry-pick, clean. **Plan correction:** #4061's net diff no longer carries this fix (split out in its `6c8f27ffc`), so it is picked separately |
| `81d09b43c` | ours `737f9282b`: `ATOM_OFFLOAD_STREAM_PRIORITY=high` | 3-way cherry-pick, docs row merged by itself. Adapted: this tree had no `envs._choice_env` (the source branch got it from the endpoints PP patch); the 7-line helper is added |
| `d229aad87` | ours `4341db7db`: `OFFLOAD_PROFILE` GPU-event transfer timing | conflict in `atom/kv_transfer/offload/README.md` env table only: kept this tree's `ATOM_STORE_ASYNC_RENEW` row, took the commit's `OFFLOAD_PROFILE` row; code/docs/tests hunks identical to the original |
| `eb7eb8507` | endpoints `94faa536e` (k3pd-0104): `OFFLOAD_STATE_SUPERSEDE` port, default off | conflict in `block_manager._bind_existing_slot` (this tree's `begin_restore(hit_hash, seq)` vs `seq.state_slot` there): kept this tree's call, added the patch's `_note_state_resumed`. Other hunks 3-way merged; their symbols exist here with the same signatures |
| `00a3fffa9` | black blank line in the ported connector | style |
| `bd29cbb47` | `OFFLOAD_STATE_SUPERSEDE` registered in `envs.py` + `docs/environment_variables.md`; `tests/test_state_offload_supersede.py` (CPU: off, next turn releases previous, tier-load edge, shared prefix/grid/busy kept, withdraw on re-store, mode 1 vs 2, out-of-order stores, re-admission, no carrier, stats) | new |
| `925494ccf` | black/ruff on the two ported offload test files (B018, RUF012) | style |
| `0805049d2` | D0 fix: both `_TierIndex` doubles in `test_state_checkpoint.py` get no-op `note_resumed` / `note_filed` / `forget_request` | test only |
| `5b837d79c` | D0 fix: `_touch_worker` double sets `_release_verdicts` / `_warned_release_failure` | test only |
| `b5c3ab699` | D0 fix: `_k3_scheduler` double sets the two release counters; the quorum test expects `state_releases_freed/missed: 0` | test only |

Not taken: **#4324** (sampled stable top-k). It applies cleanly, but under DCP8 a rank's band reaches its ≥64K-column
gate only past ~512K context, so it would rarely fire in the AgentX hour and adds a second top-k path to validate.
Row-tail collectives: `infx/k31-tp8dcp8-rowtail-comm-v3` @`cf934a683` = its two commits (`c24ffd8ca` RS/AG on aiter
collectives, `cf934a683` shared-expert overlap) rebased onto `b5c3ab699`; serving tree `src/atom-k31-tp8-rowtail-comm`
(detached at `cf934a683`), branch-side `scratch/atom-k31-tp8-rowtail-comm`. The old remote branches
`infx/k31-tp8dcp8-rowtail-comm` (@`8351c3823`, on `925494ccf`) and `-v2` (@`7d66f1aaf`, on `5b837d79c`) are left as they
were (no force-push); v3 differs from them only by the D0 test commits below it.

### ATOM decode: `infx/k31-tp8dcp8-decode-r2` @`b428fdc90` (off mono `7f5d7675e`), worktree `src/atom-k31-tp8-decode-r2`

Pushed to rbrugaro-amd/ATOM. Verbatim `cherry-pick -x`, all clean, authors kept: `25d6e90c0` #3622 (DCP decode plan
reuse), `b15bfe629` #3628 (fused ReplaySSM decode/verify), `5957e7a3e` #4226 (outputs from the worker main thread; the
removed `async_proc` socket helpers have no other caller in this tree). Branch-side worktree `scratch/atom-k31-tp8-decode-r2`.
D0 fix `b428fdc90` (test only): the `native` fixture of `tests/test_mla_decode_min_heads.py` pins
`attention_mla.kernel_arch` to False.

### D0 unit tests (2026-12-10)

- First run `runs/20261210T0620Z_d0-unit-tests`: FAIL, 16 new prefill failures, 1 new decode failure.
- Prefill, bisected (`scratch/d0fix/bisect-0640`, CPU only): all 16 appear at `eb7eb8507` (supersede port), none before.
  Not a bug in the port's runtime code: it added calls/fields that the tests' `__new__`-built doubles lacked
  (`_TierIndex` without `note_resumed`/`note_filed`/`forget_request`: 11 `TestPagedCopyCheckpoint`; `_touch_worker`
  without `_release_verdicts`: 5 `TestConnectorTouches`; then, unmasked, `_k3_scheduler` without the release counters
  plus a whole-dict stats expectation: 1). The endpoints source `94faa536e` has the same doubles (it touched no tests),
  so it fails the same way on its own branch. Fixed by `0805049d2`, `5b837d79c`, `b5c3ab699`.
- Decode: `test_layer_checks_its_template_geometry_on_first_use` is new with #3622 (`25d6e90c0`); every other test in the
  file already failed on the base (all 26 base failures are this file). Cause: the fixture sets `torch.cuda.current_device`
  to "cpu", and since #3354 `MLAAttention.__init__` calls `kernel_arch()`, which with a GPU visible does
  `get_device_properties("cpu")` and raises. CPU-only all 36 pass at every commit. Upstream main has the same test and
  fixture, so it fails the same way there on a GPU host. Fixed by `b428fdc90`.
- Re-run on the fixed heads: `runs/20261210T0650Z_d0-unit-tests` d0-prefill PASS (1759 passed, 0 failed), d0-decode PASS
  (1926 passed, 8 skipped, 0 failed; the base still has its 26). Row-tail tree (same prefill list, incl.
  `tests/distributed/test_tp_row_comm.py` and `tests/models/test_kimi_k3_row_tail.py`, vs the prefill base):
  `runs/20261210T0654Z_d0-unit-tests-rowtail` d0-rowtail PASS (1801 passed, 0 failed); script
  `scratch/d0fix/d0_rowtail.sh` (d0 with the r2 tree swapped for `src/atom-k31-tp8-rowtail-comm`).

### aiter overlays (image aiter `b1bf2baa8`, from the profile note and `spur.env`'s nightly1204 image)

- Branch **rbrugaro-amd/aiter `infx/aiter-qr-rs-ag-b1bf2baa`** = `b1bf2baa8` + `5dcad4e2`, `b72405c8` (#8968, pei.zhang,
  cherry-picks) + `39f2e1a6` (#9522 squashed, Ville Pietilä, net diff over its base `eff01283`). Built in a /tmp clone,
  because `aiter/` still cannot fetch ("pack has 13 unresolved deltas").
- Both PRs apply cleanly to `b1bf2baa8`; #9522's imports resolve in the result. Main's #9196/#9260 also touch five of #9522's
  files and are not included (no overlap with the PR's hunks).
- **`src/aiter-qr-rs-ag`** (24 mounted files, 7 new) and **`src/aiter-qr-rs`** (#8968 alone, 2 files): `BASE_MD5`,
  `mounts.env` (`AITER_EXTRA_MOUNTS`), `SOURCE`, `SOURCE_COMMIT`, `patches/`. Built by the new `driver/make_aiter_overlay.sh`
  (the aiter twin of `make_overlay.sh`). Verify on a node:
  `bash driver/check_overlay_base.sh infx-k31-atom-nightly:20261204 src/aiter-qr-rs-ag src/aiter-qr-rs`.
- **Corrections to item #3:**
  - #8968's `qr_reduce_scatter` is the QuickReduce **INT4** codec. Its test allows a 0.3 relative L2 block error,
    measured at ≤0.17. It is not bf16-exact; the bf16-exact candidate is #9522's `FlyQuickRsAg` level FP.
  - #8968 changes `csrc/kernels/quick_reduce_scatter.cu`, so `module_quick_reduce_scatter` must be rebuilt. D1 deletes
    the image's `.so` in its container, then keeps the rebuilt one in its run dir.
  - #9522 also changes the stock quick all-reduce (communicator, policy, ladders, kernels). Mount `-qr-rs-ag` on a server
    only together with the ATOM wiring.

### Driver (opt-in; unset = previous behaviour)

- `serve.sh`, nightly1204:
  - run-dir file `PREFILL_ATOM_SRC`, the mirror of `DECODE_ATOM_SRC`, used on prefill nodes;
  - run-dir file `NIGHTLY_AITER` (lines `<prefill|decode|all> <dir>`), which mounts each dir's `AITER_EXTRA_MOUNTS`.
- `launch.sh`: env `PREFILL_ATOM_SRC` (file, `SOURCES`, `IMAGE_LABEL |prefill-atom@sha`) and env `NIGHTLY_AITER`
  (comma-separated, recorded in `SOURCES`).
- `launch_tp8dcp8.sh`:
  - `R2=1` sets `PREFILL_ATOM_SRC=src/atom-k31-tp8-prefill-r2`, `DECODE_ATOM_SRC=src/atom-k31-tp8-decode-r2`,
    `OVERRIDE=overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml` and `TP8_GEMM=1`. Explicit values win; it runs before `MONO`;
  - `ROWTAIL_AITER=1|<dir>` sets `NIGHTLY_AITER="prefill src/aiter-qr-rs-ag"` (or `<dir>`).
- Dry-rendered to /tmp (placeholder IPs, queue replaced by a file):
  - prefill0 mounts `src/atom-k31-tp8-prefill-r2/atom` plus the TP8 prefill GEMM rows (plus the 24 aiter files with
    `ROWTAIL_AITER=1`);
  - decodes mount `src/atom-k31-tp8-decode-r2/atom` plus the decode rows;
  - prefill env: state 48, LMCache 72, `ATOM_SCHED_*` 120/4096, stream priority high, supersede unset;
  - decode env: mono flag 1;
  - default and `MONO=1` alone resolve as before.

### Overrides

- `overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml`: section 3 verbatim, plus header lines.
- Siblings:
  - `-r2-norowshard.yaml`: `ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000`, only if D2 passes;
  - `-r2-supersede.yaml`: `OFFLOAD_STATE_SUPERSEDE=1`, after D0.

### Validation scripts: `notes/tp8dcp8/validate/` (usage and pass criteria in each header)

| item | script | where |
|---|---|---|
| D0 | `d0_unit_tests.sh`: pytest in the image on both r2 trees and on their base trees (new vs pre-existing failures) | `runner/q <role> d0-unit < notes/tp8dcp8/validate/d0_unit_tests.sh` |
| D1 | `d1_collectives.sh`: overlay base check, #8968 test at 8 ranks, #9522 bench rs/ag/rs_ag FP/INT8/INT4/RAW at 4K/8K/16K × 7168 and 8K × 4480, `test_flydsl_quick_rs_ag.py` | `runner/q <role> d1-coll < .../d1_collectives.sh` |
| D2 | `d2_rowshard_off.sh` (→ `solo_prefill.sh` + `solo_prefill_plan.py`: the profile's solo-graphs server, r2 tree, real-AL GSM8K, warm + 136K trace) | login node: `RUNNER=<role> IP=<ip> bash .../d2_rowshard_off.sh` |
| D3 | `d3_mono_solo_decode.sh` (`ARM=mono`, then `ARM=off`): dp-solo decode with consumer, GSM8K, mono log checks, decode B=4/8/12 | login node |
| D4 | `d4_r2_launch.sh` (`VARIANT=norowshard|supersede`, `MONO_OFF=1`) | login node, 3 nodes |
| D5 / D7 / D8 | `d5_rowtail_comm.sh`, `d7_rowtail_local.sh`, `d8_dcp_dense_indexer.sh`: solo prefill A/Bs; they need `TREE=` of the group C branches, which do not exist yet | login node |
| D6 | `d6_ep8_prefill.sh`: `--enable-expert-parallel`, GSM8K 100, 136K trace | login node |

Each writes a `VERDICT` line in its run dir.

### Next 3-node run (R2, D4), when three nodes exist and after D0 (and D3 for mono, D2 for row-shard off)

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
R2=1 PREFILL="<p>:<ip>" DECODE="<dA>:<ipA> <dB>:<ipB>" RUN_LABEL=k31-tp8dcp8-c64-r2 \
  setsid nohup bash driver/launch_tp8dcp8.sh > /tmp/k31-tp8-r2.log 2>&1 &
# same as: PREFILL=... DECODE=... setsid nohup bash notes/tp8dcp8/validate/d4_r2_launch.sh > /tmp/k31-tp8-r2.log 2>&1 &
```

Variants:
- D2 passed: `OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r2-norowshard.yaml`, or `VARIANT=norowshard` with d4.
- D3 failed: `MONO_OFF=1` with d4.

Checks are as in section 3. In addition, `SOURCES` must list `prefill atom b5c3ab699…` (or `cf934a683…` with the row-tail tree) and `decode atom b428fdc90…`.

### Not done

- D0 passed (above); D1-D8 as their run dirs show (this section does not track them).
- Group C code: #3 wiring, #8/#9/#12, #10, #13 prewarm.
- The "later B" ports: #4289/#4352/#4379, #4369.
- #4324: skipped (see above).

## Summary at end of allocation (2026-12-10 ~05:45 UTC; all nodes expired or preempted)
Done on GPU this night: TP8/DCP8 C=64 run (1,695 tok/s vs vLLM 2,740), prefill + decode profile and TP8 GEMM tables
(notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md), log gap analysis (TP8_DCP8_GAP_ANALYSIS_2026-12-10.md),
mono decode behind the DCP8 Mooncake consumer validated on one node (181 unit tests, GSM8K 0.990;
TP8_DCP8_MONO_DECODE_2026-12-10.md §8).
Ready, desk-built, not yet GPU-run:
- prefill r2 `infx/k31-tp8dcp8-prefill-r2` @925494ccf (#4335 shortest-first, #4258, #4061, #4323, offload stream
  priority + timing, state supersede port) — src/atom-k31-tp8-prefill-r2;
- decode r2 `infx/k31-tp8dcp8-decode-r2` @5957e7a3e (mono-under-DCP + #2980, #3622, #3628, #4226) — src/atom-k31-tp8-decode-r2;
- MoE row-tail collectives `infx/k31-tp8dcp8-rowtail-comm` @8351c3823 on top of prefill r2 (ATOM_K3_ROW_TAIL_COMM=
  nccl|ca|qr|fly, ATOM_K3_ROW_TAIL_FLY_LEVEL, ATOM_K3_ROW_TAIL_SHARED_OVERLAP) — src/atom-k31-tp8-rowtail-comm;
  notes/TP8_DCP8_MOE_ROWTAIL_COLLECTIVES_2026-12-10.md. Correction: exact bf16 RS/AG is ~RCCL speed at TP8; the gain
  needs the shared-expert overlap (-8..-15%) and/or quantized RS levels (-13..-17%, GSM8K-gated).
- aiter overlays src/aiter-qr-rs-ag (#8968 + #9522) and src/aiter-qr-rs (#8968, INT4 codec), branch
  infx/aiter-qr-rs-ag-b1bf2baa on the aiter fork; TP8 GEMM tables src/gemm-k31-tp8dcp8-{prefill,decode} (TP8_GEMM=1).
- driver options (all opt-in): R2=1, MONO=1, TP8_GEMM=1, ROWTAIL_AITER=1|dir, PREFILL_ATOM_SRC, DECODE_ATOM_SRC.
- overrides nightly-tp8dcp8-1p2d-c64-r2.yaml (+ -r2-norowshard, -r2-supersede); validation scripts
  notes/tp8dcp8/validate/d0..d8 and notes/tp8dcp8/rowtail_comm/{bench_node.sh,ab_arms.sh}. (d5 default env fixed to
  ATOM_K3_ROW_TAIL_COMM=fly; d0 prefill list includes the row-tail tests, which exist only in the rowtail tree.)
Next allocation, in order: (1 node each, parallel) D0 unit tests, row-tail bench_node.sh (D1), D2 row-shard-off
GSM8K, D3 mono on/off decode A/B; then the 3-node R2 run:
`R2=1 PREFILL="<p>:<ip>" DECODE="<dA>:<ipA> <dB>:<ipB>" RUN_LABEL=k31-tp8dcp8-c64-r2 bash driver/launch_tp8dcp8.sh`
(add ROWTAIL_AITER=1 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-rowtail-comm + the winning row-tail env if D1/D5 pass).
Still to write (group C): router gate + latent down on own rows, AttnRes on own rows, dense indexer under DCP, P/D
finishing-step overhead diagnosis (+ #4289/#4352/#4379 ports), decode-side save.

## Validation results (2026-12-10, single nodes 165 and 241)
- D0 unit tests: PASS on prefill r2 b5c3ab699, decode r2 b428fdc90, row-tail v3 cf934a683 (test-only fixes; see Status).
- D1 row-tail collectives microbench (runs/20261210T0634Z_rowtail-comm-bench, T=8192, per step): NCCL 133.0 ms; ca 121.6
  (1.09x, exact); fly:fp 130.1 (1.02x, exact); fly:int8 99.7 (1.33x, relL2 0.6-0.8%); fly:int6 92.9; fly:int4 84.0 (1.58x,
  8-10%); qr 87.8 (1.51x, 13%). Exact paths are ~NCCL speed.
- Row-tail server A/B (solo TP8/DCP8 prefill, 8K steps at 136K context, runs/*_k31-tp8-rowtail-*; our 400-Q GSM8K):
  nccl 407.1 ms (comm 144.3); nccl_ovl 411.7 (+1.1%, overlap gives nothing); **flyint8_ovl 377.4 (-7.3%, GSM8K 0.9925)**;
  flyint4_ovl 361.6 (-11.2%, 0.9825); qr_ovl 366.2 (-10.0%, 0.9875). InferenceX's gate is 0.90 (infx/evals/thresholds.yaml);
  vLLM's official lm-eval at C=64 was 0.9818. **R2 choice: ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8**
  (overlap off); int4 only after a full lm-eval GSM8K.
- D2 row-shard off (runs/20261210T0803Z_k31-tp8-d2-norowshard): 385.0 ms (-5.4%), GSM8K 0.990: safe, but row-tail int8 is
  better; do not combine.
- D3 mono on/off decode (100K ctx, real AL; step = 1000*B / chunks per s): off (r2 tree, runs/20261210T0814Z_..-off,
  GSM8K 0.9875) 22.19 / 25.86 / 28.63 ms at B=4/8/12; **mono ON on decode r2b** (infx/k31-tp8dcp8-decode-r2b @509f876c2:
  K1 reads a bf16 f_b next to FP8 in_proj; runs/20261210T0833Z_..-mono-r2b, GSM8K 0.9950) 18.81 / 23.12 / 27.27 ms
  (-15% / -11% / -5%). Correction: the 05:17 "mono validated" run never had mono on (it refused at first bind; the
  wrapper line alone is not proof). R2 must use DECODE_ATOM_SRC=src/atom-k31-tp8-decode-r2b.
- Updated R2 launch: `R2=1 DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r2b ROWTAIL_AITER=1
  PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-rowtail-comm` + the int8 row-tail env in the prefill override (new file).
- Expected R2 vs vLLM C=64 (2,740 tok/s), model estimate: config + ports 2.3-2.7K; with measured prefill -7.3% and decode
  -5..-15% now ~2.5-2.9K, i.e. around parity, not clearly above. Clearly-above still needs router/latent + AttnRes on own
  rows and the P/D finishing-step fix (group C).
