# vLLM's prefill admission and CPU-tier policy vs ATOM, Kimi-K3.1-Pro P/D C=64 (2026-12-12)

Inputs:
- vLLM: `runs/20261211T0214Z_k31-vllm-c64-repro`, source `ext/vllm-kimi-k31-278c367/src/vllm` (278c367).
- ATOM: R11 `runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h` and D1b `runs/20261212T0121Z_k31-tp8dcp8-c64-d1bdiag-1h`, prefill
  tree `src/atom-k31-tp8-prefill-r5`.
- Upstream sources: MORI UMBP `ROCm/mori` main (fetched 2026-12-12 into `scratch/vllm_cache_study/mori_src`, not pinned to
  the image's amd_mori 1.2.3.post1), LMCache (the staged copy `scratch/stage45/img/lmc/lmcache`, 0.5.6.dev139).

Tags: [R] read in source (file:line; vLLM paths relative to `ext/vllm-kimi-k31-278c367/src/vllm/`, ATOM paths relative to
`src/atom-k31-tp8-prefill-r5/`), [M] measured in logs or metrics, [I] inferred.

Tools (stdlib, `notes/tp8dcp8/vllmcache/`):
- `atom_window.py`: window deltas of ATOM's cumulative `[OFFLOAD-PERF]`, `state checkpoints:` and `[Cache Stats]` lines.
- `turns.py`, `floor.py`, `gaps.py`: per-conversation accounting from `profile_export.jsonl`.
  - `floor.py` gives a length-only lower bound on prefill compute for continuation turns.
  - `gaps.py` gives the idle gap before each turn.

Windows are the aiperf profiling phases:
- vLLM 02:49:25-03:49:52 (3,627 s);
- R11 17:37:48-18:38:16 (3,627 s);
- D1b 01:46:12-02:42:17 (3,365 s; its prefill stalled at ~02:41).

## TL;DR

**Q1: admission.**
- vLLM's step comes down to three things here:
  1. Shortest-remaining-first ordering of the running prefills and of the first 64 waiting requests. The waiting key is
     cache-aware: local HBM hit plus UMBP residency the scheduler has already observed.
  2. Completed tier loads are finalised before ordering.
  3. A chunk rule that ends a long prefill's chunk at the next 10,240-token scheduler-block boundary. That leaves part of
     the 18,432-token budget to the next requests on about every other step.
- **Both explicit reserve paths are inert in this configuration** [R + M config]:
  - The estimate-based `admission_reserve` needs a budget ≥ 2 × the scheduler block. 18,432 < 2 × 10,240.
  - `VLLM_PREFILL_ADMISSION_SHARE=0.5` rounds 9,216 down to whole 10,240-token blocks, which gives 0.
  - So the 0.5 share does nothing on this layout.
- There is no aging or starvation guard.
- ATOM #4335 (open) is **not equivalent**:
  - Its ordering key is HBM-only.
  - It does not order the running partials.
  - It reserves only for waiting heads whose *whole* prefill fits in 4,096 tokens.
  - It adds an age cap, which vLLM lacks.
- To match vLLM:
  - make the key tier-aware;
  - sort Phase-1 partials shortest-remaining first;
  - replace the whole-fit reserve with a chunk-grid cap on long partials, so waiting heads start chunked.

**Q2: the tier.**
- **The 161M vs 77M gap is not a tier hit-rate gap.**
  - ATOM's HBM absorbs more: 89.1 % of prompt tokens against vLLM's 84.5 %. So less is left for the tier.
  - Total reuse is nearly equal:

    | | vLLM | ATOM R11 |
    |---|---:|---:|
    | HBM | 116.3K/req | 121.8K/req |
    | tier | 16.3K/req | 9.0K/req |
    | computed | 5,069/req | 5,908/req |

- ATOM's tier *contains* the KV for 96.1 % of looked-up prompt tokens [M].
- The tier is not capacity-bound on this trace. Only 5 of ~8,000 continuation turns per hour come back after more than
  12 min idle, which is ATOM's state-tier retention [M].
- Bytes and capacity are very different:

  | | vLLM | ATOM |
  |---|---|---|
  | tier layout | a 3-node UMBP pool (prefill + both decodes) | 8 × 72 GiB LMCache on the prefill node only |
  | size | 3 × 837.7 GiB = 2,513 GiB | 576 GiB, with KDA images capped at 48 of the 72 GiB per rank |
  | KV capacity in tokens | ~175M if it held KV alone | ≈12.7M KV tokens next to 1,453 state images per rank |
  | turnover | ~27 min | 12-17 min |

- **What ATOM loses is state placement, measured at 6.46M tokens/h (≈730 tokens a request, 12.4 % of its prefill
  compute)** [M]. Two pieces:
  - 3.85M tokens/h: KV is in LMCache past the HBM hit, but there is no state image at a boundary above HBM.
    `skip_per_req_cache_state_boundary` fires on 7,310 of 8,837 lookups (83 %).
  - 2.61M tokens/h: the KV prefix is in HBM, but the HBM state checkpoint ends earlier (`lost-to-checkpoint`).
- Recovering these takes ATOM to ≈5,170 tokens a request, against vLLM's 5,069.
- Top fixes:
  1. Put the tier-visible prompt-end image on the LMCache chunk grid. ROCm/ATOM **#4372** `ATOM_SCHED_ANCHOR_TIER_CHUNK`
     does this (open). Our prefill runs `multi`, where #4372 warns and applies no floor, so the port must read the chunk
     through `multi`.
  2. #4372's `RETAIN_WAITING_PREFIX` + `DROP_SUPERSEDED_CKPT` for the HBM-side loss.
  3. Leave chunk size, eviction order and capacity alone: each is worth < 0.5M tokens/h here.

---

## Q1. vLLM's prefill admission in this build

### 1.1 What each flag is, in source

| flag | effect [R] |
|---|---|
| `--scheduling-policy shortest_prefill_first` | Builds `ShortestPrefillFirstOrder` (`v1/core/sched/scheduler.py:420-429`). Waiting queues stay FCFS deques (`request_queue.py:205`). |
| `--cache-aware-prefill-admission` | Hands the order object an estimator, `_estimate_remaining_prefill_tokens` (`scheduler.py:420-426`, `773-797`). Each `schedule()` first finalises finished tier loads (`scheduler.py:801-809`). Needs SPF + chunked prefill (`config/scheduler.py:304-311`). Doc: "estimate waiting work from local cache metadata … Estimates do not pin blocks or start external loads" (`config/scheduler.py:159-162`). |
| `VLLM_PREFILL_ADMISSION_SHARE=0.5` | "when no waiting request yields an admission reserve, keep this share of a step's token budget for the waiting queue" (`envs.py:1446-1452`). Clamped to [0, 0.9] (`scheduler.py:461-465`). |
| `--prefix-match-unit 1280` | `hash_block_size` = 1280: prefix keys every 1,280 tokens. Every prefix-cacheable group's block size must be a multiple of it (`config/cache.py:203-214`, `v1/core/kv_cache_utils.py:888-900`). It "controls matching granularity only, not how often states are stored". |
| `--block-size 64` | Overridden. The log has "Setting attention block size to 1280 tokens to ensure that attention page size is >= mamba page size", groups `(1280, 1280, 1280, 10240, 1280)`, and lcm (scheduler) block **10,240** [M prefill0/server.log 02:25:50, 02:30:30]. The scheduler's `block_size` is that lcm (`v1/engine/core.py:183-193`, `kv_cache_utils.py:815-866`). |

### 1.2 The algorithm, step by step [R]

1. **Load finalisation** (cache-aware only). Requests whose async UMBP load finished are moved out of
   `WAITING_FOR_REMOTE_KVS` before anything is estimated (`scheduler.py:801-809`).
2. **Reorder** (`v1/core/sched/shortest_prefill_first.py:117-129`).
   - **running**: prefill chunks are sorted by `num_prompt_tokens − num_computed_tokens` (`:77-79`). Decodes have no key
     and keep their slots.
   - **kv_holding_waiting**: fully sorted by uncomputed tokens (`:81-83`).
   - **waiting**: only the first `WINDOW = 64` entries (`:36-37`, `:107-115`) are sorted. The key is the estimator
     (`:85-91`):
     - `local` = `find_longest_cache_hit` on the request's 1,280-token hashes (HBM).
     - `external` = `connector.estimate_num_new_matched_tokens(request, aligned_local)` (`scheduler.py:773-797`).
       - For UMBP that is `estimate_num_new_matched_tokens` (`distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py:524-556`).
       - It reduces `ResidencyHints`: a bounded LRU (65,536 identities) of per-object results from earlier real UMBP
         lookups (`umbp/preview.py`, recorded at `umbp/scheduler.py:558-566`, `:653`).
       - "Unobserved objects are not evidence of a miss". With no observation and no local hit the key is `None`.
     - Key = `max(1, num_tokens − max(local, aligned_local + external))`.
   - A request whose key is `None` keeps its exact slot. Known-key requests are permuted only among the slots they
     already hold, and ties are stable (`:40-60`).
   - So "cache-aware" means HBM plus tier residency already learned from lookups. It is not a fresh tier query.
3. **Reserve.** Two inert paths, then the effective rule.
   - (a) Estimate reserve, `admission_reserve` (`shortest_prefill_first.py:131-169`; called at `scheduler.py:918-929`
     with `budget = min(token_budget, input_budget − draft_slots)`, `alignment = self.block_size`).
     - `longest` = the largest remaining prefill among running requests.
     - It sums the shortest waiting/preempted remainders below `longest` (first 64), each rounded up to `alignment`, for
       at most the free slots, while the sum stays ≤ budget − alignment.
     - It then caps every running prefill longer than the shortest waiting one at `budget − reserve` (`scheduler.py:1002-1012`).
     - **It returns 0 when `budget < 2 × alignment`** (`:144-149`). Here budget = 18,432 and alignment = 10,240
       (DSpark adds no draft slots, `config/speculative.py:2137-2150`), so **it never fires**.
   - (b) Share fallback (`scheduler.py:930-952`). It applies when (a) gave 0, the share is > 0, something is running, a
     seq slot is free (`running < max-num-seqs` 48) and a WAITING/PREEMPTED request is among the first 64.
     - `reserve = int(18,432 × 0.5) // block_size × block_size = 9,216 // 10,240 × 10,240 = 0`, below `block_size`, so
       **not applied**.
     - With a 1,280 or 64 scheduler block (no DCP-scaled MLA group) it would reserve 8,960 or 9,216 tokens [I].
     - When it does apply, `shortest_waiting_prefill = 0`, so **every** running prefill is capped at `budget − reserve`
       (`:1002-1012`). "Of what budget, to which requests" means: the step's token budget, taken from all running
       prefills, left to the waiting loop.
   - (c) What actually leaves room for new requests: `_mamba_block_aligned_split` (`scheduler.py:592-700`, `632-647`).
     - With a connector and a scheduler block larger than the cache block, a chunk that starts off a 10,240 boundary
       ends at the next one, or at the prompt's last full 10,240 block.
     - Intermediate chunk ends are floored to 1,280.
     - So a long prefill alternates between 17,920-token chunks (aligned start) and 2,560-token chunks (from the
       17,920 offset up to 20,480) [I from the code].
     - Mean ≈10,240 a step, with ~15.8K left on the short steps for the next running chunks and then the waiting loop
       in SPF order.
     - The waiting loop admits chunked starts: a waiting request need not fit whole.
   - [M] Prefill steps averaged ~17.9K tokens: `context.py` ShardQ lines, e.g. "16/16 steps, 287281 tokens".
4. **Aging / starvation**: none. `shortest_prefill_first.py` has no clock.
   - The protections are that unknown-key requests keep their place, that only 64 are sorted, and the preemption order
     (the last running request has the most prefill left, `:15-18`).
   - [M] TTFT p99 is 12.6 s for vLLM against 27.0 s for ATOM D1b over the same 53 min (`notes/D1_GAP_ANALYSIS_2026-12-12.md`).
5. Lookups are synchronous (`lookup_async: false`, `umbp/scheduler.py:582-682`).
   - An admitted request's hit is the coordinator's joint hit over all groups (`_coordinate_external_hits`, `:804-861`).
   - So the order key never counts tokens whose KDA state is missing.

### 1.3 Point by point against ATOM's #4335 port (R11 env: age 120 s, reserve 4,096)

| | vLLM 278c367 (this config) | ATOM r5 tree / #4335 |
|---|---|---|
| waiting key | prompt − max(HBM hit, HBM + observed UMBP residency) [R `scheduler.py:773-797`] | prompt − memoised **HBM** probe (`atom/model_engine/scheduler.py:1942-1950`); LMCache/state hit not used |
| window | first 64 waiting [R] | first 64 (`:1909`, `:1928`) |
| unknown / special entries | unknown key keeps its slot; holding-waiting sorted separately | four groups: owned blocks (tier resumes) → aged (≥ age or no stamp) → sorted rest → parked for remote/tier load (`:1911-1959`) |
| running partials | sorted shortest-remaining-first each step [R `shortest_prefill_first.py:124`] | Phase 1 walks `self.running` in queue order (`:3133-3141`) |
| reserve | explicit paths inert; effective room from 10,240-boundary chunk ends, ≈44 % of steps' budget on average for one long prefill [I] | `_partial_reserve_tokens` (`:1851-1906`): sum of *whole* prefills of waiting heads in order, ≤ 4,096, stopping at the first head that does not fit; 0 if the partials would keep less than one chunk unit |
| what the room is used for | any waiting request, chunked, in SPF order | only heads that finish inside the reserve |
| budget | 18,432 tokens a step | 8,192 |
| aging | none | `ATOM_SCHED_SHORTEST_FIRST_AGE_S` = 120: aged requests go ahead of the sorted ones |
| loads before ordering | finalised first [R `:801-809`] | `_order_waiting_shortest_first` runs before `_prioritize_ready_remote_kv_requests` (`:2985`) |

- **#4335 head vs our r5 port** (PR files fetched via api.github.com, 7 commits, open). The PR adds:
  - skipping P/D heads not `admission_ready` in the reserve count;
  - stopping the count at a head the long-prefill cap would cut;
  - taking the Phase-1 reserve only when Phase 2's delay check passes (`delay_passed`);
  - a new `ATOM_PREFILL_DECODE_INTERVAL_BUSY`.

  None of these changes the ordering key or the reserve shape.
- **Equivalent?** No. Same family (SPF over a 64-window), different on all three axes that matter for the burst tail:
  - the key ignores the tier;
  - the running partials are not ordered;
  - the reserve admits only short-enough-to-finish heads, at most 4,096 of 8,192, where vLLM's room is ~8-16K of 18K and
    any head can start.
- **To match vLLM** (scheduler-only, ~150 LOC + tests, S-M effort):
  1. Key: `prompt − max(HBM, joint tier boundary)`. ATOM already looks up every request (`lookup_n` 8,837 in the window
     [M]) and memoises it (`lookups_skipped_by_memo`). Use the `offload_joint.boundary_tokens` that `can_allocate`
     computes, not the KV-only LMCache hit.
  2. Phase 1: sort `is_partial_prefill` running sequences by remaining prompt tokens.
  3. Replace the whole-fit reserve with a cap: while a slot is free and a waiting head exists, a long partial's chunk is
     ≤ `budget − share × budget` floored to the chunk grid, and Phase 2 may start the head chunked.
     - With an 8,192 budget and a 0.5 share that is 4,096 for partials. Or end partial chunks on a coarser grid, as vLLM
       does implicitly.
  4. Keep the age cap; vLLM has none, but it only helps the tail.
  - Expected: the D1 analysis ranked this first at ≈ −0.5 s mean TTFT (tail ≥ 20 s 26 % → ~10 % of the TTFT sum) [I there].

## Q2. The CPU tier

### 2.1 Normalised accounting (server counters, profiling windows) [M]

| per request | vLLM (9,854 req) | ATOM R11 (8,845) | ATOM D1b (8,344) |
|---|---:|---:|---:|
| prompt tokens | 137,688 | 136,703 | 136,481 |
| HBM prefix hit | 116,330 (84.5 %) | 121,788 (89.1 %) | 122,306 (89.6 %) |
| tier hit | 16,289 (11.8 %) | 9,008 (6.6 %) | 8,839 (6.5 %) |
| computed | **5,069 (3.68 %)** | **5,908 (4.32 %)** | **5,337 (3.91 %)** |
| tier share of what HBM missed | 76.3 % | 60.4 % | 62.4 % |
| tier "lookup hit" (KV resident at lookup) | n/a (UMBP lookups are joint KV+state) | 96.1 % of 1,206.9M looked-up tokens | 96.4 % |

Sources:
- vLLM: `vllm:prompt_tokens_by_source` {local_cache_hit 1,146.3M, external_kv_transfer 160.5M, local_compute 49.95M};
  `external_prefix_cache_{hits,queries}` 161.0M / 211.0M (`results/conc_64/aiperf_artifacts/server_metrics_export.csv`,
  prefill 10.245.151.168).
- ATOM: `atom:prompt_tokens`, `prefix_cache_cached_tokens` (HBM, state-gated), `prefix_cache_offload_tokens` (= LMCache
  loaded, "beyond the admitted GPU prefix", disjoint: `atom/model_engine/engine_stats.py:335-398`), `lmcache:num_lookup_*`.
- R11 forward tokens in the window (sum of `STEP-PROF toks=`) = 52.2M, so the computed figure is real forward work.

Notes:
- ATOM's **client-side** `usage_prompt_cache_read_tokens` gives 4,823 computed a request, against 5,908 on the server.
  The client figure is not comparable and is not used. vLLM's client (5,071) and server (5,069) agree.
- Workload floor (`floor.py`, lengths only): continuation turns are 83 % of requests on both, growing a mean 3,016 vs
  3,044 tokens a turn over the previous prompt.
  - vLLM computes 31.4M on them against a 1,280-aligned floor of 29.8M (+5 %).
  - It hits through its previous prompt's last 1,280 boundary on almost every turn.

**Is ATOM's tier hitting at half the rate for a comparable capacity? No.**
- The tier only sees what HBM missed. ATOM's HBM leaves 14.9K a request, vLLM's 21.4K.
- ATOM's tier holds the KV for 96 % of looked-up tokens.
- Capacity and granularity are very different (§2.2), and neither binds (§2.5).
- What ATOM loses is the use gate, not residency:

  | | vLLM | ATOM |
  |---|---|---|
  | computed per hour | 49.95M | 51.6M |
  | of which not in the tier | 49.95M = 211.0M queried − 161.0M hit, so vLLM uses everything its tier has | 47.7M = 1,206.9 − 1,159.3 |
  | of which in the tier but not used | 0 | 3.85M (state-boundary skip) |

  The two ATOM parts add to 51.55M, against 51.6M computed in the log window [M].

### 2.2 Tier capacity in tokens

| | vLLM UMBP | ATOM LMCache (in-process `lmcache_offload`) |
|---|---|---|
| where | 3 standalone MORI-UMBP pools, one per node (prefill0, decode0, decode1), master on prefill0; puts placed `UMBP_ROUTE_PUT_SELECT_ALGO=random`, `NODE_AFFINITY=none` [M pool.env] | prefill node only, 8 ranks |
| bytes | 3 × 837.73 GiB usable (`UMBP_DRAM_CAPACITY=899.5e9`, pages 2 MiB) = **2,513 GiB** [M umbp-pool.log] | 8 × 72 GiB = **576 GiB**. The KDA images share this allocator and LRU, capped at `OFFLOAD_STATE_CPU_SIZE` 48 GiB/rank (`atom/kv_transfer/offload/hybrid/kimi_k3/connector.py:296-317`, README "State images and paged KV share one LocalCPU pool and one LRU"). So the override comment's "8 × (72 + 48) = 960 GB" overstates it |
| KV bytes / token (whole node) | MLA 576 + MXFP4 indexer 68 B × 24 layers = **15,456 B** [I from MoRIIO page lengths 737,280 / 87,040 B per 1,280-token page, M log] | **17,280 B** (2,211,840 B per 1,024-token chunk per rank × 8) [M OFFLOAD-*-PROF] |
| state per cached boundary | KDA fp32 SSM 12 × 128 × 128 × 4 + conv 64.5 KB = 851 KB × 69 layers × 8 ranks ≈ 470 MB, plus the boundary's partial MLA/indexer page (≈158 MB) and drafter SWA pages ≈ **0.65 GB** [I from config.json and `--mamba-ssm-cache-dtype float32`]. Measured new pool bytes: 5,602 GiB/h for 9,854 requests = 0.61 GB a request [M] | image 34,377,216 B/rank × 8 = **275 MB** (ssm fp16, 69 layers + DSpark ring) [M "PAGE-backed state checkpoints enabled"] |
| capacity as tokens | KV-only bound 2,698 GB / 15,456 = **~175M tokens**; at the observed mix it holds ~27 min of history (5,602 GiB/h new, 3,963 GiB/h evicted) [M] | state at cap: 1,453 images/rank indexed (cap ≈1,499) = 46.5 GiB, leaving ≈25.5 GiB/rank of KV = **~12.7M tokens** (35.8M if no state). KV turnover 43.5M saved tokens/h ≈ 17.5 min; state 7,371 stores/h into 1,453 ≈ 12 min [M] |
| granularity | lookup every 1,280 tokens. KV stored in 1,280-token pages for the KDA/SWA groups and in 10,240-token DCP pages for MLA; an off-grid boundary also stores its partial MLA page | 1,024-token chunks, `save_unfull_chunk: False` [M LMCache config line] |

The vLLM tier was not full for the first 20 min of its window: no eviction until 03:10 on prefill0, after it filled
[M pool log].

### 2.3 vLLM's tier policy [R unless noted]

- **What is stored.** Eager store (`lazy_offload: false`).
  - Every newly scheduled chunk's complete blocks are stored, hash-aligned (`umbp/scheduler.py:977-1037`, `1640-1739`;
    watermark `data.py:860-870`).
  - Only blocks that later hits can reach: `_store_mask` → `reachable_block_mask` with the prompt's replay boundaries and
    the retention interval (`:1801-1855`).
    - Full attention: every block.
    - KDA (Mamba "align") groups: never positional. Core hands off the exact committed boundary states
      (`_add_boundary_state_plans`, `:1480-1560`, `:1123-1133`) plus the attention page that holds that boundary.
  - Prefill-chunk boundaries are stored with `save_decode_cache: true`. That path stores decode-phase blocks too
    (`:1039-1098`, `:1874-1915`).
  - Both decodes are `kv_both` UMBP stores into the same pool.
  - The KDA state of decode tokens is not retained: the Mamba manager caches only prompt or junction boundaries,
    `single_type_kv_cache_manager.py:2296-2310`. So decode-produced KV cannot extend a hybrid hit [I]. In this trace the
    next prompt carries the trace's text, not the generated tokens, anyway [I].
  - Duplicate puts are deduplicated at the master (`RoutePutOutcome::kAlreadyExists`, mori `pool_client.cpp:2608-2611`).
    [M] vLLM's `umbp_transfer_bytes{store}` counts 23 TB/h on the prefill, but the three pools took 5.6 TiB/h of new
    data.
  - Restored blocks are re-checked before a store (`_restored_store_blocks`, `:1741-1799`). Locally-hit blocks are
    resubmitted, and deduplicated, because `RequestTracker.saved_tokens` starts at 0.
- **Hybrid KDA state.**
  - Mamba checkpoint at `get_mamba_prefill_checkpoint_position(n, 1280)` = ⌊(n−1)/1280⌋·1280
    (`v1/kv_cache_interface.py:1173-1190`).
  - Also at the shared-prefix junction (`single_type_kv_cache_manager.py:2240-2330`).
  - `--prefix-cache-retention-interval 0`: no periodic checkpoints, "only semantic checkpoints, including the latest
    replay boundary and shared-prefix junctions" (`config/cache.py:275-281`).
  - Chunks end on those positions (`scheduler.py:592-700`).
  - One state set per prompt plus the boundary's partial attention page (`umbp/scheduler.py:1508-1522`, `1962-2040`),
    so KV and state always meet at the same 1,280 boundary.
- **Prefix-match granularity 1,280.**
  - Lookups probe every 1,280-token key from the local hit up (`_build_lookup_context`, `:747-766`).
  - Partial hash hits are on automatically for align-mode hybrids (`:323-330`).
  - The joint hit is the core coordinator's longest hit across all groups (`:804-861`).
  - Only the first rank is asked about every object; the others only where rank 0 holds it (`:768-802`).
- **Eviction (MORI UMBP)** [R mori main; M logs].
  - Per-node watermark reclaim, high 0.99 / low 0.97 ("[PeerPool] local eviction ON … high=0.99 low=0.97") [M].
  - Victims ranked by the master's `LruMasterEvictStrategy`: "Oldest-access first (LRU); no tiebreak (peers don't ship
    depth in KvEvent)" (`src/umbp/distributed/master/evict_strategy.cpp`). When no ranking is ready, the medium's own
    order is used (`peer_pool.cpp:1732-1850`).
  - Key-level: each (rank, group, hash) object separately. No prefix awareness, no tail-first, no turn depth.
  - Recency is refreshed on commit (`peer_pool.cpp:1061`), on a read/resolve (`:1332`) and on `BatchTouch` (`:1462-1478`).
  - vLLM touches every GPU-hit key at admission (`_gpu_hit_keys` → `runtime.touch`, `umbp/scheduler.py:863-913`,
    `:977-1037`). So prefixes served from HBM stay young in the tier.
  - A lookup leases its keys 5 s against eviction (`UMBP_LOOKUP_LEASE_MS`, `peer_pool.cpp:104-109`).
  - Evictions come in 15.5 / 31 / 46.5 GiB per minute, i.e. 1-3 watermark bands [M].

### 2.4 ATOM's LMCache policy

- **Eviction order.** LMCache `cache_policy: 'LRU'` [M config line].
  - `update_on_hit` moves a key to the MRU end (`lmcache/v1/storage_backend/cache_policy/lru.py`).
  - A pinned lookup touches its hit chunks in reverse (`local_cpu_backend.py:137-142`, `cache_engine.py:1272-1276`). The
    first chunk of a prefix ends up most recent, so within a chain the tail ages out first: prefix-friendly.
  - A put of an existing key is a no-op and does not refresh (`local_cpu_backend.py:159-160`).
  - ATOM looks up from token 0 on every request (`lookup_hbm_tokens: 0` [M]), so HBM-served prefixes are refreshed too,
    as in vLLM.
  - State images: the same LRU, with a separate byte cap and an index LRU (`atom/model_engine/state_offload.py:650-700`,
    `896-908`).
  - Hits are touched (`state_offload_touches_sent` 909/h) [M].
  - `OFFLOAD_STATE_SUPERSEDE` is off (null in R11), so the state tier is "a plain LRU over every image ever stored"
    (`state_offload.py:41-52`).
- **chunk_size 1,024, no unfull chunk.**
  - The tier never holds a prompt's last partial chunk. That matters only when HBM does not hold it either, i.e. on a
    whole-context restore.
  - [M] In R11's window, 441 loads on rank 0, 411 with `hbm=0`, mean 182K tokens (`OFFLOAD-LOAD-PROF`).
  - The partial chunk costs ≈411 × ~512 ≈ **0.2M tokens/h** [I].
  - Against vLLM's 1,280 checkpoint grid, 1,024 is finer: the aligned floor is 140 tokens a turn lower (`floor.py`).
- **State checkpoints** (R11 window, `state checkpoints:` deltas) [M]:
  - kept 7,370, demoted 3,763, evicted 5,908, orphaned 1,512, dropped 0;
  - tier stores 7,371/7,373 completed, 0 failed;
  - `state_offload_hashes_evicted` 6,494 (index at cap: 1,453 indexed);
  - loads 609 attempted, 603 completed, 6 failed; touch misses 11.
  - So the state tier is full and churning, but **not binding for restores**: 1 % failed loads.
  - The binding constraint is *where* an image exists. In 7,310 of 8,837 lookups there is no image at a boundary above
    the HBM hit while LMCache holds KV past it: `per_req_cache_state_boundary` in `_decide_load_after_alloc`
    (`atom/kv_transfer/offload/hybrid/kimi_k3/connector.py:1013-1029`).
  - A KV hit without a state at that boundary is useless for the hybrid, so those tokens are recomputed.
- **Saves skipped or dropped under load: none** [M]:
  - `truncated_late_saves` 0;
  - `saves_pending` ≤ 5 against the 64 cap (`lmcache_saves_pending` max 5);
  - `state_offload_nominations_dropped` 0;
  - `checkpoints_dropped` 0;
  - LMCache `local_cpu_evict_failed_count` 0, `forced_unpin_count` 0.

### 2.5 What ATOM misses, and why (R11, tokens per hour) [M unless noted]

| cause | tokens/h | evidence |
|---|---:|---|
| KV in LMCache past the HBM hit, no state image above HBM | **3.85M** (7,310 requests, mean 527) | `skip_tokens_per_req_cache_state_boundary` (window delta). The KV leg is clamped to the state boundary (`connector.py:1013-1029`) |
| KV prefix in HBM, HBM state checkpoint earlier | **2.61M** | `[Cache Pools]` paged-hit Δ 1,076.49M vs state-gated Δ 1,073.88M ("lost-to-checkpoint") |
| partial last chunk on whole-context restores | ~0.2M [I] | 411 `hbm=0` loads × ~512 |
| evicted before reuse (idle > retention) | ≤ 0.6M [I] | `gaps.py`: 5 continuation turns/h come after 12-26 min idle (0.5M prev-ISL), 1 after > 26 min; 94 turns/h at 5-12 min compute 4.6K a turn, no worse than active turns |
| `lookups_skipped_by_memo` | 600 lookups, tokens not reported | OFFLOAD-PERF |
| new tokens (genuine) | ~44M | the rest of the 47.7M not in the tier |

- Early turns vs latest turns:
  - The state-boundary skip hits every turn: 83 % of lookups, ~0.5K each.
  - Tier restores are long sessions coming back after HBM eviction: 411/h, 182K tokens each, matching the ~480
    continuation turns/h that come back after > 60 s idle [M gaps].
  - Short sessions and first turns compute the same on both engines: first turns 15.0M vs 17.4M/h, ≈11K a turn [M client].
- D1b reproduces the pattern [M]:
  - lookups 8,190; tier-resident 96.4 %;
  - state-boundary skip 6,853 requests / 3.62M tokens;
  - 405 loads of 74.8M tokens.

### 2.6 Fixes

| # | fix | recovers [I] | upstream | effort |
|---|---|---|---|---|
| 1 | Put the **tier-visible prompt-end image on the LMCache chunk grid**, ⌊(n−1)/1024⌋·1024, so the tier's KV end and its state boundary coincide, as vLLM's ⌊(n−1)/1280⌋·1280 checkpoint plus boundary page does. Keep the exact prompt-end checkpoint in HBM so HBM hits do not get shorter. | ≤ **3.85M/h** (≈435 tokens a request, 7.4 % of prefill compute) | **ROCm/ATOM #4372** (open, whx-sjtu) `ATOM_SCHED_ANCHOR_TIER_CHUNK`: "Floors the prompt-end anchor and the demand rung onto the offload tier's chunk grid (1024 for LMCache)". Its notes: "a connector that reports none (MultiConnector) gets a warning and no floor". Our prefill runs `multi` (mooncake + lmcache_offload), so the port must resolve the chunk through `multi`. Also check that flooring the anchor does not move the HBM resume point down. | S (port + `multi` fix + test) |
| 2 | Keep HBM checkpoints for queued prefixes, and release superseded prompt-end anchors | part of **2.61M/h** lost-to-checkpoint, plus fewer of the 1,512/h orphaned and 5,908/h evicted HBM checkpoints | #4372 `ATOM_SCHED_RETAIN_WAITING_PREFIX` + `ATOM_SCHED_DROP_SUPERSEDED_CKPT` (its C48 hour: GPU / CPU / recomputed 87.9 / 8.9 / 3.2 % vs 64.6 / 32.1 / 3.3 %). The tier-side analogue is `OFFLOAD_STATE_SUPERSEDE=1`, already in our tree (`state_offload.py:41-52`) | S (same PR) |
| 3 | Tier capacity: give KV its own room (e.g. `LMCACHE_MAX_LOCAL_CPU_SIZE` 72 → 96-120 with state 48) or a cross-node tier | ≤ 0.6M/h on this trace | #4145 (umbp_store for K3, open), #3194 (umbp_pool share_ratio=0, merged 12-11; refuses DCP > 1 and P/D beside it) | env: trivial. Cross-node: L |
| 4 | Eviction order | ~0: LMCache's reverse-order touch is already prefix-friendly; vLLM is plain per-key LRU | `ATOM_SLRU` (`atom/kv_transfer/offload/cache_policy.py`), LMCache `LRU/LFU/FIFO/MRU` | none |
| 5 | Chunk size / `save_unfull_chunk` | ~0.2M/h | LMCache `save_unfull_chunk` option exists | not worth it |

- **Fixes 1 + 2 together: up to 6.46M tokens/h ≈ 730 tokens a request ≈ 12.4 % of ATOM's 52.2M prefill tokens/h.** That
  takes ATOM to ≈5,170/req, against vLLM's 5,069.
- Prefill time saved: ≈360 s/h at the in-P/D full-step 56 µs/token, or ≈240 s/h at the standalone 37.5 µs/token
  (`notes/D1_GAP_ANALYSIS_2026-12-12.md`). Recomputed tokens arrive as small chunks on the 240-300 ms host floor, so the
  wall-clock saving can be larger [I].
- Do the admission change (Q1) first for the TTFT tail. Fix 1 is the cache item worth porting.
- Upstream search: api.github.com, 2026-12-12. #4335, #4372 and #4145 are open; #3194 is merged. LMCache had no hybrid-state
  PR relevant to the in-process path (search too broad to be conclusive).
