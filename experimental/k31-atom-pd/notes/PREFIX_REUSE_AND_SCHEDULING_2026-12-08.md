# Prefix reuse and prefill scheduling on the K3.1 ATOM P/D prefill (C=64 AgentX), 2026-12-08

This note covers two questions: why the PP8 prefill computes about 4x more prompt tokens than the trace needs, and which scheduling or config change gets work to the decodes sooner.

The analysis uses logs and code only; no GPU was used. The scripts and per-request CSVs are in `scratch/prefix_analysis/`:

| Script | Purpose |
|---|---|
| `parse_prefill.py` | Turns a prefill `server.log` into a per-request CSV |
| `join.py` | Joins those rows to the client `profile_export.jsonl` (2226/2226 and 2438/2438 matched on ISL and time) |
| `decomp.py`, `shortfall.py`, `lru.py`, `slots.py`, `joint.py` | Reuse decomposition and eviction modelling |
| `sim.py`, `sim_atom.py` | Scheduler replay |

Runs:

| Run | Config | Prefill KV pool | Profiling requests |
|---|---|---|---|
| R1 = `20261208T1018Z_k31-1p8store-...-realal-prof-v2` | `kv_balanced` (default) split, Mooncake Store CPU tier, real AL | 105,534 blocks (13.5M tokens) | 1519 |
| R2 = `20261208T1640Z_k31-1p8bal-g9-...-c64` | split 12x7+9, no CPU tier, synthetic AL, G9 GEMM tune | 202,471 blocks (25.9M tokens) | 1731 |

Both runs used 250 checkpoint slots, `--state-checkpoint-interval-tokens -1` and DEMAND=1. All percentages are shares of profiling-phase prompt tokens (R1 167.3M, R2 194.6M), unless marked "cumulative".

## TL;DR

1. **The gap is all-or-nothing misses on long-idle sessions.** Continuation turns either hit fully (≥99% of the achievable prefix, 1206/1355 in R1 and 1380/1548 in R2) or recompute from 0 (130 in R1, 150 in R2). Partial hits cost only 0.02-0.07%.
   - The zero-hit turns belong to sessions idle on the prefill for about 240-290 s (median). Hits had a median idle gap of about 13-16 s. Almost all of a miss's idle time (213-251 s) is client-side time between turns, not decode time.
   - Each miss is a 100-400k-token recompute. Those recomputes are 75-79% of all prefill compute and they cause the prefill queue.
2. **In R2 (large pool) the binding limit is the 250-slot checkpoint store, not KV.**
   - Paged (KV) hit is 95.3% against a P/D ceiling of 95.5%. Lost-to-checkpoint is 12.7% in the profiling window.
   - `[Checkpoint Fates]`: evicted 2445, orphaned 0.
   - Hit rate falls off a cliff once more than about 225 requests reach the prefill between a session's turns: 98-100% below that, 4/142 above it. The store files about 1.08 images per request, so 250 slots hold about 230 requests of history, regardless of how many sessions are alive.
   - The bigger pool removed about 6-7 points of KV/Store loss (R1 → R2), but checkpoint loss grew by about 8-9 points. Prompt compute went from 16.5% to 18.4%: the pool change bought **nothing** for reuse (R2 did gain compute speed from G9).
3. **Fixing retention alone takes prefill compute from 18.4% to 4.3% of prompt tokens (-77%).** Replaying the observed arrivals with the misses removed puts the prefill queue at about 0.3 s mean instead of about 12 s.
   - Config-only route: `ATOM_PP_STATE_CHECKPOINT_SLOTS=600` on the balanced split. Projected computed share is about 6.7-9.7% (it costs 41.7k KV blocks, leaving a 160.8k-block pool).
   - Code route, at no KV cost: demote a prompt-end anchor to the eviction head on its first restore (a one-line LRU change behind a flag). Projected computed share is about 4.5-5%.
4. **The scheduler is strict FCFS with head-of-line blocking.** 72% of requests compute fewer than 4k tokens, yet they wait 9-12 s on average behind the miss recomputes.
   - Replaying ATOM's scheduler with a cheap-first queue (requests needing ≤16k uncached tokens first) cuts the mean prefill residence from 12.9 to 5.1 s (R2). Cheap requests go from 11.2 to 2.1 s; large requests get about 1 s worse.
   - This needs code (`Scheduler._schedule` phase 2). It is the second lever; most of its gain disappears once item 3 is fixed.

## 1. Decomposition of the reuse gap (profiling window)

`theoretical_prefix_cache_hit` (aiperf) = 96.7-96.8%. My per-conversation estimate (each turn may reuse the previous turn's prompt plus its output) gives 95.85% for R1 and 96.04% for R2. The 0.7-point difference is cross-conversation sharing that aiperf counts and I do not; it is left as "unattributed".

| Component (% of prompt tokens) | R1 (store, small pool) | R2 (balanced, big pool) | How measured |
|---|---|---|---|
| (c) First turns / new conversations, including subagent spawns (`cache-bust=first_turn_prefix`) | 2.02 (164 reqs) | 1.85 (183 reqs) | Client records with no previous turn |
| (c) New tokens in continuation turns (tool results, user turns, compaction) | 2.13 | 2.11 | My theoretical miss minus first turns |
| **= irreducible, matches aiperf's ~3.3%** | **4.15** | **3.96** | |
| (d) P/D structural: previous turn's decode output, plus old-prompt tail below 128 | 0.48 | 0.50 | `floor(prev_isl/128)*128` ceiling, explained below |
| (b) State-checkpoint loss (KV present, anchor evicted → recompute from 0) | ~4.6 | ~12.7 (12.7-13.9) | `[Cache Stats Interval]` lost-to-checkpoint, summed over the window |
| (a) HBM KV eviction, where the CPU Store tier also failed (`get_failed` → full recompute) | 4.38 (45 reqs) | n/a | `OFFLOAD-LOAD-PROF status=get_failed` joined to requests |
| (a) HBM KV eviction, other (not covered by the Store) | ~3.0 | ~0.2-1.4 | Residual |
| (e) Partial hits, unreachable tail, drafter | <0.1 | <0.1 | Partial ≥50% buckets; Unreachable 0.05% |
| Hits beyond my ceiling (credit) | -0.25 | -0.15 | |
| **Computed (measured, `done`/`new` in "Scheduled prefill batch")** | **16.50** | **18.40** | |
| Cached at first schedule | 83.50 (incl. 1.8 from CPU tier) | 81.60 | |

Notes on the components:

- **(d) is structural to P/D.** The prefill node never computes the previous turn's output tokens, and the prompt-end anchor sits at `floor(L/128)*128` (`block_manager.py:3106-3208`, `_record_checkpoint_end`). Each turn therefore recomputes up to 127 old-prompt tokens, all of the previous output, and the new tokens. This costs about 0.5% and is not worth attacking.
- **The CPU tier in R1 was net-weak.**
  - 33 loads succeeded and recovered 1.8% of profiling tokens.
  - 98 loads failed (`Offload KV load failed ... falling back to prefill`, `retrieved=0`), and each failure recomputed the whole prompt, including the HBM part. In the profiling window those failures account for 4.4% of profiling tokens.
  - State-offload counters at the end: `loads_attempted=144`, `completed=46`, `failed=89`.
- **Cumulative engine counters** (including warmup):

  | Counter | R1 | R2 |
  |---|---|---|
  | Hit | 74.6% | 81.5% |
  | Paged-hit | 78.4% | 90.85% |
  | Lost-to-checkpoint | 3.7% | 9.3% |
  | `[Checkpoint Fates]` kept / evicted / orphaned | 2341 / 1504 / 587 | 2695 / 2445 / 0 |

  Orphaned means the anchor's KV block was evicted, i.e. the KV pool is binding. Evicted means store LRU, i.e. the slots are binding.

**How much the larger pool closed:** KV-side loss (a) fell from about 7.4 to ≤1.4 points (paged-hit in the profiling window went from 87.1% to 95.3%, against a ceiling of 95.5%). The same long-idle sessions now lose their checkpoint instead: (b) rose from 4.6 to 12.7 points. Net zero.

### Evidence that it is checkpoint-slot LRU (R2)

These are continuation turns whose previous prompt was at least 1024 tokens long. "Distance" is the number of requests that arrived at the prefill between this session's previous prefill and this turn.

| Distance | 0-24 | 25-49 | 50-99 | 100-199 | 200-224 | 225-299 | ≥300 |
|---|---|---|---|---|---|---|---|
| Hit / n | 1135/1147 | 469/473 | 223/227 | 104/109 | 9/11 | 0/25 | 4/107 |

- Images filed per request: (kept + evicted) / requests ≈ 1.08 live images per request. 250 / 1.08 ≈ 230 requests, which is where the cliff sits.
- The time between such turns is client-side (agentic replay inter-turn delay): misses have a mean idle gap of 246 s, of which 213 s is between response end and the next request start.
- The working set is small: at most about 84 conversations are parked at once (p50 55), holding about 13.6M prefix tokens at most. Measured as distinct conversations in between (rather than requests), the distance is p95 97 and p99 141, below 250. The store therefore has enough slots; it is spending them on spent (already-restored) anchors of fast sessions.

## 2. Checkpoint policy in code (`scratch/ep-main-pp`)

- **Placement.** `--state-checkpoint-interval-tokens -1` turns the 8192-token grid off and keeps checkpointing on (`block_manager.py:355-371`, `checkpoint_limit()` returns 0 at `:2924-2948`).
  - Every prompt files one prompt-end anchor at `floor(L/128)*128`, or L−128 when L%128==0 (`_record_checkpoint_end`, `block_manager.py:3106-3208`). Under PP the midstep read is off, so the chunk is cut at the anchor: one extra 1-128-token tail forward per prompt (`checkpoint_cut`, `:3440-3523`).
  - DEMAND=1 (`_record_checkpoint_demand`, `:2950-3104`) adds a rung at the "wanted" hit when the gated hit falls short. In practice this fires mostly when L%128==0.
- **Lookup.** `_gated_hit` (`block_manager.py:1036-1079`) calls `resumable_hit` (`page_unit_checkpoint.py:1253-1265`). It walks back to the rightmost block with an image; if there is none, the hit is 0. With only prompt-end anchors there is nothing in between, which is why misses are all-or-nothing.
- **Store.** `ATOM_PP_STATE_CHECKPOINT_SLOTS=250` is a hard count. It is a separate pool carved out of every stage's KV budget (`size_pipeline_checkpoint_store`, `page_unit_checkpoint.py:226-270`; `model_runner.py:2113-2177`).
  - R2 startup log: entry bytes 33.0 MB on stages 0-6 and 44.3 MB on stage 7. The KV pool is 232,271 blocks without the store and 202,471 with it, so **one slot costs 119.2 KV blocks (15.3k tokens)**.
  - R1 (default split): 127,884 → 105,534 blocks, 89.4 blocks per slot.
  - If SLOTS is unset, `ATOM_PP_STATE_CHECKPOINT_KV_SHARE` (default 0.5) sizes the store to half the pool: about 975 slots, leaving 116k blocks. KV_SHARE has no effect while SLOTS is set.
- **Eviction.**
  - The store uses pure LRU over READY, unpinned images (`_next_victim`, `page_unit_checkpoint.py:452-461`).
  - Images are also orphaned when their KV boundary block is evicted (`_record_evicted`, `block_manager.py:704`, calling `unindex`).
  - With `ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE=0`, a first restore leaves the image where it was filed instead of moving it to MRU (`begin_restore`, `:568-584`). The intent is that a spent anchor ages out "ahead of the live anchors". But LRU order is filing time, so an idle session's live anchor (filed earlier) is still evicted before the spent anchors of fast sessions (filed later). That is exactly the failure seen in R2.
- **Projected gain from more slots.** This uses a joint LRU model: a turn hits if its request distance × 1.08 < 0.9·S and the new KV allocated in between < b·pool. The model reproduces R2's observed 14.1% continuation loss (13.8-14.1%) and R1's 12.1% (12.7-14.4%). Projections for R2's split, as continuation loss in % of prompt tokens, for b between 0.3 and 0.8:

  | SLOTS | KV pool (blocks) | Continuation loss | Computed share (+4.3 irreducible + P/D) |
  |---|---|---|---|
  | 250 (today) | 202,471 | 13.8-14.1 | 18.4 (measured) |
  | 400 | 184,591 | 9.6-10.5 | ~14 |
  | 500 | 172,671 | 5.0-6.6 | ~9.5-11 |
  | **600** | **160,751** | **2.4-5.4** | **~6.7-9.7** |
  | 750 | 142,871 | 1.0-6.4 | ~5.3-10.7 (KV-risky) |
  | 1000 / KV_SHARE=0.5 | 113k-116k | 1.0-8.8 | KV becomes binding again |

  600 is the robust choice. The parked working set is at most 13.6M tokens and the 160.8k-block pool holds 20.6M tokens.
- **Code alternative, demote-on-first-restore.** On a session's first restore, move its spent anchor to the LRU head instead of leaving it in place. The store would then hold about one live anchor per parked conversation: about 84 at most, and the distinct-conversation distance p99 is 141, both under 250. That recovers about 13.8 of the 14.1 points at **no KV cost**, assuming KV retention stays as in R2.
  - Change: in `PagedStateCheckpointStore.begin_restore` (`page_unit_checkpoint.py:~579`), call `self._lru.move_to_end(cid, last=False)` when `record.restores == 1` and the new flag is set. Register the flag (e.g. `ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE`, default 0) in `atom/utils/envs.py`, and add a test in `tests/test_state_checkpoint.py`.
  - A second restore (a shared branch point, retry or fork) already refreshes the image to MRU.
  - Risk: a fork that branches from the same anchor long after the first restore loses its hit. In this trace that is rare (subagents are cache-busted).
  - This is a generic hybrid-model change (GDN/KDA), so it is upstreamable to ROCm/ATOM.
- **Interval > 0 (e.g. 8192)** would turn the all-or-nothing misses into partial hits only if the intermediate rungs outlived the anchor. They are filed at the same time and age the same way, and they cost slots. Not recommended.

## 3. Prefill scheduling

**Today**
- `self.waiting` is a deque served strictly FCFS (`scheduler.py:1085`; `_schedule` at `:2889`).
  - Phase 1 resumes running partial prefills.
  - Phase 2 (`:3088+`) pops from the head. When the head does not fit, it is put back with `appendleft` and the loop exits with `break` (`:3318`, `:3328`, `:3394`, ...), so later short requests cannot pass it.
  - There is no SJF or priority ordering. The only reorder is ready remote/offload loads.
- The PrefillDelayer is **not built** with PP>1 and DP=1 (`engine_core.py:304-313`), so `--prefill-admit-policy adaptive` and coalescing are inactive. `prefill_backlog.py` and the cost balance only apply to DP routing.
- `ATOM_PP_MAX_INFLIGHT=16` means up to 16 × 8192 tokens (about one 110k prompt) are in flight. A single large recompute owns the pipeline for several seconds.

**Where the queue comes from (profiling, R2; R1 is similar)**

| Computed tokens per request | Share of requests | Share of compute | Prefill queue mean / p90 | TTFT mean / p90 |
|---|---|---|---|---|
| <1k | 30.0% | 0.8% | 9.0 / 16 s | 12.9 / 21.2 s |
| 1k-4k | 42.9% | 4.5% | 12.2 / 19 s | 16.2 / 23.6 s |
| 4k-16k | 14.0% | 4.9% | 5.7 / 15 s | 9.8 / 19.6 s |
| 16k-64k | 6.1% | 10.5% | 12.2 / 13 s | 16.9 / 19.6 s |
| >64k (first turns + misses) | 6.9% | 79.2% | 23.9 / 84 s | 33.6 / 96.7 s |

- The prefill is saturated (waiting > 0) in 63-70% of 10-s samples, at about 38k tok/s (R1) and 44k tok/s (R2).
- TTFT minus prefill-node residence is about 3.9-4.7 s mean (p50 3.7-4.1 s). That floor covers pipeline traversal, the hand-off and decode admission.

**Replay of ATOM's scheduler** (`sim_atom.py`: step-level, budget 8192, partials first, FCFS head)

The replay reproduces the observed residence: 12.9 vs 11.7 s for R2, 12.6 vs 12.8 s for R1. R2 results:

| Policy | Mean | p50 | p90 | p99 | ≤16k computed (mean) | >64k computed (mean) |
|---|---|---|---|---|---|---|
| ATOM today (FCFS) | 12.9 s | 1.7 | 21.5 | 214 | 11.2 | 32.8 |
| `--long-prefill-token-threshold 4096` (config) | 11.6 | 0.4 | 17.6 | 211 | 9.5 | 34.7 |
| `--long-prefill-token-threshold 2048` (config) | 9.7 | 0.2 | 9.7 | 200 | 7.4 | 37.6 |
| Cheap-first (≤16k uncached first, FCFS within class) | **5.1** | 0.7 | 10.3 | 99 | **2.1** | 33.6 |
| Cheap-first + cap 4096 | 4.7 | 0.4 | 9.0 | 101 | 1.5 | 35.4 |
| *Fluid SRPT (ideal bound)* | *2.4* | 0.1 | 1.0 | 68 | 0.1 | 31.6 |
| *Retention fixed (all misses hit), FCFS* | *0.3* | 0.1 | 0.7 | 4.0 | 0.2 | 3.4 |

R1 gives the same picture: FCFS 12.6 s, cheap-first 5.5 s, retention fixed 0.3 s.

Caveats:
- The chunk-cap rows overstate the gain. The model charges time linearly per token, but a lone long prefill capped at 2048 runs under-filled steps, which is a real throughput loss. Treat the cap as low priority.
- The replay is open-loop and ignores that ordering changes which caches survive.

**Closed-loop estimate** (64 sessions; R2 cycle = 64 / 1.44 req/s = 44.4 s, of which mean TTFT is 15.6 s):
- **Retention fix** (SLOTS=600 or demote-on-restore):
  - Prefill compute falls by 50-75% and the queue mostly disappears. TTFT drops to about the 4-6 s floor (−10 s).
  - The cycle becomes about 34 s, i.e. **+25-30% requests/s** and about +30% decode occupancy, until decode or client time binds.
  - Prefill utilisation would drop to about 30% at that rate.
- **Cheap-first alone:** about −7 s mean TTFT, an ideal +18-20% req/s. Prefill utilisation would rise to about 80%, so expect +10-15%.
- **Both:** cheap-first mainly trims the remaining tail (first turns, 1.85% of tokens) once misses are gone.

## 4. Ranked recommendations

**Config only**

1. **`ATOM_PP_STATE_CHECKPOINT_SLOTS=600` on the balanced split (12×7+9), no CPU tier.**
   - Expected: computed share 18.4% → 7-10%, mean TTFT 15.6 → about 5-7 s, +20-30% req/s at C=64.
   - Check: `[Checkpoint Fates]` evicted ≪ kept, orphaned stays about 0, profiling `Lost-to-checkpoint` < 3%, paged-hit ≥ 94%.
   - If orphaned grows, step back to 500.
   - Do **not** raise SLOTS on the default split: it only has 105k blocks, so the KV pool binds first.
2. **Drop the Mooncake Store CPU tier when using the balanced pool.** In R1 it recovered 1.8% but produced 98 `get_failed` loads, each a full recompute (4.4% of tokens). R2 shows the HBM pool alone holds the working set.
3. Keep `ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE=0` (refreshing on first restore would make the problem worse). Keep DEMAND=1 and interval −1.
4. Optional, needs measurement: `ATOM_PP_MAX_INFLIGHT=8` (= pp_size). This may shave pipeline latency off the 3.9 s TTFT floor for cheap turns; the throughput cost is unknown.

**Code** (upstreamable to ROCm/ATOM per `UPSTREAM_TRACKER.md`: real code, flag in `envs.py`, tests under `tests/`)

5. **Demote-on-first-restore for the checkpoint LRU** (`page_unit_checkpoint.py` `begin_restore`; new flag `ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE`, default 0; test in `tests/test_state_checkpoint.py`).
   - About 1 line of logic. It recovers the same gain as #1 without giving up 41.7k KV blocks; combine it with SLOTS ≈ 300-350 for margin.
   - It is generic to GDN/KDA hybrids, so it is a good upstream PR.
6. **Cheap-first waiting order with bounded bypass** (`Scheduler._schedule` phase 2, `scheduler.py:3088-3560`).
   - Order `waiting` by estimated uncached tokens: `num_tokens − gated hit`, already computed for `can_allocate`, memoised by `ATOM_PREFIX_WALK_MEMO`. Use classes (≤ `ATOM_PREFILL_CHEAP_TOKENS`, default 16384) with FCFS inside each class, plus an aging bound (`ATOM_PREFILL_MAX_BYPASS_S`) so large requests cannot starve.
   - Replace the head-of-line `break` with "skip and try the next" for budget and allocation misses.
   - Flag `ATOM_PREFILL_ORDER=fcfs|cheap_first`, default fcfs. SGLang's `--schedule-policy lpm` and vLLM's priority scheduling are the precedent.
   - Expected: −7 s mean TTFT on today's config; about −1 s once #1 or #5 is in.
7. Lower priority: a per-session "parked" hint from the router (`X-Session-ID`, dp_sticky) to pin the live anchor and prefix of sessions with an outstanding turn. Only needed if #5 proves insufficient at higher concurrency.

## Data caveats

- Timestamps in the prefill log have 1-s resolution, and "last chunk" means scheduled, not completed. Interval cache stats are per 100 requests, so the window edges are approximate (±1 point).
- R1 and R2 differ in AL (real vs synthetic) and in the GEMM tune, so compare reuse shares, not absolute TTFT.
- The decomposition attributes misses by aggregate counters. Per-request checkpoint-vs-KV attribution is not logged at INFO.

## Addendum (evening): code for recommendations 5 and 6, and re-projected scenarios

**Code.** Branch `infx/k31-dspark-ep-prefill-sched`, worktree `scratch/ep-main-pp-sched`, stacked on `infx/k31-dspark-ep-prefill-mla` (66705fca1). Both flags are off by default.

| Commit | Change | Tests |
|---|---|---|
| `b79a25533` | `ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE=1`. On an image's first restore, `PageUnitCheckpointStore.begin_restore` moves it to the LRU head (`move_to_end(last=False)`). A second restore still refreshes it to MRU. The flag takes precedence over `ATOM_STATE_CHECKPOINT_REFRESH_FIRST_RESTORE`. | `tests/test_state_checkpoint.py::TestDemoteFirstRestore`, 7 tests. Includes the idle-session scenario, parametrised: with the flag off, the idle session's unread anchor is evicted; with it on, the anchor survives. |
| `f0e5e6b73` | `ATOM_PREFILL_ORDER=cheap_first`, with knobs `ATOM_PREFILL_CHEAP_TOKENS` (16384), `ATOM_PREFILL_MAX_BYPASS_S` (30) and `ATOM_PREFILL_CHEAP_SCAN` (64). In phase 2 of `Scheduler._schedule`, the first SCAN waiting requests are stable-partitioned into cheap and large. "Uncached" is measured with the memoised `can_allocate_memoized` probe. A large fresh request that the budget (no chunk) or the pool cannot take is set aside instead of hitting `break`, and goes back to the head after admission. A request that holds blocks, or has waited longer than the aging bound, is never passed. | `tests/test_scheduler.py::TestCheapFirstOrder`, 8 tests: default, bad value, FCFS head-of-line, cheap ahead, order within class, class by uncached tokens, aging, pool-refused head passed. |

The overlay is `src/overlay-k31-prefill-dspark-full`: 16 files over the image commit e0511571f, containing the DSA, MLA plan, demote and cheap_first changes.

**Projections.** These come from a model of both caches, `scratch/prefix_analysis/storesim.py`:
- KV is LRU per conversation prefix, sized by the pool.
- The store is LRU per anchor: S/1.08 images (the measured images per request), optionally with demote. An anchor is orphaned when its KV is evicted.
- A turn either hits fully or recomputes from 0.

The model is calibrated on the measured runs: R2 17.7% vs 18.4% measured, R1 16.8% vs 16.5%. The computed tokens then go through the step-level replay of ATOM's scheduler (`sim_atom.py`, 44k tok/s).

Mean TTFT is estimated as 3.9 s (the measured time outside the prefill) plus the replayed prefill residence, scaled by 11.7/12.9 (the measured-to-replayed ratio of today's FCFS run). The closed-loop rate is estimated as 64 / (44.4 s − ΔTTFT). Pool sizes below are for the balanced split (232,271 blocks without the store, 119.2 blocks per slot).

| Scenario (balanced split, no CPU tier) | KV pool (blocks) | Computed / prompt tokens | Prefill residence mean / p99 | Mean TTFT | Req/s (C=64) |
|---|---|---|---|---|---|
| Today: slots 250, FCFS (measured) | 202,471 | 18.4% | 11.7 s / 208 s | 15.6 s | 1.44 |
| cheap_first only (aging 30 s) | 202,471 | 18.4% | 7.7 / 172 s | ~10.9 s | ~1.61 (+12%) |
| cheap_first only (aging 120 s) | 202,471 | 18.4% | 5.7 / 107 s | ~9.1 s | ~1.69 (+17%) |
| slots 600, FCFS | 160,751 | 6.4% | 1.1 / 18 s | ~4.9 s | ~1.90 (+32%) |
| slots 600 + cheap_first | 160,751 | 6.4% | 0.8 / 16 s | ~4.6 s | ~1.92 |
| demote, slots 250, FCFS | 202,471 | 4.6% | 0.4 / 4.7 s | ~4.3 s | ~1.93 (+34%) |
| demote, slots 250 + cheap_first | 202,471 | 4.6% | 0.3 / 3.8 s | ~4.2 s | ~1.94 |
| demote, slots 350 | 190,551 | 4.5% | 0.4 / 4.6 s | ~4.3 s | ~1.93 |
| Floor (P/D ceiling, no misses) | – | 4.3% | 0.3 s | ~4.2 s | – |

**Reading.**
- Demote gets essentially all of the reuse back without spending KV. With it in, cheap_first only trims the remaining tail.
- cheap_first only matters while recomputes are common. A longer aging bound (120 s) roughly doubles its gain on today's config.
- At about 1.93 req/s the prefill load is about 10k tok/s (about 23% busy), so the next limits are the ~4 s outside the prefill and the decodes. Decodes would see about +34% load; today they run at most about 5 requests each.
- The replay is open-loop, so this underestimates the gain: a faster closed loop also shortens idle gaps, which improves retention further.

**Next run.** Mount the overlay and add `ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE=1` on top of the R2 config. A second arm adds `ATOM_PREFILL_ORDER=cheap_first ATOM_PREFILL_MAX_BYPASS_S=120`. Gates:
- `[Checkpoint Fates]` evicted ≪ kept.
- Profiling `Lost-to-checkpoint` below 2%.
- Prefill computed share below 7%.
- GSM8K gate unchanged. Neither flag changes numerics; they only change which tokens are recomputed and in what order.
