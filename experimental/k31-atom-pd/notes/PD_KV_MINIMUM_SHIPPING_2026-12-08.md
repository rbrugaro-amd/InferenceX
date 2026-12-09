# P/D "send the minimum": what our K3.1 PP8 -> DP16 setup ships per turn (G11), 2026-12-08

Code reading and log/metrics analysis only. No GPU runs, nothing written in the endpoints paths.
Trees: prefill `scratch/ep-main-pp` (branch infx/k31-dspark-ep-prefill, HEAD 23e424bc5; the Store runs mount
`src/overlay-k31-prefill-dspark-store` = infx/k31-dspark-ep-prefill-store 1b15228e over e0511571f) and decode `scratch/ep-dp16`
(branch infx/k31-dspark-ep-decode, HEAD 16094fc08; overlay `src/overlay-k31-decode-dspark`, its `mooncake_connector.py` and `types.py`
are byte-identical to the tree, md5 checked). Runs: `runs/20261208T1018Z_k31-1p8store-1d16-dspark-c64-realal-prof-v2` (= "v2") and
`runs/20261208T1640Z_k31-1p8bal-g9-1d16-dspark-c64` (= "g9", finished 17:32 UTC). Reproduce the numbers with
`scratch/kv_minimum/measure_kv_minimum.sh <run_dir>` (grep/awk only, safe on the login node).

## TL;DR

1. **No, we do not ship the whole prompt.** Suffix-only receive plus whole-state receive (endpoints 0028 + the PP fix 0025/0021) is
   in both trees and **active** for our config. The decode works out how many prefix blocks it already holds and asks each PP stage
   for only the blocks past that point. The KDA state and the DSpark ring travel whole every turn. The DSA indexer cache is paged
   and goes with the suffix like the MLA KV.
2. **Evidence from the logs**: every decode `[Cache Stats Interval]` line in both runs (38 intervals, 3,800 requests) shows
   `Hit == Compressed-hit` and `Lost-to-checkpoint: 0.00%`. Without whole-state receive this is ~76-99% lost, which was the
   11-28 regression signature. There are 0 "PD incremental transfer disabled" lines, 0 "cannot be sliced", 0 receive failures.
   Mean per request: prompt 114k / 139k tokens, held on the decode 100k / 123k, **received 13.6k / 15.4k tokens (11-12%)**.
3. **The G11 "KV arrival delay" (p50 6-8 s, p90 15-32 s, max ~190 s) comes from how the dashboard estimates it. Transfers are
   not that slow.** The decode's own Prometheus histogram `atom:pd_kv_transfer_seconds` (in the aiperf `server_metrics_export.csv`
   of both runs, DP ranks 0-7) puts **every one of ~1,650 transfers under 0.5 s, mean 0.19-0.23 s, about 50% under 0.2 s**.
   The decode's 30-s stall watch never fired either, against an estimated p90 of 32 s. Decode receipt -> first forward
   (`atom:request_queue_time_seconds`) is p50 1.2-1.9 s, and only ~0.2 s of that is KV. The latency is on the prefill side: prefill
   queue avg 11-12 s, p90 18-37 s, p99 170-207 s.
4. **Nothing needs porting to get "send the minimum".** What is left: (a) fix the dashboard so it reads the real metrics; (b) add
   per-request receive accounting (blocks skipped and received, state bytes); (c) port the consumer-side geometry guard from
   0021/0025 to the decode tree as hygiene; (d) optional: trim the state transfer from the whole slot (366 MiB) to the resume image
   (262 MiB). Item (d) is not worth it at 0.2 s per transfer.
5. **Decode host tier (endpoints tier60k)**: it is already in our decode tree but switched off (`ATOM_KV_HOST_TIER_BLOCKS=0`). It
   does nothing at C=64, where decode KV is 6-15% used and nothing is evicted. It starts to matter only when a DP16 decode evicts
   live prefixes, roughly C ≈ 400+ at ~140k-token contexts, and only after the prefill stops being the bottleneck.

## Q1. What is transferred per request, and is there a negotiation?

### Flow (code)

The router (atomesh, `dp_sticky` on X-Session-ID for both roles) sends the request to the prefill. When the prefill finishes, the
router forwards `kv_transfer_params` to the decode. The decode then pulls by sending one write request to every PP stage; each stage
RDMA-writes into the decode. The prefill's compute is not affected: it computes its own suffix against its own prefix cache. The
negotiation only decides what moves.

1. **Producer offer (prefill, PP8).** In `ep-main-pp/atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py:764`
   `request_finished`, the request's `kv_transfer_params_output` carries `remote_block_ids` (the prompt pages,
   `_prompt_block_ids`), `block_size=128`, `dcp_size=1`, `remote_pp_size=8`, the final state slot, and
   **`STATE_IN_SLOTS_PARAM: True` (line 860)**. This line is endpoints patch **0025** (`e0511571f`,
   "0025-k3pd-0113-pd-pp-producer-whole-state", the same diff as main-ar 0021). Before it, a PP producer advertised
   `self.pp_size == 1`, i.e. False. The decode tree still has the old `pp_size == 1` at line 853, but that is producer-only code
   and our decode never acts as a producer.
2. **Decode admission (DP16, per DP rank).** `ep-dp16/atom/model_engine/block_manager.py:1351` calls
   `receives_whole_state(seq)` (`:1763`, `has_per_req_cache and do_remote_prefill and state_in_slots`). When it is true the KDA
   checkpoint gate (`_gated_hit`/`_replay_hit`) is skipped and `num_cached_blocks = compressed_hit`: the whole local prefix hit is
   reused even though the decode never files a KDA checkpoint. This is endpoints **0028** (`10b84017b`, "k3pd series:
   0028-pd-decode-prefix-reuse"; also `5bb79da60` = 0002 in the prefill tree). The decode block manager comes from the image (not
   overlaid), and the tree matches it: `git diff 82d1400bf HEAD -- block_manager.py` is empty.
3. **"I hold N blocks".** `ep-dp16/.../mooncake_connector.py:656` `update_state_after_alloc` -> `_receive_prefix` (`:496`)
   returns `(seq.num_cached_tokens // 128, factor)` when `state_in_slots` is set, and otherwise `(0, factor)`, which means a full
   transfer. The result is stored as `params["num_computed_blocks"]`.
4. **Pre-sliced write request to all 8 stages.** `start_load_kv` (`:1911`, slicing at `:2040-2055`) computes
   `dst_block_ids = local[off:]` and `src_block_ids = remote[off:]`. It sends the same request (plus `dst_slot_index`, ring ids and
   region maps) to every PP stage. On the producer (`ep-main-pp/...:2709-2745`, "PP src arrives pre-sliced") each stage uses those
   ids as given and checks `len(dst) == ceil(len(src)/skip)`.
5. **What each stage writes** (`_execute_block_slot_transfer`, `ep-main-pp/...:3981`):
   * **Phase 1, PAGE regions, suffix only.** Our decode registers 48 block regions (`Mooncake KV registration complete ...
     block_regions=48`): 24 MLA KV regions and 24 **DSA indexer** regions (`aiter_mla.py` publishes one `INDEX_CACHE_ROLE` page
     region per layer; G1 commit 57e9b408f only fixed their PP placement). The indexer is paged, so it follows the same delta.
     Decode `block_bytes=2,211,840` per 128-token block, so at most ~17.3 KB/token.
   * **Phase 2a, SLOT regions, whole** (`:4268`). For each registered slot region the stage writes `src_slot * bps -> dst_slot *
     bps`, a whole slot per region. That covers the 69 KDA layers' conv + SSM state and, on the last stage only, the **DSpark window
     ring** planes and tag (ring as `per_request_state`, commits 21626d2e2 / ac49481fe; layout string
     `order=conv-all-layers,ssm-all-layers,dspark-ring-kv-all-layers,dspark-ring-tag ... window:2048`). Decode startup reports
     `slot_bytes=383,510,912` (366 MiB) and `image_bytes=274,956,800` (262 MiB, 71.7% of the slot). The P/D slot write moves the
     whole slot. My estimate from the layout string accounts for ~297 MB (KDA ~253 MB + ring ~45 MB); the rest is spec-decode rows
     or padding, still to confirm.
   * The C4 readiness gate from 0025 (`kv_cache_ready_event.synchronize()`, `ep-main-pp/...:2819`) is present.
6. **Consumer guard (0021/0025 consumer half).** The prefill tree has `receives_suffix_and_state()` (`:535`) and the "withdraw the
   whole-state offer when the pages cannot be sliced" branch in `get_num_new_matched_tokens` (`:554-578`). **The decode tree does
   not.** For our geometry (P 128/dcp1, D 128/dcp1) `_remote_page_geometry` always succeeds, so this is hygiene. If the page
   geometry ever differs, though, the decode tree would keep `receives_whole_state=True` in the block manager while
   `_receive_prefix` falls back to a full transfer, and that full transfer would write over the shared prefix blocks.

### Are the endpoints patches present and active?

| endpoints item | prefill tree (ep-main-pp) | decode tree (ep-dp16) | active for our config? |
|---|---|---|---|
| 0028 decode prefix reuse / `receives_whole_state` (#3604 equivalent, "suffix-only receive") | yes, `5bb79da60` (main-pp 0002) | yes, `10b84017b` | **yes**: Hit = Compressed-hit, LTC 0 % in 38/38 intervals |
| 0025 / main-ar 0021, PP producer advertises whole state (+ C4 gate) | yes, `e0511571f`; line 860 `True` | n/a (decode is not a producer) | **yes**: without it LTC would be ~76-99 % |
| 0021 consumer guard (`receives_suffix_and_state`, offer withdrawal) | yes (unused there) | **missing** | not needed for 128/1 -> 128/1; port as hygiene |
| decode host tier v2 (8 patches, `ATOM_KV_HOST_TIER_*`) | n/a | yes, `47ac5f109..70dffb4d8`, files in the overlay | **off** (`ATOM_KV_HOST_TIER_BLOCKS=0` in decode env) |
| session moves between DP ranks (`d652d4014`) | n/a | yes | off (`--dp-session-move-margin` unset, strict affinity); a moved session would receive its whole prompt |

Under our K3.1 additions: G1 (indexer under PP) keeps the indexer as paged regions, so it is sliced. The ring (G5) lives in the
KDA slot, so it moves whole. Both paths take part in the same write request, and the GPU runs show no failures.

The endpoints saw the same thing on 11-25 (STATE.md: "#3604 suffix-only receive is ALREADY BAKED in both images ... turns 2/3
receive 2 of 8-11 blocks ... dashboard 'bytes moved' panel overstates ~4x").

## Q2. Measurements from the logs

### Per request: prompt vs held prefix vs received (decode `[Cache Stats Interval]`, both decode nodes)

| run | requests in intervals | mean prompt | mean held on D (skipped) | mean received suffix | KV suffix (17,280 B/tok) | if full prompt |
|---|---|---|---|---|---|---|
| v2 (Store prefill) | 2,000 | 113,862 | 100,306 | 13,555 (11.9 %) | ~223 MiB | ~1,876 MiB |
| g9 (balanced PP) | 1,800 | 138,614 | 123,202 | 15,412 (11.1 %) | ~254 MiB | ~2,284 MiB |

Add the whole state slot: ~366 MiB per request (262 MiB if only the image were sent). So the **mean is ~0.57-0.6 GiB per
request, not the dashboard's 1.6 GiB**. The mean suffix is pulled up by first turns. Prefill `atom:prefill_request_tokens`
(computed tokens per request) has p50 2.0-2.1k, p90 35k, p99 345-414k. **For a median turn the state (366 MiB) is about 10x the KV
suffix (~35 MiB).** Decode arrival prompt sizes: p50 77k / 93k, p90 286k / 329k, max 746k tokens.

Per-request skipped/received block counts are only logged at DEBUG (`[SCHEDULER-CONSUMER] Queued req ... (%d blocks, %d locally
cached ...)`, `[PRODUCER] block RDMA ... total_bytes`), so the table above is from the decode's aggregate counters.

### Where the time goes (server-side Prometheus histograms; aiperf scraped decode DP ranks 0-7 only; percentiles are bucket estimates)

| segment | metric | v2 | g9 |
|---|---|---|---|
| router TTFT | `mesh_router_ttft_seconds` | avg 17.3, p50 5.2, p90 42.5, p99 173 s | avg 15.5, p50 5.3, p90 25.7, p99 205 s |
| prefill arrival -> first token (incl. queue) | prefill `atom:time_to_first_token_seconds` | avg 14.5, p50 2.3, p90 41.2, p99 166 s | avg 13.5, p50 2.7, p90 23.6, p99 202 s |
| prefill queue | prefill `atom:request_queue_time_seconds` | avg 12.1, p50 0.12, p90 36.6, p99 171 s | avg 11.1, p50 0.32, p90 18.0, p99 207 s |
| prefill done -> decode arrival (router hand-off, 3 tokenizations of a ~100k prompt) | dashboard pairing, 1-s log resolution | p50 3.0, p90 4.0 s | (similar) |
| decode receipt -> first forward (admission + KV) | decode `atom:request_queue_time_seconds` (per rank) | avg 1.6-3.3, p50 1.2-1.9, p90 2.2-6.8 s | avg 1.5-2.0, p50 1.2-1.5, p90 2.3-4.1 s |
| **decode KV load (park -> all stages done, incl. dispatch/handshake/notify)** | decode `atom:pd_kv_transfer_seconds` | **avg 0.19-0.23 s, all 736 < 0.5 s** | **avg 0.20-0.21 s; 57% ≤ 0.2 s, 928 of 929 ≤ 0.5 s, all ≤ 1 s** |
| decode arrival -> first output | decode `atom:time_to_first_token_seconds` | avg 2.7, p50 1.6, p90 6.3 s | avg 2.0, p50 1.5, p90 3.7 s |

Cross-checks:

* Little's law on decode `Engine NNN ... Waiting:` lines (10-s cadence, all 16 ranks): sum(waiting) x 10 s / decode arrivals =
  **1.27 s (v2) / 1.16 s (g9)** mean wait per request at the decode, consistent with the queue-time histogram.
* `[CONSUMER] req N has waited 30s for its producer ranks` (`PD_RECV_STALL_LOG_S=30`) appeared **0** times in both runs, against
  the estimator's p90 32 s and max 193 s.

**Why the dashboard says 6-8 s** (`src/tools/visualize_atom_logs_PD.py`, `estimate_transfers`, lines 571-615):

* It infers "landed" from a FIFO over `PD backpressure: parked=` lines. Those are logged only every 1,000 scheduler ticks and only
  while parked > 0, so there are 2 such lines in the whole v2 decode0 log.
* Otherwise it uses `Waiting == 0` samples of a single "primary" engine (Engine 000). Those come at 10-s cadence and are suppressed
  when the engine is idle.
* So for a 16-rank decode, "land" becomes "the next time DP rank 0 printed Waiting: 0". The p50 of 6-8 s is mostly half a 10-20 s
  sampling gap, and the long tail comes from gaps in rank 0's lines.
* The bytes estimate assumes the full prompt, 25 MLA layers (K3.1 has 24) and no indexer, and counts one PP stage's 34.92 MiB
  state image x TP=1 instead of the ~366 MiB slot.

**Where the decode-side ~1.2-1.5 s p50 goes:** KV is ~0.2 s. The remaining ~1-1.3 s is decode admission before the request is
parked. Candidates: the `PrefillDelayer` (`admit_policy='interval'`, `cost_gate=True`, `ttft_max_ticks=200`), DP lockstep, and
`max_num_seqs=8` per rank. This is a separate item from G11, and smaller than the prefill queue.

## Q3. Plan

Suffix-only and whole-state receive are already live, so there is nothing to port in order to stop shipping whole prompts. The
items below are what is left. They are ordered by value for us.

| # | item | files / functions | effort | risk with PP8 -> DP16 / indexer / KDA / ring |
|---|---|---|---|---|
| A | **Fix the G11 measurement.** Read the real histograms (`atom:pd_kv_transfer_seconds`, `request_queue_time_seconds`, both TTFTs) from `results/*/aiperf_artifacts/server_metrics_export.{csv,json}` or a live `/metrics` scrape of every decode node (aiperf scrapes only the first decode host; add the second one). Bytes come from `[Cache Stats Interval]` (cached vs total) x 17,280 B/token + slot_bytes per request. Relabel the FIFO estimate as "upper bound, sampling-limited". | `src/tools/visualize_atom_logs_PD.py` (`estimate_transfers`, `kv_bytes`, constants `MLA_LAYERS=25`, `DEFAULT_STATE_MIB`) | 0.5 day | none (tool only) |
| B | **Per-request receive accounting** on the consumer: histograms `atom:pd_kv_received_blocks`, `atom:pd_kv_skipped_blocks`, `atom:pd_state_bytes` (+ an INFO line every N requests) | decode `mooncake_connector.py` `update_state_after_alloc` (has `num_computed_blocks`, `len(block_table)`) and `start_load_kv` (has `off`, `len(dst_block_ids)`, slot bps sum); `atom/metrics/scheduler.py` next to `pd_transfer` | 0.5-1 day incl. tests | none functionally. Under DP16 each rank exports its own series (label `dp_rank`). Count blocks per request, not per stage (8 stages get the same request). |
| C | **Port the consumer guard** from 0021/0025 into the decode tree: `receives_suffix_and_state()` + the offer withdrawal in `get_num_new_matched_tokens`, plus the 3 tests (`test_whole_state_offer_survives_admission_when_the_pages_slice`, `..._is_withdrawn_when_the_pages_cannot_be_sliced`, `test_a_producer_without_the_offer_is_left_alone_at_admission`) | decode `mooncake_connector.py` (cherry-pick the consumer hunks of `e0511571f` from ep-main-pp), `tests/test_pd_pp.py`; regenerate the overlay + BASE_MD5 | 2-3 h | low. Protects against a future page-size or DCP change (e.g. a block-size A/B), where a full transfer would currently overwrite shared prefix blocks. |
| D | (optional) **Send the resume image, not the whole slot**: limit the Phase-2a slot write to the bytes a resumer reads (`PagedStateCheckpointSpec.image_bytes`, per region) | producer `_execute_block_slot_transfer` Phase 2a (`ep-main-pp/...:4268`), the slot-region list in `kimi_mla_gdn_attn.py` (`state_slot_regions`, `_ring_slot_tp_segments`), `page_unit_checkpoint.py` | 2-4 days + GPU validation | **medium-high**. The regions and rows a resumer skips under spec decode (`spec=4, carry=all`) have to be exact for KDA conv/SSM and for the ring tag. The ring is only on PP stage 7 and must still land; TP-segment splitting has to stay consistent (consumer TP is a multiple of producer TP). Gain ~100 MiB/request, i.e. maybe ~0.03-0.05 s of a 0.2 s transfer. **Not recommended at C=64.** |
| E | (not recommended) **Decode-side state reuse** (don't ship the KDA state when the decode holds the session) | — | weeks | Recurrent state cannot be rolled back. The decode's state includes its own generated output (and K3.1 thinking is stripped from history), so turn N+1 needs a state at the end of prompt N plus a local suffix prefill, i.e. the endpoints' "decode-direct" design (n7_dev/results/dev/DECODE_DIRECT_MULTITURN.md), which the endpoints parked. |

Real levers for TTFT, for comparison: the prefill queue (avg 11-12 s; prefill-bound at C=64) and decode admission (~1-1.3 s p50).

### Test plan

Unit tests run in the container on an allocated node, not on the login node:

* After C: `pytest -q tests/test_pd_pp.py tests/test_state_checkpoint.py` in the decode image with the overlay mounted. Expect the
  3 new tests to pass and `TestPdReceiveWithWholeState` to stay green. Negative control: the new tests on the unpatched decode
  sources must fail, as on 11-28.
* After B: unit test on a fake consumer that the histograms observe `len(local) - off` and `off` once per request, not once per PP
  stage, and that `off == 0` on a geometry fallback.
* After D (only if pursued): extend `tests/test_gdn_state_relocation.py` / `tests/test_dspark_window_ring.py` so that a P/D write of
  image-only bytes restores the same conv/SSM/ring bytes a full-slot write does (byte compare on CPU tensors), including the stage-7
  ring regions under PP8 and the TP-segment split.

Short GPU validation (1P PP8 -> 1D DP16, ~20 min including start, from the existing endpoints-dspark profile):

1. Run C=16 multi-turn (AgentX, real prompts), then a few minutes at C=64. Optionally set the
   `atom.kv_transfer.disaggregation.mooncake` logger to DEBUG on one decode rank to capture
   `[SCHEDULER-CONSUMER] Queued req ... locally cached` and `[PRODUCER] block RDMA ... total_bytes`.
2. Pass criteria:
   * `Hit == Compressed-hit` and `Lost-to-checkpoint 0.00%`.
   * 0 "incremental disabled" / "cannot be sliced" lines.
   * With B: received blocks = ceil(prompt/128) - held for turn >= 2.
   * `pd_kv_transfer_seconds` p99 < 0.5 s.
   * GSM8K unchanged (0.9925).
   * Determinism probe: the same 3-turn conversation at T=0, once sticky (prefix held) and once with a fresh session ID forced onto
      another DP rank (full receive). Turn-3 outputs must match token for token, which checks the suffix + whole-state path
      including the ring.
3. For D: also compare AL (DSpark acceptance) between the full-slot and image-only builds over the same prompts. A broken ring or
   KDA restore shows up as an AL drop before it shows up in accuracy.

## Q4. The endpoints decode host tier and whether it matters for us

Design (n7 `results/DECODE_HOST_TIER_DESIGN.md`, STATE.md 11-30 to 12-01; code already in our decode tree, commits `47ac5f109..70dffb4d8`):

* **Problem it solves.** With suffix-only receive, a turn whose prefix was evicted from the decode pool receives the whole prompt
  again. At 2P/2D C640 that happened at ~0.75-0.84 pool fill and made the decode thrash.
* **Mechanism.** `HostTierBlockPool(BlockPool)` on the consumer (`make_block_pool` when `ATOM_KV_HOST_TIER_BLOCKS > 0`):
  * When the last holder of a hashed block releases it, the block is copied out to a pageable host arena, one row per block
    (`HostTierWorker` per rank, `_COPY_THREADS` threads, pinned staging).
  * On admission, the block manager's `fetch_async` / `poll_fetches` / `shared_prefix_pending` seam copies the leading run of the
    chain back to HBM. Tier-held blocks count in the held-prefix answer, so the decode loads `[0, M)` locally and receives only
    `[M, N)` + state.
  * v2 fixes: a fetch admits only when the whole request fits, copies-in are capped at pool/8, landed blocks are held for their
    request, and there are whole-block host rows (load 10-33 GiB/s, save 3-8 GiB/s).
  * Host cost: 60k blocks x 2.14 MB = 128 GB/rank.
* **Results.**
  * 1P/1D C320: decode hit held at 88-98% vs 45-55% without it, but no throughput gain because the prefill collapsed (the stage-7
    CPU pool).
  * With the prefill bytes split it set the 1P/1D C320 record (4,358 tok/s) and the 2P/2D C640 tier60k records (8.5-8.7k).
  * The 2P/1D(16) DP16 run (7,018) had no host tier, and the tier has never run on DP16.
* **For us at C=64: no effect.**
  * Decode KV usage is 6-15% (peak 31% on one rank) and Lost-to-checkpoint is 0, so the pool never evicts a live prefix.
  * The tier would cost host RAM (with our 2.21 MB block, 60k blocks = 133 GB/rank, ~1 TB/node) plus a save copy for every
    released block, for zero fetches.
  * We are prefill-bound.
* **When it would matter.**
  * Per DP rank the pool is 39.5k blocks = 5.06M tokens. Eviction of live prefixes starts at ~0.75-0.84 fill, i.e. ~27-30
    conversations per rank at ~140k mean context, so roughly C ≈ 430-480 per DP16 decode. It comes earlier with the long-context
    tail (p90 ~300k, max 746k) and with idle conversations' retained prefixes.
  * `max_num_seqs=8` per rank already caps running requests at 128 per decode.
  * So the tier is a lever only for C in the hundreds, and only once the prefill keeps up.
  * Before relying on it under DP16, check that the per-rank tier and the idle-tick dispatch (`dispatches_idle_work`) behave under
    DP lockstep and dummy steps (untested).

## Update 2026-12-09: dashboard fixed (plan item A)

`src/tools/visualize_atom_logs_PD.py` (old copy: `.bak-20261209`; patch script `scratch/kv_minimum/patch_viz_kv.py`) now reads the
measured histograms from `<run>/results/**/server_metrics_export.csv` (+ 1-s timeslices streamed from the .json) and computes bytes as
suffix-only + whole state slot; the FIFO "arrival -> landed" estimate is gone. Corrected 1640Z numbers (decode0, DP ranks 0-7, n=929):
KV load mean 0.208 s, buckets <=0.2 s 57.1%, <=0.5 s 99.9%, <=1 s 100%; decode queue (receipt -> first forward, incl. KV) mean 1.88 s;
bytes 618 MiB/request mean (suffix KV 252 MiB + slot 366 MiB), 0.82 GB/s. Correction to the table above: one g9 transfer fell in (0.5, 1] s.
