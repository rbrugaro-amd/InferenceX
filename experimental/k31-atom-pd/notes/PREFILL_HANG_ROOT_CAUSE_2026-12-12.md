# TP8/DCP8 prefill hang: root-cause analysis (2026-12-12, desk only)

Scope: the four prefill stalls in R12b, D1, D1b and R13, analysed from the R13 NCCL flight-recorder dumps, the prefill logs
of R5 to R13, and the prefill sources (`src/atom-k31-tp8-prefill-r6-4372` for R13, `-r5` for the others; aiter overlay
`src/aiter-qr-rs-ag`; aiter base `b1bf2baa8` for the custom-all-reduce kernels).

Tags: [M] measured, [R] read in source, [I] inferred.

## 0. Summary

### What the dumps settle
- **No rank diverged at the NCCL level** [M].
  - All 8 ranks have byte-identical op, size, dtype, PG and order over the last 2,000 collectives (seq 251901-253900).
  - All 8 report the same state: completed through 253701, enqueued through 253900.
  - The host thread of every rank enqueued the rest of the hung forward, up to the postprocess `broadcast` (253900).
- So the hang is on the GPU, in a stretch of the forward that NCCL does not see. It is not a mis-ordered or mis-sized
  NCCL collective, and not a host deadlock.
- The hung forward is the step whose `STEP-PROF` was the last one printed: the 11-request, 16,311-token step 3221 [M].
  - It is not the 8-request batch scheduled after it.
  - The 2026-12-12 notes (D1_GAP §1.1) named the next scheduled batch in every run. Corrected in §2.

### Where each run stopped [M/I]

| run | where it stopped | custom IPC collectives in the gap |
|---|---|---|
| R13 | MLA layer 28 (the 7th MLA layer), first indexer key gather | yes, about 24 |
| R12b | MLA layer 76 (the 19th), first indexer key gather | yes, the same kind |
| D1 | MLA layer 68 (the 17th), the q-heads gather right after the indexer | none |

- **R13 (from the dump) [M]:** the gap runs from layer 24's DCP all-to-all (done) to layer 28's first key gather
  (never done).
  - It holds MoE 24, KDA 25-27 and their MoEs, and layer 28's AttnRes and indexer front.
  - It holds no NCCL op. It holds about 24 custom IPC collectives: fly INT8 reduce-scatters and aiter CA
    `all_gatherv` (`ca_v`).
- **R12b [I]:** the same kind of gap. The position follows from the enqueued-after-hung op count (arithmetic).
- **D1 [I]:** stopped between the indexer and the q-heads gather.
  - The gap holds only local kernels: the DCP index filter, the MLA rope + KV-cache write and the q absorb.
  - It holds no collective of any kind.

### What follows [R/M/I]
- **No single kernel explains all three positions** [I].
  - D1's gap holds no custom collective, so "the fly/CA collective deadlocks" cannot explain D1.
  - R13's gap holds no index-filter or MLA-write kernel, so "that local kernel spins" cannot explain R13.
- **Rank-divergent control flow in the row tail is ruled out:**
  - [R] Every row-tail gate reads only shapes that are the same on every rank. Rows are padded to `chunk` on every
    rank, and the row tail is only taken at 4,096 tokens or more, so no rank has zero rows.
  - [R] The CA barriers are monotonic, with start and end syncs. The Lamport codecs escape the sentinel.
  - [M] Over the whole R13 run, each row-tail (op, path, shape, dtype) key was logged exactly once per rank (8 times).
    No NCCL or `fly_raw` fallback was ever taken on any rank.

### Batch shape [M]
- All four hung steps:
  - have 5 or more requests;
  - contain only resumed requests (done > 0, no new request);
  - carry 3 or more final chunks.
- But every clean C=64 hour had about 300 such steps without a stall, so the shape is at most a load factor, not the
  trigger.

### The trigger is timing-dependent and appeared with R12 [M/I]
- [M] Same prefill tree, prefill flags and image as R5-R11. D1b has exactly R11's prefill env on R11's node.
- [M] Rate: 0 stalls in 315 min of C=64 1P2D before R12, against 4 in about 236 min since. That is about 0.5 % likely
  by chance.
- [M] What changed on the prefill side is the arrival pattern. Steps with 5 or more final chunks went from
  0.19-0.29 % (R5/R7/R8/R11) to 0.36-0.64 % (R12/R12b/D1/D1b), and to 3.3 % in R13 (16K budget).
- [I] Finals per step set how much side-stream GPU work overlaps the next forward:
  - LMCache saves on the high-priority offload stream;
  - Mooncake send gathers, with per-send `pin_memory()` and H2D index uploads;
  - state relocation;
  - oversize `upload_numpy` pinned staging.
- [M] In R13 the 8 ranks' host threads entered the next step's prep spread over 132 s after the stall (16:56:04 to
  16:58:16). In R12b one rank was 5 s late. That is a host and driver path being blocked, not just a GPU spin.

### Cause (best supported) and fix [I]
- **Cause:** a GPU-side stall on one or more prefill ranks. It is triggered asynchronously by side-stream or driver
  activity that overlaps the forward (copy/SDMA, pinned-memory mapping, high-priority offload stream), not by a fixed
  kernel or a collective-ordering bug.
  - This does not prove it. The dumps carry no per-rank "started" timestamps (`TORCH_NCCL_ENABLE_TIMING` was off) and
    no GPU wave state, so the stuck rank and kernel cannot be named.
- **Unblock now:** benchmark with the R11 decode (`atom-k31-tp8-decode-r4-dsa`, no `ATOM_K3_AKR_*`, no #2604, no
  `GPU_MAX_HW_QUEUES`). That is the only configuration with clean C=64 hours on this prefill tree.
- **Next diagnostic run:** the §6 instrumentation, in particular `TORCH_NCCL_ENABLE_TIMING=1` and a `rocgdb` wave dump
  on stall. It names the stuck rank and kernel in one more hang.
- **Prefill-side guards, in the order to try:** `HSA_ENABLE_SDMA=0`, then `ATOM_OFFLOAD_STREAM_PRIORITY=normal`, then
  `ATOM_K3_ROW_TAIL_COMM=nccl` (§5).

## 1. Flight recorder, R13 (`runs/20261212T1558Z_k31-tp8dcp8-c64-r13-1h/analysis/nccl_trace_rank_{0..7}`)

Parsed with `python3 -I notes/prefill_hang/fr_compare.py <analysis dir>` (plain `pickle`, torch FR v2.10, RCCL 2.27.7).

| item | value |
|---|---|
| PGs | one device PG for TP=DCP (pg_id 2, name "3", ranks 0-7) and the default PG (1 op). Threads `ATOM::TP0..7` only [M] |
| pg_status, all 8 ranks | last_enqueued 253900, last_completed 253701, last_started -1 (timing off) [M] |
| divergence over 251901-253900 | none: profiling_name, PG, input/output sizes and dtypes identical on every rank and seq [M] |
| entry states | 1,801 completed, 199 scheduled on every rank. 253702..253900 are scheduled on all 8 [M] |
| ops in the window | `_all_gather_base` 1,948, `all_to_all` 48, `broadcast` 4: indexer, DCP and postprocess only. No `reduce_scatter`, `all_reduce` or row-tail `all_gather`, so the row tail never fell back to NCCL [M] |

The hung forward, rank 0 (the other ranks are identical):

| seq | op | input | stack (top ATOM frame) | state |
|---|---|---|---|---|
| 253635 | broadcast | [5] int | `model_runner.py:4162 postprocess` (end of step 3220) | completed |
| 253636-253700 | 6 MLA layers × 11 ops (3 indexer passes × {keys u8 `[n,128]`, scales f32 `[n,1]`, selections i32 `[s,2048]`}, q-heads gather, LSE a2a) | | `indexer/score.py:162 _all_gather_slot` ← `:341 _gather_pass_keys` ← `:279 _score_concat_passes`; `dcp_ops.py:151`; `dcp_ops.py:912 cp_lse_a2a` | completed |
| 253701 | all_to_all | [8,16311,12,130] bf16 | `dcp_ops.py:912 cp_lse_a2a` ← `attention_mla.py:1717 _dcp_merge` (**layer 24**, MLA #6) | completed |
| **253702** | _all_gather_base | [108898,128] u8 → [871184,128] | `score.py:162` ← `:341 _gather_pass_keys` ← `indexer_forward.py:377` ← `deepseek_v2.py:1854` ← `kimi_k3/model.py:1260 _gated_core` (**layer 28**, MLA #7, pass 1 keys) | **scheduled, never completed** |
| 253703-253899 | the remaining 17 MLA layers | | | scheduled |
| 253900 | broadcast | [11] int | `model_runner.py:4162 postprocess` (11 requests) | scheduled |

Checks [M]:
- The sizes are this step's.
  - 16,311 query rows; a broadcast of 11.
  - The three passes' key counts sum to 108,898 + 116,118 + 102,100 = 327,116. That is Σ⌈(done+new)/8⌉ over the 11
    requests of `Scheduled prefill batch: 11 reqs, 16311 new tokens (done: [79488 … 71680] …)` (L260474).
- 198 ops after 253702 = 10 (rest of layer 28) + 17 × 11 + 1 broadcast. So 253702 opens the 7th of 24 MLA layers
  (layers 4, 8, …, 92, 93 are MLA; config `linear_attn_config.full_attn_layers`).
- Timing, from rank 0 creation stamps (UTC):
  - forward enqueue 16:56:04.225 to 04.548;
  - 253702 enqueued at 04.294;
  - 253701 completed by about 04.516 (watchdog polling, about 100 ms granularity).
  - The GPU had run 6 MLA layers (24 decoder layers) in about 300 ms, normal speed, then stopped.
- Per-rank completion discovery of the last 70 ops is within the watchdog's polling jitter. No rank lagged before the
  stall.

What runs on the GPU between 253701 and 253702, per rank and in stream order [R] (`kimi_k3/model.py` 2483-2672,
`tp_rows.py`, `tp_row_comm.py`, R13 log L598-L612 for the paths taken):

- **Layer 24 tail:**
  - LSE unpack/combine-quant, then o_proj partial.
  - `rows.scatter(attn_partial)` = **fly INT8 Lamport RS** of [16312, 7168].
  - mlp AttnRes on local rows.
  - Routed front: route + MXFP4 on local rows, then `gather_parts` = **CA `all_gatherv` (ca_v)** of fp4 + top-k + ids
    + e8m0.
  - FP8 MoE input `gather_parts` (**ca_v**).
  - Routed experts (local), then **fly INT8 RS** of [16312, 3584].
  - Up-proj, shared experts, then **fly INT8 RS** of [16312, 7168].
  - Residual hand-off on local rows (84 of 92 hand-offs; no gather).
- **Layers 25, 26, 27 (KDA):**
  - Next-layer AttnRes on local rows, then **ca_v** gather of fp8 + scale.
  - KDA (TP heads, host cu_seqlens, replayssm).
  - o_proj partial, then the same row tail as layer 24.
- **Layer 28 front:**
  - AttnRes rows, then **ca_v**.
  - fused qkv_a, then RMSNorm + quant.
  - Indexer wq_b / wk / weights, index-K cache write.
  - `cp_gather_indexer_k_quant_cache`, then the NCCL gather 253702.

That is 12 fly reduce-scatters plus about 12 CA `all_gatherv`, and none of it is visible to the flight recorder.

## 2. The hung step and position in each run [M; position arithmetic I]

Rule [M, R13 + R12b]: `FWD-PROF fwd=N` reports step N-1's forward when it completes. A stall therefore shows as a
`STEP-PROF step=N` with no `FWD-PROF fwd=N+1` after it. The `Scheduled prefill batch` printed after the last
`STEP-PROF` is the next step, which never started on the GPU.

| run (prefill node) | minutes of steps before the stall | hung step (its `Scheduled prefill batch` line) | NCCL evidence | position |
|---|---|---|---|---|
| R12b (240) | 23:15 → 00:08:11 (53) | 7427: 5 reqs, 8,146 tok, done [202752, 32000, 34816, 262144, 30720], new [1129, 1121, 1751, 2097, 2048] (L434040) | SeqNum 590885 `_ALLGATHER_BASE` NumelIn 9,129,600 = 71,325 × 128 = Σ⌈ctx/8⌉ of this batch (single key pass); 30 ops enqueued after it | 4 + 5×(24−L) + 1 = 30, so L = 19: **first key gather of MLA #19 (layer 76)** |
| D1 (240) | 00:42 → 01:08:29 (26) | 3593: 5 reqs, 8,168 tok, done [100352, 131712, 116736, 162816, 48128] (L125968) | SeqNum 283993 NumelIn 56,457,216 = 8,168 × 12 × 576: the q-heads gather (the key count would be 70,990 × 128); 37 ops after it | 1 + 5×(24−L) + 1 = 37, so L = 17: **q-heads gather of MLA #17 (layer 68)**, right after that layer's indexer |
| D1b (240) | 01:27 → 02:41:01 (73) | 10002: 6 reqs, 8,144 tok, done [98304, 270592, 1024, 182528, 108544, 82944] (L681165) | no watchdog (stopped < 600 s) | unknown |
| R13 (109) | 16:17 → 16:56:04 (39) | 3221: 11 reqs, 16,311 tok (L260474) | full dump, §1 | **first key gather of MLA #7 (layer 28)** |

- Single-pass 8K steps carry 5 NCCL ops per MLA layer: keys, scales, selections, q-heads and a2a. R12b's 71,325-row
  key gather confirms the single pass. Both position equations land on integers, which supports the op model.
- **The positions differ in kind:**
  - R13 and R12b: the gap after a layer's a2a. It holds MoE + KDA + row tail, so fly and CA kernels.
  - D1: the gap between the indexer and the MLA attention of the same layer.
    - Its kernels [R] (`indexer_forward.py` 425-440, `attention_mla.py` 3880-3945, 1820-1834):
      `triton_filter_and_convert_dcp_index_prefill`, the fused rope + MLA KV-cache write and the q absorb bmm. All
      local.
    - The side-stream index exchange is used only when `rows.passes is None`. Here it was not: single pass with keys.

## 3. Rank-divergent control flow: none found

| candidate | finding |
|---|---|
| uneven or zero rows in the row tail | [R] `TpRowShard`: chunk = ⌈T/W⌉. `shard` pads local rows to `chunk`, and every RS input is padded to `chunk·W`. The tail is only taken for T ≥ 4,096 (`_MOE_ROW_SHARD_MIN_TOKENS`, `takes_row_tail`), so no rank has 0 rows. Only the last rank has up to 7 pad rows (R13: 2,038 + 1). Hung steps: T mod 8 = 2, 0, 0, 7; about 50 % of all steps are uneven [M]. Not a property of the hangs. |
| backend choice per rank (fly / ca / ca_v / NCCL) | [R] `_fly_rs_fits`, `_fly_ag_fits`, `should_custom_ag` and `custom_all_gatherv` read only the padded shape, dtype and byte counts, which are equal on all ranks ("every condition reads only what all ranks share"). [M] In R13 each `Kimi-K3 row tail: <op> of <shape> via <path>` key, logged on first use per rank, appears exactly 8 times. No rank ever took a different path. No NCCL fallback (none in the FR either). |
| routed wire / MoE-input FP8 decisions | [R] `_routed_wire_takes(num_tokens)` and `_moe_input_fp8_takes()` are functions of the step's token count and the layer config. They are the same on all ranks. |
| local-rows hand-off (`hands_off_rows`) | [R] Depends on `takes_row_tail(T)` and registered hooks (drafter taps). These are the same on all ranks. |
| fly Lamport sentinel / re-arm | [R] `quick_allreduce_codec.lamport_safe_plane_words`: every plane escapes `0xFFFFFFFF`, and the E5M2 scale tops out at `0x7B`/`0xFB` (NaN and Inf included). RAW gathers use an escape word. One inbox with 3 regions and per-block colours persists across launches. Same grid on every rank (`min(num_tiles, grid)`). |
| CA barriers (aiter `b1bf2baa8` `custom_all_reduce.cuh`) | [R] `start_sync` / `end_sync` use per-block monotonic flags with a `<` test, so a rank that laps another cannot strand it. `allgatherv` has both syncs and sizes its grid "by every rank's row counts, so all ranks launch the same grid". |
| two cross-rank kernels at once on different streams | [R] `ATOM_K3_ROW_TAIL_SHARED_OVERLAP` is off (default 0, unset), so the row tail is serial on the compute stream. All NCCL ops are synchronous: `all_gather_into_tensor` / `all_to_all_single` without `async_op`. The DCP index exchange (alt stream) is unused on these steps. Dual-stream MoE only runs on 1,025-4,095-token steps, and orders its CA all-reduces with `wait_stream`. So no two spinning cross-rank kernels share a GPU. |
| per-rank conditions on finished or deferred requests, offload saves, KV/state checkpoints | [R] The postprocess broadcasts come after the forward. The native-state restore fence (`compute.wait_event`) and the deferred-producer relocation (`main.wait_stream(side)`) sit at step start, before any of the step's NCCL ops. So none can stop the stream mid-forward with earlier collectives complete. LMCache saves and Mooncake sends run on side streams the compute stream never waits on. |

## 4. Batch composition and "why only since R12b"

`Scheduled prefill batch` and `STEP-PROF` over each run (`scratch/hang/batches.py`, `steps.py`) [M]:

| run | steps | mean reqs/step | steps with ≥ 5 reqs | ≥ 5 reqs and ≥ 3 finals | steps with ≥ 5 finals | stall |
|---|---|---|---|---|---|---|
| R5 | 10,691 | 1.74 | 3.3 % | 289 | 21 (0.20 %) | — |
| R7 | 10,868 | 1.82 | 4.1 % | 316 | 21 (0.19 %) | — |
| R8 | 10,863 | 1.83 | 4.0 % | 328 | 32 (0.29 %) | — |
| R11 | 11,014 | 1.87 | 4.2 % | 347 | 27 (0.25 %) | — |
| R12 | 6,086 | 1.64 | 3.0 % | 147 | 30 (0.49 %) | — (45 min) |
| R12b | 7,428 | 1.75 | 4.1 % | 248 | 40 (0.54 %) | yes |
| D1 | 3,594 | 1.50 | 3.8 % | 128 | 23 (0.64 %) | yes |
| D1b | 10,003 | 1.90 | 4.7 % | 356 | 36 (0.36 %) | yes |
| R13 (16K) | 3,222 | 1.97 | 9.6 % | 264 | 106 (3.3 %) | yes |

- **Shared properties of the four hung steps:**
  - 5-11 requests;
  - every request resumed (done ≥ 1,024, no `done 0`);
  - 3-10 final chunks;
  - long contexts (Σ ctx 0.57-2.6 M).
- **Shared properties that do not fit:**
  - Token count mod 8 = 2, 0, 0, 7 and mod 128 is mixed, so these do not match.
  - `fin` (outputs released this step) = 1, 1, 0, 4, so they do not match either.
- **Not a sufficient trigger:** R5-R11 each ran about 300 steps of the same shape cleanly.
- **What did change [M]:**
  - Steps with ≥ 5 final chunks roughly doubled from the R12 era on. Requests reach the prefill in bunches.
  - Mean requests per step and P/D send latency stayed the same: rdma p50 3.7-3.9 ms everywhere, queued and wait p99
    in the same range.
  - The prefill tree, flags, image, aiter overlay and GEMM tables are byte-identical between R11 and D1b. No file in
    those trees changed after 2026-12-11 17:00, and the env diff is empty apart from `ATOM_TORCH_PROFILER_DIR`.
  - The decode tree and its flags are the only constant difference (R12, R12b, D1, D1b, R13 against R5-R11).
- **Statistics [I]:**
  - Before R12: 0 stalls in 315 min of C=64 1P2D (R5, R7, R8, R11; nodes 168 and 240).
  - Since: 4 stalls in about 236 min (R12 45, R12b 53, D1 26, D1b 73, R13 39), λ ≈ 1/59 min.
  - P(0 in 315 min | λ) ≈ e^−5.3 ≈ 0.5 %. The regime change is real. Node 240 is excluded by R13 (node 109, 0 ECC
    errors), and R11 was clean on 240.
- **Mechanism linking the decode to a prefill GPU stall [I]:**
  - The decode never touches the prefill's GPU or PGs (D1_GAP §1.3, re-checked: same `kv_transfer` code, the prefill
    pushes).
  - The decode only changes when requests and their next turns arrive. More final chunks per step means more GPU side
    work overlapping the next forward on the same device:
    - LMCache saves: pack + D2H on the **high-priority** offload stream (`ATOM_OFFLOAD_STREAM_PRIORITY=high`);
    - Mooncake send gathers on per-worker streams created on first use, each send doing `host.pin_memory()` + H2D and
      `stream.synchronize()`;
    - deferred-producer state relocation;
    - oversize `upload_numpy` (each call a fresh pinned block).
  - In R13 the stall coincides with LMCache "Failed to allocate memory block" (CPU tier full, 04.18-04.22) and with
    saves of 22 MB and 8.8 MB per rank finishing 20-90 ms before the stall.
  - The host side then shows a driver path blocking:
    - R13: the 8 ranks' next-step `upload_numpy` (pinned alloc, H2D) landed at 16:56:04, :06, :37, :41, :45, :47,
      :54 and 16:58:16. Normally the 8 ranks land within 1 s.
    - R12b: one rank 5 s late.
    - These are pinned-memory and copy paths, not the forward.
  - This fits a per-GPU copy/SDMA or VM-update stall that also blocks a copy or wait in the compute stream. It would
    stop the stream at whatever point the forward is in, which matches three different positions. It does not prove
    it.

## 5. Ranked hypotheses, guards and how each is tested

| # | hypothesis | for | against | guard (smallest first) |
|---|---|---|---|---|
| H1 | Async stall of a prefill GPU's copy/SDMA or VM path, raised by side-stream copy traffic that grows with finals per step | stall at 3 unrelated positions; host pinned-alloc and H2D calls blocked for 2-132 s after it; regime change tracks bunching, not code | no dmesg access (`kern.log` unreadable); no wave dump | `HSA_ENABLE_SDMA=0` on the prefill (copies run as blit kernels; costs some copy overlap). Next: `ATOM_OFFLOAD_STREAM_PRIORITY=normal` |
| H2 | A fly INT8 Lamport RS or CA `all_gatherv` instance that never completes (protocol race under rank skew from side-stream CU contention) | R13 and R12b gaps are full of them (about 24 per gap); skew grows with side load | D1's gap holds none; source review finds the barriers and sentinels sound (§3) | `ATOM_K3_ROW_TAIL_COMM=nccl`: every row-tail collective goes to RCCL and into the flight recorder. Costs the 10-17 % prefill gain from TP8_DCP8_MOE_ROWTAIL_COLLECTIVES §5. Intermediate: `=ca` (drops fly only) |
| H3 | A local kernel with a data-dependent loop (KDA chunk kernels, MoE sorting, indexer top-k, DCP filter) | hung steps share long contexts and many requests | needs a different kernel for D1 and for R13/R12b; no repeat on identical shapes in clean runs | solo replay of the exact batches (§6.3) |
| H4 | Node hardware | — | R13 on node 109 with 0 ECC errors; R11 clean on 240 | — |

**Recommendation:**
1. **To benchmark now:** use the R11 decode: `src/atom-k31-tp8-decode-r4-dsa` without `ATOM_K3_AKR_ATTNRES_AR`,
   `ATOM_K3_AKR_ATTNRES_INPUT`, `ATOM_HIGH_PRIORITY_COMPUTE_STREAM` or `GPU_MAX_HW_QUEUES`.
   - Keep the prefill as R11 or R13. This is the only configuration with clean C=64 hours on this prefill tree, so it
     is the lowest-risk workaround [M/I].
   - It costs the decode's −3.3 % ITL (D1_GAP §2).
   - A clean hour there also confirms that the decode change, through timing, is what raised the rate.
2. **To keep the new decode:** add `HSA_ENABLE_SDMA=0` to the prefill only (H1 guard), with the §6 instrumentation, and
   run 75 min at C=64.
   - Expected under H1: no stall.
   - If it still stalls, the instrumentation names the rank and kernel. Then use `ATOM_K3_ROW_TAIL_COMM=nccl` if it is a
     row-tail kernel (H2), or fix the named kernel (H3).

## 6. How to verify quickly

### 6.1 Instrument the next P/D run (prefill env, zero cost)

```
TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1 TORCH_NCCL_DEBUG_INFO_TEMP_FILE=/logs/nccl_trace_rank_
TORCH_NCCL_ENABLE_TIMING=1   # FR then records per-rank start events
```

- With `TORCH_NCCL_ENABLE_TIMING=1` the first not-completed op shows `scheduled` (never started) on the stuck rank and
  `started` on the 7 that wait in RCCL. That names the rank. The R13 dumps could not, because `last_started` was -1
  everywhere.
- Shorten the watchdog: `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` / `timeout` of 120-180 s.
- Add a stall hook (the container has `SYS_PTRACE`): no new `STEP-PROF` for 60 s triggers, on every rank PID, in this
  order:
  - `py-spy dump --native`;
  - `rocgdb -p <pid> -batch -ex 'info agents' -ex 'info queues' -ex 'info dispatches' -ex 'info threads'`. GPU waves
    still resident, with their kernel names [I: rocgdb attach on gfx950 is untested here];
  - `amd-smi metric --ecc` and the per-process VRAM/GTT use.

### 6.2 Fast A/Bs (P/D, 60-75 min each, prefill on any clean node)

| arm | decode | prefill extra | expect if H1 | expect if H2 |
|---|---|---|---|---|
| A | r4-dsa, R11 flags | R13 prefill | clean | clean, or rare |
| B | r6-hipq + AKR (R13) | + `HSA_ENABLE_SDMA=0` | clean | stalls (stack names fly/CA) |
| C | r6-hipq + AKR (R13) | + `ATOM_K3_ROW_TAIL_COMM=nccl` | stalls (now with an exact RCCL op) | clean |

At about 1 stall per hour, one clean hour is weak evidence (P ≈ 0.37 under the bad rate). Two clean hours, or a C=96
load that raises bunching, are needed before calling an arm fixed.

### 6.3 Solo replay (`notes/tp8dcp8/validate/solo_prefill.sh`, one node, no decode)

- **Exact batches:** with the R13 prefill env, `SERVER_ARGS max-num-batched-tokens=16384`, warm each prefix then send
  the step's requests together:
  - R13 step 3221: 11 requests, done [79488 … 71680], new [130 … 384];
  - R12b step 7427 and D1 step 3593: 8K budget.
  - A stall on the shape alone indicates H3. Expect none [I]: the shape ran cleanly about 300 times per hour before.
- **Sustained bunched load, 60 min:** `PHASES="load@LOAD_CONC=12,LOAD_S=3600"`. The sessions grow 60-200K contexts in
  4-16K turns, so most steps are 5+ resumed requests with several finals. Keep LMCache offload on and the §6.1 env.
  - A stall here, with no Mooncake or decode, puts the trigger inside the prefill node (H1/H2). The dumps then name the
    rank and kernel.
  - No stall in 60 min with the same bunching as R13 points at the P/D send path (Mooncake gathers / pinned staging).
    Repeat with offload saves off to separate the two.

## 7. Files

- `notes/prefill_hang/fr_compare.py`: cross-rank FR comparison (divergence, first incomplete op, per-step segments).
- Analysis scripts used for §2 and §4 (not committed; scratch is ignored): `scratch/hang/batches.py`, `steps.py`,
  `fwdprof.py`, `pdsend.py`.
- Sources read:
  - prefill: `atom/distributed/tp_rows.py`, `tp_row_comm.py`, `atom/models/kimi_k3/model.py` (row tail, `takes_row_tail`,
    `row_sharded_moe`, `attn_res_rows_forward`), `atom/model_ops/indexer/{score,indexer_forward}.py`,
    `attention_mla.py` (`_dcp_sparse_prefill`), `model_runner.py` (`_relocate_behind_final_chunks`),
    `kv_transfer/offload/{dense/connector,mp/native_state_worker}.py`, `mooncake_connector.py` (send gathers),
    `atom/utils/__init__.py` (`upload_numpy`);
  - aiter overlay: `src/aiter-qr-rs-ag` (`quick_rs_ag.py`, `kernels/comm/quick_rs_ag_mesh.py`,
    `quick_allreduce_codec.py`, `custom_all_reduce.py`);
  - aiter base `b1bf2baa8` `csrc/include/custom_all_reduce.cuh` (`start_sync`, `end_sync`, `allgatherv`).

## Soak on node 136 (2026-12-12 18:07-19:15): prefill alone, no P/D -- no hang
runs/20261212T1807Z_k31-tp8-prefill-r6-on16k: R13's prefill (tree r6-4372, 16K budget, reserve 8192, #4372 flags, CPU tier lmcache_offload alone, flight recorder,
no SDMA guard), GSM8K 100 = 1.0000, then a 60-min load at concurrency 12 (validate.sh on16k arm). No stall, no NCCL
watchdog, no pin timeouts [M]. One hour without a hang is weak evidence at ~1 hang/h, but it leans towards a trigger that
needs P/D (KV send / finishing-step work) rather than the prefill forward alone.

## R13-g1 / R13-g1b (HSA_ENABLE_SDMA=0 on the prefill)
- R13-g1 (16K budget): a full clean hour, 0 errors, no pin timeouts [M] (notes/RESULTS_R13G_2026-12-12.md).
- R13-g1b (8K budget, runs/20261212T1951Z_k31-tp8dcp8-c64-r13g1b-1h): at 20:23:37-41, 696 LMCache "Pin timeout ... 302.9 s
  ... forcing unpin" warnings for objects pinned at ~20:18:34 -- **while the prefill kept stepping normally** (~100
  STEP-PROF/min through 20:26) [M]. So leaked LMCache pins occur without a stall; in the hung runs they were a symptom
  that followed the stall, not necessarily its cause. Around 20:18:20-22 the log shows normal 1-4 request batches and
  P/D sends of 3-5 ms; nothing marks the pinning event [M]. Open: which LMCache operation pins ~700 chunks and never
  unpins (a retrieve whose consumer was skipped, e.g. by the #4372 RETAIN_WAITING_PREFIX path, or a save)?
- **R13-g1b hung at 20:26:37** (start of the measured phase; SDMA guard on, 8K budget) -> the SDMA guard is not sufficient.
  Flight recorder with TORCH_NCCL_ENABLE_TIMING [M] (analysis/nccl_trace_rank_*, notes/prefill_hang/fr_compare.py):
  - Hung op SeqNum 216678 = the 1-int step-start `broadcast` (aiter/dist/parallel_state.py:1597), state **scheduled, not
    started, on all 8 ranks**; the previous broadcast 216677 completed on all ranks with **no NCCL op between them**.
  - So no rank mismatch and no slow rank: every rank's NCCL stream is blocked behind GPU work queued after the last
    step that never finishes.
  - The last completed step (2748) was a 1-request, 548-token brand-new request (fwd_ms 1,095 vs ~320 for its
    predecessor); then a 5-request step was scheduled and its opening broadcast never started.
  - [I] The stuck work is post-step side work of a small final step: offload save (LMCache, high-priority offload stream),
    P/D send staging, or state handling -- consistent with R13 (stall inside a forward after 24 custom collectives).
  - The stall hook dumped only the API server and Inductor compile workers (rank processes are titled ATOM::...), and the
    ranks were killed by the 600 s watchdog before a re-dump; fixed for the next run (targets ATOM:: processes, 30 s).
- Next: R13-g2 = g1b + ATOM_OFFLOAD_STREAM_PRIORITY=normal (overrides/nightly-tp8dcp8-1p2d-c64-r13g2.yaml).
- R13-g2 attempt 20:43 (runs/20261212T2043Z_k31-tp8dcp8-c64-r13g2-1h) INVALID: ATOM_OFFLOAD_STREAM_PRIORITY=normal is not an accepted value (default|high), every LMCache save raised; stopped 21:06, relaunched with default.
