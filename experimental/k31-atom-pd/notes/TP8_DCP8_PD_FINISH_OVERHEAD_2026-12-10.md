# TP8/DCP8 prefill "finishing-step overhead" under P/D (Kimi-K3.1, ATOM): diagnosis, fix, A/B (2026-12-10)

Tags: [M] measured here, [R] read in code or logs, [I] inferred.

Setup: 2 nodes on Spur, s0 = 165 (prefill, TP8/DCP8) and s1 = 241 (decode, TP8/DCP8, decode tree `src/atom-k31-tp8-decode-r2b`
with mono). nightly1204 image, prefill env as `nightly-tp8dcp8-1p2d-c64-r2-int8rowtail.yaml` (fly INT8 row tail, shortest-first,
state tier 48), real acceptance (GSM8K gate in every arm), atomesh router. Load: `driver/pdfinish/pdfinish_load.py` through the
router (text prompts, max_tokens 8), per arm:

- short: 2K prompts × 8 in flight;
- mid: 6K × 4;
- long: sessions of 60K-600K context growing by 4-16K per turn, 4 in flight. This phase is AgentX-like: prefix-cached, long context.

Round 2 repeats short at 32 in flight and long at 12 in flight ("saturated", like AgentX's prefill with about 28 waiting).

## TL;DR

1. **Reproduced** [M]: in the long phase, steps with a final chunk take **727 ms** against **349 ms** for middle chunks. The
   0146Z run showed 0.67 vs 0.43 s. With short fresh prompts there is no effect (384 ms per 8K step, GPU idle 8.6 ms).
2. **It is not the P/D send path** [M]:
   - Mooncake transfers take 5-7 ms of RDMA per request on a send thread, with queue wait 0.5-1 ms and prefill-data wait 0 (`[PD-SEND-PROF]`).
   - LMCache request-end saves run on their own threads.
3. **Where the 0.38 s goes** [M]:
   - **(a) Accounting.** A middle chunk never syncs, so its host returns after about 350 ms while its GPU work (470-520 ms at
     150K+ context) runs on into the next step. A final chunk syncs (sampled ids, the undeferred K3 producer), so its wall time
     absorbs that backlog.
     - For one 180K request, the total wall time of its 22 steps (8.60 s) equals their total GPU time (8.59 s).
     - "Finishing steps are slow" is largely where the time is billed, not extra time.
   - **(b) Real GPU starvation: 8.4% of the long phase.**
     - The GPU idles before forwards (10.2 s) and through the host's input preparation after each sync (12.8 s), out of 272 s.
     - The undeferred producer's sampling sync is one of the drains. Two prefill host syncs found in the trace are the others:
       - ReplaySSM `slot_idx[slot_idx >= 0]` in every prefill's metadata preparation: a `nonzero`, 140-144 ms waiting on the backlog.
       - the KDA `cu_seqlens` read-back at the first KDA layer: 74-139 ms on final chunks.
   - **(c) Rank skew.** After a sync, one rank's host ran about 97 ms late in uninstrumented Python (rank 4; rank 6 in another step).
     - Every other rank then waits in the next collective: rank 0 spent 107 ms in a single `qr_all_reduce`.
     - That wait counts as GPU time. It is why a final chunk at 190K shows 616-640 ms of "GPU" against 480-520 ms for a middle chunk.
   - **(d) Multi-request final steps** (2.9 requests at 150-600K on average) pay per-request long-context work plus (c).
     - The probe measured 2 requests at 180K (6K tokens) at 530 ms GPU, against 326 ms for 1 request (3.3K tokens).
4. **Fix 1: deferred output on the K3 producer.** This is the port of ROCm/ATOM #4289 + #4352, flag `ATOM_PD_PRODUCER_DEFER_OUTPUT=1`,
   default off. Results [M]:
   - long: **+5.9%** (13.8 → 14.6K computed tok/s at 4 in flight), **+6.0%** saturated (14.7 → 15.6K);
   - short saturated: **+4.7%** (21.3 → 22.4K);
   - GPU idle in the long phase 10.2 s → 0;
   - final-step wall 727 → 571 ms;
   - GSM8K 0.9925 / 0.9875 (state handoff correct; #4289 had never run on a KDA producer).
   - Caveat: in a closed loop with only 8 short requests in flight, short drops 21.3 → 17.6K, because the handoff lands one
     step later and batches shrink to 5.5K tokens. That does not apply to a saturated prefill.
5. **The two host-sync removals** (`ATOM_REPLAYSSM_HOST_PREFILL_PARK=1`, `ATOM_KDA_HOST_CU_SEQLENS=1`, default off) add to deferral:
   - long **14,941** tok/s, **+8.3%** over base and +2.3% over defer alone;
   - final / middle step 616 / 386 ms;
   - GSM8K 0.9950.
   Alone they are neutral (long 13.9K): the undeferred sampling sync still drains the GPU every final step.
6. **Not recommended:** `ATOM_PD_DEFER_SYNC_SCHEDULE=1` (#4379) gives the idle time back (long 14.0K against 14.6K with defer alone).

## 1. Producer request-finish path: synchronous waits [R/M]

Tree `src/atom-k31-tp8-rowtail-comm` (cf934a683). Prefill = base `EngineCore` loop; connector `multi` = Mooncake producer +
`lmcache_offload`.

| # | where | wait | measured |
|---|---|---|---|
| 1 | runner `postprocess` → `prepare_sampled_ids` (`.tolist()`) | host waits for the whole forward: K3 (KDA, recurrent state) producers run **undeferred** (`scheduler.defers_output`, #2365) | final steps `post_ms` 190-290 ms at long context |
| 2 | `gdn_attn._attach_replayssm` (prefill): `write_pos.index_fill_(0, slot_idx[slot_idx >= 0], -1)` | boolean mask on a device tensor = `nonzero` = host sync on the backlog, **every prefill step** (`ATOM_ENABLE_REPLAYSSM=1`) | `aten::index→nonzero→hipMemcpyWithStream` 140-144 ms in `ATOM::prepare_model` |
| 3 | `kimi_k3` KDA `_run_kda` → `chunk_kimi_delta_attn(cu_seqlens=<device>)` | aiter reads `cu_seqlens` back (`tolist()`) at the first KDA layer; a checkpointing step (final chunks) passes a fresh device `kda_cu` each step | `kda_attention_with_output→_to_copy→hipMemcpyWithStream` 74-139 ms |
| 4 | engine `call_func_with_aggregation("async_proc_aggregation")` | one RPC round trip per step | < 1 ms (`poll_ms`) |
| 5 | runner `_gate_staging_reuse` | depth-1 staging gate | 0.1-0.5 ms (17 ms with #2 removed) |
| 6 | Mooncake send threads (`_execute_transfer`) | `_wait_for_prefill_data`, `batch_transfer_sync_write` | wait 0, RDMA 5-7 ms, off the main thread |
| 7 | LMCache request-end saves | save threads, `producer_fenced` stream wait | off the main thread; they wake on the same events as the main thread (a GIL contender after a sync, [I]) |

Why P1 (standalone) missed it: that server had no producer connector, so it **deferred** output (no #1), and its fresh 2K prompts
make #2 and #3 wait on almost nothing. The as-run eager server with the connector was only profiled on one request.

## 2. Measurements

Profiler: `ATOM_STEP_PROFILE=1` (engine `[STEP-PROF]`, TP0 `[FWD-PROF]` with CUDA-event GPU time / idle-before, `[PD-SEND-PROF]`).
Per-run analysis: `driver/pdfinish/analyze.py` (writes `runs/<run>/bench/analysis.json`); joins with schedule lines:
`notes/pdfinish/join.py`. Torch-profiled probe (`…-prof-1h`, phase `probe`): `notes/pdfinish/probe/` (per-rank breakdowns, comm
attribution `comm.log`, host-op scripts `host_ops.py`, `children.py`, `window.py`, `enclosing.py`).

### 2.1 Long phase, base (`runs/20261210T1011Z_k31-pdfinish-base-1h`)

| | n | wall ms | TP0 GPU ms | prep ms | post (sync) ms |
|---|---|---|---|---|---|
| final-chunk steps | 294 | 727 | 624 | 97 | 278 |
| middle-chunk steps | 168 | 349 | 469 | 60 | — |
| final after final (p50, ≥128K) | 166 | 642 | 602 | 46 | 261 |
| final after mid (p50, ≥128K) | 123 | 754 | 564 | 158 | 259 |

GPU starvation: idle-before 10.2 s + preparation after a sync 12.8 s = **8.4% of 272 s**.

### 2.2 Probe (torch profiler, rank 0 unless noted)

| step | tokens @ context | GPU span | what stands out |
|---|---|---|---|
| middle chunk | 8,192 @ 187K | 395 ms | all-reduce 3 ms, row-tail comm 119 ms |
| final, 1 request | 5,105 @ 192K | 439 ms | one `qr_all_reduce` of **107.5 ms** at the step's start: rank 4 entered 266 ms into its `prepare_model` (97 ms uninstrumented Python after the 140 ms `nonzero` sync), against 158 ms on rank 0; ranks 0-3, 5-7 wait 124-132 ms in all-reduce, rank 4 0.5 ms |
| final, 2 requests | 6,023 @ 182-185K | 494 ms | 65 ms GPU gap; the late rank is 6 (128 ms gap, all-reduce 7 ms) while the others wait 67-96 ms; the KDA `cu_seqlens` sync costs 139 ms on rank 6 |
| final, 1 request | 3,298 @ 182K | 323 ms | < 4,096 tokens: plain all-reduce path, 136 ms of all-reduce (latency-bound, profile note §1.4) |

### 2.3 A/B (computed prompt tok/s from the step lines; client tok/s agrees)

| arm (tree, flags) | short (2K×8) | mid (6K×4) | long (×4) | short sat. (2K×32) | long sat. (×12) | GSM8K | long final / mid step ms |
|---|---|---|---|---|---|---|---|
| base (`step-prof` 6a873257f/92afdf8d1) | 21,318 | 19,735 | 13,795 | 21,340 | 14,714 | 0.9950 / 0.9900 | 727 / 349 |
| **defer** (`pd-finish`, `ATOM_PD_PRODUCER_DEFER_OUTPUT=1`) | 17,609 | 19,919 | **14,606 (+5.9%)** | **22,353 (+4.7%)** | **15,600 (+6.0%)** | 0.9925 / 0.9875 | 571 / 511 |
| defer + sync schedule (#4379) | 17,302 | 19,457 | 13,987 | — | — | 0.9875 | 596 / 534 |
| nosync (host park + host cu_seqlens) | 21,304 | 19,775 | 13,856 | — | — | 0.9925 | 746 / 328 |
| **nosync + defer** (all three flags) | 17,581 | 19,866 | **14,941 (+8.3%)** | — | — | 0.9950 | 616 / 386 |

Run dirs: `runs/20261210T1011Z_k31-pdfinish-base-1h`, `…T1055Z_…-defer-1h`, `…T1130Z_…-defer-sync-1h`,
`…T1201Z_…-prof-1h` (saturated base + probe), `…T1237Z_…-defer-1h` (saturated defer), `…T1305Z_…-nosync-1h`,
`…T1335Z_…-nosync-defer-1h`. Caveat: during the saturated defer arm a stray `grep` of mine ran on s0 for about 15 min (a host-CPU
contender on the prefill node), so those defer numbers are if anything low.

## 3. Branches and commits (rbrugaro-amd/ATOM, pushed, nothing upstream)

`infx/k31-tp8dcp8-pd-finish` (worktree `src/atom-k31-tp8-pd-finish`), off cf934a683:

| commit | change | flag (default) |
|---|---|---|
| `6a873257f`, `5cc26173a` | step profiler `[STEP-PROF]` / `[FWD-PROF]` / `[PD-SEND-PROF]` (+ arrival stamp only when on) | `ATOM_STEP_PROFILE` (off) |
| `631adae28` | cherry-pick #4289 (port: no `release_requests`/`keeps_request_state`/`_settle_outputs` in this tree; final-chunk events bounded by age) | — |
| `deab15fe6` | cherry-pick #4352 (restores the undeferred default for recurrent-state producers) | `ATOM_PD_PRODUCER_DEFER_OUTPUT` (off) |
| `ecc5e2b41`, `45327cb6d` | cherry-pick #4379 | `ATOM_PD_DEFER_SYNC_SCHEDULE` (off) |
| `bef79bbf8` | #4289 runner tests for this tree's event lifetime | — |
| `24b4bb8f5` (+ `2afd5ac7c`, `8f6157704`) | ReplaySSM prefill park from the host slots (no `nonzero`) | `ATOM_REPLAYSSM_HOST_PREFILL_PARK` (off) |
| `194e8e667` (+ `bf1bcad63`) | KDA prefill `cu_seqlens_cpu` (metadata host copy, checkpoint `kda_cu_cpu`) | `ATOM_KDA_HOST_CU_SEQLENS` (off) |

The unflagged code paths are byte-identical to cf934a683 except the #4289 port. Its hold and flush machinery only acts under
deferral; the `offbase` arm, with the port present and flags off, was not run.

`infx/k31-tp8dcp8-step-prof` (worktree `src/atom-k31-tp8-step-prof`) = cf934a683 + the profiler only.

Tests:
- CPU, in the nightly image, the producer/defer/state-slot files plus the new ones (`notes/pdfinish/unit2.sh`): 6,065 passed.
  The only new failure was `test_pd_mla_landing::test_unreadable_landing_fields…`, fixed by `5cc26173a`. The failures in
  `test_required_channel` / `test_pd_early_handoff` exist on the base too.
- GPU: `test_replayssm_host_prefill_park.py` and `test_kda_host_cu_seqlens.py`, 8 passed.
- black and ruff are clean.

## 4. Verdict and next run

- **R2 prefill:**
  - tree `PREFILL_ATOM_SRC=src/atom-k31-tp8-pd-finish` (the rowtail-comm tree cf934a683 plus the commits above, HEAD `bf1bcad63`);
  - env `ATOM_PD_PRODUCER_DEFER_OUTPUT=1 ATOM_REPLAYSSM_HOST_PREFILL_PARK=1 ATOM_KDA_HOST_CU_SEQLENS=1`;
  - add `ATOM_STEP_PROFILE=1` for diagnosis; it is cheap, two INFO lines per step.
- **Expected:**
  - +6-8% prefill throughput with a saturated prefill: measured +6.0% for defer alone at long C12, +8.3% for all three at long C4;
  - a correspondingly lower queue.
  - Each handoff lands one step later (about 0.4-0.6 s), so watch TTFT p50 at low load.
- **Do not set `ATOM_PD_DEFER_SYNC_SCHEDULE`.**
- **What remains is not in the P/D path:**
  - prefill host syncs and the rank skew they expose. One rank's host runs 100 ms late after a sync, in uninstrumented Python;
    GIL contention with the save/send threads is suspected [I]. A `py-spy record --gil` on a lagging rank is the next measurement.
  - the per-request long-context cost of multi-request final steps;
  - the < 4K-token all-reduce path.

## 5. Repro kit

- Overrides:
  - `overrides/nightly-tp8dcp8-1p1d-pdfinish.yaml`: r2-int8rowtail prefill env + `ATOM_STEP_PROFILE=1`, 1 decode node.
  - arms `…-pdfinish-defer.yaml`, `…-defer-sync.yaml`, `…-nosync.yaml`, `…-nosync-defer.yaml`, `…-prof.yaml` (torch profiler dir).
- `driver/launch_tp8dcp8.sh`:
  - `PERF_CLIENT=0` (phase B leaves the servers and router up, no snapshot loop);
  - `PERF_SYNTHETIC_AL=off` (real AL, so arm.sh runs GSM8K);
  - both default to the old behaviour.
- `driver/pdfinish/run_ab.sh <arms>` (from the login node, `setsid nohup`):
  - per arm: launch on s0 + s1, queue `bench.sh`, wait, stop, wait 120 s for GPU memory, analyze;
  - `RESUME_RUN`, `BENCH_ENV` (phases, concurrency, `PYSPY`, `PROFILE_EP`).
- `driver/pdfinish/bench.sh`, `pdfinish_load.py`:
  - phases warm/short/mid/long/probe;
  - the router takes text prompts only, so prompts are random 5-digit numbers at about 3 tokens each.
- `driver/pdfinish/pyspy.sh`: static py-spy 0.4.4 at `ext/pyspy/bin/py-spy`, from the PyPI wheel, sha256 `a942634c…`.
  - It currently finds no `EngineCore`/`TP0` process titles in this image (no setproctitle), so it lists the python pids.
  - To use it, pass pids explicitly (to fix).
- Node notes:
  - The router (atomesh) runs from the endpoints prefill image `infx-k31-atom-prefill:main-pp`, which 165 did not have.
  - It was loaded from `n7_images/k3pd-atom-pp8-radix-main-pp.tar`, about 4.5 min.
  - After `stop.sh`, wait about 2 min before the next prep: `prep_node.sh` refuses while the GPUs still hold memory.

## 6. Prefill r4 (stacked on r3, for the next 3-node run)

- Branch: `infx/k31-tp8dcp8-prefill-r4` (rbrugaro-amd/ATOM), serving tree `src/atom-k31-tp8-prefill-r4`.
  - It is `infx/k31-tp8dcp8-prefill-r3` @b3c7230e6 (router-local #8 + step-prof + attnres-local #9 on cf934a683) plus the
    pd-finish commits, picked clean with `-x`: #4289 port, #4352, #4379 ×2, the #4289 test adaptation, the arrival-stamp fix,
    host prefill park (+ test skip, style) and host `cu_seqlens` (+ test).
  - r3 already has the step profiler (62526b7e3), so `6a873257f` is not repeated.
- Unit tests (`notes/pdfinish/r4_unit.sh`, on 241, `runs/20261210T1410Z_prefill-r4-unit`): **all PASS**.
  - CPU r4: 6,361 passed, 0 failed (r3: 1 failed);
  - GPU: pd-finish 8 passed, front 1, attnres 12, comm 1;
  - black and ruff clean on the 21 changed .py files.
  - The one r3 failure, `test_pd_mla_landing::test_unreadable_landing_fields_do_not_stop_the_write_listener`, comes from the
    profiler commit's unconditional arrival stamp. It is fixed by `5cc26173a` (`92afdf8d1` on the step-prof branch), which r3 lacks.
  - The failure is harmless at runtime: it adds one key to a request dict.
  - Coverage: the union of r3's list and the pd-finish list (CPU, r4 against r3), the pd-finish GPU tests, and r3's three GPU tests.
- Override: `overrides/nightly-tp8dcp8-1p2d-c64-r4.yaml` = `…-r3.yaml` + `ATOM_PD_PRODUCER_DEFER_OUTPUT=1`,
  `ATOM_REPLAYSSM_HOST_PREFILL_PARK=1` and `ATOM_KDA_HOST_CU_SEQLENS=1` on the prefill.
- Launch (from the login node; fill in the runner roles and IPs):

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom && PREFILL="<p-role>:<p-ip>" DECODE="<dA-role>:<dA-ip> <dB-role>:<dB-ip>" \
  R2=1 ROWTAIL_AITER=1 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-prefill-r4 DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r2b \
  OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r4.yaml RUN_LABEL=k31-tp8dcp8-c64-r4 \
  setsid nohup bash driver/launch_tp8dcp8.sh > runs/launch_r4.log 2>&1 < /dev/null &
```

  - The arm node, which is the first prefill, needs the router image `infx-k31-atom-prefill:main-pp`.
  - If the node lacks it, load it once: `docker load -i /shared_nfs/rbrugaro/n7_images/k3pd-atom-pp8-radix-main-pp.tar`, then
    `docker tag <id> infx-k31-atom-prefill:main-pp`. This takes about 4.5 min; 165 has it now.
- Checks in the run:
  - the prefill log has `[STEP-PROF]` lines with `post_ms` around 1-3 ms on final steps (deferred);
  - no `[PD-PRODUCER-DEFER]` warnings ("held over 30 s", "handoff decoded on P");
  - GSM8K in phase A.
