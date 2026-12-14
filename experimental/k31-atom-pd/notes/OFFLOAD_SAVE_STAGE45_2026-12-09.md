# Why LMCache saves on PP stages 4 and 5 are 5-7x slower (2026-12-09)

Scope: Kimi-K3.1 ATOM PP8xTP1 prefill (rank r = GPU r), LMCache `local_cpu` on GTT
(`HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`), `LMCACHE_NUMA_MODE` unset, 96 GB/rank,
chunk 1024, `ATOM_OFFLOAD_POOL_STAGE_WEIGHTS=1,...,1`, `ATOM_NUMA_BIND=1 ATOM_NUMA_NODE=0,0,0,0,1,1,1,1`.
Scripts: `notes/offload_stage45/` (`save_by_rank.py`, `pair.py`, `timeline.py`, read-only probes `probe*.sh`;
probe logs in `runner/logs/p1-stage45-probe*.log`).

## TL;DR

- **The cause is not bytes.** Every stage saves exactly the same bytes: 2,211,840 B per 1024-token chunk, which
  is 3 MLA layers per stage. The 69 KDA layers have no paged KV. Every stage holds 3 of the 24 full-attention
  layers (0-indexed 3,7,...,91,92), including stage 7. `total_bytes` is identical across ranks for every request.
- **The cause is not NUMA or GTT bandwidth.** On every node, all 8 ranks' GTT pools sit on NUMA 0: they are
  charged to GPU0's TTM device. Stages 6 and 7 are also remote (GPUs on NUMA 1), yet they are the *fastest* savers.
  With no forward running (E1 probe on 235), GPUs 4-7 do a 32 MiB D2H to the same kind of GTT pool in 0.6 ms, the
  same as GPUs 0-3. Loads (H2D from the same remote pool) on stages 4 and 5 are no slower than on stages 1-3 and 6.
- **What it is:** a near-constant extra wait on the GPU side of the save. The wait does not depend on save size:
  stage 4 is about 880 ms and stage 5 about 500 ms, both for a 1-chunk (2.2 MB) save and for a 150-chunk
  (330 MB) save. It appears only during heavy long-prompt prefill. When the steps are light, all 8 ranks save in
  12-25 ms. The time is inside LMCache `store()` (`process_tokens + batched_from_gpu`), not in ATOM's host
  producer fence. The pattern is the same on nodes 198, 072 and 235.
  - So the save's pack kernel and D2H, which ATOM runs on two side streams of the single save thread, wait behind
    the stage's queued forward work.
  - The most likely mechanism is that those side streams share a HW queue with the forward. Each worker has exactly
    4 compute HW queues (default `GPU_MAX_HW_QUEUES=4`), and HIP shares queues between streams of the same
    priority. The alternative is that the forward starves them of CUs.
  - Why stages 4 and 5 in particular is not proven. Saves are only observable through the existing logs; there is
    no GPU timing in `OFFLOAD-SAVE-PROF` (see section 3).
- **Why it matters.**
  - There is one save thread per rank (`OFFLOAD_COPY_WORKERS=1`), and a save completes only when every stage has
    stored. Stage 4's save thread was busy for 55% of the C=512 run on prefill0 (50% on prefill1), against 11-22%
    for stages 0-3, 6 and 7.
  - In the 20:38 burst, stage 4 fell 55 saves behind the others. `saves_pending` on prefill0 went 9 -> 27 -> 63
    -> **64 (the `OFFLOAD_MAX_PENDING_SAVES` cap)** in 3 minutes, and saves stopped being emitted. Those are the
    same minutes in which the tier tipped (see the C=512 deep dive).
  - It also explains why stage 4 is most often the short stage in "Lookup results differ across ranks": its
    chunks land last.
- **Fix:** run the offload side streams at high priority, so they get their own HW queue that the hardware
  schedules first (small prefill overlay patch). Alternatively, raise `GPU_MAX_HW_QUEUES`. Either way, add a
  second save worker and GPU-event timing. The settings are in section 5. Keep `LMCACHE_NUMA_MODE` unset.
- **Side finding (capacity):** all host GTT of a node is charged to GPU0. On 198 it is 1.243 TB of the 1.477 TB
  GTT limit, all on NUMA 0, which has 67 GB free.
  - The pending 120 GB/rank override (`2a180ac`) would need about +206 GB. That is about 1.45 of 1.477 TB, and
    more than NUMA 0 can hold.
  - So check `mem_info_gtt_used` of card0 at startup.

## 1. Save cost per rank

Columns:
- `n`: saves.
- `GB`: total bytes stored.
- `busy`: sum of `total_ms` over the window, as a fraction of it, which gives the save-thread duty.
- `1ch p50`: p50 of 1-chunk saves.
- `>=32ch p50`: p50 of saves with at least 32 chunks.
- `GB/s`: per-save p50 for saves with at least 32 chunks.

The C=512 window is 20:07-21:23 on prefill0 (node 198) and 20:09-21:09 on prefill1 (node 072).

| run / node | rank | n | GB | busy | 1ch p50 ms | >=32ch p50 ms | GB/s |
|---|---|---|---|---|---|---|---|
| C512 prefill0 (198) | 0 | 3136 | 416.3 | 16% | 88 | 233 | 1.02 |
| | 1 | 3136 | 416.3 | 17% | 104 | 175 | 1.28 |
| | 2 | 3136 | 416.3 | 19% | 109 | 159 | 1.29 |
| | 3 | 3136 | 416.3 | 20% | 119 | 284 | 0.98 |
| | **4** | 3134 | 416.0 | **55%** | **878** | **918** | **0.30** |
| | **5** | 3134 | 416.0 | **41%** | **499** | **546** | **0.41** |
| | 6 | 3134 | 416.0 | 13% | 122 | 280 | 1.06 |
| | 7 | 3134 | 416.0 | 11% | 121 | 162 | 1.42 |
| C512 prefill1 (072) | 0-3 | 2498 | 340.6 | 17-22% | 99-113 | 244-322 | 0.73-1.07 |
| | **4** | 2495 | 340.5 | **50%** | **872** | **882** | **0.33** |
| | **5** | 2496 | 340.5 | **37%** | **499** | **504** | **0.46** |
| | 6-7 | 2496 | 340.5 | 11-14% | 119-121 | 163-252 | 1.05-1.36 |
| E2 tier (235) | 1-3, 6 | 9195 | 148.6 | - | 18-20 | 122-130 | 1.7-1.8 |
| | **4** | 9195 | 148.6 | - | 19 | **884** | **0.26** |
| | **5** | 9195 | 148.6 | - | 19 | **499** | **0.45** |
| live C=192 1P (198, to 22:05) | 0-3 | 929 | 94.1 | - | 74-84 | 581-954 | 0.27-0.40 |
| | **4** | 929 | 94.1 | - | 101 (p90 908) | 793 | 0.36 |
| | **5** | 929 | 94.1 | - | 110 (p90 869) | **1123** | 0.24 |
| | 6-7 | 929 | 94.1 | - | 94-102 | 287-448 | 0.64-0.96 |

- **The same ranks are slow on every node** (198, 072, 235): rank 4 is the worst and rank 5 next. The latency
  floors repeat almost to the millisecond: about 880 ms and about 500 ms.
- **The bytes are identical, so the bandwidth differs.** It is not a bandwidth limit, though. A 2.2 MB save that
  takes 880 ms runs at 2.5 MB/s, and 1-chunk and 150-chunk saves take the same time. It is a fixed wait.
- **It depends on the phase, not the rank alone.**
  - `timeline.py`, 3-minute buckets, E2: in buckets with thousands of small saves (short prompts, light steps),
    every rank's p50 is 11-30 ms, ranks 4 and 5 included.
  - In buckets with long prompts (8192-token chunks back to back), rank 4 sits at 880-976 ms and rank 5 at
    460-570 ms. The other ranks stay at 100-180 ms.
  - The live C=192 run shows the same thing: at 21:48 and 21:57 all ranks are at 80-110 ms; at 21:39-21:45 and
    21:51, ranks 4 and 5 are at 600-1055 ms.
- **The OFFLOAD-SAVE-PROF breakdown fields are zero by design.** In all 4 logs, `pack_ms`, `copy_ms`, `sync_ms`,
  `transfer_ms` and `effective_gbps` are 0 on 100% of the lines. `_last_gpu_connector_transfer_stats()` "intentionally
  contains no phase or GPU-event timings" (`_block_gpu_connector.py`). Only `store_ms` and `total_ms` carry
  information.
- **Splitting `store_ms`** (`pair.py` pairs each SAVE-PROF line with its own LMCache `Stored ... cost` line):
  - `store_ms` minus LMCache's cost is ATOM's host wait on the step's producer fence (`wait_save_fence` ->
    `event.synchronize()`, `dense/connector.py:_do_save_req`).
  - LMCache's `offload_time` is `process_tokens` (hashing plus pool allocate) plus `batched_from_gpu` (pack
    kernel, D2H, final host fence). `put_time` is 0.1 ms on every rank.

| C512 prefill0 rank | fence wait p50 | LMCache offload p50 | store p50 |
|---|---|---|---|
| 0 | 19 | 142 | 157 |
| 1, 2, 3, 6 | 86-93 | 29-49 | 116-135 |
| **4** | **2** | **880** | 887 |
| **5** | 78 | **441** | 517 |
| 7 | 64 | 57 | 126 |

  - On stage 4 the producer fence has already passed when the save starts. With one save thread, the save
    queued behind the previous 880 ms save, so its fence is long done.
  - Then LMCache's from-GPU leg takes 880 ms for a pool allocate plus a 2.2 MB pack and D2H.
  - Allocation and eviction cost the same on every stage, because the bytes and the LRU are the same. That leaves
    the GPU side: the pack kernel or D2H on the save thread's side streams, waiting about 880 ms behind work
    already queued on that GPU.
  - prefill1 and E2 show the same split (rank 4: fence 2-23 ms, LMCache 865 ms).

## 2. Topology and placement (node 198, read-only probes)

- **CPUs and NUMA:** 2 sockets (EPYC 9575F, KVM guest). NUMA0 CPUs 0-117 and NUMA1 CPUs 118-235, each with
  1.41 TB.
- **GPUs:** GPUs 0-3 are on NUMA 0 (PCI domain 0002) and GPUs 4-7 on NUMA 1 (domain 0003). The links are all-XGMI,
  1 hop.
- **Worker binding is correct.**
  - Log: "NUMA bind: gpu=4..7 -> node 1".
  - `Cpus_allowed_list` is 0-117 for PP0-3 and 118-235 for PP4-7. numa_maps policy is `prefer:0` / `prefer:1`.
  - RSS is 4-5 GB per worker, on the local node.
- **GTT pools all live on NUMA 0.** The pools are kernel TTM pages, not in the process RSS or numa_maps.
  - `mem_info_gtt_used`: card 0002:00:01.0 (GPU0) **1,242.7 GB of 1,477.4 GB**. Each other GPU: 2.6-2.8 GB.
  - E1 probe on 235 (`runs/20261209T0253Z_pinned-stall-probe-235/gtt.allocated.host.txt`): card0 825.6 GB = 8 x
    96 GiB.
  - So ROCr/thunk allocate the non-userptr system memory of every process through the first GPU, and amdgpu's TTM
    pool places it on that GPU's node.
  - `numastat -m`: NUMA0 MemUsed 1,379 GB, of which only 70 GB is file, 29 GB anon and 17 GB slab. That leaves
    about 1.26 TB of driver memory. NUMA1: 1,327 GB used, of which 1,225 GB is page cache and about 52 GB is
    unaccounted. NUMA0 has 67 GB free.
  - `LMCACHE_NUMA_MODE` unset therefore means hipHostMalloc -> GTT on GPU0's node (NUMA 0) for all ranks.
    Ranks 4-7 write across the socket.
- **That placement does not explain 4/5.**
  - Stages 6 and 7 are equally remote and are the fastest savers.
  - E1 probe (GTT arm, no forward running): `fill_gbps` is 51.7-56.4 on all 8 GPUs, and d2h of 32 MiB has p50
    0.6 ms on GPUs 4-7.
  - Loads from the same pool: H2D retrieve p50 on ranks 1-6 is 98-119 ms, and ranks 4 and 5 are no worse
    (C512 and live run).
- **HW queues** (`/sys/class/kfd/kfd/proc/*/queues`): every stage process has the same set. It has 4 compute
  queues (1 MiB) plus 1 small one, 2 SDMA queues, and 7 SDMA-XGMI queues (6 on PP7). There is no visible
  per-stage difference in queue count, so a difference could only be in which stream maps to which queue.
- **CPU** (per-thread sampling over 5 s): the stage processes look alike. The main thread and 3-4 busy threads
  are similar on all stages, with no saturated CPU on rank 4 or 5. GIL or CPU starvation is not indicated, but
  `py-spy` is not in the image, so the save thread's stack was not sampled.

## 3. Code path (image ATOM `c543d1bdf`, LMCache 0.5.6.dev139)

1. `start_load_kv` (RPC thread) records one save fence per step on the current stream (`record_save_fence`). It
   submits `_do_save_req` to `_save_executor`: one thread, `OFFLOAD_COPY_WORKERS=1`.
2. `_do_save_req` starts `store_ms`, then:
   - `wait_save_fence` -> `event.synchronize()`, the host wait.
   - `LMCacheEngine.store`:
     - `process_tokens` plus `storage_manager.allocate` per chunk.
     - `gpu_connector.batched_from_gpu` (ATOM `_block_gpu_connector.py:924`):
       - `pack_stream.wait_event(producer)`.
       - A Triton gather pack into the GPU staging buffer (70 MB = 32 chunks) on the **pack stream**.
       - D2H `copy_` into the MemoryObj (GTT) on the **copy stream**.
       - A final host `synchronize`.
     - `batched_put`.
3. The streams come from `_ThreadTransferState` (`atom_lmcache_staging.py:81-84`). They are
   `torch.cuda.Stream()` with **default priority**, created lazily per save thread. The Mooncake path instead
   stages on the forward's own stream.
4. The host pool is LMCache `local_cpu` with `LMCACHE_NUMA_MODE` unset, which is pinned `hipHostMalloc`. With
   `HSA_USERPTR_FOR_PAGED_MEM=0` it is a KFD GTT BO, allocated through GPU0 (section 2). Nothing in ATOM or LMCache
   binds it per rank. `ATOM_NUMA_BIND`'s `numa_set_preferred` does not apply to driver-allocated GTT pages.

## 4. Root cause, and confidence

- **High confidence:**
  - Not bytes: they are identical per stage.
  - Not NUMA or GTT placement or bandwidth: 6 and 7 are equally remote and fast, the isolated probe is equal, and
    loads are equal.
  - Not allocation or eviction: same LRU and same bytes, and `put` is 0.1 ms.
  - The time is a fixed GPU-side wait inside `batched_from_gpu` on stages 4 and 5, present only while the
    stage's GPU is running long prefill steps.
  - With one save thread and a cross-stage quorum, stage 4 sets the save throughput of the whole prefill. That
    was enough to hit `saves_pending=64` in the C=512 burst.
- **Medium confidence on the mechanism:** the save thread's default-priority side streams share a hardware queue
  with (or are starved by) the forward, so the pack and D2H wait behind several queued steps.
  - About 880 ms is roughly 5 steps at the observed ~160 ms per step (370 scheduled batches per minute).
  - Why exactly stages 4 and 5 is open. Candidates:
    - Stream-to-HW-queue mapping order differs per stage.
    - Pipeline position: queue depth ahead of the save.
    - The physical GPUs 4 and 5.
  - The tests in section 6 separate these.

## 5. Fix and exact settings for the next run

Keep everything else as in the C=512 / C=192 runs: GTT env, `LMCACHE_NUMA_MODE` unset, stage weights all 1, and
`ATOM_NUMA_BIND=1 ATOM_NUMA_NODE=0,0,0,0,1,1,1,1`.

1. **High-priority offload streams.** This is a prefill overlay patch to `atom/kv_transfer/offload/atom_lmcache_staging.py`.
   - In `_ThreadTransferState.__init__`, create both side streams as
     `torch.cuda.Stream(priority=_OFFLOAD_STREAM_PRIORITY)`. `_OFFLOAD_STREAM_PRIORITY` is
     `torch.cuda.Stream.priority_range()[1]` (the highest) when env `OFFLOAD_STREAM_PRIORITY=high`, and 0 otherwise.
     Add the overlay mount next to the existing ones.
   - As I understand ROCclr (not verified in source here), HIP keeps separate HW-queue pools per priority, and the CP dispatches high-priority queues first. So the
     small pack kernel and D2H no longer wait behind the forward.
   - The cost is a few ms of CU time per save, stolen from the forward.
   - It also applies to loads (same class), which are on the TTFT path. That is good.
2. **No-code alternative, or second arm:** `GPU_MAX_HW_QUEUES=8`. HIP then gives up to 8 streams per device their
   own HW queue instead of sharing 4. One process per GPU, so the HQD budget is fine.
3. **`OFFLOAD_COPY_WORKERS=2`:** two save threads per rank, each with its own streams and a 70 MB staging buffer
   (+70 MB HBM per rank). One slow save then no longer serializes the next. This mitigates; it does not fix.
   Keep `OFFLOAD_MAX_PENDING_SAVES=64`.
4. **Instrumentation** (same overlay, `_block_gpu_connector.batched_from_gpu`, only when `OFFLOAD_PROFILE=1`):
   - Record timing events on the pack stream right after `wait_event(producer)` (`ev0`) and after the last copy
     (`ev2`), and record the host enqueue time.
   - Fill `pack_ms` and `copy_ms` from `elapsed_time`. Add `queue_ms` = host time from enqueue until `ev0`
     completes, polled cheaply via the completion.
   - `queue_ms` of about 880 with small pack and copy times means HW-queue waiting. Large pack time means CU
     starvation. Large copy time means D2H or fabric.
5. **Do not set `LMCACHE_NUMA_MODE`.** `auto` means userptr plus `hipHostRegister`, which brings back the
   queue-eviction stalls.
6. **Before trusting 120 GB/rank (`2a180ac`):**
   - At 96 GB/rank, card0 GTT use is already 1,243 of 1,477 GB. That includes about 418 GB that is not
     LMCache-pool, origin unknown (8 x 96 GiB = 825 GB).
   - 120 GB/rank adds about 206 GB, which puts it at about 1,449 of 1,477 GB. That is above NUMA 0's total RAM
     (1.41 TB), so pages will spill to NUMA 1 after reclaiming NUMA 0.
   - Gate the run on `mem_info_gtt_used` of card 0002:00:01.0 after warmup, and on "Stored N out of N" with no
     "under pressure" warnings.

Next-run env (prefill only):
```
OFFLOAD_STREAM_PRIORITY=high        # needs the overlay patch in step 1
GPU_MAX_HW_QUEUES=8                 # arm B, or together with step 1
OFFLOAD_COPY_WORKERS=2
OFFLOAD_PROFILE=1                   # with the step 4 timing patch
# unchanged: HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0, LMCACHE_NUMA_MODE unset,
# LMCACHE_MAX_LOCAL_CPU_SIZE=96, LMCACHE_CHUNK_SIZE=1024, ATOM_OFFLOAD_POOL_STAGE_WEIGHTS=1,1,1,1,1,1,1,1
```
- **Success criterion:** on long-prompt phases, rank 4/5 `>=32ch` p50 save is within 1.5x of ranks 1-3. The 1-chunk
  p50 is under 150 ms on all ranks. `saves_pending` stays below 16 through the burst.
- **Check the forward is not hurt:** the `Scheduled` rate stays at about 370 per minute.

## 6. Validation design (no node free now; run when one is)

**A. Single-GPU microbenchmark** (about 10 min on any idle MI355X, one process, no model).
- Setup:
  - A "forward" thread loops on the default stream, launching bf16 GEMMs (8192x7168x7168, about 5 ms each). It
    keeps about 1 s of work queued (CPU run-ahead), syncing every N launches to hold the depth.
  - A "save" thread, every 200 ms:
    - Records an event on the forward stream and host-waits it.
    - Runs a Triton-style gather (index_select over a 2 GB "KV" tensor) into a 70 MB staging buffer on side stream
      A.
    - D2H-copies to a 96 GiB `hipHostMalloc` buffer, allocated under `HSA_USERPTR_FOR_PAGED_MEM=0`, on side
      stream B.
    - Host-syncs and records the latency.
- Arms:
  1. Default streams.
  2. Side streams at priority high.
  3. `GPU_MAX_HW_QUEUES=8`.
  4. Default, but 0-6 dummy streams created before the side streams, to force queue aliasing.
  5. Run on a NUMA-1 GPU with the buffer on NUMA 0, vs a NUMA-0 GPU.
- **Expectation if the hypothesis holds:** arm 1 and some arm-4 variants show latency of about the queued depth
  (about 1 s). Arms 2 and 3 show a few ms. Arm 5 shows no difference.

**B. In-server discriminator** (E2-style 30 min single-node, no decode needed).
- `HIP_VISIBLE_DEVICES=4,5,6,7,0,1,2,3` with `ATOM_NUMA_NODE=1,1,1,1,0,0,0,0`, so stage k runs on physical GPU
  (k+4) mod 8.
  - If the slow saves move to stages 0 and 1, it is the physical GPUs 4 and 5.
  - If they stay on stages 4 and 5, it is stage position or stream mapping.
  - Note: the GTT pools then land on NUMA 1 (the first visible GPU), a useful side check.
- Then repeat with the step-1 patch only, to confirm the fix in the server.

## 7. High-priority offload streams + GPU-event save timing (patch, overlay full3, next run) — 2026-12-09 23:10

### 7.1 Every stream on the offload save/load path (overlay full2 = `infx/k31-kda-conv1d-tiles` f33686fe1)

| path | stream | created at | priority before |
|---|---|---|---|
| producer fence | the forward's current stream (`record_save_fence`, `_offload_common.py`) | forward | default |
| dense save: block-ID upload + pack kernel | `_ThreadTransferState._pack_stream` of the save thread | `atom_lmcache_staging.py:81-84` (lazy, per thread) | default |
| dense save: D2H into the LMCache MemoryObj | `_copy_stream` of the save thread (pack stream if `OFFLOAD_SINGLE_STREAM=1`) | same | default |
| dense load: H2D + unpack kernel | `_copy_stream` / `_pack_stream` of the **load** thread (own state, own streams) | same | default |
| K3 state tier save/load (`hybrid/kimi_k3/staging.py`) | `_ThreadTransferState` of that thread | same | default |
| source-safe poller | no stream (queries events recorded on the copy stream) | - | - |
| Mooncake Store (`kv_store/worker.py`) | the forward's own stream (`compute_stream_provider`) or a per-thread in-place stream | `kv_store/worker.py:1083` | default (not used by our LMCache config) |
| DSV4 SLOT, LMCache MP native-state | own streams | `hybrid/dsv4/connector.py:1256`, `mp/native_state_worker.py:92` | not used by K3.1 |

The D2H of a group is >16 KB, so ROCclr runs it on SDMA (`hsa_amd_memory_async_copy`), gated by the completion signal
of the stream's previous op (the pack kernel). So the copy only waits behind its own stream - but that pack kernel is an
AQL packet on a compute HW queue, and that queue is what may be shared with the forward.

### 7.2 Does HIP put a high-priority stream on its own HW queue? (ROCm CLR source)

- **Yes on ROCm <= 7.2.x** (our images; checked on rocm-systems tag `rocm-7.2.1`):
  - `Device::acquireQueue` keeps one pool per priority, `queuePool_[qIndex]` with `QueuePriority {Low, Normal, High}`.
    Priority High gives `queue_priority = HSA_AMD_QUEUE_PRIORITY_HIGH; qIndex = QueuePriority::High`.
  - Queues are reused only within the same pool: "If we have reached the max number of queues, reuse an existing queue
    with the matching queue priority, choosing the one with the least number of users".
  - So a high-priority stream never shares an HSA queue with a normal-priority one (forward, RCCL, null stream, torch
    pool streams). High streams share among themselves only beyond `GPU_MAX_HW_QUEUES` of them.
  - Source: [rocdevice.cpp (rocm-7.2.1)](https://github.com/ROCm/rocm-systems/blob/rocm-7.2.1/projects/clr/rocclr/device/rocm/rocdevice.cpp),
    [rocdevice.cpp (develop) L3799-4055](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/device/rocm/rocdevice.cpp#L3799),
    [rocdevice.hpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/device/rocm/rocdevice.hpp).
- The HW queue is picked **when the stream is created** (`roc::VirtualGPU::create` -> `acquireQueue`,
  [rocvirtual.cpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/device/rocm/rocvirtual.cpp)).
  So on a busy process the mapping of a default stream depends on creation order and on refcounts / queue depth. That
  is a plausible reason why only some PP stages are hit: each stage creates a different mix of streams (PP send/recv,
  RCCL, drafter, ATOM side streams) before the save thread's first save.
  - A shared queue is strictly in order. If the save's pack sits behind a long kernel - for example a PP recv that
    waits for the upstream stage - it waits for all of it.
- **`GPU_MAX_HW_QUEUES`** defaults to 4 (`release(uint, GPU_MAX_HW_QUEUES, 4, ...)`,
  [flags.hpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/utils/flags.hpp)). It is a
  **per-priority** limit (HIP logs "maximum per priority is: %d"). That matches the 4 compute queues (+1) we see per
  stage process in `/sys/class/kfd/kfd/proc/*/queues`.
  - `GPU_MAX_HW_QUEUES=8` gives up to 8 normal-priority streams their own queue. The null stream, RCCL and library
    streams count too, so with more than 8 normal streams alive, sharing comes back.
- **Caveat, newer HIP:** on rocm-systems `develop` / TheRock 10.x, `DEBUG_HIP_IGNORE_STREAM_PRIORITY` defaults to
  **true** ([PR #8485](https://github.com/ROCm/rocm-systems/pull/8485), merged 2026-08-06). That build treats every
  stream as normal priority. The PR's reasoning is that KFD priority only sets the CP pipe priority, so a "high" queue
  is just one more queue on the same pipe; it recommends raising `GPU_MAX_HW_QUEUES` instead.
  - On such a build the flag does nothing unless `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` is set.
  - `driver/offload_prio/check_full3.sh` prints whether the image's `libamdhip64` has that flag. It is absent on 7.2.x,
    where priorities are honoured.
- **What priority does in hardware:**
  - ROCr maps HIGH to KFD priority 11 -> `cp_hqd_pipe_priority = CS_HIGH` on gfx9
    ([kfd_mqd_manager_v9.c](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_mqd_manager_v9.c)).
    That is arbitration priority for wave launch, with no preemption of running waves.
  - So the main win is the **separate queue** (no FIFO wait behind forward packets). The small pack kernel still needs
    free CU slots, but it wins arbitration as soon as a forward workgroup retires.
- **PyTorch on ROCm** ([c10/cuda/CUDAStream.cpp](https://github.com/pytorch/pytorch/blob/main/c10/cuda/CUDAStream.cpp)):
  - `priority_range()` returns `(0, -1)`. The patch therefore uses -1, which is HIP `Priority::High`.
  - Pool streams are created lazily, one per slot, with `hipStreamCreateWithPriority`, and handed out round-robin from
    32 per priority. So the save thread's high-priority pack and copy streams are the first two high-priority HIP
    streams of the process: they get fresh high-pool queues.
- **Alternatives if priority does not isolate** (newer HIP, or the A2 bench arm shows no gain):
  - (a) `GPU_MAX_HW_QUEUES=8` (no code change; bench arm A3).
  - (b) `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` on builds that have it (arm A4).
  - (c) Create the offload streams at worker start, before the forward/RCCL streams, so they take their own normal
    queues. This is fragile: it depends on creation order and refcount heuristics.
  - (d) `hipExtStreamCreateWithCUMask`: CU-masked queues are never pooled, so the queue is always private. It can also
    reserve a few CUs, at the cost of the forward. Needs a small ctypes/C++ hook, so it is not a torch one-liner.

### 7.3 Patch (ATOM, branch `infx/k31-offload-stream-priority` on f33686fe1, pushed to rbrugaro-amd/ATOM)

1. `737f9282b` **`ATOM_OFFLOAD_STREAM_PRIORITY=default|high`** (`envs.py`, `_choice_env`; a typo raises).
   - `_ThreadTransferState` creates both side streams with `torch.cuda.Stream(priority=priority_range()[1])` under
     `high`. Under `default` it makes the unchanged `torch.cuda.Stream()` call, so behaviour is bit-identical.
   - It logs one line per thread state: "ATOM offload: staging side streams on cuda:N at priority -1".
   - **The load path is included on purpose.** Load and save threads build their own `_ThreadTransferState`, and one
     flag covers both. A load gates its request's prefill (TTFT), and like a save it is a short burst that should not
     queue behind ~1 s of forward work. The forward cost is the same few ms of CU time per transfer.
   - Mooncake Store (stages on the forward stream), DSV4 SLOT and MP native-state streams are untouched.
   - Docs: `docs/environment_variables.md`, offload README.
2. `4341db7db` **`OFFLOAD_PROFILE=1` GPU-event timing** on `BlockGPUConnector.batched_from_gpu` / `batched_to_gpu`,
   via `StagingTimer` in `atom_lmcache_staging.py`.
   - Events are recorded at the first work (after the producer wait, before the block-ID upload), around each group's
     pack and copy, and before the final fence. They are read only after that fence, so there is no extra host sync.
     With profiling off, no event is created.
   - It fills the existing `pack_ms`, `copy_ms`, `sync_ms` (host wait in the final fence), `transfer_ms` (GPU span) and
     `effective_gbps`.
   - It adds **`queue_ms`** = host span from the first enqueue to the fence's return, minus the GPU span. This is the
     wait before the GPU started the save. It is appended after `effective_gbps` in `[OFFLOAD-SAVE-PROF]` and
     `[OFFLOAD-LOAD-PROF]`; `save_by_rank.py` and `pair.py` regexes still match.
   - How to read it:
     - `queue_ms` ~ 880 with pack/copy at a few ms: HW-queue wait.
     - Large `pack_ms`: CU starvation.
     - Large `copy_ms`: D2H/fabric.
3. Tests: `tests/test_offload_stream_priority.py`, `tests/test_offload_transfer_timing.py` (CPU fakes plus one ROCm
   test each). `driver/offload_prio/check_full3.sh` on 235 (CPU-only container, 23:11Z): **125 passed, 3 skipped**
   (the GPU tests) over the two new files plus `test_offload_transfer_instrumentation`, `test_dense_offload_connector`,
   `test_offload_async_host_copy` and `test_offload_batch_block_ids`.
   - The first pass had 1 failure: a dense test builds `BlockGPUConnector` via `__new__`. Fixed by reading
     `OFFLOAD_PROFILE` per transfer, folded into 4341db7db before the push.
   - Image facts from the same job: ROCm **7.2.4**, HIP 7.2.53211, torch 2.10.0+rocm7.2.4. `libamdhip64` has
     `GPU_MAX_HW_QUEUES` and `DEBUG_HIP_DYNAMIC_QUEUES` but **no `DEBUG_HIP_IGNORE_STREAM_PRIORITY`**, so stream
     priority is honoured and high-priority streams get their own HW-queue pool.

### 7.4 Overlay, override, launch

- Overlay **`src/overlay-k31-prefill-dspark-full3`** (`make_overlay.sh` on the branch over `e0511571f`) contains 21
  files: full2's 17 (envs.py changed), plus `offload/atom_lmcache_staging.py`, `_block_gpu_connector.py`,
  `dense/connector.py` and `offload/README.md`. full2 is untouched. Base md5s are checked by `check_full3.sh` ->
  `check_overlay_base.sh`.
- Override **`overrides/endpoints-1p8-fullstack-gtttier-1d16-dspark-c128-hiprio.yaml`** is the c128 gtttier override
  plus `ATOM_OFFLOAD_STREAM_PRIORITY: "high"` and `OFFLOAD_PROFILE: "1"` (prefill). It **needs full3**: with full2
  both variables are silently ignored.
- `driver/launch_fullstack.sh` now honours `PREFILL_OVERLAY` (default full2; relative to the workspace or absolute).
- Next run, the same 3 nodes as the C=192 run (1P on p1, D on p0+dB), perf only:
  ```
  cd /shared_nfs/rbrugaro/infx_k31_atom && PREFILL="p1:10.245.152.242" DECODE="p0:10.245.144.201 dB:10.245.145.254" \
    OVERRIDE=$PWD/overrides/endpoints-1p8-fullstack-gtttier-1d16-dspark-c128-hiprio.yaml \
    PREFILL_OVERLAY=src/overlay-k31-prefill-dspark-full3 SKIP_GATE=1 RUN_LABEL=k31-1p-fullstack-gtttier-c128-hiprio-1h \
    setsid nohup bash driver/launch_fullstack.sh > runs/launch_1p_c128_hiprio.log 2>&1 < /dev/null &
  ```
  - Check after startup: `grep "staging side streams" runs/<run>/prefill0/*.log` (one line per save/load/state thread
    per rank, priority -1).
  - Then `python3 notes/offload_stage45/save_by_rank.py` plus the new `queue_ms` column, per rank.
- 2P variant (the next run, launched by the main session after 23:13Z: prefills 198 + 027, DP16 decode 235 + 117):
  **`overrides/endpoints-2p8-fullstack-gtttier-1d16-dspark-hiprio-c384.yaml`**. It is the 2P c256 gtttier override at
  conc 384, `OFFLOAD_STATE_CPU_SIZE` 16, `LMCACHE_MAX_LOCAL_CPU_SIZE` 96, the priority and profile envs, and decode
  max-num-seqs 24 with graphs up to 24. Also needs `PREFILL_OVERLAY=src/overlay-k31-prefill-dspark-full3`.
  - Success criterion: section 5.

### 7.5 Validation (ready, not run)

- `driver/offload_prio/run_bench.sh` (one GPU, about 10 min, `GPU=<idx>`). Not run yet: an attempt on 198 GPU 4 at
  23:12Z was stopped after about 30 s (node needed for the 2P run). The in-server `queue_ms` replaces it for now.
  - Setup: a forward thread keeps about 1 s of 8192^3 bf16 GEMMs queued on 4 default streams created first, which
    fills all 4 normal HW queues. Every 200 ms a save does an `index_select` gather (1/8/32 x 2.2 MB chunks) on a pack
    stream, an event handoff, and a D2H into pinned host memory on a copy stream, then a host fence. Each save reports
    wall, queue, pack, copy, span and sync; the forward reports GEMM/s.
  - Arms:
    - A1: default.
    - A2: high.
    - A3: default with `GPU_MAX_HW_QUEUES=8`.
    - A4: high with `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`, only if that HIP has the flag.
    - A5: forward on the null stream (mapping check).
  - It refuses to start if other containers run on the node (`FORCE=1` overrides).
  - Expect A1 queue p50 of about 1000 ms, and A2/A3 a few ms, if the hypothesis holds.
- `driver/offload_prio/rocprof_queues.sh` runs `rocprofv3 --kernel-trace --memory-copy-trace --output-format csv` for
  default, high and hwq8.
  - `queue_map.py` prints the `Queue_Id` of the pack kernel (`indexSelect*`) against the GEMMs, and whether they share
    one.
  - An `AMD_LOG_LEVEL=4` excerpt of HIP's queue selection goes to `amd_log_queues.txt`.

## 8. Microbenchmark result (2026-12-10 03:2x UTC, node 235 GPU 0, image ROCm 7.2.4 / HIP 7.2.53211)
`driver/offload_prio/run_bench.sh`: ~1 s of 8192^3 bf16 GEMMs kept queued on 4 default streams created first (all 4 normal
HW queues busy); a save (index_select pack + D2H into a GTT buffer) every 200 ms; 80 s per arm, 400 saves.

| arm | save wall p50 / p90 | queue p50 | pack p50 | copy p50 | forward GEMM/s (alone) |
|---|---|---|---|---|---|
| A1 default streams | 8.8 / 19.4 ms | 7.5 ms | 0.76 | 0.33 | 1,241 (1,264) |
| **A2 high priority (-1)** | **1.2 / 2.1 ms** | **0.1 ms** | 0.52 | 0.38 | 1,237 (1,261) |
| A3 default + GPU_MAX_HW_QUEUES=8 | 1.7 / 3.8 ms | 0.0 ms | 0.99 | 0.33 | 1,181 (1,255), -6% |
| A5 forward on the null stream | 0.8 / 1.9 ms | 0.0 ms | 0.41 | 0.33 | 1,305 (1,262) |

High-priority side streams remove the queue wait behind forward work at no measurable forward cost; 8 HW queues also
remove it but cost ~6% forward throughput. Confirms the mechanism (default-priority offload streams sharing a busy
HW queue) and the choice of ATOM_OFFLOAD_STREAM_PRIORITY=high. In serving (C=128 run 20261210T0017Z) queue_ms was 0 on
every rank and large saves took 62-84 ms under steady load; the remaining slow saves in warmup bursts are host-side
drain between staging groups (transfer span >> pack + copy), a separate item.
