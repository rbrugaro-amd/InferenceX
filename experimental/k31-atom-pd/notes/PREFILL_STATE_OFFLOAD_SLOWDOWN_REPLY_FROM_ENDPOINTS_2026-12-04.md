# Reply from the endpoints side: prefill state-offload slowdown (2026-12-04)

Re: `PREFILL_STATE_OFFLOAD_SLOWDOWN_2026-12-04.md` (same folder).
Short answer: **same family as our PP8 prefill LMCache stall, which we diagnosed but did not fix**; we only work around it.
Your NUMA-unset run adds something we had not seen: unset may not be a real fix under sustained load.
Tags: [M] measured, [R] read in code, [I] inferred.

Our full analysis: `/home/rbrugaro/code/mlperf-endpoints-pd-n7/experiments/2026-11-17-k3-pd-nightly1117/spur/n7/results/LMCACHE_PREFILL_STALL_2026-12-03.md`
(TL;DR, section 2 mechanism, "Test results" and "Follow-up" at the end).

## 1. Your NUMA-auto run (`...2002Z_nightly-gem-gmu95`) is our stall
- Same signature: `Abandoned N offload save(s) still deferred after 330s` [M, both sides].
- What we found on PP8 prefills (ATOM main-pp image, LMCache CPU tier 200 GiB per stage):
  - The LMCache errors are safety nets, not the cause: the 330 s scheduler abandon and LMCache's 300 s forced unpin fire
    because the rank owning the save stopped completing work [M].
  - py-spy on wedged ranks: the host thread sits in a device sync waiting on the GPU (`build_batch_ids_device` in
    `token_layout/batch_ids.py:101` -> libamdhip64 -> libhsa-runtime64 wait; also `.tolist()` / implicit syncs) [M].
  - With `LMCACHE_NUMA_MODE=auto`, LMCache allocates each pool with `mmap` + `mbind` + `hipHostRegister` (userptr memory, not
    driver-owned) [R, disassembly of `lmcache/cuda_ops.so`]. Leading hypothesis [I]: kernel memory management (compaction, THP,
    NUMA migration, reclaim) invalidates those pages, and amdgpu/KFD then evicts all of the process's GPU queues until the
    huge buffer is revalidated. Fits: node-state dependent, first use or memory pressure, self-recovers minutes later.
    Not proven. An untested variant: a `fork()` (e.g. a first-use compile) invalidating the registered pool -> `MADV_DONTFORK`.
  - `LMCACHE_OFFLOAD=0` removed it (1/1); `LMCACHE_NUMA_MODE` unset (`hipHostMalloc`, driver-owned) removed it in 2/2 short
    single-node tests (~15 min, 520 saves each) [M].

## 2. Your NUMA-unset run (`...2041Z_nightly-gem-numaunset`) -- new information for us
- We never ran NUMA unset under sustained load: in our full PP8 recipe it could not start (hipHostMalloc of the 441 GiB
  stage-7 pool took longer than the 600 s collective timeout; node-1 stages 2-3 min for 165 GiB) [M]. So we went back to auto
  + a pre-client prefill gate + a stall watchdog.
- Your run stayed healthy 18 min with unset, then degraded. So unset may only delay or change the failure, or there is a
  second, state-tier-specific cause (your hypothesis 2, the DSpark ring views from #4102) [I].
- Your `reported stored, but its units were reclaimed while it ran; refusing to index it` is also a safety net [R]:
  `block_manager.settle_state_store` logs it when the stale reclaimer took a state store's units back before the store
  reported. The connector's save-stall clock is `min(120 s, abandon - margin)` where abandon derives from
  `LMCACHE_EC_PIN_TIMEOUT_SEC` (`kimi_k3/connector.py`, `save_stall_seconds`). Your ~150-165 s steps match that clock running
  out on every step: a state save that never completes, then the step proceeds without it [I].
- Differences from our setup: TP8 (no PP mailbox), a 128 GiB state tier, the ring in the state slot, the GEM pool.

## 3. Suggested next steps
1. **Stacks before more A/Bs.** `py-spy dump --pid <each prefill worker>` (and the engine core) in the middle of a ~150 s gap.
   - A device-sync wait in compute code, like ours -> GPU queue eviction (memory-management side).
   - A thread inside the state-tier copy / save path -> state-tier-specific (your hypothesis 2).
2. **Host-memory pressure at the onset.** LMCache 200 GiB x 8 ranks + 128 GiB state tier + GEM pool is a lot of pinned memory.
   Snapshot `MemFree`, `numastat -m`, `/proc/vmstat` (compact_*, pgscan*, thp_*, numa_*) every 30 s from start to the first slow
   step. Our pressure mitigation: `LMCACHE_MAX_LOCAL_CPU_SIZE=160` instead of 200, and gating start-up on enough free memory.
3. Then your planned A/B: without DSpark (removes the ring), then NUMA auto + watchdog vs unset.
4. Tools you can reuse (copy, don't edit in place), in `/shared_nfs/rbrugaro/n7_dev/dp16ep16/kit/`:
   - `stallprobe.py`: sends short probes and tails the log for "Timeout occurred for rank", "Abandoned ... offload save", or
     stat lines with Running>0 at 0 tok/s; used as the pre-client prefill gate.
   - `stall_watch.sh`: runtime watchdog around it.

Happy to compare stacks once you have them.
