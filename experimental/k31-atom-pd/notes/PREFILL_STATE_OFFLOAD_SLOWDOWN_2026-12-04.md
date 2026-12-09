# Kimi-K3.1 TP8 prefill: steps stall ~165 s waiting on KDA state-offload saves (2026-12-04)

InferenceX AgentX, C=48, 1P (TP8/DCP8) + 2D (TP8/DCP8), Mooncake P/D, DSpark, LMCache CPU tier on the prefill.
Question for the endpoints side: have you seen prefill steps blocking on **state** offload completions (not KV saves),
with `reported stored, but its units were reclaimed while it ran; refusing to index it`?

## Symptom

Run `/shared_nfs/rbrugaro/infx_k31_atom/runs/20261204T2041Z_nightly-gem-numaunset` (logs: `prefill0/server.log`,
`decode{0,1}/server.log`, `router/router.log`, `client.log`, `plan.json` = exact argv/env).

- 20:49-21:07 UTC healthy: prefill 13-19K tok/s, prefix-cache hit 85% (HBM 84.6%, LMCache 0.03%), decode ITL ~9 ms,
  DSpark acceptance ~82%, no abandoned saves, no tracebacks.
- From 21:07 every prefill step takes ~150-165 s (e.g. batches at 21:35:59 -> 21:38:44 -> 21:41:17), ~50 tok/s,
  ~50 requests queued. Router returns 503 after 1800 s; the client cancels at 14/131 errors (>10%).
- Inside a slow step: the forward and all LMCache KV saves (`Stored N tokens ... ~10 ms`) finish at 21:35:59; the
  engine then logs nothing but request arrivals until 21:38:44, when two lines appear and the next batch is scheduled:
  `state offload: StateStoreOperationId(prefix_hash=..., generation=579) reported stored, but its units were reclaimed
  while it ran; refusing to index it.` (same for generation 580).
- The last `[OFFLOAD-PERF]` before the gap: `build_meta_us: 2662045` (2.7 s), `lookup_n: 1093`, `lookup_max_us: 91571`.
- No `Abandoned ... offload save`, no `Timeout occurred for rank`.

## Stack (differs from the endpoints images)

- Image `rocm/atom-dev:nightly_202612041506` (ATOM 73442a39, aiter b1bf2baa, torch 2.10 / ROCm 7.2.4) with the ATOM
  package replaced by `/shared_nfs/rbrugaro/infx_k31_atom/src/atom-k31-ring-pd` (git worktree, commit in the run's
  `SOURCES`): ROCm/ATOM#4102 (released K3.1 DSpark drafter, window ring in the KDA state slot) + our ring-over-Mooncake
  P/D patch + ring KV as `per_request_state` + `ATOM_MOONCAKE_IB_DEVICE_FMT` hunk + endpoints 0029 GEM pool.
- Mooncake engine/hip_gem_allocator/allocator.py from `/shared_nfs/rbrugaro/repro-bundle/mooncake-overlay`
  (206d6340 + #5584, ROCm 7.2.4; sha256 match `n_prefill2.env`).
- Prefill: TP8 DCP8, eager, GMU 0.95, `ATOM_KV_HIP_GEM_POOL=1`, `lmcache_offload` (multi with mooncake producer),
  `LMCACHE_MAX_LOCAL_CPU_SIZE=200`, `LMCACHE_CHUNK_SIZE=1024`, **`LMCACHE_NUMA_MODE` unset**, `ATOM_NUMA_BIND=1`
  (0,0,0,0,1,1,1,1), `OFFLOAD_STATE_CPU_SIZE=128`, `OFFLOAD_MAX_PENDING_SAVES=64`, ReplaySSM on, PAGE checkpoints.
- State slot with the ring: `slot_bytes=47946480` (42608880 without DSpark); the ring adds 2x5 K/V planes + 1 tag plane
  to `state_entry_views` per slot.

## What led here (same day, same nodes)

| run | change | outcome |
|---|---|---|
| `...1805Z_nightly-dspark-1p2d-d` | no CPU tier, GMU 0.88 (no GEM) | works; prefix hit 4% (6.6K-block pool) -> prefill-bound |
| `...1854Z_nightly-dspark-lmc-1p2d` | + LMCache, NUMA auto, GMU 0.88 | works; hit 49% (HBM 6%, LMCache 42%); first 16x8k gate round 216 s |
| `...1955Z_nightly-gmu95-test` | GMU 0.95/0.90, no GEM pool | OOM at NCCL init after KV registration (dma-buf double count) |
| `...2002Z_nightly-gem-gmu95` | + GEM pool, NUMA auto | gate fails: `Abandoned 1 offload save(s) still deferred after 330s` |
| `...2041Z_nightly-gem-numaunset` | + `LMCACHE_NUMA_MODE` unset | gate 22.7 s, GSM8K 0.9925; then the slowdown above after 18 min |

## Hypotheses (not yet tested)

1. `LMCACHE_NUMA_MODE` unset (hipHostMalloc pool): fixes the start-up stall, but state saves through that pool may
   degrade under sustained load. Endpoints notes only cover its start-up cost under PP8.
2. The DSpark ring in the state entry: #4102 adds 11 small per-layer views per slot to every state save/load.
3. Both point at the state tier, which the engine waits on; the KV tier itself stays fast.

Next test: the same run without DSpark (removes 2), then NUMA auto + stall watchdog vs unset (separates 1).
