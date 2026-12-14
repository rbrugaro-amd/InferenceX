# PR draft: ROCm/ATOM: `OFFLOAD_PROFILE` times staged offload transfers with GPU events

Status 2026-12-10: **READY-after-rebase**. Nothing pushed or posted.

- Source: `4341db7db` on rbrugaro-amd/ATOM `infx/k31-offload-stream-priority` (endpoints-derived PP8 tree); port
  `d229aad87` on `infx/k31-tp8dcp8-prefill-r2` (README env-table conflict already resolved there).
- Dry-run onto main `f74a2976a`: `d229aad87` applies clean after the priority port `81d09b43c`; the original `4341db7db`
  (after `737f9282b`) has one README env-table conflict (keep both rows). ruff F821/F811/F401/F841 clean. Not tried
  alone on main; if filed before the priority PR, cut it from main and expect the same README conflict.
- Rebase checklist: author fix; 3-line ATOM header on `tests/test_offload_transfer_timing.py`; black/ruff; self-scan.
- Upstream check (2026-12-10): no PR fills these fields. Related observability work: #4369 (draft, Prometheus P/D and PP
  metrics), #4251 (open, save pins + occupancy metrics), #4348 (open, engine tracepoints). None times the staged copy legs.

---

**Title:** `feat(offload): OFFLOAD_PROFILE times staged transfers with GPU events`

## Why

`[OFFLOAD-SAVE-PROF]` / `[OFFLOAD-LOAD-PROF]` print `pack_ms`, `copy_ms`, `sync_ms`, `transfer_ms` and `effective_gbps`,
but the staged `BlockGPUConnector` path never fills them, so they read 0 on every line. A slow save cannot be split into
waiting to start, packing and copying. We needed that split to find why some PP stages saved 5-7x slower than others
(the cause was a shared hardware queue; see the stream-priority PR).

## What changed

Under `OFFLOAD_PROFILE=1` on a CUDA/HIP device, each staged save and load records timing events: one at its first work
(after the producer wait, before the block-ID upload), a pair around each staging group's pack kernel and host copy, and
one right before the final fence. They are read only after that fence returned, so profiling adds no host sync. Without
`OFFLOAD_PROFILE` no event is created.

| field | meaning |
|---|---|
| `pack_ms` / `copy_ms` | GPU time of the pack kernels / host copies, summed over staging groups |
| `transfer_ms` | GPU span, first work to last |
| `effective_gbps` | bytes / `transfer_ms` |
| `sync_ms` | host wait in the final fence |
| `queue_ms` (new, appended after `effective_gbps`) | host span from the first enqueue to the fence's return, minus `transfer_ms`: how long the transfer waited before the GPU started it |

Reading: large `queue_ms` with small pack/copy = queued behind other work; large `pack_ms` = CU starvation; large
`copy_ms` = slow D2H path. Files: `_block_gpu_connector.py`, `atom_lmcache_staging.py` (`StagingTimer`),
`dense/connector.py`, offload README, `docs/environment_variables.md`.

## Tests

- `tests/test_offload_transfer_timing.py`: fake events and host clock give exact per-leg / span / sync / queue values
  for saves and loads; no timer without `OFFLOAD_PROFILE` or off device; no event recorded when unprofiled; empty summary
  before the fence; a ROCm test on real side streams.
- Results on the source tree: part of the 125 passed / 3 skipped offload run (see the priority draft); prefill r2 tree
  1,759 passed.

## Use in practice

In the Kimi-K3.1 C=128 AgentX run (`runs/20261210T0017Z_k31-1p-fullstack-gtttier-hiprio-c128-1h`) the fields showed
`queue_ms` 0 on every rank and 62-84 ms large saves, and isolated the remaining slow saves (up to 600-900 ms in warm-up
bursts) as host-side drain between staging groups (`transfer_ms` >> `pack_ms + copy_ms`).

## Risks

Default off. With profiling on, a few events per transfer; no extra synchronization.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
