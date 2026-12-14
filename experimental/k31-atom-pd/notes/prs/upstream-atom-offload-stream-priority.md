# PR draft: ROCm/ATOM: offload staging side streams at high priority (`ATOM_OFFLOAD_STREAM_PRIORITY`)

Status 2026-12-10: **READY-after-rebase**. Nothing pushed or posted.

- Source: `737f9282b` on rbrugaro-amd/ATOM `infx/k31-offload-stream-priority` (base `f33686fe1`, our PP8 endpoints-derived
  tree). **Use the port `81d09b43c`** (on `infx/k31-tp8dcp8-prefill-r2`) instead: `737f9282b` calls `envs._choice_env`,
  which only our endpoints tree has. On main it is an undefined name (ruff F821 in the dry-run). `81d09b43c` adds the
  7-line helper.
- Dry-run of `81d09b43c` onto main `f74a2976a`: one adjacent-row conflict in `docs/environment_variables.md`; code applies;
  ruff F821/F811/F401/F841 clean.
- Rebase checklist: one commit; author `Rita Brugarolas <Rita.BrugarolasBrufau@amd.com>`; 3-line ATOM header on
  `tests/test_offload_stream_priority.py` (it has only the SPDX line); check whether main now has a choice-env helper
  under another name before adding `_choice_env`; black/ruff; `review-pr` self-scan.
- Upstream check (2026-12-10): nothing equivalent. Nearby: #2604 (open, model runner on a high-priority stream: the
  opposite side, would compete with this), #2737 (open, DCP prefetch on a high-priority side stream), #4366 / #4258 / #4251
  (offload save path, other changes).
- Companion: `upstream-atom-offload-transfer-timing.md` (the timing that measured this). Independent; either order.
- Data still to take: CPU tests on the rebased branch (~15 min, any node).

---

**Title:** `feat(offload): ATOM_OFFLOAD_STREAM_PRIORITY=high creates the staging side streams at the greatest priority`

## Why

The in-process LMCache connectors stage every save and load on two side streams per transfer thread (pack kernel and
host copy, `_ThreadTransferState`), created at the default priority. HIP gives each process a small pool of hardware
queues per priority (`GPU_MAX_HW_QUEUES`, default 4) and shares them between streams of the same priority. On a busy
prefill rank the save's pack kernel can land on the same in-order hardware queue as the forward, and then waits behind
every forward step already queued.

Seen on Kimi-K3.1 PP8 prefill (LMCache CPU tier on GTT): saves on two of the eight stages took a near-constant
500-880 ms during long-prompt phases, independent of the bytes saved (2.2 MB and 330 MB alike); 12-25 ms when steps were
light. With one save thread per rank and a cross-stage quorum, the slow stage set the save rate of the whole prefill and
`saves_pending` reached its cap (`OFFLOAD_MAX_PENDING_SAVES=64`) in a C=512 run.

## What changed

- `ATOM_OFFLOAD_STREAM_PRIORITY=default|high` (`envs.py`; a typo raises). Default `default`: the unchanged
  `torch.cuda.Stream()` call.
- `high`: `_ThreadTransferState` creates both side streams with `torch.cuda.Stream(priority=greatest)`, `greatest` from
  `torch.cuda.Stream.priority_range()` on the transfer's device. One log line per thread state.
- Applies to save and load threads: a load gates its request's prefill (TTFT) and is the same kind of short burst.
- Not touched: Mooncake Store (stages on the forward's stream), DSv4 SLOT and LMCache MP native-state streams.
- Docs: `docs/environment_variables.md`, `atom/kv_transfer/offload/README.md`.

On ROCm <= 7.2.x HIP keeps one queue pool per priority, so a high-priority stream never shares a queue with
normal-priority streams (`Device::acquireQueue`, rocclr `rocdevice.cpp`). Newer rocm-systems builds ignore stream
priority unless `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0` (rocm-systems#8485); on those builds the flag is a no-op, which the
README states.

## Tests

- `tests/test_offload_stream_priority.py`: env parsing and rejection; CPU fakes check the exact `Stream()` calls for
  default / high, pinned-forward and CPU states; a ROCm test checks the created streams' priority.
- Results on the source tree (CPU container, nightly 2026-12-04 image, ROCm 7.2.4): with the neighbouring offload suites
  (`test_offload_transfer_instrumentation`, `test_dense_offload_connector`, `test_offload_async_host_copy`,
  `test_offload_batch_block_ids`) 125 passed, 3 skipped (GPU tests). Prefill r2 tree with the port: 1,759 passed
  (`runs/20261210T0650Z_d0-unit-tests`).

## Performance

**Microbenchmark** (`driver/offload_prio/run_bench.sh`, MI355X GPU 0, ROCm 7.2.4 / HIP 7.2.53211, 80 s per arm, 400
saves): about 1 s of 8192^3 bf16 GEMMs kept queued on 4 default streams created first (all 4 normal queues busy); every
200 ms a save (index_select pack + D2H into a GTT buffer) on two side streams.

| arm | save wall p50 / p90 | queue wait p50 | pack p50 | copy p50 | forward GEMM/s (alone) |
|---|---|---|---|---|---|
| default streams | 8.8 / 19.4 ms | 7.5 ms | 0.76 ms | 0.33 ms | 1,241 (1,264) |
| **`high`** | **1.2 / 2.1 ms** | **0.1 ms** | 0.52 ms | 0.38 ms | 1,237 (1,261) |
| default + `GPU_MAX_HW_QUEUES=8` | 1.7 / 3.8 ms | 0.0 ms | 0.99 ms | 0.33 ms | 1,181 (1,255), -6% |

`high` removes the queue wait at no measurable forward cost; 8 HW queues also remove it but cost ~6% forward throughput.

**Serving** (Kimi-K3.1 1P PP8 x TP1 + DP16/EP16 decode, 24 MI355X, AgentX C=128, 1 h, run
`20261210T0017Z_k31-1p-fullstack-gtttier-hiprio-c128-1h`, with the timing commit on): `queue_ms` 0 on every rank; large
saves 62-84 ms on all ranks under steady load, against 500-880 ms on two stages in earlier runs without the flag
(`20261209T1959Z_k31-2p-fullstack-gtttier-c512-1h`). These are different runs and loads, not an A/B.

## Risks

- Default off. With `high`, offload kernels win wave-launch arbitration over the forward; they are a few ms of CU time
  per transfer, and the microbenchmark shows no forward loss.
- No effect on HIP builds that ignore priorities by default.

## Not covered

- A same-load serving A/B (flag off vs on). The microbenchmark isolates the mechanism; the serving run shows it holds
  under load.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
