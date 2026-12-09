# Mooncake Store CPU tier on the K3.1 endpoints PP8 prefill (2026-12-08)

Code only; nothing has run on a GPU. Endpoints space untouched, nothing pushed.

## Where

- Worktree: `scratch/ep-main-pp-store` (clone `atom/`), branch `infx/k31-dspark-ep-prefill-store`, from
  `infx/k31-dspark-ep-prefill` @ `23e424bc5` (endpoints 0001-0025 on `e0511571f` + #4102 port + ring P/D + G1 + G5).
- Commits:
  - `cd3638b5c` cherry-pick of ROCm/ATOM `f09a56583` (#3902, Mooncake Store per-request state tier, Kimi-K3).
  - `1b15228e1` Store K3 codec honours `OFFLOAD_SKIP_DRAFT_PAGES`; K3.1 endpoints-prefill tests.
- Overlay: `src/overlay-k31-prefill-dspark-store` (`make_overlay.sh <worktree> e0511571f <out>`, 28 files, 2 new;
  same base as `src/overlay-k31-prefill-dspark`, which is a subset of it and was not modified).
- Upstream refs fetched into the clone as `refs/remotes/upstream-pr/{3902,4254,4140}`.

## Ported

| upstream | status |
|---|---|
| #3902 `f09a56583` Store state tier | cherry-picked, 3 conflicts (below) |
| #4254 `752fc2340` mid-forward Store loads | **not ported**: it stays off by design on this deployment (its own startup check disables it under PP and with a state tier; docs: "Not on an engine that decodes, with pipeline parallelism, ... or with a state offload tier"). It also depends on #3772 (`load_wait.py`, absent here) and touches `async_proc.py`, which the endpoints tree patched. Zero benefit for PP8 + K3 state, real conflict cost. |
| #4140, #3903, #4243 | not needed: #4140 is the PP P/D producer, already covered by endpoints 0025 + G1; #3903/#4243 are MiniMax's draft window state (our ring already rides the KDA slot via #4102 port + G5). |

Conflicts in #3902:
- `disaggregation/factory.py`: upstream routes the worker class through `_worker_class` (from #3866 send process,
  not in our tree). Kept our inline worker lookup, added the `_classes_for` branch for worker and scheduler roles.
- `offload/hybrid/kimi_k3/state_tier.py`: kept our `load_workers` (endpoints 0015 parallel state loads) and took
  upstream's thread names (`state-load` / `state-store`).
- `offload/hybrid/kimi_k3/connector.py`: upstream moved tier construction out of the LMCache codec builder into
  `_build_state_tier` (so the Store can supply its own codec via `_make_state_codec`); re-applied our
  `ATOM_STATE_LOAD_WORKERS` there, so it holds for LMCache and the Store.

## The four correctness points

a) **PP8: each stage stores its own layers.** Every stage's worker builds its own Store connector and state tier.
   KV chunk keys: namespace includes `pp_layers` and worker id `pp_aware_rank_and_world` = stage*TP+rank (8 ids at
   PP8xTP1). State images: one Store object per (stage, prefix hash), key `w{stage}of8/state-<joint layout>`; the
   joint layout id is `_agree_pipeline_checkpoint_spec`'s `pp8-joint:<digest>`. The head's scheduler probes all 8
   holders' keys in the KV lookup RPC (`StoreImageProbe`) against every pool; a hit needs all 8. `kimi_k3` is in
   `_PP_STATE_TIER_LAYOUTS`. Stage i is GPU i, its client uses `ionic_i` and pool i.
b) **DSpark ring: stored, not skipped.** The ring lives in the KDA state slot (`per_request_state=True`), never in a
   KV chunk; it is a PAGE checkpoint plane (`_checkpoint_plane_shapes` / `state_entry_views` /
   `state_slot_regions`), so it is part of the stage-7 checkpoint image the Store tier moves (stages 0-6 hold no
   ring). Skipping it is not possible without splitting the image, and not needed: the image at prefix P holds the
   window `[P-R, P)` exactly (G5's design, the same bytes LMCache moved), and the connector refuses the tier if image
   and slot bytes differ. `OFFLOAD_SKIP_DRAFT_PAGES=1` (kept, default 1) is about a drafter's *own paged pool*
   (`own_pool_role="draft"`), which the ring deployment does not allocate (`DraftRingKvBuilder` has no pool); the
   Store codec now honours it like LMCache, with a distinct codec id (`kimi-k3-dense-state-v1+skip-draft-pages`) so
   the two layouts never share a namespace. If the drafter's rows are skipped, a hit is still exact (verify rejects).
c) **DSA indexer (fp8):** the K3 Store layout is `DenseKVByteCodec`, which moves `k_cache` + `index_cache`
   (+ `index_scale` for fp4) of each MLA row's `KVCacheTensor`, i.e. exactly like the MLA cache, per block. K3.1's
   kpool tail (if any) is in the state image.
d) **P/D producer + Store:** `multi[mooncake kv_producer, mooncake_store offload]` is accepted (one offload sub;
   `state_tier_capability` unwraps `multi`; upstream and our tests cover it). Same shape as the LMCache prefill.

## Tests

`tests/test_mooncake_store_k31_ep_prefill.py` (new, CPU, fake Store): chunk = MLA row + FP8 DSA index, KDA slot and
ring skipped; draft pool skipped/kept by `OFFLOAD_SKIP_DRAFT_PAGES`; distinct codec ids; per-request state refused
without the permit; PP8xTP1 + producer under `multi` hosts the tier; 8 per-stage image keys; DCP refused; ring round
trip through a Store image; image/slot mismatch keeps the tier off. Plus upstream's `test_mooncake_store_state_tier.py`
(one test pinned to `OFFLOAD_SKIP_DRAFT_PAGES=0` for the upstream codec id).

**Not run** (login node is off-limits for pytest; no CPU torch there). All touched files `py_compile` clean and a
static check found every imported atom name. Run on a GPU node:

```bash
bash /shared_nfs/rbrugaro/infx_k31_atom/scratch/run_store_tests.sh
```

## Single-node test recipe (not launched)

`driver/store/store_pp8_plan.py`, `store_pp8_run.sh`, `store_pp8_launch.sh` (new; existing scripts unchanged).
Renders the endpoints-dspark 1p8 P/D plan (`overrides/endpoints-1p8-1d16-dspark-nolmc.yaml`), takes the PP8xTP1 DSpark
prefill, makes it one aggregated server on one node (eager kept by default) with `mooncake_store` over 8 per-NIC pools.
Server: `IMG_PREFILL` (`k3pd-atom-pp8-radix:main-pp`) + `HCA_OVERLAY` + this overlay. Masters/owners: as
`store_run.sh`, from `STORE_IMG` (default `rocm/atom-dev:nightly_202612071510`, where they were verified). Stages:
preflight (overlay base md5, server-image Mooncake Store client API, both Mooncake versions), store, weights, serve,
arm (8 "state tier up (StoreStateCodec)" lines, smoke, stall gate, GSM8K x2), client, down.

```bash
# from the login node; DRY_RUN=1 renders only
RUNNER=s1 IP=10.245.152.92 CONC=24 DURATION=1200 OWNER_GIB=100 \
  bash /shared_nfs/rbrugaro/infx_k31_atom/driver/store/store_pp8_launch.sh mc800-dspark
# P/D producer coexistence (startup check only, no decode attached): add PD_PRODUCER=1
```

## Open risks

1. **Mooncake in the endpoints prefill image** is older than the nightly's: the Store client API the connector calls
   (`batch_put_session_*`, `batch_put_from`, `batch_get_into`, ...) may be missing or protocol-incompatible with the
   nightly master. The preflight stage checks the API and records versions; if it fails, the fix is mounting a newer
   `mooncake` package (e.g. `MC5584_MOUNTS`-style) or running masters/owners from the same image. Unverified.
2. **`MC_NUM_QP_PER_EP=1` is process-wide**: the Store refuses anything else, so the P/D producer's RDMA engine also
   runs one QP per endpoint (P->D bandwidth may drop).
3. **HBM headroom**: the state tier's 2 lanes per stage (2 x image bytes, stage 7 includes the ring) plus the Store
   load/save pools (1024 + 256 MiB) are allocated after KV sizing; GMU 0.95 with `ATOM_KV_HIP_GEM_POOL=1` may OOM.
   Lower with `GMU=0.93`.
4. **dma-buf registration**: Store `register_buffer` of HBM on top of the GEM pool and the P/D registrations; the
   KFD double count seen before (roadblock C2) could reappear.
5. Aggregated PP8 decode with the drafter has not been run on this stack before (P/D only); a failure there would be
   unrelated to the Store. Upstream says K3 on the Store "has not run on GPU".
6. #4254 absent: Store loads start at schedule time, not mid-forward (it would be off here anyway).
