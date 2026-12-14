# Kimi-K3.1 TP8/DCP8 prefill: router gate + latent down-projection on local rows (plan item #8, 2026-12-10)

Plan: `notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md` item #8. Profile: `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md`
§1, §3.2, §4 #2. Row-tail design: `notes/TP8_DCP8_MOE_ROWTAIL_COLLECTIVES_2026-12-10.md`.
Tags: [M] measured (source given), [R] read in code or PR text, [I] inferred.

## TL;DR

- **Branch `infx/k31-tp8dcp8-router-local`** (rbrugaro-amd/ATOM fork), off `infx/k31-tp8dcp8-rowtail-comm-v3` @`cf934a683`.
  Three commits, all default off:
  - `6f75c2bd0` `ATOM_K3_ROW_TAIL_LOCAL_FRONT=1`: router gate + latent down-projection on this rank's 1/8 rows, then
    two all-gathers (logits [T, 896], latent [T, 3584]) at a new never-quantized gather site `moe_front`.
  - `83a326eca` GPU test (8 GPUs): local vs replicated front per backend, numerics + timing.
  - `5a3198485` `ATOM_K3_ROW_TAIL_FLY_AG_CA=1`: with `ATOM_K3_ROW_TAIL_COMM=fly`, the exact all-gathers take ca's IPC
    gather (faster than FlyDSL's RAW gather at TP8). Found while measuring #8; it also speeds up the front gathers.
- **Serving tree:** `src/atom-k31-tp8-router-local` (detached worktree at `5a3198485`). Dev worktree:
  `scratch/atom-k31-tp8-router-local`. Pushed to `rbrugaro-amd/ATOM` (no force-push, no upstream post).
- **Correction to the plan's −6 to −8%.** The plan assumed the 4,480-wide gather *replaces* the 7,168-wide MoE-input
  gather. It cannot: the shared experts are TP-sharded (column-parallel gate_up), so they still need every row of the
  normalized input. The front gathers come **on top of** it. Net per layer is GEMM savings minus a 73 MB gather.
- **Numerics [M, GPU test]:** latent bit for bit; logits within rel L2 4-5e-5 (another GEMM kernel at M=1024 for
  N=896); no row's top-16 expert set changed (random inputs, 8K-16K rows).
- **Per-layer microbench [M]** (8 GPUs, T=8192, `runs/20261210T0913Z_router-local-variants`): replicated front 420-432 µs;
  local front (two gathers) 273 (ca) / 303 (fly RAW) / 309 (NCCL) µs: −120 to −150 µs per MoE layer, −11 to −14 ms
  per 8K step predicted. With `FLY_AG_CA` the two gathers that already existed (MoE input, residual) also go 324 → 281 µs.
  In the server the replicated pair cost less than in the microbench (bf16 GEMM category 46.7 → 19.7 ms, −27 ms), and the
  front gathers added +20 ms on fly RAW, so the flag alone gave −4 ms; with ca gathers it gives −10.5 ms (table below).
- **Server A/B [M]** (node 165, solo TP8/DCP8 prefill, 8K steps at 136K context, all arms fly INT8 row tail, overlap off):

  | arm | tree | extra env | 8K-step span | Δ vs base | GSM8K 400 |
  |---|---|---|---|---|---|
  | base | `src/atom-k31-tp8-rowtail-comm` | — | 375.2 ms | — | (0.9925, 0719Z) |
  | agca | `src/atom-k31-tp8-router-local` | `FLY_AG_CA=1` | 367.2 ms | −8.0 ms (−2.1%) | — |
  | new | `src/atom-k31-tp8-router-local` | `LOCAL_FRONT=1` | 371.0 ms | −4.2 ms (−1.1%) | 0.9900 |
  | **new_agca** | `src/atom-k31-tp8-router-local` | `LOCAL_FRONT=1 FLY_AG_CA=1` | **356.7 ms** | **−18.5 ms (−4.9%)** | **0.9900** |

  `LOCAL_FRONT` is worth −10.5 ms on top of `FLY_AG_CA` (it needs fast gathers: on FlyDSL's RAW gather the new 73 MB
  gather eats most of the 27 ms of GEMM it saves). GSM8K 0.9900 vs 0.9925 is one question of 400; InferenceX gate 0.90.
- **Next run:** prefill tree `src/atom-k31-tp8-router-local` (`5a3198485`) + `ROWTAIL_AITER=1`, prefill env
  `ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 ATOM_K3_ROW_TAIL_LOCAL_FRONT=1 ATOM_K3_ROW_TAIL_FLY_AG_CA=1`
  = override `overrides/nightly-tp8dcp8-1p2d-c64-r2-int8rowtail-routerlocal.yaml` (§8). It does not yet contain item #9
  (`infx/k31-tp8dcp8-attnres-local`); the two branches conflict textually in `model.py` / `envs.py` / docs (§8).

## 1. What runs today [R]

`KimiDecoderLayer.post_attention_forward` (row tail, TP8 steps ≥ 4096 tokens, never captured):
RS(attn partial) → AttnRes on local rows → **AG(normed MoE input, 7168)** → on every rank, on all T rows:
**gate 7168→896 (bf16)**, **latent down 7168→3584 (bf16)**, fp4 routed experts → RS(routed) → norm/up on local rows →
shared experts on all rows → RS(shared) → fold → AG(residual).

- Gate and latent down are `ReplicatedLinear` with `quant_config=None` / excluded from quant, so `tgemm.mm` BF16.
- Profile: 106 + 286 µs per layer, ~36 ms per 8K step [M profile §1]; 420-455 µs per layer in my microbench (both GEMMs,
  T=8192, same image).
- The experts are TP-sharded on the intermediate dim (`FusedMoE`, `reduce_results=False`), so they need every row of
  `routed_input` and `router_logits` on every rank. The shared experts (`KimiMLP`, column/row parallel) need every row of
  the normalized input.

## 2. Upstream check (12-10 ~09:00 UTC) [R]

- `git -c gc.auto=0 fetch origin main whx/k31-perf` in `atom/`: main = `f2d991dfc` (#4277). `tp_rows.py` / the row tail
  unchanged; nothing row-shards the router or the latent down.
- **#3320** ("Run Kimi-K3.1's MoE front linears as one BF16 GEMM", `0bdad678b`, merged only into `whx/k31-perf`): stacks
  shared gate_up + gate + latent down into one BF16 weight and runs one `tgemm.mm` in `split_moe_forward`. Its own text:
  "The dual-stream and row-sharded paths ... keep the three GEMMs", and it needs the shared gate_up in BF16 (ours is FP8
  online-quantized). Not the replication; **not ported**. The follow-up `2ebff5993` (#3375, same branch) passes the
  latent to the experts as a row-strided view, which needs aiter#7993 (not in image aiter b1bf2baa) — hence our two
  gathers produce contiguous tensors directly instead.
- **#4209** (k3-455-dev, open): router gate + latent down as one GEMM, gfx1250 only. Not applicable.
- **#4261** (open, Muse Spark gfx950): row-sharded TP+EP prefill; router and `pre_expert_proj` on local rows, all-gather of
  expert input and routing. Same idea, different model; it has no TP-sharded shared experts, so it can drop the hidden
  gather, which K3 cannot.
- FusedMoE already has the pattern of routing on the row owner and gathering top-k weights/ids instead of logits (the DP
  gather in `forward_impl_graph`, `pack_routed_rows`). Not used here (see §6, follow-ups).

## 3. Design

### Commit `6f75c2bd0`: `ATOM_K3_ROW_TAIL_LOCAL_FRONT`

- `atom/models/kimi_k3/model.py`:
  - `row_local_front(gate, down_proj, hidden_rows, rows)`: `gate(hidden_rows)` and `down_proj(hidden_rows)` on the
    rank's `[chunk, 7168]` rows (the rows AttnRes already produced locally), then `rows.gather(..., SITE_MOE_FRONT)` for
    each. Returns full `[T, 896]` logits and `[T, 3584]` latent, contiguous, pad rows dropped.
  - `KimiSparseMoeBlock.row_tail_local_front = row_shardable and envs.ATOM_K3_ROW_TAIL_LOCAL_FRONT`.
  - `post_attention_forward` computes the front before the MoE-input gather and passes it to `row_sharded_moe(...,
    front)`, which then skips gate/down and uses the gathered hidden only for the shared experts.
  - Under `ATOM_K3_ROW_TAIL_SHARED_OVERLAP` the front gathers are issued before the alt stream forks, so TP collectives
    stay serialized (the invariant of the overlap commit).
- `atom/distributed/tp_row_comm.py`: new site `SITE_MOE_FRONT = "moe_front"`. Only `SITE_MOE_INPUT` can be quantized, so
  the front is RAW/exact on every backend, `FLY_AG_QUANT` included.
- Why two gathers and not one of `[latent | logits]` [M, variants run]: at T=8192 fly, one 4480-wide gather + the two
  split `.contiguous()` copies = 334 µs; two gathers = 303 µs; merged GEMM + one gather + copies = 309 µs. The aiter
  in the image needs a contiguous latent on the tuned fused-MoE path.
- `envs.py` + `docs/environment_variables.md`: `ATOM_K3_ROW_TAIL_LOCAL_FRONT` (bool, default 0).

### Commit `5a3198485`: `ATOM_K3_ROW_TAIL_FLY_AG_CA`

- `RowComm.all_gather`: with the fly backend, an unquantized gather takes `group.all_gather(use_custom=True)` when
  `ca.should_custom_ag(x)` accepts it; quantized gathers and all reduce-scatters stay on FlyDSL. Same bytes.
- Measured [M]: [1024, 7168] 281 (ca) vs 324 µs (fly RAW) (`runs/20261210T0634Z_rowtail-comm-bench`); [1024, 4480] 182
  vs 212 µs. Cache key of `row_tail_comm` gains the flag.

### Tests

- CPU (`tests/models/test_kimi_k3_row_tail.py`, `tests/distributed/test_tp_row_comm.py`; 8 threaded fake ranks):
  - layer with the flag == flag off, bit for bit (block-closing and mid-block layers, 4096/4101 tokens), kernel and
    collective order and gathered widths [896, 3584, 7168, 7168] checked;
  - with the shared overlap (order: gate, AG, down, AG, AG(hidden), fork, ...);
  - on a comm backend: sites front, front, input, residual; ca calls RS 3 / AG 4;
  - gathered logits/latent contiguous and exact; FP32 logits stay FP32; constructor flag (default off, TP8 only);
  - fly never quantizes the front site; `FLY_AG_CA` exact / quantized-MoE-input / ca-refuses paths; env default and cache.
- GPU (`tests/models/test_kimi_k3_row_tail_local_front_gpu.py`, 8 GPUs, production TP group, real `tgemm.mm`): per
  backend nccl/ca/fly and T = 8192/8197/16384: gathered rows == owner's bit for bit; logits/latent within rel L2 2^-8 of
  the replicated GEMMs (bitwise reported); top-16 set changes reported; timing.

## 4. Unit-test results [M]

`runs/20261210T0909Z_router-local-unit` (first version, one 4480-wide gather) and `runs/20261210T0919Z_router-local-unit`
(two gathers + FLY_AG_CA), node 165, image nightly1204 + `src/aiter-qr-rs-ag`:

| | result |
|---|---|
| CPU, router-local tree (row tail, tp_row_comm, envs) | 0919Z: 247 passed, 1 failed = a cache-key literal in `test_tp_row_shard_routes_through_the_row_tail_comm`, fixed in `5a3198485` (re-run: see §5) |
| CPU, base tree cf934a683 | 229 passed |
| GPU front test | PASS (both runs) |
| GPU `test_tp_row_comm_gpu.py` (ca, fly required) | PASS |

GPU front test numbers (0919Z, two gathers, T=8192): logits rel L2 4.1e-5 (not bitwise), latent bitwise, 0% top-16 sets
changed; replicated → local+gather: nccl 446 → 315, ca 441 → 278, fly 443 → 305 µs per layer. T=16384: nccl 792 → 533,
ca 781 → 489, fly 785 → 548.

## 5. Server A/B (solo TP8/DCP8 prefill, R2 override, 136K-context trace, real-AL GSM8K)

Script: `notes/tp8dcp8/router_local/ab.sh` (arms one at a time through `validate/d5_rowtail_comm.sh` →
`solo_prefill.sh`; overlay `src/aiter-qr-rs-ag` on both trees; `PHASES="warm profile@PROF_CTX=136000"`). Breakdown:
`notes/tp8dcp8/router_local/cats.py` (per-category medians of the steady 8K steps, rank 0, via `rowtail_breakdown.py`).

Runs: `runs/20261210T0930Z_k31-tp8-routerlocal-base`, `..0958Z_..-agca`, `..0938Z_..-new`, `..0947Z_..-new_agca`.

| ms per 8K step (rank 0, median) | base | agca | new | new_agca |
|---|---|---|---|---|
| **GPU span** | **375.2** | **367.2** | **371.0** | **356.7** |
| all collectives (`rowtail_breakdown`) | 113.0 | 104.2 | 133.1 | 119.8 |
| Dense GEMM bf16 (router + latent down + up, f_b, qkv_a) | 46.7 | 46.8 | **19.7** | **19.7** |
| MoE fp4 GEMM | 52.3 | 52.2 | 52.7 | 52.1 |
| MoE routing / sort / quant | 16.1 | 15.9 | 15.9 | 15.9 |
| AttnRes fused | 25.9 | 26.0 | 25.7 | 25.9 |
| everything else (fp8 GEMM, MLA, KDA, indexer, norms) | ~121 | ~122 | ~122 | ~121 |
| GSM8K 400 (real AL) | — | — | 0.9900 | 0.9900 |

(`trace_breakdown`'s "all-gather (DCP)" bucket also catches the ca gather kernels, so only the comm total is compared.)

Server log check (new_agca): `all_gather of [1024, 896] / [1024, 3584] / [1024, 7168] via ca`, `reduce_scatter ... via
fly(int8)`, `router gate + latent down-projection on local rows (1024 rows per rank of 8192)`, on all 8 ranks.

## 6. Decode: is a decode variant worth it? [R/I]

**No, not this design, and not now.**
- The row tail only runs on TP8 steps of at least 4096 tokens (`takes_row_tail`). A decode step is 5-80 rows
  (B ≤ 16 × 5 with DSpark), so it never takes it, and the flag changes nothing on the decode.
- On a decode step the replicated router/latent GEMMs are **weight-bandwidth bound, not row bound**: each rank reads the
  whole 12.8 MB gate + 51 MB latent-down bf16 weights per layer whatever its row count. Running them on 1/8 of the rows
  saves nothing. The decode lever is to split the *weights* (N-split: each rank 112 experts' logits and 448 latent
  columns, then an all-gather of [B, 4480]) or to shrink them (FP8, plan item #18).
- **Mono decode (r2b, most steps ≤ 64 rows)** runs router + latent inside K2 (`mono/kernels/layer.py`: CTAs 160-243
  "router parts (28) and latent parts (56): weights first", issued under o_proj and the AttnRes chain), so the read is
  largely hidden already. An N-split would put a cross-rank exchange on the critical path of every layer (route needs
  all 896 logits, the TP-sharded experts need the full latent), ~3-5 µs × 92 ≈ 0.3-0.5 ms per step, against a hidden
  read [I]. Not worth it without a K2 trace showing the router/latent CTAs on the critical path.
- **Non-mono decode steps (> 64 rows, 13-22% of samples)**: profile §3.2 puts the replicated router + down at about
  (8.9 + 29) µs × 92 ≈ 3.5 ms at B=16. N-split + a small ca all-gather (~15 µs × 92 ≈ 1.4 ms) → about −1.6 ms on those
  steps only, ~−0.3 ms averaged [I]. Item #18 (FP8 weights, config only, needs a GSM8K gate) gets ~half of that with no
  code. Low priority.

## 7. Follow-ups (not done) [I, sized from the microbench]

| item | per MoE layer at 8K | per 8K step | notes |
|---|---|---|---|
| Gather top-k weights/ids (128 B/row) instead of logits (1,792 B/row); route on the owner | ~−30 µs gather, −routing on 7/8 rows | ~−3 to −5 ms | FusedMoE already does this for its DP gather (`_route` → `pack_routed_rows` → `_run_experts`); needs a public "pre-routed" entry, and the FlyDSL herd step decided on the full row count |
| Gather the latent in the experts' MXFP4 wire (+ e8m0 scales): 59 → 16 MB | ~−110 µs | ~−10 ms | bitwise if the MoE's own per-1x32 quant is the same; needs the TP a4w4 path to take `x_scale` (MoRI FP4 dispatch already feeds it) |
| Overlap the local GEMMs (~92 µs) with the MoE-input gather on the alt stream | ≤ −90 µs | ≤ −8 ms | CU contention with the ca/fly gather kernels; measure |
| One merged gate+down GEMM at M=1024 (77 vs 92 µs) | −15 µs | −1.4 ms | weight re-pointing like #3320; small |
| Tune bf16 GEMMs at M = 512-2048, N = 896 / 3584, K = 7168 (now 92 µs for both at M=1024, 4.6× faster for 8× fewer rows) | ? | ? | `src/gemm-k31-tp8dcp8-prefill` has no rows for these shapes |

## 8. Next run and integration

- **Prefill tree:** `PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-router-local` with `ROWTAIL_AITER=1` (overlay `src/aiter-qr-rs-ag`,
  needed for fly). **Prefill env:** `ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 ATOM_K3_ROW_TAIL_LOCAL_FRONT=1
  ATOM_K3_ROW_TAIL_FLY_AG_CA=1` (overlap off), as `overrides/nightly-tp8dcp8-1p2d-c64-r2-int8rowtail-routerlocal.yaml`:
  `R2=1 ROWTAIL_AITER=1 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-router-local DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r2b
  OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r2-int8rowtail-routerlocal.yaml bash driver/launch_tp8dcp8.sh`.
- **With item #9** (`infx/k31-tp8dcp8-attnres-local` @`85f168678`, `ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES`, −6.1%): both branch
  off `cf934a683`. `git merge-tree` reports conflicts in `model.py` (imports/`logger`, and the `row_sharded_moe(...)` call in
  `post_attention_forward`: #9 passes `tail_rows`, #8 adds `front`), `envs.py` and the docs table (adjacent inserts). The
  logic is orthogonal: #8 changes what feeds the routed experts, #9 the residual gather and the next layer's AttnRes, so
  the resolution is `row_sharded_moe(rows.gather(hidden_rows, SITE_MOE_INPUT), tail_rows, prefix_rows, front)` with
  `front` from `rows` (its gathers are not `SITE_RESIDUAL`, so `_ResidualRowsStay` passes them through). A combined tree
  needs its own CPU + GPU tests and a solo A/B before the 3-node run.
- **Upstream (later, not posted):** self-contained ATOM change (`row_local_front` + a gather site + flag); the
  `FLY_AG_CA` commit depends on the fly backend, i.e. on aiter #9522 (draft, on #8509).

## 9. Stacked prefill r3 (#8 + step-prof + #9), desk-built 2026-12-10 ~10:15 UTC

- **Branch `infx/k31-tp8dcp8-prefill-r3`** (pushed to rbrugaro-amd/ATOM), on `5a3198485` (this branch's head):
  - `62526b7e3` = step-prof `6a873257f` (`ATOM_STEP_PROFILE`, default off), cherry-picked clean;
  - `b6285b49e` = `c77af25a6` (`AttnRes.mix_rows`), clean;
  - `8deff4658` = `85f168678` (`ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES`), conflicts resolved: one `logger`, the merged
    `tp_row_comm` import, `row_sharded_moe(rows.gather(hidden_rows, SITE_MOE_INPUT), tail_rows, prefix_rows, front)`
    with `front = row_local_front(..., rows)`, adjacent `envs.py` / docs entries kept both;
  - `b3c7230e6` test: both flags on, the five-layer hand-off stack stays bit for bit (gate/down on chunk rows in every
    row tail, +2 gathers each, wired pairs still place their residual).
- **Serving tree:** `src/atom-k31-tp8-prefill-r3` (detached at `b3c7230e6`). Dev worktree `scratch/atom-k31-tp8-prefill-r3`.
- **Override:** `overrides/nightly-tp8dcp8-1p2d-c64-r3.yaml` = r2-int8rowtail + `ATOM_K3_ROW_TAIL_FLY_AG_CA=1`
  `ATOM_K3_ROW_TAIL_LOCAL_FRONT=1` `ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1` `ATOM_STEP_PROFILE=1` (step-prof is stacked).
- **Tests:** `notes/tp8dcp8/prefill_r3/unit_tests.sh` (union of both branches' CPU lists + `test_step_profile.py` on r3 and on
  base, plus the #8, #9 and row-comm GPU tests); solo A/B `notes/tp8dcp8/prefill_r3/ab.sh` (base / r3 / r3_prof).
- **Unit tests [M]** (`runs/20261210T1201Z_prefill-r3-unit`, node 165, nightly1204 + `src/aiter-qr-rs-ag`): CPU union on
  r3 432 passed / 6 failed, base 383 passed / the same 6 failed (all `tests/test_kimi_k3_dspark_gqa.py`, pre-existing):
  PASS. GPU: #8 front PASS, #9 `test_kimi_k3_attn_res_rows_gpu.py` 12 passed, `test_tp_row_comm_gpu.py` (ca, fly
  required) PASS. (This job overlapped the start of the pd-finish "prof" arm at 12:01Z: the lock was briefly absent.)
- **Solo A/B of r3:** not run yet (`notes/tp8dcp8/prefill_r3/ab.sh base r3 r3_prof`, ~30 min), waiting for node time.

