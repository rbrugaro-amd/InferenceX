# Kimi-K3.1 TP8/DCP8 prefill: the next layer's AttnRes mix on local rows (plan item #9, 2026-12-10)

Plan: `notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md` item #9. Profile: `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md`
§1 (AttnRes fused 26.3 ms per 8K step) and §4 row 4. Row-tail design: `notes/TP8_DCP8_MOE_ROWTAIL_COLLECTIVES_2026-12-10.md`.
Kernel study: `notes/ATTNRES_P5_2026-12-09.md`. Sibling: `notes/TP8_DCP8_ROUTER_LOCAL_ROWS_2026-12-10.md` (item #8).
Tags: [M] measured (source given), [R] read in code, logs or PR text, [I] inferred.

## TL;DR

- **Branch `infx/k31-tp8dcp8-attnres-local`** (rbrugaro-amd/ATOM fork), off `infx/k31-tp8dcp8-rowtail-comm-v3`
  @`cf934a683`. Two commits, default off:
  - `c77af25a6` `AttnRes.mix_rows` / `apply_attn_res_rows`: an attention-residual site run on some rows of a step with
    the whole step's launch config (bit-identical rows), and a caller-owned prefix buffer. No caller on its own.
  - `85f168678` `ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1`: between two row-tail layers the residual stays on each rank's rows;
    the next layer's attention-input mix runs on those rows and its output (fp8 + scales on KDA layers, bf16 on MLA
    layers) is all-gathered instead of the residual.
- **Serving tree:** `src/atom-k31-tp8-attnres-local` (detached worktree at `85f168678`). Dev worktree:
  `scratch/atom-k31-tp8-attnres-local`.
- **Numerics: bit-identical by construction** (per-token kernel, same launch config, exact gathers), checked by CPU tests
  on 8 simulated ranks and a GPU kernel test; GSM8K below.
- **Same number of collectives per layer;** the gather after a local KDA mix moves fp8 (half the bytes of the residual).
- **Measured [M] (node 241, solo prefill, 8K steps at 136K context, both arms on the fly int8 row tail):**
  **372.4 → 349.7 ms per 8K step (−22.7 ms, −6.1%)**. AttnRes 25.6 → 9.4 ms; collectives 115.1 → 107.6 ms. The 136K
  request took 6.75 → 6.35 s (−6.0%).
- **GSM8K 400 (real AL):** base 0.9900, local 0.9850. Both pass InferenceX's 0.90 gate and the plan's 0.98 gate. The gap is
  within run-to-run noise: base and local flip 4 questions, and base against the earlier `flyint8_ovl` arm (same numerics)
  flips 3 (§5).
- **Next run:** `PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-attnres-local` with `ATOM_K3_ROW_TAIL_COMM=fly
  ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1` in the prefill env, aiter overlay
  `src/aiter-qr-rs-ag` (§5).

## 1. What runs today [R]

Per MoE layer on a TP8 step of ≥ 4096 tokens (`post_attention_forward`, row tail):
RS(attn partial) → `mlp_attn_res` on local rows (18 µs) → AG(normed MoE input) → MoE → RS(routed), RS(shared) → fold →
**AG(residual, [T, 7168] bf16)**. The next layer then runs `self_attention_attn_res` (block mix + input RMSNorm + per-token
fp8 quant on the KDA layers) **on all T rows on every rank**, which is the 26 ms per 8K step in the profile.

The mix is one Triton program per token; the residual is only read row by row; the rows a rank owns in the row tail are
the same rows (`TpRowShard`: rank r owns `[r·chunk, (r+1)·chunk)`). So the gather can move from the residual to the
mix's output, and the mix can run on 1/8 of the rows.

## 2. Upstream check (12-10 ~09:00 UTC) [R]

- ROCm/ATOM main `f2d991dfc` (3 commits after `9a59c3c08`, none in `models/kimi_k3`, `attention_residual`, `tp_rows`).
  Main's row tail (#3587) row-shards only the tail's own mix; the next layer's mix runs on gathered rows.
- Open PRs (`attn_res`, `row kimi` queries): #1890 (bank cat fusion, old), #4209 (k3-455-dev router + latent as one GEMM,
  gfx1250), #4334/#4244/#4181 (Mono K1/K2 decode). Nothing moves the residual gather or row-shards the next mix.
  The k3-455-dev line folds per-1x128 E8M0 quant into AttnRes for decode (`5186fbaeb`, `f51b5319e`), not this.
- So the change is new.

## 3. Design (branch `infx/k31-tp8dcp8-attnres-local`)

### Commit 1: `c77af25a6` run a site on some rows with the step's launch config

- The kernel's launch config is picked by the call's token count (`_pick_attn_res_config`). On the fp8-quant path it
  changes at 2048 tokens (8 → 4 warps), and the warp count changes the fp32 reduction order, so a 1024-row launch would
  not give the same bits as the 8192-row one (P5 note: `num_warps` changes bits). bf16 output already uses one fixed
  config.
- `_apply_attn_res_impl(..., config_tokens=, prefix_buffer=)`: launch config as for `config_tokens`; folded prefix written
  into a caller buffer (this rank's slice of a full-size tensor) instead of a new tensor.
- `apply_attn_res_rows` (direct launch, for callers already inside an opaque op), `AttnRes.mixes_rows` (static: the site
  always mixes and never closes a block), `AttnRes.mix_rows`.

### Commit 2: `85f168678` `ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES`

- **Wiring (model init, `wire_row_handoffs`).** A hand-off layer i → i+1 is wired when both take the row tail
  (`post_attention_op`) and layer i+1's `self_attention_attn_res` mixes and does not close a block. A closing layer
  banks its prefix into the block bank, which later sites (and the drafter aggregate tap, and the output mix) read whole,
  so its input must be whole. The last layer of a stage never hands off (the output mix / PP send read it whole).
  K3.1 (93 layers, block 12, layer 0 dense): **84 of 92 hand-offs wired**.
- **Runtime (`hands_off_rows`, asked of the sender by both sides in the same forward).** A row-tail step (the same
  `takes_row_tail`: ≥ 4096 tokens, above the stream threshold, not capturing, no TBO) and no hook that could read the
  hand-off whole: no forward hook on the sender (DSpark's aux tap of a layer's output) and no forward pre-hook on the
  receiver (a "capture input" tap). The DSpark GQA drafter taps layers 75, 79, 83, 87 and 91 [M server log]. Four of
  those hand-offs are wired (83 → 84 is not, because 84 closes a block), so **80 hand-offs run local** on the prefill.
- **Sender.** `row_sharded_moe` is unchanged. `post_attention_forward` passes it a `rows` wrapper whose residual gather
  (site `residual`) becomes `TpRowShard.place`: the rank's rows written into a `[T, H]` tensor, the other rows left
  unwritten. The two zero addends stay as today.
- **Receiver.** `forward()` routes `self_attention_attn_res` through a new opaque op `kimi_k3_attn_res_rows_forward`
  (returns `(mixed, scale, prefix)`, every output `[T, ...]`, so torch.compile sees fixed shapes and no branch). Inside:
  if the sender handed off locally, `mix_rows` on the rank's real rows (prefix, bank window, both addends), prefix into
  this rank's slice of a fresh `[T, H]` tensor, then exact all-gathers of the mix (`attn_input` site): fp8 data and fp32
  scales as bf16 words (two gathers), or the bf16 mix (one gather). Otherwise it runs the site as before.
- **The receiver's own row tail** reads only `rows.shard(prefix_sum)`, i.e. its own rows: unchanged.
- **Why bit-identical:** each row is computed by the same kernel, same config, same inputs; the gathers are byte copies
  on every backend (NCCL, ca, fly RAW); padded last-rank rows are never read.
- **Cost moved:** per wired layer the residual gather (117 MB) is replaced by the mix gather (58 MB + 32 KB on KDA layers,
  117 MB on MLA layers), plus one `[T/8, H]` copy for `place`. Mix work drops to 1/8.

### Tests

- CPU (`tests/models/test_kimi_k3_row_tail_local_attn_res.py`, 8 simulated ranks, reusing the row-tail test's group and
  layer builder): a 5-layer stack (mid-block, closing and post-closing layers) is bit-identical with the flag on at
  4096/4101 tokens, with every placed residual poisoned to NaN off the rank's rows; same number of gathers, three
  whole-step mixes replaced by row mixes with `config_tokens = T`; fp8 attention input (gathered bytes and scales equal);
  below the floor / at the stream threshold / under capture the launch log is unchanged; a hooked hand-off stays whole;
  wiring; fake dispatch; `place`; the flag's default.
- CPU (`tests/model_ops/test_kimi_k3_attn_res_rows.py`): dispatch and argument checks.
- GPU (`tests/model_ops/test_kimi_k3_attn_res_rows_gpu.py`): every rank's rows of a 4101/8192/8197-token step, bf16 and
  fp8, B = 1 and 5, match the whole-step launch byte for byte (scales too); prefix lands in the buffer.

## 4. Overlap with the router-local branch (`infx/k31-tp8dcp8-router-local` @`5a3198485`)

- Different functions and flags: theirs changes `row_sharded_moe` (`front` argument) and adds `row_local_front` and the
  `moe_front` gather site; mine leaves `row_sharded_moe` alone and adds the receiver op, `wire_row_handoffs`,
  `TpRowShard.place` and the `rows` wrapper. Their `moe_front` gathers are not the `residual` site, so the wrapper passes
  them through.
- `git merge-tree` of the two heads: textual conflicts only, in `model.py` (both add `import logging` / `logger`, and
  both edit the one `moe.row_sharded_moe(...)` call in `post_attention_forward`), `envs.py` and
  `docs/environment_variables.md` (adjacent new entries). Resolution: keep both imports/entries, one `logger`, and the
  call `moe.row_sharded_moe(rows.gather(hidden_rows, SITE_MOE_INPUT), tail_rows, prefix_rows, front)`.
- Their `ATOM_K3_ROW_TAIL_FLY_AG_CA=1` (exact gathers on ca under `fly`) also serves this branch's mix gathers.

## 5. GPU validation (node 241, runner s1, 2026-12-10)

**Unit tests** (`notes/tp8dcp8/attnres_local/unit_tests.sh`, nightly1204 image with the tree mounted, `runs/20261210T0934Z_attnres-local-unit`):
- Result: **PASS**. The new tree has 420 passed and 6 failed; the base tree has 383 passed and the same 6 failed.
- The 6 failures are pre-existing `tests/test_kimi_k3_dspark_gqa.py` draft-pool and builder cases.
- The 37 new tests pass, including the 12 GPU byte-equality cases.

**Server A/B** (`notes/tp8dcp8/attnres_local/ab_arms.sh`, which runs `validate/d5_rowtail_comm.sh` → `solo_prefill.sh`):
- Server: the profile's "solo-graphs" TP8/DCP8 prefill server, R2 override, aiter overlay `src/aiter-qr-rs-ag`, real-AL
  GSM8K 400, then the 136K torch-profiler phase.
- Table: `notes/tp8dcp8/attnres_local/attnres_breakdown.py`, rank 0, 15 steady 8K steps per arm.

| | base | local | Δ |
|---|---|---|---|
| run | `runs/20261210T0936Z_k31-tp8-attnres-base` | `runs/20261210T0952Z_k31-tp8-attnres-local` | |
| tree | `src/atom-k31-tp8-rowtail-comm` @`cf934a683` | `src/atom-k31-tp8-attnres-local` @`85f168678` | |
| env | `ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8` | same + `ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1` | |
| **GPU span per 8K step** | **372.4 ms** | **349.7 ms** | **−22.7 ms (−6.1%)** |
| AttnRes fused | 25.6 | 9.4 | −16.2 |
| collectives (all) | 115.1 | 107.6 | −7.5 (fp8 mix gathers on KDA layers) |
| memcpy/memset | 0.1 | 0.6 | +0.4 (`place`) |
| KDA / fp8 GEMM | 12.8 / 45.5 | 13.3 / 46.0 | +0.5 / +0.5 (noise or contention) |
| MoE, MLA, bf16 GEMM, norm/misc | 51.3, 27.8, 45.5, 16.5 | 51.4, 27.8, 45.4, 16.6 | ±0.1 |
| 136K request / 147K request | 6.754 / 6.980 s | 6.346 / 6.640 s | −6.0% / −4.9% |
| GSM8K 400 | 0.9900 | 0.9850 | both PASS (≥ 0.98) |

Notes:
- The base arm (372.4 ms) agrees with the row-tail A/B's `flyint8_ovl` (377.4 ms on runner s0, overlap on).
- Server log, local arm: `84 of 92 layer hand-offs keep the residual on local rows`. Gathers taken:
  - `[1024, 3584] bf16 via fly_raw`: the fp8 mix as words;
  - `[1024, 2] bf16 via fly_raw`: the scales;
  - `[1011, 2] via nccl` on one short step whose rows are not a multiple of 4 (fly needs 16-byte blocks), exact either way.
- GSM8K is not bitwise-comparable across servers. Base and local give identical text on 282 of 400 questions.
  Base and `runs/20261210T0719Z_k31-tp8-rowtail-flyint8_ovl` (same numerics, other node) agree on only 273 of 400, with
  3 correctness flips against 4 here. So batch-dependent decode/serving nondeterminism dominates. Exact equality of the
  prefill is what the CPU stack test and the GPU kernel test check.

**Next run (R2 or later):**
- Prefill tree: `PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-attnres-local` (`ROWTAIL_AITER=1`, overlay `src/aiter-qr-rs-ag`).
- Prefill env: `ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1`, the R2
  int8 override plus the flag.
- Stacked with the router-local branch: see §4. That needs a merge branch, not made here.

## 6. Follow-ups

- The row tail returns two `torch.zeros_like` `[T, H]` addends per layer (2 × 117 MB memset, ~4 ms per 8K step [I]);
  with local hand-offs the receiver reads only its rows of them.
- fp8 mix + scales: one gather instead of two (`QuickRsAg.all_gather_parts`, or packing).
- Block-closing receivers (7 of 92 hand-offs) could go local too by gathering the closed bank slot.
