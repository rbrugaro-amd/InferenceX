# Kimi-K3.1 TP8/DCP8 prefill: the row-tail all-gathers after r4 (prefill r5, 2026-12-10, evening)

Goal: cut the ~4.6 exact bf16 all-gathers per MoE layer that r4 leaves in the prefill row tail (59.0 ms of a ~339 ms 8K
step at ~115K context, `notes/TP8_DCP8_REPROFILE_2026-12-10.md` §1.4). Background: `notes/TP8_DCP8_MOE_ROWTAIL_COLLECTIVES_2026-12-10.md`
(row-tail comm backends), `notes/TP8_DCP8_ROUTER_LOCAL_ROWS_2026-12-10.md` (#8 local front),
`notes/TP8_DCP8_ATTNRES_LOCAL_ROWS_2026-12-10.md` (#9 local hand-offs).
Tags: [M] measured (run given), [R] read in code / PR text, [I] inferred. Node 165 (runner s0), image nightly1204,
aiter overlay `src/aiter-qr-rs-ag`, rank 0 unless noted.

## TL;DR

- **Branch `infx/k31-tp8dcp8-prefill-r5`** (rbrugaro-amd/ATOM fork) = r4 `f485b802c` + 2 commits, all default off:
  - `2f2c61192` perf: `ATOM_K3_ROW_TAIL_MOE_INPUT_FP8`, `ATOM_K3_ROW_TAIL_ROUTED_WIRE`, `ATOM_K3_ROW_TAIL_AG_GROUPED`
    (+ debug `ATOM_K3_ROW_TAIL_WIRE_CHECK`);
  - `e02a7da1f` tests (CPU on 8 simulated ranks, GPU on 8 GPUs).
- **Serving tree `src/atom-k31-tp8-prefill-r5`** (detached at `e02a7da1f`); dev worktree `scratch/atom-k31-tp8-prefill-r5`.
  **Override `overrides/nightly-tp8dcp8-1p2d-c64-r5.yaml`** (workspace commit `26a5a15`) = r4 + the three flags.
- **Design: every new gather is exact.** Nothing is quantized that the consumer does not already quantize the same way:
  - **FP8 MoE input** (`MOE_INPUT_FP8`): with the local front, the MoE-input gather feeds only the shared experts, whose
    `gate_up_proj` (ptpc online quant) quantizes it per token to FP8 anyway. Each rank now runs that very quant on its own
    rows (`LinearBase.quantize_input`) and gathers FP8 data + fp32 scales (7,172 instead of 14,336 B a row).
  - **Routed wire** (`ROUTED_WIRE`): each rank routes its own rows (`FusedMoE.route_rows`, the same per-row biased grouped
    top-16) and MXFP4-quantizes their latent (`quantize_rows_for_experts`, the same `per_1x32_mx_quant_hip` aiter's split
    path runs before it sorts the scales). One gather moves fp4 + top-k weights + top-k ids + e8m0 scales (2,032 instead
    of 8,960 B a row: logits 1,792 + bf16 latent 7,168); `FusedMoE.forward_routed_rows` runs the experts on them through
    aiter's existing "already fp4x2" branch (only `mxfp4_moe_sort`). This is the router-local note's two follow-ups
    (top-k instead of logits, MXFP4 latent) in one wire.
  - **Grouped gathers** (`AG_GROUPED`): each multi-tensor gather (the two above, and #9's fp8 mix + scales) takes one ca
    `all_gatherv` launch instead of one gather per tensor.
- **Bit-identical, measured three ways** [M]: GPU unit test (owner quant / top-k / gather byte-equal to the whole-step
  kernels, every backend, 8192/8197/16384 tokens, 0 top-k set changes); in the server on the real experts
  (`WIRE_CHECK`: 92 layers × routed/shared × 8 ranks, logged at the 1st, 2nd and 10th row-tail step, routed and shared outputs bitwise equal to the plain path, no mismatch); GSM8K below.
- **Measured [M]** (solo TP8/DCP8 prefill, 136K prompt, 8K steps, same recipe and traces as the reprofile):

  | ms per 8K step | r4 (reprofile 1626Z) | **r5 all** (1826Z) | Δ |
  |---|---|---|---|
  | short (steps 0-1) | 317.6 | **292.3** | **−25.3 (−8.0%)** |
  | ~115K (steps 12-15) | 339.1 | **313.3** | **−25.8 (−7.6%)** |
  | steady mean (16 steps) | 327.1 | **304.5** | **−22.6 (−6.9%)** |
  | row-tail collectives (RS + AG + TP AR) at ~115K | 101.6 | **77.9** | −23.7 |
  | row-tail all-gathers (kernel sum, step 13) | 59.0 (425 calls) | **34.9** (276 calls) | **−24.1** |

  Same-session base (r4 tree, 1837Z): 317.8 / 339.0 / 327.2 ms, i.e. the same as the reprofile; per-flag arms in §6.2
  (FP8 input −11.6 ms, routed wire −10.9 ms, grouping −0.2 to −1.9 ms).
- **GSM8K 400 (real AL, `all` arm): 0.9925** (r4 baseline 0.990; InferenceX gate 0.90).
- `ATOM_K3_ROW_TAIL_FLY_AG_QUANT` (FlyDSL INT8 MoE-input gather) is **not** the right tool after #8 and is superseded
  (§3.1): lossy and double-quantized, for the same bytes the exact FP8 wire moves.

## 1. What r4 gathers (8K step, ~115K, rank 0) [M trace / R code]

Per MoE layer (92) the row tail of r4 (fly INT8 RS, `FLY_AG_CA`, `LOCAL_FRONT`, `LOCAL_ATTN_RES`) issues:

| gather | site | per rank at 8K | consumer | calls/step |
|---|---|---|---|---|
| router logits `[1024, 896]` bf16 | `moe_front` | 1.8 MB | routing (per-row top-16) on all rows | 92 |
| latent `[1024, 3584]` bf16 | `moe_front` | 7.3 MB | fused MoE, which MXFP4-quantizes it first | 92 |
| normalized MoE input `[1024, 7168]` bf16 | `moe_input` | 14.7 MB | shared experts only (with the local front), whose gate_up quantizes per-token FP8 | 92 |
| #9 hand-off mix, KDA receivers: fp8 `[1024, 7168]` + fp32 scales | `attn_input` | 7.3 MB + 4 KB | KDA in_proj (fp8) | 57 × 2 |
| #9 hand-off mix, MLA receivers: bf16 `[1024, 7168]` | `attn_input` | 14.7 MB | MLA `fused_qkv_a` (bf16 GEMM, excluded from online quant) | 23 |
| residual `[1024, 7168]` bf16 (hand-offs #9 cannot keep local) | `residual` | 14.7 MB | next layer's whole-row AttnRes | 12 |

Total 425 `allgather_vec<bf16>` calls, 59.0 ms, 139 µs each (reprofile §1.2). The 12 residual gathers left: 7 into
block-closing receivers + the stage's last layer (not wired) and 4 hooked by the DSpark taps (#9 note §3).

## 2. Upstream check (2026-12-10 ~18:00 UTC) [R]

- **ROCm/ATOM main** `f74a2976a` (`git -c gc.auto=0 fetch origin main`, 73 commits past our base): nothing in the row tail,
  `tp_rows.py` or `tp_row_comm.py`; no quantized or pre-routed row-tail gather.
- **Open ATOM PRs** (queries "row tail", "gather", "kimi row"), all whx-sjtu, opened 12-10:
  - #4416 "row tail: reduce-scatter the shared experts on alt_stream" (= our `SHARED_OVERLAP`);
  - #4418 "keep the residual on each rank's rows between layers" (= our #9; it also covers **block-closing receivers by
    gathering the closed bank slot**, which our #9 does not: the 7 hand-offs of §1). No gather quantization ("BF16 mixes
    only");
  - #4419 "run the routed experts without the device row count" (whole-batch MoE sort when all rows are real; −25-28 ms
    per **16K** step on their perf tree, GSM8K pending). Not a gather change, but orthogonal and stackable with this one
    (§7).
  - Nothing routes on the owner or gathers quantized activations for the K3 row tail. Related patterns: FusedMoE's own DP
    gather (`forward_impl_graph` → `pack_routed_rows`: route on the owner, gather top-k + rows in the `routed_rows_wire`),
    MoRI FP4 dispatch (`ATOM_MORI_FP4_DISPATCH`), #4331 (Muse Spark EP top-k ids).
- **ROCm/aiter** (query all_gather / allgather quant): #9522 (draft, FlyDSL Lamport RS/AG with INT8/INT6/INT4 gather levels,
  already in our overlay), #7819 / #7444 (open, FlyDSL SP RS/AG routing), #8587 (merged, MXFP8 all_to_all). **No quantized
  all-gather for this pattern; none needed:** the wires here quantize with the consumer's own quantizer, and the ca
  `all_gatherv` (aiter #6916, in the image) already moves several tensors in one launch.
- So this is new code, built on existing pieces (`pack_routed_rows`-style routing on the owner, aiter's fp4x2 pre-quantized
  fused-MoE branch, `custom_all_gatherv`).

## 3. Options in the brief

### 3.1 `ATOM_K3_ROW_TAIL_FLY_AG_QUANT`: what it does, why it is not in r4 [R]

- `RowComm.all_gather`: with the `fly` backend at a quantized level and the flag on, the **MoE-input** gather (site
  `moe_input`) goes through FlyDSL's quantized all-gather (`QuickRsAg.all_gather(level=INT8)`: groups of 16, E5M2 scale,
  ~1.06 B per element); every other gather is RAW. It never ran in a server arm (the row-tail A/B arms were
  nccl/ca/fly fp-int4 with exact gathers).
- Why not in r4, and why not now:
  - Lossy. Without the local front the gathered input feeds the router and the latent GEMM, so routing can flip.
  - With the local front (#8) the input feeds only the shared experts, which re-quantize it to per-token FP8: INT8 group-16
    → bf16 → FP8 is a double quantization for **the same bytes** the exact FP8 wire moves (1 B/element + 4 B/row).
  - It bypasses `FLY_AG_CA` (quantized gathers stay on FlyDSL, slower than ca at TP8).
  - So `MOE_INPUT_FP8` supersedes it. The flag stays (default off); r5 does not use it.

### 3.2 The other options

| option (brief) | done? | gather bytes a row | exact? | measured |
|---|---|---|---|---|
| quantized MoE-input gather feeding the fp8 consumer | **yes, `MOE_INPUT_FP8`** | 14,336 → 7,172 | yes (consumer's own per-token quant) | microbench 281 → 158 µs per layer; server −11 ms/step (§6.2) |
| INT8 AG (#9522) where the consumer tolerates it | no | — | no | superseded by the exact wires; candidates left are the bf16 MLA mix (23/step, consumer bf16 `fused_qkv_a`) and the residual (never) |
| latent in MXFP4 | **yes, in `ROUTED_WIRE`** | 7,168 → 1,904 (fp4 + e8m0) | yes (fused_moe's own split-path quant, then its own sort) | with top-k: front 192 → 122 µs per layer |
| top-k ids/weights instead of logits | **yes, in `ROUTED_WIRE`** | 1,792 → 128 | yes (same per-row top-k kernel; 0 sets/bits changed) | (as above) |
| residual row-sharded across the seam | already 80 of 92 (#9) | — | — | 12 left (§1): 7 block-closing + last layer + 4 DSpark taps; #4418 covers block-closing via a bank-slot gather (§7) |
| one launch for multi-tensor gathers | **yes, `AG_GROUPED`** | — | byte copy | wire 138 → 122 µs, fp8 input 163 → 158 µs per layer (ca, 8K) |

## 4. Design (branch `infx/k31-tp8dcp8-prefill-r5`)

**`atom/distributed/tp_row_comm.py`**
- `RowComm.all_gather_parts(parts)`: several per-row tensors → each one's gathered rows, bytes unchanged.
  - With `grouped` (`ATOM_K3_ROW_TAIL_AG_GROUPED`): `ca.custom_all_gatherv([uint8 views])` in one launch (≤ 4 tensors,
    ≤ 2 MiB × group size a rank, rows a multiple of 4 bytes; it returns None to decline).
  - Otherwise, or declined: one `all_gather` per part at a new site `SITE_EXACT`, never quantized (FlyDSL RAW or ca or
    NCCL), 1- and 4-byte dtypes as bf16 words (`as_words` / `from_words`), odd row bytes as uint8.
  - The `RowComm` cache key gains `grouped`.
- `pad_rows` pads 1-byte dtypes (fp8, fp4x2, e8m0) as bytes; torch cannot `F.pad` them.

**`atom/distributed/tp_rows.py`**: `TpRowShard.gather_parts` (backend, or NCCL per part), pad rows dropped.

**`atom/model_ops/linear.py`**: `LinearBase.per_token_fp8_input()` (run time: online quant sets the type after loading)
and `quantize_input(x)` = exactly what `forward` runs on a bf16 `x` (`quant_func(x, quant_dtype=params_dtype, scale=None)`).

**`atom/model_ops/moe.py`** (FusedMoE):
- `routed_wire_refusal(rows)`: None only for `Mxfp4MoEMethod` on direct `fused_moe` (no modular kernel, no Triton, no
  HERD, no method wire), per-1x32 fp4x2 weights whose activations fused_moe quantizes to fp4x2 at that row count,
  dynamic scales, no SP MegaMoE / comm-fused, no DP / PCP gather, no fake-EPLB logits, no fused route, no fused shared.
- `route_rows` = `quant_method.select_experts` (what `forward_impl`'s TP path runs, per row).
- `quantize_rows_for_experts` = `get_hip_quant(per_1x32)(x, fp4x2, shuffle=False)`: the split path of aiter's
  `fused_dynamic_mx_quant_moe_sort` at prefill M (> 128 rows), whose sort then runs on the gathered scales.
- `forward_routed_rows(x, w, ids, x_scale)` = `_run_experts(...)` (placement, `pass_scheduled_tokens_gpu(T)` as before) +
  the reduce. `Mxfp4MoEMethod.apply` already takes `x_scale` (a1_scale, output dtype bf16) and aiter's fused_moe already has
  the fp4x2 branch (`mxfp4_moe_sort_fwd` only).

**`atom/models/kimi_k3/model.py`**
- `KimiSparseMoeBlock`: flags `row_tail_routed_wire` / `row_tail_moe_input_fp8` (need `row_tail_local_front`); run-time
  acceptance `_routed_wire_takes(T)` (cached per row count) and `_moe_input_fp8_takes()`; a refusal logs one warning per
  layer and runs the r4 path.
- `row_tail_front` → `row_local_routed_front` (gate + latent down on own rows, route, quantize, one `gather_parts`) →
  `RoutedRows`; else r4's `row_local_front`.
- `row_tail_moe_input`: `gate_up_proj.quantize_input(hidden_rows)` + `gather_parts` → `(fp8, scale)`, which
  `KimiMLP.forward` already takes; else the bf16 gather.
- `row_sharded_moe`: `RoutedRows` → `experts.forward_routed_rows`; the shared-overlap ordering is unchanged (all front and
  input gathers happen before the alt stream forks).
- #9's `attn_res_rows_forward`: the fp8 mix + scales go through `gather_parts` (one launch when grouped; the same two
  exact gathers otherwise).
- `ATOM_K3_ROW_TAIL_WIRE_CHECK` (debug): also gathers the bf16 input and the plain front, runs the plain routed and
  shared experts, and logs `bitwise=` / `max_abs_diff` per layer (counts at 1, 2, 10, 100, 1000 and the first 3 mismatches).

## 5. Tests [M]

`notes/tp8dcp8/prefill_r5/unit_tests.sh` (nightly1204 + `src/aiter-qr-rs-ag`, node 165). Final run
`runs/20261210T1813Z_prefill-r5-unit` on `src/atom-k31-tp8-prefill-r5`:

| | result |
|---|---|
| CPU, r5 (row tail, local attn-res, **new `test_kimi_k3_row_tail_wire.py`**, attn-res ops, tp_row_comm, envs, dspark gqa, step-prof) | 465 passed, 6 failed (r4 base: 432 passed, the same 6 failed: the pre-existing `tests/test_kimi_k3_dspark_gqa.py` cases) → **PASS** (no new failure) |
| GPU `test_kimi_k3_row_tail_wire_gpu.py` (new) | **PASS** (all bitwise, 0 top-k sets changed) |
| GPU #8 front, #9 attn-res rows (12), row comm (ca, fly required) on r5 | PASS |

New CPU tests (8 threaded ranks): byte round trips, `pad_rows` on 1-byte dtypes, `gather_parts` exact with pad rows
dropped, grouped = one `all_gatherv` / declined → per part / ungrouped, fly never quantizes parts (INT8 + `FLY_AG_QUANT`
on), the layer bit for bit with each wire (4096/4101 tokens, block-closing and mid-block, kernel and gather order, gather
widths), both wires grouped on ca (calls: RS 3, `all_gather_parts` 2, AG 1), refusals (logged once, r4 path), the wire
check, flags and env defaults. One existing test literal changed: the `RowComm` cache key in
`test_tp_row_shard_routes_through_the_row_tail_comm` gains `grouped`.

GPU microbench (`gpu-wire.log`, per MoE layer, 8 ranks, median of 20 CUDA-event timings; the small-kernel numbers are
host-launch bound in this harness, ~4-7 µs on the GPU in the server trace):

| backend, T=8192 | MoE input bf16 → owner FP8 quant + gather | front bf16 (logits + latent) → wire (top-k + quant + gather) |
|---|---|---|
| nccl | 310 → 188 µs | 224 → 147 µs |
| ca | 281 → 163 µs | 191 → 138 µs |
| ca, grouped | 281 → **158** µs | 193 → **122** µs (gather alone 77 µs) |
| fly + `FLY_AG_CA`, grouped | 282 → 158 µs | 193 → 121 µs |
| fly + `FLY_AG_CA`, grouped, T=16384 | 551 → 292 µs | 357 → 121 µs |

## 6. Server validation (node 165, solo TP8/DCP8 prefill, `notes/tp8dcp8/prefill_r5/ab.sh`)

Every arm: R4 prefill env (the reprofile's: fly INT8 RS, `FLY_AG_CA`, `LOCAL_FRONT`, `LOCAL_ATTN_RES`, step-prof, the 3
P/D flags), override r4, overlay `src/aiter-qr-rs-ag`, TP8 prefill GEMM tables, `PHASES="warm profile@PROF_CTX=136000"`.

### 6.1 In-server bit check on the real experts (`check` arm) [M]

`runs/20261210T1818Z_k31-tp8-prefill-r5-check` (all three flags + `WIRE_CHECK`, warm + 32K/48K prompts):
- server log: `routing + MXFP4 latent on local rows (1024 rows per rank of 8192)`, gathers `[1024, 1792]
  float4_e2m1fn_x2 via ca_v` (wire) and `[1024, 7168] float8_e4m3fn via ca_v` (FP8 input, #9 mix); no refusal warning.
- **4,416 check lines (92 layers × routed/shared × 8 ranks, logged at the 1st, 2nd and 10th row-tail step), all
  `bitwise=True max_abs_diff=0`; no mismatch line (the first 3 mismatches of a layer would log too).** So aiter's fused MoE on the owner-built fp4 + sorted scales + top-k gives the same bits as on the bf16
  latent + logits, and the shared gate_up on the gathered FP8 the same as on the bf16 input.

### 6.2 A/B (8K steps of the 136K prompt) [M]

Runs `runs/20261210T18{37,26,46,54}Z_k31-tp8-prefill-r5-{base,all,fw,fp8}`; table from
`notes/tp8dcp8/prefill_r5/analyze.sh` (`reprof_breakdown.py` + `reprof_table.py`, rank 0; short = steps 0-1, ~115K =
steps 12-15, steady = the 16 steps within 15% of the median).

| arm (tree, flags on top of the R4 env) | short | ~115K | steady | Δ steady vs base | row-tail collectives ~115K | kernels/step | 136K / 147K request (s) | GSM8K 400 |
|---|---|---|---|---|---|---|---|---|
| base (r4 tree) | 317.8 | 339.0 | 327.2 | — | 102.0 | 5,301 | 5.98 / 6.05 | (r4: 0.990) |
| fp8 (r5, `MOE_INPUT_FP8`) | 305.2 | 326.6 | 315.6 | **−11.6** | 91.0 | 5,485 | 5.81 / 6.21 | — |
| fw (r5, `MOE_INPUT_FP8` + `ROUTED_WIRE`) | 293.6 | 315.2 | 304.7 | **−22.5** | 79.8 | 5,853 | 5.65 / 6.04 | — |
| **all (r5, fw + `AG_GROUPED`)** | **292.3** | **313.3** | **304.5** | **−22.7 (−6.9%)** | **77.9** | 5,428 | 5.64 / 5.59 | **0.9925** |

- The same-session base reproduces the reprofile's r4 (317.6 / 339.1 / 327.1 ms): the gain is the flags, not the node.
- By flag (steady): FP8 MoE input −11.6 ms; routed wire −10.9 ms (fw − fp8); grouping −0.2 ms steady, −1.3 / −1.9 ms
  at short / ~115K, and 425 fewer kernel launches a step. Besides the collectives, the owner-side quant/top-k on 1/8 of
  the rows saves ~1 ms each in "norm/quant/misc" and "MoE routing/sort/quant" (§6.3).
- The `wire` arm alone (routed wire without the FP8 input) did not run: s0 was released for the 3-node R4 run at 19:02Z.
  fw − fp8 gives it.
- Request times include the 24K-bucket first-use stall (a ~690 ms step) and vary by ±0.2 s between runs; the step spans
  are the measure.

### 6.3 Where the gathers went (step 13, ~115K, `analysis/136k_rank0_step13_kernels.txt`) [M]

| kernel | r4 | r5 all |
|---|---|---|
| `allgather_vec<bf16>` (ca IPC gather) | 425 × 139 µs = **59.0 ms** | 35 × 270 µs = 9.5 ms (23 MLA mixes + 12 residuals) |
| `allgatherv<8>` (ca grouped) | — | 241 × 139 µs = 25.4 ms (92 wires + 92 FP8 inputs + 57 KDA mixes) |
| **row-tail gathers** | **59.0 ms** | **34.9 ms (−24.1)** |
| `dynamic_per_token_scaled_quant` (shared gate_up input) | 116 × 29.1 µs = 3.4 ms | 116 × 7.4 µs = 1.4 ms |
| `topk_reg_kernel` (routing) | 92 × 12.8 µs = 1.2 ms | 92 × 6.9 µs = 0.6 ms |
| `dynamic_per_group_scaled_quant` (MoE fp4 input) | 92 × 13.4 µs = 1.2 ms | 92 × 4.4 µs = 0.4 ms |
| `quick_rs_ag_0` (fly INT8 RS) | 276 × 171 µs = 41.8 ms | 276 × 172 µs = 42.1 ms |
| kernels per step | 5,301 | 5,428 |

## 7. What is left (ms per 8K step at ~115K, r5 ≈ 313 ms)

| item | ms now | lever | size [I] |
|---|---|---|---|
| fly INT8 row-tail RS (3 per layer) | 42.1 | INT4 (`flyint4_ovl`: −15 ms, GSM8K 0.9825) behind the full lm-eval | ~−15 |
| ca grouped gathers | 25.4 | the wire gather at 8K is latency-bound (77 µs for 2 MB/rank, flat to 16K); fold the wire into the MoE-input gather (one `all_gatherv` of 6 tensors needs `_ALL_GATHERV_MAX` > 4, aiter-side) | ~−3 to −5 |
| MLA-receiver mixes, bf16 (23) | ~6.2 | FP8 `fused_qkv_a` (accuracy gate) would make them FP8 gathers too | ~−3 |
| residual gathers (12) | ~3.2 | port #4418's closed-bank-slot gather (block-closing receivers, 7 of 12); the 4 DSpark-tapped ones stay | ~−1.5 |
| routed experts' masked sort | — | port #4419 (whole-batch sort when all rows are real; −25-28 ms per 16K step on their tree) | ~−10 at 8K? |
| `moe_reduction` | 10.0 | fuse into GEMM2 (reprofile §1.4) | ~−5 |

## 8. Next run

- Prefill tree `PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-prefill-r5` (`ROWTAIL_AITER=1`, overlay `src/aiter-qr-rs-ag`),
  override `overrides/nightly-tp8dcp8-1p2d-c64-r5.yaml`:
  `R2=1 ROWTAIL_AITER=1 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r2b
  OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r5.yaml bash driver/launch_tp8dcp8.sh`.
- The r5 flags only act on prefill row-tail steps (≥ 4096 tokens, TP8, eager); the decode tree is unchanged.
- The r5 override was handed to the 3-node R4 run (19:05Z) as its prefill.
- Files (mine): `notes/TP8_DCP8_ROWTAIL_GATHERS_2026-12-10.md`, `notes/tp8dcp8/prefill_r5/{unit_tests.sh,ab.sh,analyze.sh}`,
  `overrides/nightly-tp8dcp8-1p2d-c64-r5.yaml`, runs `runs/2026121018*_prefill-r5-unit`, `runs/*_k31-tp8-prefill-r5-*`.
