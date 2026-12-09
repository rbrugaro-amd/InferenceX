# D1: decode tiny kernels and graph-node overhead (Kimi-K3.1 ATOM decode, DP16/EP16, DSpark T4)

Status 12-09 02:50 UTC: analysis done; two candidates implemented and measured on one MI355X (node 235, decode image).
C2 (KDA f_a copy) is committed: bitwise identical, -2.2 to -2.5 us per KDA layer, ~0.15 ms per step.
C1 (attn_res dual store) was measured and **dropped**: bitwise identical for M <= 80 but only 0.0-0.3 us faster per
layer. The patch is kept in `scratch/d1/`.

**Main finding:** the profiler-based estimate of ~7 ms (11%) for tiny kernels is about 2x too high. Inside a CUDA graph
without the profiler, the graph-node floor is **1.6-1.8 us**, not 4-5 us. The per-token quant takes 2.3 us (4.6 in the
trace), the 3584-wide clone 1.9 us (4.8 in the trace), and the f_a copy about 2 us (5.6 in the trace). The profiler
pads every short graph node. Also, the microbench re-reads inputs that are already in L2. So each removed launch saves
about 2 us, not 4.5 us. The whole reachable D1 pool (C1-C9) is about **1.5-2 ms per step (2.5-3%)**, not about 4 ms.

## 0. Inputs and method

- Traces: the 12-08 C64 decode profile (`runs/20261208T1018Z_k31-1p8store-1d16-dspark-c64-realal-prof-v2/decode{0,1}/torch_prof/`,
  `traces_2026-12-08/decode_dp1_tp0/`), decode image `infx-k31-atom-decode:main-ar` (aiter 0f8e5c18d) + overlay
  `src/overlay-k31-decode-dspark` (ATOM `infx/k31-dspark-ep-decode` 16094fc08), FULL CUDA graphs, capture sizes [1,2,4,8].
- Rep-step tables: `scratch/prof_analysis/out/d{A,B}_dp*.json` (`analyze.py`, the median step of each of the 16 ranks).
  `scratch/d1/chains.py` splits a step at its 92 MegaMoE kernels into per-layer patterns; `scratch/d1/cands.py` sums
  each candidate over the 16 ranks. `scratch/d1/parse_d1.py` re-parses raw traces over all steps (node 235, see 4.3).
- Kernel -> module mapping: read off the ATOM source (`atom/models/kimi_k3/model.py`, `atom/model_ops/...`); the trace
  has no shapes (`record_shapes=False`) and graph replays carry no CPU stacks.

The step (active rank dp1, bs=1, 5 tokens; dummy ranks identical in structure): 2,402-2,416 kernels, 63.5 ms;
1,233 (active) to 1,500 (dummy) of them are <= 8 us, 6.8-9.1 ms. Graph-node floor on MI355X ~4-4.5 us
(trace value). Measured without the profiler in 4.2: a 1-element add in a graph costs 1.6-1.8 us.

### Layer anatomy (dp1, median per pattern; * = <= 8 us)

MoE half (92 layers; KDA and MLA layers alike), after the attention:
`_attn_res_fused` (mlp_attn_res, bf16 out) -> router gate `hgemm_bf16_t16x32x128` 7.1* -> latent down `hgemm_skinny` 10.5
-> `topk_reg` 7.0* -> `per_1x32_mx_quant_fp4_railrec` 5.0* (MegaMoE record quant) -> `megamoe_one_stage1` ~350
-> `copyBuffer` 4.8* (`out.clone()`) -> `add_rmsnorm_quant` 4.7* (routed_expert_norm, bf16) -> `dynamic_per_token_scaled_quant` 4.6*
(shared expert input) -> shared gate_up `kernel_gemm_0` 16.4 -> `situv2_and_mul_quant` 4.6* -> shared down 9.4
-> routed up `hgemm_skinny` 10.4 -> next layer.

KDA attention (69 layers): `_attn_res_fused` (with fused fp8 quant) 11.7 -> in_proj CK a8w8 60.8 -> `elementwise` 5.6*
(f_a copy) -> f_b_proj `Cijk_MT32x16x64` 7.0* -> `_causal_conv1d_update` 5.9* -> `_replayssm_kda_fwd` 14.2
-> `_rmsnorm_gated_fp8` 8.2 -> o_proj 17.2.

MLA attention (24 layers): q_b `hgemm` 9.3, `fused_qk_rmsnorm_group_quant` 4.6*, indexer wk CK 5.8*,
`_indexer_nope_quant_and_cache` 5.8*, `paged_mqa_logits` 74, `topk_per_row_decode` 50, `_gather_kv_indices_sparse` 5.6*,
`kernel_gemm_0` 7.8*, W_UK batched 6.0*, `fused_qk_rope_concat_and_cache_mla` 4.7*, Opus MLA 37 + reduce 23,
W_UV batched 9.0, `dynamic_per_token_scaled_quant` 4.5*, o_proj 36, `_fused_sigmoid_mul_fp8_quant` 9.7, g/o 36.8.

Step tail (217 kernels, 2.9 ms): lm_head 0.33 ms; draft-ring KV for 5 drafter layers (8 kernels each, 6 of them <= 8 us);
~45 torch int64 elementwise ops (block metadata, accept bookkeeping); sampling/verify (`_fused_mixed_sample_*`,
`_ratio_*`, `softmax_combine`); 5 drafter layers (`unified_attention` + MLP; per layer 4-6 small kernels incl. a 20 us
2-channel RoPE and a cast+copy pair before `reshape_and_cache`); drafter lm_head 0.33 ms; 4 rounds of
`_markov_sample_stage1` + `_dspark_q_{histogram,compact,finalize}`.

## 1. Candidate table (per decode step; median over the 16 ranks' rep steps, `cands.py`)

"Saving" = kernels removed x their measured duration (a removed launch saves its whole node: these are floor-bound),
or for a fusion of N kernels into 1, (N-1) x ~4.5 us. Step = 63.5 ms.

| # | chain / kernels | emitted by (ATOM) | kernels/step | us/step | fusion | est. saving ms/step (% step) | exists upstream? | status |
|---|---|---|---|---|---|---|---|---|
| C1 | shared-expert input `dynamic_per_token_scaled_quant` after mlp_attn_res | `KimiMLP.gate_up_proj` (ptpc fp8) via `split_moe_forward` | 91 | 456 | attn_res kernel stores the BF16 mix AND its per-token FP8 copy | trace 0.42-0.46; **measured ~0.02** | same pattern on main for DSv4.1: ROCm/ATOM#3940 (FFN seam writes the shared expert's MXFP8 input); nothing for K3 | implemented, measured, **dropped** (no gain) |
| C2 | KDA `f_a` dense copy before f_b_proj | `KimiKDAAttention._project_in` / decode forward | 69 | 380 | f_b_proj (BF16) reads the in_proj column slice in place; aiter tgemm densifies only for backends that need it | trace 0.38; **measured 0.15 (0.25%)** | main still copies (`f_a.copy_(f_a_view)`); K3 mono reads FP8 in place (#2980) but not this path | **committed** (`ATOM_K3_KDA_F_A_STRIDED` + aiter guard) |
| C3 | MegaMoEInternode `out.clone()` (`copyBuffer`) | `MegaInternodeFusedExperts.__call__` | 91 | 484 | operator writes into a caller-owned buffer (`forward(out=)`; output pointer already a launch arg) | 0.45 (0.7%) | MegaMoEInternode binding is endpoints-only (not on ATOM main) | design only (needs 2 nodes to validate) |
| C4 | routed latent `rmsnorm` (bf16, 3584) | `KimiSparseMoeBlock.routed_expert_norm` | 91 | 487 | fold into C3's output store (op epilogue) or into the routed up_proj input | 0.45 (0.7%) | no | open |
| C5 | router: gate GEMM 7 + top-k 7 + MegaMoE record quant 5 | `KimiSparseMoeBlock.gate`, `FusedMoE.select_experts`, aiter op | 92+92+92 | 646+485+493 | (a) one BF16 GEMM for gate + latent down (needs a row-stride record quant in the op); (b) fused route (DSv4.1 #3938 `FusedRoute` is sqrtsoftplus/384-expert only) | 0.4-0.9 (0.6-1.4%) | #3938 (DSv4.1 only), `front_proj` merges only when shared gate_up is BF16 | open |
| C6 | shared expert act `situv2_and_mul_quant` + the whole shared chain serialized after MegaMoE | `KimiMLP` | 91 (x4 kernels) | 453 (act) / ~3,200 (chain) | (a) act into gate_up epilogue; (b) **MegaMoE shared_in** (shared expert computed inside the routed kernel, as DSv4.1 #3894; branch `ep/megamoe-internode-shared-in` in our aiter clone) | (a) 0.4; (b) up to ~3 ms | (b) exists for V4.1 / endpoints branch | open (MegaMoE scope) |
| C7 | KDA `_causal_conv1d_update` before `_replayssm_kda_fwd` | `KimiKDAAttention` | 69 | 368 | conv update inside the ReplaySSM step kernel | 0.3 (0.5%) | no | open |
| C8 | MLA o_proj input quant after W_UV batched GEMM | `KimiFullAttention` | 24 | 119 | quant in the batched-GEMM epilogue | 0.1 | no | open |
| C9a | tail: ~45 torch int64 ops (ring prep part now fused, 8c6abd73b; see 7) (block metadata `_build_paged_block_metadata` / `prepare_ring_block`, accept bookkeeping) + 2-4 copies | `spec_decode/dspark_proposer.py`, model_runner | 95 | 533 | one Triton "draft block prologue" (like DSv4.1 #4104 `fused_draft_prologue`) | 0.4 (0.6%) | #4104 (V4.1 only) | open |
| C9b | markov sampling 4 rounds x 4 kernels | DSpark draft head | 16 | 191 | one launch per position (MiniMax #3721 `atomic-max` Markov block) | 0.1 | #3721 (M3.1 only) | open |
| C9c | drafter layers' small kernels (cast/copy before `reshape_and_cache`, qk norm, slow 2c RoPE 20 us) | `kimi_k3_dspark_gqa.py` | 58 | 314 | fused qk-norm+RoPE+cache write | 0.2-0.3 | aiter `fused_qk_rope_concat_and_cache_mla` is MLA-only | open |
| | **all <= 8 us kernels** | | 1,478 | 7,917 | | | | |

The "us/step" column above uses trace durations, which inflate short nodes. Corrected with the microbench (each
removed launch saves about 2 us):
- C2 is measured at 0.15 ms per step and is the one shipped.
- C1 is measured at about 0.02 ms and was dropped. The attn_res row kernel is one program per row and latency-bound, so
  the extra amax and store add about 2.2 us to it, which cancels the 2.3 us quant it removes.
- C3 is about 0.17 ms, from the clone measured at 1.9 us.
- C9 (eager tail, 4.3) is about 0.3-0.4 ms.

Fusing whole chains beats removing one launch at a time. The best shape is a kernel that absorbs a launch without
adding serial reduction work to a latency-bound row kernel.

## 2. What exists upstream (checked ROCm/ATOM main e8f2357d2 fetched 12-09, aiter main e62e1a7e3 local)

- Shared-expert input from the norm seam: ROCm/ATOM#3940 (dsv41, MXFP8) is the same idea as C1 and was accepted
  as "fewer launches, bit-identical". K3's attn_res kernel already folds a per-token FP8 quant for KDA in_proj
  (`QUANT`), but declines on MoE layers because the router/latent-down read BF16 -- C1 adds the dual store.
- Fused routing after the gate GEMM: #3938 (`FusedRoute`, dsv41 only). aiter `topk_reg_kernel` is already the
  fused biased-sigmoid top-k for K3; the separate launches left are the GEMM and the MegaMoE record quant.
- Spec-decode tails: #3863 (sampled verify picks in one aiter launch, `aiter.spec_verify_pick` = aiter#8708),
  #4104 (V4.1 draft prologue / two-buffer attention / lean greedy head), #3721 (M3.1 Markov block in one launch).
  None is wired for K3.1's GQA-SWA DSpark drafter.
- MegaMoE shared_in (#3894 for V4.1 MegaMoE; internode variant on `ep/megamoe-internode-shared-in`): would remove
  the serialized shared-expert chain (C6b), the largest item here but MegaMoE work, not tiny-kernel work.
- KDA f_a copy (C2): still on main (`f_a.copy_(f_a_view)`); aiter tgemm on main has the OPUS stride guard only.

## 3. Implemented (branch, commits)

ATOM: `infx/k31-dspark-ep-decode-d1` (worktree `scratch/ep-dp16-d1`, stacked on `infx/k31-dspark-ep-decode` 16094fc08).
aiter: `infx/d1-gemm-strided-a` (worktree `scratch/aiter-d1`, on `infx/megamoe-internode-decode-img` = 0f8e5c18d + MegaMoE).
(commit list in section 5)

**C1 attn_res dual store** (`ATOM_K3_ATTN_RES_SHARED_QUANT`): DROPPED after the microbench (4.2); kept as a patch in `scratch/d1/`. What it did:
- `_attn_res_fused_kernel` gets `DUAL`: with `QUANT`, store the BF16 row, then quantize that rounded row. The dual
  launch uses the BF16 path's reduction config, so the BF16 output is bit-identical to today's, and the FP8 pair
  equals aiter's standalone per-token quant of it (tests).
- New ops `kimi_k3_apply_attn_res_dual` / `_add_dual`; `apply_attn_res(..., dual=True)` returns
  `(y, (y_fp8, scale))`; `AttnRes.forward(dual_quant_dtype=)` (degenerate no-bank path uses aiter's quant).
- `KimiDecoderLayer._mlp` asks for it when the MoE block says it can take the pair
  (`KimiSparseMoeBlock.shared_input_quant_dtype`: shared gate_up is dynamic per-token FP8, no dispatch op, no merged
  BF16 front projection); `split_moe_forward(shared_input=)` feeds the pair to the shared expert only.

**C2 KDA f_a in place** (`ATOM_K3_KDA_F_A_STRIDED`, default 0; needs the aiter commit):
- ATOM: a BF16 f_b_proj gets `f_a_view` (fused in_proj slice, row stride = fused width) instead of a dense copy.
- aiter `tuned_gemm._gemm_a16w16`: backends that index A as dense rows (FlyDSL, skinny, asm) get a dense copy made
  there; hipBLASLt / Torch / Triton / OPUS read the row stride (`hipb_mm` derives lda from the strides). No-op for
  dense inputs. This is also what makes the old ATOM comment's FlyDSL rejection impossible.

## 4. Tests and microbench (node 235, one GPU each, decode image `infx-k31-atom-decode:main-ar`, decode bf16/fp8 tuned tables mounted)

Job: `scratch/d1/job_d1.sh` (runner x0). Outputs are in `scratch/d1/out/`.

### 4.1 Unit tests
- aiter `op_tests/test_gemm_a16w16_row_strided.py`: **17 passed**. The image's `tuned_gemm.py` md5 equals the branch base
  (a30ef394...), so the single-file mount is exact.
- ATOM, D1 tree (C2 only), the new test plus the neighbouring suites (attn_res bank/dispatch/strided, norm batch
  invariance, KDA in_proj split, MoE front merge, row tail, mega_internode, replayssm strides): **271 passed**. The same
  suites on the base tree: 235 passed.
- With `ATOM_K3_KDA_F_A_STRIDED=1` exported globally, `test_kimi_k3_kda_in_proj_split.py::test_real_prefill_matches_fused_projection`
  fails 3 times. That test pins the old dense-copy contract (`f_a.stride() == (HEAD_DIM, 1)`), so the failure is the
  intended change. If the flag becomes the default, update that assertion in the same PR.
- C1, before it was dropped: the dual kernel was bitwise equal to attn_res BF16 followed by aiter's per-token quant
  for T <= 80, adds 0-2 and 1/4/8 blocks. At T=130 a few FP8 bytes differ from aiter's quant. The wiring made 36
  neighbouring tests fail because their attn_res fakes did not take the new `dual=` keyword. That is fixable, but it was
  not fixed because C1 was dropped.

### 4.2 Microbench (CUDA graph, 64 back-to-back copies per graph, median of 5 x 20 replays)

C2, `bench_kda.py`: f_b_proj 12288x128 BF16 through aiter tgemm with the decode's tables. Every M took the torch
solution, which is hipBLASLt. Outputs were bitwise equal at every M.

| M | copy + GEMM us | strided GEMM us | copy alone us | saving us |
|---|---|---|---|---|
| 1 | 5.28 | 3.56 | 1.73 | 1.72 |
| 5 | 5.75 | 3.59 | 1.86 | 2.17 |
| 8 | 5.94 | 3.62 | 2.03 | 2.32 |
| 10 | 4.98 | 2.51 | 2.11 | 2.46 |
| 20 | 6.05 | 3.49 | 2.16 | 2.57 |
| 40 | 6.26 | 3.83 | 2.08 | 2.43 |
| 80 | 6.91 | 4.37 | 2.21 | 2.54 |

At 69 KDA layers that is 0.12-0.18 ms per step (~0.25%).

C1, `bench_d1.py`: attn_res with H=7168, 2 addends and out_norm, then the shared-expert FP8 quant. Bitwise equal at
every T <= 80.

| T | blocks | BF16 attn_res + quant us | dual us | saving us | quant alone | clone [T,3584] | graph floor |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 8.50 | 8.68 | -0.18 | 2.06 | 1.81 | 1.77 |
| 5 | 4 | 8.85 | 8.79 | 0.06 | 2.34 | 1.93 | 1.61 |
| 40 | 4 | 9.12 | 9.03 | 0.09 | 2.51 | 1.98 | 1.80 |
| 5 | 8 | 11.26 | 11.04 | 0.22 | 2.28 | 1.93 | 1.61 |
| 40 | 8 | 11.52 | 11.26 | 0.26 | 2.51 | 1.96 | 1.74 |
| 80 | 8 | 11.70 | 11.44 | 0.26 | 2.52 | 1.84 | 1.75 |

The dual store costs about as much as the quant launch it replaces, so C1 was dropped.

### 4.3 Raw-trace parse over all 295 steps (`parse_d1.py`, dp0/dp1/dp5/dp15)

- Steps: 2,402-2,416 kernels and 63.5 ms. Of those, 1,194-1,474 kernels are <= 8 us, adding up to 6.8-7.9 ms (trace
  durations).
- The tail is **not all in graphs**. Per step, about 130 kernels (about 0.8 ms in trace terms) are launched eagerly:
  - `ATOM::postprocess`: 63-74 int64 torch ops (add/clamp/mul/sub/div/where/masked_fill/index_select/copy), about 0.35 ms.
  - `draft_kv_ring`: about 39 kernels, about 0.33 ms. These are the drafter's context-KV projection: per drafter
    layer rmsnorm, gemm_a16w16, clamp, rope, reshape_and_cache, cast copies.
  - `prepare_model`: 12-15 kernels.
  - The target lm_head, eager, 0.33 ms.
- The rest of the tail runs as graph replays: the 5 drafter layers, the drafter lm_head and Markov sampling.

## 5. Next steps (ranked by realistic saving per step)

1. **Capture `draft_kv_ring` in the drafter graph, and fuse `ATOM::postprocess`'s int64 bookkeeping into one Triton
   kernel** (C9a, a new item from 4.3). Together that is about 110 eager launches, so about 0.25-0.4 ms, and it also
   cuts CPU launch time. Precedents: ROCm/ATOM#4104 (V4.1 draft prologue) and #3863 (verify picks in one aiter launch).
2. **MegaMoE shared_in for the internode op** (C6b). It removes the serialized shared-expert chain: quant, gate_up, act
   and down, about 30 us per layer in the trace, possibly 1-2.5 ms per step. This is MegaMoE scope; see
   `ep/megamoe-internode-shared-in` and DSv4.1 #3894/#3940.
3. C3 + C4: add `forward(out=)` to MegaMoEInternode (the output pointer is already a launch argument), and fold the
   latent rmsnorm into that store. That is 2 launches per layer, about 0.35 ms. It needs 2 nodes to validate.
4. C5: one BF16 GEMM for router gate + latent down (needs a row-stride `record_quant` in the op), or a K3 FusedRoute.
   About 0.2 ms.
5. C2 to upstream: aiter PR (tuned_gemm guard + op test) first, then the ATOM PR (rebase onto main; the
   `_project_in` code is the same there). After that, consider making it the default, which needs the in_proj_split
   test update.
6. Re-measure with an un-instrumented A/B (decode ITL), not the profiler. The trace overstates tiny kernels by about 2x.

## 6. Branches and artifacts

- ATOM `infx/k31-dspark-ep-decode-d1` = 16094fc08 + **585d8f107** `perf(kimi-k3): KDA f_b_proj reads the f_a slice of
  in_proj in place (ATOM_K3_KDA_F_A_STRIDED)` (worktree `scratch/ep-dp16-d1`).
- aiter `infx/d1-gemm-strided-a` = `infx/megamoe-internode-decode-img` (5570a7f2d) + **79c10df41** `[GEMM] tgemm: take a
  row-strided A where the backend reads its leading dimension` (worktree `scratch/aiter-d1`, sparse checkout). The
  change touches only the pure-python `aiter/tuned_gemm.py`, so a single-file overlay mount delivers it.
- Dropped C1: `scratch/d1/c1_c2_full.patch` (full diff, C1 + C2) and `c1_attn_res_dual_partial.patch`, plus its 2 test
  files in `scratch/d1/`.
- No overlay was built yet. For a serving A/B, mount the two files: ATOM `model.py` + `envs.py` over the decode overlay
  (same base 16094fc08), plus aiter `tuned_gemm.py`, then set `ATOM_K3_KDA_F_A_STRIDED=1`.


## 7. Follow-up (12-09 02:40-02:55): C9a, the eager tail

The eager tail breaks into three parts (4.3). I mapped each one to its source and handled it as follows.

- **`ATOM::postprocess`.** About half of its int64 ops come from the window-ring block preparation:
  `KimiK3DSparkGQA.prepare_ring_block` in `atom/models/kimi_k3_dspark_gqa.py`, which runs `ring_block_slots`, the
  tag `index_fill_`, `ring_window_avail` and `fill_ring_rows` from `dspark_window_ring.py`, about 35 torch kernels.
  **Implemented** as one Triton launch: `atom/spec_decode/dspark_window_ring_triton.py`, flag
  `ATOM_K3_DSPARK_FUSED_RING_PREP` (default 0), commit **8c6abd73b**.
  - A program reads only its own request's ring and applies its own tag clear in registers, so it sees the same tags
    the torch sequence reads after `index_fill_`.
  - `scheduled_bs` and `dump` are `do_not_specialize`, so the kernel does not recompile when they change during
    serving.
  - Test `tests/test_dspark_window_ring_fused.py`: 20 cases, all equal for slots, tag plane, row tables and row lens.
    They cover the released draft's geometry (W 2048, 64-token pages) at bs 1-16 with pad tails and slotless rows,
    and small windows whose block rows alias the window's ring cells.
  - Microbench, eager, no profiler (`scratch/d1/bench_ring.py`, `out/bench_ring.json`): the torch sequence takes about
    306 us per step at bs 1-16, the fused launch about 19 us, after subtracting the 19 us test harness. Host time and
    GPU time are the same here because the eager sequence is launch-bound.
  - What this saves in serving depends on who sets the pace in this part of the step. If the CPU does, the saving is
    ~0.29 ms per step. If the CPU is ahead of the GPU, it is ~35 launches at the GPU floor, ~0.1-0.15 ms. A decode
    A/B is needed to tell.
- **The rest of `ATOM::postprocess`** is still unfused, about 30 kernels: the lossless-ratio verify kernels and
  sampling, gathers, copies, and another mul/remainder/add/lt group. That group's source is not identified yet,
  because the trace has no Python stacks; the next profile should set `with_stack=True`.
- **`draft_kv_ring` (5 drafter layers' context-KV projection, ~39 kernels).** **Not done: it needs a 2-node decode
  to validate.**
  - Capturing it in a graph means padding to the graph buckets, and the host-side ring plan (midstep checkpoint
    images, `rows` / `ckpt_toks` from numpy) must stay outside the graph.
  - Draft-KV correctness only shows up as acceptance length on real traffic, so this cannot be checked on one GPU.
  - Smaller in-place wins also remain, for later: per layer, the `reshape` copy before `k_norm` (k is a split slice)
    and two fp8 saturation clamps. That is 15 eager launches per step.

### Tests on the final tree (node 235)

ATOM `infx/k31-dspark-ep-decode-d1` (3 commits), all suites run together: the new tests, `test_dspark_window_ring`,
`test_kimi_k3_dspark_gqa{,_swa}`, `test_draft_kv_builder`, the attention-residual suites, KDA in_proj split, MoE
front merge, row tail and mega_internode.
- D1 tree: 402 passed, 14 failed.
- Base tree: 378 passed, the **same 14 failed**. They are all in
  `test_kimi_k3_dspark_gqa.py::test_split_read_matches_the_upstream_read_and_the_fp32_reference`, which already fails
  on the base tree.
- So the new code causes no regressions.

### Branch now

`infx/k31-dspark-ep-decode-d1` = 16094fc08 + 585d8f107 (KDA f_a in place) + **8c6abd73b** (fused ring prep).

## 8. Packaged for the next full P/D run (12-09 02:55)

- **ATOM decode overlay** `src/overlay-k31-decode-dspark-d1/`. It was built by `driver/make_overlay.sh` from
  `scratch/ep-dp16-d1` (HEAD 8c6abd73b) over the image's ATOM 82d1400bf: 27 files, a superset of
  `src/overlay-k31-decode-dspark` (25 files).
  - It adds `atom/models/kimi_k3/model.py` and `atom/spec_decode/dspark_window_ring_triton.py` (new).
  - It changes `atom/models/kimi_k3_dspark_gqa.py` and `atom/utils/envs.py`.
  - The other 23 files are byte-identical to the current overlay.
- **aiter overlay** `src/aiter-d1-strided/`: one file, `/app/aiter-test/aiter/tuned_gemm.py`, from aiter commit
  79c10df41.
  - `mounts.env` defines `AITER_EXTRA_MOUNTS`; `BASE_MD5` holds a30ef394..., the image's copy.
  - It does not overlap `src/aiter-megamoe-decode-v3` (4 files under `ops/flydsl/kernels/mega_moe_internode/`)
    or `GEMM_MOUNTS` (CSVs and `.so` files only).
- **Base check on 235.** `driver/check_overlay_base.sh infx-k31-atom-decode:main-ar` passed for all four overlays:
  overlay-k31-decode-dspark-d1 (27 files), aiter-d1-strided (1), aiter-megamoe-decode-v3 (4) and
  overlay-k31-decode-dspark (25).
- **Driver hooks (additive; nothing changes unless the variables are set).** Backups are in `scratch/d1/*.bak`.
  - `launch.sh` takes `DECODE_OVERLAY=<dir>` and `DECODE_EXTRA_AITER="<dir> ..."` and writes them to the run dir.
  - `serve.sh` (decode) uses `DECODE_OVERLAY`'s `mounts.env` in place of the profile overlay, and appends each
    `DECODE_EXTRA_AITER` dir's `AITER_EXTRA_MOUNTS`.
  - `prep_node.sh` still checks only the profile overlay's `BASE_MD5`, so run the base check above by hand before
    each run.

**Enable instructions**, in the launch environment, for example on top of `launch_fullstack.sh`'s `common()`:

```bash
export DECODE_OVERLAY=/shared_nfs/rbrugaro/infx_k31_atom/src/overlay-k31-decode-dspark-d1
export DECODE_EXTRA_AITER=/shared_nfs/rbrugaro/infx_k31_atom/src/aiter-d1-strided
export DECODE_AITER=/shared_nfs/rbrugaro/infx_k31_atom/src/aiter-megamoe-decode-v3   # unchanged
```

In the run's override YAML:

```yaml
  decode:
    env:
      ATOM_K3_KDA_F_A_STRIDED: "1"         # needs src/aiter-d1-strided mounted
      ATOM_K3_DSPARK_FUSED_RING_PREP: "1"
```

With both flags at 0 (the default), the d1 overlay behaves exactly like the current decode overlay.

## 9. P6 (prefill): the 8-byte HtoD stalls on pp4/pp6

### Source

I parsed the pp4 and pp6 traces of the 12-08 profile with `scratch/d1/h2d8.py`. That ran on the CPU of node 235; no
GPU was used.

- Every <= 64-byte HtoD copy is the same kind: 8 bytes, `hipMemcpyAsync`, called as
  `aten::copy_ < aten::_to_copy < aten::to < ATOM::prepare_model`.
- pp4: 1,200 copies in 49 steps (about 24 per step), 249 ms in total, 208 us on average.
- pp6: 1,164 copies, 284 ms in total, 244 us on average.
- In the prefill tree, the `.to()` that matches these copies is `AiterMLAMetadataBuilder._build_mla_chunk_meta`
  (chunked-context MLA prefill, `atom/model_ops/attentions/aiter_mla.py`):
  - For every chunk of the cached prefix it calls `upload_numpy(cu)`, which is `[bs + 1]` int32, so 8 bytes at bs=1.
    It also calls `upload_numpy(chunk_indices)`.
  - `upload_numpy` sends anything up to 512 KB through pageable memory, and a pageable H2D waits for the stream to
    drain.
  - At the window's 300-665K context there are about 20-40 chunks per step. On the stages whose GPU queue runs a step
    ahead (pp4 98% busy, pp6), every upload therefore waits out the queue.
  - The trace has no Python stacks, so this attribution is the most likely source but not proven. Confirm it with a
    `with_stack=True` prefill profile.

### Fix

- Branch `infx/k31-dspark-ep-prefill-p6`, worktree `scratch/ep-main-pp-p6`, stacked on `infx/k31-dspark-ep-prefill-sched`
  837d73994.
- Flag `ATOM_MLA_CHUNK_META_ONE_UPLOAD`, default 0, added to `envs.py`.
- With the flag on, every chunk's `cu` and the whole slot list are packed into one int32 array and sent in one
  pinned, non-blocking copy. The per-chunk tensors become views of that copy, and the slot list starts 64-byte
  aligned.
- This is the same pattern the shuffled variant `_build_mla_chunk_meta_shuffle` already uses.
- The values, dtypes and host-side lists match the per-chunk path, and `cu_seqlens_k` is still the same tensor
  object as `kv_indptr`.
- Test: `tests/test_mla_chunk_meta_one_upload.py`, results below.
- **Result.** Commit **f836af126** on `infx/k31-dspark-ep-prefill-p6`. On 235 (prefill image),
  `tests/test_mla_chunk_meta_one_upload.py` passes 11 tests, on CPU and CUDA. The cases cover a single 500K request
  at block size 1, 300K at block size 128, ragged multi-sequence batches with an empty sequence, and a chunk
  boundary that falls exactly on a sequence boundary.
- **Microbench (`scratch/d1/bench_p6.py`, `out/bench_p6.json`).** The single-GPU bench **did not reproduce the
  stall**. With the GPU queue busy (40 x 8K GEMMs queued), the per-chunk pageable uploads did not wait for the
  queue: host time was the same, busy or idle. The function's cost there was dominated by the numpy slot build,
  1.7-12 ms at 7-37 chunks with block size 1. The one-upload path was not faster, and at 600K it was slower because
  of the pin_memory of the 2.4 MB slot list.
- **Status: experimental, not recommended yet.**
  - The trace's long 8-byte copies may come from contention with the PP P2P copies or the KV-transfer streams,
    which a single GPU does not have.
  - Before enabling the flag, take a `with_stack=True` prefill profile to confirm the source, then run an A/B on
    the PP8 prefill.
  - If the source is confirmed but pinning is the cost, the next variant is a persistent `CpuGpuBuffer` for the
    `cu` table only, which removes the many 8-byte copies without pinning the large slot list every step.
