# Kimi-K3.1-Pro FP4 TP8/DCP8 P/D at AgentX C=64: vLLM vs ATOM, kernel by kernel (2026-12-11)

Question: why does vLLM's 1P2D decode beat ATOM's on the same 24 MI355X GPUs (2,740 vs 2,369 out tok/s, ITL p50 8.89
vs 12.55 ms), what does vLLM do better, and what would porting each piece save in ATOM?

Tags: [M] measured from traces / logs, [R] read in source, [I] inferred. Rank 0 unless noted; rank 5 spot-checked on both
sides (agrees within ±0.05 ms per block / category).

## TL;DR

- **The puzzle: one vLLM decode iteration is the same work as one ATOM iteration.** [M]
  - One verify forward of 5 tokens per request (`execute_context_0(0)_generation_16(80)` = 16 requests × (1 + 4 drafts)),
    then rejection, the KDA state commit and **one** DSpark draft pass. There is no second batch, no separate draft graph
    per token, and no larger token count.
  - It emits 3.363 tokens per request (server log: per-position acceptance 0.998 / 0.998 / 0.36 / 0, synthetic AL 3.363),
    the same as ATOM's forced [1, 1, 0.363, 0].
  - The "48.6 ms a step" was a **mean period inflated by the profiler**:
    - B=16 period: mean 52.5 ms, median 36.8 ms, max 2.6 s.
    - 18 of the window's 332 steps take more than 45 ms and add up to 8.6 s of the 20 s window. They are stalls of up to 3 s
      inside the step's first all-reduce, where the ranks wait for a late host.
    - The decode log shows the instance dropping to 358-1,000 tok/s, and 0 tok/s at 03:05:41, during the window, against
      ~1,250 outside it.
  - A typical B=16 step: 35.1 ms of GPU busy time, of which 3.1 ms is waiting for a late rank in the first all-reduce.
    That leaves **32.0 ms of compute**, plus 1.6 ms of idle time.
  - Unprofiled, the Engine lines give a **33.0 ms step at 16 running** (`running × 3.363 / gen tok/s`, 52 lines). ATOM R8
    gives **42.9 ms** at 16 running. ITL ≈ step / AL: 28 ms / 3.363 = 8.3 ms (p50 8.87) against 40.4 / 3.363 = 12.0
    (p50 12.55).
- **At matched B and with no long request in the batch, vLLM's verify forward is 4.8 ms shorter at B=16 (31.5 vs 36.4 ms,
  −13 %) and 4.7 ms shorter at B=14.** All of the difference is inside the transformer layers [M].
  - The KDA layer takes 296 µs in vLLM against 339 µs in ATOM's mono path; the DSA layer 466 against 545 µs.
  - The work around the forward (drafter, sampling, prep, commit) is the same on both sides: 1.9 vs 1.8 ms.
- **Run-wide the gap is larger, 33.0 vs 42.9 ms at 16 running.** The other ~5 ms is ATOM's mono penalty on steps that
  hold a ≥500K-token request. On those steps ATOM's R8 window runs 44.9 ms at B=16, against 38.2 cold. vLLM does not run
  mono at 80 rows. Its window had no long request, so its own long-row cost is not measured [I].
- **Prefill: no gap.** [M]
  - vLLM: 333 ms per 8,192 tokens (40.6 µs/token) on 17.9K-token chunks at a mixed, mostly long context.
  - ATOM r5 (standalone): 313 ms at ~115K (38.2 µs/token).
  - Client side, the two are equal on TTFT p50 (1.47 vs 1.40 s) and on the cached-prompt share (95.9 vs 96.5 %).
  - So the throughput gap is a decode gap.
- **What vLLM does better (ranked; ms per step at B=16, see §6 for the details and upstream status):**
  1. **The latent-MoE decode chain** (`amd_kernels` "kdamoe"), instead of mono K2 / ATOM's production MoE.
     - It is six FlyDSL kernels: a fused router + top-16 + sort; the latent down-projection with the MXFP4 quant in its
       epilogue; one routed-experts kernel; the shared experts on a second stream in parallel with it; a fused latent
       all-reduce + RMSNorm + up_proj; and a fused all-reduce + AttnRes + RMSNorm at the next layer's input.
     - MoE block (o_proj to MoE end): 236 µs against K2's 281 µs a layer at 80 rows, and against 293 µs on ATOM's
       production path at 90 rows.
     - **Saves −2.8 to −4.0 ms a step**, and −4.4 ms on B=17-24 steps.
     - The kernels are public: Inferact/amd-kernels, Apache-2.0, FlyDSL.
  2. **No mono at 80 rows**, so no mono long-row penalty: −1 to −3 ms a step run-wide [I]. Comes with item 1, or with
     our long-row top-k split.
  3. **DSA attention path**: −0.8 ms. Pieces:
     - MXFP4 indexer cache and FP4 logits (16 vs 26 µs);
     - the query/KV prologue on a second stream;
     - one kernel for DCP LSE combine + W_UV + gate, instead of 5;
     - FlyDSL sparse MLA.
  4. **DSpark drafter**: −0.4 ms. Pieces:
     - sharded `fc` (ATOM's 131 µs replicated GEMM);
     - one-launch norm + RoPE + KV insert;
     - FlyDSL SWA attention (77 vs 154 µs);
     - fused Markov chain.
  5. **KDA verify core** (bf16 in_proj + f_b + conv + `kda_verify_rmsnorm`): ~−0.9 ms in the layer. vLLM pays it back in
     a 0.44 ms per-step state commit, so ~−0.5 ms net.
- **Expected effect:** items 1-4 take ATOM's cold B=16 step from 38.2 to ~34 ms, and its run-wide 16-running step from
  ~43 to ~35-37 ms. ITL drops from ~12.5 to ~10.5-11 ms [I]. Item 1 is the one that matters.
- **Not worth copying:**
  - vLLM's `_commit_kda_state` (3 × 140 µs a step). ATOM's ReplaySSM commit takes 4 µs.
  - vLLM's host gap: ~1 ms idle per step unprofiled [I], against 0.04 ms in ATOM.
  - `--max-num-seqs 16`: vLLM's decode queues 2.9 requests on average.
  - vLLM's bf16 dense prefill GEMMs: ATOM's fp8 is 20-35 ms per 8K step faster.

## 1. Inputs and method

| what | where |
|---|---|
| vLLM run | `runs/20261211T0214Z_k31-vllm-c64-repro` (image `vllm-openai-rocm:kimi-k31-278c367`, source `ext/vllm-kimi-k31-278c367`, `amd_kernels` routes all on); decode0 trace 03:05:04-03:06:18 (20.1 s of kernels, 332 steps), prefill0 trace 03:07:19-03:08:00 (9.4 s, 10 steps) |
| ATOM decode | R7 `runs/20261210T2126Z_k31-tp8dcp8-c64-r7-1h` decode0 rank 0/5 (506 steps, 138 cold B=16 steps); R8 `runs/20261210T2357Z_k31-tp8dcp8-c64-r8-1h` decode0 rank 0 (462 steps; its B ≤ 16 steps nearly all hold a long request). Tree `src/atom-k31-tp8-decode-r2c`, mono to 80 rows, graphs 1..24 (R8) |
| ATOM prefill | `notes/TP8_DCP8_REPROFILE_2026-12-10.md` (r4 trace categories) + `notes/TP8_DCP8_ROWTAIL_GATHERS_2026-12-10.md` (r5 = serving tree) |
| outputs | `runs/<run>/analysis/`: `vd_rank{0,5}.pkl`, `vd_rank{0,5}_x.json`, `vd_layers_b{12,16}.json`, `vd5_layers_b16.json`, `vp_rank0{.pkl,_steps.json}`, `vd_b16_step_dump.txt`, `vp_step_dump.txt`, `upstream_*.txt`; R7: `r7_rank0_x.json`, `r7_layers_b{14,16,18}.json`, `r7r5_layers_b16.json`, `r7_b{16,18}_step_dump.txt`; R8: `r8_rank0{.pkl,_steps.json,_x.json}` |

Tools (stdlib, `notes/tp8dcp8/vllmcmp/`, on top of `notes/tp8dcp8/pdgap/extract.py`, which streams a trace into a pickle
with ~350 MB RSS):
- `xsteps.py`: one row per decode iteration, the same way for both engines.
  - It uses one functional category map for both.
  - It records per-phase spans (vLLM: prep / verify / post / draft; ATOM: replay / draft / post).
  - Per category it gives both the kernel sum and the wall-attributed ms (each busy instant split across the kernels that
    run then).
  - `sync` is the time collective kernels spend beyond 2× their median at the same B, i.e. waiting for a late rank.
- `cmp_table.py`: the median table for chosen B (`:cold` / `:hot` = indexer sum below / above 2.5 ms).
- `layers.py`: splits each step into layers and blocks by wall clock, from main-stream anchors (attention block: layer
  input to o_proj; MoE block: o_proj to the next layer input). It also gives the median kernel sequence of KDA layer 45
  and DSA layer 12.
- `prefill_steps.py`: per-step prefill categories (vLLM).
- `kern_list.py`, `dump_step.py`: per-kernel medians and one step's kernels.
- `engine_lines.py`: the unprofiled step from the 10 s Engine lines, `running × 3.363 / gen tok/s`.

## 2. The puzzle: what one vLLM iteration is [M unless noted]

- **Annotation.**
  - The model runner V2 wraps each step in `execute_context_<n>(<tok>)_generation_<m>(<tok>)` (CPU and GPU).
  - In the decode window: 180 × `generation_16(80)`, plus steps at 10-15 requests (all `5 × B` tokens) and 10 mixed steps
    with a 5-token context part (`execute_context_1(5)_…`, a just-landed request).
  - Inside one window the GPU runs, on the main stream:
    - step prep (0.22 ms of small kernels);
    - the target verify forward (93 layers, ~1,800 kernels, every request count captured as a FULL graph: sizes 1..80
      tokens, so no padding);
    - LM head + rejection (`_rejection_kernel`, `_resample_kernel`);
    - the KDA state commit (3 × `_commit_kda_state_kernel`, 0.44 ms);
    - one DSpark draft pass, 0.83 ms. That is the release DSpark: 5 GQA layers over a 2,048-token window, once for all 4
      drafts, then `markov_gumbel_chain_v163840_r512_mt1_k4` draws the 4 draft tokens in one launch.
  - Streams 2 / 6 / 8 carry only the DSA aux-stream work (indexer gather, MLA prologue) and the routed experts. There is
    no second batch.
- **Tokens per iteration:** 5 rows a request verified, 3.363 emitted. The log gives 3.34-3.37 per 10 s and per-position
  acceptance 0.998 / 0.998 / 0.36 / 0.000 [M]. ATOM: forced [1.0, 1.0, 0.363, 0.0].
- **Why the trace looked like 48.6 ms:**

  | B=16 steps (rank 0, 180) | value |
  |---|---|
  | period mean / median / p90 / max | 52.5 / **36.8** / 39.2 / 2,618 ms |
  | GPU busy (median) | 35.1 ms |
  | of which waiting for a late rank in a collective | 3.1 ms (almost all in the step's first `allreduce_attnres_rmsnorm…_norm`, e.g. 3.53 ms in step 238) |
  | **compute (busy − sync)** | **32.0 ms** |
  | GPU idle in the period | 1.6 ms |
  | window tok/s (332 steps, B × 3.363 / period) | 792, against ~1,250 for this instance outside the window (log) |

- **Unprofiled step by running count** (Engine lines, both decodes, steady state; vLLM 02:50-03:59 minus the profile
  window; ATOM R8 00:21-01:16):

  | running | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
  |---|---|---|---|---|---|---|---|
  | vLLM step (ms) | 23.4 | 26.0 | 28.7 | 31.6 | **33.0** | – (cap 16) | – |
  | ATOM R8 step (ms) | 28.0 | 32.0 | 36.3 | 40.1 | **42.9** | 42.9 | 47.0 |
  | vLLM ms per output token | 0.87 | 0.77 | 0.71 | 0.67 | **0.61** | | |
  | ATOM ms per output token | 1.04 | 0.95 | 0.90 | 0.85 | **0.80** | 0.71 | 0.70 |

  - Mean running: vLLM 10.2 / 10.5 with 2.9 waiting (`--max-num-seqs 16`, KV fetch in flight); ATOM 12.5 / 11.8 with 0.1
    waiting.
  - Implied mean step: vLLM 28.0 / 28.3 ms; ATOM 40.4 / 39.9 ms.
- **Client** (vLLM repro: the first 35 min of profiling-phase records, read at 03:17; ATOM R8: the full hour):
  - out tok/s: 2,499 vs 2,369.
  - ITL p50: 8.87 vs 12.55 ms.
  - TTFT p50: 1,468 vs 1,396 ms.
  - Cached prompt share: 95.9 vs 96.5 %; mean ISL 129K vs 134K; mean OSL 1,012 vs 982.
  - The repro sits below the reference's 2,740: the UMBP tier is halved and the profiler window stalled it.

## 3. Decode per step at matched B [M]

### 3.1 Wall-clock blocks (rank 0; rank 5 within 0.03 ms on both sides)

90 layers covered (layers 2-93: 67 KDA, 23 DSA). Layer 1 and the dense layer 0 are left out of the anchors.

| ms per step, median | vLLM B=16 (180) | ATOM R7 B=16 mono, cold (149) | Δ ATOM − vLLM | ATOM R7 B=18 production (46) | vLLM B=12 | ATOM R7 B=14 mono |
|---|---:|---:|---:|---:|---:|---:|
| KDA attention block (input AR/AttnRes/norm → in_proj → f_b → conv → recurrence → gated norm) | 3.99 | 3.90 | −0.09 | 4.42 | 3.62 | 3.70 |
| KDA-layer MoE block (o_proj → AR → AttnRes → router → down → experts + shared → latent tail) | **15.82** | **18.81** | **+2.99** | 19.95 | 14.04 | 17.08 |
| DSA attention block (prologue, indexer, top-k, DCP merge, sparse MLA, combine, W_UV, gate) | 5.21 | 6.03 | **+0.82** | 6.66 | 5.12 | 5.82 |
| DSA-layer MoE block | 5.50 | 6.51 | **+1.01** | 7.12 | 4.87 | 5.93 |
| **covered layers** | **30.53** | **35.29** | **+4.76** | 38.15 | 27.65 | 32.77 |
| per KDA layer / per DSA layer (µs) | 296 / 466 | 339 / 545 | +43 / +80 | 358 / 574 | 264 / 434 | 310 / 512 |
| verify forward, compute (vLLM: span − rank wait) | ~31.5 | 36.37 | +4.9 | 38.38 | 28.5 | 33.64 |
| prep + post + draft (ATOM: draft 1.24, post 0.53, idle 0.04) | 1.93 | 1.84 | −0.1 | 2.01 | 1.85 | 1.82 |
| **step (compute)** | **~33.4** (log: 33.0) | **38.21** | **+4.8** | 40.38 | ~30.4 (log 28.7) | 35.46 |
| ms per output token | 0.62 | 0.71 | +0.09 | 0.67 | 0.75 | 0.75 |

- Block boundaries [R vLLM README / I for ATOM]:
  - vLLM's "attention" block starts with the fused all-reduce that closes the previous layer's MoE (~15 µs).
  - ATOM mono's K2 does that all-reduce itself. So ~1.4 ms a step moves from vLLM's attention column to ATOM's MoE column.
  - Per-layer totals are not affected.
- **Hot steps** (≥500K request in the batch; R8, B=16 mono, 97 steps): 44.97 ms, +6.8 against R7 cold. Indexer 6.39 vs
  2.11 and MLA 2.81 vs 1.63. Per `notes/TP8_DCP8_DECODE_LONGROW_TOPK_2026-12-11.md` this is mostly a mono-path effect:
  production hot top-k 37.5 µs, mono 204 µs.
  - The same R8 window shows it directly: all 203 mono steps (B=13-16) are hot (indexer 6.2-6.4 ms a step). The 259
    production steps (B=17-20) in the same seconds, with the same long request resident, stay at 2.6-2.9 ms.
  - vLLM's window shows no long-row signature: top-k p99 39 µs, sparse MLA max 42 µs.

### 3.2 Categories (kernel-duration sums, median ms per step)

| category | vLLM B=16 | ATOM R7 B=16 mono cold | ATOM R7 B=18 prod | ATOM R8 B=16 mono hot |
|---|---:|---:|---:|---:|
| Mono K2 (o_proj + AR + AttnRes + MoE + shared, one kernel) | – | 25.90 | – | 25.90 |
| Mono K1 (AttnRes + norm + in_proj + conv + KDA, one kernel) | – | 3.96 | – | 3.97 |
| MoE routed experts | 13.35 (wall 6.67: overlapped with the shared experts) | in K2 | 13.92 | in K2 |
| MoE router + latent down + quant + sort | 2.76 | in K2 | 2.73 | in K2 |
| MoE latent tail / slot reduce / SiTU act (shared act) | 3.73 | in K2 | 0.53 | in K2 |
| Dense bf16 (vLLM incl. shared experts gate_up 1.6 + down 10.8, the latter on the main stream beside the experts) | 16.56 (wall 9.80) | 0.29 | 4.89 | 0.69 |
| Dense fp8 (ATOM online ptpc fp8) | – | 1.34 | 5.62 | 1.23 |
| TP all-reduce (vLLM fused AR + AttnRes + RMSNorm), excl. rank wait | 2.82 (+3.13 wait) | 0.05 | 3.70 | 0.05 |
| AttnRes standalone | 0.01 | 0.23 | 1.78 | 0.24 |
| KDA (conv, f_b, recurrence, gated norm, state) | 1.39 | in K1 | 1.99 | in K1 |
| DSA indexer (q/k quant, logits, top-k, DCP merge) | 2.71 | 2.11 | 2.16 | 6.39 |
| MLA (sparse attn, LSE combine, W_UV, KV write) | 1.12 | 1.63 | 1.68 | 2.81 |
| DCP collectives | 0.51 | 0.47 | 0.52 | 0.54 |
| Norm / quant / elementwise / misc | 0.46 | 0.36 | 1.23 | 1.26 |
| LM head + vocab exchange (vLLM post phase) | 0.15 | in replay | in replay | in replay |
| Sampling / rejection / KDA state commit / step prep | 0.89 | 0.53 | 0.54 | 0.54 |
| Drafter (whole draft pass) | 0.82 | 1.24 | 1.40 | 1.24 |
| kernels per step | 1,919 | 909 | 2,763 | 1,077 |

- Overlap is used on both sides, but differently.
  - vLLM: the routed experts run on one stream beside the shared experts on the other. Under DSA multistream, the indexer
    and DCP score gather run beside the MLA query/KV prologue.
  - ATOM production: the shared experts on streams 19/20. ATOM mono: everything inside K2.
- The sums do not add up to the step (overlap). §3.1 is the wall-clock truth.

## 4. One layer, side by side [M] (median over steps; offset from layer start / duration, µs; `‖` = other stream)

### 4.1 KDA layer (layer 45 of the KDA layers)

| vLLM B=16 (80 rows): 15 kernels, 308 µs | ATOM production B=18 (90 rows): 23 kernels, 349 µs | ATOM mono B=16 (80 rows): 2 kernels, 336 µs |
|---|---|---|
| 0 / 15 `allreduce_attnres_rmsnorm_h7168_ranks8_prefix_norm` (**previous MoE's TP AR + residual + AttnRes + RMSNorm, one kernel**) | 0 / 13 `_attn_res_fused` (no AR: up_proj output complete) | 0 / 58 **K1** `k3_mono_kda_pre` (AttnRes, norm, in_proj, conv, KDA, gated norm) |
| 15 / 25 `hgemm_bf16 t96x128` in_proj (bf16) | 13 / 25 CK fp8 in_proj | (in K1) |
| 39 / 5 `_kda_fb_gemm` + 44 / 5 `_causal_conv1d_update` + 50 / 9 **`kda_verify_rmsnorm`** (recurrence + gated RMSNorm, states read-only, commit after the step) | 38 / 24 `_replayssm_kda_fused` (conv + recurrence) + 62 / 4 `_rmsnorm_gated_fp8` | (in K1) |
| 59 / 9 o_proj `hgemm t64x64` | 66 / 7 o_proj fp8 `kernel_gemm_0` | 58 / 277 **K2** `k3_mono_k2` (o_proj, TP AR, MLP AttnRes, router, latent down, routed + shared experts, latent AR + norm + up_proj, final AR) |
| 69 / 15 `allreduce_attnres_rmsnorm…prefix_norm` (**o_proj AR + AttnRes + RMSNorm, one kernel**) | 73 / 14 `cross_device_reduce_2stage` + 86 / 11 `_attn_res_fused` | |
| 84 / 14 **`router_fused_e896_h7168`** (router GEMM + sigmoid + bias top-16 + BM16 sort aux) | 105 / 9 router `hgemm t64x32` + 140 / 6 `topk_reg` + 146 / 6 + 153 / 6 `opus_moe_sorting` P0 / P23 | |
| 98 / 15 **`bf16_latent_down_mxfp4_quant`** (down-projection with MXFP4 quant in the epilogue) | 114 / 26 latent down `hgemm t128x64` + 158 / 11 `fused_mx_quant_moe_sort` | |
| 118 / 17 shared gate_up `hgemm` → 136 / 17 SiTU act → 153 / 130 shared down `hgemm` ‖ 121 / 158 **`moe_experts_a4w4_situv2_h3584_i384_top16`** (stage 1 + act + stage 2, slot output) → 278 / 4 `moe_reduce_slots` | ‖ s20: quant 5 + gate_up 11 + act 6 + down 9 + `cross_device_reduce` 12 (shared) ; 169 / 92 `mfma_moe1` + 261 / 50 `gemm2_a4w4` | |
| 289 / 19 **`latent_tail_h3584_n896`** (latent AR + RMSNorm + up_proj shard; the final AR is deferred into the next layer's first kernel) | 319 / 9 `lamport` AR + 329 / 5 `add_rmsnorm_quant` + 334 / 15 up_proj `hgemm t128x128` | |

### 4.2 DSA (MLA) layer (layer 12 of the DSA layers)

| vLLM B=16: 30 kernels, 515 µs | ATOM production B=18: 40 kernels, 581 µs | ATOM mono B=16: 22 kernels, 546 µs |
|---|---|---|
| 0 / 14 `allreduce_attnres_rmsnorm` (AR + AttnRes + norm) | 0 / 9 `_attn_res_fused` | 0 / 9 `_attn_res_fused` |
| 19 / 10 + 29 / 10 `wvSplitKrc` (q_a / kv_a), 49 / 8 `hgemm t48x32` (indexer wq_b), 57 / 6 `_norm_quantize_key`, 63 / 6 `_quantize_query_weights` (**MXFP4 index K cache**) ‖ s8: q_b `hgemm t96x64` 15, KV write `concat_and_cache_mla` 5, W_UK `Cijk` 7, quant 6, scale 8 (**prologue on the aux stream**) | 9 / 12 q_a `hgemm`, 21 / 4 `fused_qk_rmsnorm_group_quant`, 26 / 6 q_b fp8 GEMM, 32 / 5 `_indexer_nope_quant_and_cache` (fp8) | same as production (8.8 / 11, 20 / 4, 25 / 5, 30 / 5) |
| 69 / 16 **`pa_mqa_logits_fp4_rowgroup`** (FP4 logits) | 36 / 28 `_gluon_deepgemm_fp8_paged_mqa_logits` | 34 / 27 (same) |
| 85 / 37 `radix_topk_one_block_decode` (same kernel family) ‖ s8: 81 / 20 `allgather_lastdim` | 64 / 34 `radix_topk…` + 98 / 22 `allgather_lastdim` | 61 / 34 + 94 / 21 |
| 120 / 110 `dcp8_topk_gather_merge_top2048` (gather + merge; this layer's median, mean 58 µs a layer) | 121 / 38 `select_kernel_0` (FlyDSL merge) + 159 / 4 `pack` | 115 / 38 + 153 / 4 |
| 236 / 10 `hgemm` ‖ 238 / 23 **`sparse_mla_fp8ds_mh…flydsl`** (s8) | 164 / 15 fp8 GEMM, 179 / 19 W_UK `_batched_gemm_a8w8`, 198 / 5 `fused_qk_rope_concat_and_cache_mla`, 204 / 4 `_patch_work_kv_ranges`, 208 / 32 `mla_a8w8_qh32…lse_ps`, 240 / 4 `kn_mla_reduce` | 158–230: same 6 kernels (W_UK 18, MLA 32) |
| 268 / 21 **`dcp8_lse_combine_vup_mla_h12_kv512_m5_e_gate`** (DCP LSE combine + W_UV + sigmoid gate, one kernel) | 245 / 11 W_UV `_batched_gemm_a8w8` + 255 / 24 `aiter_dcp_lse_combine` + 282 / 4 quant + 286 / 9 g_proj fp8 + 295 / 4 `_fused_sigmoid_mul…quant` | 231–283: same 5 kernels |
| 288–515: o_proj + MoE as in 4.1 (227 µs) | 299–581: o_proj + MoE as in 4.1 (282 µs) | 283 / 263 K2 |

- vLLM fuses where ATOM runs several kernels:
  - TP AR + AttnRes + RMSNorm: 2 places a layer.
  - Router + top-k + sort: 4 kernels → 1.
  - Latent down + MXFP4 quant: 2 → 1.
  - Experts stage 1 + 2: 2 → 1.
  - Latent AR + norm + up_proj: 3 → 1.
  - f_b + verify + gated norm.
  - DCP combine + W_UV + gate: 5 → 1.
- ATOM fuses more where it runs mono K1/K2 (2 kernels a KDA layer), but K1 + K2 are slower than vLLM's chain at 80 rows.
  - vLLM's own README (`models/kimi_k3/amd/specialized_decode/README.md`) says the same of its own mono kernels, which
    come from the same sgl-amd-mono line: "at 32 and 64 rows they lose to vLLM's decode, so a served step is capped at
    16 (`MAX_ROWS`)" [R]. vLLM's C=64 recipe leaves them off.

## 5. Drafter and between-step work [M]

| ms per step, B=16 | vLLM | ATOM R7 |
|---|---:|---:|
| draft context write | ~0.08 (`bf16_linear_n896_k35840` 18 µs: **fc sharded across TP**, + `bf16_reduce_gather_norm` 36 + one `norm_rope_insert…l5` launch for 5 layers) | 0.34 (`draft_kv_ring`: replicated fc `hgemm t128x64` **131 µs**, plus ~10 norm / rope / cache kernels) |
| 5 draft layers (attention + MLP + 2 AR each) | ~0.47 (**FlyDSL `swa_gqa` 10 µs + combine 5**, fused `norm_rope_insert`, `bf16_mlp_gemm` ×2, `allreduce_fusion`) | ~0.62 (`kernel_unified_attention_2d` **31 µs**, qk norm + rope + clamp + copy + cache 5 kernels, `lamport` AR + `add_rmsnorm_quant`) |
| draft LM head + vocab exchange | 0.11 (`bf16_gemm_n20480` + `all_to_all`) | 0.11 (`gemm_band_stream` + `allgather_lastdim`) |
| Markov draft sampling | 0.12 (`markov_gumbel_chain…k4`, 1 launch) | 0.12 (`_markov_stage1` + `_argmax_stage2` × 4) |
| **draft total** | **0.83** | **1.25** |
| target LM head + rejection / postprocess | 0.21 + 0.13 | 0.08 (in `forward`) + 0.27 (torch elementwise) |
| KDA state commit | **0.44** (`_commit_kda_state` × 3) + 0.05 conv compaction | 0.004 (`_replayssm_commit`) |
| step prep | 0.22 | 0.18 (`kn_get_mla_metadata` 0.135) |
| **total outside the verify forward** | **1.93** | **1.84** |

## 6. What ATOM should adopt, ranked

Upstream checked on 2026-12-11 by GitHub API search of ROCm/ATOM and ROCm/aiter (merged and open PRs; lists in
`runs/20261211T0214Z_k31-vllm-c64-repro/analysis/upstream_search.txt`, details in `upstream_prs.txt`). Inferact/amd-kernels
@b0f594cb01 (public, Apache-2.0, FlyDSL only; vLLM imports it as `amd_kernels`) holds every vLLM decode kernel named
below.

| # | item | est. saving | evidence | upstream | effort |
|---|---|---|---|---|---|
| 1 | **Latent-MoE decode chain for 17-192 rows (and replacing mono K2 at ≥32 rows).** In order: `router_sigmoid_bias_top16_e896_h7168`; `bf16_latent_down_mxfp4_quant_k7168_n3584`; `mxfp4_h3584_i3072_e896_top16` (one experts kernel, slot output); shared experts on a second stream beside it; `allreduce_latent_rmsnorm_up_proj_h3584_n896_ranks8` (latent tail); `norm/allreduce_attnres_rmsnorm_h7168_ranks8` as the next layer's input (final AR deferred into it) | **B=16: −2.8 to −4.0 ms a step** (MoE block 281 → 236 µs a layer, × 92, less the ~15 µs AR that moves into the next layer's input). **B=18 production: −4.4 ms** (293 → ~245 µs). Per output token −0.05 to −0.07 ms | [M] §3.1 / §4.1; [R] `akr_moe.py` | amd-kernels: all 5 kernels. aiter: #7157 **open** (FlyDSL TP AR + AttnRes, decode ≤ 8 tokens only), #5670 merged (FlyDSL AR + RMSNorm). ATOM: #4209 merged into **`k3-455-dev`, not main** (router + latent down as one GEMM, gfx1250 only); #4413 merged into `k3-455-dev` (K2-DP one weight pass at 81-128 rows, AttnRes quant fusion, KDA o-norm fusion). Nothing on ATOM main for gfx950 TP8 | **M-L**: 3-5 days. Call or copy the 5 entries into ATOM's `KimiMoE` decode path behind a flag. Needs FlyDSL ≥ 0.5.5 in the decode image, and graph-capture warm-up of every row count. A/B against mono at 16 / 32 / 48 / 64 / 80 rows. GSM8K gate (not bit-identical to K2) |
| 2 | **Drop mono for wide steps** (with #1), or land the long-row split top-k | **−1 to −3 ms a step run-wide** [I]. ≥500K requests show up in a large share of steps (R8 window: all 203 mono steps hot, +6.8 ms, while its 259 production steps stay cold; ≥512K requests are 2.7-6.9 % of decode requests). The mono-only part of that penalty is 3-5× per element (longrow note) | [M] R8 vs R7; [R] longrow note | our `AITER_TOPK_DECODE_LONG_ROW_SPLIT` overlay (−3.3 ms on hot steps); nothing upstream | S once #1 is in (config); S now (overlay flag) |
| 3 | **DSA decode attention:** MXFP4 index K cache with FlyDSL `pa_mqa_logits_fp4_rowgroup` (16 vs 26 µs); MLA prologue on an aux stream beside the indexer; `dcp8_lse_combine_vup_mla_h12_kv512` (combine + W_UV + gate, 21 µs vs 51 µs over 5 kernels); FlyDSL sparse MLA (23 vs 32 + 4 µs) | **−0.8 ms a step** (DSA attention block 262 → 227 µs × 23) | [M] §4.2 | ATOM #3042 merged (OPUS FP4 index cache + mono indexer for K3.1/GLM DCP8), aiter #7798 merged (FP4 indexer writer); ATOM #3006 merged (MLA post fold into K2, ≤ 16 rows only); aiter #9415 closed (FlyDSL mqa_logits_mxfp4, DSV4.1 layout); amd-kernels `attention/dcp8_lse_combine_vup_mla_h12_kv512`, `attention/fp8_sparse_mla_decode_dcp8_h96_kv512_top2048`, `collectives/dcp8_topk_gather_merge_top2048` | **M**: the FP4 index cache changes the P/D KV format, so the prefill must write FP4 too; the combine kernel is a drop-in |
| 4 | **DSpark drafter:** shard the context `fc` (131 → ~55 µs); one launch for context K norm + RoPE + KV inserts; FlyDSL SWA GQA decode (77 vs 154 µs); fused norm + RoPE + insert per draft layer | **−0.4 ms a step** | [M] §5 | ATOM #4300 merged (MiniMax-M3: fc split across TP + one-launch cache write; "Kimi-K3 DSpark GQA can switch in a follow-up"); ATOM #4202 open (shorter lossless-sampling launches); aiter #8375 closed (fused Markov sampler); amd-kernels `gemm/bf16_linear_gather_n896_k35840_ranks8`, `attention/norm_rope_insert_d64_rot64`, `sampling/markov_gumbel_fused_v163840_r512` | **S-M**: the #4300 pattern applied to `kimi_k3_dspark_gqa.py` |
| 5 | **KDA verify core** for the non-mono path: bf16 in_proj + `kda_verify_rmsnorm_h12_d128` (states read-only, ring written) | **−0.5 ms net** (−0.9 in the layer; vLLM then pays 0.44 ms of state commit, which ATOM's ReplaySSM ring avoids, so keep ATOM's commit) | [M] §4.1, §5 | ATOM #4413 (`k3-455-dev`): `ATOM_KIMI_KDA_ONORM_FUSION` (gated norm + o_proj quant in the conv + ReplaySSM epilogue); aiter #7529 closed (FlyDSL KDA verify); amd-kernels `attention/kda_verify_rmsnorm_h12_d128` | **S-M** (cherry-pick from `k3-455-dev`) |
| 6 | Prefill: AttnRes 9.4 → 5.7 ms and norm / misc 19 → 10 ms per 8K step (vLLM's `_attn_res_regtile` and fewer small kernels) | ~−5 to −10 ms per 8K step (−2-3 %) [I] | [M] §7 | aiter #7157 open (prefill AR + AttnRes, −2.9 to −4.9 % on SGLang K3) | M |

- Items 1-4 together: B=16 cold 38.2 → **~34 ms**, B=18 40.4 → **~35 ms**; run-wide at 16 running ~43 → **~35-37 ms** with #2.
  That is ITL ~12.5 → ~10.5-11 ms against vLLM's 8.9 [I].
- The rest of the gap: vLLM's experts kernel overlaps the shared experts on the other stream, and its MoE block at 80 rows
  is 236 µs. A chain port should land near that, not below.
- **Do not adopt:**
  - `--max-num-seqs 16`: ATOM's per-token cost keeps falling to B=20 (0.70 ms at 18-20).
  - vLLM's KDA state commit.
  - bf16 dense GEMMs in prefill.
  - vLLM's `dcp8_topk_gather_merge`: 58 µs a layer, the same as ATOM's gather + `select_kernel`, and it spikes to 110 µs
    on some layers.

## 7. Prefill per token [M vLLM trace, M ATOM reprofile + I r5 scaling]

- vLLM chunks: `max_num_batched_tokens=18432`, here 17,920-token steps, 1-6 requests each.
- Steady steps (6 of 10): 663-777 ms, i.e. **40.6 µs/token (median)**.
  - The first step holds the profiler start (1.2 s). One step has 1.8 s of symmetric-memory barrier wait (rank skew).
- Context: the 52 requests that were prefilling during the window have a token-weighted context of ~214K. That is
  long-heavy: a 445K→555K continuation and a fresh 259K prompt [M client records]. It is not per step.
- ATOM: r5 is 292 ms (0-16K context), **313 ms (~115K)** and ~371 ms (~400K, r4 397 − 26) per 8,192-token step, i.e.
  35.7 / 38.2 / ~45 µs/token.

| ms per 8,192 tokens | vLLM (steady, mixed ~200K ctx) | ATOM r4 ~115K | ATOM r5 ~115K |
|---|---:|---:|---:|
| MoE GEMMs (vLLM: MegaMoE EP8 `megamoe_large_stage1…combu2_dp_a4w4`, dispatch + experts + combine in one) | 84.8 | 52.1 + routing 15.9 | ~52 + ~14 |
| MoE / row-tail collectives (vLLM: SP `_pull_ag_rows` / `_push_rs_rows` + slot sums; wall) | 52.4 + barriers 11.4 | 101.6 | 77.9 |
| **MoE + its communication** | **~149** | ~170 | **~144** |
| Dense GEMMs | bf16 101.2 (wall 87.1) | fp8 46.9 + bf16 19.6 | ~same as r4 |
| Attention (indexer, DCP push / gathers, MLA, ShardQ) | 18.3 + 16.5 + 12.8 + 12.5 = 60.1 | 19.1 + 12.0 + 28.7 = 59.8 | ~same |
| KDA | 12.4 | 13.4 | 13.4 |
| AttnRes | 5.7 | 9.4 | 9.4 |
| Norm / quant / misc | 10.3 | 19.2 | ~18 |
| **step** | **332.6** (busy 328.8; main stream 285.2) | 339.1 | **313.3** |

- Prefill is at parity per token. vLLM runs at a longer mixed context and twice the chunk size.
  - ATOM is ahead on dense GEMMs (fp8).
  - The two are level on MoE + communication: vLLM's SP + MegaMoE EP8 against ATOM's TP MoE with the row tail.
  - vLLM is ahead on AttnRes and small kernels.
- Server side, per instance: vLLM prefill computed 13.1K prompt tok/s (waiting 0.9), ATOM 15.2K (waiting 6.1). TTFT p50
  is equal. Nothing in prefill explains the throughput gap.
- ATOM main already has SP-prefill MegaMoE (#3512 merged, `--moe-backend mega`), should the EP8 MegaMoE prefill be
  wanted.

## 8. Caveats

- The vLLM decode window is profiler-perturbed: host stalls, then waits in the first collective of a step. Every vLLM
  number above is busy-minus-wait or a wall-clock block inside the step. The unprofiled Engine-line step (33.0 ms at 16)
  agrees with the trace's compute (32.0 ms + ~1 ms unprofiled idle).
- R8's B ≤ 16 (mono) steps are all "hot" (long request), so the cold ATOM reference is R7. R7 and R8 run the same decode
  tree; R8 adds graph sizes 17-23.
- vLLM's routed-expert time is wall-shared with the shared experts. The "MoE routed experts" sum (13.35 ms) and the R7
  production MoE (13.92 ms at 90 rows) are comparable per launch: 145 vs 151 µs. The MoE gain in item 1 comes from fusion
  and overlap around the experts, not from a faster expert GEMM.
- No routing ids are in either trace. Both runs serve the same AgentX dataset and synthetic AL, so the distinct-expert
  load should match [I].

## 9. Repro

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
V=runs/20261211T0214Z_k31-vllm-c64-repro/analysis; R7=runs/20261210T2126Z_k31-tp8dcp8-c64-r7-1h/analysis
R8=runs/20261210T2357Z_k31-tp8dcp8-c64-r8-1h/analysis; P=notes/tp8dcp8/pdgap; X=notes/tp8dcp8/vllmcmp
nice python3 -I $P/extract.py runs/20261211T0214Z_k31-vllm-c64-repro/decode0/torch_prof/dp0_pp0_tp0_*.gz $V/vd_rank0.pkl
nice python3 -I $P/extract.py runs/20261211T0214Z_k31-vllm-c64-repro/prefill0/torch_prof/dp0_pp0_tp0_*.gz $V/vp_rank0.pkl
nice python3 -I $P/extract.py runs/20261210T2357Z_k31-tp8dcp8-c64-r8-1h/decode0/torch_prof/rank_0/*.gz $R8/r8_rank0.pkl
nice python3 -I $X/xsteps.py $V/vd_rank0.pkl vllm $V/vd_rank0_x.json vllm_r0
nice python3 -I $X/xsteps.py $R7/r7_rank0.pkl atom $R7/r7_rank0_x.json r7_r0
nice python3 -I $X/cmp_table.py vLLM_B16=$V/vd_rank0_x.json@16 ATOM_R7_B16=$R7/r7_rank0_x.json@16:cold ATOM_R7_B18=$R7/r7_rank0_x.json@18
nice python3 -I $X/layers.py $V/vd_rank0.pkl vllm 16 $V/vd_layers_b16.json
nice python3 -I $X/layers.py $R7/r7_rank0.pkl atom 16 $R7/r7_layers_b16.json
nice python3 -I $X/prefill_steps.py $V/vp_rank0.pkl $V/vp_rank0_steps.json
python3 -I $X/engine_lines.py runs/20261211T0214Z_k31-vllm-c64-repro/decode0/server.log 02:50:00 03:59:00 03:05:00-03:07:00
```
