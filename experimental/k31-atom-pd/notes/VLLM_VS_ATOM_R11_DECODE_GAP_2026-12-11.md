# Kimi-K3.1-Pro FP4 TP8/DCP8 P/D decode at C=64: where ATOM R11 loses ~3 ms a step to vLLM (2026-12-11)

Question: server metrics from the two 1-hour C=64 1P2D runs give vLLM 28.0-28.3 ms per decode iteration at a mean batch of
11.2-11.4, and ATOM R11 30.8-31.3 ms at 11.0-11.4. Spec decode is the same on both sides (59 % acceptance, 3.36 tokens a
request a step). Standalone, ATOM R11 is ~29.5 ms at that batch. Where do the ~3 ms go, and what fixes them?

Desk work only (login node, streaming tools, no GPU). Tags: [M] measured in the traces or logs, [R] read in source or a PR,
[I] inferred. Rank 0 on both sides.

## TL;DR

- **Relabel bug: neither trace is affected, so per-kernel numbers here and in the earlier notes stand** [M].
  - ATOM: the R11 image runs HIP 7.2 (`hip_runtime_version 70253211`) with roctracer 4.1. Graph records come stream by
    stream in start order, and data dependencies hold (0 violations in 54K `latent_down → experts`, 14K
    `select → MLA → combine` pairs).
  - vLLM: the image is torch 2.13.0+rocm10.0.0 with rocprofiler-sdk, so it is a candidate. It shows none of the
    signatures:
    - <0.1 % dependency violations (1-33 per 8-30K pairs, all within ~1 µs of clock jitter);
    - tight spreads per name (`moe_experts` 103/135/169 µs p10/p50/p90, matching amd-kernels' 129 µs microbench);
    - every side-stream name stays on the side stream in all 333 launches.
  - The skill's premise (records in file order = capture order) is false for this trace: the next layer's q_a
    `wvSplitKrc` sits in the file before this layer's shared gate_up. Running its relabel would scramble correct names,
    so it was not applied.
  - The vLLM shared-expert `hgemm` that looks impossible (115-170 µs for a ~3 µs GEMM) is real wall time. It is CU-starved
    behind the persistent experts kernel and ends within ~3 µs of the experts' end. ATOM's FP8 shared GEMM shows the
    same pattern (81-88 µs).
- **The gap has two parts** [M]:
  - **About +1.2 to +1.8 ms on every step at matched B**:
    - B=10: 29.67 vs 28.22 ms;
    - B=12: 31.60 vs 30.37;
    - B=14: 33.79 vs 32.48;
    - B=16: 35.46 vs 33.67.

    These are profiled compute steps: busy minus rank wait, plus idle.
  - **About +2.0-2.6 ms more on steps at B ≡ 3 (mod 4)**, where ATOM's captured graph runs its side-stream branches
    serially:
    - B=11 (33.21 ms; 32.57 ms in the R11 1P1D trace) and B=15 (37.26) are slower than B=12 (31.60) and B=16 (35.46).
    - That is about 25 % of the hour's steps (Engine-line histogram), so ~0.6 ms a step averaged.
  - Together that is ~2.0 ms in trace terms. The remaining ~0.5-1 ms against the 2.9 ms server gap is consistent with
    the profiler inflating vLLM more than ATOM (vLLM traced ~29.1 ms at B≈11.2 against 28.0-28.3 unprofiled; ATOM ~31.4
    against 30.8-31.3) [I].
- **Ranked fixes (ms a step at the hour's batch mix; details in §5):**
  1. **Fused TP all-reduce + AttnRes + RMSNorm at both layer boundaries, with the MoE's final all-reduce deferred into
     the next layer: −1.2 to −1.4 ms.**
     - ATOM runs a lamport AR (10.9 µs) plus `_attn_res_fused` (9.5 µs) at 2 sites a layer, 3.9 ms a step. vLLM runs one
       `allreduce_attnres_rmsnorm` (13-14 µs) per site, 2.5 ms a step.
     - Already written in our `src/atom-k31-tp8-decode-r5-kda` tree (`ATOM_K3_AKR_ATTNRES_AR`,
       `ATOM_K3_AKR_ATTNRES_INPUT`) but not measured. aiter #7157 is open.
  2. **Side-stream serialization in 1 of every 4 captured graphs: −0.6 ms averaged (−2.0 to −2.6 ms on B = 3, 7, 11,
     15, 19, 23).**
     - Upstream ROCm/ATOM #2604 (open) diagnoses exactly this: HIP binds each graph's parallel stream to a rotating
       hardware queue, and one graph in four lands on the launch queue.
     - Its fix is opt-in `ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1`. Small port.
  3. **FP4 DSA index cache and logits: −0.3 to −0.6 ms.** ATOM's FP8 logits take 29 µs alone, 42-44 µs beside the
     overlapped prologue, against vLLM's FP4 16.5 µs, at 24 layers. This changes the P/D KV format: a large job.
  4. **KDA verify core: −0.3 ms net.** ATOM's `_replayssm_kda_fused` + gated norm take 28.4 µs, vLLM's f_b + conv +
     `kda_verify_rmsnorm` 18.8 µs, at 67 layers. vLLM pays 0.32 ms of state commit that ATOM does not.
  5. **Host-paced idle between steps: −0.4 ms** (0.53 vs 0.09 ms). It is the same standalone (0.45 ms), so it is not P/D.
  6. **Sparse MLA decode: −0.25-0.4 ms** (40 µs of patch + `mla_a8w8` + reduce, against FlyDSL `sparse_mla` 23 µs).
  7. Smaller: decode top-k (−0.2-0.3 ms) and the SWA draft attention (−0.1 ms).
  - ATOM is already ahead, and should keep:
    - the MoE block, −1.0 ms (FP8 shared experts contend less with the experts kernel);
    - the dense FP8 GEMMs, −0.6 ms;
    - in-graph idle, −0.3 ms;
    - sampling and KDA commit, −0.26 ms.
- **P/D vs standalone, same flags and the same B=16 graph: +1.5 ms** (35.46 vs 33.99) [M].
  - MoE block +1.1: experts 126 → 137 µs a launch, real routing.
  - DSA +0.5: FP8 logits 31 → 49 µs at the longer P/D contexts; fused combine 13 → 23 µs from DCP rank skew; MLA 45 → 29 µs.
  - Idle +0.1.
  - No KV landing: no Mooncake or KV kernels on the decode GPU, memcpy 0.025 ms a step. The host is not on the critical
    path: `prepare_model` waits 22 ms of each step.
  - The standalone bench (B = 8/16/24) never runs a B ≡ 3 (mod 4) graph, so "29.5 ms at B≈11", interpolated from it,
    also misses the ~0.6 ms average from item 2.

## 1. Inputs and method

| what | where |
|---|---|
| ATOM R11 C=64 P/D decode0 | `runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h/decode0/torch_prof/rank_0/…175348_932…gz` (20.1 s, 586 steps, B = 11-18). Tree `src/atom-k31-tp8-decode-r4-dsa` d7ab7498a, flags `overrides/nightly-tp8dcp8-1p2d-c64-r11.yaml` |
| ATOM R11 1P1D C=32 decode0 (second server launch, same node 190) | `runs/20261211T1027Z_k31-tp8dcp8-1p1d-c32-r11-1h/decode0/torch_prof/rank_0/…110144_091…gz` (665 steps, B = 8-12) |
| ATOM R11 standalone (the clean reference) | `runs/20261211T1010Z_dsa-srv-r11final` B=16 profile (57 steps; same tree and flags, AgentX-like 100-140K prompts) |
| vLLM C=64 P/D decode0 rank 0 | `runs/20261211T0214Z_k31-vllm-c64-repro` (`vd_rank0.pkl` from the earlier compare). Profiler-perturbed: only "normal" steps are used (no rank wait ≥ 0.3 ms in collectives, no host-paced prep > 0.6 ms). That leaves 3-8 steps a B at B = 10-15; at B=16 the 154 steps without host stall are used with the rank wait subtracted |
| outputs | `runs/…r11-1h/analysis/`: `r11_rank0.pkl`, `r11c32_rank0.pkl`, `*_ss.json` (step_split), `decode_steps_r11_vs_vllm.csv` (**one row per decode iteration, 1,640 rows**, all four traces), step dumps; `runs/…r11final/analysis/b16_rank0_ss.json`; `runs/…vllm-c64-repro/analysis/vd_rank0_ss.json` |

Tools: `notes/tp8dcp8/tracecmp/` (stdlib, on `notes/tp8dcp8/pdgap/extract.py` pickles; each script's docstring says what it
does):
- `relabel_check.py`, `launch_order.py`, `launch_dump.py`, `dep_check.py`: the relabel-bug tests (§2).
- `step_split.py`: one row per iteration, the same for both engines, split into the blocks the brief asks for, with
  wall-attributed time, the idle split, rank wait and layer blocks.
- `cmp_split.py`: median tables (`cmp_split_wall.md`, `cmp_split_sum.md`).
- `rows_csv.py`: exports the per-iteration CSV.
- `layer_seq.py`: per-kernel sequences (`seq_{atom,vllm}_b{11,12,14}.md`).
- `overlap_by_b.py`, `join_check.py`: the graph serialization and join checks.
- `up/`: the upstream searches.

Block definitions (`step_split.py`):
- **MoE block** is positional: every kernel on any stream from a layer's fused router to its latent tail. That covers the
  router, latent down + quant, routed experts + slot reduce, the shared experts, and the latent AR + norm + up_proj.
- **Dense GEMM** is every GEMM outside the MoE block, including ATOM's target LM head.
- **Comm** is the TP AR, vLLM's fused AR + AttnRes + RMSNorm (its own row) and the DCP gathers.
- **Drafter** is the DSpark pass.
- **Sampling / prep** is everything else outside the verify forward.
- **Idle** is split into idle inside the verify forward (gaps between graph nodes, joins) and idle between steps.
- A **layer** runs from the end of the previous latent tail to the end of its own. Its "attn" part runs up to the router.

## 2. Does the ROCm 10 graph-relabel bug affect these traces? No [M]

| check | ATOM R11 (HIP 7.2, roctracer 4.1) | vLLM (torch 2.13.0+rocm10.0.0, rocprofiler-sdk, no `roctracer_version` in the header) |
|---|---|---|
| multi-stream graph launches | 588 of 1,175 | 333 of 666 |
| graph kernels > 3x off their name's median (the skill's metric) | 4.9 %; 99 % of those are the two generic names `kernel_gemm_0` (87 %, every FP8 GEMM shape) and `dynamic_per_token_scaled_quant` (13 %) | 0.44 % |
| names seen on both the main and the side stream | 3 generic GEMM/quant names | 1 (`hgemm t96x64`, 244 vs 5,856) |
| records in file order within a stream | always start-time order (0 inversions) | 32,908 inversions; file order is neither start order nor capture order |
| producer → consumer across streams (consumer starting before its producer ends, −1 µs tolerance) | `latent_down→experts` 0 / 54,004; `select→MLA` 0 / 14,088; `MLA→combine` 0 / 14,088 | `latent_down→experts` 5 / 30,636; `experts→reduce` 33 / 22,448; `experts→latent_tail` 1 / 30,636; `merge→sparse_mla` 2 / 7,992 (all within ~1.4 µs) |

- If names were slid onto other kernels, cross-stream dependencies would be violated wholesale, and big kernels would
  carry small kernels' durations. Neither happens.
- The relabel script assumes names in file order are capture order. That does not hold for the vLLM trace (record 113 is
  the next layer's q_a, before record 115, this layer's shared gate_up), so its output would be wrong. It was not run:
  - it `json.load`s whole traces, which is not allowed on the login node;
  - the runners are reserved for the 4-node benchmark.
- The replay puts the routed experts on the side stream on both engines, although both capture them on the main stream
  ([R] vLLM `akr_moe.py` `_shared`, ATOM `akr_moe.py` `LayerChain.forward`). That is HIP's choice of branch stream at
  replay, not a mislabel: the HIP 7.2 ATOM trace, which is not affected, does the same.
- **Consequence for the earlier notes:**
  - Their per-kernel numbers stand (`VLLM_VS_ATOM_TRACE_COMPARE`, `TP8_DCP8_PD_DECODE_GAP`, `FUSED_MOE_CHAIN`,
    `DSA_DRAFTER`).
  - One reading needs care: vLLM's "shared down `hgemm` 130 µs" (compare note §4.1) is CU starvation beside the experts
    kernel, not GEMM work. The note's wall-clock blocks already handle it.
- Separate oddity, unverified: in 657 of 54K P/D MoE layers (1.2 %, every B; 0 of 5,129 standalone), ATOM's latent tail
  starts ~18 µs before the routed branch (`moe_experts` → `moe_reduce_slots`, on its own replay stream) ends
  (`join_check.py`).
  - The pattern fits a +18 µs clock offset on that queue: shifted back, every edge holds.
  - If it were real, it would be a missing join edge, a race. That is worth one GSM8K check on a P/D decode.

## 3. One row per decode iteration: the split at matched B [M]

All per-iteration rows are in `decode_steps_r11_vs_vllm.csv`. Median ms a step, wall-attributed (kernel-sum version in
`notes/tp8dcp8/tracecmp/cmp_split_sum.md`). V = vLLM normal steps, A = ATOM R11 C=64, A·c32 = ATOM R11 1P1D, SA = ATOM R11
standalone.

| ms a step | V B=11 | A B=11 | A·c32 B=11 | V B=12 | A B=12 | A·c32 B=12 | V B=14 | A B=14 | V B=16 | A B=16 | SA B=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MoE block (router → latent tail, incl. shared experts) | 14.62 | 16.23 | 15.43 | 16.34 | **15.37** | 15.16 | 17.64 | 16.40 | 18.49 | 17.81 | 16.72 |
| DSA/MLA attention (indexer, top-k, merge, MLA, combine, W_UK/W_UV, RoPE/KV) | 3.30 | 4.59 | 4.72 | 3.19 | **4.09** | 4.17 | 3.49 | 4.23 | 3.22 | 4.29 | 3.78 |
| KDA layers (f/b, conv, recurrence, gated norm) | 1.32 | 1.95 | 1.96 | 1.32 | **1.96** | 1.97 | 1.35 | 1.98 | 1.40 | 1.99 | 1.97 |
| Norm / AttnRes / quant | 0.30 | 2.05 | 2.06 | 0.30 | **2.09** | 2.10 | 0.35 | 2.13 | 0.31 | 2.13 | 2.13 |
| Dense GEMMs (outside MoE; ATOM incl. LM head) | 3.11 | 2.55 | 2.54 | 3.17 | **2.53** | 2.51 | 3.34 | 3.25 | 3.43 | 3.27 | 3.35 |
| Comm: TP all-reduce (ATOM lamport / 2-stage) | 0.06 | 1.85 | 1.81 | 0.06 | **1.99** | 1.92 | 0.07 | 2.14 | 0.07 | 2.18 | 2.79 |
| Comm: fused AR + AttnRes + RMSNorm (vLLM) | 2.40 | – | – | 2.49 | – | – | 2.65 | – | 6.04 (3.26 rank wait) | – | – |
| Comm: DCP gathers | 0.21 | 0.38 | 0.38 | 0.23 | **0.42** | 0.41 | 0.22 | 0.49 | 0.26 | 0.51 | 0.39 |
| LM head + vocab exchange (vLLM post) | 0.13 | – | – | 0.13 | – | – | 0.15 | – | 0.15 | – | – |
| Drafter (DSpark pass) | 0.75 | 0.86 | 0.86 | 0.76 | **0.88** | 0.87 | 0.80 | 0.91 | 0.82 | 0.92 | 1.05 |
| Sampling / rejection / commit / prep | 0.70 | 0.49 | 0.49 | 0.76 | **0.50** | 0.50 | 0.81 | 0.51 | 0.89 | 0.52 | 0.69 |
| idle inside the verify forward | 1.45 | 1.69 | 1.72 | 1.49 | **1.17** | 1.18 | 1.54 | 1.17 | 1.55 | 1.16 | 1.17 |
| idle between steps (host gaps) | 0.09 | 0.55 | 0.75 | 0.09 | **0.53** | 0.69 | 0.09 | 0.54 | 0.09 | 0.53 | 0.45 |
| **compute step (busy − rank wait + idle)** | **28.78** | **33.21** | 32.57 | **30.37** | **31.60** | 31.50 | **32.48** | **33.79** | **33.67** | **35.46** | **33.99** |
| GPU-busy fraction | 0.95 | 0.93 | 0.92 | 0.95 | 0.95 | 0.94 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |
| per KDA / DSA layer (µs, layer cut) | 245 / 413 | 280 / 500 | 272 / 494 | 266 / 431 | 269 / 464 | 266 / 463 | 284 / 462 | 290 / 491 | 297 / 461 | 306 / 512 | 295 / 478 |
| steps | 4 | 45 | 77 | 4 | 66 | 121 | 4 | 172 | 154 | 14 | 57 |

- No B=8 step in either P/D window: the C=64 window has B = 11-18 (ATOM) and 10-16 (vLLM). ATOM 1P1D gives B=8: 27.62 ms
  period, 25.67 busy.
- No long request in either window:
  - ATOM's DSA indexer stays at 2.5-3.1 ms a step;
  - vLLM's top-k p90 is 31 µs;
  - so no outlier steps needed dropping on the ATOM side.
- Δ at B=12 (good graph), ATOM − vLLM: **+1.23 ms**.
  - Layers covered +0.96:
    - KDA attention half +1.0;
    - DSA attention half +0.9;
    - MoE halves −1.0.
  - Outside the verify forward: +0.27.
  - By block:

    | block | Δ ms |
    |---|---:|
    | AttnRes / norm / quant | +1.79 |
    | TP AR vs vLLM's fused AR | −0.56 |
    | DSA/MLA | +0.90 |
    | KDA | +0.64 |
    | between-step idle | +0.44 |
    | DCP gathers | +0.19 |
    | drafter | +0.12 |
    | MoE | −0.97 |
    | dense GEMM + LM head | −0.77 |
    | in-graph idle | −0.32 |
    | sampling / commit | −0.26 |

    The AttnRes and AR rows together come to +1.2 ms.

### 3.1 The B ≡ 3 (mod 4) graphs [M kernels, R mechanism, I which sizes]

`overlap_by_b.py`: wait from the end of the latent-down kernel to the start of the routed-experts kernel, and the
down → latent-tail span, median a layer.

| B | 8 | 9 | 10 | **11** | 12 | 13 | 14 | **15** | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| experts start after down (µs) | 6.7 | 6.8 | 6.8 | **26.2 / 26.4** | 6.6 | 6.6 | 6.7 | **27.4** | 6.6 | 6.7 | 6.7 |
| down → tail end (µs) | 133 | 140 | 149 | **177 / 169** | 163 | 171 | 173 | **202** | 188 | 196 | 197 |
| ATOM step (ms) | 27.6 | 28.8 | 29.7 | **33.2 / 32.6** | 31.6 | 33.4 | 33.8 | **37.3** | 35.5 | 36.1 | 36.8 |

- At B = 11 and 15 every side-stream branch in the graph runs after the main branch, in submission order.
  - MoE: the shared experts first (8 + 4 + 4 µs, no longer stretched), then the routed experts.
  - DSA: the prologue on the alt stream (g_proj quant + GEMM, q_b, W_UK, RoPE/KV write) waits for the whole indexer
    exchange.
  - Sequences: `seq_atom_b11.md` against `seq_atom_b12.md`.
- vLLM shows no such size: its wait is 7.1-7.4 µs at every B from 10 to 16.
- The same B=11 slowdown appears in a second server launch (R11 1P1D, B=11 32.57 vs 31.50 at B=12), so it is
  deterministic, not a one-off.
- Mechanism, from ROCm/ATOM #2604 (open, 12-02) [R]:
  - "HIP gives each instantiated graph its own parallel stream and binds it to the least-used of `GPU_MAX_HW_QUEUES`
    hardware queues, so the binding rotates from graph to graph. When it lands on the launch stream's queue, the side
    branch runs behind the main branch: one graph in two at 2 queues, one in four at the default of 4."
  - Our decode leaves `GPU_MAX_HW_QUEUES` at its default (4), and captures sizes 24 → 1 (server log, `Capturing bs=24`
    first).
  - Graphs 11 and 15 are the 14th and 10th captured, one rotation apart. The same queue then takes B = 23, 19, 7, 3 [I].
- Cost: +2.0 to +2.6 ms a step against the neighbouring sizes.
  - Measured B ∈ {3, 7, 11, 15, 19, 23} share of the hour (Engine-line `Running`, 10 s samples): 24.8 % (decode0) and
    24.6 % (decode1).
  - About **+0.6 ms a step averaged**.
  - The standalone bench (B = 8/16/24) never measures such a size.

## 4. One KDA layer, one DSA layer and the draft pass, side by side [M]

B=12 (60 rows; both graphs overlap normally), median over steps, offset / duration µs, `‖` other stream. Full lists:
`notes/tp8dcp8/tracecmp/seq_{atom,vllm}_b{11,12,14}.md`.

### 4.1 KDA layer (#45 of 67)

| vLLM: 14 kernels, 274 µs | ATOM R11: 17 kernels, 263 µs |
|---|---|
| 0 / 13.2 `allreduce_attnres_rmsnorm…prefix_norm` (previous MoE's deferred AR + AttnRes + RMSNorm) | 0 / 10.4 lamport AR (previous MoE's final AR) + 10.4 / 12.1 `_attn_res_fused` |
| 13 / 22.0 in_proj `hgemm` bf16 | 22.5 / 18.6 in_proj FP8 `kernel_gemm_0` |
| 35 / 4.8 `_kda_fb_gemm` + 40 / 5.0 `_causal_conv1d_update` + 46 / 9.0 `kda_verify_rmsnorm` (**18.8**) | 41 / 23.8 `_replayssm_kda_fused` + 65 / 4.1 `_rmsnorm_gated_fp8` (**27.9**) |
| 54 / 9.4 o_proj `_gemm_a16_w16` | 69 / 5.1 o_proj FP8 |
| 64 / 13.0 `allreduce_attnres_rmsnorm` (o_proj AR + MLP AttnRes + norm, **one kernel**) | 74 / 10.3 lamport AR + 84 / 10.3 `_attn_res_fused` (**two**) |
| **attention half: 77 µs** | **attention half: 95 µs (+18)** |
| 77 / 13.5 router + 91 / 13.8 latent down + MXFP4 quant | 95 / 12.7 router + 107 / 13.8 latent down + 125 / 2.6 quant |
| 109 / 13.8 shared gate_up → 123 / 14.4 SiTU → 138 / **114.5** shared down (bf16, starved) ‖ 112 / 138.8 `moe_experts…` | 128 / **81.0** shared gate_up (FP8, starved) → 209 / 6.8 SiTU → 216 / 12.3 down ‖ 128 / 107.8 `moe_experts…` + 236 / 3.5 slot reduce |
| 258 / 16.2 `latent_tail…_slots` (slot sum folded in at ≤ 64 rows) | 246 / 17.4 `latent_tail` |
| **MoE half: 197 µs** | **MoE half: 168 µs (−29)** |

- Averaged over all 67 KDA layers at B=12 (layer cut), the attention half is +15 µs and the MoE half −12 µs.
  - AR + AttnRes boundaries: +17 µs.
  - KDA core: +9 µs.
  - FP8 in/o_proj: −8 µs.
  - ATOM's MoE half wins because its routed experts run 108-118 µs against 127-139 µs beside a shorter FP8 shared expert
    [M].

### 4.2 DSA layer (#12 of 24)

| vLLM: 29 kernels, 486 µs | ATOM R11: 33 kernels, 473 µs |
|---|---|
| 0 / 12.7 fused AR + AttnRes + norm | 0 / 10.4 lamport + 10.4 / 9.0 `_attn_res_fused` |
| 17 / 7.3 + 25 / 6.2 `wvSplitKrc` (q_a / kv_a), 46 / 10.9 wq_b, 57 / 5.5 `_norm_quantize_key`, 62 / 5.3 `_quantize_query_weights` ‖ s6: q_b 14.3, KV write 5.0, W_UK 6.9, quant 5.2, score all-gather 19.4 | 19 / 11.0 q_a `hgemm`, 31 / 4.2 `fused_qk_rmsnorm_group_quant`, 35 / 4.5 wq_b, 39 / 4.3 index-key write ‖ s29: quant 8.2, g_proj 17.1, q_b 12.5, W_UK 13.4, RoPE + KV 5.6 |
| 68 / **16.6 `pa_mqa_logits_fp4_rowgroup`** (FP4 index) | 48 / **43.6 `_gluon_deepgemm_fp8_paged_mqa_logits`** (FP8 index; 29 µs when not overlapped, B=11) |
| 85 / 38.7 `radix_topk_one_block` | 91 / 45.5 `topk_per_row_decode_split` (long-row overlay) |
| 124 / 107.7 `dcp8_topk_gather_merge` (this layer; 69 µs average) | 137 / 16.1 all-gather + 154 / 38.6 `select_kernel_0` + 192 / 3.5 pack |
| 237 / 8.1 `hgemm` ‖ 239 / **22.9 FlyDSL `sparse_mla_fp8ds`** | 200 / 2.4 patch + 202 / **32.5 `mla_a8w8…lse_ps`** + 235 / 4.0 `kn_mla_reduce` |
| 269 / 18.1 `dcp8_lse_combine_vup_mla…gate` | 239 / 32.9 same kernel (rank skew; 13.4 standalone) |
| 287 / 8.8 o_proj, then 296-486 the MoE as in 4.1 (190 µs) | 271 / 4.2 quant + 275 / 5.3 o_proj, then 280-473 AR + AttnRes + MoE (193 µs) |

- Averaged over the 24 DSA layers at B=12, ATOM's attention half is +38 µs.
  - FP8 vs FP4 logits: +12 µs alone, +25 µs overlapped.
  - MLA: +10 µs.
  - Boundaries: +7 µs.
  - Combine: +3 µs.
  - q_a / norm / wq_b: −11 µs.
  - Merge path: ~0.
- vLLM's merge spikes per layer: p10 / p50 / p90 = 34 / 54 / 95 µs.

### 4.3 Draft pass and between-step work (`after verify` sections of the same files)

| | vLLM (1,423 µs after the verify forward) | ATOM R11 (1,754 µs) |
|---|---|---|
| target LM head + vocab exchange | 48.6 `bf16_gemm_n20480` + 59.7 / 5.4 `all_to_all` | 67.5 `mono_lm_head_s60_n20480` |
| rejection / sampling / state | `_rejection` 9, `_resample` 17, …; **KDA state commit 3 × ~108 µs + conv compaction** | ~70 eager torch elementwise kernels (~4 µs each, `_verify_ids`, `_stage_anchors`, …); ReplaySSM commit 3.5 µs |
| draft context write | `bf16_linear_n896` 18 + `bf16_reduce_gather_norm` 33 + W 16 + one `norm_rope_insert…l5` | Cijk 19 + 9 + all-gather 8 + norm 4.5 + Cijk 17 + `_ctx_kv_norm_rope_cache` 4.8 |
| 5 draft layers | ~87 µs each: qkv 7.5, `norm_rope_insert` 4.3, **FlyDSL `swa_gqa` 9.3 + combine 4.6**, o 5.1, AR 13, `bf16_mlp_gemm` 14.6 + 9.1, AR 13 | ~101 µs each: AR 10, norm 4.6, qkv 7, `_block_qkv_norm_rope_cache` 4.5, **`kernel_unified_attention_2d` 30**, o 5.3, AR 9.6, norm 4.6, gate_up 14, act 4.4, down 7.8 |
| draft LM head + Markov | 47 + all_to_all 50 + `markov_gumbel_chain…k4` 117 | `gemm_band_stream` 47 + all-gather 43 + 4 × (`_markov_stage1` 26 + argmax 4.4) |
| next-step prep | (at the start of vLLM's step: 0.3 ms) | `kn_get_mla_metadata_v1_2` **105 µs** + 19 µs, with **~0.45 ms of host-paced gaps** before the next replay |

## 5. Ranked: what is left of the ~3 ms, and where it already exists

Upstream searched 2026-12-11 (GitHub search API, unauthenticated, paced 7 s; raw results in
`notes/tp8dcp8/tracecmp/up/search_out.txt`, `prs.txt`). The core API ran out of quota mid-way, so #2604's text comes from
the search payload.

| # | item | ms a step | evidence | vLLM / amd_kernels | aiter / ATOM / HIP upstream | effort |
|---|---|---|---|---|---|---|
| 1 | **Fuse TP AR + AttnRes + RMSNorm at both layer boundaries; defer the MoE's final AR into the next layer's input kernel** | **−1.2 to −1.4** (3.9 → ~2.5 ms of boundary ops; +17 µs a KDA layer, +7 a DSA layer) | [M] §3, §4 | vLLM runs it (`allreduce_attnres_rmsnorm_h7168_ranks8`, amd-kernels `norm/`) [R] | aiter **#7157 open** (FlyDSL AR + AttnRes, fused only ≤ 8 tokens on gfx950); ATOM #4413 merged to `k3-455-dev` only; ATOM #3638 open (Kimi column tail). **Our `src/atom-k31-tp8-decode-r5-kda`** has `ATOM_K3_AKR_ATTNRES_AR` (ffbaf79e1) + `ATOM_K3_AKR_ATTNRES_INPUT` (175fe3ec8): written, not measured here | **S**: A/B + GSM8K of r5-kda |
| 2 | **Graph side branches serialized in 1 graph in 4 (B ≡ 3 mod 4)** | **−0.6 averaged** (−2.0 to −2.6 on those steps, ~25 % of steps) | [M] §3.1, two server launches; [R] #2604 | not affected (ROCm 10 HIP; wait constant at every B) | **ATOM #2604 open**: `ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1` runs the runner on a High-priority stream, so a graph's Normal-priority parallel stream can never share the launch queue (+2.4 % TPS on K3 C32). ATOM #3748 merged (`ATOM_GRAPH_SIDE_STREAMS=0`: drops every branch, would cost the overlap on all sizes; no). HIP: ROCm/rocm-systems #17585 open ("prefer idle pipes when reacquiring hardware queues") | **S**: port #2604 (one module + a runner call, after weight load; TBO off here). Check: every size 1-24 shows the ~6.6 µs experts wait in a profile |
| 3 | **FP4 DSA index cache + FP4 row-group logits** | **−0.3 to −0.6** (29 µs alone / 42-44 µs overlapped vs 16.5 µs, × 24) | [M] §4.2 | vLLM runs `pa_mqa_logits_fp4_rowgroup` on an MXFP4 index | ATOM #3042 merged (OPUS FP4 index; needs `--block-size 64`; the Mooncake P/D path cannot carry the e8m0 plane); aiter **#8177 merged 12-11** (FP4 row-group logits accept physical page strides), #9104 merged; vLLM #68141 (enables MXFP4 for K3.1) open | **L**: prefill and decode KV format, connector region map (DSA drafter note) |
| 4 | **KDA verify core** (f_b + conv + verify-RMSNorm, states read-only) | **−0.3 net** (−0.64 in the layer; vLLM then pays 0.32 ms of `_commit_kda_state`, ATOM's ReplaySSM commit is 3.5 µs, keep it) | [M] §4.1, §4.3 | amd-kernels `attention/kda_verify_rmsnorm_h12_d128` | ATOM #4365 open (fused KDA two waves, 36-42 requests: not our regime); aiter #7529 closed; r5-kda `ATOM_KIMI_KDA_ONORM_FUSION` (61adce37e: gated norm + o_proj quant into the fused kernel, ~4 of the 9.6 µs) | **M** |
| 5 | **Host-paced next-step prep between steps** | **−0.4** (0.53 vs 0.09 ms; the same standalone, 0.45, so not P/D) | [M] §3, §4.3; cause [I] (gaps between eager prep launches; `kn_get_mla_metadata` 105 µs) | vLLM's async scheduler issues prep early | ATOM #4403 open (K3.1 window ring per-step draft prep in a few launches) | **M** |
| 6 | **Sparse MLA decode** (FlyDSL DCP8 kernel instead of patch + `mla_a8w8` + reduce) | **−0.25 to −0.4** (40 vs 23 µs + ~8 µs, × 24) | [M] §4.2 | amd-kernels `attention/fp8_sparse_mla_decode_dcp8_h96_kv512_top2048` [R] | nothing in ATOM or aiter (search "sparse mla": prefill only) | **M** |
| 7 | Decode DCP top-k: one-block kernel when no row is long; split only for long rows | −0.2 to −0.3 (39-45 vs 26 µs, × 24) | [M]; long-row note | vLLM `radix_topk_one_block` (no long rows in its window) | aiter #6329 merged (in our overlay); a max-row-length gate is ours to write | S-M |
| 8 | DSpark SWA draft attention (FlyDSL `swa_gqa` 9 + 5 µs vs Triton 30 µs, × 5) | −0.08 | [M] §4.3 | vLLM `flydsl_swa_gqa_attn.py` | aiter #6764 open (stale) | S-M |
| – | **keep** (ATOM ahead): FP8 shared experts and lighter MoE contention −1.0; FP8 dense GEMMs −0.6; in-graph idle −0.3; ReplaySSM commit / sampling −0.26 | | [M] §3 | | | |

- Expected:
  - Items 1 + 2 take ATOM's average step down ~1.8-2.0 ms, to ~29 ms at B≈11 unprofiled, against vLLM's 28.0-28.3.
  - Items 3-6 are worth another ~1.3-1.7 ms, which would put ATOM below vLLM at matched B [I].
- Not worth chasing as P/D items: KV landing (none on the GPU), the connector, and the host scheduler (§6).

## 6. ATOM: P/D against standalone at the same B and the same graph [M]

B=16 (the only size both have; same tree, same flags, both graph 16, which overlaps normally):

| ms a step | standalone | P/D C=64 | Δ | per kernel (median a launch) |
|---|---:|---:|---:|---|
| MoE block | 16.72 | 17.81 | **+1.09** | `moe_experts` 126 → 137 µs (+8 %): real routing touches more distinct experts; the shared GEMM beside it stretches with it |
| DSA/MLA attention | 3.78 | 4.29 | **+0.51** | FP8 logits 30.6 → 49 µs (longer P/D contexts); top-k 33.5 → 43.6; fused combine 13.4 → 22.9 µs (it spins until the slowest DCP rank arrives: per-rank work is uneven at real contexts); `mla_a8w8` 45 → 29 µs |
| DCP gathers | 0.39 | 0.51 | +0.12 | |
| TP AR | 2.79 (0.56 rank wait) | 2.18 | −0.6 | profiler rank wait in the standalone window |
| drafter + sampling | 1.74 | 1.44 | −0.3 | |
| idle in / between | 1.17 / 0.45 | 1.16 / 0.53 | +0.08 | |
| **compute step** | **33.99** | **35.46** | **+1.47** | |

- What grows under P/D:
  - expert-weight traffic from real routing (~+1.1);
  - longer real contexts in the indexer (~+0.5);
  - DCP rank skew absorbed in the fused combine (~+0.25, inside the +0.5).
- What does not grow:
  - **Host gaps:** idle between steps is 0.53 against 0.45 ms. The host is never on the critical path: `prepare_model`
    blocks 22.0 ms of each step waiting on the GPU (22.7 ms standalone).
  - **KV landing:** no Mooncake, KV-landing or state-restore kernels on any stream. Memcpys add 0.025 ms a step (DtoD
    11.5 ms + HtoD 3.2 ms over 586 steps).
  - **Idle between iterations:** unchanged.
  - **Long-context rows:** none in this window (the indexer is flat at 2.5-3.1 ms a step; the long-row top-k overlay is
    on).
- The brief's "~29.5 ms standalone at B≈11" is interpolated from bench points B = 8 / 16 / 24, which are all good graph
  sizes. Under P/D, ~25 % of steps fall on the serialized sizes (§3.1). That adds ~0.6 ms a step averaged on top of the
  +1.0-1.5 ms of real-workload cost above.

## 7. Unverified

- **Which sizes serialize:** only B=11 and B=15 are measured (two server launches for B=11). B = 3, 7, 19, 23 are inferred
  from the capture order and #2604's rotation. decode1 was not traced.
- **The #2604 fix** has not run on our stack, and the r5-kda fusions (item 1, part of item 4) are not in either trace.
  Their savings here are trace arithmetic.
- **vLLM normal steps are few** (3-8 per B at B = 10-15). Its B=11 point (28.78 ms) sits low against its B=10 and B=12
  neighbours. Rank 0 only; the earlier compare found rank 5 within ±0.05 ms a block.
- **The ~0.5-1 ms between the trace gap (~2.0 ms averaged) and the server gap (2.9 ms)** is put down to a larger profiler
  inflation on vLLM [I]. Not measured.
- **The 1.2 % of P/D MoE layers** where ATOM's latent tail appears to start before the routed branch ends (§2): probably a
  clock offset between queues. A GSM8K run on a P/D decode would rule out a race.
- **The trace-layer-compare and rocm10-graph-relabel skills were read but not executed.** Both `json.load` whole traces,
  which is not allowed on the login node, and the runners were reserved for the 4-node benchmark. Their checks and
  outputs (one KDA / MLA / draft layer side by side) are reproduced by the stdlib tools above.

## 8. Repro

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
A=runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h/analysis S=runs/20261211T1010Z_dsa-srv-r11final/analysis
V=runs/20261211T0214Z_k31-vllm-c64-repro/analysis T=notes/tp8dcp8/tracecmp P=notes/tp8dcp8/pdgap
nice python3 -I $P/extract.py runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h/decode0/torch_prof/rank_0/*.gz $A/r11_rank0.pkl
nice python3 -I $P/extract.py runs/20261211T1027Z_k31-tp8dcp8-1p1d-c32-r11-1h/decode0/torch_prof/rank_0/*.gz $A/r11c32_rank0.pkl
python3 -I $T/relabel_check.py $V/vd_rank0.pkl vllm; python3 -I $T/relabel_check.py $A/r11_rank0.pkl atom
python3 -I $T/dep_check.py $V/vd_rank0.pkl 'bf16_latent_down=>moe_experts' 'moe_experts=>latent_tail' 'dcp8_topk_gather_merge=>sparse_mla'
python3 -I $T/launch_dump.py $V/vd_rank0.pkl 100 'pa_mqa_logits' 60          # file order != capture order
for p in "$A/r11_rank0 atom" "$A/r11c32_rank0 atom" "$S/b16_rank0 atom" "$V/vd_rank0 vllm"; do set -- $p
  python3 -I $T/step_split.py $1.pkl $2 $1_ss.json; done
python3 -I $T/cmp_split.py V12=$V/vd_rank0_ss.json@12:normal A12=$A/r11_rank0_ss.json@12:normal SA16=$S/b16_rank0_ss.json@16
python3 -I $T/rows_csv.py $A/decode_steps_r11_vs_vllm.csv atom_r11_c64=$A/r11_rank0_ss.json vllm_c64=$V/vd_rank0_ss.json
python3 -I $T/overlap_by_b.py $A/r11_rank0.pkl atom; python3 -I $T/join_check.py $A/r11_rank0.pkl
python3 -I $T/layer_seq.py $A/r11_rank0.pkl atom 12 $T/seq_atom_b12.md; python3 -I $T/layer_seq.py $V/vd_rank0.pkl vllm 12 $T/seq_vllm_b12.md
python3 -I notes/tp8dcp8/pdgap/step_diff.py $S/b16_rank0.pkl $S/b16_rank0_steps.json 16 $A/r11_rank0.pkl $A/r11_rank0_steps.json 16 .
```

## 9. Update 2026-12-12: D1b (r5-kda decode, fused AR + AttnRes + RMSNorm at both sites) [M]

Full write-up: `notes/D1_GAP_ANALYSIS_2026-12-12.md` §2.4. D1b traces: decode0 +15 / +45, decode1 +20
(`runs/20261212T0121Z_k31-tp8dcp8-c64-d1bdiag-1h/analysis/d{0,1}_t*_ss.json`; step_split with stream 3).

- **Item 1 above is done and measured.**
  - Boundary ops at B=12 went 4.08 → 3.28 ms (fused kernel 2.38 + leftover AR 0.22 + norm 0.68).
  - Compute step: B=12 31.60 → 31.05 ms; B=14 33.79 → 31.86 ms.
  - Against vLLM's traces: B=10 28.34 vs 28.22, B=12 31.05 vs 30.37, B=14 31.86 vs 32.48.
- **Item 2 is still open.** D1b is +1.5 / +1.5 / +3.1 ms at B = 7 / 11 / 15 against their neighbours.
- **Unprofiled (Engine lines, same B)**, D1b vs vLLM:

  | B | 10 | 12 | 14 | 16 |
  |---|---:|---:|---:|---:|
  | D1b | 27.8 | 30.2 | 34.0 | 35.9 |
  | vLLM | 25.9 | 29.1 | 30.3 | 32.7 |

  vLLM's profiler inflates its traced steps by ~1.3-2.3 ms (ATOM's by ~0.5-1), so the real matched-B gap is ≈ +2 ms.
- **Client side:** steady ITL 9.63 ms (D1b) vs 9.96 (R11) vs 8.71 (vLLM), at the same acceptance (3.36).
- **Idle:** between steps 2.2-3.2 % of wall, inside verify 4.2-5.1 %.
  - The host gap from postprocess to the next forward is a 0.85-0.88 ms median.
  - The decode never waits for work: `Running: 0` in ≤ 0.3 % of Engine samples, no step over 60 ms.
