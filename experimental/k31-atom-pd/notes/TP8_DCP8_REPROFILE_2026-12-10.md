# Kimi-K3.1 TP8/DCP8 on ATOM: re-profile after the overnight fixes (2026-12-10, afternoon)

Goal: re-take the morning profile (`notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md`, runs `20261210T0355Z` / `0420Z`)
on the stacked trees and check in the traces that each change does what its note claims.

Tags: [M] measured here, [R] read in code or logs, [I] inferred. Rank 0 unless noted. Nodes: 165 (runner s0) prefill,
186 (runner s1) decode. Image `nightly1204` (aiter b1bf2baa) for all runs.

## 0. Runs, traces, tools

| run dir (`runs/…`) | what |
|---|---|
| `20261210T1626Z_k31-tp8-reprofile-prefill-r4` | solo TP8/DCP8 prefill, tree `src/atom-k31-tp8-prefill-r4` @f485b802c, aiter overlay `src/aiter-qr-rs-ag` (39f2e1a69), override `nightly-tp8dcp8-1p2d-c64-r4.yaml` prefill env (fly INT8 row tail, `FLY_AG_CA`, `LOCAL_FRONT`, `LOCAL_ATTN_RES`, `ATOM_STEP_PROFILE`, the 3 P/D flags, inert without a decode), TP8 prefill GEMM tables; same solo-graphs recipe as `0420Z` (`notes/tp8dcp8/validate/solo_prefill.sh` via `d5_rowtail_comm.sh`). Phases: warm, profile (136K prompt, then a second fresh 147K capture), long (524,288-token prompt, profiler window at 17-22 s). No GSM8K (r3 passed 0.990 on the same row-tail flags; r4 adds only P/D-path code). `analysis/` = r4, `analysis_orig/` = the `0420Z` traces re-run through the same scripts, `analysis_r3/` = the r3 136K trace of `20261210T1417Z_k31-tp8-prefill-r3-r3`. |
| `20261210T1651Z_k31-tp8-reprofile-decode-r2b` | solo TP8/DCP8 decode, tree `src/atom-k31-tp8-decode-r2b` @509f876c2, Mooncake consumer built (no transfers), mono ON (`ATOM_K3_MONO_DCP_PD_DECODE=1`), override `nightly-tp8dcp8-1p2d-c64-r2-d3bench-prof.yaml` (= d3bench + `ATOM_TORCH_PROFILER_DIR`), launcher `notes/tp8dcp8/reprofile/decode_prof.sh` (as `d3_mono_solo_decode.sh`). `prefill_profile_bench.py decode` at B = 4, 8, 12, 16, 100K-token contexts, 3,000 output tokens, 2 s profiler window. Traces `decode0/torch_prof/rank_*/`, one file per B in B order. No GSM8K (r2b passed 0.995 in D3). |
| `20261210T1712Z_k31-pdfinish-r4-1h` | 2-node P/D (1P on 165, 1D on 186), `driver/pdfinish/run_ab.sh r4` (new arm: r4 tree + `overrides/nightly-tp8dcp8-1p1d-pdfinish-r4.yaml` = the nosync-defer arm + the r3 row-tail flags, i.e. the R4 prefill env), step profiler, phases warm/short/mid/long. Section 3. |

**Download:** `runs/20261210T1626Z_k31-tp8-reprofile-prefill-r4/trace_prefill_136k_rank0.json.gz` (17 × 8K steps, done = 0…131K),
`…/trace_prefill_512k_window_rank0.json.gz` (5 s window at ~400K context),
`runs/20261210T1651Z_k31-tp8-reprofile-decode-r2b/trace_decode_b8_rank0.json.gz` (mono ON, 85 steps at B=8) and
`…/trace_decode_b16_rank0.json.gz` (mono declines, production path). Step-profiler P/D results: `runs/20261210T1712Z_k31-pdfinish-r4-1h/bench/analysis.json`.

Tools (stdlib, `notes/tp8dcp8/reprofile/`):
- `reprof_breakdown.py` — `driver/ppbench/trace_breakdown.py` with the row-tail collective regex of `rowtail_breakdown.py`,
  mono K1/K2 categories, and the collectives re-split into "row-tail RS/AG + TP all-reduce" vs "DCP gathers". The re-split
  matters: with `FLY_AG_CA` the row-tail all-gathers are `allgather_vec<bf16>`, which the stock script files under
  "all-gather (DCP)". DCP = `nccl:_all_gather_base`, `allgather_vec<half>` and `allgather_lastdim`. Also adds the
  GPU-side step period and the GPU gap between steps.
- `reprof_table.py` — the per-category table in the profile note's row order.
- `step_kernels.py` — the kernels of one step; `between_steps.py` — the GPU work between decode steps (drafter, sampling, LM head).
- `decode_prof.sh` — the decode capture.

Check of the method: the original traces re-run through `reprof_breakdown.py` reproduce the profile note's table to
±0.1 ms (e.g. graphs short 138.7 / 53.3 / 47.3 / 46.6 / 27.1 / 26.1 ms, span 396.2; decode B=16 span 34.24).

## 1. Prefill (8K chunk, one request)

### 1.1 Per category, r4 against the original (`0420Z` solo-graphs, NCCL row tail)

[M] Short = steps 0-1 (done 0-16K); ~115K = steps 12-15 (done 98-131K); ~400K = the 524K prompt's profiler window (original:
its 2 steady steps; r4: its one clean step, see 1.3).

| ms per 8K step | orig short | **r4 short** | orig ~115K | **r4 ~115K** | orig ~400K | **r4 ~400K** |
|---|---|---|---|---|---|---|
| Collectives: row-tail RS/AG + TP all-reduce | 138.7 | **102.0** | 137.7 | **101.6** | 139.5 | **101.5** |
| MoE fp4 GEMM (stage 1 + 2) | 53.3 | 53.1 | 52.5 | 52.1 | 45.0 | 45.9 |
| Dense GEMM fp8 | 47.3 | 47.2 | 47.3 | 46.9 | 46.6 | 46.6 |
| Dense GEMM bf16 (router, latent down/up, f_b, qkv_a, DSpark kv) | 46.6 | **19.7** | 46.6 | **19.6** | 46.0 | **19.6** |
| MLA | 27.1 | 27.2 | 28.9 | 28.7 | 28.0 | 28.2 |
| AttnRes fused | 26.1 | **9.4** | 26.1 | **9.4** | 25.8 | **9.3** |
| Norm / quant / elementwise / misc | 16.3 | 18.6 | 17.0 | 19.2 | 18.7 | 21.1 |
| MoE routing / sort / quant / reduction | 15.9 | 16.0 | 16.0 | 15.9 | 16.1 | 16.1 |
| KDA | 12.9 | 13.5 | 12.9 | 13.4 | 12.9 | 13.3 |
| DSA indexer | 2.4 | 2.6 | 18.9 | 19.1 | 66.2 | 69.2 |
| DCP collectives (indexer gathers) | 7.7 | 7.4 | 12.6 | 12.0 | 25.4 | 25.1 |
| **GPU span** | **396.2** | **317.6 (−19.8%)** | **418.6** | **339.1 (−19.0%)** | **472.7** | **396.9 (−16.0%)** |
| GPU idle inside the step | 2.0 | 1.1 | 2.3 | 1.1 | 3.0 | 1.1 |
| GPU period (first kernel to next step's) | 399.8 | 320.5 | 422.4 | 342.2 | 473.2 | 399.9 |
| CPU time of `run_model` | 232 | 249 | 231 | 244 | 235 | 248 |
| kernels per step | 4,477 | 5,301 | 4,477 | 5,301 | 4,502 | 5,350 |

- Rank 4 agrees within 2 ms on every row (collectives 104.1 / 103.4, span 317.6 / 339.2).
- A second r4 capture (fresh 147K prompt) gives 317.5 / 339.6 ms. The r3 trace (`…T1417Z_…-r3-r3`) gives 318.5 / 340.1 ms,
  so r3 and r4 are the same on prefill compute, as expected. Mean over all 15 steady 8K steps of the 136K prompt: 330.1 ms.
- End to end, the 136K prompt took 5.99 s against 7.43 s (−19%) and the 524K prompt 28.9 s against 35.2 s (−18%).
- The CPU-side period is no longer meaningful for r4. The host now runs ahead of the GPU (255 ms CPU period against
  320 ms of GPU). Use the GPU columns.

### 1.2 Expected deltas: confirmed?

| change (flag) | expected | measured in the trace | verdict |
|---|---|---|---|
| MoE row-tail reduce-scatters in fly INT8 (`ATOM_K3_ROW_TAIL_COMM=fly`, `…_FLY_LEVEL=int8`) + exact gathers on ca IPC (`FLY_AG_CA`) | all collectives ~144 → ~110 ms | all collectives (row tail + DCP) 146.3 → **109.4 ms** short, 150.3 → 113.6 at ~115K. NCCL kernels per step 532 → 72 (the 72 left are the DCP indexer gathers). Row tail now: `quick_rs_ag_0` 276 calls (3 per MoE layer) 41.8 ms, 171 µs each; `allgather_vec<bf16>` 425 calls 59.0 ms, 139 µs each | **confirmed** |
| router gate + latent down on own rows (`LOCAL_FRONT`) | bf16 46.7 → ~20 ms | **19.6-19.7 ms**. `hgemm_bf16_t256x256x64` (92 × 282 µs = 25.9 ms) and `Cijk_…MT224x256x64` (9.4 ms) are gone. Added: `hgemm_bf16_t128x128x64` 92 × 64 µs = 5.9 ms and a second `Cijk_…MT224x128x64` per layer (+1.9 ms) on the local 1,024 rows | **confirmed** |
| next layer's AttnRes mix on own rows (`LOCAL_ATTN_RES`) | 25.6 → ~9 ms | **9.3-9.4 ms**. Same 186 calls a step; 140 → 35.8 µs each | **confirmed** |
| total 8K step | ~407 → ~333 ms | 396.2 → 317.6 (short), 418.6 → 339.1 (~115K), 472.7 → 396.9 (~400K). The 407 → 333 of the A/Bs was a mean over steps 2+ of the 136K prompt (done 16-131K). The same mean here is 330.1 ms | **confirmed** (−19 to −20% at ≤115K, −16% at 400K) |
| P/D flags (`ATOM_PD_PRODUCER_DEFER_OUTPUT`, `ATOM_REPLAYSSM_HOST_PREFILL_PARK`, `ATOM_KDA_HOST_CU_SEQLENS`) | inert without a decode | no change in the solo trace (GPU idle in the step 1.1 ms) | section 3 |
| TP8 prefill GEMM tables | ≤0.5% | `flydsl_bpreshuffle_8w_256x256x128_…_2x8_k1536` (indexer `wq_b` key 8192) runs: 24 × 53 µs | in use |

Cost side [M]: norm/quant/misc +2.3 ms per step. It is made of many small kernels added by the local-row paths, none over
0.4 ms; the kernel count goes from 4,477 to 5,301 per step. KDA is +0.5 ms. CPU time per step is +15 ms, still far below
the GPU time.

### 1.3 Long context (~400K): first-use stalls and rank skew are still there

[M] The 524K prompt's window caught 6 steps on rank 0: 3,037 / 667 / **397** / 461 / 436 / 551 ms.
- Step 0 has 2.6 s of GPU idle. This is the first-use JIT stall at the ~400K bucket, as in the original (3.0 s).
- In steps 1 and 3-5 the extra time is all in the DCP gathers: 64-297 ms instead of 25 ms. Rank 4's trace shows why. Its host
  stalls on other steps (CPU 707 / 732 ms in steps 1 / 4), probably first-use JIT at each new context size, and every other
  rank waits for it in the next DCP gather.
- The original window landed on steadier steps (469 / 477 ms), so its 400K column is the cleaner of the two.
- Fix as before: pre-warm the prefill with one ≥600K prompt. The 24K-bucket stall is also still there: step 2 of the 136K
  prompt takes 682 ms against 320 ms.

### 1.4 What is left on the table (r4, ms per 8K step at ~115K, 339 ms)

| item | ms now | lever | size [I unless noted] |
|---|---|---|---|
| Row-tail gathers, exact bf16 `allgather_vec` (4.6 per MoE layer) | 59.0 | quantize the gathers as well, as the RS already is (INT8 AG); or skip the residual gather by keeping the residual row-sharded across the layer seam | INT8 AG ~−20 to −25 ms if it scales like the RS did (D1 microbench: fly int8 1.33x over NCCL) |
| Row-tail reduce-scatters, fly INT8 | 41.8 | INT4 (`flyint4_ovl` arm: 361.6 against 377.4 ms, GSM8K 0.9825) | ~−15 ms; needs the full lm-eval gate |
| MoE fp4 GEMM + routing/reduction | 52 + 16 (`moe_reduction` 92 × 108 µs = 10 ms) | per-token cost equals PP8 (profile note finding 6) | small; fusing `moe_reduction` into gemm2 ~−5 ms |
| Dense fp8 | 47 | compute-bound, tuned | – |
| MLA + DSA indexer + DCP gathers | 28.7 + 19.1 + 12.0 (400K: 28 + 69 + 25) | dense HIP indexer logits + sampled top-k from the PP8 branch (DSA note) | −3% at 128K, −10% at 400K |
| bf16 left | 19.6 | `Cijk_…MT224x128x64` 184 × 37 µs (6.7 ms), `hgemm…128x128` 92 × 64 µs (5.9 ms), fused_qkv_a `MT144x256` 24 × 228 µs (5.5 ms) | fp8 for the latent GEMMs ~−8 ms, with an accuracy gate |
| AttnRes (local) | 9.4 | – | – |
| Norm / quant / misc | 19.2 | the per-token quant (116 × 29 µs = 3.4 ms), zero fills (184 × 16.6 µs = 3.1 ms) | ~−5 ms |
| First-use JIT at 24K and ~400K | 0.36 s and ~3 s once per server | pre-warm in the gate | TTFT spikes only |

## 2. Decode (TP8/DCP8, FULL graphs 1..16, DSpark 4 drafts, real AL, 100K contexts)

### 2.1 Per category, mono ON (r2b) against the original (mono off, `0420Z`)

[M] Rank 0, steady steps (`ATOM::run_model` = one graph replay of the 5-token verify step). "Between steps" is the GPU work
outside `run_model`: DSpark propose, sampling, mono LM head. It is busy at 96% (`between_steps.py`), so the GPU period is
the real per-step cost.

| ms per step | orig B=4 | **mono B=4** | orig B=8 | **mono B=8** | **mono B=12** | orig B=16 | r2b B=16 (mono declines: 80 rows) |
|---|---|---|---|---|---|---|---|
| **Mono K2** (o_proj + in-kernel TP AR + latent MoE + shared experts), 93 a step | – | **10.52** | – | **13.90** | **17.39** | – | – |
| **Mono K1** (AttnRes + norm + in_proj + conv + KDA + gated norm), 69 a step | – | **2.33** | – | **2.88** | **3.13** | – | – |
| TP all-reduce | 2.86 | 0.04 | 3.21 | 0.04 | 0.04 | 3.43 | 3.56 |
| MoE fp4 GEMM | 4.97 | 0 | 6.79 | 0 | 0 | 9.16 | 9.26 |
| Dense fp8 (left: MLA `q_b`, indexer `wq_b`, MLA-layer projections) | 3.71 | 0.86 | 4.60 | 1.01 | 1.15 | 5.83 | 5.83 |
| Dense bf16 | 3.20 | 0.22 | 3.69 | 0.24 | 0.26 | 5.65 | 5.37 |
| MLA | 1.36 | 1.07 | 1.64 | 1.21 | 1.30 | 2.18 | **1.51** |
| AttnRes fused | 1.73 | 0.23 | 1.73 | 0.23 | 0.23 | 1.76 | 1.75 |
| Norm / quant / misc | 2.65 | 1.33 | 2.57 | 1.34 | 1.36 | 2.28 | 2.11 |
| MoE routing / sort / quant | 1.57 | 0 | 1.67 | 0 | 0 | 3.10 | 3.12 |
| KDA | 1.60 | 0.03 | 1.63 | 0.03 | 0.03 | 1.75 | 1.98 |
| DSA indexer | 0.84 | 0.82 | 1.00 | 0.98 | 1.03 | 1.18 | 1.19 |
| DCP collectives | 0.24 | 0.23 | 0.32 | 0.31 | 0.38 | 0.48 | 0.46 |
| GPU idle inside the replay | 1.45 | 0.00 | 1.44 | 0.00 | 0.00 | 1.45 | 1.50 |
| **GPU span of `run_model`** | 22.38 | **17.69** | 26.25 | **22.16** | **26.30** | 34.24 | 33.46 |
| between steps (drafter, sampling, LM head) | 1.62 | 1.62 | 1.68 | 1.67 | 1.77 | 1.84 | 1.87 |
| **GPU period per step** | **24.01** | **19.30** | **27.92** | **23.84** | **28.06** | **36.08** | **35.33** |
| client step (1000·B / stream chunks/s, before the profiler window) | 22.8 | **18.75** | 27.0 | **22.98** | **27.59** | 34.9 | **34.31** |
| kernels per step | 2,568 | **691** | 2,568 | **691** | **691** | 2,752 | 2,545 |
| **vLLM** (gap analysis) | 19.5 | | 23.0 | | | 32.9 | |

- The client step matches D3's mono run (18.81 / 23.12 / 27.27 ms at B = 4 / 8 / 12). The trace period is 0.5-0.9 ms
  longer because the profiler adds overhead.
- The decode GEMM tables are not mounted in this launcher (`dp_solo_launch.sh` has no hook), as in D3. The original profile
  did not have them either.

### 2.2 Confirmed?

- **K1/K2 replace the per-layer chains: confirmed** [M].
  - Kernels per step drop from 2,568 to 691.
  - 93 `atom::k3_mono_k2_*` and 69 `atom::k3_mono_kda_pre_*` launches run per step.
  - Gone from the step: the MoE fp4 GEMMs, routing/sort, both lamport all-reduces (0.04 ms left), the KDA conv/recurrence/gated
    norm, and the AttnRes, bf16 and fp8 GEMMs of the KDA and MoE layers.
  - What stays on production is the 24 MLA layers' attention: MLA, the indexer (mono indexer is off because `wq_b` is fp8
    per-token), their `q_b`/`wq_b` fp8 GEMMs, and 26 AttnRes calls.
  - The in-graph idle (1.45 ms) is gone. Part of it is now spin time inside K2's persistent grid, so treat the `busy`
    column under mono as an upper bound.
  - Log: `mono_grep.txt` shows "mono decode on" on all 8 ranks; declines only for prefill and for 65-80 rows.
- **Net per step** [M]: −4.7 ms at B=4, −4.1 ms at B=8 (GPU period). What K1 + K2 replaced cost 17.6 ms at B=4 in the
  original (span 22.38 minus the 4.8 ms still on production). K1 + K2 take 12.9 ms.
- **B=16: mono declines** (80 rows > `MAX_ROWS` 64), as expected. That step is the production path: 35.3 ms against 36.1.
  The −0.7 ms in MLA (2.18 → 1.51) is the r2 ports (#3622 reuses the DCP sparse decode plan across layers).

### 2.3 Where the remaining ms go against vLLM

| B | ATOM r2b (GPU period / client) | vLLM | gap | where |
|---|---|---|---|---|
| 4 | 19.3 / 18.75 | 19.5 | **−0.2 to −0.75 (parity / ahead)** | K2 10.5 = 55% of the step |
| 8 | 23.8 / 23.0 | 23.0 | **0 to +0.8** | K2 13.9 (58%), K1 2.9, MLA-layer production 4.7 (MLA 1.2, indexer 1.0, fp8 1.0, norm 1.3, DCP 0.3), between steps 1.7 |
| 16 | 35.3 / 34.3 | 32.9 | **+1.4 to +2.4** | mono declines; production chain: MoE fp4 9.3, fp8 5.8, bf16 5.4, AR 3.6, routing 3.1, in-graph idle 1.5 |

Levers, largest first:
1. **Lift mono's 64-row cap to 80 (B=16 × 5 tokens)** [I]. Mono adds ~4.1 ms of span per +4 requests (17.7 → 22.2 → 26.3
   at B = 4 / 8 / 12). That extrapolates to a span of ~30.4 ms at B=16, or about 32.3 ms with the between-step work. That is
   −3 ms against today's 35.3 ms and at or below vLLM's 32.9.
   - At C=64 over 2 decodes, each decode runs B≈16-32, so this is the decode lever that matters for the 3-node run.
   - [R] Mono tiles 16-row token groups past 16 rows, and the decline names "the 64-row buffers", so this looks like a buffer-size limit. Not verified that nothing else assumes ≤ 64 rows.
2. **K2 itself: 10.5-17.4 ms, 55-62% of the step.** It grows ~0.9 ms per added request, which is the distinct-expert weight
   stream. Open upstream K3 mono perf PRs (#3895 K1/K2 hand-offs, #4181, #4244, #4334, #4365) are not in r2b. Size unknown
   until ported.
3. **MLA layers still on production: ~4.5 ms at B=8.** Options:
   - the mono indexer needs bf16 `wq_b`: keep `wq_b` out of the online fp8 quant (~1 ms of indexer + GEMM → part of it);
   - #3006 (merged 12-10) folds MLA post/prep into K2.
4. **Drafter + sampling + LM head between steps: 1.6-1.8 ms**, unchanged and busy. vLLM pays a similar cost.

## 3. 2-node P/D with the step profiler (r4 prefill + r2b decode)

[M] `runs/20261210T1712Z_k31-pdfinish-r4-1h`: 1P TP8/DCP8 on 165 + 1D TP8/DCP8 (mono on) on 186, real AL.
- Arm: `driver/pdfinish/run_ab.sh r4` with `BENCH_ENV=PYSPY=0`.
- Override: `overrides/nightly-tp8dcp8-1p1d-pdfinish-r4.yaml`, i.e. the R4 prefill env with 1 decode node.
- **GSM8K 0.9900** on 400 through the full P/D stack (r4 prefill + r2b mono decode).
- Analysis by `driver/pdfinish/analyze.py`, from the `[STEP-PROF]` / `[FWD-PROF]` lines.
- Baselines from `notes/pdfinish/run_ab.log`: base = `…T1011Z_k31-pdfinish-base-1h` (rowtail-comm + step-prof, no fixes);
  nosync-defer = `…T1335Z_…` (rowtail-comm + the 3 P/D flags, without the r3 row-tail items).

| | base | nosync-defer | **r4 (all)** |
|---|---|---|---|
| short (2K × 8 in flight), computed tok/s | 21,318 | 17,581 | 18,013 |
| mid (6K × 4) | 19,735 | 19,866 | **21,146 (+7.1% vs base)** |
| **long (×4, 150-600K), computed tok/s** | 13,795 | 14,941 | **16,306 (+18.2% vs base, +9.1% vs nosync-defer)** |
| long: GPU idle before forwards (s, phase total) | **10.2** | 0.0 | **0.2** |
| long: final-chunk step wall / middle-chunk step wall (ms) | 727 / 349 | 616 / 386 | **560 / 381** |
| long: final-chunk forward `post_ms` (host sync on sampled ids) | 278 | 2.6 | **2.5** |
| long: final-chunk `idle_before_ms` | 22.2 | 0.0 | 0.2 |
| long: final-chunk GPU ms / prep ms | 624 / 97 | 587 / 283 | 551 / 184 |
| Mooncake send per request (ms, RDMA) | 7.9 (7.0) | 5.2 (4.9) | 5.5 (4.9) |

Confirmed:
- **P/D defer + host-sync fixes** [M]: GPU idle in the long phase goes from 10.2 s to 0.2 s (~0).
- **Final-chunk host sync gone** [M]: `post_ms` 278 → 2.5 ms.
- **Final-chunk steps shorter** [M]: 727 → 560 ms (−23%).
- **The r3 row-tail compute shows up under P/D** [M]: long +9.1% and mid +6.4% on top of nosync-defer, against −19%
  per 8K step solo. Long-context P/D steps are partly bound by the indexer/DCP part and by multi-request final chunks, which
  the row tail does not touch.
- **Short closed-loop phase** [M]: still below base (18.0K against 21.3K), because each hand-off lands one step later. With
  only 8 short requests in flight the batches shrink. This is the known caveat of deferral (PD_FINISH note TL;DR 4); the
  saturated short load gained +4.7% there.

Still open [M/I]:
- **Long-phase final-chunk steps still take 1.5x a middle chunk** (560 against 381 ms).
  - The host side is no longer the cause: `post_ms` is 2.5 and idle 0.2.
  - Two things remain:
    - their larger, multi-request GPU work (551 ms GPU at 7.9K tokens: per-request long-context indexer/MLA work, and the
      sub-4K plain all-reduce path when a request's tail is short);
    - the preparation of the next step (`prep_ms` 184 ms on final chunks against 136 ms after a middle chunk). Under
      deferral it overlaps the GPU (host 525 < GPU 551), so it is not idle time today. It would become idle if the GPU
      got ~25% faster.
- No torch-profiler trace was taken in this P/D run. The step-profiler lines answered the two questions asked (idle, final
  steps). Arm `prof` in `run_ab.sh` shows how to add `ATOM_TORCH_PROFILER_DIR` for a probe window.

## 4. Summary

| change | expected | measured in the traces | verdict |
|---|---|---|---|
| fly INT8 row-tail RS + exact ca gathers | collectives ~144 → ~110 ms | 146.3 → 109.4 ms (all collectives, 8K step, short); NCCL calls 532 → 72 per step | confirmed |
| router + latent down on own rows | bf16 46.7 → ~20 ms | 46.6 → 19.6 ms | confirmed |
| AttnRes on own rows | 25.6 → ~9 ms | 26.1 → 9.4 ms | confirmed |
| stacked prefill (r3 = r4 compute) | 8K step ~407 → ~333 ms | 396.2 → 317.6 (short), 418.6 → 339.1 (115K), 472.7 → 396.9 (400K); mean of steady 136K steps 330.1 | confirmed (−16 to −20%) |
| P/D defer + 2 host-sync removals | GPU idle in long phase ~0; final steps shorter | idle 10.2 → 0.2 s; final-step wall 727 → 560 ms; `post_ms` 278 → 2.5; long tok/s +18.2% vs base | confirmed |
| mono decode under DCP P/D (r2b) | K1/K2 replace the per-layer chains | 2,568 → 691 kernels a step; 93 K2 + 69 K1 launches; MoE/AR/KDA/routing rows → 0; GPU period 24.0 → 19.3 (B=4), 27.9 → 23.8 (B=8); B=12 28.1; B=16 declines (35.3, production) | confirmed |
| decode vs vLLM (19.5 / 23.0 / 32.9 ms) | parity at B ≤ 8 | B=4 18.75-19.3, B=8 23.0-23.8, B=16 34.3-35.3 | parity at B ≤ 8; +1.4-2.4 ms at B=16 |

What is left on the table, largest first:
1. **Decode B > 12: mono's 64-row cap** [I]. Extrapolated B=16 ≈ 32.3 ms against 35.3 today, about −3 ms (−8.5%) at
   the batch the C=64 run lives at.
2. **Prefill row-tail gathers, 59 ms of 339 (17%)**, exact bf16 `allgather_vec`. An INT8 gather ~−20 ms [I]. The INT4
   reduce-scatter is −15 ms [M A/B] behind a full lm-eval.
3. **Decode K2, 55-62% of the step** [M]. Upstream K3 mono perf PRs not yet ported (#3895, #4181, #4244, #4334, #4365).
4. **Prefill DSA indexer + DCP gathers at long context**: 31 ms at 115K, 94 ms at 400K [M]. The dense HIP logits + sampled
   top-k port is −3% at 128K and −10% at 400K [I, DSA note].
5. **First-use JIT stalls**: +0.36 s at the 24K bucket and ~3 s at ~400K, plus the rank skew they cause in the DCP
   gathers [M]. Pre-warm with one ≥600K prompt in the gate.
6. Prefill small items:
   - bf16 latent GEMMs left, 19.6 ms (fp8 ~−8 ms, accuracy gate);
   - `moe_reduction` 10 ms;
   - per-token quant + fills ~6.5 ms;
   - +2.3 ms of small kernels added by the local-row paths.
7. **Decode MLA layers on production, ~4.5 ms at B=8**. The mono indexer needs bf16 `wq_b`; #3006 folds MLA post/prep into K2.

## 5. Repro

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
# prefill (s0)
RUNNER=s0 IP=10.245.148.78 TREE=$PWD/src/atom-k31-tp8-prefill-r4 OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r4.yaml \
  ROWTAIL_ENV="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 ATOM_K3_ROW_TAIL_FLY_AG_CA=1 ATOM_K3_ROW_TAIL_LOCAL_FRONT=1 ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1 ATOM_STEP_PROFILE=1 ATOM_PD_PRODUCER_DEFER_OUTPUT=1 ATOM_REPLAYSSM_HOST_PREFILL_PARK=1 ATOM_KDA_HOST_CU_SEQLENS=1" \
  GSM8K_N=0 PHASES="warm profile@PROF_CTX=136000 long@LONG_CTX=524288,PROF_DELAY=17,PROF_WIN=5" LABEL=k31-tp8-reprofile-prefill-r4 \
  bash notes/tp8dcp8/validate/d5_rowtail_comm.sh
# decode (s1)
RUNNER=s1 IP=10.245.158.53 bash notes/tp8dcp8/reprofile/decode_prof.sh
# 2-node P/D (s0 prefill + router, s1 decode)
P=s0:10.245.148.78 D=s1:10.245.158.53 BENCH_ENV="PYSPY=0" setsid nohup bash driver/pdfinish/run_ab.sh r4 > runs/reprofile_pd_r4.log 2>&1 &
# analysis
python3 notes/tp8dcp8/reprofile/reprof_breakdown.py <trace.json.gz> <out.json>
python3 notes/tp8dcp8/reprofile/reprof_table.py "orig=<orig.json>@0,1" "r4=<r4.json>@0,1" ...   # decode: @steady:500
python3 -I driver/pdfinish/analyze.py runs/20261210T1712Z_k31-pdfinish-r4-1h
```
