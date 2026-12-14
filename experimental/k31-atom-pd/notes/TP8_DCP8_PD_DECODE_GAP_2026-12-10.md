# Kimi-K3.1 TP8/DCP8 decode: why a P/D step is slower than the standalone step (2026-12-10, night)

Question: R5's Engine lines gave ~34.5 ms a step at 12 running and ~40 ms at 15-16 running. The standalone decode at 100K
context gives 27.6 ms at B=12 and 33-34 ms at B=16. Where do the extra ~6 ms go?

Input: the 20 s torch-profiler capture on decode0 of the live R7 run. Desk analysis only (no GPU jobs).

Tags: [M] measured here, [R] read in code or logs, [I] inferred. Rank 0 unless noted. Rank 5 gives the same numbers to
±0.05 ms per category, except the TP all-reduce on production steps (3.40 against 3.70 ms).

## TL;DR

- **The extra time is all GPU kernel time inside the verify replay.** Host, scheduler, KV receive and the connector add
  nothing [M]:
  - GPU idle between steps is 0.04-0.05 ms, the same as standalone.
  - The host runs a full step ahead of the GPU: `prepare_model` blocks for 33.5 ms of each ~38 ms step.
  - No KV-landing kernels and no Mooncake memcpys run on the compute stream: Mooncake writes by RDMA. All memcpys together
    take 0.03 ms a step.
  - The in-graph idle matches standalone: 0 with mono on, 1.49 ms on the production path.
- **Cause 1: the MoE expert-weight stream, +3 to +4 ms a step at every B [M kernel / I cause].**
  - With mono on (B ≤ 16), the extra time is in K2 (+2.9 ms at B=16 against the projected standalone) and K1 (+0.6 ms).
  - With mono off (B ≥ 17), it is in the MoE fp4 GEMMs: +4.0 ms against standalone B=16 scaled to the same rows. Each
    stage-1 launch runs 98 µs against 64 µs (+53 %) for only 12 % more rows.
  - The non-MoE kernels run at the same speed on 165 as on 186 (AttnRes, norms, `kernel_gemm_0`), so the node is not slower.
  - Likely cause: real AgentX traffic routes its tokens to more distinct experts.
    - The standalone bench feeds random token ids at temperature 0, and the outputs are repetitive (real AL 3.9, 54 %
      full accepts). Its 5-token verify rows land on far fewer distinct experts.
    - The decode is bound by the expert-weight stream. Uniform routing at 80 rows touches ~685 of the 896 experts, which
      is ~140 GB a step per rank. The standalone MoE time matches ~70 % of that.
- **Cause 2: one very long request inflates the whole step by +7.1 ms [M].** At the end of the window, one 752K-token
  request (`Request 1953`) joined.
  - `radix_topk_one_block_decode` went from 23 to 204 µs a layer (+4.3 ms a step), MLA +1.3, the DCP top-k merge
    (`select_kernel_0`) +0.9 and the indexer logits +0.6.
  - One block runs each row, so the longest row sets the time for the whole batch.
  - This hit 10 % of the window's time (+0.7 ms a step on average). Across the run, 2.7 % (decode0) and 6.9 % (decode1) of
    decode requests are over 512K tokens, so the run-wide average is probably higher [I].
- **Cause 3: graph padding at B = 17 / 19, +0.7 to +1.5 ms on those steps [M].** Under P/D the batch moves between 14 and 21.
  - Padded steps were 30 % of the window's time.
  - A padded B=17 step costs more than a real B=18 step (40.50 against 40.38 ms).
  - 0.83 ms of that is the DCP top-k merge kernel, which doubles from 34 to 69 µs a layer when the batch has padding rows.
- **Small items:**
  - Attention grows with the real contexts (mean 138K against 100K): +0.2-0.3 ms (indexer logits/top-k +0.2, MLA +0.05,
    DCP +0.03).
  - Between-step drafter / sampling: +0 to +0.2 ms.
- **The "~6 ms" also mixes in batch sizes.** The Engine line's running count is a single sample.
  - The trace window averaged B = 16.4, and 42 % of its time ran on the production path (B = 17-20, 40-43 ms a step).
  - The trace's own tok/s (1,395) matches the Engine lines (1,405-1,526), so the method is right; the B it assigns is not.
- **Fixes, largest expected gain first:**
  1. **Long rows in the DCP decode top-k (code: aiter gate + ATOM)**: −4 to −5 ms on steps that hold a ≥ ~500K request.
     That is −0.5 ms a step averaged over this window, and likely −1 to −2 ms over the whole run [I].
  2. **Capture graphs for every size 1..24 (config)**: −1.0 to −1.5 ms on each padded step, −0.35 ms a step averaged.
  3. **K2 weight stream (code: upstream #3895 stack, K2 bandwidth)**: K2 delivers ~5.4 TB/s of routed weights against
     8 TB/s peak. #3895 claims −2.75 % on our config (≈ −0.7 ms at B=16).
  4. **Re-baseline the standalone bench on real text (method)**, so that it predicts P/D. With random-id prompts, K2/MoE
     comes out ~30 % optimistic.

## 1. Inputs and method

| what | where |
|---|---|
| P/D trace | `runs/20261210T2126Z_k31-tp8dcp8-c64-r7-1h/decode0/torch_prof/rank_{0,5}/…222806…json.gz` (20.04 s, 22:27:43-22:28:03, 506 decode steps) |
| R7 decode | node 165, tree `src/atom-k31-tp8-decode-r2c` (`ATOM_K3_MONO_MAX_ROWS=80`), `--max-num-seqs 24`, graphs 1..16, 18, 20, 22, 24, FULL; DSpark 4 drafts with forced AL 3.363; prefill r5; AgentX C=64 over 2 decodes |
| standalone reference | `runs/20261210T1651Z_k31-tp8-reprofile-decode-r2b` (node 186, r2b, cap 64, graphs 1..16, random-id 100K prompts, temperature 0, real AL ≈ 3.9). Traces B = 4 / 8 / 12 / 16 (rank 0, 2 s each). Plus r2c cap-80 client steps on node 177 from `notes/TP8_DCP8_MONO_ROWCAP_2026-12-10.md` (18.64 / 23.03 / 26.60 / 32.96 ms; untraced) |
| outputs | `runs/…r7-1h/analysis/` (`r7_rank{0,5}.pkl`, `*_steps.json`, `ref/r2b_b*_{rank0.pkl,steps.json}`) |

Tools, all stdlib, in `notes/tp8dcp8/pdgap/`:
- `extract.py`: streams a trace into a compact pickle. A plain `json.load` of the 607 MB trace was OOM-killed on the login
  node; streaming peaks at 330 MB.
- `pd_steps.py`: one row per decode step, built from the GPU-side annotations on the compute stream:
  - B and the padded graph size, read from `decode[bs=d/pad …]`;
  - mono on/off (any `k3_mono_k2` kernel);
  - the replay span, the GPU period from replay start to the next replay start, the between-step regions
    (`draft_kv_ring`, `propose_dspark`, `postprocess`, `prepare_model`) and the GPU idle;
  - per-category ms for all kernels in the replay window on all streams. The categories are `reprof_breakdown.py`'s;
    "DCP gathers" means `allgather_vec<half>`, `allgather_lastdim` and NCCL;
  - the host times of the main thread.
- `pd_table.py`: the category medians for chosen B, one column per selection.
- `step_diff.py`: a per-kernel diff between two step selections.
- `hot_steps.py`: the long-request steps against the other B=16 steps.

Why the GPU-side annotations and not `ATOM::run_model`: the replay runs under the `decode[…]` GPU annotation, so its span
is exact. The CPU annotation ends when the launch returns.

## 2. Per step, by batch size [M]

R7 rank 0, median of each group. "cold" leaves out the 46 steps that held the 752K request (§4).

| B (graph) | path | steps | replay span | between (GPU) | of which idle | **GPU period** | standalone, same B (trace) |
|---|---|---|---|---|---|---|---|
| 14 | mono | 59 (38 cold) | 33.64 | 1.82 | 0.04 | **35.46** | – (B=12: 28.07) |
| 15 | mono | 94 (80 cold) | 35.08 | 1.83 | 0.04 | **36.92** | – |
| 16 | mono | 149 (138 cold) | 36.37 | 1.84 | 0.04 | **38.21** | ~34.4 [I] (r2c 32.96 client, +1.0 for node 177 vs 186, +0.5 profiler) |
| 17 (18) | production, padded | 81 | 38.48 | 2.02 | 0.05 | **40.50** | – |
| 18 | production | 46 | 38.38 | 2.01 | 0.05 | **40.38** | ~37.3 [I] (r2b B=16 production 35.27 + 2 × 1.02 a request) |
| 19 (20) | production, padded | 65 | 40.78 | 2.06 | 0.05 | **42.83** | – |
| 20 | production | 12 | 40.12 | 2.05 | 0.05 | **42.16** | ~39.4 [I] |
| *window* | | 506 | | | | mean 39.53, mean B 16.4 | |

- Host [M]:
  - `ATOM::prepare_model` holds the CPU for 33.5 ms a step. It is waiting on the GPU, not working: it takes 24-26 ms in the
    standalone at B = 12-16.
  - `postprocess` takes 1.01 ms against 0.97-1.30 standalone.
  - From postprocess end to the next forward: 1.01 ms against 0.95-1.19.
  - The host is never on the critical path. The P/D-only host work (scheduler with KV-receive bookkeeping, connector polls,
    output send) costs no GPU time.
- Non-decode GPU work [M]:
  - Stream 13 (postprocess copies): 1,521 DtoD memcpys (5.9 ms) plus 146 small elementwise kernels (0.7 ms) over the
    20 s, about 0.01 ms a step.
  - HtoD on the compute stream: 587 copies, 44 MB in total.
  - Streams 19 / 20 carry the shared experts of the production path (`kernel_gemm_0`, `cross_device_reduce_2stage`). The
    standalone production trace has the same on stream 17.
  - No KV landing, Mooncake or state-restore kernels show up.
  - RDMA into HBM averages 0.33 GB/s across both decodes (dashboard), which is negligible next to 8 TB/s.
- Period spread [M]:
  - B=16 p10 / p50 / p90 = 37.7 / 38.3 / 39.0 ms.
  - B = 14 / 15 have p90 at 42.4 / 43.7 ms. Those are the long-request steps.

## 3. Per category: where the extra ms are

### 3.1 Mono steps (B = 14-16) against standalone mono [M R7 / M+I standalone]

The standalone B=16 mono column is a projection.
- The r2b trace at B=12 plus 4 × the per-request slope of each category from B=8 to B=12.
- The remaining 2.1 ms goes to K2 so that the period matches r2c's measured 32.96 ms client step, corrected to 186 and
  to the profiler (~34.4).
- The rowcap note puts about 1 ms of that 2.1 on the fifth token group.

| ms per step (median) | standalone B=12 (r2b trace) | standalone B=16 mono (projected) | **R7 B=14** | **R7 B=15** | **R7 B=16 (cold)** | Δ at B=16 |
|---|---|---|---|---|---|---|
| **Mono K2** (o_proj + TP AR + latent MoE + shared), 93 | 17.39 | ~23.0 | 23.60 | 24.78 | **25.90** | **+2.9** |
| **Mono K1** (AttnRes + norm + in_proj + conv + KDA), 69 | 3.13 | ~3.38 | 3.76 | 3.89 | **3.96** | **+0.58** |
| MLA | 1.30 | ~1.39 | 1.39 | 1.41 | 1.43 | +0.04 |
| DSA indexer | 1.03 | ~1.08 | 1.21 | 1.28 | 1.31 | **+0.23** |
| DCP gathers | 0.38 | ~0.45 | 0.43 | 0.45 | 0.47 | +0.02 |
| Dense fp8 | 1.15 | ~1.29 | 1.28 | 1.32 | 1.34 | +0.05 |
| Norm / quant / misc | 1.36 | ~1.38 | 1.37 | 1.36 | 1.37 | 0 |
| Dense bf16 + AttnRes + AR + KDA + other | 0.57 | ~0.6 | 0.60 | 0.60 | 0.61 | 0 |
| GPU idle inside the replay | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 |
| **replay span** | 26.30 | ~32.5 | 33.64 | 35.08 | **36.37** | **+3.9** |
| between steps (propose 0.92, draft KV 0.33, postprocess 0.26, prepare 0.20, fwd 0.09) | 1.76 | ~1.85 | 1.82 | 1.83 | 1.84 | 0 |
| **GPU period** | 28.07 | **~34.4** | 35.46 | 36.92 | **38.21** | **+3.8** |

- Per kernel [M]: K2 takes 274 µs a launch at 75 rows in R7, against 187 µs at 60 rows in standalone.
  - K2 grows 1.19 ms per request in R7 (B = 14 → 16), against 0.85-0.87 ms per request in standalone (B = 4 → 12).
  - So each added request brings more new experts in real traffic.

**B ≈ 12 (no B=12 step in this window; R7 projection [I]):**
- K2 ≈ 25.90 − 4 × 1.19 = 21.1 ms, minus ~1 ms for the fifth group, which a 60-row step does not run: ≈ 20.2 ms.
  That is +2.8 against 17.39.
- K1 ≈ 3.56 (+0.43).
- Attention rows: +0.3.
- Gap ≈ +3.5 ms, so the period is ≈ 31.6 ms against 28.07 standalone, and ≈ 31.1 ms without the profiler.
- R5's 34.5 ms "at 12 running" also holds steps at other B, because the running count is one sample every 10 s, plus the
  long-request steps.

### 3.2 Production steps (B = 17-20, 85-100 rows; mono declines above 80 rows) [M]

| ms per step (median) | standalone B=16 prod (r2b trace, 80 rows) | standalone +2 requests (projected, 1.02 ms a request) | **R7 B=18 (90 rows)** | **R7 B=17→18 padded** | **R7 B=20** | Δ B=18 vs projected |
|---|---|---|---|---|---|---|
| **MoE fp4 GEMM** (stage 1 + 2) | 9.27 | ~9.9 | **13.92** | 13.31 | 14.30 | **+4.0** |
| Dense fp8 | 5.83 | ~6.1 | 5.62 | 5.62 | 6.11 | −0.5 |
| Dense bf16 | 5.37 | ~5.9 | 4.89 | 4.89 | 5.98 | −1.0 (other hgemm tiles at 90 rows) |
| TP all-reduce / row tail | 3.51 | ~3.6 | 3.70 | 3.69 | 3.95 | +0.1 |
| MoE routing / sort / quant | 3.12 | ~3.5 | 3.27 | 3.25 | 3.25 | −0.2 |
| Norm / quant / misc | 2.11 | ~2.1 | 2.14 | **2.98** | 2.18 | 0 (**+0.83 padded**) |
| KDA | 1.98 | ~2.0 | 1.99 | 1.99 | 2.00 | 0 |
| AttnRes | 1.75 | ~1.75 | 1.78 | 1.78 | 1.80 | 0 |
| MLA | 1.51 | ~1.65 | 1.58 | 1.58 | 1.69 | −0.1 |
| DSA indexer | 1.19 | ~1.23 | 1.35 | 1.31 | 1.30 | +0.1 |
| DCP gathers | 0.46 | ~0.50 | 0.52 | 0.52 | 0.55 | 0 |
| GPU idle inside the replay | 1.50 | 1.50 | 1.49 | 1.49 | 1.48 | 0 |
| **replay span** | 33.42 | ~35.4 | **38.38** | 38.48 | 40.12 | **+3.0** |
| between steps | 1.84 | ~1.9 | 2.01 | 2.02 | 2.05 | +0.1 (`propose_dspark` 1.07 vs 0.92) |
| **GPU period** | 35.27 | **~37.3** | **40.38** | 40.50 | 42.16 | **+3.1** |

- MoE per launch [M]:
  - `mfma_moe1_silu_mul_afp4_wfp4…`: median 64.1 µs (28-99) standalone against 98.2 µs (65-142) in R7.
  - `gemm2_a4w4_port…`: 35.1 against 52.6 µs.
  - Same kernels and the same streams (shared experts on a side stream in both).
- The per-request gap holds from 80 rows (sa) to 100 rows (R7): the MoE in R7 grows 13.31 → 14.30 from 85 to 100 rows (+7 %).
  - Uniform top-16-of-896 routing predicts +6 % (703 → 745 distinct experts).
  - The standalone time is ~0.66x R7's at matched rows. That fits ~470 distinct experts against ~700.
- Dense bf16 / fp8 run faster in R7 (−1.5 ms together): the r2b standalone launcher mounted no decode GEMM tables.

### 3.3 Why the MoE / K2 is the big one [I]

- Each rank streams 1/8 of every expert the step touches (TP8).
  - A routed expert is 3584 → 2 × 3072 → 3584 in MXFP4: 33.0 M params ≈ 17.5 MB, so ≈ 2.19 MB per rank.
  - Top-16 of 896 at 80 rows touches ~685 experts if routing is uniform. 93 layers × 685 × 2.19 MB ≈ **140 GB a step
    per rank**: 17.5 ms at 8 TB/s.
- R7's K2 at B=16 (25.9 ms, which also holds o_proj, the TP AR, the latent down/up and the shared experts) is near that
  floor. It delivers ~5.4 TB/s of routed weights.
- The standalone bench pairs random-id prompts with temperature 0, so its outputs repeat (AL 3.9). Its rows share experts,
  and it streams ~30 % fewer bytes.
- This is a property of the bench, not P/D overhead. A standalone run on real text (or AgentX-like prompts with the same
  forced AL) should land on R7's per-B numbers.
- Not checked: the trace holds no routing ids. A direct check is to log `topk_ids` unique counts per layer in both setups.

## 4. The long-request steps [M]

At step 460 (~22:28:01.5), `Request 1953` (752,262 input tokens) joined. Each of the next 46 steps (B = 14-16) costs
+7.1 ms (`hot_steps.py`, B=16, 11 hot steps against 138 cold).

| kernel (per step) | cold | hot | Δ | per launch (24 a step) |
|---|---|---|---|---|
| `radix_topk_one_block_decode_mixed_k2048_b1024_w64` (indexer local top-k) | 0.57 | 4.88 | **+4.31** | 23.4 → 203.6 µs |
| `mla_a8w8_qh32_qseqlen4_gqaratio32_lse_ps` (sparse MLA) | 0.67 | 1.99 | +1.31 | 27.6 → 82.8 µs |
| `select_kernel_0` (FlyDSL `flydsl_dcp_topk_merge`) | 0.81 | 1.66 | +0.86 | 33.6 → 69.3 µs |
| `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` | 0.62 | 1.22 | +0.60 | 26.3 → 50.9 µs |
| K2, everything else | | | ~0 | |
| **step period, B=16** | 38.21 | **45.40** | **+7.2** | |

- [R] `dcp_decode_candidate_exchange_fused` (`atom/model_ops/dcp_ops.py`) calls aiter `top_k_per_row_decode`. It passes
  `values=send` and no `max_row_len`, on a local logits plane `max_model_len / 8 = 131,072` wide with 70-120 rows.
  - aiter's gate (`aiter/ops/topk_decode_gate.py` @ image b1bf2baa) declines the adaptive kernel (#5677), which emits no
    values and needs `max_row_len`.
  - It also declines the single-launch dynamic kernel (#6329, which splits long rows across CTAs and does emit values). On
    gfx950, stable, that kernel is admitted at 65,536-131,072 width only up to 32 rows, and at 131,072-200,000 only up
    to 48.
  - Those bands were measured on full buffers.
  - So the FlyDSL one-block kernel runs: one 1024-thread block a row. The 94K-entry local row of the 752K request (752K / 8)
    sets the time of every one of the 24 indexer layers.
- In this window no request between 244K and 752K was resident, so the onset is not pinned down.
  - Up to 208K/244K (26-30K local entries): 23 µs.
  - At 752K (94K): 204 µs. That is ~9x for 3.6x the length, which suggests a cached-capacity cliff [I].
- How often [R]: decode request inputs p50 80K, p90 253K, p99 727K (decode0).
  - Over 512K: 2.7 % of decode0's and 6.9 % of decode1's requests.
  - With ~16 requests resident, a 3-7 % share puts a ≥ 512K request in 40-70 % of steps, if output lengths are similar
    [I].
  - So the run-wide cost is probably 2-5 ms a step on average if the cliff sits at or below ~512K, against 0.7 ms in this
    window. That would explain most of the rest of R5's "40 ms at 15-16".
- The MLA growth (+1.3 ms) on the long request is not explained here [I]. The sparse MLA reads 2,048 selected tokens
  whatever the context, so the work split of the persistent `lse_ps` kernel deserves a look. Same for the merge (+0.9).

## 5. Graph padding [M]

- The graphs are 1..16, 18, 20, 22, 24, so B = 17 / 19 / 21 / 23 replay the next size up. In this window: 81 + 65 steps,
  30.4 % of the GPU time.
- B=17 run as 18 costs 40.50 ms against 40.38 for a real B=18. B=19 run as 20 costs 42.83 against 42.16 for a real B=20.
- The production path adds 0.89 ms a request (B = 18 → 20), so a real B=17 would take ~39.5 ms and a real B=19 ~41.3.
  Padding costs **~1.0 ms (B=17) and ~1.5 ms (B=19)** per step.
- Of that, 0.83 ms is the DCP top-k merge (`select_kernel_0`), which runs 68.6 µs a layer on padded steps against 33.9 on
  unpadded ones at the same width.
  - [I] The padding rows (5 a missing request) probably reach the merge with empty or stale candidates. The merge runs one
    block per row, so the slowest row sets its time.
  - The same kernel also doubles on the long-request steps.

## 6. Ranked causes (ms per step)

| # | cause | B ≈ 12 (projected) | B = 16 mono | B = 17-20 production | window average | tag |
|---|---|---|---|---|---|---|
| 1 | MoE expert-weight stream under real routing (K2 + K1, or MoE fp4) | +3.2 | **+3.5** (K2 +2.9, K1 +0.6) | **+4.0** (partly offset: tuned dense GEMMs −1.5) | ~+3.5 | M (kernels), I (cause) |
| 2 | one ≥ ~500K-token request in the batch (indexer top-k, MLA, merge, logits) | +7.1 on affected steps | +7.1 on affected steps | likely the same | **+0.7 here; run-wide likely +2-5** | M / I |
| 3 | graph padding to 18 / 20 (incl. +0.83 merge) | – | – | +1.0 to +1.5 on padded steps | +0.35 | M |
| 4 | longer real contexts (138K mean vs 100K): indexer, MLA, DCP | +0.3 | +0.3 | +0.2 | +0.3 | M |
| 5 | between-step drafter / sampling / draft KV | 0 | 0 | +0.1-0.2 | +0.05 | M |
| 6 | host: scheduler, KV-receive bookkeeping, connector polling, output send | 0 | 0 | 0 | 0 | M (GPU idle 0.04 ms between steps, same as standalone) |
| 7 | KV landing / Mooncake / copies on the compute stream, stream contention | 0 | 0 | 0 | ~0.01 | M |
| – | Engine-line method: running count is one sample; the window mixes B = 14-20 | | | | explains the rest of "~6 ms" | M |

## 7. Fixes

Upstream checked on 12-10:
- ROCm/ATOM main `f74a2976a` (read-only fetch): `dcp_ops.py` still calls `top_k_per_row_decode` without `max_row_len`,
  and the last decode change is #3612.
- aiter `origin/main` in the local clone is at `e62e1a7e3` (12-07) with no top-k gate changes after b1bf2baa. A fresh
  fetch failed with a broken pack on NFS.
- GitHub search covered aiter #6329 (single-launch dynamic decode top-k, merged, in the image), #5677 (adaptive, merged,
  no values), #8700 (gfx942 routing to multi-block from 20,001 columns, gfx942 only), #7662 / #7957 (gfx1250 long rows)
  and ATOM #3895.

### Config only

1. **Capture every graph size up to `max-num-seqs`**:
   `--cudagraph-capture-sizes [1..24]`, adding 17, 19, 21 and 23.
   - Expected: −1.0 ms (B=17), −1.5 ms (B=19) per step, about −0.35 ms a step averaged over this window. B = 21 / 23 gain
     the same when they occur.
   - Cost: 4 more FULL graphs. The capture runs at 1-5 s a size (log); graph memory is small next to 168 GiB of staging.
   - Mono is not built above 80 rows, so nothing else changes.
2. **Re-baseline the standalone decode on real text** (bench method, no speed-up).
   - Use AgentX-like prompts and the forced AL 3.363 instead of random ids at temperature 0, so that standalone A/Bs
     predict P/D steps.
   - Today K2 / MoE comes out ~30 % optimistic. Every "parity with vLLM at B ≤ 8" claim was made under the same bench and
     should be re-checked on the same prompts.
3. Not recommended: `--max-num-seqs 16` to keep every step on mono.
   - Per request a step, B=16 mono (38.2 ms / 16 = 2.39 ms) is worse than B=18 production (40.4 / 18 = 2.24) and B=20
     (2.11).
   - Under real routing, mono's lead at B=16 is small (~0.4 ms against production B=16 extrapolated).
   - The same numbers argue that raising the mono cap past 80 rows gains nothing either. Mono grows 1.19 ms a request,
     production 0.89.

### Code

4. **DCP decode top-k for mixed long / short rows** (largest).
   - Expected: −4 to −5 ms on every step that holds a ≥ ~500K request (indexer top-k 204 → ~25-40 µs a layer). That is
     −0.5 ms a step in this window and likely −1 to −2 ms run-wide [I].
   - Two ways:
     - aiter: admit the single-launch dynamic kernel (#6329, values supported, per-row parallelism chosen from the live
       length on the device) at 131,072-wide planes for 64-128 rows. The gate's 32 / 48-row limit was fitted on full
       buffers; a mixed-length band, or a caller hint that rows are mostly short, would do. A gfx950 micro-bench of 90 rows
       × 131,072 with one 94K row and 89 rows of 10-30K local entries settles it.
     - ATOM: pass `max_row_len` and use the adaptive kernel (#5677), once it emits values.
   - Also look at the sparse MLA (+1.3 ms) and the merge (+0.9 ms) on the same steps.
5. **DCP top-k merge on padding rows**: give padding rows zero owned candidates (or skip rows ≥ `num_reqs × 5` in
   `flydsl_dcp_topk_merge`). −0.83 ms on every padded step; moot for B ≤ 24 once fix 1 lands.
6. **K2 weight stream**:
   - At B=16, K2 is ~26 ms of the 38 ms step and delivers ~5.4 TB/s of routed weights. At ~7 TB/s it would be ~20 ms.
   - Upstream #3895 (K1/K2 hand-offs, stack #4326 → #4181 → #3895) claims −2.75 % on TP8/DCP8 DSpark K=4. On a 26 ms K2,
     ≈ −0.7 ms.
   - The rowcap note's fifth-group items (AttnRes / up on idle CTAs, prefetch of the peer-region latent loads) are worth
     ~1 ms at B = 13-16.

Expected total from fixes 1 + 4 + 6 on this window's mix: about −1.5 to −2 ms a step on average (−5 % of 39.5 ms). Run-wide
it is larger if long requests are as common as §4 suggests. Cause 1 (+3.5 ms) is the workload's real expert-weight cost.
It goes down only by making K2 stream faster, not by any P/D fix.

## 8. Repro

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
R=runs/20261210T2126Z_k31-tp8dcp8-c64-r7-1h; A=$R/analysis; S=runs/20261210T1651Z_k31-tp8-reprofile-decode-r2b; P=notes/tp8dcp8/pdgap
nice python3 -I $P/extract.py $R/decode0/torch_prof/rank_0/*.gz $A/r7_rank0.pkl             # 15 s, 330 MB RSS
nice python3 -I $P/pd_steps.py $A/r7_rank0.pkl $A/r7_rank0_steps.json r7
i=0; for f in $S/decode0/torch_prof/rank_0/*.gz; do b=$(echo 4 8 12 16 | cut -d' ' -f$((i+1))); \
  nice python3 -I $P/extract.py $f $A/ref/r2b_b${b}_rank0.pkl; nice python3 -I $P/pd_steps.py $A/ref/r2b_b${b}_rank0.pkl $A/ref/r2b_b${b}_steps.json r2b_b$b; i=$((i+1)); done
nice python3 -I $P/pd_table.py sa12=$A/ref/r2b_b12_steps.json@12 r7_16=$A/r7_rank0_steps.json@16
nice python3 -I $P/step_diff.py $A/ref/r2b_b16_rank0.pkl $A/ref/r2b_b16_steps.json 16 $A/r7_rank0.pkl $A/r7_rank0_steps.json 18 'mfma_moe1|gemm2_a4w4'
nice python3 -I $P/step_diff.py $A/r7_rank0.pkl $A/r7_rank0_steps.json 18 $A/r7_rank0.pkl $A/r7_rank0_steps.json 17 'select_kernel'
nice python3 -I $P/hot_steps.py $A/r7_rank0.pkl $A/r7_rank0_steps.json
```
