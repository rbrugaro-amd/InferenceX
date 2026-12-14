# Kimi-K3 mono decode K2: realistic bench, where the routed-weight stream loses time, and what helps (2026-12-11)

Question: make K2 faster. K2 is the fused persistent kernel of each layer: o_proj, the TP all-reduce, the AttnRes seam,
and the latent MoE with 896 MXFP4 experts, top-16, TP8. The expert-weight stream is the largest part of the gap between
our P/D decode step (~38-40 ms at B ~16) and vLLM's (~30 ms). Deliver default-off, tested changes, measured on one
node with realistic expert routing, plus GSM8K.

Tags: [M] measured here, [R] read in code or logs, [I] inferred. Node 177 (runner b1, job 406373), image
`rocm/atom-dev:nightly_202612041506` (infx-k31-atom-nightly:20261204).

## Status (2026-12-11 04:45 UTC): stopped, mono goes off on the decode

The user redirected this work. vLLM's C=64 recipe leaves its mono kernels off, and on node 177 with real text mono is
no faster than production at B=16 (36.82 against 36.72 ms). So K2 optimization stops here. What was measured and
delivered:

- **Realistic-routing bench (§1), still valid with mono off.** `driver/ppbench/agentx_prompts.py` builds prompts from
  aiperf's AgentX `coding` corpus; `notes/tp8dcp8/k2bw/bench_server.sh` runs them.
  - Steps run 8-12 % slower than with the old random-id prompts, and land within ~1 ms of P/D (B=16: 37.04 against R7's
    38.2 ms).
  - Real routing touches **375 of 896 experts at 80 rows**, not the ~685 the gap note assumed. Random-id prompts touch 240.
- **K2 bandwidth (§3).**
  - The routed stream phases already read at the practical HBM ceiling: ug 6.4 TB/s, down 5.2-5.4 TB/s, against 6.1
    TB/s for torch's best reduction.
  - 45-54 % of K2 at real routing is a fixed latency chain, before the first expert weight and after the last.
  - The fifth token group (65-80 rows) costs ~28 us a launch at 80 rows.
- **Options on `infx/k31-tp8dcp8-decode-r2d-k2` (`d75e2e456`)**, default off and bit-identical, with tests.
  - Stack: MIXED_TILE + PEER_BATCH=4, UP_WIDE, UG_EARLY, LATQ_BATCH=2, EARLY_BUFS=3.
  - **B=16: −0.6 ms (K2 in the trace) to −1.1 ms (client step)**; B=12 −0.36 ms; B ≤ 8 within noise.
  - **GSM8K 0.9925** through the server with the stack on.
  - Moot while mono is off.
- Upstream #3895 (lever a): not portable as a whole onto r2c. Its two applicable pieces give ≤ 0.1 ms.
- Mono DSA indexer A/B (§6): started and stopped, since mono is off.



## 1. A realistic standalone bench (method fix)

### 1.1 What AgentX sends

[R] AgentX runs aiperf with `--public-dataset semianalysis_cc_traces_weka_062126`. The trace rows carry only lengths
and 64-token `hash_ids`. aiperf rebuilds each prompt from its **`coding` corpus** (`CodingContentGenerator`, the loader's
`default_prompt_corpus: coding`): every 64-token block is a window of a ~257K-token pool of templated coding content
(Python/Go/Rust/TS code, tool output, diffs, errors, configs, JSON, user requests). AgentX sets no temperature, so the
server's default sampling applies.

### 1.2 The bench

- `driver/ppbench/agentx_prompts.py` runs aiperf's own generator with the Kimi-K3.1 tokenizer and writes 24 prompts of
  100K-140K tokens (fresh hash blocks, so no prefix is shared between requests) to `runs/k2bw/agentx_prompts.json`.
- `driver/ppbench/prefill_profile_bench.py`:
  - `pwarm` prefills the 24 prompts once (`max_tokens` 1), so each later run starts all its requests within ~2 s from
    the prefix cache.
  - `decode` with `DEC_PROMPTS` / `DEC_TEMP=none` / `DEC_PROF=0` streams B requests and reports
    step = 1000 x B / (stream chunks a second). The rate is taken over 10 s, starting 1 s after every request's first
    token. One chunk is one decode step of one request.
- `notes/tp8dcp8/k2bw/bench_server.sh` runs it all on one node:
  - one standalone TP8/DCP8 decode with the Mooncake consumer built (as D3);
  - real-AL GSM8K 400;
  - `pwarm`, then B = 4 / 8 / 12 / 16 / 20 / 24;
  - optionally the old random-id bench (`RAND_BS`) and a 2 s torch-profiler window (`PROF_BS`).
- Override `overrides/nightly-tp8dcp8-1p2d-c64-k2bench.yaml`:
  - R7's decode: r2c mono to 80 rows, `max-num-seqs 24`, R7's quant;
  - R8's graphs for every B in 1..24;
  - MNBT 8192;
  - the profiler dir.
  - `-routes.yaml` adds the route-stats diagnostic (§1.3) on every 12th K2 layer.
- Real acceptance (no forced AL). With these prompts and default sampling the server logs an average of
  2.94 tokens/forward (P/D forces 3.363; the random-id bench at temperature 0 gives ~3.9). Step time does not depend on AL:
  a verify is 5 rows whatever is accepted.

### 1.3 Distinct experts a step: `ATOM_K3_MONO_ROUTE_STATS`

New diagnostic (r2d-k2 tree, default off, §5).
- After each K2 launch, a few graph-captured tensor ops read K2's own route table (the `route` scratch region) and mark
  the step's experts.
- Rank 0 sums the distinct count per (step width, layer) on the device.
- A host thread writes JSON every 10 s once `<path>.go` exists, i.e. after capture.
- `ATOM_K3_MONO_ROUTE_STATS_EVERY=12` samples 8 of the 93 K2 layers (~24 tiny kernels a step, ~0.1 ms).

### 1.4 Baseline (r2c kernels) on the realistic bench [M]

Run `runs/20261211T0203Z_k2bw-srv-base-A`:
- tree `scratch/k2bw/wt-snap-a` = r2c (b1d00719d) + the new options, all off, plus route stats;
- the default K2 builds' code objects are byte-identical to r2c's (§5.3).

GSM8K 0.9900 (400, 0 errors).

| B (rows) | **AgentX-like step (ms)** | random-id 100K, temp 0 (this run) | r2c random-id (rowcap note, 12-10) | P/D R7 GPU period (rank 0 trace) | distinct experts / K2 launch [M] | uniform top-16 prediction |
|---|---|---|---|---|---|---|
| 4 (20) | **20.20** | | 18.64 | – | 164 | 262 |
| 8 (40) | **25.71** | | 23.03 | – | 257 | 428 |
| 12 (60) | **30.21** | | 26.60 | – | 326 | 546 |
| 16 (80) | **37.04** | 33.67 | 32.96 | 38.21 | **375** | 623 (the "685" of the gap note) |
| 20 (100, production) | **40.00** | | – | 42.16 | (production path) | |
| 24 (120, production) | **42.37** | | – | – | | |

- **The realistic bench is 8-12 % slower than the random-id bench at every B.** At B=16, 37.04 against 33.67 ms in
  the same server. It lands within ~1 ms of P/D (R7: 38.21 ms GPU period with the profiler on).
- **Real routing touches ~42 % of the experts at 80 rows, not 76 %.** The random-id bench touches 240 of 896 at
  B=16 (27 %); the AgentX-like prompts touch 375 (42 %).
  - Uniform independent routing would touch 623. Tokens of one request, especially the 5 verify rows of a draft, share
    experts.
  - So the gap note's "685 / 896, ~140 GB a step" overstates the stream by ~1.7x. At 80 rows K2 streams
    375 x 2.19 MB = 0.82 GB a layer a rank, ~76 GB a step.
- **K2 itself, B=16, 2 s profiler window** (`analysis/b16_rank0_steps.json`, `notes/tp8dcp8/pdgap` tools) [M]:

| ms per step (median) | AgentX bench (standalone) | P/D R7 decode0 |
|---|---|---|
| Mono K2 | **24.00** (258 us a launch) | 25.91 (279 us) |
| Mono K1 | 3.96 | 3.96 |
| MLA / DSA indexer / DCP gathers | 1.81 / 1.22 / 0.48 | 1.43 / 1.31 / 0.47 |
| GPU period | **37.32** | 38.27 |

  K2 is within 7 % of P/D (it was ~23 % optimistic with random ids). The rest of the step matches to ±0.4 ms.

## 2. Upstream checked (2026-12-11)

Subagent survey, outputs in `scratch/k2bw-prcheck/`.
- ROCm/ATOM main is `f74a2976a`, unchanged since 12-10.
- **No ATOM PR, open or merged, changes how K2 streams the routed weights** (ug/down loads, prefetch depth, cache policy,
  CTA split).

| repo | PR | what | state | relevance | applies to b1d00719d |
|---|---|---|---|---|---|
| ATOM | #3895 | K1/K2 hand-offs (head `86b668955`) | open, unchanged | K2 part: batched polls (RLOGP/route, AttnRes and final reduces, lnorm), router parts summed by the route, lnorm sums of squares beside LATG (LSQ), LATQ_BATCH; latent-first and ESTG only on bf16 planes. Claims −1.29 % K2 (bf16) | no; the stack below is merged on main, so it applies to main only |
| ATOM | #4326 / #4180 / #3006 / #4181 | #3895's stack | merged (`a2375afa6` / `274d5f938` / `9a59c3c08` / `bcb24d0af`) | no streaming change; #3006 rewrites 708 lines of layer.py (MLA post/prep in K2) | #4180 clean; others conflict |
| ATOM | #4334 | K2: peek the down batch's ug flags | draft | same idea as `down_ahead` (§3) | no |
| ATOM | #4413 / #4209 / #4272 | k3-455-dev K2-DP | merged into k3-455-dev | gfx1250 TDM GEMV for router / latent only | n/a |
| aiter | #8270 / #9116 | mega_moe TP/EP: weights by LDS DMA into a ring, prefetch distance apart from the ring wait | merged | transferable idea (§4) | n/a |
| aiter | #9123 / #9048 / #9458 / #9250 / #8658 | MXFP4 MoE split-K, XCD placement, tail stealing, small-M | merged / open | latency fixes for 1-4 tokens; ideas only | n/a |

Ported: #3895's LATQ_BATCH (`ATOM_K3_MONO_K2_LATQ_BATCH`) and LSQ (`ATOM_K3_MONO_K2_LNORM_LSQ`), as options (§3).

## 3. Where K2 loses time: bandwidth analysis [M]

Tool: `notes/tp8dcp8/k2bw/k2_bench.py` (job `k2_bench_job.sh`). It runs K2 alone on the 8 GPUs (TP8).
- Each rank holds 4 layers of random weights with the deployment's shapes and formats: FP8 o_proj and shared experts, and
  896 MXFP4 experts, ~2 GB a layer a rank. So the expert stream comes from HBM, not MALL.
- A step is the runner's: `begin_step`, then 16 launches, back to back.
- Routing is K2's own:
  - On random weights it is near uniform, 623 experts at 80 rows.
  - `K2B_HOT=h` pushes every pick into h experts with the router bias. h = 500 gives 447 experts at 80 rows, the nearest
    to real traffic (375) in the runs below.
  - The distinct count of each launch is read back from K2's route table.
- A timeline build gives per-CTA stage stamps. They come from launches 1..15 of a step, which run back to back, so no
  host sync puts rank skew into them.
- HBM read calibration, 8 GPUs at once, 4 GiB buffer: torch's best reduction reads **6.12 TB/s** (`sum` over int64).
  That is the practical ceiling here, not 8.

### 3.1 Time = fixed part + per-expert stream

A linear fit of K2's launch time against the distinct experts U (uniform routing against hot-500, `runs/…_k2bw-base3`):

| rows | us per expert | marginal TB/s (2.19 MB an expert a rank) | fixed part (us) | K2 at real U (us) | fixed share |
|---|---|---|---|---|---|
| 20 | 0.317 | 6.9 | 79 | 79 + 0.317 x 164 = 131 | 60 % |
| 40 | 0.362 | 6.1 | 82 | 82 + 0.362 x 257 = 175 | 47 % |
| 60 | 0.362 | 6.1 | 97 | 97 + 0.362 x 326 = 215 | 45 % |
| 65 | 0.354 | 6.2 | 115 | 115 + 0.354 x 333 = 233 | 49 % |
| 80 | 0.337 | 6.5 | **148** | 148 + 0.337 x 375 = 274 | **54 %** |

- K2 at 80 rows and real U, 274 us, fits the server's 258 us a launch (§1.4) to ~6 %.
- **The routed stream is at the ceiling.** Phases from the timeline (hot-500 routing, `…_k2bw-base7tl`):

| rows | U | K2 (us) | before ug (latent in LDS) | ug (w13) | down (w2) | after down (lnorm, up, final reduce) | ug TB/s | down TB/s |
|---|---|---|---|---|---|---|---|---|
| 60 | 414 | 247 | 58 | 94 | 56 | 31 | 6.42 | 5.37 |
| 65 | 424 | 265 | 66 | 96 | 60 | 38 | 6.46 | 5.21 |
| 80 | 447 | 299 | 72 | 113 | 62 | 48 | 5.78 | 5.26 |

  - ug streams w13 at 6.4 TB/s, at the calibration ceiling. At 80 rows it drops to 5.8 because of the second tile pass
    for the latent rows past 64 (§4).
  - down streams w2 at 5.2-5.4 TB/s, ~85 % of the ceiling. It reads 3 KB a CTA an expert (16 latent rows x 384) against
    ug's 14 KB runs.
- **Most of the loss is not bandwidth.** 45-54 % of K2 at real routing is the fixed part: the chain before the first
  expert weight is used, and the one after the last.
  - Before: o_proj, the TP all-reduce, the AttnRes seam, the router / latent GEMVs, the route, the route table and the
    latent gather.
  - After: the latent all-reduce + RMSNorm, the up-projection and the final all-reduce.
  - This fixed part grows from 97 to 148 us between 60 and 80 rows.
- **The fifth token group (65-80 rows) costs ~18 us at 65 rows and ~28 us at 80.** That is +1.7 / +2.6 ms a step at
  B = 13 / 16. Of it:
  - before ug +8 us: the group's o_proj, its AttnRes seam after group 0's on CTAs 0-55, and its units in the early GEMVs;
  - ug +9 us: a second tile pass for picks of rows 64-79, whose latent is in the peer buffer, not LDS;
  - after down +7 us: the group's up-projection after group 0's on CTAs 0-55, which the final reduce waits for.
- Where the old "K2 streams at 5.4 TB/s of 8" came from:
  - It assumed 685 experts. At the real 375, K2's average is 375 x 2.19 MB / 258 us = 3.2 TB/s.
  - The stream phases run at 5.2-6.4 TB/s. The rest is the fixed latency chain.

### 3.2 The poll backoff beside a KV connector

`ATOM_MONO_POLL_SLEEP_UNITS` is 16 whenever a KV connector is configured (`Config._resolve_mono_poll_sleep_units`; 4
without). K2 at 16 against 4: +0.5 % at 80 rows, +0.4 % at 20 (`…_k2bw-base2-p16`). Not a lever.

## 4. Levers tried

All changes are K2 build options behind `ATOM_K3_MONO_K2_*` switches, each default off.
- A field names the kernel symbol only when set, so every default build is the r2c build. The code objects are
  sha256-identical at 40 and 80 rows (`runs/…_k2bw-isa-r2c` against `…-isa-b7`).
- Every option is bit-identical to the default build. Tested by `tests/models/test_kimi_k3_mono_k2_options_twin.py`:
  - 8 GPUs, TP8;
  - each case launches the default and the option build on the same operands, 3 launches a step;
  - it compares the layer output and the in-place prefix bit for bit, on every rank.

K2 microbench, us a launch (median of 1,600). **Δ against the same session's baseline.** "kept" = on the branch.

| option (switch) | what | 20 rows | 40 | 60 | 65 | 80 | kept |
|---|---|---|---|---|---|---|---|
| `PEER_BATCH=14` | latent loads from the peer buffer 14 K steps ahead in the >64-row tile | | | | −1.6 | −2.1 (1 spill) | as MIXED_TILE's depth |
| **`MIXED_TILE` + `PEER_BATCH=4`** | one ug tile for LDS and peer-buffer latent rows; the LDS lanes' peer loads are out of bounds (no memory access) | 0 | 0 | 0 | −0.7 | **−10.4 (−3.5 %)** | yes |
| ` " ` depth 2 / 3 / 7 / 14 / 0 | | | | | | −9.0 / −9.6 / −7.0 (spill) / +108 (132 B scratch) / −1.6 | |
| `UG_EARLY` | first ug task's weights issued before the latent gather | −0.6 | −0.5 | −0.5 | −0.2 | −0.9 | yes |
| `LATQ_BATCH=2` (#3895) | the latent gather polls 2 passes at once | −0.6 | | −0.7 | | −0.9 | yes |
| `EARLY_BUFS=3` | early GEMVs keep 2 x-staging DMA copies in flight | −0.3 | −0.9 | −1.8 | −1.8 | −1.3 | yes |
| **`UP_WIDE`** | fifth group's up on CTAs 228-255, two tasks each, second task's weights under the first's epilogue | | | | **−3.9** | **−3.1** | yes |
| `UP_WIDE` v1 | both tasks' weights at once | | | | −2.7 (84 B scratch) | +0.4 (104 B) | replaced |
| `LNORM_LSQ` (#3895) | lnorm sums of squares from the owner beside LATG | −2.0 | | +1.8 | | +0.8 | no (noise) |
| `EARLY_BATCH` | router / latent K-part hand-off of every token group in one poll | +0.4 | +1.1 | +1.6 | +2.2 | +0.8 | no |
| `DOWN_AHEAD` | down polls a batch's ug flags one batch early | +0.5 | +0.3 | +0.2 | +1.5 | +0.1 | no |
| `UG_RELEASE` | LDS-only barriers in the ug epilogue (the K2 ISA: most `s_barrier`s are preceded by `lgkmcnt(0)` alone, so the prefetch was already in flight) | | +0.3 | | | +0.2 | no |
| `UG_DEEP` | two ug tasks' weights in flight at each task's end (claims two ahead) | | +3.9 | | | +5.8 | no |
| **all kept** (`fin2`) | UG_EARLY, MIXED_TILE, PEER_BATCH=4, LATQ_BATCH=2, EARLY_BUFS=3, UP_WIDE | **−0.7** | **−1.8** | **−2.1** | **−8.1** | **−16.3 (−5.5 %)** | |

Hot-500 routing, except PEER_BATCH=14 and the first-round rows (uniform). Raw tables: `runs/k2bw/microbench_*.txt`.
The options not kept are on `wip/k31-k2bw-tried-options` (b51704a8d), not for merge.

What the misses say:
- **The routed stream is bandwidth-bound, not latency-bound.** More loads in flight (UG_DEEP, UG_RELEASE, DOWN_AHEAD)
  gains nothing.
- **The fixed chain is made of small serial hops.** Shortening single hops (UG_EARLY, LATQ_BATCH, EARLY_BUFS,
  EARLY_BATCH, LSQ) is worth ~1 us each at most.
- **What paid removed whole serial work on the fifth group:** the second tile pass and the serial up-projection.

### 4.1 Per B (93 K2 launches a step) [I from the microbench]

| B | rows | Δ K2 a step | note |
|---|---|---|---|
| 4 | 20 | −0.07 ms | |
| 8 | 40 | −0.17 ms | |
| 12 | 60 | −0.20 ms | |
| 13 | 65 | −0.75 ms | |
| 16 | 80 | **−1.5 ms** | the server measurement is §5 |

### 4.2 Lever (a): ROCm/ATOM#3895

- It is still open and unchanged.
- Its K2 part claims −1.29 % K2 on bf16 planes. Two of its six changes are kept off on FP8 by its own author.
- A full port needs #4326 + #3006 first, which rewrite layer.py.
- I ported the two pieces that apply to r2c:
  - LATQ_BATCH: −0.3 %, kept;
  - LSQ: noise, not kept.
- Equivalent of −0.7 ms at B=16 from #3895: **not reproduced**; ≤ 0.1 ms on our config.

### 4.3 Lever (b): more parallelism in K2

- A fifth work group as such is lever UP_WIDE: −3 to −4 us a launch, ~−0.3 ms at B=16.
- More bytes in flight to the expert stream (UG_DEEP, DOWN_AHEAD, UG_RELEASE) gains nothing: ug already reads at the
  calibration ceiling.
- The remaining fifth-group cost is before ug (~8 us at 65-80 rows):
  - the group's AttnRes seam on CTAs 0-55 after group 0's;
  - the o_proj / AR reduce on CTAs 0-55, which at 65 rows finishes ~10 us later than at 60 [M timeline, cause not
    pinned down].
- A seam split across idle CTAs cannot be a simple two-tasks-a-CTA change: the seam's gate / mix hand-offs between its
  56 tasks would deadlock.

## 5. Final stack on the realistic bench, and GSM8K [M]

Runs on node 177, same bench, same server settings, same route-stat sampling:
- baseline `runs/20261211T0203Z_k2bw-srv-base-A`: r2c kernels; the options tree with every option off;
- final `runs/20261211T0403Z_k2bw-srv-k2final-C`: branch head `d75e2e456` with the six K2 switches of §7 on;
  override `…-k2bench-routes-k2final.yaml`.

The server logs `atom::k3_mono_k2_s80_…_pb4_ue1_lb2_mt1_eb3_uw1` builds, and no `mono decode off`.

| B (rows) | baseline step (ms) | **final step (ms)** | Δ | distinct experts (base / final) |
|---|---|---|---|---|
| 4 (20) | 20.20 | 20.28 | +0.08 (noise) | 164 / 166 |
| 8 (40) | 25.71 | 25.58 | −0.13 | 257 / 258 |
| 12 (60) | 30.21 | **29.85** | −0.36 | 326 / 325 |
| 16 (80) | 37.04 | **35.97** | **−1.07 (−2.9 %)** | 375 / 372 |
| 20 (100, production) | 40.00 | 39.84 | −0.16 (noise: not K2) | – |
| 24 (120, production) | 42.37 | 42.19 | −0.18 (noise: not K2) | – |
| 16, random-id 100K, temperature 0 | 33.67 | 32.36 | −1.31 | 240 / – |

- B = 20 / 24 do not run K2, so they bound the run-to-run noise: ±0.2 ms.
- The torch-profiler window at B=16 (`analysis/b16_rank0_steps.json`, 53-54 steps):

| ms per step | baseline | final |
|---|---|---|
| Mono K2 | 24.00 (p10-p90 23.67-24.21) | **23.38** (23.16-23.69) |
| GPU period | 37.32 | 36.76 |

  K2 drops 0.62 ms a step (258 → 251 us a launch, −2.6 %). The 10-s client window gives −1.07 ms.
- The microbench predicts −1.5 ms at hot-500 routing (447 experts). With real routing (372) fewer slots have picks of
  rows 64-79, so MIXED_TILE gives less.
- **Gain at B=16: −0.6 ms (K2 in the trace) to −1.1 ms (client step).** B=12: −0.36 ms; B ≤ 8: within noise.
- **Achieved routed TB/s at B=16:** 372 x 2.19 MB / 251 us = 3.25 TB/s (baseline 375 x 2.19 / 258 = 3.18). This is the
  whole-kernel average. The stream phases run at 5.2-6.4 TB/s (§3).
- **GSM8K, 5-shot greedy, 400 questions, through the server with the final stack on: 0.9925** (0 errors). Baseline
  0.9900.


## 6. Mono DSA indexer A/B (low-priority lever) [M]

Not completed. The arm (`runs/20261211T0436Z_k2bw-srv-monoix-D`: baseline kernels, wq_b + q_b_proj bf16) was stopped
during startup when mono was turned off on the decode. The mono indexer is bound by the mono runner, so the question
is moot while mono is off. The override is `overrides/nightly-tp8dcp8-1p2d-c64-k2bench-routes-monoix.yaml`.


## 7. Branch, flags, and the next P/D run

- **ATOM branch `infx/k31-tp8dcp8-decode-r2d-k2`** (local; not pushed). Worktree `src/atom-k31-tp8-decode-r2d-k2`.
  Base r2c `b1d00719d`, then:
  1. `fb281e38f` `ATOM_K3_MONO_ROUTE_STATS` (+ `_EVERY`), diagnostic.
  2. `4d5028dfd` K2 build options plumbing + `PEER_BATCH`. Adds the 8-GPU options twin test.
  3. `13040d6f1` `MIXED_TILE`.
  4. `f199594ef` `UG_EARLY`.
  5. `baead5acd` `LATQ_BATCH` (#3895 port).
  6. `fa2d08dc0` `EARLY_BUFS`.
  7. `d75e2e456` `UP_WIDE`.
  - Every option is default off. Off, the K2 code objects are r2c's.
- Tried and not kept: branch `wip/k31-k2bw-tried-options` (`b51704a8d`), not for merge.
- **Decode env for the next P/D run** (decode role; prefill unchanged; with `DECODE_ATOM_SRC=src/atom-k31-tp8-decode-r2d-k2`):

```yaml
      ATOM_K3_MONO_K2_UG_EARLY: "1"
      ATOM_K3_MONO_K2_MIXED_TILE: "1"
      ATOM_K3_MONO_K2_PEER_BATCH: "4"
      ATOM_K3_MONO_K2_LATQ_BATCH: "2"
      ATOM_K3_MONO_K2_EARLY_BUFS: "3"
      ATOM_K3_MONO_K2_UP_WIDE: "1"
```

  `overrides/nightly-tp8dcp8-1p2d-c64-r9-k2.yaml` is R8 with these, on R7's decode quant (prepared, not run; moot
  with mono off).

## 8. Unverified / open

- **The per-change step times are inferred, not measured.** The server measured baseline against the whole stack
  (§5); the per-change figures are 93 x the microbench's K2 Δ. The microbench routes near uniformly (hot-500: 447
  experts at 80 rows), where real traffic touches 375. MIXED_TILE's gain scales with the slots that have picks of rows
  64-79, so it may be a little smaller at real U [I].
- **The fifth group is still ~20 us a launch at 80 rows after these changes** (~1.9 ms a step at B=16). What is left
  sits before ug:
  - the group's AttnRes seam, after group 0's on CTAs 0-55;
  - CTAs 0-55's o_proj and AR reduce: +10 us from 60 to 65 rows in the skew-free timeline, where one more o_proj group
    should cost ~3 us. Not pinned down.
  - A seam split across idle CTAs needs stage-interleaved tasks: the gate / mix hand-offs between the 56 tasks
    deadlock if one CTA runs two tasks back to back.
- **down streams at ~85 % of the read ceiling** (5.2-5.4 against 6.1 TB/s): 3 KB pieces a CTA an expert, against ug's
  14 KB runs. A layout or task split that gives down longer runs is the one bandwidth item left. ~−5 to −8 us a launch
  at real U [I]. Not tried.
- **The 685-expert premise of the gap note is wrong for this traffic** (375 measured at 80 rows on AgentX-like
  prompts). The P/D traffic itself was not route-counted: the diagnostic needs the r2d-k2 tree on the P/D decode.
  - P/D's K2 (25.91 ms a step) is 1.9 ms above this bench's (24.00). That fits a few more experts (longer real
    contexts, other content) [I].
- **#3895's full K2 change is not reproduced on r2c.** Only LATQ_BATCH and LSQ apply without its #4326 / #3006 base.
- **Mono DSA indexer:** not measured (§6).
- Not run: a P/D run with the r2d-k2 flags. `overrides/nightly-tp8dcp8-1p2d-c64-r9-k2.yaml` is prepared, not launched.


## 9. Repro

```bash
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W; source notes/tp8dcp8/k2bw/lock.sh; take_lock <job>
# prompts (login node, light): aiperf's coding corpus with the Kimi tokenizer
TMPDIR=$W/scratch/k2bw/tmp HF_HOME=$W/hf-home scratch/agentx-rt-login/venv/bin/python -I driver/ppbench/agentx_prompts.py runs/k2bw/agentx_prompts.json 24
# server bench (drops the lock at its end)
RUNNER=b1 IP=10.245.152.178 TREE=$W/src/atom-k31-tp8-decode-r2d-k2 OVR=$W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-routes-k2final.yaml \
  LABEL=k2bw-srv-k2final ROUTES=1 RAND_BS=16 PROF_BS=16 bash notes/tp8dcp8/k2bw/bench_server.sh
python3 notes/tp8dcp8/k2bw/bench_table.py runs/<run>
# K2 microbench (8 GPUs; the job drops the lock unless KEEP_LOCK=1)
echo "bash $W/notes/tp8dcp8/k2bw/k2_bench_job.sh <label> $W/src/atom-k31-tp8-decode-r2d-k2 K2B_ROWS=20,40,60,65,80 K2B_HOT=500 K2B_TL=1 ATOM_K3_MONO_K2_MIXED_TILE=1 ATOM_K3_MONO_K2_PEER_BATCH=4" | runner/q b1 <name>
python3 notes/tp8dcp8/k2bw/bench_cmp.py runs/<base> runs/<option> ; python3 notes/tp8dcp8/k2bw/phase_bw.py runs/<run>/k2_bench.json
# tests (nightly image, 8 GPUs) + lint
LINT_FILES="..." bash notes/tp8dcp8/rowcap/unit_job.sh k2opts $W/src/atom-k31-tp8-decode-r2d-k2 tests/models/test_kimi_k3_mono_route_stats.py \
  tests/models/test_kimi_k3_mono_k2_options_twin.py tests/models/test_kimi_k3_mono_wide_rows_twin.py tests/models/test_kimi_k3_mono_wide_rows.py
# ISA / code-object identity of the default builds
bash notes/tp8dcp8/k2bw/isa_job.sh <label> <tree> 40 80
# rebuild the commit stack from final files (scratch/k2bw/final, commit_stack.py)
```


