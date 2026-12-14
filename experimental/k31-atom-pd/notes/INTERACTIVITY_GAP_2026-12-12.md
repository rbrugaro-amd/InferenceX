# p90 interactivity: ATOM vs vLLM, Kimi-K3.1-Pro FP4 TP8/DCP8 1P2D, AgentX C=64 (2026-12-12)

Desk analysis only (login node; no GPU, no runner). Runs: vLLM `runs/20261211T0214Z_k31-vllm-c64-repro`, ATOM R11
`runs/20261211T1713Z_k31-tp8dcp8-c64-r11-1h`, ATOM D1b `runs/20261212T0121Z_k31-tp8dcp8-c64-d1bdiag-1h`. Tags: [M] measured
in logs or client records, [R] read in source, [I] inferred or modelled. Tools and outputs: `notes/tp8dcp8/intvty/` (stdlib,
streaming; §7).

## TL;DR

- **The gap is 13.3 %, not ~10 %, and the R11 numbers in the brief are R8's** [M].
  - p90 interactivity: vLLM 102.89, D1b 89.25 (−13.3 %; vLLM is +15.3 %), R11 87.78. At p50 it is 109.5 vs 103.0 (−6 %).
  - "R11 p50 79.7 / p90 74.05, ITL 10.1 ms" mixes R11's ITL with **R8**'s interactivity
    (`20261210T2357Z…r8-1h`: 79.66 / 74.05, ITL p50 12.55 ms). R11's own results JSON has 99.04 / 87.78.
  - The definition has no quirk. `intvty pX = 1 / pX(per-request ITL)`, per-request ITL = (latency − TTFT) / (OSL − 1),
    request-weighted. In every run, p50 interactivity = 1000 / ITL p50 exactly.
- **The p90 gap is twice the p50 gap because ATOM's per-request ITL distribution is wider.**
  - p50 → p90 ITL: vLLM 9.13 → 9.72 ms (+6.5 %), D1b 9.71 → 11.20 ms (+15 %).
  - **What puts a request in ATOM's slow 10 % is batch size, nearly alone** [M]. Slow requests decoded at mean B 20.3
    against 12.8 for the rest, and 94 % of their steps ran at B ≥ 17. Per-request ITL correlates 0.90 / 0.95 (D1b / R11)
    with the mean B it saw.
  - Own ISL, own OSL, decode instance and the B ≡ 3 (mod 4) share matter little. Short outputs are not slow on ATOM
    (TT2T = 1 step, 33 ms).
  - vLLM's slow 10 % is its B = 16 cap plus very short outputs (TT2T 94 ms with `--stream-interval 10`).
- **Unprofiled step time vs B, every step of the hour, rebuilt from the client chunk timestamps** [M].
  - ATOM streams one chunk per step. vLLM streams one every ~3 steps; its decode instance was recovered from step-grid
    coincidences.
  - The rebuilt step times reproduce the measured token-weighted ITL exactly (D1b 9.63 vs 9.66 ms, R11 9.95 vs 9.95).
  - At matched B, D1b is **+1.8 to +2.4 ms** slower on good sizes and **+3.4 to +4.2 ms** on B ≡ 3 (mod 4).
  - The traces said 0.1-0.7 ms because vLLM's profiled run inflates its steps by +1.5-1.9 ms and ATOM's by only ~0-0.7.
    vLLM's profiled queues fall back to a system-memory intercept ring.
- **Batch distribution** [M]: the request-weighted mean B is about the same (vLLM 13.2, D1b 13.7). vLLM is capped
  (p90 16; 29 % of request-steps at B = 16). ATOM has a tail (p90 19; 26 % of request-steps at B ≥ 17, up to 24).
- **Counterfactual replay** [I] uses D1b's real decode arrivals and exact per-request step counts through measured step
  curves. Its baseline reproduces D1b: p90 90.4 vs 89.25 measured.
  - **On vLLM's step curve with no cap, ATOM would reach p90 102.4.** That is the whole gap: step time at matched B.
  - Capping ATOM at 16 on today's curve: p90 +7.6 %, for +2.0 s mean TTFT (open loop; p99 +23 s) and about −7 %
    throughput. The cap is cheap only once the steps are fast: with −2 ms a step it costs +0.7 s.
- **The host is not on the critical path, except for ~0.5 ms a step between steps (1.6 %)** [M traces]. The in-graph
  idle (4-5 %) is GPU-side. #4403 is a B = 1 gain only, ~0 at C=64. #2381 measured −0.64 % TPOT at C16 [R].
- **B ≡ 3 (mod 4)**: unprofiled, these sizes run +1.6 to +2.1 ms above their neighbours' mean, on 25 % of request-steps.
  `GPU_MAX_HW_QUEUES=2` + #2604 gives **p90 +2.5 %** (89.25 → ~91.5) and p50 +2.7 %, at no TTFT cost [I sim, M standalone
  deltas]. It has never run under P/D.
- **Sensitivity**: 1 ms off every decode step ≈ **+4.4 % p90**.
  - **To close the gap**: the B ≡ 3 fix plus ~2 ms of step-time work (DSA/MLA, KDA, the host gap, leftover norm/AR) gives
    p90 ≈ 100 (−3 % to vLLM). Adding max-num-seqs 16 reaches ≈ 103 = vLLM, at +0.7 s TTFT. §6.
  - The config-only levers (cap, routing, draft length) are worth ~2-5 % together.

---

## 1. The metric [R, M]

- InferenceX `infx/results/agentic/request_metrics.py` (`_interactivity_stats`) computes `p90_intvty = 1 / p90(ITL)`
  over per-request aiperf `inter_token_latency`. The dashboard uses `full_response_itl` p90 when present
  (`experimental/k31-atom-pd/compare/pareto_k31_dspark.py`); the two agree within 0.01.
- aiperf `metrics/types/inter_token_latency_metric.py` (agentx-runtime venv,
  `scratch/agentx-rt-login/venv/…/aiperf/`):
  - ITL = (request_latency − TTFT) / (OSL − first-chunk tokens);
  - without `--per-chunk-usage` the divisor falls back to OSL − 1, which is what ran here.

  So it is request-weighted: a 30-token reply counts as much as a 5,000-token one.
- Reproduced from `profile_export.jsonl` (`intvty/dist.py`, measured phase):

  | | ITL p10 / p50 / p75 / p90 / p99 ms | intvty p50 / p90 | token-weighted ITL | TT2T p50 | chunks / token |
  |---|---|---|---:|---:|---:|
  | vLLM | 7.59 / 9.13 / 9.51 / **9.72** / 10.87 | 109.5 / **102.89** | 8.87 | 94 ms | 0.093 (stream-interval 10) |
  | R11 | 8.19 / 10.10 / 10.79 / **11.39** / 12.41 | 99.0 / **87.78** | 9.95 | 34 ms | 0.297 (= 1/3.36: one chunk a step) |
  | D1b | 7.74 / 9.71 / 10.54 / **11.20** / 12.23 | 103.0 / **89.25** | 9.66 | 33 ms | 0.297 |
  | R8 (for the record) | ITL p50 12.55 | 79.66 / 74.05 | | | |

- The OSL distribution is identical on all three (p50 ~445, 25 % under 200 tokens). Acceptance is synthetic and identical
  on both engines: AL 3.363, 64 % / 36 % of steps accept 2 / 3 drafts (`MTP Stats`, vLLM per-position counters).

## 2. Q1: what puts a request in the slow 10 %? [M]

Method:
- `req_table.py` builds one row per request, with the chunk timestamps.
- ATOM decode instance: every request matched to `Request N arrived, input tokens: X` in the decode logs (D1b 8,342 /
  8,344, R11 8,837 / 8,837).
- vLLM decode instance, by `vllm_inst.py`:
  - Requests on one instance get chunks at the same step boundaries (1.7 M pairs within 0.5 ms). Across instances the
    offsets are flat.
  - So: a signed coincidence / near-miss graph, then a 2-colour local search.
  - Result: 4,982 / 4,839 requests (server: 4,902 / 4,951). Minutes with > 2 % impossible sub-15 ms periods are dropped
    from step statistics (median minute 0.4 %).
- `per_req.py`: per request, the steps it decoded in on its instance, its mean B (requests inside their decode window),
  the batch context, its own ISL / OSL, the TT2T share, instance and start minute.

| slow 10 % vs rest (mean) | vLLM | D1b | R11 |
|---|---|---|---|
| mean B while decoding | 15.5 vs 12.6 | **20.3 vs 12.8** | **20.1 vs 13.0** |
| share of its steps at B ≥ 17 | 0.04 vs 0.02 | **0.94 vs 0.19** | **0.94 vs 0.20** |
| share at B ≡ 3 (mod 4) | 0.22 vs 0.26 | 0.32 vs 0.25 | 0.29 vs 0.23 |
| batch context (sum of co-running ISL, M tokens) | 2.8 vs 2.2 | 3.2 vs 2.2 | 3.2 vs 2.3 |
| own ISL (K) | 147 vs 137 | 113 vs 139 | 116 vs 139 |
| own OSL | 459 vs 1,059 | 736 vs 1,034 | 767 vs 1,017 |
| TT2T share of decode time | **12 % vs 4 %** | 1.3 % vs 2.1 % | 1.3 % vs 2.0 % |
| instance-1 share | 55 % vs 49 % | 50 % vs 52 % | **30 % vs 53 %** |
| corr(per-request ITL, mean B) | 0.58 | **0.90** | **0.95** |
| step-curve model R² (ITL from the run's median period at each step's B, plus TT2T) | 0.94 | 0.79 | 0.59 |

Factor by factor (full tables in `intvty/out/per_req.md`):
- **Batch size.** In D1b, a request whose mean B was 18-20 lands in the slow 10 % 42 % of the time, and 91 % of the
  time at 20-25. Below a mean B of 16.5 it is under 1 %. R11 is the same: 51 % / 88 %.
- **Input length / context (long-row top-k).**
  - A request's own ISL does not make it slow: < 20K ISL 15.9 % slow, 400-800K 6.9 % (D1b).
  - Context acts at the step level on everyone in the batch, and is small at fixed B (`ctx_effect.py`): the within-B
    slope is 0.17 ms per M batch-context tokens (vLLM 0.24).
  - A ≥ 400K row in the batch adds +0.5-0.8 ms to an ATOM step at the same B, against +0.2-0.4 ms on vLLM. Such a row is
    present in ~85 % of steps at B ≥ 10. That makes ~0.3 ms of the matched-B gap specific to long rows, in top-k /
    indexer / DCP [M size, I attribution].
- **Output length.**
  - ATOM: flat from 50 to 2,000 tokens (~10.5 % slow). Very short replies (< 50 tokens) are *fast* (p50 7.8-8.9 ms, 1.5 %
    slow): one-step TT2T and no warm-up.
  - vLLM: 52 % of replies under 20 tokens are in its slow 10 %. TT2T is ~3 steps (10-token stream interval) over very
    few tokens. This is the one place where ATOM's tail is better.
- **Decode instance.**
  - D1b is balanced: 10.5 % vs 9.5 % slow.
  - R11 was not: decode0 14.2 % vs 5.9 %, with mean Running 12.4 vs 11.9. The instance matters only through its B.
- **Time in the run.** Slow requests cluster in the burst bins (D1b slow share 20 % at minutes 10-15, 14-17 % at 30-40,
  13 % at 50-55, 1 % at 25-30). These are the same bins as the prefill TTFT bursts in `D1_GAP_ANALYSIS` §2.2: a prefill
  burst hands many sessions to the decodes at once, and B spikes.

## 3. Q2: decode step time vs batch, unprofiled [M], and why the traces said 0.1-0.7 ms

`steps_from_chunks.py` and `step_curve.py`:
- ATOM: one cluster of chunk arrivals = one step (cluster span p50 0.2 ms); ~113K steps a decode a run (server histogram
  111K).
- vLLM: per-instance clusters, periods 15-60 ms.
- B = requests inside their decode window on that instance; minutes 5-53.

Check: the request-weighted period / 3.36 reproduces the token-weighted ITL (D1b 9.63 vs 9.66 ms, R11 9.95 vs 9.95,
vLLM 8.99 vs 8.87).

| B | vLLM ms | D1b ms | R11 ms | D1b − vLLM | standalone D1b-flags "off" (r12slow, 189) | D1b P/D − standalone |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 22.20 | 23.70 | 24.90 | +1.50 | 23.15 | +0.55 |
| 7 | 23.50 | **27.00** | 28.10 | **+3.50** | 26.25 | +0.75 |
| 8 | 24.60 | 26.40 | 27.45 | +1.80 | 25.25 | +1.15 |
| 9 | 25.70 | 27.50 | 28.40 | +1.80 | 26.04 | +1.46 |
| 10 | 26.70 | 28.55 | 29.60 | +1.85 | 27.10 | +1.45 |
| 11 | 27.65 | **31.10** | 32.10 | **+3.45** | 29.85 | +1.25 |
| 12 | 28.60 | 30.40 | 31.40 | +1.80 | 28.67 | +1.73 |
| 13 | 29.80 | 32.20 | 33.30 | +2.40 | 30.49 | +1.71 |
| 14 | 30.60 | 32.98 | 34.00 | +2.38 | 30.96 | +2.02 |
| 15 | 31.40 | **35.60** | 36.50 | **+4.20** | 33.77 | +1.83 |
| 16 | 32.15 | 34.50 | 35.40 | +2.35 | 32.15 | +2.35 |
| 18 | – (cap) | 36.20 | 37.10 | | 33.67 | +2.53 |
| 19 | – | **39.10** | 40.10 | | 36.50 | +2.60 |
| 20 | – | 37.80 | 38.90 | | 35.09 | +2.71 |
| 23 | – | **42.40** | 43.70 | | 39.84 | +2.56 |
| 24 | – | 40.90 | 42.20 | | 38.31 | +2.59 |

- **At matched B on good sizes, unprofiled, ATOM is +1.8 ms (B ≤ 12) to +2.4 ms (B 13-16).** It is mostly a constant
  offset: the slope is 1.01 vs 0.94 ms per request, B 8 → 16. R11 → D1b took a uniform ~1 ms off (the r5-kda fusions).
- Both engines pay the same P/D workload (contexts, real routing). ATOM's P/D-over-standalone penalty grows with B
  (+0.6 at B = 6 to +2.6 at B ≥ 18). That fits the earlier B = 16 split (real routing in the MoE +1.1, longer contexts in
  DSA +0.5) [M then, I now].
- **Reconciling the traces** (normal steps; ATOM `analysis/d1_t1_ss.log`; vLLM `tracecmp/cmp_split_wall.md`):

  | | traced compute step | unprofiled | profiler inflation |
  |---|---:|---:|---:|
  | vLLM B = 10 / 12 / 14 / 16 | 28.22 / 30.37 / 32.48 / 33.67 | 26.70 / 28.60 / 30.60 / 32.15 | **+1.5 / +1.8 / +1.9 / +1.5** |
  | ATOM D1b B = 8 / 10 / 12 / 14 | 27.12 / 28.54 / 31.13 / 32.14 | 26.40 / 28.55 / 30.40 / 32.98 | +0.7 / 0.0 / +0.7 / −0.8 (window context) |

  - vLLM's profiled server logs `[queue-intercept] … profiling requires system-memory InterceptQueue; falling back to
    system-memory ring … (priority and CU-mask … not preserved)` (decode0 server.log, 02:15:54). At ~1.8-1.9K kernels a
    step, +1.7 ms is ~0.9 µs a dispatch [M count, I mechanism].
  - ATOM's roctracer adds little.
  - So traced gap + (vLLM inflation − ATOM inflation) ≈ 0.1-0.7 + ~1.1-1.5 = **+1.8-2.2 ms**, the unprofiled gap.
- **What the ~2 ms at matched B is made of** [I, built on the B = 12 trace split in `D1_GAP_ANALYSIS` §2.4]:

  | items where ATOM is behind (traced, B = 12) | ms |
  |---|---:|
  | DSA/MLA (indexer, top-k, sparse MLA, combine) | +0.74 |
  | KDA layers | +0.66 |
  | idle between steps (host-paced) | +0.40 |
  | norm / AttnRes / AR left after the fusion | +0.43 |
  | DCP gathers | +0.20 |
  | drafter | +0.11 |
  | **sum** | **+2.54** |

  | items where ATOM is ahead (traced) | ms |
  |---|---:|
  | MoE block | −0.43 |
  | dense GEMM | −0.67 |
  | sampling / prep | −0.38 |
  | idle inside verify | −0.33 |
  | **sum** | **−1.81** |

  - vLLM's extra ~1.1-1.5 ms of profiler inflation sits on vLLM's side of these rows. Per-dispatch latency shows up
    mostly as idle inside the verify graph and as small-kernel time (sampling / prep, norms).
  - So most of ATOM's apparent "wins" are profiler artefacts. The unprofiled ~2 ms ≈ the +2.5 ms of behind-items minus
    ~0.5 of real wins, likeliest MoE and GEMM, which are long kernels.
  - Which win survives cannot be split further without an unprofiled per-kernel measure on vLLM. One option for that is
    the vLLM standalone bench with `VLLM_TORCH_PROFILER` off and per-category ablations.
- **Averaged over the hour's mix** (request-weighted, D1b): the B ≡ 3 (mod 4) excess is ~0.45 ms. The rest is
  +2.0-2.4 ms, which is the matched-B gap at the B where requests actually decode.

## 4. Q3: batch size and queueing [M], and capping ATOM at 16 [I sim]

| | vLLM (max-num-seqs 16) | D1b (24) | R11 (24) |
|---|---|---|---|
| Running gauge (server CSV) mean / p50 / p90 / max | 12.0 / 13 / 16 / 16 | 11.0-11.3 / 12 / 18 / 24 | 11.6-12.4 / 12-13 / 18-19 / 24 |
| waiting mean | 3.3, of which **capacity 0.73**; deferred (KV fetch) 2.6 | 0.12 (`requests_parked_kv_load` 0.11) | 0.11-0.12 |
| step-weighted / request-weighted mean B (client) | 12.5 / 13.2 | 12.2 / 13.7 | 12.4 / 13.7 |
| request-weighted B p50 / p90 | 14 / **16** | 14 / **19** | 14 / **19** |
| request-steps at B = 16 / B ≥ 17 | **28.6 %** / 0.1 % | 7.2 % / **26.4 %** | 8.7 % / 25.2 % |
| implied capacity wait (Little: 0.73 / 1.35 req/s) | **~0.54 s** of TTFT | ~0 | ~0 |

- The "~3 waiting" in vLLM is mostly requests still fetching KV. Only 0.73 a decode wait for a slot, which is ~0.5 s of
  its TTFT.
- **Replay** (`sim.py`). Per instance, the real decode admissions of D1b (first-chunk time) and the real step count of each
  request (chunks − 1) go through a step curve, FCFS, with a slot cap. It is open loop: arrivals do not move when decode is
  slower or faster.
  - Validation: D1b curve + cap 24 → p90 90.4 / p50 103.8 vs measured 89.25 / 103.0.
  - The vLLM curve + cap 16 gives a 0.62 s mean wait, vs vLLM's ~0.54 s real.
  - Throughput effect ≈ −(ΔTTFT + Δdecode) / 25.4 s, the D1b cycle (64 users × 3,180 s / 8,026 requests).

  | scenario (sim) | cap | intvty p50 | **intvty p90** | added TTFT mean / p90 / p99 s | Δ throughput (cycle) |
  |---|---:|---:|---:|---|---:|
  | D1b curve | 24 | 103.8 | **90.4** | 0.02 / 0.03 / 0.03 | – |
  | D1b curve | 20 | 103.7 | 91.2 (+0.9 %) | 0.11 / 0.03 / 2.7 | −0.3 % |
  | D1b curve | 18 | 103.7 | 93.8 (+3.8 %) | 0.45 / 1.2 / 7.7 | −1.5 % |
  | D1b curve | **16** | 103.1 | **97.3 (+7.6 %)** | **2.03 / 6.7 / 23.5** | **−7.4 %** |
  | D1b curve | 14 | 103.9 | 101.5 | 10.9 / 32 / 67 | unusable |
  | vLLM curve (kernel parity) | 24 | 118.9 | **102.4** | 0.01 | +4.5 % |
  | vLLM curve | 16 | 118.4 | 105.5 | 0.62 / 1.7 / 10.5 | +2.1 % |

- **Reading.**
  - Capping at 16 does raise p90 (+7.6 %), but on ATOM's current curve the slots are too slow to drain the bursts.
    16 rows × 3.363 / 34.5 ms = 1,560 tok/s a decode against a 1,150 mean load. The queue reaches tens of seconds in the
    burst bins.
  - vLLM can afford the cap because its B = 16 step is 2.35 ms shorter.
  - Closed loop would soften the cost (fewer arrivals during a backlog), so −7 % throughput is an upper bound. The
    p90 gain is robust.
  - Cap 18 is the sweet spot on today's curve: +3.8 % p90 for ~+0.45 s mean TTFT. It also removes the bad sizes 19 and 23.

## 5. Q4 / Q5: host idle, and the B ≡ 3 (mod 4) graphs

**Host** [M traces, R PRs]:
- Between steps, the GPU idles a median 0.49-0.55 ms a step: end of postprocess → next forward. vLLM idles 0.09 ms with
  async scheduling.
- Inside a step the host is ahead: `prepare_model` waits 13.6-20.8 ms a step on the GPU.
- The 4.2-5.1 % "inside the graph" idle (1.17 ms a step) is graph-node gaps and stream joins during replay. There is no
  host in it, and vLLM's traced 1.5 ms is profiler-inflated.
- So **the host is on the critical path only for the ~0.5 ms gap (1.6 % of a 30 ms step)**. Removing it is worth ≈ +1.8 %
  p90 [I, from the 4.4 % per ms sensitivity].
- ROCm/ATOM **#2381** (open; compact block-table RPC, sampling once in the scheduler, per-GPU NUMA binding, MTP
  accept/reject D2H ordering) measured at C16: TPOT −0.64 %, tok/s/user p90 +0.98 % [R
  `d1gap/up/pr_ATOM_2381.json`]. Expect ≤ 1 % here, but its block-table delta encoding scales with context, which is
  long here.
- **#4403** (open; DSpark window-ring prep in a few launches): −0.30 ms at B = 1, "within noise" for multi-request batches
  [R, PR page] → ~0 at C=64.
- Neither PR removes the serial postprocess → schedule → launch tail. That would take overlapping the next step's
  scheduling with the current step (vLLM async scheduling).

**B ≡ 3 (mod 4)** [M unprofiled curve, M standalone deltas, I sim]:
- Excess over the mean of the two neighbours: B = 7 +1.95, 11 +1.6, 15 +1.9, 19 +2.1, 23 +2.0 ms.
- These sizes carry 24.7 % of D1b's request-steps, and more of the slow requests' steps (31.5 % vs 24.6 %).
- The standalone `GPU_MAX_HW_QUEUES=2` + `ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1` (#2604, r6-hipq tree) took B = 3/7/11/15/19/23
  down by 1.65/1.98/1.99/2.32/2.25/1.96 ms, with every other size within ±1 % (`TP8_DCP8_R12_GRAPH_SLOWDOWN`, arm F).
- Applied to the D1b curve in the replay:
  - **p90 90.4 → 92.7 (+2.5 %)**, p50 +2.7 %, no TTFT cost;
  - +1.5 % with cap 18 (94.1);
  - measured-equivalent ≈ 89.25 → 91.5.
- Risk:
  - #2604 without Q=2 made B ≡ 2 (mod 4) 3× slow in P/D (R12).
  - Q=2 halves the Normal-queue pool, which the Mooncake landing and send streams also use. That is unmeasured under
    P/D.
  - Check after the run with `steps_from_chunks.py` + `step_by_b_client.py`: every B, no 3× sizes.
- Capture-list edits are not a substitute. Skipping the ≡ 3 sizes shifts the side-stream queue rotation, which follows
  capture order, onto other sizes [I from the R12 note's stream-id pattern].

## 6. Q6: ranked levers for p90 interactivity

- Sensitivity from the replay: 1 ms off every decode step = **+4.4 % p90** (92.7 → 96.8); 2 ms = +9.3 %.
- Percentages are relative to D1b, measured-equivalent: replay ratio × 89.25.

| # | lever | p90 effect | TTFT / throughput cost | certainty | status / upstream |
|---|---|---:|---|---|---|
| 1 | **B ≡ 3 (mod 4): `GPU_MAX_HW_QUEUES=2` + #2604** (`src/atom-k31-tp8-decode-r6-hipq`, env only) | **+2.5 %** | none | medium-high: standalone validated, P/D unrun | #2604 open; our Q=2 finding not posted upstream |
| 2 | **DSA/MLA decode**: FP4 indexer + row-group logits, FlyDSL DCP8 sparse MLA, the long-row (≥ 400K) penalty | **+2 to +4.5 %** (−0.5 to −1.0 ms) | none | medium-low (large: FP4 P/D KV format) | #3042 merged (FP4 index, P/D cannot carry e8m0); aiter #8177 merged, #7017 / #7537 open; no sparse-MLA decode PR |
| 3 | **Leftover norm / AttnRes / AR + DCP gathers + drafter** | ~+2 % (−0.5 ms) | none | medium-low | aiter #7157 open |
| 4 | **Between-step host gap** 0.5 → ~0.1 ms (overlap postprocess / schedule with the running step) | +1.8 % | none | medium (mechanism clear, no PR does it) | #2381 ≤ +1 %; #4403 ~0 |
| 5 | **KDA verify core** | +1.3 % (−0.3 ms net), up to +2.9 % | none | medium | #4365, #3330, #3922 open |
| 6 | **max-num-seqs** 18 (config) | +3.8 % now, +1.5 % on top of #1 | +0.4 s TTFT, −1.5 % tput | medium (open-loop cost) | – |
| 6b | max-num-seqs 16 | +7.6 % now, +5.2 % on top of #1, +3.1 % on top of #1 + 2 ms | +2.0 s / −7 % now; **+0.7 s / net +2 % tput** after #1 + 2 ms | medium | – |
| 7 | **Decode placement**: least-loaded for new sessions, later turns sticky (decode prefix hit is 95 %, so keep stickiness) | +1.3 %; halves the cap-16 TTFT cost (1.2 s) | none | medium (router change in Atomesh) | – |
| 8 | Draft length 5 (golden AL 3.671; legal per the golden-AL rules) | +1.8 % | none | low: modelled as rows-equivalent; k = 3 and k = 6 lose (−3 %, −1 %) | A/B on the standalone bench at B = 8/16/20 first |
| 9 | Graph sizes | 0: keep 1..24 captured | | | §5 |

- **What closes it** [I, replay]:

  | combination | replay p90 | measured-equivalent | vs vLLM 102.9 |
  |---|---:|---:|---:|
  | #1 alone | 92.7 | 91.5 | −11 % |
  | #1 + cap 18 | 94.1 | 92.9 | −10 % |
  | #1 + 1 ms (e.g. #4 + #5 + half of #2) | 96.8 | 95.6 | −7 % |
  | #1 + 1 ms + cap 16 | 100.8 | 99.5 | −3 % |
  | #1 + 2 ms (#2 + #3 + #4 + #5) | 101.3 | 100.0 | −2.8 % |
  | **#1 + 2 ms + cap 16** | **104.4** | **103.1** | **≈ parity** (TTFT +0.7 s, cycle −0.55 s) |
  | vLLM step curve, no cap | 102.4 | 101.1 | −1.7 % |

- So the gap is ~85 % step time at matched B. That is ~2 ms a step plus the B ≡ 3 graphs, as kernel and host work. The
  cap and routing are worth the last ~3 points once steps are fast enough to drain bursts.
- No config-only combination gets past ~−9 %: #1 + cap 18 + #7 ≈ 95 → −8 %.

## 7. Recommended decode config for the next run

Prefill as in `NEXT_RUN_PREFILL_2026-12-12.md`. Decode = D1b's decode block with these changes:

```yaml
# decode tree: DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r6-hipq  (= r5-kda 175fe3ec8 + #2604 port defb5d983)
roles:
  decode:
    nodes: 2
    env:
      # unchanged from D1b: ATOM_K3_MONO_DCP_PD_DECODE "0", AITER_TOPK_DECODE_LONG_ROW_SPLIT "1", ATOM_K3_AKR_MOE "1",
      # ATOM_K3_DSA_INDEXER_STREAM "1", ATOM_K3_DSA_FUSED_COMBINE "1", ATOM_K3_DSPARK_FC_TP "1",
      # ATOM_K3_DSPARK_CTX_KV_FUSED "1", ATOM_K3_DSPARK_QK_FUSED "1", ATOM_K3_AKR_ATTNRES_AR "1", ATOM_K3_AKR_ATTNRES_INPUT "1"
      ATOM_HIGH_PRIORITY_COMPUTE_STREAM: "1"   # #2604: B = 3 mod 4 side stream off the launch queue
      GPU_MAX_HW_QUEUES: "2"                   # required with #2604 (without it B = 2 mod 4 run 3x slow); never 3
      ATOM_TORCH_PROFILER_DIR: null            # no decode profiler windows in a scored run
    args:
      max-num-seqs: 18                         # was 24; replay: p90 +1.5 % on top of the fix, +0.4 s TTFT mean
      cudagraph-capture-sizes: '[1,2,...,24]'  # unchanged (keep 1..24; the capture order sets the queue rotation)
```

Expected [I]: p90 ≈ 89.25 × 94.1 / 90.4 ≈ **93** (+4 %), p50 ≈ 105, TTFT mean +0.3-0.45 s, throughput −1 to −1.5 %.
- If the run's own decode check shows the fix holds under P/D, the next A/B arm is max-num-seqs 16. That measures the
  closed-loop TTFT cost; the replay's +1.9 s is an upper bound.
- Checks to run on the result (desk, minutes):
  - `steps_from_chunks.py` + `step_by_b_client.py`: every B present, no 3× size, B ≡ 3 (mod 4) at its neighbours' level;
  - `per_req.py` for the slow-10 % profile;
  - GSM8K 400 on the decode tree (0.9925 standalone with Q=2).
- Not in this config, by design: draft length 5 (bench A/B first), router placement (code), the kernel items.

## 8. Not verified

- The replay is open loop and uses median step times. Its baseline is 1.3 % optimistic at p90 (90.4 vs 89.25), and its
  TTFT costs for caps are upper bounds.
- The vLLM curve above B = 16 is extrapolated (+0.85 ms per B); it is only used in the "vLLM curve, cap 24" arm.
- The vLLM instance assignment leaves ~3 % of periods inconsistent, concentrated in a few minutes, which are dropped. The
  vLLM curve rests on 137K steps after that filter.
- Splitting the matched-B gap by category relies on traced splits whose vLLM side is inflated ~1.5-1.9 ms. Which of
  ATOM's traced "wins" are real is not measured.
- `GPU_MAX_HW_QUEUES=2` with real Mooncake transfers is unmeasured.
- Draft length 5 is modelled as rows-equivalent (period_k(B) = period_4(B·(k+1)/5)). The drafter cost and the
  sub-linear MoE cost in rows are not modelled.

## Files (`notes/tp8dcp8/intvty/`)

| tool | what |
|---|---|
| `req_table.py` | per-request rows + chunk timestamps + ATOM decode instance |
| `dist.py` | metric reproduction |
| `steps_from_chunks.py` | ATOM steps from chunk clusters |
| `vllm_inst.py` | vLLM instance recovery + per-instance steps |
| `step_by_b_client.py`, `step_curve.py` | unprofiled period vs B and B distributions |
| `per_req.py` | slow-10 % attribution, step-curve model |
| `ctx_effect.py` | context / long-row effect at fixed B |
| `build_curves.py`, `sim.py` | the replay |

Outputs in `out/`:
- tracked: `*.md`, `curves.json`;
- not tracked: the per-request / per-step JSONs (regenerable, 2-29 MB each).

Regenerate:

```
python3 req_table.py runs/<run> out/req_<x>.json
python3 steps_from_chunks.py out/req_<x>.json out/steps_<x>.json      # ATOM
python3 vllm_inst.py out/req_vllm.json out/req_vllm_inst.json out/steps_vllm.json
python3 step_curve.py 5 53 vLLM=out/req_vllm_inst.json,out/steps_vllm.json D1b=out/req_d1b.json,out/steps_d1b.json
python3 per_req.py 0 61 …
python3 build_curves.py 5 53 out/curves.json
python3 sim.py out/req_d1b.json out/curves.json
```
