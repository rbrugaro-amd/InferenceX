# TP8/DCP8 decode: R12's ~3x slow graph sizes (B = 2, 6, 10, 14, 18, 22) with ATOM #2604, cause and fix, 2026-12-11/12

Problem: in the R12 P/D run (`RESULTS_R12_C64_2026-12-11.md`) the decode verify graphs at B=14 and B=18 ran 103-107 ms a
step against 34-37 ms at neighbouring sizes. Tree `src/atom-k31-tp8-decode-r6-hipq` = r5-kda (fused AR+AttnRes+RMSNorm)
+ defb5d983 (#2604 port, `ATOM_HIGH_PRIORITY_COMPUTE_STREAM`).

Tags: [M] measured, [R] read in code/logs, [I] inferred.

## Result

- **Cause: #2604 (`ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1`), not the boundary fusions.** Standalone with the R12 decode flags,
  every size B ≡ 2 (mod 4) runs 88-111 ms with the flag on and 18-37 ms with it off [M]. R12b's P/D trace (fusions on,
  no #2604) is normal too.
- **Fix: `GPU_MAX_HW_QUEUES=2` in the decode env, with `ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1`, tree r6-hipq unchanged**
  (env only; no new tree or commit needed). No slow size; the B ≡ 3 (mod 4) sizes keep #2604's gain (B=3 -1.7, B=11 -2.2,
  B=15 -2.2 ms); GSM8K 400 = 0.9925 [M].
- **`GPU_MAX_HW_QUEUES=3` is worse: every size slow** (84-99 ms at B=2..5, GSM8K 0.9900) [M]. Do not use it.
- Mechanism [M for the pattern, I for the hardware reason]: HIP's queue pools are per priority. With #2604 a decode rank
  has 4 Normal + 3 High compute queues (two High queues already exist before #2604's stream; see "Queues per rank").
  With more than 4 compute queues in the process, the graphs whose parallel (side-branch) stream lands on one particular
  Normal queue get ~+35 us added to most main-stream kernels, from the first kernel of the step, whether or not a side
  kernel is running. The pattern follows the queue count exactly in a 1-GPU microbenchmark. The likeliest reason is two
  queues sharing a CP pipe (4 pipes): a side queue parked on a barrier packet (waiting for the main branch) on the
  launch queue's pipe holds up the launch queue's dispatch (same family as ROCm/rocm-systems issue #14856 / PR #17585,
  "a small kernel on an idle stream is delayed when its hardware queue shares a dispatch pipe with a busy queue").
  `GPU_MAX_HW_QUEUES=2` gives 2 Normal + 2 High = 4 queues; the #2604 stream then shares a High queue with one of the
  two existing (idle during decode) High streams.

## Step time by B (standalone TP8/DCP8 decode, realistic-routing bench, R12 decode flags, graphs 1..24 captured 24 -> 1)

Bench: `notes/tp8dcp8/hipq/bench_server185.sh` (AgentX-like 100-140K prompts, `src/aiter-topk-longrow-ov` decode overlay,
amd_kernels mount, Mooncake consumer built, no transfers), driven by `notes/tp8dcp8/r12slow/hold170.sh` / `holdarm.sh`.
Node 170 (runner dB) unless noted; "off full" on node 189 (runner x0).

| step ms | A: #2604 on (R12) | B: off | off full (189) | D: on + Q=3 | E: on + Q=2 | F: on + Q=2 full (vs off full) |
|---|---:|---:|---:|---:|---:|---:|
| B=2 | **88.50** | 18.42 | 18.45 | 95.24 | 18.45 | 18.42 (0.998x) |
| B=3 | – | – | 21.41 | 84.75 | 19.72 | 19.76 (0.923x) |
| B=4 | – | – | 21.14 | 84.03 | – | 21.14 (1.000x) |
| B=5 | – | – | 22.22 | 99.01 | – | 22.08 (0.994x) |
| B=6 | **92.59** | 23.09 | 23.15 | – | 23.26 | 23.04 (0.995x) |
| B=7 | – | – | 26.25 | – | – | 24.27 (0.925x) |
| B=8 | – | – | 25.25 | – | – | 25.32 (1.003x) |
| B=9 | – | – | 26.04 | – | – | 26.04 (1.000x) |
| B=10 | **96.15** | 27.10 | 27.10 | – | 27.17 | 27.25 (1.006x) |
| B=11 | – | – | 29.85 | – | 27.70 | 27.86 (0.933x) |
| B=12 | – | – | 28.67 | – | – | 28.49 (0.994x) |
| B=13 | – | – | 30.49 | – | – | 30.30 (0.994x) |
| B=14 | **102.04** | 31.06 | 30.96 | – | 30.96 | 30.96 (1.000x) |
| B=15 | 31.45 | 33.78 | 33.77 | – | 31.55 | 31.45 (0.931x) |
| B=16 | 32.36 | 32.53 | 32.15 | – | 32.26 | 32.15 (1.000x) |
| B=17 | – | – | 32.89 | – | – | 33.00 (1.003x) |
| B=18 | **105.26** | 33.78 | 33.67 | – | 33.67 | 33.78 (1.003x) |
| B=19 | – | – | 36.50 | – | – | 34.25 (0.938x) |
| B=20 | – | – | 35.09 | – | – | 34.92 (0.995x) |
| B=21 | – | – | 35.71 | – | – | 36.10 (1.011x) |
| B=22 | **111.11** | 36.76 | 36.76 | – | 36.63 | 36.76 (1.000x) |
| B=23 | – | – | 39.84 | – | – | 37.88 (0.951x) |
| B=24 | – | – | 38.31 | – | 38.02 | 38.02 (0.992x) |

- A `runs/20261211T2327Z_r12slow-a` (`overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c-hipq.yaml`), B
  `runs/20261211T2358Z_r12slow-b` (`...-r12c.yaml`), off full `runs/20261212T0029Z_r12slow-b-full` (`...-r12c.yaml`),
  D `runs/20261212T0029Z_r12slow-d-q3` (`...-r12c-hipq-q3.yaml`, stopped after B=5), E `runs/20261212T0111Z_r12slow-e-q2`
  and F `runs/20261212T0135Z_r12slow-f-q2full` (`...-r12c-hipq-q2.yaml`). Q = `GPU_MAX_HW_QUEUES`.
- Diagnostic arm `runs/20261212T0054Z_r12slow-qlog` (A + `AMD_LOG_LEVEL=3 AMD_LOG_MASK=16`): B=14/15/16/18 =
  102.04/31.55/32.26/105.26 ms, i.e. logging does not change the pattern.
- **Validation (F, B=2..24 against flag-off on 189):** max ratio 1.011x (B=21, 36.10 vs 35.71); every B ≡ 3 (mod 4)
  gains: B=3 21.41 -> 19.76, 7 26.25 -> 24.27, 11 29.85 -> 27.86, 15 33.77 -> 31.45, 19 36.50 -> 34.25, 23 39.84 ->
  37.88 ms (-1.6 to -2.3 ms). The other sizes are within ±1 %. F's B=18 profile (`analysis/b18_rank0.pkl`): 116 windows,
  wall 32.1 ms, busy 30.9, concurrency 1.40, the same side stream id 24 as the slow arm A; latent_down 16.2 us, fused AR
  15.7 us (A: 51.1 / 61.7 us).
- Arm C (r5-kda, fusions off) was skipped: arm B and R12b's P/D trace already clear the fusions.
- GSM8K 400 (5-shot greedy): D 0.9900, E 0.9925 [M].

## B=18 profile, arm A (`runs/20261211T2327Z_r12slow-a/analysis/b18_rank0.pkl`, 2 s, rank 0) [M]

`notes/tp8dcp8/r12slow/stream_by_b.py`, `slow_where.py`:
- 38 verify windows at B=18: wall 102.3 ms, GPU busy 93.4 ms, mean concurrency 1.23 (normal sizes 1.40 in R12 P/D).
- Two streams only, as in normal graphs: the launch stream (id 10, the High stream; 1,549 kernels, 92 ms) and the graph's
  side stream (id 24, 304 kernels). Memcpys on 10 and 13. No other stream, no drafter or previous replay overlapping
  (drafter windows sit between verify windows).
- The slowdown is **additive per kernel, not a throughput loss**: a 2.7 us quant kernel takes 38 us, 4.3 us fused qk norm
  38 us, 16 us latent_down 52 us, 15 us fused AR 62 us; a ~35 us penalty on most main-stream kernels, while some short
  kernels (add_rmsnorm_quant, rmsnorm_gated, router) are unaffected. It starts at the 5th kernel of the step, before
  the first fork to the side stream, and is uniform over the step (deciles 3.9-4.2x in the R12 P/D trace); kernels with
  a side kernel running beside them are slightly worse (5.4x vs 3.9x).
- Same in the R12 P/D trace (`runs/20261211T2213Z_k31-tp8dcp8-c64-r12-1h/analysis/r12_rank0.pkl`): graph side-stream
  ids are 42 - B (B=14 -> 28, B=18 -> 24); the slow sizes are the ones whose side stream id is ≡ 0 (mod 4), the HIP
  least-used rotation over the 4 Normal queues.

## Microbenchmark (`notes/tp8dcp8/r12slow/qprobe.py`, one GPU, nightly image; outputs in `notes/tp8dcp8/r12slow/out/`)

A Normal `alt_stream`, optional extra Normal/High streams, then (MODE=high) the thread moves to a High stream, then graphs
for 24..1 are captured, each 60 x (GEMM chain + fork to `alt_stream` for a side GEMM + join). Replay ms by size [M]:

| config | slow sizes (~23 ms vs ~3 ms) |
|---|---|
| launch Normal (no #2604), 4 Normal queues | none (B ≡ 3 mod 4 +1 ms: the old serialized-graph symptom) |
| launch High, 4 Normal (3 extra Normal streams) | **2, 6, 10, 14, 18, 22** (R12's exact set) |
| same, launch on a full-CU-mask stream instead of High | 2, 6, 10, 14, 18, 22 |
| launch High, Q=5 / Q=6 | 1 in 5 / 1 in 6 |
| launch High, Q=3 or Q=2 (3+1 or 2+1 queues) | none |
| launch High, 4 Normal + 2 extra High (production-like 4+3) | 4, 8, 12, 16, 20, 24 |
| same, Q=3 (3+3) | 1 in 3 |
| same, **Q=2 (2+2; launch shares a High queue)** | **none** |
| same, Q=8 | 1 in 4-8 |
| launch Normal, Q=8 | 1 in 8 |
| launch High + `DEBUG_HIP_DYNAMIC_QUEUES=0`, `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0/1`, `DEBUG_HIP_FORCE_GRAPH_QUEUES=2`, `DEBUG_CLR_DISABLE_ORDERING_EDGE=1`, `GPU_STREAMOPS_CP_WAIT=1`, `HIP_FORCE_DEV_KERNARG=1`, `ROC_ACTIVE_WAIT_TIMEOUT=0` | unchanged (2, 6, ..., 22) |
| launch High + `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` | none, but no side-stream overlap (+15 % on every size) |

- So: any process with more than 4 compute queues, when the launch queue is not the side queue's, has one bad pairing in
  the rotation; at 4 queues or fewer there is none. Without #2604 production had exactly 4 Normal queues, so the only
  pathology was the side branch landing on the launch queue itself (the mild serialized-graph case #2604 fixes).

## Queues per rank in production (`runs/20261212T0054Z_r12slow-qlog/decode0/server.log`, HIP queue log) [R]

- Final state on every rank: `normal priority: 4, with high priority: 3, maximum per priority is: 4`.
- Two High (HSA priority 2) queues per rank are created at model build, during the DCP mailbox setup (between
  `enable_query_replication` and `DCP mailbox merge ready`), before weight loading; the third is #2604's stream
  (00:57:09). No ATOM Python code creates a High stream on this path (grep), so they come from a native library
  (aiter IPC / RCCL comm init are the likely owners) [I].
- This is why production Q=3 is all slow: 3 Normal + 3 High = 6 queues [M for the result; I for the per-graph pairing].

## Not verified

- The hardware mechanism (CP pipe sharing) is inferred from the queue-count pattern; no HQD/pipe dump (needs root).
- Who owns the two pre-existing High streams. With Q=2 #2604's stream shares a hardware queue with one of them; if that
  owner enqueued long work during decode, the forward would wait behind it. No such work shows in the B=18 profiles
  (only streams 10, the side stream and memcpy stream 13), and Q=2 step times match or beat flag-off at every size.
- Q=2 also halves the Normal pool for eager side streams (alt_stream, null stream, Mooncake landing / send streams).
  Decode graphs do not care; the Mooncake transfer path under real P/D load with Q=2 is not measured (standalone has no
  transfers).
- P/D run with the fix: not done (R13 cancelled; the fix is ready for a later run).
- Upstream: nothing in #2604's discussion or rocm-systems #17585 mentions this symptom; #2604's own numbers were taken at
  `GPU_MAX_HW_QUEUES=2`, where (per this note) the problem cannot occur. Worth a comment there (not posted).

## Files

- Overrides: `overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c-hipq-q2.yaml` (fix), `...-hipq-q3.yaml` (rejected),
  `...-hipq-qlog.yaml` (diagnostic).
- Scripts: `notes/tp8dcp8/r12slow/` (`hold170.sh`, `holdarm.sh`, `chain170.sh`, `chain189.sh`, `qprobe.py`,
  `qprobe_job.sh`, `stream_by_b.py`, `slow_where.py`, `out/`).
- For a P/D run: add to the decode env `ATOM_HIGH_PRIORITY_COMPUTE_STREAM: "1"` and `GPU_MAX_HW_QUEUES: "2"`, decode tree
  `src/atom-k31-tp8-decode-r6-hipq`.
