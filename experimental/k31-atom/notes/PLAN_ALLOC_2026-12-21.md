# 4-node allocation 12-21 ~19:45 UTC -> 12-22 ~04:18 UTC (user away; drive it end to end)

| job | name | node | ip | ends (UTC) | role (watch5) |
|---|---|---|---|---|---|
| 454598 | rbrugaro-pd-prefill2 (agentx) | n194 | 10.245.154.247 | 12-22 05:57 | decode |
| 454599 | rbrugaro-pd-decode2 (agentx) | n223 | 10.245.149.245 | 12-22 04:57 | decode |
| 454601 | rbrugaro-pd-burstB (burst, preemptible) | n176 | 10.245.152.86 | 12-22 04:18 | prefill |
| 454644 | rbrugaro-pd-burstA (burst, preemptible) | n170 | 10.245.152.149 | 12-22 04:30 | prefill |

Decode stays on the two non-burst nodes (the only decode placement ever validated); arm + router run on prefill0
(a burst node). A preemption of any node loses the run whatever the placement; watch5.sh now detects it (sacct state
not RUNNING -> FATAL line in arm.log, stop, then it exits because a node is gone), instead of hanging as on 12-19.

Goal (user): C=264 (the NVIDIA / vLLM reference concurrency) with a short trace, then move C=256/C=264 up (P90
interactivity) and right (tok/s/GPU). Best so far: C=256 dq run 20261219T0201Z: 27,028 tok/s/GPU, P90 42.54, TTFT
5.96 s. References (InferenceX API snapshot): MI355X vLLM C=264 26,283 / 55.22 (40 GPUs); B300 Dynamo vLLM C=264
30,382 / 65.92 (40 GPUs). The gap is P90 interactivity (-23 % vs MI355X vLLM).

## Automation

- `launchers/watch5.sh` (log `launchers/watch5.log`), started 19:49 UTC; job ids in `launchers/alloc5_jobs.txt`.
  It preps the nodes, then runs `launchers/plan5.txt` lines not in `plan5.done`, one at a time, while every node has
  >= 100 min. Each run: `scrape_run.sh` -> notes/<run>/metrics; trace=1 adds `driver/plan_patches/profiler_dir.py` and
  `launchers/trace_window.sh` (decode0 3 s at scored minute 25, prefill1 1 s at minute 35; log <run>/trace_window.log;
  copies to /shared_nfs/rbrugaro/infx_k31_atom_v2/traces/<run>/<node>/). When plan5.txt is used up it waits 30 min
  for a new line, then exits.
- **Per run, start the client watchdog by hand** (watch5 is running and does not launch it): as soon as a new run dir
  appears, `setsid nohup launchers/client_watchdog.sh <run dir> > /dev/null 2>&1 < /dev/null & disown` (it stops the
  aiperf controller on prefill0 if post-processing exceeds 10 min after the last request and profile_export.jsonl is
  complete; log <run>/client_watchdog.log). Then take the numbers from profile_export.jsonl (notes/c256/readout.py).
- Restart if dead: `cd /shared_nfs/rbrugaro/infx_k31_atom_v2/launchers && setsid nohup ./watch5.sh >> watch5.log 2>&1 < /dev/null & disown`.
- Crons (durable, UTC): `7,22,37,52 20-23 21 12 *` and `7,22,37,52 0-4 22 12 *`.

## Points (expected timeline: prep until ~20:15, each point ~95-110 min)

| # | plan5.txt line | what | ~window (UTC) |
|---|---|---|---|
| 1 | `ep-2p8-1d16-c264-dq-cg v2-ep2p-c264-dq-cg-b-1h 1` | C=264, best C=256 config (decode queue-age bound 500 ms) + decode graphs 12/20, traces | 20:15-22:05 |
| 2 | `ep-2p8-1d16-c264-dq200-cg v2-ep2p-c264-dq200-cg-1h 0` | FALLBACK: bound 200 ms; replace after the trace if it shows a bigger lever | 22:05-23:45 |
| 3 | (append by ~23:30) | from trace + runs 1-2 | 23:45-01:25 |
| 4 | (append by ~01:10) | combine the winners | 01:25-03:05 |

Decision rules and trace-analysis method: `notes/PLAN_ALLOC_2026-12-19.md` (sections "Decision rules", "Trace
analysis", "Candidate levers"). One change per point vs the best so far; never a pure rerun. Interactivity is the
priority (the gap to vLLM is P90): the decode trace decides between MegaMoEInternode capacity 64 (decode
max-num-batched-tokens 64, max-num-seqs 12), DP placement, or kernel-level follow-ups.

## Rules

Never print tokens; never sbatch; scancel only if the user asks; never edit a running script (plan5.txt and
alloc5_jobs.txt are data); detach with setsid nohup; kill only by pid; do not write to /shared_nfs/rbrugaro/n7_dev or
n7_images; push with `git push fork rbrugaro/k31-atom-v2`. After each run: readout (notes/c256/readout.py,
client_dd.py, ttft_join.py, pipe_split.py, chunk_gaps.py, fwd_prof.py), RUNS.md row, notes, commit + push, short
report to the user. At the end: no containers left on the 4 nodes, final summary here and to the user, delete the crons.

## Events

- 19:49 watch5 started; prep queued on n194, n223, n176, n170 (19:49-19:50).
- 19:57 prep done on all 4 (fast); run 1 launched: runs/20261221T1957Z_v2-ep2p-c264-dq-cg-b-1h, decode n223 (decode0)
  + n194, prefill n170 (prefill0, arm + router) + n176. Profiler dir and queue bound 500 ms verified in plan.json;
  scrape_run.sh and trace_window.sh running. 20:09 both prefills ready; decodes loading weights (rank read 387 s).
- 20:24 all servers ready (decode weight read ~387 s/rank, startup 27 min); smoke OK; client C=264 started 20:24:32. Expected scored ~20:39-21:39, decode trace ~21:04, prefill trace ~21:14.
- 21:06:32-35 decode trace (all 16 ranks, 3 s, 3.5 MB each; early copies traces/<run>/early-n223, early-n194).
  Finding: step 80.9 ms on every rank (38 verify-graph replays, one stream, names reliable: 0.2 % off-median).
  Per step on the slowest rank: MegaMoE fused stage 26.4 ms (92 x 287 us), DSA indexer (paged MQA logits 17.0 +
  radix top-k 5.0) 22.1 ms, dense GEMMs ~16 ms (kernel_gemm_0 420 x 23.5 us = 11.6), KDA ~4.6, attn-res 1.9.
  Indexer by rank: 4.75-22.07 ms (mean 12.05 over 16 ranks); indexer + MegaMoE ~48 ms on every rank: MegaMoE spins
  until the rank with the most context arrives. Context-balanced placement could cut ~10 ms of the 81 ms step.
  5-min means of per-rank context: max/mean 1.2-1.45 (both C=256 dq and C=264); per step much larger (heavy-tailed
  context: one 600K session dominates a rank). Sessions are sticky and never move (no --dp-session-move-margin).
- 21:20 decision: point 2 = ep-2p8-1d16-c264-dq-cg-mv16 (decode --dp-session-move-margin 16, trace 1), dq200 fallback
  moved to point 3 (commit e36bb5ebd). Rejected: MegaMoE capacity 64 (the stage is weight-bandwidth bound: 56 local
  experts x 16.5 MB fp4 a layer, all active at ~50 tokens a rank, so fewer rows barely help).
- 21:16:32-34 prefill1 trace (8 PP stages, 1 s; traces/<run>/n176): a quiet moment, batches of 98-2,048 tokens (not
  8,192). Stage 0 GPU busy 21 %, main thread in run_model 20 % of the window; stages 1-7 show 36-84 % "busy" of which
  StreamWait (waiting on the upstream mailbox) is 200-820 ms: real compute ~20-25 % on every stage. A 2,048-token chunk
  at 200K context takes ~67-100 ms a stage (attention over the context). No prefill change for point 2.
  (notes/c264/prefill1_stages.txt, pp_stage_trace.py)
- 21:59 run 1 client hung in aiperf post-processing (records_manager 100 % CPU since 21:41:59 'Processing records results', no 'metric coverage' line after 17 min; C=256 dq passed it in 15 s). profile_export.jsonl complete at 21:42:04 (23,940 profiling, 0 errors, 0 cancelled); readout from it: 27,508 tok/s/GPU, P90 42.82, TTFT 6.85 s. SIGTERM to aiperf system_controller (pid 4023 on n170) so watch5 proceeds to point 2.
- 22:00:58 run 1 stopped; run 2 launched: runs/20261221T2200Z_v2-ep2p-c264-dq-cg-mv16-1h (decode --dp-session-move-margin 16 verified in plan.json, trace 1). Expected: servers ~22:28, scored ~22:44-23:44, client exit ~23:50.
- 22:02 client_watchdog.sh started for run 2 (after run 1's aiperf post-processing hang).
- 22:09 run 2 servers ready in 9 min (weights warm in page cache); router up 22:09:46.
- 22:54 run 2 decode trace (16 ranks): step 76.6 ms (run 1 trace 80.9); indexer max 16.6 ms (22.1), mean 11.1 (12.1),
  max/mean 1.49 (1.83). Context per rank, 3-min means: max/mean 1.10-1.19 (run 1: 1.22-1.48). 1,952 of 11,435
  existing-session turns moved (17 %). Client, first 24 scored minutes: run 2 24,971 tok/s/GPU, P90 43.44, TTFT 7.86 s
  vs run 1 24,610 / 43.38 / 8.63 s: balance helps TTFT and throughput a little, P90 barely.
- 23:05 point 3 = ep-2p8-1d16-c264-dq200-cg-mv16 (run 2 + decode queue-age bound 200 ms); replaces the dq200 line
  without session moves. No config knob exists for the DP16 indexer kernel (the K3 DSA env knobs are TP8/DCP8 only).
- 23:04 run 2 prefill1 trace: busier than run 1's (full 8,192-token batches of 2 long requests, 107K + 360K context); stage 0 GPU busy 32 %, host prepare_model 110-260 ms per stage in the 1.1-1.3 s window (notes/c264/prefill1_stages_run2.txt). Consistent with the 12-19 FWD-PROF finding (host prep ~ GPU time); no config lever found.
- 23:34 run 2 client exit 0 (normal post-processing): 27,978 tok/s/GPU, P90 43.07, TTFT 6.52 s, 0 errors / 24,322 (new best). 23:35:37 run 3 launched: runs/20261221T2335Z_v2-ep2p-c264-dq200-cg-mv16-1h (bound 200 + margin 16 verified); client_watchdog started.
- 23:45 point-4 candidates committed (5a4a796c9): ep-2p8-1d16-c264-dq-cg-mv8 (500 ms + margin 8) and ep-2p8-1d16-c264-dq200-cg-mv8 (200 ms + margin 8). Pick by ~00:50 from run 3's partial client numbers vs run 2's same window (whichever bound wins), append to plan5.txt with trace 0. Run 4 must start by ~02:38 (n176 ends 04:18, watch5 needs >= 100 min).
- 00:39 partial (first 35.9 scored min): run 3 26,443 tok/s/GPU / P90 43.61 / TTFT 7.12 s vs run 2 26,160 / 43.45 / 7.37 vs run 1 25,952 / 43.38 / 7.79. The 200 ms bound wins: point 4 = ep-2p8-1d16-c264-dq200-cg-mv8 (200 ms + margin 8), appended to plan5.txt.
- 01:07 run 3 client exit 0: 28,100 tok/s/GPU, P90 43.00, TTFT 6.51 s, 0 errors / 24,381 (tie with run 2: +0.4 % / -0.2 %). 01:08:16 run 4 launched: runs/20261222T0108Z_v2-ep2p-c264-dq200-cg-mv8-1h (200 ms + margin 8 verified); client_watchdog started. Last point of this allocation (next start would need >= 100 min after ~02:45; n176 ends 04:18).
- 02:38 run 4 client exit 0: 28,095 tok/s/GPU, P90 43.14, TTFT 6.37 s, 0 errors / 24,450. 02:39 servers stopped;
  02:41 watch5 stopped (plan used up; n176 below 100 min). All 4 nodes clean (no containers, VRAM 0, no aiperf).

## Final summary (02:45 UTC 12-22)

Four C=264 points, 32 MI355X (2P PP8 + 1D DP16/EP16), all valid with 0 errors; chart axes total tok/s/GPU | P90
interactivity (1 / P90 full-response ITL):

| run | change (one at a time) | tok/s/GPU | P90 | TTFT mean | vs MI355X vLLM C=264 (26,283 / 55.22, 40 GPUs) | vs B300 Dynamo C=264 (30,382 / 65.92, 40 GPUs) |
|---|---|---:|---:|---:|---|---|
| C=256 dq (12-19, reference) | | 27,028 | 42.54 | 5.96 s | +2.8 % / -23.0 % | -11.0 % / -35.5 % |
| 20261221T1957Z c264-dq-cg | C=264 + decode graphs 12/20 | 27,508 | 42.81 | 6.85 s | +4.7 % / -22.5 % | -9.5 % / -35.1 % |
| 20261221T2200Z c264-dq-cg-mv16 | + decode session moves (margin 16) | 27,978 | 43.07 | 6.52 s | +6.4 % / -22.0 % | -7.9 % / -34.7 % |
| 20261221T2335Z c264-dq200-cg-mv16 | + queue-age bound 200 ms | 28,100 | 43.00 | 6.51 s | +6.9 % / -22.1 % | -7.5 % / -34.8 % |
| **20261222T0108Z c264-dq200-cg-mv8** | margin 8 | **28,095** | **43.14** | **6.37 s** | **+6.9 % / -21.9 %** | **-7.5 % / -34.6 %** |

- Right: +3.9 % tok/s/GPU over C=256 dq; ahead of MI355X vLLM by 6.9 % on 32 GPUs (vs their 40).
- Up: only +1.4 % P90 (42.54 -> 43.14). The decode step (~73-81 ms at ~10 rows a rank) sets it: MegaMoE ~26 ms
  (weight-bandwidth bound, all ranks) + DSA indexer (paged MQA logits + top-k, up to 16-22 ms on the rank with the most
  context) + dense GEMMs ~16 ms. Session moves cut the per-rank context spread (max/mean 1.22-1.48 -> 1.04-1.08) but
  the busiest rank's indexer still sets the lockstep step. Closing the ~22 % P90 gap to MI355X vLLM needs kernel work:
  the indexer logits kernel runs ~20x off its roofline estimate (710 us a layer at ~1.5-2.6M context tokens), then
  MegaMoE and the dense GEMMs. No config knob reaches the DP16 indexer kernel.
- Operational: run 1's aiperf client hung in post-processing (result JSON rebuilt from profile_export.jsonl,
  reconstruct_result.py, exact on C=256); client_watchdog.sh guards later runs. watch5 now detects lost nodes (sacct).
- Best config for the next allocation: recipes/pp8-adp16ep16/ep-2p8-1d16-c264-dq200-cg-mv8.yaml.
