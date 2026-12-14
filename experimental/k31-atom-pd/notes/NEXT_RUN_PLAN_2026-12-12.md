# Next run plan (R13), for the nodes requested from 15:30 UTC 2026-12-12

Executed by the durable cron (3fb50bdb, 15:40 then every 30 min). The background watcher runs/node_watch_1530.sh
(log runs/node_watch_1530.log) starts runners n1..n4 on the new jobs (415651-415654), records ECC/disk, verifies the model
and preps each node (nightly1204 decode + prefill, endpoints-dspark prefill for the router image): runner/logs/nX-prep-next.log.

## What R13 is (overrides/nightly-tp8dcp8-1p2d-c64-r13.yaml, launch runs/r13_launch.sh)
Base: D1b (R11 prefill settings + decode boundary fusions). Bundled changes, from
notes/NEXT_RUN_PREFILL_2026-12-12.md and notes/INTERACTIVITY_GAP_2026-12-12.md:
| side | change | expected |
|---|---|---|
| prefill | tree src/atom-k31-tp8-prefill-r6-4372 (#4372 port) with RETAIN_WAITING_PREFIX=1, DROP_SUPERSEDED_CKPT=1 | -1.5 to -3.5% prefill compute |
| prefill | max-num-batched-tokens 16384 (was 8192), partial reserve 8192 (was 4096) | ~-8.5% prefill busy (range -1.4 to -15.6%) |
| prefill | HSA_NO_SCRATCH_RECLAIM=1; NCCL flight recorder env | unmeasured / diagnosis |
| decode | tree src/atom-k31-tp8-decode-r6-hipq: ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1 + GPU_MAX_HW_QUEUES=2 | +2.5% p90 interactivity (B = 3 mod 4 fixed) |
| decode | max-num-seqs 18 (was 24) | +1.5% p90 interactivity, TTFT +0.3-0.45 s |
Unchanged: age cap 120, CPU tier 72 GiB, decode fusions, graphs 1..24. No profiler windows. Expected [I]: p90 interactivity
~93 (vLLM 102.9, D1b 89.3), throughput about D1b's 2,531 tok/s +/- a few %.

## Steps
1. **Nodes.** Wait until at least 3 of n1..n4 show PREP_ALL_OK in runner/logs/nX-prep-next.log. Read each log's ECC section:
   reject a node with nonzero UMC (HBM) error counts on any GPU (node 240's GPU 6 had 1.7M). Get IPs from the logs.
   Never use node 240 (10.245.151.168).
2. **Prefill validation, on the 4th node if there is one** (else on the node chosen as prefill, before the P/D launch):
   `RUNNER=<role> IP=<ip> setsid nohup bash notes/tp8dcp8/prefill_r6/validate.sh on > runs/prefill_r6_validate.log 2>&1 &`
   Pass = it starts and serves, GSM8K >= 0.98. If it fails: use prefill tree src/atom-k31-tp8-prefill-r5 and drop the two
   #4372 env lines from the R13 override (record in the results note). With a 4th node, the P/D launch need not wait for
   it, but stop R13 and relaunch with r5 if the validation fails.
3. **Launch R13:** `setsid nohup bash runs/r13_launch.sh <prefill_role>:<ip> <dA_role>:<ip> <dB_role>:<ip> > runs/launch_r13.log 2>&1 &`
   Prefill on the node with the cleanest ECC. Check in the run's prefill0/command.txt that --max-num-batched-tokens is 16384
   and in decode logs: "priority -1" runner stream, "fused all-reduce + AttnRes + RMSNorm on", max_num_seqs 18.
4. **Watch** (session cron every 20 min): crashes; prefill stall (no STEP-PROF for 3+ min with requests waiting -> collect
   the NCCL flight-recorder dumps /logs/nccl_trace_rank_* from the prefill container log dir, stop, record); decode step
   by B after the run with notes/tp8dcp8/intvty/steps_from_chunks.py + step_by_b_client.py (check no B is ~3x slow).
5. **Results:** notes/RESULTS_R13_2026-12-12.md with tok/s, per GPU, TTFT p50/p90/mean, ITL, **p90 interactivity**,
   E2E, requests against vLLM (2,701 tok/s, p90 intvty 102.89, TTFT mean 2.63 s), D1b (2,483 / min 0-53 2,531, p90 89.25,
   TTFT mean 2.93 s) and R11 (2,409, p90 87.78, TTFT mean 4.05 s). Commit, stop servers, report.
6. **If time remains** (>= 2 h left on all three nodes): R13b = R13 with decode max-num-seqs 16 (the next A/B arm).
