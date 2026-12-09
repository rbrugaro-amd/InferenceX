# Overnight plan 2026-12-09 (user away; cron check-in every 10 min)

Nodes: 040 (396501, stable, p0), 078 (396502, stable, dA), 235 (396503, burst, x0); allocations end ~04:17 UTC.
Topology for P/D: prefill 235 (x0, 10.245.144.201), decode 040 (p0, 10.245.152.99) + 078 (dA, 10.245.150.155)
(the 235<->078 RDMA rail ionic_2 is down, so 235 must not be a decode node with 078).

## Step 1 — finish the C=64 full-stack 1-hour run (runs/20261208T2317Z_k31-fullstack-c64-1h)
- Measured window 23:39:38 -> ~00:40; wait for "client exit" in arm.log, then `bash driver/stop.sh <run>`.
- Final dashboard (fixed script): `scratch/vizenv/bin/python src/tools/visualize_atom_logs_PD.py <run> -o <run>/dashboard_final.png`
  (run it on a node via the runner if the login node is slow; it is ~5 s / 145 MB).
- Record results (results/*_conc64.json: requests, errors, out tok/s, per-GPU, TTFT p50/p90, ITL p50/p90) in this file.

## Step 2 — pick the high concurrency C and launch immediately (NO GSM8K, synthetic AL, full hour)
Decision from the C=64 logs (profiling window only):
- prefill_util = mean prefill prompt tok/s / ~50K (ceiling seen in standalone tests); decode_frac = mean running per
  decode rank / (64/16).
- C_prefill = 64 / prefill_util * 0.8 ; C_decode = 16 * 8 / (decode_frac * ... ) i.e. decode slots 128 at 8/rank.
- Choose C = min(C_prefill, 256) rounded to a multiple of 16, but at least 128. (vLLM's next point is C=264 on 40 GPUs.)
Settings for that run (override overrides/endpoints-1p8-fullstack-1d16-dspark-cHI.yaml, copy of the c64 one with):
- conc: C; duration 3600; name_suffix -1p-fullstack-dspark-nolmc-c<C>
- prefill env ATOM_PP_STATE_CHECKPOINT_SLOTS: max(250, 2*C) (demotion stays on); max-num-seqs: C (prefill)
- decode: if C/16 > 8 per rank is possible (C > 128): max-num-seqs 16 and max-num-batched-tokens 128 (MegaMoE capacity
  must be a power of two >= seqs*5); else keep 8 / 64.
- Launch: PREFILL/DECODE as above, SYNTHETIC_AL=golden GSM8K_N=0 PREFILL_GATE=1 CLIENT=1, PREFILL_OVERLAY=src/overlay-k31-prefill-dspark-full,
  PREFILL_GEMM=src/gemm-k31-prefill/v3, PREFILL_MOE=src/moe-k31-prefill/offsite, DECODE_AITER=src/aiter-megamoe-decode-v3,
  via driver/launch.sh; then queue driver/snapshot_loop.sh on p0. If a decode setting change makes startup fail, fall back to
  8/64 and C=128.

## Step 3 — if the burst node (235) is lost or P/D can't run: kernel work on 040 + 078
Pending items (notes/KERNEL_WORK_SCOPE_2026-12-08.md, notes/MOE_ONEPASS_STAGE1_2026-12-08.md):
1. One-pass MoE stage-1 192-row follow-up: `scratch/upstream/moe-onepass/work/scripts/final.sh` (resumable).
2. Quick tuning D2/D3/P4 (bf16 + fp8 GEMM tables for decode and prefill shapes; G9 method; src/gemm-k31-*).
3. D1 decode tiny-kernel fusion (scoping + first fusion), P1 MoE stage-2 analysis.
Also after the high-C run ends (if time remains before ~04:15): use the nodes for items 1-2.

## Step 4 — make everything reproducible (do during the runs; login-node-light git work only)
- Workspace /shared_nfs/rbrugaro/infx_k31_atom: init a git repo (driver/, overrides/, notes/, src/**/mounts.env, BASE_MD5,
  SOURCE*, CSV tables, tools) — exclude runs/, scratch/ build outputs, large binaries, image tars.
- All ATOM/aiter branches (scratch/ep-main-pp-*, atom/, aiter/, scratch/upstream/*): ensure committed; write git bundles of
  every infx/* and k31-* branch into /shared_nfs/rbrugaro/infx_k31_atom/bundles/ and an index (branch -> SHA -> overlay).
- No pushes (endpoints-derived code must not be published without the user's decision).

## Status log
- 00:35 plan written; cron 7010f4c9 every 10 min.
- 00:37 Step 4 done: workspace repo (/shared_nfs/rbrugaro/infx_k31_atom, commit 88a219d, .gitignore excludes runs/scratch/
  binaries); bundles in bundles/ (atom-infx: 10 infx/* branches; aiter-megamoe incremental; aiter-onepass) + INDEX.md;
  InferenceX recipe committed locally on rbrugaro/kimik31-atom-pd-agentx (77470b0a8). All worktrees clean. No pushes.
- 00:37 Step 2 prepared: C=128 chosen for the first high-C point (C=64: prefill mean ~20K tok/s of ~50K, busy 81% of
  samples; decode ranks hit the 8-seq cap). Override overrides/endpoints-1p8-fullstack-1d16-dspark-c128.yaml (prefill
  max-num-seqs 128, checkpoint slots 256; decode 16 seqs/rank, MNBT 128, graphs [1,2,4,8,16]); dry-render checked.
  If C=128 is healthy and time remains (>~95 min before 04:15), run C=192 or 256 next per its prefill utilisation.
- 00:42 C=64 full-stack 1h DONE (runs/20261208T2317Z_k31-fullstack-c64-1h): 7,119 requests, 0 errors; output 1,952 tok/s
  (81.3 tok/s/GPU, total 10,460 tok/s/GPU); TTFT p50 2.98 s, p90 9.6 s, mean 4.55 s; ITL p50 18 ms, p90 20 ms.
  vs 06:07 Store run (same C, synthetic AL): 1,521 tok/s, TTFT p50 7.1 s mean 13.5 s, ITL 21 ms -> +28% output, TTFT -66%.
  Dashboard: runs/20261208T2317Z_k31-fullstack-c64-1h/dashboard_final.png
- 00:43 C=128 run launched (runs/20261209T0043Z_k31-fullstack-c128-1h), no GSM8K, synthetic AL.
- 00:44 check-in: C=128 servers starting, all 3 nodes/runners alive, no errors.
- 00:56 check-in: C=128 servers up, gate passed 00:55, AgentX warmup started (1,422 warmup requests; measured hour starts after warmup, ~01:15-01:20 -> ends ~02:20). Next high-C run would need ~1h40 -> only if launched by ~02:30 (allocations end ~04:15).
- 01:06 check-in: C=128 warmup slow (260/1,422 after 10.5 min): prefill saturated at ~54K tok/s, 155 waiting, prefix hit 8.6% (first turns, cold). Projected warmup end ~01:50, measured hour to ~02:50 -> no time for another P/D run after it (allocations end ~04:15); after C=128 use 040+078 for kernel items (Step 3).
- 01:16 check-in: C=128 warmup 455/1,422 at 20.5 min (~20 req/min, prefill saturated 54K tok/s, 132 waiting, 0 errors). Warmup ETA ~02:05, measured hour to ~03:05.
- 01:26 check-in: C=128 warmup accelerated (1,178/1,422 at 30.5 min; continuation turns hit the cache). Measured hour should start ~01:30 -> ends ~02:30. A second high-C run (~1h40) could just fit if launched by ~02:35; decide at the end from prefill utilisation.
- 01:36 check-in: C=128 measured hour started 01:29:24 (warmup 34 min) -> ends ~02:30. First 7 min: prefill ~36.7K tok/s with ~36 waiting (prefill-bound again at C=128), decode 1.9 running/rank (max 6), ~1.9K gen tok/s total. Decision: no higher-C P/D run after this (prefill already near saturation; a run needs ~1h45 incl. warmup and allocations end ~04:15). After C=128: Step 3 kernel work on 040+078 (+235).
- 01:40 Step 3 pre-arranged for ~02:32 (after C=128 ends + stop): 040 -> one-pass 192-row follow-up (final.sh); 078 -> D2/D3/P4 GEMM tuning (decode bf16 drafter GEMMs first); 235 -> D1 decode fusion scoping + first fusion. Each agent waits for 'client exit' + no serving containers, and cleans up by 04:05. My job at ~02:30: stop the C=128 run (driver/stop.sh), final dashboard, results into this log, message the user.
- 01:46 check-in: C=128 measured hour 17 min in, healthy, no errors; 3 nodes held.
- 01:56 check-in: C=128 27 min into measured hour, healthy.
- 02:06 check-in: C=128 measured hour ~37 min in, healthy.
- 02:16 check-in: C=128 ~47 min into measured hour, healthy.
- 02:32 C=128 full-stack 1h DONE (runs/20261209T0043Z_k31-fullstack-c128-1h), 0 errors but WORSE than C=64:
  3,874 requests; output 1,023 tok/s (42.6 tok/s/GPU); TTFT p50 120 s, p90 453 s, mean 173 s; ITL p50 15 ms.
  Cause: the single PP8 prefill's caches overflow at C=128 -> prefix-cached at first schedule fell to 55% (C=64: 90%),
  computed tokens 279M (43% of prompt), prefill saturated at ~49K tok/s with up to 246 waiting. Checkpoint store full
  (256 used, 4,125 evicted, 1,527 orphaned; lost-to-checkpoint mean 8.6%, max 53%), 1.73M KV blocks evicted.
  Decode fine (KV load 0.16 s, decode KV peak 22%). => this 24-GPU layout's sweet spot is C~64-96; higher C needs more
  prefill cache capacity (2nd prefill node or more checkpoint slots + KV), not more decode.
  Dashboard: runs/20261209T0043Z_k31-fullstack-c128-1h/dashboard_final.png
- 02:33 nodes released to Step 3 agents (040 one-pass, 078 GEMM tuning, 235 D1 fusion).
- 02:36 check-in: all 3 nodes busy with Step 3 (040 onepass-final3, 078 G9 decode/prefill bf16+fp8 jobs, 235 D1 trace/microbench).
- 02:47 040: one-pass t192 done (-12.8% stage 1 @8192 uniform but +31% skewed; _ps stays the serving choice; overlay src/moe-k31-prefill/onepass_t192 not for serving). 040 -> P1 MoE stage-2 analysis + routing-capture method (same agent).
- 02:39 235: D1 done (tiny-kernel pool really ~1.5-2 ms/step, not 7; C2 KDA f_a strided committed: ATOM 585d8f107 + aiter 79c10df41, -0.15 ms/step, bitwise; C1 dropped). 235 -> C9a eager-tail fusion (same agent) until 04:05.
- 02:46 check-in: 078 busy (G9 decode/prefill tuning); 040 (P1 MoE stage 2) and 235 (C9a) just reassigned — agents preparing, no job running yet; recheck next time. CPU-offload research agent started (desk only).
- 02:48 040: P1 done (stage 2 latency-bound; only _sp801 tile order helps: -1.3% fused_moe, bitwise, no code; routing-capture overlay ready in src/moe-k31-prefill/routing_capture/). 040 -> offsite table + _sp801 packaging, then P2 KDA kernels, until 04:05.
- 02:51 235: C9a fused ring prep committed (8c6abd73b; 306 -> 19 us/step, exact); draft_kv_ring capture needs 2-node decode. 235 -> package decode D1 overlay + aiter strided overlay for the next full run, then P6 HtoD copies.
- 02:53 CPU-offload research done (notes/CPU_OFFLOAD_OPTIONS_2026-12-09.md): LMCache stall likely = ROCm userptr page-migration queue eviction; fix GTT via HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0. E1 one-node pinned-stall probe (gtt vs default, 15 min/arm) started on 235: /shared_nfs/rbrugaro/infx_k31_atom/runs/20261209T0253Z_pinned-stall-probe-235
- 02:56 check-in: 078 GEMM tuning running; 235 E1 probe running; 040 between tasks (agent on _sp801 table + P2) — recheck.
- 03:06 040: _sp801 MoE table (src/moe-k31-prefill/offsite_sp801, -1.1..-1.6%, bitwise) + KDA conv1d tile 32x512 (-24% conv1d, bitwise; ATOM f33686fe1). Packaged: overlay src/overlay-k31-prefill-dspark-full2 (base verified), fullstack override env ATOM_CAUSAL_CONV1D_TILE=32x512, launcher defaults -> full2 + offsite_sp801. 040 -> P5 AttnRes until 04:05.
- 03:06 check-in: 078 GEMM jobs finished at 03:02 (agent packaging/reporting); 040 starting P5; 235 E1 probe running.
- 03:09 040: P5 AttnRes done (bandwidth-bound, nothing committed). 040 -> prefill-only chunk A/B 8192 vs 15872 with the full stack: /shared_nfs/rbrugaro/infx_k31_atom/runs/20261209T0309Z_chunk-ab-040
- 03:11 078: D2/D3/P4 tables done (src/gemm-k31-decode: 11 bf16 + 6 fp8 rows; src/gemm-k31-prefill/bf16: 10 rows) and wired (DECODE_GEMM / PREFILL_GEMM_BF16 hooks, launch_fullstack defaults). 078 -> P7 layer-0 large-M repro + fix search until 04:05.
- 03:16 check-in: all 3 busy (040 chunk A/B 8192 done -> 15872 arm starting; 078 P7; 235 E1 probe gtt arm no stalls so far).
- 03:18 G9 v3 crashes 16K chunks at M>=15888 (layer-0 67584x7168 falls back to the 8wave FlyDSL row); v3_1 adds 4 safe rows -> launcher default now v3_1 (mounts.env created). Running chunk A/B uses 15872 < 15888, unaffected.
- 03:26 chunk A/B: 8192 -> 54.4K (100K prompts) / 54.7K (30K); 15872 -> 35.0K / 55.6K. The 16K 100K arm has p50 latency lower but total time 68.5 s vs 44 s (tail: likely first-use FlyDSL compiles at new M). Re-running the 16K 100K bench 3x on a fresh server (040) to separate warmup from steady state.
- 03:26 078 idle -> second pinned-stall probe (gtt vs default, 12 min/arm) to confirm across nodes: /shared_nfs/rbrugaro/infx_k31_atom/runs/20261209T0326Z_pinned-stall-probe-078
- 03:28 P7 done: default CK kernel silently corrupts rows for non-128-aligned M in 15873..16383 (32-bit offset wrap); FlyDSL 8-wave raises at M>=15888; v3_1 (4 rows, 160x192x128 FlyDSL) correct + 1.23-1.47x; issue draft + repro in src/gemm-k31-prefill/p7/ (not filed).
- 03:37 16K repeat (fresh server, 100K prompts x24): rep1 34.7K (first-use compiles), rep2 58.2K, rep3 58.1K tok/s -> steady 16K ~+7% over the single 8K run (54.4K); 8K repeat x3 queued on 040 for a fair comparison.
- 03:37 E1 pinned-stall probe on 235 CONFIRMS the root cause: default pinned allocation -> GPUs on NUMA 1 (ranks 5, 7) had
  d2h stalls up to 33 s / 23 s (31 and 15 ops > 1 s) and 282-420 s allocations; GTT (HSA_USERPTR_FOR_PAGED_MEM=0
  HSA_SVM_FOR_PAGED_MEM=0): 0 ops > 1 s on all 8 ranks, max d2h 1.6 ms, ~25 s per 96 GiB. -> LMCache/host tier with GTT
  memory is the next P/D experiment (E2 in notes/CPU_OFFLOAD_OPTIONS_2026-12-09.md). Data: runs/20261209T0253Z_pinned-stall-probe-235.
- 03:37 D1 packaged (overlay-k31-decode-dspark-d1 27 files + aiter-d1-strided, bases verified on 235) and added to the full-stack config (DECODE_OVERLAY/DECODE_EXTRA_AITER defaults, decode env ATOM_K3_KDA_F_A_STRIDED=1 ATOM_K3_DSPARK_FUSED_RING_PREP=1); P6 one-upload fix committed (f836af126) but experimental (no gain on 1 GPU). 235 left idle for the last ~25 min (nothing that fits); 040 8K repeat, 078 probe still running.
- 03:46 8K repeat: rep1 45.6K (first-use), rep2 54.4K, rep3 54.3K -> steady 8K 54.3K vs 16K 58.1K tok/s (100K prompts): 16K chunks +7% steady (needs G9 v3_1 for M>15887; first-use compiles cost one slow pass). 040 idle for the last ~30 min; 078 probe GTT arm clean so far.
