# Next run, prefill side: Kimi-K3.1-Pro FP4 ATOM P/D, 1P TP8/DCP8 + 2D, AgentX C=64, MI355X (2026-12-12)

Desk work, written before nodes return (~15:30 UTC). Tags: [R] read in source (file:line; ATOM paths are relative to the
tree named), [M] measured in logs/traces, [I] inferred. Baseline is D1b (`runs/20261212T0121Z_k31-tp8dcp8-c64-d1bdiag-1h`,
prefill tree `src/atom-k31-tp8-prefill-r5`, argv `prefill0/command.txt`, env `prefill0/container.env`).

## Recommendation

| # | item | next run? | exact change on top of D1b's prefill | expected | risk | validation before the run |
|---|---|---|---|---|---|---|
| 1 | 16K prefill budget | **yes** | `--max-num-batched-tokens 16384`, `ATOM_SCHED_PARTIAL_RESERVE_TOKENS=8192` (from 4096) | −1 to −16 % prefill busy, **~−8 % expected** (≈ −200 to −260 s/h). It hinges on how much cheaper a 16K step is per token in P/D | KV in HBM about −10 % (−3.5 GB/rank); short requests that share a 16K step +0.25-0.3 s TTFT; bigger DCP all-gathers in a run that still has the open `_ALLGATHER_BASE` stall | `validate.sh` arm `on16k` (correctness, memory, step cost); the gain can only be seen in P/D |
| 2 | compile / graphs | **no change to graphs.** Add one env | keep `--enforce-eager` (it does not turn off compile); add `HSA_NO_SCRATCH_RECLAIM=1` (the standalone and the decodes have it, the P/D prefill does not) | 0 from graphs. The env effect is not measured [I] | low | GSM8K in `validate.sh` (the solo planner always sets it) |
| 3a | #4372 `ATOM_SCHED_ANCHOR_TIER_CHUNK` (ported, resolves through `multi`) | **no** (no-op on this layout) | none. If set, it only logs "anchors are on its grid already" | 0: block 128 × DCP 8 = 1,024-token hash block = LMCache's chunk, so the anchor is already on the tier grid | none | CPU tests (done) |
| 3b | #4372 `ATOM_SCHED_RETAIN_WAITING_PREFIX` | **yes**, if `validate.sh` passes | tree `src/atom-k31-tp8-prefill-r6-4372`, `ATOM_SCHED_RETAIN_WAITING_PREFIX=1` | Together with 3c: part of the 2.61M tokens/h "lost-to-checkpoint", ≈ 0.8-1.8M tokens/h recovered, −1.5 to −3.5 % prefill compute [I] | low: it only changes eviction order; about 1 ms of host time per queue change | `validate.sh` arms `on` / `off` (GSM8K 400, load phase) |
| 3c | #4372 `ATOM_SCHED_DROP_SUPERSEDED_CKPT` | **yes**, with 3b | `ATOM_SCHED_DROP_SUPERSEDED_CKPT=1` | (see 3b) fewer evicted and orphaned HBM checkpoints (D1b: 5,797 evicted and 1,416 orphaned for 7,422 kept) | identical or forked prompts can lose a fallback anchor. That costs perf only; the output is unchanged | as 3b. Watch `checkpoints_superseded` |
| 4 | #4335 | already in r5; **no update** | keep the D1b env (`AGE_S=120`, `RESERVE` → 8192 with item 1) | 0 from the PR head's 4 newer commits: all are inert in this config | none | none |

Next-run prefill, if `validate.sh` passes:
- tree `src/atom-k31-tp8-prefill-r6-4372` (`01d8d8a5a`, branch `infx/k31-tp8dcp8-prefill-r6-4372`);
- the D1b argv with `--max-num-batched-tokens 16384`;
- the D1b env plus `ATOM_SCHED_PARTIAL_RESERVE_TOKENS=8192 ATOM_SCHED_RETAIN_WAITING_PREFIX=1 ATOM_SCHED_DROP_SUPERSEDED_CKPT=1 HSA_NO_SCRATCH_RECLAIM=1`;
- overlay, GEMM tables and connector unchanged.

Not on node 240 (`notes/D1_GAP_ANALYSIS_2026-12-12.md` §1.5). Add that note's flight recorder (`TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1`), because a 16K step makes the DCP gathers larger.

Fallback, if `on16k` fails or the P/D run stalls:
- the same run at `--max-num-batched-tokens 8192`, reserve 4096 (items 3b/3c/2 only);
- if r6 fails validation: r5 with `HSA_NO_SCRATCH_RECLAIM=1` (and 16K if `on16k` passed on r5).

Order on the node (~1.5 h; one node, one arm at a time, from the login node):
1. CPU unit tests: done, `runs/20261212T0536Z_prefill-r6-unit`, PASS.
2. `RUNNER=<role> IP=<ip> setsid nohup bash notes/tp8dcp8/prefill_r6/validate.sh > runs/prefill_r6_validate.log 2>&1 &`
   - arms `on`, `off`, `on16k`;
   - results in `runs/prefill_r6_validate_compare_<UTC>.txt`.

---

## 1. Prefill budget 16,384 (or 18,432) instead of 8,192

### Support in ATOM TP8/DCP8

- **Flags.**
  - Only `--max-num-batched-tokens` matters. r5's default is already 16,384 [R `atom/config.py:2375`].
  - `long_prefill_token_threshold` is 0 (no clamp) [R `config.py:2376`; M D1b "Engine kwargs"].
  - Dynamic chunking is off. The chunk grid is 128 [R `dynamic_chunking.py:29,79-81`].
- **Warm-up.** Warm-up and memory profiling run at the budget, so a 16K step cannot OOM later. It only leaves less KV [M mbt16k log].
- **MLA under DCP.**
  - The sparse prefill takes up to 32,768 q rows [R `dcp_utils.py:164,188`; `attention_mla.py:2876`].
  - `attn_prefill_chunk_size` is fixed at 16,384 [R `config.py:2377`]. At 18,432 the cached-prefix path would start to split [R `aiter_mla.py:2574-2576`]. **Use 16,384, not vLLM's 18,432.**
- **DSA indexer.** The logits workspace runs in bands under a 2 GiB budget, so a larger M adds bands and never fails [R `sparse_indexer_chunk.py:74-83`]. KDA/ReplaySSM: no M limit found [R].
- **Row-tail collectives at M = 16,384.** Every path falls back, without error, to the next one (ca → nccl) when a size does not fit.

  | path | limit [R] | at 16,384 [I] |
  |---|---|---|
  | fly INT8 RS `_fly_rs_fits` (`tp_row_comm.py:306-314`, `ATOM_K3_ROW_TAIL_MAX_BYTES` 256 MiB, `envs.py:1373-1377`) | ≤ 256 MiB | [16384, 7168] bf16 = 224 MiB, OK. At 18,432: 252 MiB, 4 MiB margin |
  | ca all-gather (`FLY_AG_CA`) | 64 MiB per rank | 29 MB, OK |
  | `AG_GROUPED` all_gatherv | 16.78 MB total | FP8 MoE input 14.7 MB, OK (18,432: 16.5 MB) |
  | TP all-reduce | > 64 MiB goes to RCCL already at 8K | unchanged |

- **GEMM/MoE tables.**
  - The prefill mounts `src/gemm-k31-tp8dcp8-prefill`. Its rows are keyed at M ≤ 8,192 [R csv].
  - At 16K the earlier `mbt16k` run logged untuned misses for:
    - bf16 N=2272 K=7168 (likely the replicated `fused_qkv_a`);
    - bf16 N=1536 K=128 (`f_b_proj`);
    - fp8 4096×1536 (indexer `wq_b`).

    These fall back to default kernels [M `runs/20261210T0435Z_k31-tp8dcp8-solo-mbt16k`]. Tables were measured at ≤ 0.5 % [M `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md`].
  - No fused-MoE misses.
  - The PP8 G9 v3_1 problem (M > 15,887 on 67,584×7,168) cannot occur under TP8. N per rank is 8,448, and 18,432 × 8,448 × 2 stays far below 2³¹ [I]. TP8/DCP8 needs no v3_1-style table.
  - Optional: tune those three shapes at M = 16,384.
- **Memory.** In mbt16k, `available_for_kv` went 35.93 → 31.76 GB at 16K [M]. Expect 36.09 → ~32.6 GB/rank for the D1b argv [I]. That is about −10 % HBM prefix capacity, against an HBM hit of 89.6 % today.

### Gain, from the D1b hour

Replay: `notes/tp8dcp8/prefill_r6/mbt16k_sim.py` on the D1b `STEP-PROF` / "Scheduled prefill batch" lines, 01:34-02:22 (minutes 5-53) [M]:

| step size | steps | share of steps | time | mean step |
|---|---:|---:|---:|---:|
| < 1,500 tokens | 424 | 6.3 % | 116 s | 275 ms for 898 tok |
| 1,500-4,095 | 784 | 11.7 % | 227 s | 290 ms for 2,612 tok |
| 4,096-7,935 | 662 | 9.9 % | 261 s | 394 ms |
| ≥ 7,936 (budget-bound) | 4,820 | 72.0 % | 1,851 s | 384 ms for 8,163 tok |
| total | 6,690 | | busy 2,456 s of 2,880 (85 %) | |

- **Small steps are queue-bound, not budget-bound.**
  - Of 1,214 small steps, 641 follow ≥ 30 ms of idle, and only 86 come straight after a full step [M].
  - A bigger budget does not merge them. The ~240-300 ms host floor per step stays on them.
- **What merges.**
  - Budget-bound steps fall from 4,820 to about 2,460 steps of ≥ 12K.
  - The total goes 6,690 → 4,170, with the merge rule "after any full step" [M replay].
- **Per-token cost of a 16K step relative to an 8K step (r) decides the gain.**

  | r (16K vs 8K step, per token) | saved | per hour |
  |---|---:|---:|
  | 1.0 (the solo measurement) | 1.4 % of busy | ~44 s/h |
  | **0.9 (expected in P/D)** | **8.5 %** | **~262 s/h** |
  | 0.8 | 15.6 % | ~479 s/h |

  - In the solo run, r = 1.0: a 16K step took 802-848 ms against 396-418 ms per 8K step [M `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md` §1.3, line 341].
  - In P/D, an 8K step carries +7.1 µs/token of collective wait from host pacing and +2.6 idle (56.2 vs 37.5 µs/token, D1 note §2.3) [M]. A ~0.7 s GPU step on a ~0.3 s host hides most of it, so r ≈ 0.85-0.9 [I].
  - Busy would go 85 % → ~78 % (vLLM 76 %). Queueing ρ/(1−ρ) would go 5.8 → 3.5 [I].
  - **18,432 adds only +0.2 %** in every scenario [M replay], and it crosses the 16,384 attention chunk. So use 16,384.
- **Only P/D can confirm it.** The solo `on16k` arm checks correctness, memory and that a 16K step costs no more per token than two 8K steps. It cannot show the P/D host-pacing gain.

### TTFT of short requests (they share steps)

- 44 % of full steps (2,096) also carry a request with ≤ 4K new tokens. Those steps average 461 ms [M]. At 16K they would take ~0.7 s, so such a request pays ~+0.25-0.3 s [I]. That is partly offset by a shorter queue.
- vLLM's steps are ~0.82 s too (818 ms mean, D1 note §2.3). Its chunk ends at the next 10,240-token boundary, which leaves ~44 % of the budget to other requests (vLLM note Q1 §1.2).
- The #4335 reserve has to scale with the budget.
  - `_partial_reserve_tokens` [R r5 `scheduler.py:1851-1906`] reserves the *whole* prefills of waiting heads up to the cap.
  - With the cap at 8,192 under a 16K budget, a running long prefill still gets ≥ 8,192 a step (today's chunk, so long prompts do not regress).
  - Up to 8K of short heads finish in the same step. That is vLLM's 0.5 share in effect.
  - When nobody waits, the reserve is 0 and the partial takes 16K. Keep `AGE_S=120` so the run changes one admission knob.

---

## 2. Prefill compile and graphs

### Why the P/D prefill runs `--enforce-eager`

- The flag was never set for a reason in this workspace. `git log -S` finds no `enforce-eager` / `enforce_eager` in `driver/`, `overrides/` or `runs/*/local_override.yaml` [R].
- It is inherited from the base InferenceX recipe:
  - `inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/atom/mi355x-fp4/agentx/disagg-variants.yaml:89-90` sets `# ATOM requires eager execution for pipeline_parallel_size > 1.` / `enforce-eager: true` next to `pipeline-parallel-size: 8` [R].
  - `override_1p3d_tp8_c48` (`:162-176`) drops PP but not the flag [R]. So it is a **PP8 leftover**.
- The PP constraint is real only for PP. `model_runner.py:1829` asserts that PP > 1 needs eager (the forward_vars ring) [R r5]. Every ATOM P/D prefill so far ran with the flag [M `runs/*/prefill0/command.txt`].

### Level 3 in P/D: already on

- `--level` defaults to 3 and `--cudagraph-mode` to FULL [R `arg_utils.py:169-171,404`]. `enforce_eager` only gates graph capture and replay [R `engine_core.py:286`, `forward_context.py:333`].
- The D1b prefill log shows `Dynamo bytecode transform time: 3.72 s` and "Compiling a graph for dynamic shape" [M `prefill0/server.log` 01:25]. So **the P/D prefill already runs torch.compile level 3**.
- A prefill step never replays a graph in either mode: `replayable = req_graphs and not is_prefill and on_ladder` [R `forward_context.py:339`]. FULL captures decode buckets only.
- The eager vs graphs A/B was already measured on 12-10 [M `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md:40-62`]:

  | | eager | graphs |
  |---|---:|---:|
  | GPU span per 8K step | 397.7 ms | 396.2 ms |
  | kernels per step | 4,483 | 4,477 |
  | norm/elementwise | 16.1 ms | 16.2 ms |

  The verdict there was "≤ 1 % for prefill".
- **So D1 note §2.3 item 2 and ranked fix #2 ("drop `--enforce-eager`, ~−6 %") point at the wrong cause.**
  - Single-request 8K steps issue the same number of HIP calls in P/D and in the r5 standalone: 14.5-14.6K against 14.4-14.9K [M `analysis/host_bound.log`].
  - The host takes 276-310 ms against 244-262 ms. So each call is slower in P/D (connector and offload threads, NUMA [I]); the launch count is the same.
- The env differs between the r5-all standalone (37.5-38.9 µs/token) and the D1b prefill by `HSA_NO_SCRATCH_RECLAIM=1` and `ATOM_SPEC_LOSSLESS_SAMPLING=1` only [M container.env diff]. The solo planner adds the first (`notes/tp8dcp8/validate/solo_prefill_plan.py:50`), and the decodes run it. **Add `HSA_NO_SCRATCH_RECLAIM=1` to the P/D prefill.** Its effect is not measured.
- Cost of dropping eager anyway [M r5-all log]:
  - 16 decode graph sizes took 68.7 s to capture and a 0.41 GB pool;
  - KV goes 36.09 → 35.76 GB (−1 %).
  - If tried, use `--cudagraph-capture-sizes [1]`. The producer's missing-shape path (`_producer_graph_shapes`, `model_runner.py:4569-4585`) has never run in our P/D.

### ATOM prefill token graphs

- They are present in r5, not only in decode-r2c [R]:
  - `region_graph.py:299`;
  - `forward_context._pad_to_token_graph`;
  - `model_runner._record_tr_graphs` (`:5333-5375`), with sizes from `ATOM_TOKEN_GRAPH_SIZES` (default 256-3072, `envs.py:889`);
  - `Scheduler(prefill_token_graphs=...)` (`engine_core.py:317`);
  - Kimi's `split_prefill_recording=True` (`models/kimi_k3/model.py:1168-1171`).
- They need `--cudagraph-mode TR_HYBRID|FULL_AND_TR_HYBRID` without eager, DP = 1, and every target MLA layer to pass `prefill_split_supported()` [R `attention_mla.py:3549-3562`, `kimi_mla_gdn_attn.py:1051-1089`]:
  - not sparse;
  - Identity `o_proj`;
  - no PCP;
  - no Triton GEMM.
- **Blocked for K3.1:**
  - Every K3.1 MLA layer is sparse (DSA indexer, `is_sparse_mla`, `attention_mla.py:919`). The builder says so: "no model on this builder with a sparse MLA layer records: Kimi-K3.1 … a replay would attend with a stale top-k" [R].
  - ATOM #4297 (open, PP TP1) uses the same gate, so it does not unblock this [R `notes/tp8dcp8/d1gap/up/pr_ATOM_4297.json`].
  - Unblocking needs the DSA indexer and the DCP8 sparse prefill core as eager regions. Effort L.
  - Row-tail flags are not the blocker: the row tail engages at ≥ 4,096 tokens, above every bucket [I].

### vLLM

- Its prefill asked for FULL_AND_PIECEWISE but fell back to FULL_DECODE_ONLY, which captures nothing on a prefill. The log has "torch.compile is turned on, but the model … does not support it" [M vLLM `prefill0/server.log` 02:16:26, `vllm.py:3905`].
  - Kimi-K3.1 has no `@support_torch_compile` in vLLM.
  - `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, so no breakable graphs either [R `config/vllm.py:133-153`, `config/compilation.py:1608-1621`].
  - Hence 0 `hipGraphLaunch`.
- Inductor compiled only `dspark_head`: 16 "Compiling a graph" lines = 2 ranges × 8 ranks [M]. The fusion passes (`fuse_norm_quant`, `fuse_act_quant`, `fuse_allreduce_rms`, …) never touch the backbone.
- vLLM's 1.28 µs/token norm/elementwise comes from hand-fused kernels (amd_kernels, aiter ops, MegaMoE), not from compile mode 3 [I from the kernel names in the D1 traces].
- **vLLM's small steps would not hit graphs either**, and its traced steps were 10.0-18.2K tokens anyway [M `analysis/vp_rank0_steps.json`].
- Kernels per step are similar: vLLM 5.0-6.5K for 10-18K tokens, ATOM ~4.5K for 8K [M]. vLLM spreads its per-step floor over 2.2× more tokens, which is item 1.

### Config

- **Primary:** the D1b argv as is (`--enforce-eager` stays; it is a no-op for prefill) plus `HSA_NO_SCRATCH_RECLAIM=1`.
- **Fallback, for completeness only:** drop `--enforce-eager` and add `--cudagraph-mode FULL --cudagraph-capture-sizes [1]`. Expect ±1 % and +5-10 s startup [I].
- Do not use TR_HYBRID: it records nothing for K3.1.
- **Where the host floor really is** (D1 §2.5 #3/#6), not for the next run:
  - per-GPU NUMA binding (#2381);
  - moving the connector and offload threads off the engine cores;
  - fewer HIP calls per step on small steps.

---

## 3. ROCm/ATOM #4372 port (tree `src/atom-k31-tp8-prefill-r6-4372`)

- **Source.** PR #4372 (open, head `5c38a6cc3`, base `f2d991dfc9`), fetched with curl from api.github.com: `pulls/4372`, `/files`, `/commits`. Copies are in `scratch/next_run_prefill/pr4372/`.
- **Tree.** Branch `infx/k31-tp8dcp8-prefill-r6-4372`, a worktree of `atom/`, off r5's HEAD `e02a7da1f`. Three commits, all flags default off:

  | commit | item | notes |
  |---|---|---|
  | `a436b4dde` | `ATOM_SCHED_ANCHOR_TIER_CHUNK` | the PR's anchor and demand floor, plus `Scheduler._tier_chunk_tokens` |
  | `675111b64` | `ATOM_SCHED_RETAIN_WAITING_PREFIX` | the PR as is |
  | `01d8d8a5a` | `ATOM_SCHED_DROP_SUPERSEDED_CKPT` | the PR as is |

  - `_tier_chunk_tokens` unwraps the `multi` composite's offload sub (`_prefetch_tier`) and the shell's `_impl`. #4372 read `connector.chunk_size` / `connector._impl.chunk_size`. Under `multi` (mooncake + lmcache_offload), `MultiConnectorScheduler.chunk_size` forwards to the offload *shell*, which reads 0 [R `multi_connector.py:438-440`]. So the PR warned and floored nothing.
  - The pool, block-manager and checkpoint hunks applied cleanly. The scheduler `__init__` hunk was re-placed after r5's #4335 fields.
  - **Not ported: `ATOM_SCHED_SAVE_PENDING_CKPT`.** It only acts in the LMCache MP native-state scheduler. Our prefill runs the in-process `lmcache_offload` under `multi`.
- **CPU tests: `runs/20261212T0536Z_prefill-r6-unit` (`notes/tp8dcp8/prefill_r6/unit_tests.sh`; CPU-torch venv `/shared_nfs/rbrugaro/venvs/atomcpu`; login node, nice'd).**
  - The new files pass, 54 tests:
    - `tests/test_anchor_tier_chunk.py`: the PR's anchor tests plus 4 for `multi`. The composite reads 0 (what #4372 saw), the helper resolves 8 through it, the scheduler floors under it, and a chunk equal to the hash block floors nothing.
    - `tests/test_queue_retention.py`;
    - `tests/test_superseded_checkpoints.py`.
  - 17 related test files: 1,547 passed, with the same 22 errors on r6 and r5. All 22 are in `test_kda_midstep_checkpoints.py` and pre-existing.
  - With all three flags exported over 14 of those files: 1,317 passed, 1 failed. The failure is `test_state_checkpoint.py::…::test_a_third_turn_falls_back_two_turns_without_the_margin[0]`, the trade the PR documents: with a template that re-renders its generation-prompt tail and margin 0, DROP removes the older fallback anchor. For Kimi this matters only if K3.1's template re-renders the previous turn's tail, which is unverified [I]. The AgentX hit rate in the `on` arm tells.
  - black and ruff are clean on the changed files.

### What each flag is worth on this layout

- **`ANCHOR_TIER_CHUNK`: 0, so leave it off.**
  - The prompt-end anchor is placed on `hash_block_size` boundaries [R r5 `block_manager.py:3125-3150`]. Under DCP the hash block is `block_size × dcp` = 128 × 8 = 1,024 tokens [R `block_manager.py:252`, `prefix_hash.py:17-19`], equal to LMCache's 1,024-token chunk [M D1b "LMCache offload worker … chunk=1024"].
  - The floor `end -= end % chunk` applies only when `chunk > hash_block_size` [R `block_manager.py:3176-3182`], so it is a no-op.
  - r5 also already resolves the joint-load chunk through `multi` from config (`state_tier_chunk_tokens` → `_offload_connector` unwraps `multi`, `state_offload.py:922-933, 962-988`). That covers the joint path, which exists without #4372.
  - **So the vLLM note's top cache fix ("≤ 3.85M tokens/h from putting the anchor on the chunk grid") does not come from this flag.** The anchor is already on the grid.
  - The 3.85M/h `per_req_cache_state_boundary` skip (`hybrid/kimi_k3/connector.py:1013-1029`: LMCache KV above the HBM hit but no state image above it) has another cause. Its mean is 527 tokens a skip, under one chunk [M vLLM note §2.5]. So the HBM resume point or the LMCache hit is often off the 1,024 grid, or the image above it was never stored [I].
  - Open. The next step is a debug log of `(hbm % 1024, lmc − hbm, checkpoint_end_pos)` per skip. Not needed for this run.
- **`RETAIN_WAITING_PREFIX` + `DROP_SUPERSEDED_CKPT`.**
  - They target the HBM side: 2.61M tokens/h of "lost-to-checkpoint" in R11 (KV prefix in HBM, HBM state checkpoint earlier) [M vLLM note §2.5].
  - D1b's checkpoint churn [M `state checkpoints:` at 02:40]: kept 7,557, evicted 5,895, orphaned 1,433, demoted 3,777. DROP frees each superseded anchor (≈ 63 pool blocks on K3.1, PR text) before the LRU reaches it. RETAIN keeps the waiting heads' prefixes and anchors last in eviction order.
  - The PR's own C48 hour (LMCache MP, different harness): GPU / CPU / recomputed 87.9 / 8.9 / 3.2 % vs 64.6 / 32.1 / 3.3 %. GPU hits replaced tier loads, not compute, and throughput was +0.4 %.
  - Our HBM hit is already 89.6 % [M], so expect a modest gain: 0.8-1.8M tokens/h recovered, −1.5 to −3.5 % prefill compute [I], plus fewer tier loads.
  - Host cost: a re-rank per queue change. At C=64 the queue is ~3 waiting × ~134 hash blocks (137K prompt / 1,024), so ≪ 1 ms [I from the PR's 4 ms at 16K set-aside blocks].
- **Validation, ready to queue: `notes/tp8dcp8/prefill_r6/validate.sh`.** This is the solo TP8/DCP8 prefill bench that `notes/TP8_DCP8_ROWTAIL_GATHERS_2026-12-10.md` §6 used: `notes/tp8dcp8/validate/solo_prefill.sh` → render, `solo_prefill_plan.py`, `serve.sh`, real-AL GSM8K, `prefill_profile_bench.py` phases.
  - `driver/solo_launch.sh` is not usable here. It has no `PREFILL_ATOM_SRC`, GEMM-table or overlay hooks, and it forces `GSM8K_N=0`.
  - Setup: D1b's override (`overrides/nightly-tp8dcp8-1p2d-c64-d1bdiag.yaml`), the P/D argv (`--enforce-eager`, `max-num-seqs 48`), and the CPU tier on (`lmcache_offload` alone). A single node cannot host the Mooncake producer; the CPU tests cover the `multi` lookup.
  - Phases: `warm`, `profile@136K` (8K steps), `load` (16 multi-turn sessions growing 60-200K, 900 s: exercises anchors, supersede and the tier).
  - Arms:
    - `on`: flags on, GSM8K 400 ≥ 0.98;
    - `off`: same session, flags off;
    - `on16k`: `on` + 16,384 + reserve 8,192, GSM8K 100;
    - optional `r5`.
  - It writes `runs/prefill_r6_validate_compare_<UTC>.txt`: verdict, the median full-step ms from STEP-PROF, load new tok/s and mean cached tokens, `available_for_kv`, the anchor line, `checkpoints_superseded`, and Traceback count.
  - Pass:
    - `on` GSM8K ≥ 0.98;
    - 8K step within 1 % of `off`;
    - `load` cached/request ≥ `off`;
    - `checkpoints_superseded` > 0;
    - no Traceback;
    - `on16k`: 16K step ≤ 0.9 × 2 × the 8K step at similar context, or at least ≤ 2 ×.
  - In the P/D run, check on startup that the prefill logs `ATOM_SCHED_ANCHOR_TIER_CHUNK: the tier's 1024-token chunk divides the 1024-token hash block` (only if that flag is set). It proves the `multi` lookup.

---

## 4. #4335 in r5

- **In r5 [R]:**
  - `d0b4c695e` "scheduler: busy decode interval, shortest-first admission, partial-prefill reserve (all off by default)". Its author time, 2026-12-08T16:03:39Z, is that of the PR's first commit `ce7170c0f5`, of which it is the cherry-pick.
  - Envs: `ATOM_PREFILL_DECODE_INTERVAL_BUSY`, `ATOM_SCHED_SHORTEST_FIRST_AGE_S`, `ATOM_SCHED_PARTIAL_RESERVE_TOKENS` (`atom/utils/envs.py:1636-1651`).
  - Scheduler: `scheduler.py:1355-1359` (fields), `:1851-1906` (`_partial_reserve_tokens`), the shortest-first order after it.
  - D1b runs `AGE_S=120`, `RESERVE=4096` [M container.env].
- **PR head `a86927ba47` (open, 7 commits incl. a merge)** adds 4 commits after `ce7170c0f5`. Diffed patch to patch: `scratch/next_run_prefill/pr4335/`, head files vs `git show d0b4c695e`.

  | commit | change | effect in this config |
  |---|---|---|
  | `886848c304` | the busy decode interval counts only admittable waiting requests | inert: `ATOM_PREFILL_DECODE_INTERVAL_BUSY` unset [M] |
  | `497b920649` | the reserve count stops at a head the long-prefill cap would cut; a tier resume is never cut | inert: `long_prefill_token_threshold` 0 [M] |
  | `8767ccf351` | the count skips P/D-gated heads (`admission_ready`) | inert: `admission_ready` returns True unless a request has `chunked_transfer` [R `mooncake_connector.py:951-953`]; D1b has no chunked transfer [M log] |
  | `a86927ba47` | no Phase-1 reserve when the prefill delay holds Phase 2 (`delay_passed`) | inert: `scheduler_delay_factor` 0.0 [M "Engine kwargs"] |
  | `f4c0720816` | docs | — |

- **So r5's #4335 behaves like the PR head here. No update is needed.**
- Neither version is vLLM's admission (vLLM note Q1): the key is HBM-only, the running partials are not ordered, and the reserve is whole-fit. That is the TTFT-tail fix, not in any PR.
- With item 1, raise the reserve to 8,192.

## Files

- Note: `notes/NEXT_RUN_PREFILL_2026-12-12.md`.
- Scripts: `notes/tp8dcp8/prefill_r6/{unit_tests.sh,validate.sh,mbt16k_sim.py}`.
- Unit results: `runs/20261212T0536Z_prefill-r6-unit/`.
- Tree: `src/atom-k31-tp8-prefill-r6-4372` (3 commits, not pushed).
- Scratch: `scratch/next_run_prefill/` (PR JSON, hunk split, sims).
