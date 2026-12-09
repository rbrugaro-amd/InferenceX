# MegaMoEInternode decode latency for Kimi-K3.1 DP16/EP16 on 2 x MI355X (2026-12-08)

Question: why does `--moe-backend mega` (aiter `MegaMoEInternode`, one fused kernel per MoE layer) take about 350 us per
layer, about 33.5 ms of the 63.9 ms decode step, when a rank holds only 5-40 tokens? What would cut it?

Labels: [M] measured here, [Q] read from code, [I] inferred.

## Summary

1. **The kernel cost does not depend on the number of live rows. It depends on the compiled capacity and on the
   number of local experts.** [M] With stock aiter, from 1 to 40 live rows per rank:
   - 349-351 us min (363-368 mean) at `max_tok_per_rank` 256;
   - 258-264 us at 64;
   - 252-261 us at 32.

   Serving builds the op at capacity 256 because ATOM derives it from `--max-num-batched-tokens 256`. The server log
   confirms it: `[MEGA-INTERNODE] built: ... max_tok_per_rank=256 stage1={'tile_group': 4 ...}`. The decode width is
   only 8 seqs x 5 = 40 tokens.
2. **Cheap knob: decode `--max-num-batched-tokens 64`.** It cuts about 90 us/layer, about 8.3 ms/step (-13% of the
   step) [M on the test harness]. The coordinator has put it in the full-stack override, behind a GSM8K gate. The
   section "Is capacity 64 safe for serving?" covers safety and the 32 / 40 alternatives. **No tune-table knob is
   worth more than 10% at capacity 64.** Fanout 2-31, gemm2_bn 128, return chunk 8, tile_group 2, split_local=1 and
   comm_quant none all land within noise or are worse.
3. **Where the about 260 us at capacity 64 goes** (FlyDSL ktrace phase marks, graph replays):
   - about 55 us dispatch before GMM1 can start;
   - about 110 us GMM1;
   - about 55 us GEMM2 tail;
   - about 60 us combine (node reduce, rail return, cross-node reduce).

   **GMM1 and GEMM2 always ran all 56 local experts** (1344 GMM1 jobs = 56 x 24 and 392 GEMM2 units every call, even
   at 1 live row). The unsplit path gives every expert a padded static tile group, so every layer streamed about
   980 MB of FP4 weights per GPU at about 5.8 TB/s.
4. **Kernel fix, done on an upstream-ready aiter branch: skip experts with no routes.** [M] At capacity 64, mean us,
   stock -> new:

   | live load | stock | new | change |
   |---|---|---|---|
   | 1 row/rank | 285 | 187 | -34% |
   | 5 rows/rank, eplb | 290 | 230 | -21% |
   | 5 rows/rank, random | 289 | 216 | -25% |
   | 5 rows on 3 of 16 ranks (the profiled C=64 window) | 284 | 194 | -32% |
   | 5 rows on 8 of 16 ranks | 287 | 204 | -29% |
   | 10 rows/rank, random | 292 | 250 | -14% |
   | 20-64 rows/rank | | | +-1% |

   Once every expert is hit there is nothing to skip.

   All test checks pass. 336 graph replays with routing that changes every call match the MoRI reference row by row
   (worst row relL2 0.029). This is aiter branch `infx/megamoe-internode-decode`, ready for a PR; serving overlay in
   `src/aiter-megamoe-decode/`.
5. **Small-op path (MoRI V1LL dispatch, tuned fused_moe, combine; GPU-driven, atomic-free).** [M] At capacity 64:
   - 1 row/rank: 166/178 us. It beats stock fused, and ties fused with skip-empty (163/187).
   - 5 rows: 262/276 us (equal to stock fused).
   - 10-40 rows: 333-376 us (worse).

   There is no reason to switch paths.
6. **Projected step time.** [C]
   - capacity 64: 63.9 -> about 55.5 ms;
   - plus skip-empty at the profiled light load: about 47 ms;
   - at C=64 steady state with 20+ rows on every rank: about 55 ms.

   What is left is mostly communication latency: about 55 us dispatch and 60-75 us combine. That is the next lever.

**Site issue found on the way.** RDMA rail 2 (ionic_2) between nodes 235 and 078 went down at about 19:45-19:50 UTC.
`ib_write_bw` gives `cqe with error 12`; loopback works on both NICs. All 2-node runs on this pair hang with all 8
rails. Every number after 20:15 UTC ran with `MORI_RDMA_DEVICES` excluding ionic_2, so GPU2 shares ionic_3. That
costs about +14 us at capacity 64 and about +70 us at 256 compared with the 8-rail runs; tables say which they are.

## 1. Setup [M]

- Nodes 235 (10.245.144.201, rank 0) and 078 (10.245.150.155, rank 1), 8 x MI355X each, Pollara VFs, fw 1.117.5-a-196.
- Decode image `infx-k31-atom-decode:main-ar` (aiter 0f8e5c18d, mori 1.2.6.dev20261126, flydsl 0.5.3).
- Serving overlays:
  - `src/aiter-fix` stage1 race fix (later replaced by the branch files);
  - ring shim `src/tools/ringshim3.c` (`RINGSHIM_MODE=lib`);
  - `MORI_EP_DISABLE_RDMA_ATOMICS=1`.
- K3 shape: hidden 3584, inter 3072, 896 experts (56/rank), top-16, a4w4, situv2, comm_quant fp8. This is the same
  MoE shape as K3.1.
- Harness: the image's `op_tests/multigpu_tests/test_megamoe_internode.py`, plus three hooks, at
  `scratch/megamoe/bench/test_megamoe_internode_k31.py`:
  - `--input-rows N` and `MM_LIVE_RANKS`: live rows below capacity, as in a decode step;
  - `MM_KTRACE=N`: dump FlyDSL ktrace records of N back-to-back graph replays;
  - `MM_GATE=N`: changing-routing gate against the MoRI reference.
- Timing: GPU events around full graph replays (quant + kernel), last 20 of 40 replays. "min" is the global min and
  "mean" is the mean of rank means.
- Driver: `bench/mm.sh <tag> "<env>" "<test args>"` queues the same run on runners x0 and dA. Container `infx-mega-bench`
  comes from `bench/setup.sh`:
  - `SE=1`: skip-empty prototype;
  - `SE=2`: skip-empty plus ktrace marks;
  - `SE=3`: the branch files in `src/aiter-megamoe-decode`;
  - `KT=1`: ktrace marks only.
- Results: `scratch/megamoe/runs/<tag>/results.json`. `bench/summarize.py runs '<glob>'` prints the tables.
  `PROGRESS.txt` lists every run.

## 2. Stock kernel at decode sizes (8 rails, before the rail-2 failure) [M]

Fused vs small-op, eplb fixture, us min/mean (runs `m1_r*`, `s1`):

| live rows/rank | fused cap 256 | fused cap 64 | fused cap 32 | small-op cap 256 | small-op cap 64 | small-op cap 32 |
|---|---|---|---|---|---|---|
| 1 | 351.0 / 365.3 | 258.5 / 274.4 | 251.6 / 272.1 | 179.3 / 187.5 | 165.6 / 177.6 | 165.3 / 179.9 |
| 5 | 349.3 / 364.7 | 259.6 / 273.6 | 252.0 / 272.9 | 281.2 / 291.6 | 262.4 / 276.4 | 256.9 / 268.8 |
| 10 | 349.9 / 365.0 | 259.2 / 274.9 | 255.9 / 273.7 | 347.8 / 358.6 | 332.7 / 344.3 | 328.4 / 338.1 |
| 20 | 350.5 / 368.9 | 261.4 / 276.3 | 260.8 / 276.4 | 356.0 / 367.9 | 339.9 / 348.7 | 335.9 / 346.0 |
| 40 (32) | 351.5 / 368.2 | 263.8 / 282.2 | 259.1 / 279.4 | 381.2 / 391.5 | 367.9 / 376.2 | 339.1 / 352.5 |

- The capacity-256 fused number matches the serving trace: about 352 us on the last-arriving rank.
- Upstream's own tune-table values at full load are 256 us at 64 and 249.8 us at 32. Our VFs with the ring shim add
  nothing measurable at capacity 64.
- The tables select these rows:
  - capacity 256: tile_group 4 (BM 128), fanout 16, GEMM2 BM 64 / BN 128;
  - capacity 64: tile_group 1, fanout 16, BM 32 / BN 256;
  - capacity 32: tile_group 1, fanout 12.

Knobs at capacity 64, 5 rows/rank, eplb, us min/mean (runs `m2_*`, 8 rails; `m5_*`, rail-2 remapped, baseline 272.6 / 288.4):

| knob | result |
|---|---|
| split_local=1 (fanout 17; tg 1 at 64/32, tg 2 at 256) | 310.8 / 327.3 (cap 64); 357.6 / 370.0 (cap 256). Worse: each expert gets separate local and remote groups, so weights are read twice. |
| comm_quant none | 264.3 / 277.0 (cap 64), 364.7 / 382.4 (cap 256). No gain. |
| fanout_ctas_per_dest 2 / 4 / 8 / 24 / 31 | 272.7/288.0, 267.6/287.0, 269.3/293.7, 274.9/295.1, 274.6/297.4 |
| gemm2_bn 128 | 276.7 / 295.5 |
| return_chunk_tokens 8 | 276.8 / 293.1 |
| tile_group 2 (BM 64) | 289.9 / 305.8 |

Routing fixtures make no difference to the stock kernel: random (60% hot), permuted, zipf-1.0 and hot-rank0 at
5 rows give 284-291 mean at capacity 64 (`m7_*`).

## 3. Where the time goes (FlyDSL ktrace, capacity 64, 10 back-to-back graph replays per rank)

**Instrumentation.** `bench/ktrace/patch_ktrace.py` adds `flydsl.expr.ktrace.mark()` calls (wave 0 of each CTA) at the
phase boundaries of `single_kernel.py`, `stage1.py`, `stage2.py` and `stage2_pipeline.py`. They are no-ops unless
`FLYDSL_KTRACE_ENABLE=1`. `bench/ktrace/analyze_ktrace.py` reads the records. Times are us from the kernel start on
each rank, as the median over 160 rank-launches. Tracing adds about 10 us; this run is rail-2 remapped.

Stock kernel, 5 live rows/rank, eplb (`kt2`); 1-40 rows give the same picture (`kt3`-`kt5`):

| phase | marks | first / p50 / last (us) | what happens |
|---|---|---|---|
| dispatch: rail post | `rail_posted` | 13.9 / 14.2 / 14.8 | 4 posting CTAs put 64 x 4 KiB records (the full capacity, live or not) to the rail peer. |
| local fanout | `fan1_done` | 5.3 / 8.7 / 27.0 | xGMI copies to the 8 node peers. |
| remote records arrive, fan-out 2 | `fan2_ready` / `fan_done` | 15.0 / 33.8 / 35.6; last 41.5 | about 20 us after the post. |
| tails padded, first GMM1 job | `g1_beg` first | 53.5 | With few rows no group fills during fanout. Every group is a tail queued only after all reservations finish. |
| sealer (permutation, num_valid) | `seal_beg` / `seal_end` | 65.3 / 77.9 | |
| **GMM1** | `g1_beg` .. `g1_end` | 53.5 -> 166.0 | **1344 jobs = 56 experts x 24 N-blocks**, 17.3 us each. About 655 MB of W1 in about 112 us is about 5.8 TB/s. |
| **GEMM2** | `g2_beg` .. `g2_end` | 84.8 -> 217.5 | **392 units = 56 x 7**, overlapping the GMM1 tail. About 327 MB of W2. |
| GEMM2 done (all CTAs) | `k1_end` | 160.1 / 206.7 / 222.8 | |
| **combine** phase 1 (node reduce + rail post) | `k2_p1_end` | 228.8 / 230.4 / 246.2 | |
| **combine** phases 2-3 (rail return, cross-node reduce, unpermute) | `k_end` | 231.0 / 266.4 / 283.2 | |

Capacity 256 (`kt2`, 5 rows):
- dispatch moves 1 MiB per GPU, so GMM1 starts at 114 us;
- GEMM2 runs 1568 units of BM 64 over 4x the padded rows and ends at 343 us;
- combine ends at 452 us.

That is +60 us dispatch, +100 us GEMM2 and +40 us combine compared with capacity 64.

**Reading.** At capacity 64 the kernel is about 165 us of weight streaming at the HBM roofline, plus about 115 us of
non-overlapped communication (dispatch and combine). The weight streaming does not depend on the batch, because the
unsplit path never skips an expert. [Q] `stage1.py`:
- `static_g0`: "Even a zero-row expert owns one fully padded group with invalid sources";
- `_rq_pad_tails` completes and queues that group;
- `_seal_perm` puts it in Stage2's sorted view.

[Q] The kernel also always moves the full capacity:
- the operator passes `ntokens = local_tokens = mtpr` to the kernel;
- `stage1.py` rail posts `nr * REC_BYTES` for all capacity rows;
- the fanout loops run to `MAX_TOKENS`;
- the combine reduces and returns `local_tokens` = capacity.

## 4. The fix: skip experts with no routes (unsplit path) [M]

**Change (aiter, 46 lines in `stage1.py` plus a constructor argument).** An empty expert keeps its static group in
the allocator, but:
- consumer 0 does not complete its arrival count, so the group is never queued for GMM1;
- the sealer leaves it out of the sorted view (num_valid, GEMM2 permutation, tile_row padding);
- the sealer stores the queued-group count into `tile_alloc` before releasing `h1_queue_eos`. That is the bound the
  GMM1 consumers exit on.

The split path already skipped empty experts and is unchanged. The kernel name gains `_se`.
`MegaMoEInternode(skip_empty_experts=True)` is the default; the test gains `--no-skip-empty`.

ktrace with skip-empty, capacity 64:

| case | kernel span (traced) | GMM1 jobs | GEMM2 units | phases |
|---|---|---|---|---|
| 1 row/rank (`kts1`) | 179 us | 168 (7 experts/rank) | 49 | dispatch to first GMM1 54 us; GMM1 54-72; GEMM2 75-101; combine 107 -> 179 |
| 5 rows on ranks 1, 5, 15 (`ktslive3`) | 188 us | 240 | 70 | dispatch 53-61; GMM1 to 80; GEMM2 to 108; combine 113 -> 188 |
| 5 rows/rank (`kts5`) | 233 us | 840 (35 experts) | 245 | |
| 40 rows/rank (`kts40`) | 287 us | 1344 | 392 | same as stock |

**Timing** (rail-2 remapped for both columns, same session; runs `m6_*` vs `m7_*`), us min/mean:

| case | stock | skip-empty |
|---|---|---|
| cap 64, 1 row, eplb | 261.3 / 285.0 | 161.4 / 186.8 |
| cap 64, 1 row, random | 261.6 / 288.1 | 167.9 / 184.7 |
| cap 64, 5 rows, eplb | 273.8 / 290.3 | 216.0 / 230.2 |
| cap 64, 5 rows, random | 272.5 / 289.0 | 197.8 / 215.5 |
| cap 64, 10 rows, eplb | 270.6 / 289.1 | 272.5 / 287.9 |
| cap 64, 10 rows, random | 273.4 / 292.3 | 235.2 / 249.9 |
| cap 64, 20 rows, eplb / random | 268.2 / 290.1, 272.0 / 290.6 | 273.5 / 291.7, 261.0 / 278.8 |
| cap 64, 40 rows, eplb / random | 278.8 / 293.0, 276.1 / 294.5 | 273.2 / 293.2, 278.4 / 295.5 |
| cap 64, 64 rows (full), eplb / random | 276.8 / 296.5, 285.8 / 303.8 | 279.6 / 297.1, 288.9 / 306.7 |
| cap 32, 32 rows (full), eplb | 263.2 / 282.2 | 264.6 / 282.9 |
| cap 64, 5 rows: permuted / zipf-1.0 / hot-rank0 | 272.0/286.6, 264.6/291.4, 266.5/287.1 | 207.0/219.5, 252.0/264.9, 245.4/268.3 |
| **cap 64, 5 rows on ranks 1, 5, 15 only (profiled window)** | 267.2 / 283.8 | **172.6 / 193.8** |
| cap 64, 5 rows on 8 of 16 ranks | 270.2 / 286.5 | 192.2 / 204.2 |
| cap 256, 1 row eplb / 5 rows eplb / 5 rows on 3 ranks | 417.6/445.2, 419.9/447.3, 422.7/446.5 | 260.4/279.2, 334.3/361.3, 263.7/283.5 |

**Correctness.** Every case with checks passes all 16 test checks, including all-empty and variable rows. The gate
(`bench/gate.sh`, `MM_GATE=48`) does 48 graph replays per launch. Each replay draws new routing from a random pool of
16-896 experts, with new inputs, and is compared row by row with the MoRI reference:
- capacity 64 at 1/5/20/64 rows;
- capacity 256 at 5/256 rows;
- capacity 32 at 32 rows.

Result: 0 / 336 with a row relL2 > 0.1, worst 0.0288 (the fp4/fp8 quantization floor, the same as stock). The gate
was repeated on the exported branch files (`g_br_*`) with the same result. It is not a proof: 336 calls bound the
failure rate at about 1% per call (95%).

**Code (upstreamable, nothing pushed).** Clone `/shared_nfs/rbrugaro/infx_k31_atom/aiter`:
- Branch `infx/megamoe-internode-decode` on aiter `origin/main` e62e1a7e3 (the PR form):
  - `108681d77` `[FlyDSL] test_megamoe_internode: --input-rows and --live-ranks (decode-step shapes)`
  - `a14fd55a6` `[FlyDSL] [Perf] MegaMoEInternode: skip experts with no routes on the unsplit path` (with the numbers)
- Branch `infx/megamoe-internode-decode-img` on 0f8e5c18d (the image's aiter): the stale-L1 race fix (`80436ba22` =
  the endpoints PR commit 31e6791ba), plus the two commits above.
- Serving overlay from that branch: `src/aiter-megamoe-decode/` (`stage1.py`, `mega_moe_internode.py`, `mounts.env`
  exporting `AITER_MEGAMOE_DECODE_MOUNTS`, `BASE_MD5`, `SOURCE`). It **replaces** `AITER_FIX_MOUNTS`; its stage1
  includes the race fix. It is not wired into `driver/serve.sh` yet: the coordinator decides after a GSM8K gate.

## 5. Is capacity 64 safe for serving? [Q] + [M]

**Decode forwards.** At most `max_num_seqs x (1 + num_spec)` = 8 x 5 = 40 tokens per rank. Capture sizes [1,2,4,8]
give 5-40 tokens, which fits 64.
- ATOM drops capture sizes above `min(max_num_seqs, MNBT // 5)`; MNBT 64 gives 12, so nothing is dropped.
- `warmup_max_tokens()` uses MNBT, so the warmup forward is 64 rows, which fits exactly.
- The operator raises if rows > capacity (`_input_rows`). Since the capacity is derived from MNBT and the scheduler
  never exceeds MNBT, no forward can exceed it.

**DSpark verify width** is the 5 tokens/seq above. The drafter (`propose_dspark`, `draft_kv_ring`) is dense, not MoE,
so it does not touch the operator.

**Prefill-like work on a decode node** runs through the target model and its MoE:
- prompt recompute after preemption or a failed KV load;
- SSM / KDA replay (`ATOM_ENABLE_REPLAYSSM=1`);
- bounded replay.

With chunked prefill on, these are chunked to MNBT. MNBT 64 keeps them correct but makes them 4x slower than 256: a
100K-token recompute is about 1600 steps instead of 400. Both are pathological, and normal P/D (full KV and final
state from prefill) never does this. Worth watching in the GSM8K / 1h runs: any `recompute` or replay lines in the
decode logs.

**MNBT 32 instead (capacity 32):**
- gain: about 7 us/layer [M: 252 vs 259 min], about 0.6 ms/step (1%);
- cost: it caps the decode batch at 6 seqs per rank (32 // 5) and drops capture size 8.

Not worth it at C=64 (average 4 and bursts of 8 per rank).

**A capacity of exactly 40 or 48** is not possible: aiter requires a power of two (`_validate_args`, and the layout
uses `log2_max_tok`). It would gain at most the 64 -> 32 difference above (about 7 us), so it is not worth a kernel
change.

## 6. Ranked next steps

| # | step | expected gain | effort / owner |
|---|---|---|---|
| 1 | Decode `--max-num-batched-tokens 64` | -90 us/layer, about -8.3 ms/step (all loads) | config; already in the override, pending GSM8K |
| 2 | Skip-empty overlay (`src/aiter-megamoe-decode`), then upstream PR from `infx/megamoe-internode-decode` | -60 to -100 us/layer when few experts are hit (light load, low C, the profiled window: about -8 ms/step); 0 when every expert is hit | done; needs GSM8K + 1h gate in serving, then the PR (after or alongside the stale-L1 fix PR) |
| 3 | Live-row-sized rail payloads: dispatch only live records (count in the record header / ready word); return only live tokens | about 15-25 us/layer at cap 64 (dispatch 256 KiB -> 20 KiB at 5 rows; combine return likewise); more at cap 128+ | aiter kernel (stage1 `_rail_post`, fan2 loop bound, k2 `local_tokens`); medium |
| 4 | Overlap W1 streaming with the dispatch window (about 55 us during which GMM1 waits for tails) | up to about 30-50 us/layer at full load (GMM1 is weight-bound and the weights do not depend on the rows). Options: prefetch the static groups' W1 into MALL / L2 during dispatch, or start a job's B loads before its A tiles are sealed | aiter kernel; high, needs design |
| 5 | Combine tail: 60-75 us from the last GEMM2 to kernel end. Phase 1 waits for all 8 local GPUs, then one rail round trip and the remote reduce | 20-30 us/layer if per-chunk posting starts as soon as each chunk's node partial is ready (it is chunked already; the trace shows phase 1 ending about 20 us after `k1_end`) | aiter kernel; needs finer marks first |
| 6 | Fix rail 2 between 235 and 078 (site) | +14 us/layer back at cap 64 on that pair | admins |
| 7 | (No) Small-op or split_local paths | none: small-op only wins at 1 row/rank, where skip-empty ties it | - |

**Upstream to watch / port.**
- aiter #9294 (`required_vmm_bytes`) and #9006 (`m_tile()`) touch this operator after 0f8e5c18d. Neither changes
  decode cost. The skip-empty commit applies cleanly on main.
- The endpoints stale-L1 fix PR (branch `megamoe-internode-stage1-stale-l1`, 31e6791ba) is still unmerged. Our
  image branch carries it.
- mori: nothing needed for this work.
- The ATOM binding (`flydsl_mega_internode.py`, endpoints line, not on ATOM main) derives the capacity from MNBT and
  documents "keep --max-num-batched-tokens at its decode width". A useful follow-up for that PR: log a warning when
  capacity > next_pow2(max_num_seqs x (1 + num_spec)) on a kv_consumer.

## 7. Files

- Harness and scripts: `/shared_nfs/rbrugaro/infx_k31_atom/scratch/megamoe/bench/`:
  - `mm.sh`, `setup.sh`, `run.sh`;
  - matrices `m1`-`m6.sh`, `gate.sh`, `summarize.py`, `mk_table.py`, `tables/`;
  - `ktrace/` (patcher, analyzer, instrumented sources);
  - `skip_empty/` (prototype patcher and `out/`);
  - `RAILS` (current rail list; delete it once rail 2 is fixed).
- Runs: `/shared_nfs/rbrugaro/infx_k31_atom/scratch/megamoe/runs/` (console logs, results.json, ktrace JSON) and
  `PROGRESS.txt`.
- aiter clone and branches: `/shared_nfs/rbrugaro/infx_k31_atom/aiter`. Serving overlay:
  `/shared_nfs/rbrugaro/infx_k31_atom/src/aiter-megamoe-decode/`.
- Prior endpoints work (read only): `/shared_nfs/rbrugaro/n7_dev/megamoe-internode/REPORT.md`.

## 8. Follow-up (21:10-22:10 UTC): ranked steps 1-3 [M]

All runs use rail 2 remapped (GPU2 on ionic_3). Every step was gated before its overlay was exported, and the
exported files were re-gated:
- the test's own checks;
- the changing-routing gate: graph replays vs the MoRI reference, row by row;
- a new asymmetric gate (`MM_GATE` part 2): eager calls where every rank draws its own random row count, including 0,
  compared with the padded full-capacity call. Results must be bitwise equal.

Each step is one commit on both aiter branches. Each overlay is a new directory; older ones are left untouched.

| step | change | commits (upstream form / image) | overlay |
|---|---|---|---|
| 1 | Rail transfers sized by the live rows. Each rank posts only its live records and writes its count into record 0's spare tail dword; the receiver bounds the parse / fan-2 by it. Stage2 runs over max(own, rail peer's) live rows (the same value on both sides) and zero-fills the capacity rows past it. Two nodes, legacy layout, unsplit path only. | fec09bf48 / 838bfea5a | `src/aiter-megamoe-decode-v2/` (stage1, single_kernel, mega_moe_internode) |
| 2 | Overlap W1 streaming with the dispatch wait: prefetch W1 into the memory-side cache from the idle GMM1 consumers. **Negative**: 128 MB 296/384 (outlier) and 256 MB 299/292, vs 291/280 without (20 rows, eplb/random). GMM1 runs at about 26 GB/s per CU (17.3 us per 458 KB job), so a warm cache does not shorten it. Real overlap needs a restructured (weight-stationary) GMM1. | none (prototype `bench/skip_empty/out_pf`) | - |
| 3 | Combine tail: ktrace showed QP-owner CTA 0 ending the kernel 13.6 us after the median CTA (153/160 launches) while it drained its own rail-return CQE. Phase 2 now drains the previous forward's request (kept in the S_REQ scratch slot) instead. Data, ready words and doorbell are unchanged. | 89af7a55a / 5570a7f2d | `src/aiter-megamoe-decode-v3/` (stage1, single_kernel, stage2, mega_moe_internode) |

Capacity 64, us mean of rank means. v2 is from `m9_*` on the v2 files, v3 from `m11_*` on the v3 files:

| live load | stock (`m7`) | v1 (`m6`) | v2 | v3 |
|---|---|---|---|---|
| 1 row eplb / random | 285 / 288 | 187 / 185 | 174 / 172 | 164 / 161 |
| 5 rows eplb / random | 290 / 289 | 230 / 216 | 214 / 206 | 204 / 190 |
| 10 rows eplb / random | 289 / 292 | 288 / 250 | 271 / 234 | 265 / 233 |
| 20 rows eplb / random | 290 / 291 | 292 / 279 | 277 / 267 | 268 / 257 |
| 40 rows eplb / random | 293 / 295 | 293 / 296 | 285 / 374* | 272 / 275 |
| 64 rows (full) eplb / random | 297 / 304 | 297 / 307 | 299 / 305 | 283 / 294 |
| 5 rows on 3 of 16 ranks | 284 | 194 | 166 | **146** |
| 5 rows on 8 of 16 ranks | 287 | 204 | 200 | 189 |
| 5 rows permuted / zipf-1.0 / hot-rank0 | 287 / 291 / 287 | 220 / 265 / 268 | 207 / 259 / 259 | 195 / 261 / 255 |
| cap 256: 1 row / 5 rows eplb | 445 / 447 | 279 / 361 | 188 / 249 | 180 / 238 |

\* one slow-rank outlier in that run (max-rank p50 296).

**v3 trace** (ktrace with live rail, before step 3; `ktv*`). At capacity 64 and light load (5 rows on 3 ranks):
- dispatch posts end at about 11 us;
- remote records are in by about 20-33 us;
- GMM1 starts at 31-48 us (tails padded) and GEMM2 ends at 75-104 us;
- the combine waits for the slowest node peer's GEMM2 (`k2_peers` at 117-132 us, about 20 us after this GPU's
  last GEMM2), posts the return in about 1 us, and sees the remote partials about 21-23 us later (`k2_rx`).

What is left is mostly GDA op latency on the host-memory NIC rings (ring shim). Fine marks inside `_rail_post` show
put 3.5 us, put_value 3.8 us and flush 3 us. Removing that needs the infra fix (PeerDirect or dma-buf rings, see the
endpoints REPORT), not a kernel change.

**Ranked next steps after v3:**
1. GSM8K / 1h serving gate of v3, with decode MNBT 64.
2. Infra: GPU-memory NIC rings. Expected to cut dispatch posting and the return round trip by roughly 10-20
   us/layer; not measured.
3. Node-peer skew before the combine (about 20 us): balance GEMM2 work across a node's GPUs, or a finer-grained
   reduce that starts on chunks whose contributing peers are done.
4. A weight-stationary GMM1 that overlaps the about 30-45 us dispatch window at full load: large kernel work.

Reproduce:
- `bench/setup.sh` with `SE=5` (v2 prototype), `SE=7` (v2 files), `SE=8` (step-3 prototype) or `SE=9` (v3 files);
- `bench/gate.sh <tag>`;
- `P=<tag> bench/m6.sh`;
- `bench/summarize.py runs '<tag>_*'`.

Patchers: `bench/live_rail/patch_live_rail.py` + `apply_branch.py`, `bench/defer/patch_defer.py` + `apply_branch.py`.
