# Kimi-K3.1 TP8/DCP8 decode: the long-row DCP top-k (2026-12-11)

Goal: remove the +7.1 ms a decode step that Kimi-K3.1 (FP4, ATOM, TP8/DCP8 decode, MI355X) pays whenever the batch
holds a request with a context of ~500K tokens or more (notes/TP8_DCP8_PD_DECODE_GAP_2026-12-10.md §4, fix 1).

Tags: [M] measured here, [R] read in code / traces, [I] inferred. Every GPU number is from node 177 (runner b1) unless
it names R7.

## TL;DR

- **Fix: `AITER_TOPK_DECODE_LONG_ROW_SPLIT=1`, an aiter overlay for the decode nodes, off by default.**
  - With the flag, the decode gate sends the DCP local top-k plane (131,072 wide, ≤ 128 rows) to a new split kernel.
  - The kernel launches rows + up to 64 extra CTAs. The extra CTAs take the further parts (16K keys each) of the long
    rows. Each CTA works out the plan on the device from the row lengths.
- **Standalone decode, B=16 at 131K plus one 752K request, mono path (as R7's hot steps) [M]:**
  - **43.89 → 40.56 ms a step (−3.3 ms, −7.6 %)**, the mean of two passes.
  - Without the long request: 36.82 → 36.89 ms (noise).
  - Server profile: the local top-k **204 → 82 µs a layer** (24 layers: −2.9 ms).
- **GSM8K (5-shot greedy, 400) with the flag on: 0.9875**, 0 errors [M].
- **Correctness:** stable output is bit-identical to today's kernel [M].
  - New unit tests: 44 pass.
  - aiter's own top-k tests pass with the flag on and off.
  - Every microbench cell matches a host reference exactly.
- **New finding: what is left (+3.7 ms) comes from the mono path, and so did most of the +7.1 [M].**
  - On the production path (mono off) the same hot step costs only **+1.2 ms** (37.94 against 36.72 ms). There the
    top-k is 40 µs and the merge and MLA are normal.
  - On mono steps three kernels run 2-5x slower on the same inputs: the top-k (204 µs), the DCP merge (69 against 34)
    and the sparse MLA (83 against 39).
  - At B=16 with real-text prompts, mono and production cost the same without a long request (36.82 against 36.72 ms).
  - The profiler shows nothing running alongside them, and a microbench on the dumped real planes (warm, after an
    L2/MALL flush, or after a TLB sweep) does not reproduce it. Cause not found (§8).
- **Upstream:** nothing in ROCm/aiter or ROCm/ATOM, merged or open, does this for a caller that needs the scores (§2).
  - The kernel reuses #6329's part and merge body. What is new is the grid and the plan made on the device.
- **Next P/D run:**
  - Decode tree unchanged: `src/atom-k31-tp8-decode-r2c`. Or `-r2d-topk`, which is r2c plus an off-by-default debug
    dump hook.
  - `NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov"`.
  - Decode env `AITER_TOPK_DECODE_LONG_ROW_SPLIT: "1"`.
  - Expected: **−0.6 to −1.2 ms a step averaged over the run** [I] (§7).
  - Worth a separate A/B: mono off (`ATOM_K3_MONO_DCP_PD_DECODE: "0"`). At B=16 that would take a hot step to
    ~37.9 ms against 40.6 with the flag, at no cost on cold B=16 steps (§7).

## 1. Where the +7.1 ms goes [M]

### R7 trace

R7 decode0 trace (`runs/20261210T2126Z_k31-tp8dcp8-c64-r7-1h/analysis/r7_rank0.pkl`), medians a layer, 24 indexer
layers a step (`notes/tp8dcp8/longrow/prof_kernels.py`; hot = indexer logits > 38 µs a layer):

| R7 steps | path | local top-k | indexer logits | DCP merge | sparse MLA | replay span |
|---|---|---|---|---|---|---|
| B=16 cold (138) | mono | 23.4 µs | 26.3 | 33.6 | 27.7 | 36.37 ms |
| B=16 hot (11) | mono | **203.6** | 50.8 | **69.4** | **82.8** | 43.55 ms |
| B=14 / 15 hot (22 / 14) | mono | 203.8 / 204.0 | 40.3 / 46.0 | 69.3 / 68.8 | 82.7 / 82.7 | |
| B=17 cold (77) | production, padded to 18 | 23.4 | 26.1 | 68.6 (padding rows) | 27.9 | 38.48 ms |
| B=17 hot (4) | production, padded to 18 | **37.5** | 50.1 | 68.6 | **27.7** | 39.54 ms |

- The hot top-k runs 203-204 µs in all 24 layers of every hot step, so the cost does not depend on the data.

### Standalone 2 x 2 on 177

`notes/tp8dcp8/longrow/e2e_longrow.sh`:
- Standalone TP8/DCP8 decode, Mooncake consumer built, DSpark 4 drafts with real AL, MNBT 8192, FULL graphs 1..16.
- Prompts are built the way the AgentX weka loader builds them: 64-token slices of AIPerf's Shakespeare corpus.
- B=16 at 131,072 tokens, with and without one 752,000-token request. Two passes each.
- Step = 1000 × B / streamed chunks a second while all 16 decode, as the rowcap note's client step.

| arm (run) | B=16, 131K | + one 752K | Δ hot |
|---|---|---|---|
| mono, flag off (`20261211T0036Z_k31-longrow-r1-off`) | 36.81 / 36.82 | 44.17 / 43.61 | **+7.07** |
| **mono, flag on** (`20261211T0133Z_k31-longrow-r2-on`) | 36.81 / 36.97 | **40.47 / 40.65** | **+3.67** |
| mono, flag on, 8K-key parts (`20261211T0235Z_k31-longrow-r3-on-e8192`) | 36.89 / 37.10 | 41.06 / 40.97 | +4.02 |
| production (mono off), flag off (`20261211T0348Z_k31-longrow-r5-off-nomono`) | 36.65 / 36.79 | 38.38 / 37.50 | +1.22 |
| production (mono off), flag on (`20261211T0331Z_k31-longrow-r4-on-nomono`) | 36.32 / 37.36 | 38.19 / 37.64 | +1.08 |

### Server profiles of the hot steps

A 2 s window in the long752k pass, rank 0, B=16, ~50 steps each:

| arm | local top-k | logits | merge | MLA | replay span |
|---|---|---|---|---|---|
| mono, flag on | 82.0 µs (p10-p90 81.6-82.4) | 53.1 | 69.2 | 82.7 | 40.59 ms |
| mono, flag on, 8K parts | 86.6 | 53.0 | 69.1 | 83.0 | 40.85 ms |
| production, flag off | 40.2 | 53.1 | 34.3 | 38.7 | 38.39 ms |
| production, flag on | 44.3 | 53.2 | 34.1 | 38.5 | 38.38 ms |

- The mono, flag-off cells are R7's: 203.6 / 50.8 / 69.4 / 82.8.

## 2. Upstream checked (2026-12-11; GitHub API search and the raw main files)

### aiter (ROCm/aiter)

- **#6329** (merged 10-14, in the image), single-launch dynamic decode top-k.
  - It splits long rows across CTAs and emits the scores, but its grid is rows × parts.
  - On gfx950, stable, k=2048, a part is 65,536 keys, so a 94K row does not split at all.
  - The gate admits it at 131,072 wide only up to 32 / 48 rows.
  - Reused here: its part and merge body, the counters and the partial workspace.
- **#5677** (merged 11-23), adaptive decode top-k: emits no scores and needs `max_row_len`.
- **#9460** (open, head `faf0776ba`) runs #5677 without a bound and refits its bands.
  - It is still indices-only (the gate's `indices_only` test stays), so the fused DCP exchange, which needs the scores,
    cannot use it.
  - Forced on our planes, with a gather for the scores, it is also slower: 54-98 µs (§5).
- **#8037** (open), finite_only / compact one-workgroup decode top-k: ≤ 20,000-wide planes.
- **#8700** (open), decode top-k to the multi-block kernel from 20,001 columns: gfx942 only.
- **#7727 / #7662 / #7957**, sampled-bound and 512-thread long rows: gfx1250 only.
- **#5525** (open), FP8 paged DSA indexer score-plus-local-top-k: a fused scorer, not the DCP exchange.
- **#8877** (merged, in the image), gfx950 stable decode top-k index sort.
- aiter `main` on 12-11: `topk_decode_gate.py`, `topk.py`, `flydsl/topk/topk_per_row.py`,
  `kernels/topk/topk_per_row_decode.py` and `kernels/topk/radix_topk_one_block.py` are byte-identical to the image's
  (b1bf2baa8).

### ATOM (ROCm/ATOM)

- **#4389** (open, `e8ff3360`) passes the plane width as `max_row_len` in `_score_paged`. That path is indices-only,
  and the PR leaves `dcp_ops.py` alone on purpose.
- **#4117** (open, `f00eb058`), the DSV4.1 mono standalone indexer with multi-CTA long-row selection: DeepSeek-V4.1
  only.
- **#3895** (open), Kimi-K3.1 K1/K2 hand-offs: unrelated.
- ATOM `main` `dcp_ops.py` on 12-11: `dcp_decode_candidate_exchange_fused` still calls `top_k_per_row_decode` with
  `values=send` and no `max_row_len`, as our tree does.

Nothing could be ported as is, so the fix builds on #6329's pieces.

## 3. Design and commits

### aiter

Overlay `src/aiter-topk-longrow-ov`, built with `driver/make_aiter_overlay.sh` from worktree `src/aiter-topk-longrow`
(branch `infx/aiter-topk-longrow`, over the image commit b1bf2baa8, sparse checkout of the top-k files). Three commits:

1. **`363f2494f` [FlyDSL] decode top-k: long-row split kernel for mostly-short planes.**
   - `launch_topk_per_row_decode_long_row_split` in `kernels/topk/topk_per_row_decode.py`.
   - Grid: rows + `extra_ctas` (64 by default, capped at 2 × CUs − rows).
     - CTA r < rows runs row r: its first part, or the whole row.
     - The extra CTAs run the further parts of the long rows.
   - The plan, on device in every CTA:
     - Thread t < 128 reads row t's length and asks for `len // part_elements` parts (1 .. `max_parts`).
     - A scan over the rows gives each row its extra CTAs, in row order, until the budget is used up.
     - Each CTA then picks its (row, part).
     - No host sync, and nothing to re-plan under graph replay.
   - Each part publishes its local top-k with scores, and the last part to arrive merges. That uses #6329's one-block
     body, counters and partial workspace, unchanged.
   - Knobs, read at import: `AITER_TOPK_DECODE_LONG_ROW_SPLIT_PART_ELEMENTS` (16384), `_MAX_PARTS` (8),
     `_EXTRA_CTAS` (64).
   - Reached only through the new backend name `single_split`. No gate returns it in this commit.
2. **`043645ab5` [FlyDSL] decode top-k gate: AITER_TOPK_DECODE_LONG_ROW_SPLIT (off by default).**
   - With the flag, the gate answers `single_split` for gfx950, 65,536-262,144 wide, ≤ 128 rows, k 512-4096.
   - It asks after the adaptive bands and before the single-launch bands.
   - Unset, the gate answers exactly as before.
3. **`8cf76c697` test:** the host reference ranks by the kernels' order key (-0.0 below +0.0, as aiter's stable test
   does). The first version tied ±0 and failed on every kernel alike, the image's included.

Why not just widen #6329's band:
- Its rows × parts grid costs 2-6x on planes of short rows past two parts (§5).
- Its parts are too large to split a 94K row.

Part size: 16K keys (5 parts for a 94K row) beat 8K keys (11 parts) in the server, 82 against 86.6 µs (§1). The merge
of more candidates outweighs the shorter parts.

### ATOM

No change needed: the flag lives in aiter. The decode tree `src/atom-k31-tp8-decode-r2d-topk` (branch
`infx/k31-tp8dcp8-decode-r2d-topk`, over r2c b1d00719d) has one debug commit:
- **`c4e9d1e17`**: `ATOM_DCP_TOPK_DUMP=<prefix>` saves, once per rank, the first eager DCP top-k input plane whose
  longest local row is ≥ `ATOM_DCP_TOPK_DUMP_MIN_LOCAL` (65536).
- It is off by default and never runs inside a graph.
- Test: `tests/test_dcp_topk_dump.py` (3 pass).
- It produced the real planes of §5: `runs/20261211T0036Z_k31-longrow-r1-off/decode0/topk_dump.rank*.pt`, a B=17 eager
  step with 5 rows of 94,004 local keys and 80 of ~16,385.

## 4. Correctness [M]

- **`op_tests/test_topk_per_row_long_row_split.py`, 44 passed** (`runs/20261211T0326Z_k31-longrow-unit-lrs-full`).
  - The gate: off by default; band edges; other k and arches untouched; adaptive bands kept.
  - The kernel against a host reference and against the one-block kernel:
    - widths 65,536 / 131,072 / 262,144, rows 5-128, k 512-4096, stable and not, with and without scores;
    - ties; empty and sub-k rows; one request's 5 rows at 70K-262K;
    - eager, and a replayed CUDA graph with new lengths and logits;
    - the public `top_k_per_row_decode` under the flag.
- **aiter's own tests, run from the image with the overlay:**
  - `test_topk_per_row_stable.py`: ALL PASS with the flag off and on (packed rows and the cross-part tie included).
  - `test_topk_per_row.py --sections regressions decode`, contexts 8-200,000, batch 4 / 16 / 24, next_n 1 / 4,
    k 512 / 2048: rc 0 with the flag off and on (`runs/20261211T0329Z_k31-longrow-unit-stock-scripts`,
    `runs/20261211T0346Z_k31-longrow-unit-stock-flag1`).
  - With the flag on, the `flydsl-decode-gates` regression is left out: it asserts the stock band at 65,536 × 32 rows,
    which the flag re-routes on purpose. It fails there as expected and passes with the flag off.
- **Lint:** black clean. ruff: the two I001 findings (import order) in `topk_per_row_decode.py` and `topk_per_row.py`
  are in the image's files too.
- **Microbench:** every cell below checks indices and scores exactly against a stable host reference, eager and after
  graph replays, with POISON past each row's length. All pass.
- **GSM8K**, 5-shot greedy, 400 questions, flag on, mono on (`runs/20261211T0133Z_k31-longrow-r2-on`): **0.9875**, 0
  errors.
  - The r2 server ran a working-tree snapshot of the overlay. It differs from the committed one only in comments.
  - r4 and r5 ran the committed overlay.

## 5. Kernel microbenchmark [M]

`notes/tp8dcp8/longrow/topk_longrow_bench.py` runs the DCP call's shape: 131,072 wide, k=2048, stable, with scores,
rows = B × 5, the public `top_k_per_row_decode`. Times are GPU µs a call: a CUDA graph of 10 calls, median of 5 × 20
replays, one GPU of 177.

### Synthetic N(0,1) logits

Request 0 (5 rows) at the long length, every other request at 16,384 local keys (131K global):

| rows | all 131K | one 512K | one 752K | one 896K | one 1M |
|---|---|---|---|---|---|
| 60, flag off → on | 15.5 → 18.2 | 28.5 → 32.4 | 36.9 → **33.5** | 42.0 → **34.2** | 45.6 → **35.0** |
| 80 | 15.1 → 18.1 | 28.0 → 32.1 | 37.5 → **33.2** | 43.0 → **34.5** | 45.8 → **35.1** |
| 120 | 15.6 → 18.5 | 28.4 → 32.3 | 37.0 → **33.4** | 41.6 → **34.5** | 45.3 → **35.0** |

### Real planes

Dumped from the server's 752K step: 5 rows of 94,004 keys, the other rows of ~16,385:

| rows | real (with the long rows) | short rows only |
|---|---|---|
| 60 | 40.1 → 44.4 | 17.9 → 21.0 |
| 80 | 40.5 → 44.7 | 18.0 → 21.0 |
| 85 | 40.3 → 44.7 | 18.1 → 21.1 |
| 120 | 40.3 → 44.8 | 18.7 → 21.7 |

### Reading the tables

- **Outside the server the one-block kernel is not slow on the long row: 37-46 µs.** On the real 94K planes the split
  is ~4 µs slower, because its merge costs more than the parts save there.
- An all-short plane pays +3 µs for the plan: 24 × 3 µs = **+0.07 ms a step**. That cost is in every step with the
  flag on.
- Production-path server steps agree with this: top-k 40.2 µs (flag off) against 44.3 (flag on).
- **Only the server's mono steps make the long row slow (204 µs), and there the split pays (82 µs).**
- Tried, none reproduces the 204 µs (one-block on the 94K real rows):
  - an L2/MALL flush before each call (1 GiB written, plane rewritten): 39.8-40.9;
  - a TLB sweep before each call (one byte every 2 MiB over 64 GiB, or every 4 KiB over 16 GiB): 36.4-40.3 on the
    synthetic planes;
  - other logit distributions: N(c,1), and ties from rounding to 1/64. The worst was 83 µs with heavy ties.

### Exploration with forced kernels on the real planes

- #6329 forced: 41.8-42.4 µs.
- #6329 with its parts patched to 2 / 4 / 8 (grid rows × parts): 37.4 / 41 / 42-73 µs.
  - On the short rows alone at 80 rows: 20.0 / 36.5 / 54.3 µs, against 18.0 for one-block. Those idle CTAs are what
    the plan removes.
- #5677 adaptive, forced, plus a gather for the scores: 54-94 µs.

## 6. End to end summary [M]

| | B=16, 131K | B=16, + 752K | GSM8K |
|---|---|---|---|
| mono, flag off | 36.82 ms | 43.89 ms | 0.9925 (r2c rowcap run) |
| **mono, flag on** | 36.89 ms | **40.56 ms (−3.33)** | **0.9875** |

## 7. Next P/D run and expected gain

### Config [R]

- `DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2c`, unchanged. Or `-r2d-topk`: identical plus the off-by-default dump
  hook.
- `NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov"`.
  - The two overlays share no files.
  - Check with `bash driver/check_overlay_base.sh infx-k31-atom-nightly:20261204 src/aiter-topk-longrow-ov` (OK 4
    files on 177).
- Decode env: `AITER_TOPK_DECODE_LONG_ROW_SPLIT: "1"`. The R8 override is otherwise unchanged; its graphs 1..24 and
  ≤ 120 rows stay inside the gate's band.

### Expected [I]

- **Hot mono steps** (B ≤ 16 with a ≥ ~512K request): −3.3 ms each, measured at B=16.
- **Hot production steps** (B ≥ 17): +0.1 ms each (top-k 40 → 44 µs a layer).
- **Every step:** +0.07 ms.
- **How many steps are hot:**
  - 2.7 % (decode0) and 6.9 % (decode1) of R7's decode requests are over 512K.
  - With ~16 requests resident, 35-68 % of steps hold one.
  - ~58 % of R7's decode time ran B ≤ 16, so 20-40 % of steps are hot mono steps.
- **Net: −0.6 to −1.2 ms a step averaged, about 1.5-3 % of a 39.5 ms step.**

### A bigger lever, measured standalone only

At B=16 with real-text prompts, mono off costs the same as mono on without a long request (36.72 against 36.82 ms), and
much less with one (37.94 against 43.89, or 40.56 with the flag).
- If that holds at B ≤ 12 too, `ATOM_K3_MONO_DCP_PD_DECODE: "0"` on the decodes gains ~6 ms on every hot step instead
  of 3.3.
- The mono note measured mono's B ≤ 12 gains on random-id prompts, which under-state K2's expert stream (gap note
  §3.3). It needs its own A/B (D3-style, real-text prompts, B = 4 / 8 / 12) before a P/D run.

## 8. Left open

- **The mono-step penalty, +3.7 ms with the flag on, +6 ms without.**
  - On mono steps that hold the 752K request, these run 2-5x slower than on production steps with the same inputs:
    the local top-k (one-block 204 against 40 µs; split 82 against 44), the DCP merge (69 against 34) and the sparse
    MLA (83 against 39).
  - The indexer logits are the same on both paths (53 µs).
  - What it is not:
    - The profiler shows no kernel overlapping them, on any stream.
    - The local lengths look right: the logits kernel, which reads them, costs the same on both paths.
    - The microbench does not reproduce it after an L2/MALL flush or a TLB sweep.
  - The affected kernels are the ones whose long-row work sits on one or a few CTAs. The many-CTA logits kernel is not
    affected.
  - Next step: a mono step with the long request on a profile that shows the CUs (rocprofv3 with counters), or a
    mono-side diff of what the attention layers see under `_pre_o_core` (buffers, streams, CU masks).
  - Until then, for P/D, the flag recovers about half of it.
- Not run:
  - a P/D run with the flag;
  - B ≥ 17 hot steps with graphs (the standalone used graphs 1..16);
  - a request between 244K and 752K, so the onset of the mono penalty is still not pinned down. The microbench says
    the split helps from ~750K local-plane rows up and costs ~4 µs at 512K and below outside mono.

## 9. Repro

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom; L=notes/tp8dcp8/longrow
# kernel microbench (one variant per GPU; KB_DIST=file:<dump>,<dump> for real planes; variant@ENV=V+ENV2=V2)
runner/q b1 kb < <(echo "bash $PWD/$L/kbench_job.sh mix $PWD/src/aiter-topk-longrow-ov 'default default@AITER_TOPK_DECODE_LONG_ROW_SPLIT=1' 60 80 120 --scen s16,mix64k_16k,mix94k_16k,mix112k_16k,mix128k_16k")
# unit tests (new file; GPU); the image's own scripts: notes/tp8dcp8/longrow/holdH.sh / holdI.sh
runner/q b1 ut < <(echo "bash $PWD/$L/unit_aiter_job.sh lrs $PWD/src/aiter-topk-longrow-ov op_tests/test_topk_per_row_long_row_split.py")
# end to end, holding runs/node177.lock: arms off | on | on-e8192 | on-nomono | off-nomono (overrides/...-longrow-<arm>.yaml)
PROF=1 GSM8K_N=400 AITER_OV=$PWD/src/aiter-topk-longrow-ov bash $L/hold_e2e.sh rN on
# DUMP=1 adds a B=17 eager pass that writes decode0/topk_dump.rank*.pt (tree r2d-topk)
nice python3 -I notes/tp8dcp8/pdgap/extract.py runs/<run>/decode0/torch_prof/rank_0/*.gz runs/<run>/analysis/r0.pkl
nice python3 -I $L/prof_kernels.py runs/<run>/analysis/r0.pkl
```

Files: `notes/tp8dcp8/longrow/`:
- `topk_longrow_bench.py` and `kbench_job.sh`: the microbench.
- `longmix_bench.py`, `e2e_longrow.sh` and `hold_e2e.sh`: end to end.
- `tokenize_corpus.py`: the Kimi tokens of AIPerf's Shakespeare corpus, cached in `scratch/longrow/shakespeare_kimi.json`.
- `prof_kernels.py`: per-step kernel medians.
- `dump_stats.py`: what the real rows look like.
- `debug_split_ties.py`: the ±0 test-reference diagnosis.
- `unit_aiter_job.sh` and `hold*.sh`: the node jobs.

`driver/dp_solo_launch.sh` now passes `NIGHTLY_AITER` to the solo decode.
