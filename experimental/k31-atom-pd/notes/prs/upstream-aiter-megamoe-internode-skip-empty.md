# PR draft: ROCm/aiter — MegaMoEInternode skip-empty experts (PR A of 2)

- Branch: `rbrugaro-amd/aiter:upstream/aiter-megamoe-internode-skip-empty`
- Head: `7a51b9ffbcd25fb8caf13efd01c35606e03ca39b`; base: ROCm/aiter `main` `6b029d131` (2026-12-09)
- Commits: `93c957500` (test: `--input-rows` / `--live-ranks`), `7a51b9ffb` (kernel change). aiter squash-merges, so the PR title becomes the commit.
- Follow-up: `upstream/aiter-megamoe-internode-decode` (PR B: live-row rail transfers and the deferred rail-return reap) is stacked on this branch. Open B after A merges, or open one PR from B if maintainers prefer it.
- Related: ROCm/aiter#9157 (our stale-L1 `expert_tile_map` fix, open). This branch does not depend on it, and the two merge without conflicts (`git merge-tree` is clean). The numbers below were measured with #9157 applied in both arms.
- Not opened. The user decides.

---

**Title:** `[FlyDSL] [Perf] MegaMoEInternode: skip experts with no routes on the unsplit path`

<!-- Need a reviewer or stuck? See CONTACTS.md for the contact of each area; CONTRIBUTE.md describes the review process. -->

## Summary

On the unsplit Stage1 path (`split_local=0`, every tuned row up to TPR 256), `MegaMoEInternode` now skips local experts that receive no route in a forward. GMM1 does not queue them and GEMM2 does not visit them. A decode-size call then streams only the weights of the experts it hits, not all local experts' W1/W2. A new constructor argument, `skip_empty_experts`, defaults to True. The kernel name gains `_se`. The op test gains `--input-rows` / `--live-ranks` (decode-step shapes) and `--no-skip-empty` (A/B).

## Motivation

A decode server runs the operator far below its capacity. On Kimi-K3/K3.1 DP16/EP16 decode with 4 speculative tokens, a rank carries 5-40 live rows, and often only a few ranks have rows at all. The operator's cost did not depend on the live rows:
- on the unsplit path every local expert owns a static tile group;
- an expert with no routes still had its group padded, queued for GMM1 and visited by GEMM2 (`static_g0`: "Even a zero-row expert owns one fully padded group");
- so every forward ran 56 x 24 GMM1 jobs and 56 x 7 GEMM2 units per rank (K3 at EP16) and streamed about 980 MB of FP4 weights per GPU, even at 1 live row.

FlyDSL ktrace at TPR 64 confirmed this: GMM1 + GEMM2 took about 165 us of a 285 us call at 1 live row per rank.

## Changes

- `stage1.py`, with `skip_empty`, on the unsplit path only:
  - an empty expert keeps its static group in the allocator, but consumer 0 does not complete its arrival count, so the group is never queued for GMM1;
  - the sealer leaves it out of the sorted view (num_valid, the GEMM2 permutation, tile_row padding);
  - the sealer stores the queued-group count into `tile_alloc` before it publishes `h1_queue_eos`. That count is the bound the GMM1 consumers exit on.
- The split path (`split_local=1`) never allocated groups for empty experts and is unchanged.
- `mega_moe_internode.py`: the `skip_empty_experts` constructor argument (default True) is passed to `compile_stage1`. It changes no memory layout, so `required_vmm_bytes` is unchanged. Docstring updated.
- `op_tests/multigpu_tests/test_megamoe_internode.py`:
  - `--input-rows N`: each rank passes min(N, TPR) live rows; the rest of the capacity is padding, as `forward()` sees it in a decode step;
  - `--live-ranks LIST`: only those ranks carry rows; needs `--paths fused --no-check`, because the MoRI reference and the small-op path cannot run a zero-row rank;
  - `--no-skip-empty`.

## Performance (if applicable)

Hardware and setup:
- 2 nodes x 8 MI355X, EP16, AMD Pollara 400 (VF), 8 rails. GPU2's rail was remapped to ionic_3 on this node pair because of a site link fault; both arms ran the same way.
- K3/K3.1 MoE shape: hidden 3584, inter 3072, 896 experts (56 per rank), top-16, a4w4, situv2, `comm_quant=fp8`, unsplit path.
- Software: aiter `0f8e5c18d` + #9157 (`80436ba22`), FlyDSL 0.5.3, mori 1.2.6.dev20261126.
- "after" kernel files are byte-identical to this branch's `stage1.py` once #9157's hunk is applied.
- Timing: GPU events around full graph replays (quant + kernel), the last 20 of 40 replays, us per forward, mean of the rank means.

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
| 2x8 MI355X EP16 | TPR 64, 1 live row/rank, eplb / random | 285 / 288 | 187 / 185 | -34% / -36% |
| 2x8 MI355X EP16 | TPR 64, 5 rows/rank, eplb / random | 290 / 289 | 230 / 216 | -21% / -25% |
| 2x8 MI355X EP16 | TPR 64, 10 rows/rank, eplb / random | 289 / 292 | 288 / 250 | 0% / -14% |
| 2x8 MI355X EP16 | TPR 64, 20 rows/rank, eplb / random | 290 / 291 | 292 / 279 | +1% / -4% |
| 2x8 MI355X EP16 | TPR 64, 40 rows/rank, eplb / random | 293 / 295 | 293 / 296 | 0% |
| 2x8 MI355X EP16 | TPR 64, 64 rows (full), eplb / random | 297 / 304 | 297 / 307 | 0% / +1% |
| 2x8 MI355X EP16 | TPR 64, 5 rows on 3 of 16 ranks (a profiled K3.1 decode window) | 284 | 194 | -32% |
| 2x8 MI355X EP16 | TPR 64, 5 rows on 8 of 16 ranks | 287 | 204 | -29% |
| 2x8 MI355X EP16 | TPR 64, 5 rows: permuted / zipf-1.0 / hot-rank0 | 287 / 291 / 287 | 220 / 265 / 268 | -23% / -9% / -7% |
| 2x8 MI355X EP16 | TPR 256, 1 row / 5 rows (eplb) | 445 / 447 | 279 / 361 | -37% / -19% |
| 2x8 MI355X EP16 | TPR 32, 32 rows (full), eplb (min) | 263.2 | 264.6 | +0.5% (noise) |

Once every local expert is hit (20 or more rows per rank at top-16 / 896 experts), there is nothing to skip and the cost is unchanged.

Reproduce, per node:

```
python3 op_tests/multigpu_tests/test_megamoe_internode.py --nnodes 2 --node-rank <r> --master-addr <ip> \
  --tpr-list 64 --fixtures eplb,random --paths fused --timing total --input-rows 5 [--no-skip-empty]
# light window:
...  --tpr-list 64 --fixtures eplb --paths fused --timing total --input-rows 5 --live-ranks 1,5,15 --no-check
```

## Testing

- [x] Unit tests added or updated: `--input-rows` / `--live-ranks` / `--no-skip-empty` in `op_tests/multigpu_tests/test_megamoe_internode.py`.
- [x] Performance benchmarks run (table above).
- [ ] Tested on MI250X
- [ ] Tested on MI300X: the operator is gfx950-only. Tested on MI355X (gfx950).

## Documentation

- [x] Docstrings updated: the `MegaMoEInternode` class docstring, `skip_empty_experts`.
- [ ] User guide updated
- [ ] Performance guide updated
- [ ] No documentation change is needed, with the reason stated below

## Dependencies

- [x] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

None. The new argument defaults to True, and the output equals the previous kernel's within the quantization floor (see validation). Pass `skip_empty_experts=False` to restore the old schedule.

## PR Self-Review

### Reviewed revision

`7a51b9ffbcd25fb8caf13efd01c35606e03ca39b`. Update this to the head SHA in the automated comment when the PR is opened.

### Behavior and intent

On the unsplit Stage1 path, an expert that receives no route in a forward is no longer padded, queued for GMM1 or included in GEMM2's sorted view. Before, every call paid the full-load GEMM cost, because every local expert's static group ran whether or not it had rows. Decode-size calls (a few live rows per rank) were 1.5-1.9x slower than needed. The split path already skipped empty experts. The GMM1 exit bound moves from "all static groups" to "queued groups", stored by the sealer into `tile_alloc` before it releases `h1_queue_eos`.

### Validation and unverified scope

Validated on 2 x 8 MI355X EP16, on aiter `0f8e5c18d` + #9157 with the same kernel files:
- All test checks pass: eager vs MoRI, graph replays, changed input, swapped routing, variable rows, all-empty rows. Fixtures: eplb / random / permuted / zipf-1.0 / hot-rank0. TPR 32 / 64 / 256.
- Changing-routing gate (harness hook, not in this PR): 336 graph replays. Each replay draws new routing concentrated on a random pool of 16-896 experts, with new inputs, and is compared row by row with the MoRI reference. Result: 0 rows with relL2 > 0.1; worst row relL2 0.029, the same FP4/FP8 floor as before the change.

Unverified:
- Not re-run on 2 nodes on this exact `main` base. The kernel files are identical apart from #9157's hunk; the operator wrapper and the test differ only by #9294 / #9006 / #8583, merged since `0f8e5c18d`.
- Only the K3/K3.1 shape was timed. MI300X is not applicable.
- Black 26.10.1 and ruff 0.16.0 pass on the touched files. Python byte-compile passes.

### PR-specific question

_To answer from the automated PR Self-Review comment once the PR is open._

### Changed op tests

`op_tests/multigpu_tests/test_megamoe_internode.py`:
- `--input-rows` and `--live-ranks` time the operator at decode-step shapes (live rows below capacity, rows on only some ranks). The existing options only drove full-capacity inputs or a dumped route file, so they could not show the change.
- `--no-skip-empty` gives an in-process A/B.

Not redundant: no other op test drives MegaMoEInternode below capacity.
