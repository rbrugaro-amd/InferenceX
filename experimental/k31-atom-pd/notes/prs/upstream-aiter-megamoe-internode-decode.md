# PR draft: ROCm/aiter — MegaMoEInternode two-node decode: live-row rail transfers + deferred return reap (PR B of 2)

- Branch: `rbrugaro-amd/aiter:upstream/aiter-megamoe-internode-decode`
- Head: `2d81040260d93a5526acb635b885726ccf6d30aa`; base: ROCm/aiter `main` `6b029d131` (2026-12-09)
- Commits:
  - `93c957500` test `--input-rows` / `--live-ranks`;
  - `7a51b9ffb` skip-empty (= PR A, `upstream/aiter-megamoe-internode-skip-empty`);
  - `1a6644cd4` live-row rail transfers;
  - `2d8104026` deferred rail-return reap.
- Plan:
  - open this after PR A merges, rebased so its diff is the last two commits;
  - or, if maintainers prefer one review, open it alone with the four commits (the combined numbers are in the last table).
- Related: ROCm/aiter#9157 (our stale-L1 fix, open). This branch merges with it cleanly, and the measurements had #9157 applied in every arm.
- Not opened. The user decides.

---

**Title:** `[FlyDSL] [Perf] MegaMoEInternode: two-node rail transfers sized by the live rows; drain the rail return one forward later`

<!-- Need a reviewer or stuck? See CONTACTS.md for the contact of each area; CONTRIBUTE.md describes the review process. -->

## Summary

Two changes to the two-node (EP16) `MegaMoEInternode`, both for decode-size calls. Each has a constructor argument (default True) and a test switch for A/B.

1. `live_rail_rows`: the rail carries only a call's live rows instead of the full `max_tok_per_rank` capacity, in both directions:
   - dispatch: records and fan-out;
   - combine: return and cross-node reduce.

   Kernel names gain `_lr`; the test gains `--no-live-rail`.
2. `defer_return_reap`: Stage2's QP-owner CTAs drain the previous forward's rail-return completion instead of waiting for this forward's. The kernel no longer ends one rail round trip after the cross-node reduce. Kernel names gain `_dr`; the test gains `--no-defer-reap`.

## Motivation

With experts that receive no routes skipped (PR A), a decode call's remaining cost is mostly communication: about 55 us of dispatch and 60-75 us of combine at TPR 64. Two parts of it scaled with the capacity or with a round trip, not with the work.

- **Full-capacity rail traffic.**
  - Every dispatch posted `capacity x record bytes` per rail pair.
  - The receiver parsed and fanned out every record.
  - The combine reduced and returned every capacity token.
  - At TPR 64 and 5 live rows, that is 256 KiB posted where 20 KiB is live. At TPR 256 it is 4x more.
- **Last-CTA rail round trip.** In Phase 2, QP owner 0 waited for the CQ completion of this forward's rail return. On two nodes one chunk per QP is typical at decode sizes. ktrace at TPR 64 / 20 rows showed CTA 0 leaving 13.6 us after the median CTA in 153 of 160 launches, and the kernel ended with it.

## Changes

**`live_rail_rows`** (two nodes, legacy single-window layout, unsplit path, capacity <= 1024):
- Each rank posts only its live records (QP 0 at least record 0). Before the release fence that already precedes the post, it stores its live row count in the spare tail dword of record 0.
- The receiver reads that count after the ready words. The remote slot-mask parse and fan-2 cover only the sender's rows; the masks of the rest are written empty.
- `single_kernel.py` runs Stage2 over max(own live rows, rail peer's live rows). Both sides of the rail pair compute the same value, so the return chunks and the cross-node reduce shrink too.
- Capacity rows past that count are written as zeros, so `forward(slice_output=False)` is unchanged.
- `MegaMoEInternode._run` passes the live token count as Stage2's row count when the path is enabled.

**`defer_return_reap`** (two nodes, no `token_ready`):
- Phase 2 stores this forward's request in its `S_REQ` scratch slot, which is unused on that path, and waits on the previous forward's request.
- The return data, its ready words and the doorbell are unchanged, so the peer sees them exactly as before.
- The node accumulator is parity-planed, so the previous forward's source buffer is drained before the next forward on its parity writes it.

Neither change alters the memory layout or `required_vmm_bytes`. Both are documented in the class docstring.

## Performance (if applicable)

Hardware and setup are the same as PR A:
- 2 nodes x 8 MI355X, EP16, Pollara 400 VFs; GPU2's rail remapped to ionic_3 in every arm.
- K3/K3.1 MoE (hidden 3584, inter 3072, 896 experts, top-16, a4w4 situv2, `comm_quant=fp8`).
- aiter `0f8e5c18d` + #9157, FlyDSL 0.5.3, mori 1.2.6.dev20261126.
- The kernel files (`stage1.py`, `stage2.py`, `single_kernel.py`) are byte-identical to this branch with #9157's hunk applied.
- GPU events over graph replays, us per forward, mean of the rank means.

Each step against the previous one, at TPR 64 (eplb / random):

| Hardware | Workload/configuration | skip-empty (PR A) | + live rail | + deferred reap | Change vs PR A |
|----------|------------------------|-------------------|-------------|-----------------|----------------|
| 2x8 MI355X EP16 | 1 live row/rank | 187 / 185 | 174 / 172 | 164 / 161 | -12% / -13% |
| 2x8 MI355X EP16 | 5 rows/rank | 230 / 216 | 214 / 206 | 204 / 190 | -11% / -12% |
| 2x8 MI355X EP16 | 10 rows/rank | 288 / 250 | 271 / 234 | 265 / 233 | -8% / -7% |
| 2x8 MI355X EP16 | 20 rows/rank | 292 / 279 | 277 / 267 | 268 / 257 | -8% / -8% |
| 2x8 MI355X EP16 | 40 rows/rank | 293 / 296 | 285 / 374* | 272 / 275 | -7% / -7% |
| 2x8 MI355X EP16 | 64 rows (full) | 297 / 307 | 299 / 305 | 283 / 294 | -5% / -4% |
| 2x8 MI355X EP16 | 5 rows on 3 of 16 ranks | 194 | 166 | 146 | -25% |
| 2x8 MI355X EP16 | 5 rows on 8 of 16 ranks | 204 | 200 | 189 | -7% |
| 2x8 MI355X EP16 | TPR 256, 1 row / 5 rows (eplb) | 279 / 361 | 188 / 249 | 180 / 238 | -35% / -34% |

\* One slow-rank outlier in that run (its max-rank p50 was 296).

All three changes (PR A + this PR) against the pre-PR kernel, TPR 64:

| Workload | Before | After | Change |
|---|---|---|---|
| 1 row/rank (eplb / random) | 285 / 288 | 164 / 161 | -42% / -44% |
| 5 rows/rank | 290 / 289 | 204 / 190 | -30% / -34% |
| 20 rows/rank | 290 / 291 | 268 / 257 | -8% / -12% |
| 64 rows (full) | 297 / 304 | 283 / 294 | -5% / -3% |
| 5 rows on 3 of 16 ranks | 284 | 146 | -49% |
| TPR 256, 5 rows (eplb) | 447 | 238 | -47% |

Reproduce, per node, toggling `--no-live-rail` / `--no-defer-reap`:

```
python3 op_tests/multigpu_tests/test_megamoe_internode.py --nnodes 2 --node-rank <r> --master-addr <ip> \
  --tpr-list 256,64 --fixtures eplb,random --paths fused --timing total --input-rows 5
```

## Testing

- [x] Unit tests added or updated: `--no-live-rail` and `--no-defer-reap` in `op_tests/multigpu_tests/test_megamoe_internode.py`.
- [x] Performance benchmarks run (tables above).
- [ ] Tested on MI250X
- [ ] Tested on MI300X: the operator is gfx950-only. Tested on MI355X.

## Documentation

- [x] Docstrings updated: the class docstring, `live_rail_rows` and `defer_return_reap`.
- [ ] User guide updated
- [ ] Performance guide updated
- [ ] No documentation change is needed, with the reason stated below

## Dependencies

- [x] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

None. Both arguments default to True, and the output is unchanged: capacity rows past the live count are zero-filled as before. False restores the previous behavior per feature.

## PR Self-Review

### Reviewed revision

`2d81040260d93a5526acb635b885726ccf6d30aa`. Update this to the head SHA in the automated comment when the PR is opened.

### Behavior and intent

- **Rail traffic.** The two-node rail moved full-capacity records and returns whatever the live row count was. It now moves the live rows only. The count travels in record 0's spare tail dword, behind the existing release fence. Both rail peers run Stage2 over the same max(live, peer live) so that the cross-node reduce stays symmetric.
- **Return reap.** The QP owners' wait for the rail-return CQE moves one forward later. The send path is unchanged.

The behavior is insufficient today because, after PR A, small calls are communication-bound: the full-capacity transfer and the trailing round trip are 20-40% of a 5-row call.

### Validation and unverified scope

Validated on 2 x 8 MI355X EP16 (aiter `0f8e5c18d` + #9157, the same kernel files):
- All test checks pass.
- Changing-routing graph-replay gate against the MoRI reference: 192 replays at TPR 64, 96 at 256 and 48 at 32 for live rail, then 192 / 48 / 48 for deferred reap. Worst row relL2 0.029, the FP4/FP8 floor.
- Asymmetric live-row gate: eager calls where every rank draws its own random live-row count, including 0, compared with the padded full-capacity call. 288 calls per step, all bitwise equal.
- The gates are harness hooks and are not in this PR.

Unverified:
- Not re-run on 2 nodes on this `main` base. The kernel files are identical apart from #9157's hunk; the wrapper and test differ by #9294 / #9006 / #8583.
- More than two nodes and the windowed (TPR > 1024) layout: the live rail is off there by construction, and the deferred reap is two-node only.
- Teardown with one return request still pending. The next forward drains it. A destroy or capacity switch with no further forward leaves one completion unreaped. No test run hung, but no test covers that case. Reviewers should confirm the teardown path tolerates it, or ask for an explicit drain on close.
- Black 26.10.1 and ruff 0.16.0 pass on the touched files. One `# noqa: SIM102` on a `const_expr` guard follows the FlyDSL precedent: merging it into one `if` would mix trace-time and run-time conditions.

### PR-specific question

_To answer from the automated PR Self-Review comment once the PR is open._

### Changed op tests

`op_tests/multigpu_tests/test_megamoe_internode.py`: `--no-live-rail` and `--no-defer-reap` give in-process A/B of each feature at the shapes `--input-rows` / `--live-ranks` (PR A) drive. Not redundant: no other test exercises the two-node rail below capacity.
