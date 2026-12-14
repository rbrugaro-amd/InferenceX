Good catch, thanks. You were right: with the flag on, a step of only short requests went dense, which meant one logits + top-k launch pair per request where the packed path runs a few bands. The fix alone is 28ae4e7f8. I also rebased the branch on main 51ba0aa84, sorry for the force-push.

**Fix.** `concat_passes(dense_min_keys=)` now lists a pass's requests only when the pass's widest request has at least `ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS` keys (16384), and the builder passes that threshold in. `score_topk` follows each pass's plan, so one step can hold both kinds of pass: dense passes are scored request by request, the others on the packed path. I split `_score_concat_pass` out of the packed loop's body for this, without changing it.

**Many-short-request steps.** Per-layer `score_topk` through the builder's real plan on MI355X (K3.1 indexer: 32 x 128, k=2048, 1.5 GiB plane), median of 20. Each run has its own flag-off baseline:

| step | before fix: off / on ms | on/off | after fix: off / on ms | on/off |
|---|---|---|---|---|
| 16 x 1K fresh | 0.173 / 1.004 | 5.80x | 0.177 / 0.173, packed | 0.98x |
| 64 x 256 fresh | 0.146 / 3.755 | 25.8x | 0.143 / 0.144, packed | 1.00x |
| 128 x 128 fresh | 0.141 / 7.409 | 52.7x | 0.137 / 0.137, packed | 1.01x |
| 8 x 2K on 8K ctx (10K keys) | 1.202 / 1.248 | 1.04x | 1.190 / 1.151, packed | 0.97x |
| 4 x 4K on 12K ctx (16K keys) | 1.671 / 1.389 | 0.83x | 1.702 / 1.430, dense | 0.84x |
| 8K @ 100K + 32 x 256 fresh | 5.015 / 3.888 | 0.78x | 5.051 / 3.982, dense | 0.79x |
| 8K chunk @ 100K | 4.864 / 3.715 | 0.76x | 5.091 / 3.686, dense | 0.72x |
| 8K chunk @ 300K | 15.638 / 10.075 | 0.64x | 15.567 / 10.043, dense | 0.65x |

In a mixed pass (the 100K + 32 x 256 row), the short requests still go dense, but they cost almost nothing there. Most likely their launches overlap the long request's kernels, which come first in that pass.

**Tests.**
- CPU: the pass gate at each threshold.
- GPU: one step with a packed pass and a dense pass; a dense pass holding one short request (Triton) and one wide request (HIP); and a step with no pass wide enough. Each is checked against dense scoring of every key, and the test asserts which passes ran packed.
- Results: the indexer suites give 791 passed and 2 skipped; those 2 are torchrun-only, and the 2-rank DCP test passes under torchrun on both ranks. `black` and `ruff` are clean.
