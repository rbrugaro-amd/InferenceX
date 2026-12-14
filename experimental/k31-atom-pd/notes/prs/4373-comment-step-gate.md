Follow-up to the width gate: 5879b84d2 replaces the per-pass gate of 28ae4e7f8 with a per-step one, to keep the default path unchanged.

**Why.** The per-pass gate needed the packed loop split into a per-pass helper so one step could mix dense and packed passes, so flag-off runs executed refactored code. With the per-step gate, `_score_concat_passes` and `concat_passes` are back to exactly what's on main. The flag-off path is identical to main, and the PR goes from +521/−46 to +456/−7.

**Change.** `_dense_prefill_scored` now also requires the step's widest request to have `ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS` keys (16384). Otherwise the whole step is planned packed. A step is scored all dense or all packed, as in the first commit.

**What it gives up.** The two gates differ only on a step that splits into several passes, which takes more keys than the key workspace holds (`max_model_len` + a step's tokens), with one pass of only short requests. The per-step gate sends that pass dense as well. Measured with the key workspace cut to 300K, so that an 8K chunk at 290K plus 64 x 256 fresh requests split into two passes (MI355X, per-layer `score_topk`, median of 20):

| gate | flag off ms | flag on ms | on/off |
|---|---|---|---|
| per pass (28ae4e7f8) | 16.27 | 10.19 | 0.63x |
| per step (5879b84d2) | 15.98 | 10.24 | 0.64x |

The difference is within noise. The short pass's launches hide behind the long pass.

**Everything else is as before** (per-step gate, flag off -> on):

| step | off ms | on ms | on/off | |
|---|---|---|---|---|
| 16 x 1K fresh | 0.176 | 0.171 | 0.98x | packed |
| 64 x 256 fresh | 0.143 | 0.145 | 1.01x | packed |
| 128 x 128 fresh | 0.138 | 0.139 | 1.01x | packed |
| 8 x 2K on 8K ctx (10K keys) | 1.190 | 1.153 | 0.97x | packed |
| 4 x 4K on 12K ctx (16K keys) | 1.686 | 1.435 | 0.85x | dense |
| 8K @ 100K + 32 x 256 fresh | 4.985 | 3.984 | 0.80x | dense |
| 8K chunk @ 100K | 4.966 | 3.688 | 0.74x | dense |
| 8K chunk @ 300K | 15.638 | 10.018 | 0.64x | dense |

**Tests.** The GPU dense test covers:
- a dense step with a pass below the threshold (Triton);
- the same requests in one pass;
- a step with no request wide enough, which stays packed (the test checks that the packed path ran).

Results: the indexer suites give 786 passed and 2 skipped, the 2-rank DCP test passes under torchrun on both ranks, the CPU suites without aiter give 256 passed and 1 skipped, and `black` and `ruff` are clean.
