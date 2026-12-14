# PR draft: ROCm/ATOM — dense HIP scoring for the FP8 DSA prefill indexer (`ATOM_DSA_PREFILL_DENSE_HIP`)

- Branch: `rbrugaro-amd/ATOM:upstream/atom-dsa-prefill-dense-hip`.
- Head `049d004c1` (one commit). Base: ROCm/ATOM `main` `5c3ac03ec` (2026-12-09).
- Origin: `1adc57412` + `a8cb93326` on `infx/k31-dspark-ep-prefill-dsa`, squashed into one commit. The diff to the
  validated commits:
  - env docs rows added;
  - one unused test variable renamed for ruff.
- Related open PR: ROCm/ATOM#4324 (whx-sjtu), "DSA indexer: aiter's sampled stable top-k for wide prefill bands". It
  routes the **non-packed, stable** `_score_paged` bands (TP8) to aiter's sampled stable top-k. This PR changes the
  **packed concat FP8 path, non-stable** (single scoring rank: TP1, PP stages), which #4324 leaves alone, and also
  replaces the logits kernel there. The two PRs do not overlap in code (#4324 touches `score_topk`'s `_score_paged`
  call, `indexer_forward.py` and a new `sampled_select.py`) and can land in either order. If #4324 lands first, its
  `sampled_select` helper could serve this path's top-k too. Mention #4324 in the PR.
- **Opened 2026-12-09 as https://github.com/ROCm/ATOM/pull/4373** (body as posted: `upstream-atom-dsa-prefill-dense-hip.BODY.md`).

---

**Title:** `perf(dsa-indexer): dense HIP prefill scoring for the packed FP8 indexer (ATOM_DSA_PREFILL_DENSE_HIP, default off)`

## Why

On a single scoring rank (Kimi-K3.1 PP8 x TP1 prefill: no DCP, no PCP split), the FP8 DSA prefill indexer packs a
step's rows end to end into the logits plane (`concat_passes` bands). It scores them with the Triton/Gluon
`fp8_mqa_logits` and takes each row's top-2048 with the FlyDSL one-block per-row kernel, which reads a long row twice.
At 100K-1M context the indexer is 10-20% of a PP stage's prefill step.

aiter now has two faster kernels for exactly this layout:
- a HIP gfx950 `fp8_mqa_logits` (aiter #7183, 32 heads x 128);
- `top_k_per_row_prefill_sampled`, which samples a threshold, compacts the candidates in one read of the row and runs
  an exact select.

Both want a dense `[rows, keys]` logits view, not the packed one.

## What changed

All of it is behind `ATOM_DSA_PREFILL_DENSE_HIP` (default `0`). With the flag off, the plan carries no requests and
every path is unchanged; a test covers this.

**Planning: `indexer/workspace.py`, `attentions/aiter_mla.py`.**
- `concat_passes(dense=True)` also lists each pass's requests in `ConcatPass.requests`: each request's rows in the
  step and its keys within the pass's gathered keys.
- The packed plan is still made. It is the fallback.
- The builder asks for dense passes (`_dense_prefill_scored`) only when all of these hold:
  - `dcp_world_size == 1`;
  - no PCP split;
  - aiter's HIP kernel serves the indexer shape (`score.dense_hip_supported`).
- `dense_band_rows` sizes a request's bands within the existing logits plane, in whole 32-row tiles of the HIP kernel.
  No new memory is allocated.

**Scoring: `indexer/score.py`.**
- `_score_concat_passes_dense` scores each planned request into a dense view of the plane. The logits kernel is:
  - the HIP kernel from `ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS` keys (16384) up;
  - the Triton kernel below that.
- The top-k is:
  - `top_k_per_row_prefill_sampled` from `ATOM_DSA_PREFILL_SAMPLED_MIN_KEYS` keys (131072) up, when aiter's
    `topk_sampled_supports` takes the shape;
  - `top_k_per_row_prefill` otherwise.
- Ids stay request-local, as on the packed path.
- These cases keep the packed path unchanged: a stable top-k, a tuple/FP4 query, non-contiguous inputs, and an aiter
  without the kernels (guarded import).
- `ATOM_DSA_PREFILL_DENSE_HIP_CHECK=1` is a debug switch. It rescores each dense step on the packed path and logs the
  recall and whether the id counts are equal. It is slow and meant for validation.

**Docs.** The four variables are documented in `docs/environment_variables.md`.

## Flags and defaults

| Variable | Default | Meaning |
|---|---|---|
| `ATOM_DSA_PREFILL_DENSE_HIP` | 0 | Dense HIP scoring on the packed FP8 prefill indexer, where eligible. |
| `ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS` | 16384 | Fewer keys: Triton logits into the dense view. |
| `ATOM_DSA_PREFILL_SAMPLED_MIN_KEYS` | 131072 | Narrower rows: `top_k_per_row_prefill` instead of the sampled top-k. |
| `ATOM_DSA_PREFILL_DENSE_HIP_CHECK` | 0 | Debug recall log against the packed path. |

## Tests

New tests:
- `tests/model_ops/test_indexer_workspace.py` (CPU): dense pass planning (members per pass, empty requests skipped,
  refused for `world > 1`) and the `dense_band_rows` arithmetic.
- `tests/model_ops/test_indexer_packed_concat.py` (GPU), dense path against dense scoring of every key, over:
  - HIP or Triton logits;
  - sampled or per-row top-k;
  - request-local or global ids;
  - ubatch prefix.

  The same file also checks that a stable top-k falls back to packed, that the flag off plans packed, and the check
  log.

Results on this branch:
- **CPU (`rocm/atom-dev:nightly_202612071510`, no GPU):** `test_indexer_workspace.py`, `test_dsa_indexer_plan.py`,
  `test_dsa_indexer_dispatch.py`, `test_indexer_topk_row_window.py` and `test_envs.py` give 256 passed, 1 skipped.
- **GPU (MI355X, same image):** `test_indexer_packed_concat.py`: 58 passed, 2 skipped (the 2 need `torchrun --nproc-per-node=2`). The neighbouring indexer suites gave 459 passed: `model_ops/test_sparse_indexer_chunk.py`, `model_ops/test_indexer_rows.py`, `model_ops/test_indexer_layout.py`, `test_mixed_indexer_gpu.py`, `test_indexer_logits_alignment_tail.py` and `test_dsa_indexer_opt.py`. The image's aiter (`e62e1a7e3`) has both kernels (`fp8_mqa_logits.is_supported(32, 128)` is True).
- **On the validated tree** (ATOM `e0511571f` lineage, prefill image, GPU 0): 593 passed and 2 skipped. The 2 skips
  are torchrun-only DCP tests, which are also skipped on the base. This covered `test_sparse_indexer_chunk`,
  `test_indexer_rows`, `test_dsa_indexer_{plan,dispatch}` and `test_indexer_topk_row_window`.
- `black` and `ruff check` are clean on the touched files.

## Performance

**Serving, end to end.**
- Setup: Kimi-K3.1 Pro FP4, standalone PP8 x TP1 prefill on one MI355X node (split `12x7,9`), random-token prompts,
  `max_tokens=1`, prefix cache off.
- Both arms use the same tree; the only difference is the flag.
- The tree is ATOM `e0511571f` (a K3.1 deployment image branch, not this PR's base). The code under test is this
  PR's commit; `score.py` and `workspace.py` are identical between that tree and `main`.

| prompts | flag off tok/s | flag on tok/s | change | p50 latency off / on |
|---|---|---|---|---|
| 24 x 100K, conc 12 | 43,487 | 44,453 | **+2.2%** | 22.8 / 22.2 s |
| 8 x 300K, conc 8 | 42,840 | 48,303 | **+12.8%** | 36.8 / 31.4 s |

The gain grows with context. A 100K prompt's chunks average about 50K keys, where the indexer is a small part of the
step.

**One indexer band.**
- Setup: 32 heads x 128, k=2048, FP8 keys, MI355X, random data, medians of 10.
- base = packed Gluon logits + FlyDSL one-block top-k (today). hipS = this PR's dense path.

| N keys | rows/band | base band ms | hipS band ms | speedup | recall |
|---|---|---|---|---|---|
| 131072 | 3072 | 2.686 | 1.771 | 1.52x | 1.0000 |
| 262144 | 1536 | 2.618 | 1.751 | 1.49x | 1.0000 |
| 485000 | 830 | 2.740 | 1.889 | 1.45x | 1.0000 |
| 1000000 | 402 | 2.741 | 1.950 | 1.41x | 1.0000 |

The same band bench, re-run on 2026-12-09 in `rocm/atom-dev:nightly_202612071510` (aiter `e62e1a7e3`), MI355X GPU 0:

| N keys | rows/band | base band ms | hipS band ms | speedup | layer ms @8192 rows, base -> hipS | recall |
|---|---|---|---|---|---|---|
| 65536 | 6144 | 2.544 | 1.777 | 1.43x | 5.09 -> 3.55 | 1.0000 |
| 131072 | 3072 | 2.565 | 1.631 | 1.57x | 7.69 -> 4.89 | 1.0000 |
| 262144 | 1536 | 2.591 | 1.618 | 1.60x | 15.54 -> 9.71 | 1.0000 |
| 485000 | 830 | 2.661 | 1.788 | 1.49x | 26.61 -> 17.88 | 1.0000 |

In this bench the HIP and Gluon logits differ by at most a 1.8e-7 relative difference.

## Accuracy

The dense path is not bitwise equal to the packed path: different kernels give bitwise-different logits, so near-tie
ids can swap. Measured on real activations inside the server with `ATOM_DSA_PREFILL_DENSE_HIP_CHECK=1`:
- **Coverage:** 7,368 dense indexer calls, covering 59.3M query rows. The prompts were the 8x30K warm-up, 50K / 200K /
  400K probes and 2 x 300K.
- **Recall:** mean recall against the packed path is 0.9999996. 0.11% of rows differ in exactly one of 2048 ids (worst
  row 2047/2048). `counts_equal=True` everywhere.
- **Greedy next token** on the fixed 50K / 200K / 400K prompts: identical at 50K and 200K. At 400K the flag-off arm
  itself flips between two tokens across repeats, and the flag-on arm gives one of them twice.
- **GSM8K (P/D, real AL)** through a full K3.1 stack with this flag on: 0.9925 on 400 questions. That stack was PP8
  prefill -> DP16 decode with the DSpark drafter; the baseline configuration scored the same, 0.9925.

## Risks

- Default off. With the flag on, the selection can differ in near-tie ids, as with any kernel change.
- The dense path only takes eligible steps. DCP, PCP, a stable top-k (TP > 1 paths) and FP4 queries keep the packed
  path.
- First use JIT-builds `module_fp8_mqa_logits` and `module_top_k_per_row_sampled` if the aiter build did not prebuild
  them.
- The sampled top-k's speed depends on the score distribution. aiter fitted its thresholds on randn data, but our
  serving A/B on real activations shows the gain holds.

## Not covered

- A P/D end-to-end A/B of this flag alone (C=64 AgentX). Measured only inside the full stack.
- The two highest-context points (300K) are single runs. A repeat A/B was planned and cancelled.
