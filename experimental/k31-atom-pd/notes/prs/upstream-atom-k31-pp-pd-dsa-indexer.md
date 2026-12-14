# PR draft: ROCm/ATOM — Kimi-K3.1 P/D from a PP prefill with the DSA indexer

- Branch: `rbrugaro-amd/ATOM:upstream/atom-k31-pp-pd-dsa-indexer`. Base: ROCm/ATOM `main` `5c3ac03ec`
  (2026-12-09).
- Two commits:
  - `e659389f1` feat(kimi-k3.1): P/D from a PP prefill with the DSA indexer (from `57e9b408f`).
  - `03133cd54` fix(pp-pd): a stage without the drafter counts no draft MLA rows for a pool-owning draft (from
    `23e424bc5`).
- Changes from the validated commits:
  - two test class attributes are tuples (ruff RUF012);
  - the ring-under-PP tests that come with our DSpark ring work (ROCm/ATOM#4102 follow-up) are left out, because
    `main` has no ring.
- Upstream overlap: none found. `main` still raises `NotImplementedError` for this case
  (`kimi_mla_gdn_attn.py`: "does not support pipeline parallelism with a sparse MLA indexer"). No open PR changes it.
  Related merged PRs: #4140 (PP producer keeps no saved prefill on a stage) and #3901 (per-request state sent whole on
  P/D, PP stages that hold none).
- Not opened. The user decides.

---

**Title:** `feat(kimi-k3.1): P/D from a pipeline-parallel prefill with the DSA indexer`

## Why

Kimi-K3.1 has a DSA sparse-attention indexer on its MLA layers. Disaggregated serving from a PP prefill is refused
today: `_KimiMLAGDNCommon.get_kv_transfer_tensors` raises because "a sparse MLA model's indexer regions have no such
placement".

Their placement does exist. The base `AiterMLAMetadataBuilder.get_kv_transfer_tensors` already numbers a PP stage's
MLA rows and DSA index rows in the PP=1 peer's order: MLA rows by full-attention layer, then index rows after every
KV row. Only the Kimi hybrid override refuses. Its `_pp_consumer_region_indices` places MLA rows only, and so cannot
take the index regions.

Without this change, the only P/D layout for K3.1 with a DP-attention decode is a PP=1 prefill. A DP-attention
decode is TP1 per rank, and Mooncake needs decode TP % prefill TP == 0 for the KDA slot state, so the prefill must
be TP1. Without PP that means one GPU per prefill, which does not fit the model. In practice this refusal is what
blocks K3.1 PP8 x TP1 prefill -> DP16 / EP16 decode.

## What changed

1. **`kimi_mla_gdn_attn.py`.**
   - Drop the PP + sparse-indexer refusal.
   - Under PP with a sparse MLA model, place only the MLA rows and the KDA slots in the hybrid.
   - The index rows keep the base builder's placement.
   - The hybrid checks that the base builder's MLA half equals its own MLA placement. If they disagree it raises
     `RuntimeError` naming both, instead of letting a transfer write one layer's KV over another's.
   - Dense-MLA K3 is unchanged.
2. **`aiter_mla.py` `_global_num_draft_layers`.**
   - A draft with a KV pool of its own adds no rows to the target pool's global layout. The DSpark window draft is
     such a draft.
   - Under PP only the last stage builds the drafter (`draft_kv_builder`), so the other stages answered from the
     draft config and counted its layers. They then numbered the peer's index regions past the end.
   - Every stage now asks the config (`draft_owns_kv_pool`) as well.

## Tests

- `tests/test_gdn_state_relocation.py`:
  - a sparse-MLA PP stage keeps the base builder's MLA + index consumer indices and places its KDA slots;
  - a base placement that disagrees with the hybrid's MLA placement raises;
  - a PP stage without the drafter counts no draft rows for a pool-owning draft, and counts them when the draft
    shares the pool;
  - the existing dense-K3 PP placement tests are unchanged.
- Results on this branch:
  - `rocm/atom-dev:nightly_202612071510`, MI355X: `tests/test_gdn_state_relocation.py` 35 passed. Neighbouring suites: `test_mha_pp_pd_transfer.py`, `test_pp_config_refusals.py`, `test_draft_kv_builder.py`, `test_sparse_mla_plan_dispatch.py` and `test_kimi_k31_config.py`, 148 passed.
  - CPU, no aiter (as the CI unit job): this file needs the GPU stack (`require_gpu_stack`), so it skips there, like
    its existing tests.
- `black` and `ruff check` are clean on the touched files.

## Validation on GPUs

- **Tree:** the same two commits on the K3.1 deployment tree (ATOM `e0511571f` lineage), MI355X, Spur cluster.
- **Smoke:** 1P PP8 x TP1 prefill -> 1D DP16 / EP16 decode (2 nodes), Mooncake. Correct outputs.
- **With the DSpark drafter** (on top of the #4102 ring, which is not in this PR): GSM8K 0.9925 (400-question
  subset).
- **AgentX C=64**, 24 GPUs (1 prefill node + 2 decode nodes): 1,952 out tok/s and TTFT p50 2.98 s, with the full
  optimisation stack.

## Risks

- The change only affects P/D with PP > 1 on Kimi-K3.1 / sparse-MLA hybrids. Those were refused before, so no
  working configuration changes behaviour.
- `_global_num_draft_layers` now also returns 0 when the config says the draft owns its pool. Before, a non-last PP
  stage of such a draft counted the draft's layers, which was wrong. A draft that shares the target pool is
  unchanged (tested).
- MoRIIO with PP stays refused, as before.

## Not covered

- A P/D run on ATOM `main` itself. It needs 3 nodes, and K3.1's drafter needs #4102, so a main-based P/D run is a
  no-drafter run. The data gap is one 3-node no-drafter P/D smoke + GSM8K on this branch over a nightly image.
