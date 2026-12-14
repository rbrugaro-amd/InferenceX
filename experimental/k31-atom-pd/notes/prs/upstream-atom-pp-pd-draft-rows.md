# PR draft: ROCm/ATOM: under PP, a stage without the drafter counts no draft MLA rows for a pool-owning draft

Status 2026-12-10: **READY after ROCm/ATOM#3629** (or offered for folding into #3629; see
`comments-2026-12-10.md`). Nothing pushed or posted.

- Source commit: `03133cd54` on rbrugaro-amd/ATOM `upstream/atom-k31-pp-pd-dsa-indexer` (base main `5c3ac03ec`).
- Why the plan changed: the first commit of that branch (`e659389f1`, "P/D from a PP prefill with the DSA indexer") is
  covered by open **ROCm/ATOM#3629** (MengqingCao, "send a PP prefill's index cache to a DCP decode", updated 12-10). It
  drops the same `NotImplementedError`, keeps the base builder's index placement past the MLA rows and checks the splice
  point, as ours does. Cherry-picking ours onto #3629's head conflicts in the same lines. So commit 1 becomes a comment on
  #3629, and only this fix stays as our PR.
- Dry-run: `03133cd54` applies clean onto main `f74a2976a` and onto #3629's head `f2f0cafa2`; ruff clean.
- Main now has #4102 (DSpark window drafter with its own KV pool, merged 12-10) and `draft_owns_kv_pool`, so the bug can
  trigger on main as soon as PP P/D with the indexer is admitted (#3629).
- Rebase checklist: author already `Rita Brugarolas <Rita.BrugarolasBrufau@amd.com>`; expand the one-line commit body
  (text below); black/ruff; self-scan.
- Data to take: the relocation test on #3629's head + this commit (CPU/GPU stack, ~15 min). Optional: a PP8 -> DP decode
  P/D smoke with the DSpark drafter on #3629 + this commit (3 nodes, ~1 h).

---

**Title:** `fix(pp-pd): a PP stage without the drafter counts no draft MLA rows for a pool-owning draft`

## Why

`AiterMLAMetadataBuilder._global_num_draft_layers` decides how many draft MLA layers sit in the target pool's global
KV / index-cache layout. A draft with a KV pool of its own (the K3.1 DSpark window drafter, #4102) adds none. The
builder checks this with `hasattr(runner, "draft_kv_builder")`.

Under PP only the last stage builds the drafter. The other stages fall through to the draft config and count its
layers, so they number the PP=1 peer's regions differently from the last stage. With a sparse MLA model the index
regions come after every MLA row, so the non-last stages place their index regions past the end of the peer's list.
This shows up once a PP prefill can send its index cache (#3629).

## What changed

`_global_num_draft_layers` also returns 0 when `draft_owns_kv_pool(runner.config)`, so every stage numbers the peer's
regions the same way. A draft that shares the target pool is unchanged.

## Tests

`tests/test_gdn_state_relocation.py`: a PP stage without the drafter counts no draft rows for a pool-owning draft, and
counts them when the draft shares the pool.

Results on `upstream/atom-k31-pp-pd-dsa-indexer` (main `5c3ac03ec` + the two commits), `rocm/atom-dev:nightly_202612071510`,
MI355X: `tests/test_gdn_state_relocation.py` 35 passed; neighbouring suites (`test_mha_pp_pd_transfer.py`,
`test_pp_config_refusals.py`, `test_draft_kv_builder.py`, `test_sparse_mla_plan_dispatch.py`, `test_kimi_k31_config.py`)
148 passed.

## Validation on GPUs

On the K3.1 deployment tree (ATOM `e0511571f` lineage), the same fix inside our PP P/D change: 1P PP8 x TP1 prefill ->
1D DP16/EP16 decode with the DSpark drafter (Mooncake, 3 MI355X nodes), GSM8K 0.9925 on 400 questions. Not run on main
or on #3629's head.

## Risks

Only PP > 1 with a pool-owning draft is affected. Before #3629 that combination is refused for sparse-MLA models, so no
working configuration changes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
