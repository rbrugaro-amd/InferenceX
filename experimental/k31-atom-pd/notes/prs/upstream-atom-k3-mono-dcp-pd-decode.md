# PR draft: ROCm/ATOM: K3 mono decode behind a Mooncake P/D decode with decode CP (`ATOM_K3_MONO_DCP_PD_DECODE`)

Status 2026-12-10: **READY-after-rebase**. Nothing pushed or posted.

- Source commit: `7f5d7675e` on rbrugaro-amd/ATOM `infx/k31-tp8dcp8-mono-decode-pd` (base `2316b3a7a` + our #2980
  backport `910876df8`; #2980 is on main since 12-08, so only `7f5d7675e` is needed).
- Dry-run onto main `f74a2976a`: one adjacent-row conflict in `docs/environment_variables.md` (keep both); code applies;
  `ruff F821/F811/F401/F841` clean.
- Rebase checklist: author is `rbrugaro <>` (empty e-mail) on the source commit: re-author as
  `Rita Brugarolas <Rita.BrugarolasBrufau@amd.com>`; black/ruff; `review-pr` self-scan.
- Upstream check (2026-12-10): `_served_connectors` on main still refuses a Mooncake consumer under decode CP; no open
  PR relaxes it. Background: #2786 (merged 11-14, first Mooncake mono decode, DCP1 only), issue #3369 (mono mailbox
  stalls next to copy kernels, mitigated by #3350).
- For our deployment this also needs `upstream-atom-k3-mono-fb-bf16.md` (our online quant keeps f_b bf16). Upstream's
  TP8 recipe does not exclude f_b, so this PR stands alone for it.

---

**Title:** `feat(kimi-k3): serve mono decode behind a Mooncake P/D decode with decode CP (ATOM_K3_MONO_DCP_PD_DECODE)`

## Why

K3 mono admits a Mooncake `kv_consumer` only without decode CP (#2786: "mono has never served one behind a
connector"). A TP8/DCP8 P/D decode therefore runs the production decode and logs
`Kimi-K3 mono decode off: KV connector mooncake`, although mono serves the same TP8/DCP8 decode without a connector
(`recipes/Kimi-K3.1.md`: aggregated TP8/DCP8 +12% at C64).

The connector check exists because a copy kernel on another stream can hold CUs that the resident mono grid spins on
(#3369). A K3 DCP consumer queues no such kernel, the same as a DCP1 consumer:
- the DCP landing pool and its scatter are built only for a plain MLA model (`mla_landing_configured` ->
  `plain_mla_model`); K3 is `Family.KIMI_MLA`, and `_build_landing` builds none next to slot regions, which K3's KDA
  state publishes;
- the DCP split is the producer's: it writes each decode rank's token rows straight into that rank's pages; the
  index-cache staging gather runs on the producer's send streams;
- the consumer's write fence is an event polled from a host thread.

So the refusal guards an untested combination, not a known conflict.

## What changed

- `atom/models/kimi_k3/mono/config.py::_served_connectors`: admits `mooncake` for a `kv_consumer` when DCP == 1 (as
  before) or when `ATOM_K3_MONO_DCP_PD_DECODE=1`. The docstring records the reasoning above.
- `atom/utils/envs.py`, `docs/environment_variables.md`: the flag, default `0`.
- Unchanged: producers, MoRIIO, an offload tier (`multi`), and the shared `resident_grid_refusals` that every other mono
  model uses.

## Tests

- `tests/models/test_kimi_k3_mono_config_refusal.py`: default DCP8 consumer still refused; with the flag a DCP1 and a
  DCP8 Mooncake decode are served; no producer / MoRIIO / `multi` admitted; the shared refusal unchanged.
- `tests/test_pd_mla_landing.py::test_a_kimi_k3_dcp_decode_lands_nothing`: a K3 DCP8 consumer reserves and builds no
  landing pool (the assumption the flag relies on).
- Results on the source tree (nightly 2026-12-04 image, MI355X): `test_kimi_k3_mono_config_refusal.py` +
  `test_pd_mla_landing.py` 181 passed; the decode tree with this commit: 1,926 passed, 8 skipped (run
  `20261210T0650Z_d0-unit-tests`).

## Validation on GPUs (Kimi-K3.1 FP4, MI355X, TP8/DCP8 decode, DSpark 4 drafts, real acceptance)

**1. One node, decode with the Mooncake consumer built (no transfers), mono on vs off** (with the f_b fix):

| B (rows) | mono off | mono on | change |
|---|---|---|---|
| 4 (20) | 22.19 ms | 18.81 ms | -15.2% |
| 8 (40) | 25.86 ms | 23.12 ms | -10.6% |
| 12 (60) | 28.63 ms | 27.27 ms | -4.8% |

GSM8K (400, 5-shot greedy): 0.9950 mono on, 0.9875 off. All 8 ranks log `Kimi-K3 mono decode on`; declines only for
prefill steps and 65-80 rows. Runs `20261210T0814Z_k31-tp8-d3-mono-solo-off`, `20261210T0833Z_k31-tp8-d3-mono-solo-mono-r2b`.

**2. Two nodes, real P/D transfers** (1P TP8/DCP8 -> 1D TP8/DCP8, Mooncake over RDMA, run
`20261210T1712Z_k31-pdfinish-r4-1h`): mono on behind the DCP8 consumer, `Kimi-K3 mono decode on` on 8/8 ranks, 40
declined steps (prefill / > 64 rows), GSM8K 0.9900 through the P/D stack, no hang over the ~30 min of short / mid / long
load (60K-600K contexts).

## Risks

- Default off. The residual risk is the #3369 class (a resident grid next to another stream's copy kernel); for K3 the
  DCP consumer adds no such kernel, so its exposure is that of the DCP1 consumer already served.
- Mono still declines above 64 rows; at C=64 over 2 decode nodes part of the steps (13-16 running) stay on production.

## Not covered

- A P/D A/B of ITL with mono on vs off under the same load (2 nodes, ~1.5 h); only the one-node step A/B and the P/D
  correctness run above exist.
- Main-based run: our tree is 54 commits behind main; #3006 / #4181 changed mono since. The re-run listed in the f_b
  draft covers the single-node part.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
