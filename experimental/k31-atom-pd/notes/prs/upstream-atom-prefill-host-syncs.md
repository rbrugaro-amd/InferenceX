# PR draft: ROCm/ATOM: remove two prefill host syncs (ReplaySSM park, KDA cu_seqlens)

Status 2026-12-10: **READY-after-rebase**. Nothing pushed or posted; the user decides.

- Source commits (rbrugaro-amd/ATOM `infx/k31-tp8dcp8-pd-finish`, base `cf934a683` on our TP8 tree `2316b3a7a`):
  - `24b4bb8f5` perf(replayssm): park a prefill's cursors from the host slots (+ `2afd5ac7c` test skip, `8f6157704` style);
  - `194e8e667` perf(kimi-k3): KDA prefill plans from a host cu_seqlens (+ `bf1bcad63` test needs a GPU).
- Dry-run onto ROCm/ATOM main `f74a2976a` (2026-12-10, `notes/prs/dryrun_2026-12-10/dry_atom5.txt`):
  - `24b4bb8f5`: one adjacent-row conflict in `docs/environment_variables.md` (keep both rows).
  - `194e8e667`: conflicts in `envs.py` / docs (adjacent inserts) and one hunk in `kimi_mla_gdn_attn.py`. That hunk is a
    black re-wrap of DSpark ring code in `state_slot_regions` that our tree carries and main does not; take main's side.
    The commit's real hunks (the `kda_cu_cpu` lines) apply. `ruff --select F821,F811,F401,F841` clean after.
- Rebase checklist:
  - squash the test/style fix-ups into their parent (2 commits: one per sync);
  - author `Rita Brugarolas <Rita.BrugarolasBrufau@amd.com>` (the source commits carry the node hostname e-mail);
  - new test files get the 3-line ATOM header (SPDX, AMD copyright, "ATOM Project Contributors"; `CLAUDE.md`);
  - `black` + `ruff check`; run the `.claude/skills/review-pr` self-scan (maintainers ask for it, e.g. on #4384).
- Upstream check (2026-12-10): no open or merged PR removes either sync. Main still has
  `write_pos.index_fill_(0, slot_idx[slot_idx >= 0], -1)` in `gdn_attn.py` and never passes `cu_seqlens_cpu`.
  aiter main's `chunk_kimi_delta_attn` already accepts `cu_seqlens_cpu` (`kimi_delta_attn/chunk_fwd.py`).
  Related: #4289 / #4352 (merged; `ATOM_PD_PRODUCER_DEFER_OUTPUT`), #4379 (closed 12-10), #3541 (open, producer state gather).
- Data still to take before filing: CPU + GPU unit tests on the rebased branch (1 node, ~20 min). The A/B below ran on
  our tree, not on main.

---

**Title:** `perf(prefill): build two prefill metadata inputs from host copies (ReplaySSM park, KDA cu_seqlens)`

## Why

A prefill step of a ReplaySSM / KDA model has two host syncs in its preparation:

1. `GDNStateMixin` parks the ReplaySSM record cursors with `write_pos.index_fill_(0, slot_idx[slot_idx >= 0], -1)`. The
   boolean mask on a device tensor is a `nonzero`, so the host waits for every forward already queued.
2. `chunk_kimi_delta_attn` plans its chunks from `cu_seqlens`. Given only the device tensor it reads it back at the first
   KDA layer. A step with a state checkpoint (most final chunks) passes a fresh device `kda_cu`, so it always pays this.

With synchronous output this costs little, because the host has already waited. With a deferred producer
(`ATOM_PD_PRODUCER_DEFER_OUTPUT=1`, #4289/#4352) the host is meant to run one step ahead. These two syncs then drain
the GPU at every step, and the rank whose host resumes last holds the others at the next collective.

Measured on Kimi-K3.1 TP8/DCP8 P/D prefill (torch profiler, 5,105-token final chunk at 192K context):
- `aten::index -> aten::nonzero -> hipMemcpyWithStream` 140-144 ms inside `ATOM::prepare_model`, on every rank;
- `kda_attention_with_output -> aten::_to_copy -> hipMemcpyWithStream` 74-139 ms on the ranks that waited;
- after the sync one rank's host ran 97 ms late, and rank 0 then waited 107 ms in the step's first all-reduce.

## What changed

Both behind default-off flags; with the flag off the code path is unchanged.

| Variable | Default | Effect |
|---|---|---|
| `ATOM_REPLAYSSM_HOST_PREFILL_PARK` | 0 | The live slots come from the host copy that `stage_prefill` already uploads (pinned memory, non-blocking copy on the same stream). The cursors come out the same, PAD rows and a stale tail included. |
| `ATOM_KDA_HOST_CU_SEQLENS` | 0 | The prefill GDN metadata (`non_spec_query_start_loc_cpu`, from the host `cu_seqlens_q`) and the checkpoint targets (`kda_cu_cpu`, from the host head-range offsets) carry a CPU copy, and `_run_kda` passes it as `cu_seqlens_cpu`. Without a copy the argument is not passed. |

Files: `atom/model_ops/attentions/gdn_attn.py`, `atom/model_ops/attentions/kimi_mla_gdn_attn.py`,
`atom/models/kimi_k3/model.py`, `atom/utils/envs.py`, `docs/environment_variables.md`.

## Tests

- `tests/test_replayssm_host_prefill_park.py`: host vs device cursors (PAD rows, stale tail, nothing to park), flag default.
- `tests/test_kda_host_cu_seqlens.py`: the kernel gets the copy only when given; `_prefill_kda` hands over the checkpoint
  offsets; flag default.
- Results on the source tree (`rocm/atom-dev` nightly 2026-12-04 image, MI355X): GPU 8 passed (both files); CPU suite
  over the producer / defer / state-slot files 6,065 passed, no new failures; `black` and `ruff` clean.
- To do on the rebased branch: the same files plus `tests/test_gdn_state_relocation.py` and the GDN/KDA attention tests.

## Performance

Setup: Kimi-K3.1 FP4, 1P TP8/DCP8 prefill (node A) + 1D TP8/DCP8 decode (node B), MI355X, Mooncake P/D, real draft
acceptance, our TP8 tree (ATOM `2316b3a7a` lineage + #4335/#4258/#4061/#4323 picks), nightly image (aiter `b1bf2baa`).
Load generator `driver/pdfinish/pdfinish_load.py` through the router: short = 2K prompts x 8 in flight; mid = 6K x 4;
long = sessions of 60K-600K context growing 4-16K per turn, 4 in flight. Metric: computed prompt tok/s from the step log
(client tok/s agrees). One run per arm.

| arm | short | mid | long | long: final / middle chunk step (ms) | GSM8K (400) |
|---|---|---|---|---|---|
| base (no flags) | 21,318 | 19,735 | 13,795 | 727 / 349 | 0.9950 / 0.9900 (2 runs) |
| both flags, no defer | 21,304 | 19,775 | 13,856 (+0.4%) | 746 / 328 | 0.9925 |
| `ATOM_PD_PRODUCER_DEFER_OUTPUT=1` | 17,609 | 19,919 | 14,606 (+5.9%) | 571 / 511 | 0.9925 / 0.9875 (2 runs) |
| defer + both flags | 17,581 | 19,866 | **14,941 (+8.3%; +2.3% over defer)** | 616 / 386 | 0.9950 |

- Alone the flags are neutral: without deferral the sampled-ids sync already drains the GPU every final step.
- With deferral they recover the remaining GPU idle: in the long phase, idle-before-forward goes 10.2 s -> 0 and the
  final-chunk host sync (`post_ms`) 278 -> 2.6 ms.
- The same flags inside our full prefill stack (2-node P/D, run `20261210T1712Z_k31-pdfinish-r4-1h`): idle 0.2 s over the
  long phase, `post_ms` 2.5 ms, GSM8K 0.9900.
- The short-phase drop with defer is the known effect of deferral at low load (a hand-off lands one step later), not of
  these flags.

Run dirs (workspace `runs/`): `20261210T1011Z_k31-pdfinish-base-1h`, `20261210T1055Z_k31-pdfinish-defer-1h`,
`20261210T1305Z_k31-pdfinish-nosync-1h`, `20261210T1335Z_k31-pdfinish-nosync-defer-1h`, profiler probe
`20261210T1201Z_k31-pdfinish-prof-1h`.

## Risks

- Default off. The ReplaySSM park now trusts the host slot copy to match the device slots; the test checks equality,
  including PAD and stale rows. `gdn_attn.py` is shared by the GDN models (Qwen3-Next family), so the flag applies to them
  too; they were not measured.
- `cu_seqlens_cpu` changes only how aiter plans the KDA chunks, not the math. Bit-equality of the KDA output with and
  without the copy is not separately tested on GPU (GSM8K above is unchanged).

## Not covered

- A run on ATOM main. The numbers come from our TP8 tree; the code at both sites is the same on main.
- Non-K3 GDN models.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
