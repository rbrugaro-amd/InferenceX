# Rebase notes 2026-12-10 for the two aiter table PRs (addendum; the PR texts stay in their own files)

PR texts: `upstream-aiter-k31-tuned-gemm.md` and `upstream-aiter-k31-tuned-moe.md` (written 12-09 by another session,
not committed in this repo; not edited here). This file lists only what changed since, for filing. Nothing posted.

aiter main used: `300869ea2` (2026-12-10, #9551), fetched read-only in `scratch/upstream/aiter-pr`. The branches were
cut on `6b029d131`.

## `upstream/aiter-k31-tuned-gemm` (`04e4b65ec`, `cd4f63341`): READY-after-rebase

- Dry-run cherry-pick onto `300869ea2`: both commits conflict, append-only, in the four `kimik3` CSVs
  (`a8w8_bpreshuffle_{tuned,untuned}_gemm_kimik3.csv`, `kimik3_bf16_{tuned,untuned}_gemm.csv`). Cause: **#9177** (our own
  "Kimi-K3 gfx950 TP1 (DP-attention decode) a8w8_bpreshuffle and BF16 GEMM rows", merged 12-09) appended to the same
  files. Resolution: keep both blocks.
- Key check after the union: 0 duplicate keys in either tuned CSV (1,539 FP8 rows, 1,260 BF16 rows). Our 72 FP8 keys and
  #9177's 113 share no `(gfx, cu_num, M, N, K)`. Five shapes appear in both (12288x7168, 49408x7168, 67584x7168,
  7168x12288, 7168x6144), ours at prefill buckets M = 16..16384, #9177's at the decode ladder (multiples of 5 / 4 up to
  200). Exact keys win in the lookup, so neither block changes the other's M values; no re-time needed for that.
- Open PRs on the same files, no key collisions with ours: #9181 (open, K3.1 TP8/DCP8 decode BF16, 255 rows), #9562 (open,
  FlyDSL BF16 rows for decode widths 129-288, 18 rows). Whichever lands later gets the same append conflict.
- **DCO:** aiter `CONTRIBUTE.md` requires `git commit -s`; our two commits have no `Signed-off-by`. Add it when re-cutting
  (`git rebase --signoff` or `-s` on each pick). #9177 had it.
- Re-run before filing (1 GPU, ~15 min): the CSV / config tests the PR text lists (89/91 on 12-09, the 2 errors are
  GPU-probe errors also on main) on the re-cut branch.
- Title tags per CONTRIBUTE.md: `[Config]` (component) + `[Perf]` (type).

## `upstream/aiter-k31-tuned-moe` (`3ad4d27d5`): READY

- Dry-run onto `300869ea2`: applies clean.
- #8763 (whx-sjtu, draft, updated 12-10) edits `kimik3_a4w4_tuned_fmoe.csv` too, but only the E=896 / inter_dim 384 (TP8)
  rows; ours are inter_dim 3072 (TP1). No shared keys; possible append conflict if #8763 lands first.
- The `_ps` variant mentioned as "waits for #8641" is gone: #8641's replacement #9061 was closed unmerged (12-04), so drop
  that sentence from the PR text, and drop `aiter-8641-comment.md`.
- DCO sign-off missing as above.

## Not changed

The P7 issue text (`aiter-issue-p7-bpreshuffle-2g.md`) is still valid: no aiter issue or PR covers the CK a8w8
bpreshuffle > 2 GiB corruption (searched 12-10; nearest #8929, FlyDSL HGEMM offset overflow, merged). Re-run
`src/gemm-k31-prefill/p7/issue_repro.py` on a current main image before filing (1 GPU, ~10 min).
