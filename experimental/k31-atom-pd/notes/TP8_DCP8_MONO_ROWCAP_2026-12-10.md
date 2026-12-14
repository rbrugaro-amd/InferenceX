# Kimi-K3 mono decode: raise the 64-row cap to 80 (TP8/DCP8 decode, 2026-12-10)

Goal: let B = 13-16 DSpark verifies (5 tokens each: 65-80 rows) run on Kimi-K3 mono decode instead of declining to the
production path (`Kimi-K3 mono decode declined a step: 65 rows > the 64-row buffers`). Today B=16 costs ~34.3 ms a step
against vLLM's 32.9 ms. Extrapolating mono's B = 4 / 8 / 12 steps gives ~32.3 ms (`TP8_DCP8_REPROFILE_2026-12-10.md` §2.3, lever 1).

Tags: [M] measured here, [R] read in code or logs, [I] inferred. Image `nightly1204`. Node 186 (runner s1): compile probes
and tests; node 177 (burst, runner b1): the D3 A/B.

## TL;DR

- **The cap was structural, not a buffer size.** Four things held only up to four 16-row token groups (§2). Raising
  `MAX_ROWS` alone would have hung K1 and K2 at 65+ rows, or dropped rows.
- **Upstream has no cap raise.** ROCm/ATOM main (`f74a2976a`) still has `MAX_ROWS = 64`. No open PR touches it.
  - #4413 (merged into `k3-455-dev`, "K2-DP one weight pass at 81-128 rows") is the gfx1250 / MI455 DP decode, a different
    kernel, so it does not apply.
- **Fix:** branch `infx/k31-tp8dcp8-decode-r2c` = r2b (`509f876c2`) + `b1d00719d`, env `ATOM_K3_MONO_MAX_ROWS` (default 64,
  at most 80).
  - A fifth group's AttnRes (K1, K2) and up-projection (K2) run on the first group's CTAs after that group's.
  - K2's down fold is strided over the block.
  - K2 keeps 64 latent rows in LDS. The ug stage reads the rest straight from this rank's LATQ peer region.
  - Every build of 64 rows or fewer is byte-identical to r2b [M].
- **Tests [M], in the nightly image on 186:**
  - 438 pass. That covers the new CPU tests and the K1 GPU twin (1 GPU) and K2 GPU twin (8 GPUs): 65 / 70 / 80-row steps
    are bit-equal to their two halves launched alone.
  - Also the existing kimi_k3 mono / mono runtime suites.
  - black and ruff are clean.
- **Serving:**
  - Tree `src/atom-k31-tp8-decode-r2c` (detached at `b1d00719d`).
  - Override `overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench-rowcap80.yaml` (= d3bench + `ATOM_K3_MONO_MAX_ROWS: "80"`).
  - Launcher `notes/tp8dcp8/rowcap/d3_rowcap.sh`.
- **D3 A/B, both arms on node 177 (§5) [M]:** r2c at cap 80 PASSES (mono on, no 65-80-row declines, **GSM8K 0.9925**).
  - Step at B = 4 / 8 / 12 / 16 is **18.64 / 23.03 / 26.60 / 32.96 ms**, against r2b's 18.65 / 23.72 / 26.51 / 33.53 on
    the same node.
  - **B=16 is −0.57 ms (−1.7 %), at vLLM's 32.9.** That is much less than the ~3 ms extrapolated. Mono's step grows
    +6.4 ms from B=12 to B=16, so the fifth group's serial AttnRes / up and the peer-buffer latent reads cost about 1 ms
    a step [I].
  - B ≤ 12 is unchanged (same builds).
- The branch is local: the push to the rbrugaro-amd fork was blocked by the session's permission check.

## 1. Upstream check

[R] `git -c gc.auto=0 fetch origin` in `atom/` (main `f74a2976a`). GitHub PR search ("mono rows", "Kimi-K3 mono MAX_ROWS").

- **Cap:** `atom/models/kimi_k3/mono/config.py` on main and on `k3-455-dev` still has `MAX_ROWS = 64`. No open PR changes it
  or makes it configurable.
  - #4413 is a different kernel family (`k3-455-dev`, gfx1250 K2-DP, 81-128 rows in one weight pass).
  - #4299 (MiniMax-M3, "mono decode up to 12 rows") is another model.
- **The K3.1 mono perf PRs** (diffs `scratch/rowcap-prcheck/pr*.diff`, `git apply --check` on clean `509f876c2`):

| PR | state | what it claims | applies to r2b? | worth it for us |
|---|---|---|---|---|
| #3895 K1 / K2 hand-offs (26 commits, +973/-250) | open | Reorders stage hand-offs, same arithmetic. **TP8/DCP8, DSpark K=4, FP8 (our config):** decode B=6 at 64K 23.18 → 22.54 ms/step (−2.75 %). GSM8K 97.73 → 97.35 % (n.s.) | **No**: kda_plan.py, kda.py and layer.py fail. Its base needs #4326 (stage-scoped kernel-args refactor), #4180, #3006 and #4181 first | **Yes**: the only one with a gain on our config, but it is a stack port (#4326 → #4181 → #3895), and it rewrites the same K2 stages this change touches (placement, ug, the down fold), so a rebase of the row cap onto it is needed too |
| #4181 lean K1 staging at 25 / 45 rows, bf16 | merged (`bcb24d0af`) | Removes VGPR spills (scratch) that sent K4 batch 5 / 9 back to production on **bf16** in_proj. No timing claim | **No** (build_plan.py and its test: #4326 refactor) | **No**: our in_proj is FP8 (`w8`). The probe shows zero scratch at 60-80 rows. It also never covered 65+ rows |
| #4244 cached in_proj loads at one x slab (bf16, ≤ 10 rows) | draft | −0.6 % / +0.15 % / **+5.0 %** on three nodes. The author recommends closing it | Yes, cleanly | **No**: bf16-only, ≤ 10 rows, inconsistent sign |
| #4334 K2: peek the down batch's ug flags | draft | No gain on main (B4 K2 sum +2.3 %, noisy). Its −1.1 / −3.0 % at 42 rows came from a perf branch | **No** (`atom/mono/device/sync.py`: needs `Mailbox.peek` from newer main) | **No** |
| #4365 fused KDA decode, two waves (production path, not mono) | draft | ±1 %: +0.78-1.12 % at 36-42 padded requests, −0.6-0.8 % at 24-28. GSM8K 0.9689 → 0.9636 | Yes, cleanly | **No** at C ≤ 16 a decode: with the cap at 80 the fused path only runs steps mono declines (prefill, > 16 requests) |

## 2. Where the 64 came from

[R], confirmed [M] by the compile probe and the K2 twin (§4).

1. **AttnRes CTA placement (K1 and K2).** Each 16-row token group's AttnRes seam runs on its own block of `NA = 56` CTAs
   (`group g on CTAs 56 g ..`). 4 × 56 = 224 of the 256 resident CTAs; a fifth group needs CTAs 224-279.
   - K1 asserted `NA * G <= BLOCKS`.
   - K2's `stage_attnres_far` would have placed group 4 on CTAs 224-255 only, so tasks 32-55 never run: a hang.
2. **K2 up-projection placement.** `moe.run_up` likewise put group g's 56 up tasks on CTAs 56 g .., so group 4 was again
   short of 24 tasks. Found by the K2 twin's diag build (§4.3).
3. **K2 down-stage fold.** After the w2 GEMVs, `stage_down` folds each (token, row pair) in top-k order with one item a
   thread, `if tid < 8 * s`, in one pass of the block's 512 threads. So tokens 64+ never sent their LATR rows and the
   latent norm waited for ever. Found by the K2 twin (§4.3).
4. **K2 LDS.** K2 holds the route table (~26 KB at 80 rows), the reduce rows and stamps (8.3 KB) and a stage union. The
   union's ug member holds the whole MXFP4 latent: 1,904 B a row of words and codes, plus 2 KB.
   - At 64 rows the K2 build uses 162,608 B of the 163,840 B (160 KiB). That is the docstring's "so that 64 rows of the
     latent fit LDS".
   - At 80 rows the latent alone is 152 KB, so ~189 KB in total.
   - Also, `xl` (the early GEMVs' slab, sized for one group's widest slab) no longer fits beside the route table.

**Not limits:**
- the scratch / peer / plain buffers, which are sized from the cap;
- `TOKEN_GROUP` (16, the MFMA B-tile);
- K1's x staging (one group at a time);
- the KDA stage (per request and head);
- `NA * G <= THREADS` (512, the XRDY poll) up to 9 groups;
- `mask_words` (3 words at 80 rows, generic code);
- the DSA indexer (it clamps to its own bound, and it is off on our quant).

K1 at 65-80 rows needs no scratch with the deployment's keys (sl7, fp16 state, FP8 in_proj + bf16 f_b, ReplaySSM 16/5): 183-203
VGPRs.

## 3. What changed (`b1d00719d` on `infx/k31-tp8dcp8-decode-r2c`, parent r2b `509f876c2`)

- `config.py`: `DEFAULT_MAX_ROWS = 64`, `WIDE_MAX_ROWS = 80`, `LDS_LATENT_ROWS = 64`. `max_rows()` reads
  `ATOM_K3_MONO_MAX_ROWS` and refuses values outside 1-80 (ValueError at import). `MAX_ROWS = max_rows()`.
  - `plan.width_refusal` and the runner's buffers (peer, scratch, plain, `ones`), the capture sizes mono arms, and the
    decline message all follow it as before.
- `kernels/attention/kda.py` (K1):
  - `ARES_SPANS = BLOCKS // NA` (4) and `ares_span(g) = g % 4`.
  - Group g's AttnRes runs on block `ares_span(g)`. Group 4 runs on CTAs 0-55 after group 0's, behind a barrier for the
    shared LDS.
  - The assert becomes `NA * G <= THREADS`.
  - The KDA CTAs 0-55 have nothing to do until the GEMV is done anyway; the GEMV waits for every group's XRDY.
- `kernels/layer.py` (K2):
  - `stage_attnres_far` skips span-0 groups. The new `stage_attnres_near` runs them on CTAs 0-55 after group 0, before
    the routes.
  - `xl_bf16(s)`: the old formula up to 64 rows. Past 64 it is `max(h rows, 2 early_units buffers, up rows, core rows)`,
    which is the shared down's h rows (124,160 B at 80 rows).
- `kernels/stages/moe.py` (K2):
  - `UP_SPANS`: group 4's up runs on CTAs 0-55 after group 0's.
  - `stage_down`'s fold loops `passes(8 s)` (one pass, the same code, up to 64 rows).
  - `lds_latent_rows(s) = min(s, 64)` sizes `UgLds.latq`. `load_latq` still polls every row but stores rows < 64 only.
  - `stage_ug` splits a slot's picks (token order) with `lds_picks`, a ballot of picks below row 64. Those rows' tiles
    read LDS. The rest's tiles (`ug_tile(peer=True)`) load their B operands from this rank's LATQ peer region
    (`latq_peer_words`: two 16-byte loads of (word, tag) pairs at the region's system scope).
  - Safety of that read: this CTA's `load_latq` polled every pair landed. No rank can push the next layer's latent before
    this layer's down has waited every ug flag. The twin checks it bit for bit.
- `utils/envs.py`, `docs/environment_variables.md`, `recipes/Kimi-K3.md`: the variable.
- Tests: `tests/models/test_kimi_k3_mono_wide_rows.py` (CPU) and `tests/models/test_kimi_k3_mono_wide_rows_twin.py` (GPU).

LDS at 80 rows [M]: K1 139,520 B (unchanged), K2 160,048 B. K2 at 65 / 70 / 75 rows: 155,488 / 157,008 / 158,528 B.
K2 VGPRs 251-253 (≤ 64 rows: 235). No build addresses scratch.

**Cost past 64 rows:**
- [I] One more AttnRes seam in series on CTAs 0-55 (K1 and K2), and one more up task on them (K2).
- [I] An extra ug tile wherever a slot has picks on both sides of row 64. Peer-region B loads for ~20 % of the picks are
  issued under the next task's weights.
- [R] The peer buffer every step zeroes grows with the cap: `k2.peer_bytes` is linear in rows, so ~+25 % (the recipe's
  ~10 MB a rank at 64 → ~12.5 MB). Steps of every width pay that at cap 80.
- Startup builds 4 more widths (65 / 70 / 75 / 80 at qlen 5), ~2-9 s a build.

## 4. Tests [M]

### 4.1 Compile probe (`notes/tp8dcp8/rowcap/probe_compile.py`, `probe_job.sh`)

The probe compiles only, in the image. Runs `runs/20261210T1800Z_k31-rowcap-probe-r2c` and `…1801Z_…-r2b` (first fix),
then `…1854Z_k31-rowcap-probe-r2c-fix2` (final code).

- K1 (nb 1 / 8 / 7 + write, qlen 5 and 1) and K2 (nb 1 / 8, w8) at 60 / 64 rows: **sha256 of the code objects equal r2b's
  for all 10 builds**.
- K1 / K2 at 65 / 70 / 75 / 80 rows: scratch 0 and VGPR spill 0 everywhere. LDS as in §3.

### 4.2 Unit tests

Run `runs/20261210T1857Z_k31-rowcap-unit-r2c-final`, on `src/atom-k31-tp8-decode-r2c`: **438 passed** in 88 s. black and
ruff are clean on the 7 changed Python files.
- New CPU tests: the cap's default, env and bounds; the import-time cap (subprocess); routing at 64 vs 80 (12 / 13 / 16 /
  17 requests × 5); group placement; LDS arithmetic, with the whole latent not fitting at 80 and 64 rows of it fitting.
- New GPU twins:
  - K1 (1 GPU): 16 × 5 with ReplaySSM 16 (none committed / replay / flush mix), 16 × 5 slots, 14 × 5, 13 × 5, and an
    80 × 1 plain decode. Each against its two halves launched alone: all written buffers bit-equal (core, prefix, conv
    window, fp16 state, records).
  - K2 (8 GPUs, TP8, FP8 o_proj / shared, random MXFP4 experts): 80 and 70 rows against 40 + 40 and 35 + 35. The outputs
    and in-place prefix are bit-equal, and the output is the same on every rank.
- Existing suites: kimi_k3 mono max_rows, build_plan, layouts, plan, config_refusal, dense_bind, peer_regions,
  state_pools, aux_taps, mla_k2, fb_bf16_twin, fp16_state_twin; test_mono_gemv_w8, test_mono_plan, test_mono_runtime and
  test_mono_build_gate.

### 4.3 How the K2 twin found limits 2 and 3

The first K2 twin hung, so the deadline killed it at 900 s (`…1806Z_k31-rowcap-unit-r2c`). With `K3_TWIN_DIAG=1` (K2
`diag` builds: bounded waits, given-up waits logged per CTA, `runs/rowcap-k2twin-logs*/rank*.log`):

1. First diag run: up CTAs 224-255 gave up on `lnrdy` and the reduce CTAs on `fing`. That was the up placement → fixed.
2. Second run: lnorm's second-half CTAs 0-27 gave up on `latr` / `latg` for rows 64-79 (latr pair 131647 = group 4,
   token 66). That was the down fold's single pass → fixed.
3. Third run: no given-up waits, and wide = halves bit for bit. The production (non-diag) builds then passed too.

## 5. D3 A/B (step time at 100K context, GSM8K)

[M] Node 177 (burst node, runner b1, job 406373). s1 / 186 went to the 3-node R4 run, so both arms ran on 177, one after
the other, with the same launcher (`notes/tp8dcp8/rowcap/d3_rowcap.sh`). The two arms differ only in tree and cap:
- **r2c**: `runs/20261210T1945Z_k31-tp8-rowcap80-r2c-n177`, `src/atom-k31-tp8-decode-r2c` @b1d00719d,
  `overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench-rowcap80.yaml` (cap 80).
- **r2b**: `runs/20261210T2024Z_k31-tp8-rowcap-base-r2b-n177`, `src/atom-k31-tp8-decode-r2b` @509f876c2,
  `overrides/nightly-tp8dcp8-1p2d-c64-r2-d3bench.yaml` (cap 64).

Both are standalone TP8/DCP8 decodes, Mooncake consumer built, mono on (`ATOM_K3_MONO_DCP_PD_DECODE=1`), FULL graphs 1..16,
DSpark 4 drafts with real AL, MNBT 8192. Step = 1000 x B / streamed chunks/s before the profiler window (as the reprofile
note's "client step").

| B (rows) | r2b, cap 64 (177) | **r2c, cap 80 (177)** | delta | r2b on 186 (`…1651Z`, reprofile) | vLLM |
|---|---|---|---|---|---|
| 4 (20) | 18.65 | **18.64** | −0.01 | 18.75 | 19.5 |
| 8 (40) | 23.72 | **23.03** | −0.69 (same builds: noise) | 22.98 | 23.0 |
| 12 (60) | 26.51 | **26.60** | +0.09 | 27.59 | – |
| 16 (80) | 33.53 (declined to production) | **32.96 (mono)** | **−0.57 (−1.7 %)** | 34.31 | 32.9 |

- **Verdict, r2c: PASS.**
  - 8/8 ranks log `Kimi-K3 mono decode on` and none logs `mono decode off`.
  - Steps are declined only for prefill (no 65-80-row widths).
  - The 65 / 70 / 75 / 80-row K1 and K2 builds were built and captured (`k3_mono_kda_pre_s65..80`, `k3_mono_k2_s65..80` in
    the log).
  - Smoke '391', gate PASS, **GSM8K 0.9925** (400, 0 errors, 64 concurrent, so 65-80-row steps ran in it).
- r2b on 177 declines 65 / 70 / 75 / 80 rows as expected (its VERDICT line says FAIL for that reason). GSM8K 0.9925.
- B ≤ 12 runs the same builds in both arms; the deltas there (−0.69 to +0.09 ms) are the run-to-run noise.
  - The larger peer buffer zeroed every step at cap 80 (+25 %) does not show.
- **B=16 gains 0.57 ms, not the ~3 ms extrapolated.** It lands on vLLM's 32.9 ms, from 33.5.
  - Mono's step grows by **+6.4 ms from B=12 to B=16** (26.60 → 32.96), against +3.6 from 8 to 12.
  - [I] Part of that is the work: the expert union grows (~590 → ~680 of 896 experts a rank at 60 → 80 rows), and K2 is
    bound by the expert weight stream (~2.5-3 ms more at 80 rows).
  - [I] The rest (~1 ms against a linear extrapolation) is the fifth group's cost in this first version:
    - its AttnRes runs in series after group 0's on CTAs 0-55, in K1 and K2 (93 + 69 launches a step);
    - its up runs in series on the same CTAs;
    - the peer-region B loads in ug for rows 64-79 (an uncached round trip a tile).
  - Not profiled: the burst node had to be handed back.
- **Next, if B=16 matters:**
  1. Take a B=16 trace (`notes/tp8dcp8/reprofile/decode_prof.sh` with `DECODE_ATOM_SRC` = r2c and the rowcap override)
     for the K1 / K2 split at 80 rows.
  2. Move group 4's AttnRes / up off CTAs 0-55 onto CTAs that idle at that point (e.g. 224-255, which have no o_proj
     second task and no down task).
  3. Issue the peer-region latent loads one task ahead, with the weights.
  4. The upstream K2 hand-off work (#3895) attacks the same per-layer latency, but it needs the #4326 stack ported first.

## 6. Repro

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
# compile probe (one tree; rows)
echo "bash $PWD/notes/tp8dcp8/rowcap/probe_job.sh r2c $PWD/src/atom-k31-tp8-decode-r2c 60 64 65 70 75 80" | runner/q s1 rowcap-probe
# unit + GPU twins (K3_TWIN_DIAG=1 K3_TWIN_LOG_DIR=<dir> for the bounded-wait K2 build)
echo "bash $PWD/notes/tp8dcp8/rowcap/unit_job.sh r2c $PWD/src/atom-k31-tp8-decode-r2c tests/models/test_kimi_k3_mono_wide_rows.py tests/models/test_kimi_k3_mono_wide_rows_twin.py" | runner/q s1 rowcap-unit
# D3 A/B (mono at cap 80), B = 4 8 12 16
RUNNER=s1 IP=10.245.158.53 bash notes/tp8dcp8/rowcap/d3_rowcap.sh
```

Upstream PR diffs and apply checks: `scratch/rowcap-prcheck/` (`pr<N>.diff`, `pr<N>.check`).
