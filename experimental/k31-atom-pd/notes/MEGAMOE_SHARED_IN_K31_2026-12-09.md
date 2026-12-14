# MegaMoEInternode shared_in for the Kimi-K3.1 decode (DP16/EP16, 2 x MI355X), 2026-12-09

Item C6b of notes/DECODE_FUSION_D1_2026-12-09.md. The aim is to compute the per-token FP8 shared expert (hidden 7168,
intermediate 2 x 3072, SiTUv2 beta 4 / linear beta 25) inside the fused MegaMoEInternode kernel, instead of the
serialized dense chain after it: per-token quant, then gate_up, then SiTUv2 + quant, then down.

Labels: [M] measured here, [Q] read from code, [I] inferred.

## Summary

1. **Correct at K3.1 decode shapes on 2 nodes** [M]:
   - Every check of aiter's 2-node test passes in every case run, at capacity 64 and 128, for 5-80 live rows per
     rank, with eplb and random routing, and with 5 rows on 3 of 16 ranks.
   - The routed rows are bitwise identical with and without shared_in (`routed_with_vs_without_shared=0`).
   - The shared rows land 0.040-0.043 rel-L2 from the dense per-token FP8 chain. The tuned dense chain itself lands
     0.003 from the same reference. The gap is the one numeric change: the kernel quantizes the intermediate activation
     per 32 columns (E8M0), the dense chain per token. On one GPU, both are about 2.7% from the unquantized chain.
2. **Faster per MoE layer at every shape measured** [M]. Each layer is timed one graph replay at a time, across both
   nodes. The baseline is the routed kernel plus the dense shared chain as serving runs it (same GEMM tables). The
   candidate is the per-token quant plus the kernel with shared_in:
   - **-10 to -35 us per layer** on the mean of rank means;
   - **-15 to -35 us** on the max-rank p50;
   - across capacity 64 / 128, 8-80 rows, eplb / random, and the 3-live-rank case.

   A second session repeated the result within a few us. Over 91 MoE layers that is about **-1 to -3 ms per
   decode step** (a step is about 41-49 ms here). That last figure is projected [I]: the end-to-end A/B could not be
   finished (item 4).
3. The shared work is not free inside the kernel. It adds 10-30 us over the routed-only kernel, compared with 30-60 us
   for the dense chain. Two tunings landed within noise (+-3 us): `shared_ctas 128` and `shared_block_m 64`. The
   defaults stay at m-tile 128 and every CTA that reaches GEMM1.
4. **End-to-end DP16 decode A/B: only the flag-off half ran** before the nodes went to the 4-node P/D run. The setup is
   the full-stack decode configuration in a DP16 solo server on 235 + 117. Flag off (`ATOM_MEGA_INTERNODE_SHARED_IN=0`,
   v4 aiter overlay):

   | concurrent streams | per rank | step time (median of per-request median chunk gap) | tokens / step |
   |---|---|---|---|
   | 16 | 1 | 41.2 ms | 4.72 |
   | 48 | 3 | 44.0 ms | 4.73 |
   | 128 | 8 | 49.1 ms | 4.73 |

   GSM8K 5-shot greedy, 200 questions: **0.995**. This full-stack solo config does prefill correctly, unlike the 12-08
   solo runs at 0.01. **Flag on: not run.** The script to finish it is below.

## 1. Code

**aiter: `infx/megamoe-internode-decode-shared-in`** at `ee42d729d`, pushed to rbrugaro-amd/aiter. It sits on
`infx/megamoe-internode-decode-img` `5570a7f2d`, the v3 decode stack: race fix, skip-empty experts, live-row rail and
deferred return reap.

| commit | from | what |
|---|---|---|
| 95e9e6895 | fedc541d3 | shared_in: the shared expert in the fused kernel (shared_expert.py, sh_* launch args, `forward(shared_in=)`) |
| 421cfb2ca | 5e7946925 | test --shared-in checks without the MoRI reference; routed rows with vs without |
| a39d37695 | cfc8acaf9 | reset the next claim head with an agent-scope store |
| 68480b073 | 39c011489 | tests: reference with the routed activation and betas; refuse the standalone Stage1 with a shared expert |
| d722c4ce5 | 6b6f94c38 | tunable weight prefetch depth, 128 / 192-row m-tiles |
| 0720d7545 | e09201a27 | 128-row m-tiles by default |
| ee42d729d | new | **image base only**: inline the MegaMoEV2 ring helpers that shared_expert.py imports. aiter 0f8e5c18d has no `mega_moe/gemm_ring.py` or `v41_shared_expert.py`. Copied unchanged from aiter main; not for upstream. |

**Cherry-pick conflicts and how they were resolved.** The conflicts were in `stage1.py`, `single_kernel.py`,
`mega_moe_internode.py` and the test:
- Both feature sets are kept: the kwargs `skip_empty` / `live_rail` / `defer_return_reap` and `shared_*`.
- In `single_kernel.py`, the live-rail `s1_body(..., live_tokens=local_tokens)` call also passes `sh_args`.
- `_run(..., tokens, shared_in)` carries both the live-row count and the shared input.

The shared claim runs after `_rq_pad_tails` and before the GMM1 claim loop, so skip-empty's early GMM1 exit cannot skip
it [Q]. `7fd60acde` (test `--input-rows`) was dropped: our own `5328de11e` `--input-rows` / `--live-ranks` already
covers it, and keeping both would have duplicated the argparse option. The upstream-form branch
`origin/megamoe-internode-shared-in` (on aiter main) is unchanged.

**ATOM: `infx/k31-dspark-ep-decode-shared-in`** at `026345598`, pushed to rbrugaro-amd/ATOM. It sits on
`infx/k31-dspark-ep-decode-d1` `8c6abd73b`.

| commit | what |
|---|---|
| fa3b274cb | (= endpoints 52f565146) `ATOM_MEGA_INTERNODE_SHARED_IN`. The latent MoE block at TP 1 offers its per-token FP8 shared MLP to the experts (`FusedMoE.attach_shared_in`, before loading), so MegaMoEInternode is built with `shared_expert_dims`. The block quantizes the shared input as gate_up_proj would. It calls `FusedMoE.forward_shared_in`, a custom op returning (routed, shared), and skips the dense shared chain. The add stays deferred, as before. Dual-stream MoE is off for such blocks. A block whose shared MLP is not per-token FP8 on preshuffled weights falls back to dense, with one warning. |
| 9466eb7af | (= endpoints 7b3f28e80) m-tile 128 by default |
| 026345598 | new: host-side tests `tests/test_mega_internode_shared_in.py`, 8 tests |

The flag name follows the existing `ATOM_MEGA_INTERNODE_*` family and the earlier endpoints commit, instead of a new
`ATOM_K3_*` name. Further knobs: `ATOM_MEGA_INTERNODE_SHARED_BLOCK_M` (default 128) and
`ATOM_MEGA_INTERNODE_SHARED_CTAS` (default 0, every CTA).

**Tests** [M], decode image on 235:
- the 8 new tests pass;
- the neighbouring suites (mega_internode, mega_decode_capacity, mega_mxfp4_method, K3 MoE front merge, row tail,
  KDA f_a strided, fused ring prep) give 233 passed, 3 failed;
- the same 3 failures (`test_mega_mxfp4_method.py`, "Current atom config is not set") occur on the d1 tree without
  this change.

**Single-GPU tile test** (`op_tests/test_megamoe_internode_shared.py --bench --block-m 128`) [M], image flydsl 0.5.3 on
235:
- all rows 1-256 pass;
- activation 0.027, GEMM2 0.0003, vs the unquantized chain 0.027, vs the dense chain 0.035-0.039;
- standalone tile time 34-48 us GEMM1 plus 23-28 us GEMM2. That is slower than the tuned dense GEMMs (16-19 plus
  9-12 us at 5-40 rows), which is why the gain depends on hiding the work in the dispatch wait.

## 2. Op test A/B (2 nodes: 235 rank 0 + 117 rank 1, 8 rails)

Harness:
- `scratch/shin/bench/` (`mm.sh`, `run.sh`, `m1.sh`, `summarize.py`) with container `infx-shin-bench` from
  `scratch/shin/setup.sh`. The container is the decode image, plus the branch files, plus `GEMM_MOUNTS` and the K3.1
  decode GEMM rows for the dense chain.
- `test_megamoe_internode_shin.py` is generated from the branch test by `bench/make_test.py`. Its `MM_SHMODE` selects
  the variant:
  - `dense`: the routed kernel, then aiter per-token quant, `gemm_a8w8_bpreshuffle` gate_up, ATOM `situ_and_mul_quant`
    and `gemm_a8w8_bpreshuffle` down, in the same captured graph;
  - `in`: per-token quant, then the kernel with shared_in.
- Each column is a separate launch: same nodes, same session, alternating.
- Timing as in notes/MEGAMOE_DECODE_LATENCY: GPU events around full graph replays, last 20 of 40, us. "min / mean" is
  the global min / the mean of rank means. Runs and console logs are in `scratch/shin/runs/`.

Run `m1`: 18:45-18:58 UTC. Every "in" case passes all checks.

| live rows / rank | cap | fixture | routed only | routed + dense chain | shared_in | in - dense (mean) | max-rank p50 dense / in |
|---|---|---|---|---|---|---|---|
| 8 | 64 | eplb | 250.4 / 262.8 | 295.2 / 305.1 | 264.4 / 280.3 | **-24.8** | 310.5 / 285.6 |
| 8 | 64 | random | 212.1 / 226.4 | 261.7 / 272.9 | 232.3 / 250.1 | **-22.8** | 277.8 / 251.1 |
| 16 | 64 | eplb | 255.7 / 266.0 | 292.8 / 299.7 | 268.5 / 284.2 | **-15.5** | 303.9 / 288.1 |
| 16 | 64 | random | 239.8 / 250.7 | 280.2 / 289.7 | 250.4 / 273.3 | **-16.4** | 294.5 / 279.4 |
| 40 | 64 | eplb | 259.4 / 267.7 | 303.2 / 315.3 | 281.8 / 291.3 | **-24.0** | 314.8 / 298.0 |
| 40 | 64 | random | 260.4 / 275.2 | 309.2 / 316.5 | 295.6 / 306.5 | **-10.0** | 320.2 / 312.4 |
| 64 (full) | 64 | eplb | 264.6 / 274.5 | 321.9 / 330.9 | 288.0 / 296.4 | **-34.5** | 335.5 / 300.7 |
| 64 (full) | 64 | random | 275.4 / 287.2 | 334.5 / 356.0 | 317.8 / 332.1 | **-23.9** | 354.6 / 336.9 |
| 5 on ranks 1, 5, 15 | 64 | eplb | 131.0 / 144.6 | 168.2 / 177.1 | 145.5 / 154.4 | **-22.7** | 181.6 / 158.5 |
| 8 | 128 | eplb | 269.0 / 281.1 | 309.6 / 319.4 | 280.8 / 297.7 | **-21.7** | 324.5 / 301.8 |
| 8 | 128 | random | 231.5 / 242.7 | 274.8 / 287.0 | 235.2 / 260.5 | **-26.5** | 291.3 / 262.3 |
| 16 | 128 | eplb | 273.8 / 285.0 | 309.1 / 319.0 | 279.4 / 300.8 | **-18.2** | 323.2 / 305.1 |
| 16 | 128 | random | 253.1 / 264.1 | 286.7 / 309.0 | 257.0 / 283.0 | **-26.0** | 310.3 / 285.3 |
| 40 | 128 | eplb | 279.5 / 291.9 | 320.7 / 328.2 | 294.8 / 305.6 | **-22.6** | 332.8 / 311.7 |
| 40 | 128 | random | 281.3 / 295.9 | 322.2 / 339.5 | 300.1 / 310.4 | **-29.1** | 338.7 / 314.9 |
| 80 | 128 | eplb | 285.4 / 298.5 | 334.6 / 347.8 | 306.2 / 316.5 | **-31.3** | 350.1 / 321.1 |
| 80 | 128 | random | 294.0 / 308.7 | 341.7 / 360.8 | 324.2 / 335.8 | **-25.0** | 362.3 / 341.0 |

Notes on the table:
- In the 3-live-rank case the idle ranks run the dense chain on 1 row, as an idle DP rank's dummy forward does in
  serving.
- A first probe at cap 64, 8 rows, eplb gave 308.6 (dense) vs 280.7 (shared_in).
- Repeat `m2` at 8 / 40 rows, cap 64 / 128: in - dense = -21.7, -23.9, -19.5, -10.3, -25.3, -26.1, -23.7 and -19.9 us.
  This matches m1 within a few us.
- Variants `m3` at the same shapes: `--shared-ctas 128` gives 245.6-309.6 mean, and `--shared-block-m 64` gives
  243.2-307.0 mean. Both are within +-4 us of the default.

Reading [I]:
- The dense chain costs about 35-60 us after the kernel. Inside the kernel, the shared units add 10-30 us.
- The kernel hides part of the shared GEMMs in the dispatch wait. The rest competes with GMM1 for HBM: shared
  weights are about 132 MB per layer, GMM1 streams up to about 980 MB.
- The gain is largest where the dispatch wait is longest relative to the GEMM work: few rows, eplb, the light 3-rank
  case. It is smallest at 40 rows with random routing, -10 us. That is the case where GMM1 already covers every expert.

## 3. End-to-end decode A/B (not finished)

Setup:
- `scratch/shin/solo_ab.sh <off|on>`, with `DECODE="p0:<ip> dB:<ip>"`, from the login node. It runs a DP16/EP16 decode
  standalone server (driver `dp_solo_plan.py`) with the full-stack decode configuration:
  - overlay `src/overlay-k31-decode-dspark-d1-shared-in`, `src/aiter-megamoe-decode-v4-shared-in`,
    `src/aiter-d1-strided`, `src/gemm-k31-decode`;
  - `ATOM_K3_KDA_F_A_STRIDED=1`, `ATOM_K3_DSPARK_FUSED_RING_PREP=1`, MNBT 64, DSpark, real acceptance;
  - overrides in `scratch/shin/overrides/solo-fullstack-shin-{off,on}.yaml`.
- `scratch/shin/solo_bench.sh` runs on the first node:
  - `step_client.py`, which streams greedy `ignore_eos` completions of short prompts at 16 / 48 / 128 concurrent
    streams for 150 s each. One SSE chunk is one engine step for that request, so the median chunk gap is the
    decode step;
  - then GSM8K 200, whose per-question texts are kept for an off/on greedy comparison.

Flag off: `runs/20261209T1916Z_k31-dpsolo-shin-off`, the numbers in the summary. The log confirms the operator was
built with `shared=None`.

**To finish:**
1. Run `DECODE="p0:10.245.144.201 dB:10.245.145.254" bash scratch/shin/solo_ab.sh on` on a free 2-node pair. Use the
   right roles and IPs. Run `bench/mm.sh stop` and `driver/stop.sh` between runs.
2. Check the arm log for `[MEGA-INTERNODE] built: ... shared=(7168, 6144)` and 0 "runs dense" warnings.
3. Compare `step_c*.json` and the GSM8K scores and texts between the off and on runs.

Expected [I]: -1 to -3 ms per step (-2 to -6%), from the per-layer table times 91 layers. GSM8K should be unchanged
within noise, since the numeric change is the activation quantization granularity.

Not done: a P/D run through real AL with the flag on (needs 3+ nodes).

## 4. How to enable in a P/D run

Launch environment, for example on top of `launch_fullstack.sh`'s `common()`:

```bash
export DECODE_AITER=/shared_nfs/rbrugaro/infx_k31_atom/src/aiter-megamoe-decode-v4-shared-in   # replaces v3
export DECODE_OVERLAY=/shared_nfs/rbrugaro/infx_k31_atom/src/overlay-k31-decode-dspark-d1-shared-in
export DECODE_EXTRA_AITER=/shared_nfs/rbrugaro/infx_k31_atom/src/aiter-d1-strided              # unchanged
```

Override YAML, decode role:

```yaml
  decode:
    env:
      ATOM_MEGA_INTERNODE_SHARED_IN: "1"
      # optional: ATOM_MEGA_INTERNODE_SHARED_BLOCK_M: "128", ATOM_MEGA_INTERNODE_SHARED_CTAS: "0" (the defaults)
```

With the flag at 0, both overlays behave like d1 + v3. The kernel name and body are v3's; there are only nine more
unused launch arguments. The base check passed on 235 for both overlays and `aiter-d1-strided`
(`driver/check_overlay_base.sh infx-k31-atom-decode:main-ar ...`). `prep_node.sh` still checks only the profile overlay,
so run that check by hand. Gate it with GSM8K before a long run: numerics change at the 4% rel-L2 level on the
shared branch.

## 5. Open items

- The end-to-end flag-on run (section 3) and a GSM8K gate with the flag on, through real AL.
- Upstream:
  - aiter: the PR-form branch `origin/megamoe-internode-shared-in` is on aiter main. The skip-empty, live-row and
    deferred-reap work is on `infx/megamoe-internode-decode`. A combined PR order needs deciding; the conflicts
    resolved here are mechanical.
  - ATOM: the binding (`flydsl_mega_internode.py`) is endpoints-only, so the ATOM PR follows the MegaMoEInternode
    binding PR.
- Possible follow-ups [I]:
  - The ATOM path still runs a per-token quant launch for the shared input (about 2 us/layer). Folding it into the
    kernel needs the BF16 hidden as an input, since the shared expert reads 7168, not the 3584 latent.
  - The shared output clone (about 2 us/layer) could go once C3 (`forward(out=)`) lands.
- RDMA: one transient `cqe with error 12` on ionic_3 (235 <-> 117) in the first all-rail `ib_write_bw`. Two reruns
  were clean, and every op-test run used all 8 rails without a hang.
