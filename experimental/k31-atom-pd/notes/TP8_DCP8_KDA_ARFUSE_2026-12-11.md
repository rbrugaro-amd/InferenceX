# TP8/DCP8 decode: KDA verify + gated norm, and fused TP all-reduce + AttnRes + RMSNorm (vLLM trace compare items 5 and 1's last kernel), 2026-12-11

Goal: two more decode optimizations from `notes/VLLM_VS_ATOM_TRACE_COMPARE_2026-12-11.md` for ATOM's Kimi-K3.1-Pro FP4
TP8/DCP8 P/D decode (MI355X). Each is behind a default-off flag, validated standalone on one node (189), and stacked
on the r4-dsa decode tree for the next P/D run (R12 = R11 + these flags, 1P2D C=64).

- Item 1: the KDA verify kernel with the gated output norm fused in (compare item 5; ROCm/ATOM #4413's
  `ATOM_KIMI_KDA_ONORM_FUSION`).
- Item 2: the fused TP all-reduce + AttnRes + RMSNorm (vLLM's last chain kernel, `norm/allreduce_attnres_rmsnorm_h7168_ranks8`)
  at both of a layer's sites: after o_proj (item 2a) and at the layer input, with the MoE's final all-reduce deferred
  into it (item 2b).

Tags: [M] measured, [R] read in code, [I] inferred.

## Result

Standalone TP8/DCP8 decode on node 189 (Mooncake consumer built, no transfers), mono off, AgentX-like 100-140K prompts,
client step time (`notes/tp8dcp8/k2bw` bench via `notes/tp8dcp8/kda/bench.sh`). Every run has R11's decode flags
(`ATOM_K3_MONO_DCP_PD_DECODE=0`, `AITER_TOPK_DECODE_LONG_ROW_SPLIT=1` on `src/aiter-topk-longrow-ov`, `ATOM_K3_AKR_MOE=1`,
`ATOM_K3_DSA_INDEXER_STREAM=1`, `ATOM_K3_DSA_FUSED_COMBINE=1`, `ATOM_K3_DSPARK_FC_TP=1`, `ATOM_K3_DSPARK_CTX_KV_FUSED=1`,
`ATOM_K3_DSPARK_QK_FUSED=1`) and the amd_kernels mount [M].

| step (ms) | B=8 | B=16 | B=24 | GSM8K (n=400) |
|---|---:|---:|---:|---:|
| baseline: r4-dsa tree `d7ab7498a`, R11 flags (`runs/20261211T1832Z_kda-srv-base189`) | 26.18 | 33.22 | 38.76 | 0.9950 |
| + item 2a `ATOM_K3_AKR_ATTNRES_AR` (`runs/20261211T1851Z_kda-srv-r12b`) | 25.71 | 32.57 | 38.34 | 0.9925 |
| + item 2b `ATOM_K3_AKR_ATTNRES_INPUT` = **final** (`runs/20261211T1933Z_kda-srv-r12c2`; tree `175fe3ec8`) | **25.38** | **32.26** | **38.02** | **0.9850** |
| item 2a | −0.47 | **−0.65** | −0.42 | |
| item 2b (on top of 2a) | −0.33 | **−0.31** | −0.32 | |
| final vs baseline | −0.80 (−3.1 %) | **−0.96 (−2.9 %)** | −0.74 (−1.9 %) | |

- Same node: 189's baseline is 190's R11 standalone number to the 0.2 ms (26.39 / 33.22 / 38.76 there).
- **Item 1 is slower on gfx950 and stays off.** As a kernel microbench at the production shape (16 sequences × 5
  tokens, 12 heads), the fused KDA launch with the norm in its epilogue takes 31.3 µs, against 23.2 µs for the fused
  launch plus the separate norm launch: +8 µs a layer, ~+0.5 ms a step [M]. It was not run in a server (below).
- GSM8K, same node (189): baseline (R11 flags, r4-dsa tree) 0.9950, item 2a 0.9925, final (2a + 2b) **0.9850** (gate ≥ 0.98;
  R11's own run on 190 was 0.9850). 0 request errors in each.
- The first 2b run (`runs/20261211T1914Z_kda-srv-r12c`) gave GSM8K 0.0225 from a wiring bug, since fixed (below); the
  table's 2b numbers are from the fixed tree.

## Upstream checked (2026-12-11)

ROCm/ATOM and ROCm/aiter, merged and open PRs, by GitHub search API (unauthenticated, paced) and PR pages; raw results
in `scratch/kda_arfuse/up/` (`*.json`). `k3-455-dev` and `refs/pull/4413/head` fetched into the ATOM repo.

| PR | state | what | used here |
|---|---|---|---|
| ATOM #4413 (`b8c1d8886` on `k3-455-dev`) | merged, `k3-455-dev` only | K2-DP one weight pass; opt-in `ATOM_KIMI_ATTN_RES_GROUP_QUANT`, `ATOM_KIMI_KDA_ONORM_FUSION`, `ATOM_KIMI_MLA_GPROJ_MERGE` | **onorm: idea ported** (item 1); the code isn't portable (gfx1250 Gluon conv + ReplaySSM kernel from aiter #9556, per-1×128 E8M0 quant). AttnRes group quant: n/a (our attention consumers take per-token FP8, which ATOM's AttnRes already folds). g_proj merge: n/a (our q_a is a bf16 hgemm, g_proj per-token FP8 and, with `ATOM_K3_DSA_INDEXER_STREAM`, already off the critical path) |
| aiter #9556 | merged, `k3-455-dev` only | gfx1250 decode: KDA verify norm epilogue (`kda_replayssm_conv(onorm=)`), MLA q5 planner, ... | no (gfx1250 Gluon) |
| ATOM #3053 / #3054 / #3461 / #3503 / #3452 / #3502 | open | E8M0 quant into the KDA gated norm / into AttnRes; KDA o_norm into the decode recurrence; all gfx1250 | no (gfx1250, E8M0) |
| ATOM #3628 | merged 12-09 | the fused conv + f_b + ReplaySSM decode/verify Triton kernel | **in our tree**: the kernel item 1 extends |
| ATOM #4365 | open | fused KDA decode: two waves, lean launch past the first (36-42 padded requests at TP8) | no (our B ≤ 21 already takes one wave; B=24 takes the split path in both) |
| ATOM #3922 | open | KDA conv1d fast path, gfx1250 Gluon conv, 256 B-aligned bf16 in_proj | no (our decode doesn't run the separate conv) |
| aiter #7157 | open | FlyDSL TP all-reduce fused with the Kimi-K3 AttnRes read (`AllReduceAttnRes`) | no: it fuses decode only up to 8 tokens and falls back above (our steps are 40-120 rows) |
| aiter #8257 | open | Triton fused all-reduce + residual add + RMSNorm | no (no AttnRes) |
| aiter #9214 | open | grouped RMSNorm + attention output gate in `fused_sigmoid_mul` | no (gfx1250 / other model) |
| aiter #7529 | closed | FlyDSL KDA verify | no |
| Inferact/amd-kernels `b0f594c` (`ext/amd-kernels`, already mounted) | — | `norm/allreduce_attnres_rmsnorm_h7168_ranks8` (M 1..256), `attention/kda_verify_rmsnorm_h12_d128` | **item 2 runs the former**; the latter needs vLLM's read-only checkpoint + records + per-step commit state layout, not ATOM's ReplaySSM ring (the brief keeps ATOM's commit) |
| vLLM `ext/vllm-kimi-k31-278c367` | — | `models/kimi_k3/amd/akr_attnres.py` (both sites, deferral, co-residency rules) | read for the call contract |

## Item 1: KDA output norm in the fused verify kernel (`ATOM_KIMI_KDA_ONORM_FUSION`, off)

What runs today, per KDA layer at 80 rows [M]: `_attn_res_fused` (with in_proj's per-token FP8 quant) 10 µs → CK FP8
in_proj 25 µs → `_replayssm_kda_fused_kernel` (conv + f_b + ReplaySSM replay + recurrence, #3628) 24 µs →
`_rmsnorm_gated_fp8_per_token_kernel` 4.2 µs → o_proj FP8 7 µs. vLLM's chain over the same span: `_kda_fb_gemm` 5 +
`_causal_conv1d_update` 5 + `kda_verify_rmsnorm` 9 µs (states read-only, then a 0.44 ms/step commit ATOM avoids).

Port [R]: #4413 fuses the gated norm and o_proj's per-1×128 E8M0 quant into the gfx1250 Gluon kernel's epilogue. There,
each program owns one head and its 128 columns are one quant group. Here, o_proj takes a **per-token** FP8 input, so the
scale spans all 12 heads of a token, which the fused kernel spreads over 12 programs. Commit `61adce37e`:
- each (sequence, head) program stores its bf16 rows, then counts in on a per-sequence arrival counter (`acq_rel`, gpu scope);
- the last of a sequence's programs reads every head's rows of the sequence and runs the norm kernel's body token by token;
- it writes o_proj's FP8 input and per-token scale, then resets the counter;
- padded sequences write +0 codes and a 0 scale; the counters are one int32 buffer per device, taken at load time.

Exact [M]: byte-identical FP8 codes and scales to the separate launch (GPU tests: decode / verify / fork scenes, eager
and graph replay, 16 launches in a row; `tests/model_ops/test_replayssm_kda_onorm_gpu.py`).

Slower [M] (`notes/tp8dcp8/kda/kda_bench.py`, CUDA-graph replay, 4 rotating state sets, µs a launch):

| sequences × 5 tokens | 4 | 8 | 16 | 21 | 24 |
|---|---:|---:|---:|---:|---:|
| fused alone | 17.0 | 19.0 | 20.8 | 21.8 | – |
| fused + separate norm launch (today) | 19.6 | 21.8 | 23.2 | 24.6 | 39.4 |
| fused with the norm epilogue (item 1) | 24.8 | 27.3 | 31.3 | 33.3 | 49.5 |

Where the 8 µs goes (N=16, variants with a debug switch, not committed): the `acq_rel` arrival alone +3.8 µs (its
release writes back L2 on every program); the serial per-token tail in one program +5.8 µs; a relaxed arrival after
draining the loads still 28.4 µs. A cross-head per-token scale needs a grid-wide step, which costs more than the 4 µs
launch it saves. The fusion would pay only with a per-head (per-1×128) quant of o_proj's input, which means a
block-scaled o_proj GEMM (as on gfx1250).

Also tried, not committed: value-split programs (2/4/8 programs per (sequence, head), each owning head_dim/N state
rows; the shared q/k conv state and k/g records written by the last to finish reading; `scratch/kda_arfuse/wip/`).
Correct (all the fused-kernel tests pass at 2/4/8), but at 16 sequences 22.4 / 29.6 µs (VS=2/4) against 20.8: the
launch isn't per-program-latency bound at 16+ sequences. It only helps at ≤ 8 (19.0 → 16.8 µs at 8).

## Item 2: fused TP all-reduce + AttnRes + RMSNorm

The kernel [R] (Inferact/amd-kernels `norm/allreduce_attnres_rmsnorm_h7168_ranks8`, FlyDSL, entry
`norm/attnres_rmsnorm_common`):
- the 8-rank all-reduce, as a two-phase reduce-scatter / all-gather by posted writes into persistent mailboxes;
- the prefix add (in place), the AttnRes softmax mix over the bank's live rows (with the bank-row write where a block
  closes), and the RMSNorm;
- one launch, one workgroup a row, M 1..256. One communicator per rank (14.7 MiB of mailboxes), on the compute stream.

**2a. o_proj site (`ATOM_K3_AKR_ATTNRES_AR`, commit `ffbaf79e1`)** — `kimi_k3/akr_attnres.py` `SiteFusion`; the MoE
layers' post-attention op (`KimiDecoderLayer.post_attention_forward`, already opaque, o_proj's partial already
unreduced) hands o_proj's partial to the kernel instead of the custom all-reduce + `_attn_res_fused`.
- Declines and keeps the stock path where the site folds an FP8 quant for its consumer (dense MLP) or the entry's
  blocker refuses (rows > 256: prefill chunks, logged once).
- Bound lazily on first use (collective, in the eager warm-up before capture).

**2b. layer-input site (`ATOM_K3_AKR_ATTNRES_INPUT`, commit `175fe3ec8`)** — vLLM's deferral.
- At build, each akr-chain MoE layer L is paired with layer L+1. L+1's input site runs as the opaque op
  `kimi_k3_akr_input_site`, which returns `(y, y_scale, prefix_out)` in the layer's static form.
- Per step, both ends decide from the row count alone (`InputSite.defers`). The step defers only if:
  - rows ≤ the chain's cap (192) and the kernel's (256);
  - it is not a row-tail step;
  - no drafter hook is on layer L. The DSpark aggregate taps, layers 75/79/83/87/91, read the whole sum.
- When it defers:
  - the chain skips its final all-reduce and hands back its TP partial (`LayerChain.forward(defer=True)`);
  - the op runs the kernel on it, with `block_write_idx` where a block closes;
  - then aiter's per-token FP8 quant runs where input_layernorm folds one (the KDA in_proj; DSA layers take bf16).
- Otherwise both ends run as before. A declined call all-reduces and runs the stock site. The flag keys the compile
  cache.
- First server run: GSM8K 0.0225 (`runs/20261211T1914Z_kda-srv-r12c`). Cause: the producer's link to the next layer was
  set through `nn.Module.__setattr__`, which registered layer L+1 as a submodule of layer L and renamed its parameters,
  so the checkpoint missed them. Now `object.__setattr__`, plus a test that the module tree and the parameter names are
  unchanged.

Numerics (`notes/tp8dcp8/kda/attnres_check.py`, torchrun on 8 GPUs, against ATOM's AR + `AttnRes` on the reduced sum,
real `AttnRes` sites with block size 12) [M]:
- prefix out and bank row: bit-identical;
- bf16 output: cosine ≥ 0.99996, max error ≤ 1.0e-2 of the row max. The fused kernel's error against fp64 is 3.8e-3,
  ATOM's 8.4e-3: the fused kernel mixes the bf16-rounded prefix, ATOM's the fp32 sum;
- FP8 input (2b, KDA layers): as close to the bf16 mix as the stock FP8 path (cosine 0.99962 vs 0.99963, max error
  4.2e-2 vs 3.9e-2: one FP8 code near the row max);
- 5-200 rows, 1/4/8 bank rows, with and without a prefix, eager and graph replay.

Per-layer site wall time at B=16 (rank 0, main stream, `notes/tp8dcp8/kda/sites.py`, median over 5.4K layers) [M]:

| site | baseline | item 2a | final |
|---|---:|---:|---:|
| MLP site: o_proj end → router start (AR + `_attn_res_fused`, or the fused launch) | 21.2 µs | **15.7 µs** | 15.5 µs |
| input site: latent tail end → next layer's first GEMM | 22.0 µs | 22.1 µs | 19.4 µs (KDA: 15.0 fused + 4.9 FP8 quant; DSA ~15.4) |

Kernel time a step, B=16, rank 0 (`kern_list.py`) [M]: baseline `cross_device_reduce_2stage` 2.45 ms (187 calls)
+ `_attn_res_fused` 1.79 ms (186); item 2a `cross_device_reduce_2stage` 1.53 ms (95) + `_attn_res_fused` 0.99 ms (94)
+ `allreduce_attnres_rmsnorm_*` 1.48 ms (92, 16.1 µs each, of which up to a few µs is rank skew the custom all-reduce used
to absorb). The `_replayssm_kda_fused_kernel` (1.68-1.70 ms) and `_rmsnorm_gated_fp8_per_token_kernel` (0.29 ms) are
unchanged. Final (2a + 2b): `allreduce_attnres_rmsnorm_*` 2.73 ms (178 calls, 15.3 µs each), `cross_device_reduce_2stage`
0.78 ms (9 calls: the step's first all-reduce, which absorbs the ranks' start skew, ~87 µs each, as before),
`_attn_res_fused` 0.09 ms (8: the layers after the drafter taps), the input sites' FP8 quant +0.35 ms (87 × ~4.5 µs of
`dynamic_per_token_scaled_quant`): 3.95 ms against 4.24 for the all-reduces + AttnRes of the baseline, step −0.96 ms.
The FP8 quant at the KDA inputs (4.5-4.9 µs) is the next fusion candidate: vLLM avoids it with a bf16 in_proj; an FP8
epilogue in the kernel would take it to ~15 µs a site.

## Flags, trees, commits

| flag (default off) | item | commit on `infx/k31-tp8dcp8-decode-r5-kda` | R12 |
|---|---|---|---|
| `ATOM_KIMI_KDA_ONORM_FUSION` | 1 | `61adce37e` | **off** (+8 µs a layer) |
| `ATOM_K3_AKR_ATTNRES_AR` | 2a | `ffbaf79e1` | **on** (needs the amd_kernels mount) |
| `ATOM_K3_AKR_ATTNRES_INPUT` | 2b | `175fe3ec8` | **on** |

- Decode tree `src/atom-k31-tp8-decode-r5-kda` (worktree of the ATOM repo, branch `infx/k31-tp8dcp8-decode-r5-kda`,
  HEAD `175fe3ec8`) = r4-dsa `d7ab7498a` (untouched; the live P/D tree) + the 3 commits above. docs/environment_variables.md
  lists the flags.
- No aiter change: no new overlay (decode keeps `src/aiter-topk-longrow-ov`, `8cf76c697` over the image's `b1bf2baa8`).
  External: Inferact/amd-kernels `b0f594c` (`ext/amd-kernels`), already mounted for the akr chain.
- Prefill tree unchanged (`src/atom-k31-tp8-prefill-r5`): nothing here changes what the prefill writes or P/D moves.
- Tests (in the nightly image on 189, `notes/tp8dcp8/kda/unit_job.sh` / `unit_all.sh`; logs `runs/*_kda-unit-*`):
  - `tests/model_ops/test_replayssm_kda_onorm_gpu.py` (item 1, GPU);
  - `tests/models/test_kimi_k3_kda_decode_fused.py` (+2: flag routing);
  - `tests/model_ops/test_replayssm_kda_fused_gpu.py` (unchanged, passes);
  - `tests/models/test_kimi_k3_akr_attnres.py` (2a/2b: binding, declines, the per-step decision, both-ends call, the
    module-tree check);
  - `tests/models/test_kimi_k3_akr_moe.py`;
  - plus `attnres_check.py` on 8 GPUs (PASS).
  - Last runs: 80 passed (`*_kda-unit-in3`), 20 passed (`*_kda-unit-in4`), earlier 135 passed with the value-split tests.
    black + ruff clean on the changed files; ruff's F402 in `atom/config.py:986` is pre-existing.
- Standalone bench overrides: `overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12b.yaml` (2a), `-r12c.yaml` (2a + 2b),
  `-r12a.yaml` (item 1, not run).

## Next P/D run (R12 = R11 + these flags, 1P2D C=64) — ready, not launched

- Override `overrides/nightly-tp8dcp8-1p2d-c64-r12.yaml` = `nightly-tp8dcp8-1p2d-c64-r11.yaml` + decode env
  `ATOM_K3_AKR_ATTNRES_AR=1`, `ATOM_K3_AKR_ATTNRES_INPUT=1` (R11's decode flags kept: `ATOM_K3_MONO_DCP_PD_DECODE "0"`, `AITER_TOPK_DECODE_LONG_ROW_SPLIT "1"`, `ATOM_K3_AKR_MOE "1"`, the five DSA / DSpark flags). Prefill env unchanged.
- Launch `runs/r12_c64_launch.sh` (R11's script with the r5-kda decode tree and the r12 override; the nodes are R11's,
  so edit PREFILL / DECODE and prep with `prep-r12c64`):
  - decode tree `src/atom-k31-tp8-decode-r5-kda` (`175fe3ec8`); prefill tree `src/atom-k31-tp8-prefill-r5`;
  - `NIGHTLY_AITER="prefill src/aiter-qr-rs-ag, decode src/aiter-topk-longrow-ov"` (as R11);
  - `NIGHTLY_DECODE_MOUNTS="-v ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"` (as R11).
- Decode log lines to check: `Kimi-K3 fused all-reduce + AttnRes + RMSNorm on (o_proj -> MLP site)`
  and `... on at the layer inputs (MoE final all-reduce deferred)` (8 ranks each); `declined a call: ... rows (the kernel takes 1..256)` is expected for prefill chunks only.
- Memory: +14.7 MiB a rank (mailboxes).
- Expected: ~−1.0 ms a step at B=16 (−2.9 %), −0.8 ms at B=8; at R11's ~10.6 running ~−0.85 ms a step, ITL ~−0.25 ms at AL 3.363 [I].

## Unverified

- **P/D**: standalone only (connector built, no transfers). The flags touch neither the KV format nor the transfer.
- **Long rows** (≥ 500K requests in a step): not in the bench's 100-140K prompts.
- Item 1 was not run in a server: the kernel microbench is +8 µs a launch at every batch measured.
- Item 2's GPU-time split comes from one 2 s profile window per run (rank 0).
- Rows 121-192 (max-num-seqs 24 × 5 = 120): the chain and the kernel take them, but no bench step had them.
- Eager decode steps beyond warm-up (every bench step is graph-replayed); TBO; PP > 1 (2b is PP-stage-local; untested).
- Log noise: a declined call (prefill chunks > 256 rows) logs once per distinct row count. A fix keyed on the reason
  without its numbers is parked as `scratch/kda_arfuse/wip/log-dedupe.patch`, not in the tree: node 189 was released
  before it could be tested in the image.
- The in-place prefix update relies on nothing reading the old prefix after a site (true in ATOM's decoder and the DSpark
  taps, whose producing layers never defer). It is not declared to torch.compile as a mutation.

## Tools

`notes/tp8dcp8/kda/`:
- `bench.sh` / `bench_server189.sh`: the server bench on 189;
- `unit_job.sh` / `unit_all.sh`: pytest + lint + 8-GPU check (+ microbench) in the image;
- `attnres_check.py` (torchrun) and `kda_bench.py` (the fused KDA launch microbench; needs the value-split wrapper
  from `scratch/kda_arfuse/wip/replayssm.py.vsplit` for its VS columns);
- `prof_extract.sh` (profile → pkl → kernel list);
- `sites.py` (per-site wall times);
- `seq.py` (the kernel sequence around a kernel).
