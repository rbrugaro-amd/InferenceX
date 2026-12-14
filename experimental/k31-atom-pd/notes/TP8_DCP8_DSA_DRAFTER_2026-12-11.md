# TP8/DCP8 decode: DSA attention path and DSpark drafter (items 3 and 4 of the vLLM trace compare), 2026-12-11

Goal: port the two remaining decode items of `notes/VLLM_VS_ATOM_TRACE_COMPARE_2026-12-11.md` §6 into ATOM's Kimi-K3.1
FP4 TP8/DCP8 P/D decode, each behind a default-off flag, measured standalone (realistic routing), in one tree for the
next P/D run (R10-2N + these flags, 1P1D C=32).

- Item A, DSA attention path (est. −0.8 ms a step at B=16).
- Item B, DSpark drafter (est. −0.4 ms a step).

Tags: [M] measured, [R] read in code, [I] inferred.

## Result

Standalone TP8/DCP8 decode on node 190 (Mooncake consumer built, no transfers), mono off, AgentX-like 100-140K prompts,
client step time (`notes/tp8dcp8/k2bw` bench, `notes/tp8dcp8/dsa/bench_server190.sh`); every run has R10's decode flags
(akr MoE chain, mono "0", long-row top-k overlay) [M].

| step (ms) | B=8 | B=16 | B=24 |
|---|---:|---:|---:|
| baseline: r3-fmoe, r10check flags (`runs/20261211T0942Z_dsa-srv-base190`) | 27.17 | 34.36 | 40.16 |
| + item A (DSA stream + fused combine; `*_dsa-srv-r11a`) | 26.46 | 33.33 | 38.91 |
| + item B (fc TP + one-launch context write + one-launch q/k/KV) = **final** (`*_dsa-srv-r11final`) | **26.39** | **33.22** | **38.76** |
| item A | −0.71 | **−1.03** | −1.25 |
| item B (on top of A) | −0.07 | **−0.11** | −0.15 |
| final vs baseline | −0.78 (−2.9 %) | **−1.14 (−3.3 %)** | −1.40 (−3.5 %) |

- **GSM8K (5-shot greedy, 400) with the final flags: 0.9850** (0 errors; gate ≥ 0.98). With all six flags (the SWA
  Gluon read included): 0.9875. Reference: r10check 0.9950 (node 177).
- Item A is about the vLLM estimate (−0.8 ms at B=16, est.; measured −1.03). Item B is well under its −0.4 ms estimate:
  its kernels save −0.32 ms a step on the GPU (B=16 trace), but the draft context write is host-paced
  (eager ring-plan prep), so the step only sees ~0.1 ms [I].
- Draft acceptance unchanged by B: 2.73 tokens/forward over the whole server life in both the baseline and the
  six-flag run (`*_dsa-srv-r11all`, same bench, no GSM8K; its draft read took an FP8 query).
- FP4 index cache (part of A): not done (needs `--block-size 64` and Mooncake support for the e8m0 scale plane; below).

## Upstream checked (2026-12-11)

ATOM and aiter, merged and open PRs, by GitHub search API (unauthenticated) and PR pages; raw results in
`scratch/dsa_drafter/up/` (`s/*.json`, `bodies.txt`, `search.sh`), the earlier compare's lists in
`runs/20261211T0214Z_k31-vllm-c64-repro/analysis/upstream_{search,prs}.txt`.

| PR | state | what | used here |
|---|---|---|---|
| ATOM #3042 | merged 11-18 (`cad76541`) | OPUS MXFP4 DSA index cache (`--index-cache-dtype fp4 --index-cache-layout mfma`), mono indexer for K3.1/GLM DCP8 | **already in both trees** (r3-fmoe base and prefill r5 contain `cad76541`); not enabled, see "FP4 index cache" |
| aiter #7798 | merged 11-17 (`1e6fdb766`) | OPUS FP4 indexer writer, shuffled bf16 indexer GEMM | **already in the image's aiter** (`b1bf2baa8` contains it) |
| ATOM #3629 | open | send a PP prefill's DSA index cache to a TP8×DCP8 decode over Mooncake | FP8 index only (FP4 not discussed); not needed for TP8 prefill |
| ATOM #4375 / #4389 / #4180 / #3615 | open / open / merged / merged | FP4 prefill plane memory, top-k row bound, mono indexer FP4 MFMA (64-row blocks), FP4 DCP staging | no |
| aiter #8177 | open | `pa_mqa_logits_fp4_rowgroup` with physical page strides (vLLM's FP4 index keys inside a merged KV page) | no (vLLM layout) |
| aiter #9415 | closed | FlyDSL `mqa_logits_mxfp4` on the MFMA plane | no |
| ATOM #3748 | merged 11-27 | `ATOM_GRAPH_SIDE_STREAMS` (off on gfx950 when `GPU_MAX_HW_QUEUES` > 4: captured side streams record serialized) | **respected**: the indexer fork asks `graph_records_single_stream()`; our decodes do not set `GPU_MAX_HW_QUEUES`, so side streams record |
| ATOM #3311 | merged 11-26 | DCP sparse **prefill** indexer exchange on a side stream | the pattern (`exchange_stream`, `index_exchange_done`) extended to decode |
| ATOM #3006 | merged 12-10 | mono MLA prep/post folds into K2 (≤ 16 rows, **DSA layers excluded**) | no (mono off) |
| aiter #9489 | open (12-09) | `dcp_lse_combine` with an optional sigmoid output gate (−30..−52 µs a step) | alternative to A2's gate part; A2 fuses W_UV as well |
| ATOM #3048 | merged | DCP mailbox merge backend (our current combine) | the fallback |
| ATOM #2994 / #3193 / #2940 | open / open / closed | o_proj quant in the MLA gate; gfx1250 fused DCP merge; mono K2 merge + gate | no |
| ATOM #4300 | merged 12-10 | MiniMax-M3.1 DSpark: fc split over TP + one-launch context cache write; "Kimi-K3 DSpark GQA can switch in a follow-up" | **B1 ported**; B2 same shape, own kernel (K3 ring layout) |
| ATOM #4102 | merged 12-10 | released K3.1 DSpark SWA drafter + window ring | in our trees (with the ring P/D patch, `src/atom-k31-ring-pd`) |
| ATOM #2953 + aiter #8001 | open / open | one aiter launch for the GQA draft's q/k norm + RoPE + K/V write (`ATOM_K3_DRAFT_QKROPE`) | not usable (aiter #8001 not in the image); B4 is a Triton kernel of the same fusion |
| ATOM #4403 | open | K3.1 window ring: per-step draft prep in a few launches | no (host prep) |
| aiter #6764 | open, stale | FlyDSL non-causal multi-token PA decode with sliding window (1.25x on a K3 draft) | no |
| ATOM #4202 / #4229 / #3721 / aiter #8375 | open / merged (M3) / merged (M3) / closed | DSpark Markov sampling fusions | no (Markov is 0.12 ms on both sides) |
| ATOM #4413 / #4209 / #4272 / #4106 | merged on `k3-455-dev` only | gfx1250 K3 decode work (MLA g_proj merge, GQA draft on P/D) | no |

Nothing upstream (merged or open) does: an FP4 index cache at `--block-size 128` or over a Mooncake P/D connector;
a decode MLA prologue beside the DSA indexer; LSE combine + W_UV + gate in one kernel; a Kimi-K3 port of #4300.
Inferact/amd-kernels `b0f594c` (already mounted for the akr MoE chain) has `dcp8_lse_combine_vup_mla_h12_kv512`.

## Design

Tree `src/atom-k31-tp8-decode-r4-dsa` (branch `infx/k31-tp8dcp8-decode-r4-dsa`) = r3-fmoe `bc37fea06` + 6 commits,
one flag each, all default off. Decode-only: none of them changes what the prefill writes or what P/D moves (the KV
format, the index cache and the draft's window ring are byte-compatible), so the prefill tree stays r5.

**A1. DSA indexer exchange on the alt stream (`ATOM_K3_DSA_INDEXER_STREAM`)** [R]
- What the DSA decode did on one stream, at 80 rows: q_a GEMM, norm, indexer wq_b, index-key write, then the DCP
  candidate exchange (FP8 logits 27, top-k 19-34, score all-gather 19-22, select/merge 34, pack 4: ~100-130 µs), then
  the MLA prologue (q_b 17, W_UK BMM 18-20, RoPE + KV write 5-9) and the sparse MLA.
- The prologue does not read the exchange. vLLM overlaps them (its prologue on the aux stream). Here the exchange goes
  to the layer's alt stream instead: the `sparse_attn_indexer` op forks after its key write (everything the side
  stream reads was made in the op or is persistent: q_quant, the head weights, the index cache, the metadata
  buffers), records `index_exchange_done`, and returns; the main stream runs g_proj (moved ahead of the attention
  call) and the MLA prologue; `MLAAttention._dcp_decode` joins before the query gather / sparse MLA (and
  `_forward_decode` joins as a guard). Never two cross-rank kernels at once: the exchange's all-gather runs beside
  GEMMs only (QREP is on: no query gather).
- Graph-safe (fork and join inside the captured step, `record_stream` on the op's own tensors). Not under TBO, not
  where `ATOM_GRAPH_SIDE_STREAMS` keeps a graph on one stream (#3748), not when the key-write path scores the graph's
  own buffers (no fused writer).
- Measured in the trace [M]: g_proj + its input quant, q_b, W_UK and the RoPE/KV write run on a second stream beside
  logits, top-k, all-gather, select and pack (stream ids in a replayed graph are HIP's branch streams, not ours).

**A2. W_UV + DCP LSE combine + output gate in one launch (`ATOM_K3_DSA_FUSED_COMBINE`)** [R]
- Production DCP tail (project-before-merge): W_UV of all 96 heads (per-tensor FP8 BMM, 11 µs), the mailbox LSE
  combine (19 µs), the fused sigmoid gate + o_proj quant (4 µs).
- Now Inferact/amd-kernels `dcp8_lse_combine_vup_mla_h12_kv512` (FlyDSL; vLLM's kernel; `atom/model_ops/kimi_k3/
  dsa_combine.py`): each rank up-projects its partials with a bf16 W_UV and pushes each owner's 12 heads into its IPC
  slot; the owner LSE-weights, sums in rank order in fp32 and multiplies by sigmoid(gate). 13.5 µs at 80 rows [M],
  plus o_proj's own per-token quant (4 µs).
- W_UV is the bf16 gather of the dequantized kv_b_proj (`W_UV_akr`, 12.6 MB a DSA layer a rank, ~290 MB total), so
  the tail is closer to the reference than the FP8 BMM it replaces. The empty-shard mask (owned_counts == 0) goes in
  as one "request" a row (`seq_lens = owned_counts`, `query_start_loc = arange`).
- The gate reaches the attention op through its MLA-unused `qkv` slot; `MLAAttention.forward` returns the gated
  output on every path (fused, else `sigmoid_mul`, also on a recorded prefill split).
- Checked on 8 GPUs against the package's fp32 reference with ATOM's masks and the gate (`notes/tp8dcp8/dsa/
  combine_check.py`): min cosine 1.000000, max error <= 2.4e-3 of the row max, T = 5/16/80/120 [M].

**B1. Draft context `fc` split over TP (`ATOM_K3_DSPARK_FC_TP`)** — ROCm/ATOM#4300's `build_context_fc` /
`context_fc_out` ported into `DSparkDraftModel` and used by `KimiK3DSparkGQA`: a ColumnParallelLinear (896 of 7168
columns a rank) + an all-gather (aiter custom AG), instead of every rank reading the 0.5 GB weight.
[M] 129 µs → 21 + 9 µs (hipBLASLt split-K) + 9 µs all-gather.

**B2. Draft context K/V write in one launch (`ATOM_K3_DSPARK_CTX_KV_FUSED`)** — one k/v GEMM for all 5 layers
(their k/v rows laid end to end on the first eager write, 18 MB a rank) and one Triton launch
(`atom/model_ops/triton_dspark_ctx_kv.py`) for every layer's per-head k_norm, RoPE, FP8 clamp and ring write, with the
unfused path's rounding points. The ring's per-layer K/V planes are one pool's evenly spaced views (`ctx_kv_plan`
checks it from host integers; anything else keeps the per-layer writes). [M] ~150 µs of per-layer launches → 16 µs
GEMM + 5 µs kernel.

**B3. SWA draft read on aiter's Gluon attention (`ATOM_K3_DSPARK_SWA_GLUON`)** — measured, **not recommended**:
the Gluon kernel needs q in the cache dtype, so the bf16 query is clamped and cast to FP8 (two launches, 8 µs) and
the kernel itself is 26-27 µs against the Triton 2D kernel's 30-32: a net +4-5 µs a layer. Left in the tree, off.

**B4. Draft block-pass q/k norm + RoPE + K/V write in one launch (`ATOM_K3_DSPARK_QK_FUSED`)** — per draft layer,
DualRMSNorm + RoPE + two clamps + `reshape_and_cache_flash` (5 launches, ~24 µs) → one Triton launch
(`triton_block_qkv_norm_rope_cache`, one program a row and head), same rounding points, q_norm's eps for both (as
DualRMSNorm). vLLM runs the same fusion (`norm_rope_insert`); ATOM #2953 is the aiter-kernel version (needs aiter#8001,
not in the image). [M] 4-5 µs a layer (one program a (row, head); 9 µs with one a row, the first run).

Not ported: vLLM's FlyDSL SWA attention (`flydsl_swa_gqa_attn.py` lives in vLLM's tree, written for its ring
layout), its fused Markov chain (0.12 ms on both sides), and its DSA prologue / q_b + W_UK + gather / FlyDSL sparse
MLA kernels (each a separate port; not in the brief's item list).

## FP4 index cache (A, part 1): not done, why

- ATOM's MXFP4 index cache (#3042, in our trees) requires `--block-size 64` (`sparse_indexer_fp4.FP4_KV_BLOCK_SIZE`:
  the e8m0 row swizzle describes 64-row blocks). R10 runs `--block-size 128` on both sides; the block size is the
  KV pool page, the prefix-cache hash unit, the LMCache offload chunk and the Mooncake transfer unit, so it changes
  every P/D path, not only the indexer.
- P/D: with an FP4 index the MLA builder refuses any transport that reads the PAGE region map
  (`aiter_mla.py`: "the P/D backends ... parse one index region per layer and cannot place its separate e8m0 scale
  plane"); only `lmcache_mp` and dense offload carry both planes. The Mooncake connector would have to publish and place
  two index regions per layer (data + scales), on the producer and the DCP consumer. ATOM #3629 (open) only covers the
  FP8 index for PP prefill.
- So the prefill tree would change too (FP4 writer under DCP prefill staging, block 64), and the connector work is
  new code on both ends. The gain is ~10 µs a layer (26 → 16 µs logits, vLLM's FlyDSL rowgroup kernel; ATOM's OPUS
  scorer at our shapes is unmeasured), ~0.23 ms a step. Split off per the brief; the decode-only parts below went first.

## Flags, trees, commits

| flag (default 0) | item | commit on `infx/k31-tp8dcp8-decode-r4-dsa` | P/D run |
|---|---|---|---|
| `ATOM_K3_DSA_INDEXER_STREAM` | A1 | `eeab27bc6` | **on** |
| `ATOM_K3_DSA_FUSED_COMBINE` | A2 | `61ce09dd4` | **on** (needs the amd_kernels mount) |
| `ATOM_K3_DSPARK_FC_TP` | B1 | `d3d53427b` | **on** |
| `ATOM_K3_DSPARK_CTX_KV_FUSED` | B2 | `df5921c54` | **on** |
| `ATOM_K3_DSPARK_SWA_GLUON` | B3 | `a1c9bcf5a` | **off** (slower) |
| `ATOM_K3_DSPARK_QK_FUSED` | B4 | `d7ab7498a` | **on** |

- Decode tree: `src/atom-k31-tp8-decode-r4-dsa` (worktree of the ATOM repo, branch `infx/k31-tp8dcp8-decode-r4-dsa`,
  HEAD `d7ab7498a`) = r3-fmoe `bc37fea06` (the live R10 tree, untouched) + the 6 commits above. 17 files,
  +1.5K lines; docs/environment_variables.md lists every flag.
- Prefill tree: unchanged (`src/atom-k31-tp8-prefill-r5`). No aiter change: no new overlay (the decode keeps
  `src/aiter-topk-longrow-ov`, `8cf76c697` over the image's `b1bf2baa8`).
- External: Inferact/amd-kernels `b0f594c` (`ext/amd-kernels`, already mounted on the decode for the akr chain) now
  also serves `dcp8_lse_combine_vup_mla_h12_kv512`.
- Tests (in the nightly image on 190, `notes/tp8dcp8/dsa/unit_job.sh`; `runs/20261211T0941Z_dsa-unit-r4final/pytest.log`): `tests/models/test_kimi_k3_dsa_stream.py` (flag, side-stream choice,
  join, a captured fork/join on the GPU), `test_kimi_k3_dsa_combine.py` (flag, shape, fallbacks),
  `test_kimi_k3_dspark_ctx_kv.py` (plan admission; GPU: context write and block pass against the unfused aiter ops,
  head_dim 64 and 128), `test_kimi_k3_dspark_swa_gluon.py` (GPU: Gluon vs Triton read), `tests/test_dspark_draft.py`
  (#4300's fc gather test + flag), plus `combine_check.py` on 8 GPUs (torchrun). **104 passed**; 6 failures in
  `tests/test_kimi_k3_dspark_gqa.py` are pre-existing (its stub `speculative_config` lacks `.method`, which #4102's
  `dspark_window_ring` reads; neither file is touched here). black + ruff clean on every changed file.

## Measurements

Per-layer and per-phase kernels, B=16 profiler window (2 s, rank 0), `notes/tp8dcp8/dsa/dsa_blocks.py` (DSA block =
first kernel after the layer's AttnRes to o_proj's all-reduce, wall; kernel medians a layer, all streams) [M]:

| B=16, rank 0 | baseline | A only | final |
|---|---:|---:|---:|
| DSA attention block a layer (wall) | 283.4 µs | 239.2 µs | 238.6 µs |
| DSA blocks a step (24 layers) | 6.86 ms | 5.79 ms | 5.78 ms |
| draft context write (`draft_kv_ring`) | 0.330 ms | 0.326 ms | **0.102 ms** |
| draft block + Markov (`propose_dspark`) | 1.053 ms | 1.053 ms | **0.961 ms** |
| GPU step period (profiled) | 35.52 ms | 34.58 ms | 34.57 ms |

DSA layer kernels (µs a layer, median):

| kernel | baseline | final |
|---|---:|---:|
| W_UV BMM (FP8) + W_UK BMM (`_batched_gemm_a8w8`, both) | 28.9 | 19.5 (W_UK only, side branch) |
| `aiter_dcp_lse_combine` (mailbox) | 18.7 | – |
| `_fused_sigmoid_mul_fp8_per_token_quant` | 4.3 | – |
| **`dcp8_lse_combine_vup_mla_h12_kv512_m5_e_gate`** | – | **13.4** |
| o_proj input quant (`dynamic_per_token_scaled_quant`) | – | 4.1 |
| FP8 logits / top-k / score all-gather / select | 26.8 / 22.4 / 20.0 / 33.5 | 30.5 / 33.7 / 23.6 / 33.6 (slowed by the overlapped GEMMs) |
| g_proj / o_proj (`kernel_gemm_0`) | 15.4 (the two together) | 22.6 (g_proj, beside the exchange) / 7.2 |
| indexer wq_b / q_b (CK FP8) | 23.0 (the two together) | 6.5 / 17.7 (beside) |
| g_proj input quant / RoPE + KV write | 4.3 / 5.4 | 8.2 / 8.0 (beside) |

- Split of A at B=16 [I from the kernels]: the fused tail saves ~16 µs a layer (−0.39 ms a step); the overlap the
  rest (~−0.68 ms), net of the exchange kernels running 3-11 µs slower beside the prologue GEMMs.
- Draft at B=16 [M]: context fc 129 µs → 22 + 9 µs (hipBLASLt split-K, 896 columns) + 9 µs all-gather; per-layer
  context writes (~150 µs) → one 16 µs GEMM + one 4 µs kernel; per draft layer, 5 launches (~24 µs) → one 4-5 µs
  `_block_qkv_norm_rope_cache_kernel`. The SWA read stays `kernel_unified_attention_2d` at 30-31 µs a layer (Gluon:
  26-27 µs + 8 µs of query cast: B3 off).
- Remaining vs vLLM (its numbers from the compare note): fc 31 µs vs 18 (a tuned bf16 GEMM row for N=896, K=35840
  would close it); SWA read 31 µs vs ~15 (FlyDSL swa_gqa); DSA block 239 vs 227 µs (FP4 logits, its prologue / gather
  kernels, FlyDSL sparse MLA).

## Next P/D run (R10-2N + these flags, 1P1D C=32)

R11 = R10-2N (1P1D C=32) + the five recommended decode flags. Ready to launch, not launched:

- Override `overrides/nightly-tp8dcp8-1p1d-c32-r11.yaml` = `nightly-tp8dcp8-1p1d-c32-r10.yaml` + decode env
  `ATOM_K3_DSA_INDEXER_STREAM=1`, `ATOM_K3_DSA_FUSED_COMBINE=1`, `ATOM_K3_DSPARK_FC_TP=1`,
  `ATOM_K3_DSPARK_CTX_KV_FUSED=1`, `ATOM_K3_DSPARK_QK_FUSED=1` (R10's `ATOM_K3_MONO_DCP_PD_DECODE "0"`,
  `AITER_TOPK_DECODE_LONG_ROW_SPLIT "1"`, `ATOM_K3_AKR_MOE "1"` kept). Prefill env unchanged.
- Launch `runs/r11_1p1d_launch.sh` (PREFILL / DECODE default to 162 s0 / 190 s1; e.g. `PREFILL="<runner>:<243 ip>"`):
  - decode tree `src/atom-k31-tp8-decode-r4-dsa` (`d7ab7498a`); prefill tree `src/atom-k31-tp8-prefill-r5`;
  - `NIGHTLY_AITER="prefill src/aiter-qr-rs-ag, decode src/aiter-topk-longrow-ov"` (as R10);
  - `NIGHTLY_DECODE_MOUNTS="-v ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"`
    (as R10; now also needed by `ATOM_K3_DSA_FUSED_COMBINE`).
- Log lines to check on the decode: `Kimi-K3 DSA fused combine on (LSE combine + W_UV + gate, up to 120 rows)` (8 ranks),
  `Kimi-K3 DSpark context K/V write: one launch for all layers`; none of `ATOM_K3_DSA_FUSED_COMBINE declined a step`.
- Memory: +~290 MB a rank (bf16 W_UV of 24 DSA layers) + 18 MB (draft k/v rows) + ~6 MB IPC pools, at
  `gpu-memory-utilization 0.90`.
- Expected: ~−1.1 ms a step at B=16 (−3 %), ITL ~−0.35 ms at AL 3.363 [I].

## Unverified

- **P/D**: nothing here has run under a live Mooncake decode (standalone, connector built, no transfers). The flags
  touch neither the KV format nor the transfer, but the side-stream fork has not met a step with KV landing.
- **Long rows**: the bench's prompts are 100-140K; no ≥ 500K request was in a measured step (the side stream runs the
  long-row top-k overlay's kernels too).
- **Per-item split inside A and inside B** is from kernel times, not from one-flag servers (only A-only and A+B ran).
- **GSM8K** 0.9850 for the final set against 0.9950 for r10check on node 177; no same-node baseline GSM8K (above the
  gate either way; the fused tail's bf16 W_UV and the overlap are not bit-identical to the baseline).
- **B's host-bound reading** ([I]): the step sees ~0.1 ms of B's −0.32 ms GPU saving; not traced on the host side.
- `ATOM_K3_DSPARK_QK_FUSED`'s one-program-a-(row, head) grid ran in the final server (4-5 µs) and in its GPU test;
  the earlier all-flags run had the one-program-a-row version (9 µs).
- Eager (non-graph) decode steps with A1 on were not exercised beyond warm-up (every bench step is graph-replayed).
- Not run: TBO, `ATOM_GRAPH_SIDE_STREAMS=0`, rows > 120 (max-num-seqs 24 × 5), the FP4 index cache.

## Tools and repro

`notes/tp8dcp8/dsa/`: `lock190.sh` (node-190 lock protocol), `bench_server190.sh` (the k2bw server bench on 190 under
the lock), `hold2.sh` (unit job + baseline / A-only / final benches in a row), `unit_job.sh` (pytest + lint + 8-GPU
combine check in the image), `lint_job.sh`, `combine_check.py`, `dsa_blocks.py` (DSA block / drafter phases from a
profiler pickle). Overrides: `overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r11{a,b,all,all-gluon}.yaml` (bench),
`overrides/nightly-tp8dcp8-1p1d-c32-r11.yaml` (P/D).

```bash
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
python3 -I notes/tp8dcp8/pdgap/extract.py runs/<run>/decode0/torch_prof/rank_0/*.gz runs/<run>/analysis/b16_rank0.pkl
python3 -I notes/tp8dcp8/dsa/dsa_blocks.py runs/<run>/analysis/b16_rank0.pkl 16
```

Side fix: `src/tools/gsm8k.py` read `/shared_nfs/datasets--openai--gsm8k`, which disappeared at ~07:45Z; it now falls
back to the same pinned snapshot under `/shared_nfs/hf-hub-cache/` (`GSM8K_DIR` overrides).
