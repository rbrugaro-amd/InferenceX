# Kimi-K3.1 PP8 prefill: options for the sparse-MLA attention kernel (2026-12-08)

Sections 1-5 are code research. Section 0 is the microbenchmark measured on node 078 (job 396502) at 18:52-19:10Z.
Sources: the ep-main-pp tree, aiter `0f8e5c18d` (the image), upstream
ROCm/aiter `b50e5d398` and ROCm/ATOM `e8f2357d2` (both from 2026-12-08), and the 10:18Z C64 prefill profile
(`runs/20261208T1018Z_k31-1p8store-1d16-dspark-c64-realal-prof-v2`). Scratch files are in
`scratch/mla_prefill_opts/`, and the upstream clones are in `scratch/upstream/mla-prefill/`.

## 0. Measured on 078 (prefill image `infx-k31-atom-prefill:main-pp`, aiter 0f8e5c18d, Triton 3.8.0)

`bench_k31_sparse_prefill.py` runs ATOM's exact call: T=8192, 96 heads, top-k 2048, fp8 q/KV `[slots,1,1,576]`,
aiter's plan built with ATOM's arguments, cache flushed before each launch. The default pool has 4M slots (2.3 GB).
The synthetic "overlap" index pattern is described in section 5. Each number is the kernel median. Every variant
matches the fp32 reference to max|err| 1.7-1.9e-3, the same as asm.

| variant | T=8192 overlap, us | vs asm | other runs |
|---|---|---|---|
| asm (today's prefill) | 2703 / 2672 / 2671 | 1.00 | random 2786; T=4096: 1450; T=16384: 5500; 5.2 GB pool: 2892 |
| **opus** (`AITER_MLA_USE_OPUS=1`, routes to `opus_mla_decode_a8w8_32mx4_64nx1_nc`) | **2102 / 2052 / 2038** | **0.76** | random 2169 (0.78); T=4096: 1069 (0.74); T=16384: 4144 (0.75); 5.2 GB pool, `nc_large` entry: 2128 (0.74) |
| asm + XCD-major whole-row plan (host-built) | 2644 | 0.98 | |
| **opus + XCD-major whole-row plan** | **1949 / 1952** | **0.73** (0.95 vs opus) | 5.2 GB pool: 1989 (0.69 vs asm, 0.93 vs opus) |
| asm, q padded to 128 heads | 2976 | 1.10 | |
| HK m16x8 (`AITER_ENABLE_EXPERIMENTAL=1`, 128 heads) | 3612 | 1.34 | |
| Gluon `sparse_mla_fwd`, fp8 dots, 96 heads | 5101 | 1.89 | |
| Gluon, padded to 128 heads | 3626 | 1.34 | |
| aiter plan (`get_mla_metadata_v1`) | 1366-1387 | - | T=4096: 710; T=16384: 2678 |

- **The baseline is calibrated.** asm at 2.67-2.70 ms with synthetic indices sits close to the profiled 2.86 ms on
  pp0/1/4-7. The plan at 1.37-1.39 ms matches the profiled 1.36-1.44 ms.
- **The pp2/pp3 slowdown does not reproduce on 078.** The asm call on each of the 8 GPUs, one at a time, took
  2805 / 2841 / 2849 / 2796 / 2846 / 2836 / 2842 / 2813 us. So it is not GPU index 2/3 in general. Either the node
  that ran the profile (node 165, prefill0) has an issue with those GPUs, or the serving KV-pool allocation is to
  blame. Next step: run `--all-gpus` on that node, and re-profile pp2 to see whether it moves with the stage or the
  GPU.
- **Recommendation.**
  1. **Adopt `AITER_MLA_USE_OPUS=1` on the prefill role.** It is an env-only change that decode already runs, and it
     makes the sparse-MLA kernel about 24% faster: about -0.65 ms per MLA layer, about -2.7 ms/step on pp4 (about
     1% of the bottleneck stage). Gate it with GSM8K and one C64 run.
  2. **Then port the whole-row device plan** (ATOM #4061 `plan_whole_rows`, for dcp=1) with the XCD-major deal. That
     removes the 1.4 ms/step plan and takes about 5% more off the Opus kernel.
  3. Drop Gluon and HK for this shape.

## TL;DR (research, before the measurements)

- **The kernel is not prefill-shaped, and it is not really decode-shaped either.** ATOM sends every prefill query
  token through `mla_decode_fwd` as its own batch row: q_len 1, page size 1, and a list of exactly the 2048 slots it
  selected. `qseqlen4_gqaratio32` describes how one token's 96 heads are packed into the kernel's 128-row tile
  (4 waves x 32 rows). It does not mean 4 tokens per tile. FlashMLA-sparse on NVIDIA uses the same decomposition. No
  upstream fp8, 576-wide (V3.2/K3 layout) sparse-MLA prefill kernel processes a chunk of tokens together. The aiter
  `mla_sparse_prefill*` Opus kernels are for the V4/V4.1 layouts only (D=512 with E8M0 scales).
- **Ceiling.** On the bottleneck stage pp4, MLA attention costs 4 x 2.86 ms + 1.43 ms of metadata = 12.9 ms out of
  251 ms (5.1%). A 1.3x kernel is worth about 1% end to end. The PP rebalance (+15%) and the DSA indexer (30% of GPU
  time) are much bigger levers.
- **New finding: on pp2 and pp3 (GPUs 2 and 3 of the prefill node) the same kernel takes 5.25-5.31 ms instead of
  2.75-2.91 ms.** That holds for every layer and every step (per-call medians: pp2 5235/5248/5287 us, pp3
  5310/5296/5324 us). No other kernel is slower on those GPUs: mqa_logits, the CK GEMMs, the a4w4 MoE and the cache
  write are all within 3%. Only the random 576 B row gather is affected. That costs about 7 ms/step on each of two
  stages that are already 95-96% busy, and it will matter more once the partition is balanced. **This is the
  cheapest MLA item to chase.**

## 1. Code path and kernel selection (Q1)

- `MLAAttention.forward_impl` (`atom/model_ops/attention_mla.py:3683`) takes the absorbed branch for a sparse layer
  (`use_prefill_mla = is_sparse_mla and attn_metadata.run_sparse`):
  1. `_q_proj_and_k_up_proj` runs the MLA W_UK batched a8w8 GEMM.
  2. `fused_qk_rope_concat_and_cache_mla` writes the KV cache and produces fp8 `q_out [T, 96, 576]`. This is the
     `..._seg_kernel` in the profile, about 0.29 ms.
  3. `_forward_prefill_mla` (`:2741`) then reads `sparse_cu_seqlens_q` (= arange), `sparse_kv_indptr`,
     `sparse_kv_indices` (global slot ids, `triton_convert_req_index_to_global_index`) and
     `sparse_kv_last_page_lens` (all 1), and sets `max_q_len = 1`.
  4. Because the KV is fp8 (`use_decode_kernel`), it calls `mla_decode_fwd(q, kv.view(-1,1,1,576), ...,
     page_size=1, **sparse_prefill_work_*)` with the persistent plan.
- The plan comes from `AiterMLAMetadataBuilder._sparse_prefill_work_plan` (`attentions/aiter_mla.py:2339`). It calls
  `get_mla_metadata_v1(..., 96 heads, max_seqlen_qo=1, uni_seqlen_qo=1, fast_mode, kv_granularity=16,
  max_split_per_batch=auto)` once per step per stage, from `_finish_prefill_batch`. The GPU kernel is
  `kn_get_mla_metadata_v1_2_parallel<...,4096>` at 1.36-1.44 ms. It deals about 32 tokens per CU over 256
  workgroups (grid 256). Section 6 measured that it splits about 3% of rows (8434 items for 8192 rows); the reduce takes 5 us.
- Heads stay at 96: `mla_kernel_num_heads(96) == 96`, and the reduce is instantiated at 96. In aiter's C++ head plan
  (`csrc/include/mla_decode_shape.h`), 96 fp8 heads with q_len up to 6 are native on gfx950. The backend
  (`mla_decode_backend`) is chosen as follows:
  - **Opus** if `AITER_MLA_USE_OPUS=1` and page size is 1.
  - Otherwise **HK** if `AITER_ENABLE_EXPERIMENTAL=1` and kernel_heads x q_len == 128, which 96 heads never meets.
  - Otherwise **asm**.

  asm runs `mla_a8w8_qh32_qseqlen4_gqaratio32_ps`: a 128-row workgroup on 4 waves, with 96 rows live. Opus routes the
  same shape to `opus_mla_decode_a8w8_32mx4_64nx1`, a HIP port of the same SP3 kernel.
- **Cost model.** At 2.86 ms, T=8192 and K=2048, each CU handles 32 rows, about 89 us per row, about 2.8 us per
  64-key tile. The tile's MFMA work (128 x 64 x 1088 x 2 flop) is about 0.9 us at the fp8 peak, so the MFMA is only
  about 1/3 busy. The gathered-row rate is 9.7 GB / 2.86 ms, about 3.4 TB/s, with one 4-wave workgroup per CU. The
  kernel is limited by gather latency and bandwidth, not FLOPs. Padding 96 to 128 rows therefore costs little time.
  A 96-row or unpadded variant of this design would not be faster; only better KV reuse or more bytes in flight would
  be.
- **Knobs in the path** (from `atom/utils/envs.py` and aiter):

  | knob | default | effect |
  |---|---|---|
  | `AITER_MLA_USE_OPUS` | off on prefill (on for decode) | asm -> Opus 32mx4 |
  | `AITER_ENABLE_EXPERIMENTAL` | off | HK only at 128 heads; also changes MHA and JIT routing globally |
  | `AITER_MLA_OPUS_TRACE` | off | logs the Opus entry used |
  | `ATOM_MLA_PAGE_SIZE` | 1 | 64 selects the segmented layout, which changes the KV layout for P/D. Do not use |
  | `ATOM_MLA_KV_SHUFFLED` | off | needs block size 64 and Triton MLA. Do not use |

  The endpoints' `ATOM_OPUS_MLA` / `OPUS_MLA_*` (`atom_opus_mla.py`) only hooks `_forward_decode`'s `select()`, so it
  never affects prefill. There is no ATOM env knob for the sparse prefill plan.

## 2. Upstream (Q2)

| item | status | what | fit for K3.1 PP prefill |
|---|---|---|---|
| aiter `sparse_mla_fwd` (Gluon, `aiter/ops/triton/attention/sparse_mla.py`), fp8_scalar + `dot_precision="fp8"` ([#7429](https://github.com/ROCm/aiter/pull/7429), [#5797](https://github.com/ROCm/aiter/pull/5797)) | merged, **in the image** | CSR sparse MLA, 8-128 heads, no persistent plan. vLLM uses it for DSA prefill and decode behind `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1` (default off). | Drop-in: same q, the `[slots,1,1,576]` fp8 view, `sparse_kv_indptr/indices` and the scales. #7429 reports GLM-5.2 (same 512+64 geometry, top-k 2048) at H64, T=16384: **3185 us**. That is about the same token-head rate as our asm (1.05 M token-heads in 2.86 ms). 96 heads run as three 32-head programs, so each row is gathered 3x. Expect parity to about 20% slower, but it removes the 1.4 ms plan. About 60 LOC in `_forward_prefill_mla`. |
| aiter [#9239](https://github.com/ROCm/aiter/pull/9239) | open | masked (-1) keys on the Gluon fp8 fast path, 1.2-2.7x for masked lists | Only matters if we use Gluon and pass `has_invalid`. Our rows are full. |
| aiter HK m16x8 ([#3072](https://github.com/ROCm/aiter/pull/3072)) | merged, in the image | HipKittens 128-row fp8 MLA; 5-17% faster than asm at ctx >= 1200 and batch >= 16 (decode) | Needs q padded to 128 heads (ATOM code) and `AITER_ENABLE_EXPERIMENTAL=1` (global side effects). Microbench first. |
| aiter Opus 32mx4 (`csrc/kernels/mla/opus/gfx950/mla_decode_a8w8_32mx4_64nx1.hpp`) | merged, in the image, used by our decode | HIP port of the asm kernel, documented as near the scattered-row DRAM ceiling | Env only (`AITER_MLA_USE_OPUS=1`). Expected within about 5% of asm. |
| aiter [#8760](https://github.com/ROCm/aiter/pull/8760) | open | K3.1: MLA metadata v1.2 whole-wave cap (`AITER_MLA_XCD_WAVE_CAP`), dcp_lse_combine gate | Decode and drafter plans. Our prefill plan already fits in one deal. Not a prefill lever. |
| aiter [#9317](https://github.com/ROCm/aiter/pull/9317) | open | LDS bank conflicts in `csrc/kernels/mla/fp8/` | That is the HIP `sparse_mla_fp8_fwd` (H64, D512, rope-free, [#6037](https://github.com/ROCm/aiter/pull/6037)). **Not usable**: K3.1 is 576-wide with separate rope. |
| aiter `mla_sparse_prefill*` Opus/asm ([#6675](https://github.com/ROCm/aiter/pull/6675), [#6831](https://github.com/ROCm/aiter/pull/6831), [#9205](https://github.com/ROCm/aiter/pull/9205), [#9257](https://github.com/ROCm/aiter/pull/9257)) | merged / open | DSv4/v4.1 sparse prefill | **Not usable**: D=512 with E8M0 scales. |
| ATOM [#4061](https://github.com/ROCm/ATOM/pull/4061) | open (whx-sjtu) | K3.1 DCP sparse prefill: `plan_whole_rows` writes aiter's whole-row plan on the device (2690 -> 29 us per 16K step), plus a one-tile owned-slot filter and a q-tail write | Gated on DCP and `fold_factor == 1`, and its rows-per-CU helper assumes rows <= kv_granularity. Port to dcp=1 by charging `ceil(len/16) + 16` blocks per row. Bit-identical plan. |
| ATOM [#4323](https://github.com/ROCm/ATOM/pull/4323) | open | pinned numpy uploads; skips dense cached-prefix metadata on sparse-only steps (about 170 ms/step at 128K under DCP8) | Host side. Check whether our PP prefill builds the dense cached-prefix metadata; the profile shows 8-byte H2D stalls on pp4/pp6. |
| vLLM ROCm `rocm_aiter_mla_sparse.py` / SGLang `dsa_backend.py` | main | vLLM: `mla_decode_fwd` (heads padded to 16/32/64/128) or aiter Gluon `sparse_mla_fwd`. SGLang on HIP: aiter `mla_decode_fwd` or tilelang. | Neither has anything faster than what we run. |

## 3. Changes without code (Q3)

1. Prefill env `AITER_MLA_USE_OPUS=1`. The kernel is already validated in the decode image, and the route covers 96
   heads at q_len 1. Expect about ±5%.
2. Find and remove the GPU 2/3 slowdown on the prefill node (section 4, item 1). Possible causes: device placement,
   KV-pool allocation (`ATOM_KV_HIP_GEM_POOL=1` dma-buf pool fragmentation leading to TLB misses on random gathers),
   or a GPU problem.
3. Do not use `AITER_ENABLE_EXPERIMENTAL=1`. At 96 heads it does not change the MLA kernel, and it changes MHA and
   JIT routing globally.
4. `max-num-batched-tokens` does not change the per-token kernel cost. A larger chunk only amortizes the 1.4 ms plan
   (16384 tokens would save about 0.7 ms per 8K tokens per stage).

## 4. Ranked options

Re-ranked after section 0. Opus is now first. Gluon and HK are dropped because they measured 1.3-1.9x slower. The
pp2/pp3 anomaly is node- or allocation-specific (it is not GPU 2/3 on 078).

| # | option | effort | measured / expected gain | risk |
|---|---|---|---|---|
| 1' | **`AITER_MLA_USE_OPUS=1` on prefill** | env | **kernel -24% measured** (about -0.65 ms/layer, about 1% e2e on pp4) | low (decode already runs it); GSM8K gate |
| 2' | **Whole-row device plan + XCD-major deal** | about 120 LOC | -1.4 ms/step plan + **-5% kernel (Opus) measured** | low |
| 3' | pp2/pp3 anomaly on node 165 | 0 code | up to about 7 ms/step on 2 stages if it is real in serving | none |

Original ranking:

| # | option | effort | expected gain | risk |
|---|---|---|---|---|
| 1 | **pp2/pp3 MLA 1.85x anomaly**: reproduce the asm call per GPU (`bench --all-gpus`) on the prefill node and on a clean node; if it follows the GPU, swap or quarantine; if it follows the allocation, compare the KV pool from `ATOM_KV_HIP_GEM_POOL` with plain torch | 0 code, about 1 h | 2.4 ms x 3 layers = **about 7 ms/step on pp2 and pp3** (about 3% of a balanced 214 ms step) | none |
| 2 | **Whole-row device plan for dcp=1** (port ATOM #4061 `plan_whole_rows`, generalised to 2048-key rows) | about 100 LOC + CPU test, 0.5 day | -1.4 ms/step on every stage, **about 0.5%**; bit-identical | low |
| 3 | **XCD-major row deal** on top of #2: the 32 CUs of an XCD process 32 consecutive tokens at a time, so their shared top-k keys hit in L2 (today WG g walks rows 32g..32g+31 and lands on XCD g % 8, so the rows running together on one XCD are 256 tokens apart) | +20 LOC on #2 | speculative 0-30% kernel (**0-1.5%** e2e); measured by `asm_xcd` in the microbench | low (same work items, permuted) |
| 4 | `AITER_MLA_USE_OPUS=1` on prefill | env | 0-5% kernel (≤0.3% e2e) | low |
| 5 | Gluon `sparse_mla_fwd` drop-in (vLLM path), which also drops the plan | about 60 LOC | -20% to +10% kernel, plus 1.4 ms/step | medium (Triton-version dependent; new numerics path) |
| 6 | HK m16x8 with q padded to 128 | about 40 LOC + global experimental flag | 0-15% kernel | medium-high |
| 7 | aiter-side prefill-shaped sparse MLA: several tokens per workgroup over the union of their top-k with a per-token mask, or more KV bytes in flight (2 workgroups per CU) | weeks, aiter | 1.3-2x kernel, **1-2.5%** e2e | high |

## 5. First experiment (one node, under 1 h, no server)

`scratch/mla_prefill_opts/bench_k31_sparse_prefill.py` runs the exact ATOM call (q `[8192,96,576]` fp8, a 4M-slot fp8
pool, 2048 block-scattered slots per token, aiter's plan with ATOM's arguments, cache flushed before each launch).
It checks max|err| against an fp32 reference. Inside the prefill image:

```bash
cd /shared_nfs/rbrugaro/infx_k31_atom/scratch/mla_prefill_opts
export HIP_VISIBLE_DEVICES=0
for v in asm opus asm_xcd gluon gluon128 asm128 hk; do python bench_k31_sparse_prefill.py --variant $v; done   # about 10 min incl. JIT
python bench_k31_sparse_prefill.py --variant asm --pattern random                                             # worst-case reuse
unset HIP_VISIBLE_DEVICES; python bench_k31_sparse_prefill.py --all-gpus                                       # anomaly, about 5 min
```

How to read the results:

- `asm` should land near the profiled 2.86 ms, with the plan at about 1.4 ms. If it does not, fix the synthetic
  index pattern first: dump one layer's `sparse_kv_indices` from a live prefill and use `--pattern file`.
- `asm_xcd` more than 5% below `asm` justifies options #2 and #3 together.
- `opus` at or below `asm` justifies the prefill env switch (#4), followed by a GSM8K gate.
- `gluon` below `asm` minus the 1.4 ms plan / 3 layers (about 0.45 ms) makes option #5 worthwhile.
- `--all-gpus` showing GPUs 2 and 3 at about 5.3 ms means a hardware or device issue: check the node and the GPU
  mapping. If every GPU shows about 2.9 ms, the cause is the serving allocation: rerun with the KV pool not on
  `ATOM_KV_HIP_GEM_POOL`, or profile pp2 with `rocprofv3 --pmc TCP_UTCL1_TRANSLATION_MISS ...`.

Caveat: the synthetic "overlap" pattern (256 most recent tokens + 1280 from a shared heavy set + 512 uniform) is a
guess. Real DSA top-k overlap decides how much #3 and #7 can gain.

Note: the login node's root filesystem (/tmp) was at 100% during this work.

## 6. Implemented: device whole-row plan + XCD order (`ATOM_MLA_PREFILL_DEVICE_PLAN`, 2026-12-08 evening)

- **Branch:** `infx/k31-dspark-ep-prefill-mla` in the worktree `scratch/ep-main-pp-mla`. It is stacked on
  `infx/k31-dspark-ep-prefill-dsa` at a8cb93326, as one commit **66705fca1**.
- **Overlay:** `src/overlay-k31-prefill-dspark-dsa-mla` (14 files over e0511571f, including the DSA commits).
- **Flag:** `ATOM_MLA_PREFILL_DEVICE_PLAN`, registered in `atom/utils/envs.py`, default 0 (aiter plans).
  - 1 = rows dealt XCD-major.
  - 2 = consecutive runs per workgroup.
  - It only acts on a sparse layer with dcp=1. DCP keeps aiter's plan, or ATOM#4061's planner.
- **Code:**
  - `WholeRowPlanner` in `atom/model_ops/sparse_mla_work_plan.py`. The host builds a work_indptr of W+1 entries,
    cached per row count and uploaded from pinned memory. One Triton kernel then writes one unsplit MlaWorkInfo per
    row from `sparse_kv_indptr`; it fills reduce_indptr with zeros and sets the two pointers in work_meta_data.
  - The hook is at the top of `AiterMLAMetadataBuilder._sparse_prefill_work_plan`, through
    `device_whole_row_planner(builder)`.
- **Tests:**
  - `tests/test_mla_prefill_device_plan.py`, 33 tests: the deal is a permutation and XCD-major; the per-workgroup
    counts are right; the device items match a Python reference; the builder gate works.
  - The same file runs a kernel A/B through asm and Opus at 1000 and 8192 rows (with a 1-400 key ramp), comparing
    the device plan with aiter's.
  - `tests/test_sparse_mla_plan_dispatch.py` needed a one-line stub. Together with `test_mla_prefill_wiring` and
    `test_mla_prefill_metadata`, 84 tests pass.
  - Everything ran in the prefill image on 078 GPU 0.
- **Numerics: not bit-identical, but within the reduction tolerance.** aiter's plan does split some rows: 8434 items
  for 8192 rows, and 1163 for 1000 rows. The device plan never splits, so every row is a single softmax pass.
  - Device plan vs aiter plan: max|diff| 2.5e-3 at 8192 rows and 7.9-8.3e-3 at 1000 rows (bf16 outputs of size about
    1).
  - Against an fp32 reference the error is unchanged (1.76e-3 under both plans at T=8192).
- **Timing** (078 GPU 0, synthetic overlapping top-k, L2 flushed, medians of 30 runs, µs):

| T | asm + aiter plan | opus + aiter plan | **opus + device plan, XCD** | opus + device plan, consecutive | asm + device plan, XCD | aiter plan | **device plan** |
|---|---|---|---|---|---|---|---|
| 8192 | 2681 | 2105 | **1937** (-8.0% vs opus) | 1981 | 2630 | 1376 | **17.0** |
| 16384 | 5369 | 4256 | **3901** (-8.3%) | 3862 | 5199 | 2707 | **17.2** |
| 8192, 5.2 GB pool | - | 2131 | **1957** (-8.2%) | - | - | 1379 | 16.9 |

- **Per step and stage at 8192 tokens:**
  - Today: asm 2681 µs/layer plus a 1376 µs plan.
  - With `AITER_MLA_USE_OPUS=1` plus `ATOM_MLA_PREFILL_DEVICE_PLAN=1`: Opus 1937 µs/layer plus a 17 µs plan.
  - On pp4 (4 MLA layers) that goes from 12.1 ms to 7.8 ms per step, **-4.3 ms per step**. That is about 1.7% of
    the 251 ms bottleneck stage. The other stages save about 3.6 ms each.
- **Where the gain comes from:** most of the -8% against Opus with aiter's plan is from not splitting rows (no
  partial or reduce traffic, and less load imbalance), not from the XCD order. The two orders differ by about ±2%:
  XCD-major is 2% better at 8K and 1% worse at 16K. Mode 1 is the default when the flag is on.
- **Next:** a serving A/B with the overlay and `AITER_MLA_USE_OPUS=1 ATOM_MLA_PREFILL_DEVICE_PLAN=1` on the prefill,
  gated by GSM8K.
- **Upstream notes:**
  - ATOM main has the same `_sparse_prefill_work_plan` and `sparse_mla_work_plan.py`, so the rebase is mechanical.
  - The commit does not use the DSA commits it is stacked on.
  - It overlaps ATOM#4061 (open), which adds `plan_whole_rows` to the same file for DCP. Either land this after
    #4061 and share its MlaWorkInfo writer, or offer it to #4061 as the dcp=1 extension (rows of any length, dealt
    order).
