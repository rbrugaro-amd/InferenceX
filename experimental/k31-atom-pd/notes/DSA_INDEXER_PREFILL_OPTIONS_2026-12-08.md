# Kimi-K3.1 prefill: options to cut the DSA-indexer cost on MI355X (2026-12-08)

Scope: the ATOM P/D prefill (one node, PP8 x TP1, `--index-cache-dtype fp8`, 8192-token chunks, eager). Inputs:
`notes/PROFILE_K31_PD_C64_2026-12-08.md`, the ATOM tree `scratch/ep-main-pp` (ATOM e0511571f + endpoints + overlay),
the image's aiter 0f8e5c18d (read from `/shared_nfs/rbrugaro/n7_dev/aiter-ref`, read-only), and the upstream PRs
linked below. This is desk research only: no GPU runs.

## TL;DR

The indexer runs two kernels, about 2.56 ms per band and about 9 bands per layer at about 485K context:
- Gluon `fp8_mqa_logits` (1.95 ms per band).
- FlyDSL packed one-block radix top-k (0.61 ms per band).

The aiter in our image already ships a faster kernel for exactly our shape: the HIP gfx950 prefill logits kernel
(aiter #7183/#8507, 32 heads x 128). It also ships a faster top-k for wide rows (`top_k_per_row_prefill_sampled`). Our
ATOM path cannot use either, because it writes logits in a *packed* layout (`out_offsets`) that only the Gluon kernel
and the packed decode top-k accept.

- The best first move is an ATOM-only change of about 150 lines, with no aiter port. Score each request's rows into a
  dense `[band_rows, n_keys]` view of the same 1.5 GiB plane, using the HIP logits kernel and the sampled top-k.
- Expected gain: indexer -25 to -45%. That is about 10-13% prefill throughput in long-context (about 500K) windows and
  about 4-6% at the run-average 149K context.
- No config knob gives a meaningful gain on its own (section 3).

**Measured on node 235 (section 6): GO for option 1.** HIP logits + sampled top-k runs a band in **0.66-0.71x** of
today's time at every context from 131K to 1M, with top-k recall 1.0000. That is an indexer cut of about 29-34%.

## 1. What runs today (Q1)

**Call path (FP8 index cache, `index_kpool == 1`, DCP=1, PCP=1):**

1. `atom/models/kimi_k3/model.py` builds `Indexer` (from `atom/models/deepseek_v2.py`) on the 24 DSA layers.
   - The K3.1 indexer is NoPE (`rope_dim == 0`), so `use_nope_cache_fusion` is set.
   - `stable_topk = tp > 1`, which is False at TP1. That matches the `s0` in the kernel name.
2. `atom/model_ops/indexer/indexer_forward.py::sparse_attn_indexer` takes these steps:
   - It writes keys with `indexer_nope_quant_and_cache`, an FP8-only writer.
   - It then calls `score_topk(...)` with `request_local=False`.
3. The metadata builder is `KimiAiterMLAGDNMetadataBuilder`, which runs `aiter_mla.py` from the overlay, unchanged.
   - `_concat_prefill_scored()` is True for FP8.
   - `_stage_prefill_index_rows` -> `_plan_concat_passes` -> `indexer/workspace.py::concat_passes` builds the passes and
     bands.
   - `_finish_prefill_index_rows` -> `rows.py::packed_concat_rows` publishes the rows.
4. `atom/model_ops/indexer/score.py::_score_concat_passes` runs once per pass:
   - Gather keys: `cp_gather_indexer_k_quant_cache(preshuffle=True)` into the key workspace. This costs about 79 MB per
     layer at 600K and is not a bottleneck.
   - For each band:
     - `aiter.ops.triton.attention.fp8_mqa_logits(..., clean_logits=False, out=<flat plane>, out_offsets=<packed>)`
       runs the gfx950 Gluon kernel. Our image launches it as `BLOCK_M=2` (`NUM_CHAINS_2` in the name), `BLOCK_KV=64`,
       `NUM_WARPS=2` and `waves_per_eu=2`, with KV splits from `_gfx950_kv_splits`.
     - `aiter.ops.topk.top_k_per_row_decode(scores, 1, row_ends, out, n, 0, 1, k=2048, row_starts=offsets,
       plane_width=width)` -> `_top_k_per_row_decode_packed` -> FlyDSL `radix_topk_one_block(..., is_decode=True,
       packed_rows=True)`.

**Why a *decode* top-k runs in prefill:** it is the only aiter top-k that reads packed rows.
- Each row starts at an arbitrary offset in a flat buffer (`row_starts=`). The HIP and prefill top-k kernels address
  rows by `stride0`. `_top_k_per_row_decode_packed` says: "The HIP kernels address rows by stride, so there is no
  fallback to them".
- "Decode" here only means that the kernel reads row bounds as lengths. The kernel itself is the generic one-block
  radix. On gfx950, long rows take a two-pass selection: a 14-bit histogram pass, then a compaction re-read of the row.
  The single-read "sampled bound" variant of this kernel is enabled only for gfx1250 (`_SAMPLED_BOUND_ARCHES`).
- So top-k reads about 2x the 1.75 GB plane per band at about 5.7 TB/s: it is bandwidth-bound.

**Chunking: how many logits calls per layer.**
- The plane is a `LogitsWorkspace` allocated once:
  `capacity = plane_capacity(max_num_batched_tokens, aligned(max_model_len))`.
  - `sparse_indexer_chunk.py::sparse_indexer_row_chunk` caps rows by
    `min(ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB (default 2048), 2 GiB descriptor cap)`, then rounds *down to a multiple
    of 128 rows*.
  - With `max_model_len = 2^20`: max_rows = 511, which rounds to 384. Capacity = 384 x 2^20 fp32 = **1.50 GiB**. The
    prefill server log says "Sparse indexer logits workspace: 1.50 GiB" and "key workspace ... (1056768 keys)".
- `concat_passes` / `band_offsets` packs rows, each 64-aligned to its visible length, into bands of that capacity.
  - Rows per band are about 402.6M / ctx: about 830 rows at 485K and about 600 at 665K.
  - That gives about 8192 / 830 = 9-10 bands per layer. The profile measured 9.0 calls per layer-step.
- Env knobs on this path:
  - `ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB` can only shrink the plane, because the 2 GiB cap already binds.
  - `--max-model-len` sets the plane width and the row rounding.
  - `--max-num-batched-tokens` sets the rows.
  - `ATOM_V4_INDEXER_QSPLIT*` applies to V4 only.
  - `AITER_DISABLE_FLYDSL_TOPK_DECODE=1` would make the packed top-k *raise*. Do not set it.
  - The Gluon wrapper has no env knobs: block sizes, warps and stages are hard-coded per arch and Triton version.

**Cost model (from the profile):**
- Logits per layer = 8192 x ctx x 32 x 128 x 2 FLOP. At 485K that is 3.3e13 FLOP in about 17.5 ms, so about
  1.9-2.0 PF/s, roughly 40% of the FP8 dense peak.
- The logits writes are about 1.75 GB per band; the top-k reads them back about twice.
- The work is linear in context and *independent of the band size*. Bigger query chunks do not reduce the indexer
  work, only per-launch tails (section 3).

## 2. Upstream (Q2)

Status as of 2026-12-08. "In image" means the code is an ancestor of aiter 0f8e5c18d.

| PR | Status | What it does | Gain claimed | Applies to us? |
|---|---|---|---|---|
| [aiter #7183](https://github.com/ROCm/aiter/pull/7183) / #8507 (reland) | **merged, in image** (`aiter/ops/fp8_mqa_logits.py`, `csrc/kernels/fp8_mqa_logits.cu`, JIT `module_fp8_mqa_logits`) | Hand-written HIP gfx950 prefill logits, fixed at 32 heads x 128: <br>- 32 query rows per workgroup share each K tile (Gluon shares a tile between 2). <br>- Scalar epilogue co-issued under the MFMA. <br>- Makespan-model SplitN for causal chunks. | vs Gluon: 1.30x at 8192x8192 causal, clean=false. <br>1.68-1.72x at 4096x32K, 2048x64K and 1024x131K (clean=true). <br>[#6830](https://github.com/ROCm/aiter/pull/6830)'s own table: current Gluon 677 us vs HIP 411 us at 1024x131072 (about 1.65x). | **Yes, no port needed.** <br>- Needs a dense contiguous `out [M, N]` with N = the key rows passed. There is no `out_offsets`, so the ATOM layout must change (option 1). <br>- `q`, `weights`, `kv_scale [N]` and `ks`/`ke` must be contiguous. <br>- Per-row 64-bit output bases, so it is not limited by the 2 GiB descriptor. |
| `top_k_per_row_prefill_sampled` (aiter `topk_sampled`; stable mode is [#7137](https://github.com/ROCm/aiter/pull/7137), not in image, not needed at TP1) | non-stable: **in image** | Samples a threshold, compacts candidates in one read of the row, then runs an exact select. | aiter's own note (`_SAMPLED_MIN_STRIDE0`): on gfx950 at k=2048 it beats the FlyDSL one-block prefill top-k from 131072 columns at every row count 1..4096 on full rows. <br>[ATOM #4324](https://github.com/ROCm/ATOM/pull/4324) measured 0.52-0.84x of the one-block time at >=320 rows and >=64K columns. | **Yes, if logits are dense** (`stride0` rows). <br>- Call it directly: `top_k_per_row_prefill`'s own door sends only <=64 rows there. <br>- Our band rows end at the pitch (causal, full rows), which is the case where it wins. |
| [ATOM #4324](https://github.com/ROCm/ATOM/pull/4324) "DSA indexer: aiter's sampled stable top-k for wide prefill bands" | open draft | Routes non-packed (`offsets is None`) bands with >=320 rows and >=64K columns to `top_k_per_row_prefill_sampled(stable=True)`. | top-k 0.52-0.84x; GSM8K unchanged. | Not as is: <br>- It targets the non-packed `_score_paged` path at TP8 (stable). <br>- Our packed FP8 concat path is untouched. <br>- Same idea as option 1's top-k half. |
| [aiter #8010](https://github.com/ROCm/aiter/pull/8010) "Fuse gfx950 FP8 MQA prefill logits and exact top-k" (`aiter.ops.fp8_mqa_topk`) | open, not GPU-validated on head | Sampled threshold, then the #7183 MFMA pipeline emits only candidates >= tau, then an exact radix select, with an exact fallback. The full `[M, N]` logits never hit HBM. | vs HIP logits + top-k: 1.34-1.42x on long shapes (for example 2048x131K and 16384x262K). <br>SGLang GLM-5.3 indexer: -33 to -45% per layer. | **Not directly: K <= 512 only** (GLM k-pool). <br>- We need k=2048 (candidate segments and a select at 2048 or more). <br>- It is the right long-term kernel; extending it to k=2048 is real kernel work (option 4). |
| [aiter #6830](https://github.com/ROCm/aiter/pull/6830) "eight-row FP8 MQA logits path for gfx950" (Gluon) | open | 8 query rows per workgroup share each KV tile. Used only for dense out, `clean_logits=False`, 32x128, M % 8 == 0 and N >= 4096. | 1.18x median over current Gluon (1.29x at 1024x131072). <br>HIP is still 14-22% faster at >=512 rows. | Dominated by #7183 for our row counts. Packed out falls back to the old kernel. Fallback option only. |
| [aiter #7412](https://github.com/ROCm/aiter/pull/7412) "FlyDSL FP8 MQA logits improvements for gfx950" | open (1 approval) | Occupancy-aware KV split, LDS pipelining, swizzle, a re-tuned `aiter.mqa_logits` table. | 1.70x vs Gluon on GLM-5 shapes (H32 D128); long KV (>=32K) 2.3-3.0x vs main FlyDSL. | Would also need a dense layout. `aiter.mqa_logits` has no `out=` parameter, so the FlyDSL kernel would be called directly. <br>An alternative to HIP, but open and FlyDSL-version-sensitive. |
| [aiter #6185](https://github.com/ROCm/aiter/pull/6185) `aiter.mqa_logits` tuned dispatcher | merged, in image | Dispatches Triton vs FlyDSL per shape from `tuned_mqa_logits.csv`. | - | No gain for us: <br>- The shipped table has no rows; only GLM-5 rows up to 60K KV. <br>- No HIP backend and no `out`/`out_offsets` parameters. <br>- vLLM ROCm calls this wrapper on CDNA4. |
| [aiter #8037](https://github.com/ROCm/aiter/pull/8037) FlyDSL one-workgroup decode top-k: `finite_only` and `compact` modes | open | `compact` keeps only threshold candidates in LDS after pass 1, so it does not re-read the row (rows > 20K columns). Packed rows are supported. | 1.3-1.7x on 20K-131K-column rows. Measured only at 1-64 rows. | Would speed up our *current* packed top-k without a layout change. FlyDSL Python can be overlaid; risk is FlyDSL compatibility, and it is unmeasured at about 800 rows x 500K. Superseded by option 1's sampled top-k. |
| [aiter #5525](https://github.com/ROCm/aiter/pull/5525) FlyDSL paged score + local top-k | draft, high-risk review | Fused paged logits plus a split-local top-k, **decode `next_n=1` only**. | 1.07x geomean | No (decode only). |
| [aiter #7184](https://github.com/ROCm/aiter/pull/7184) HIP paged FP8 MQA logits | open | Paged decode/MTP logits. | about 2x at 128K vs Gluon | Decode side only (our decode `paged_mqa_logits` is about 2.8% of decode). Not the prefill. |
| [aiter #7580](https://github.com/ROCm/aiter/pull/7580) GLM-5 MQA-logits retune (clean=False) | open | Retunes table rows. | -16% on short KV | No: rows at KV >= 4096 are unchanged. |
| ATOM main past e0511571f | 132 commits | No change to `indexer/`, `sparse_indexer_chunk.py` or the FP8 concat path. | - | - |
| vLLM ROCm (`rocm_aiter_mla_sparse.py`, [vLLM #61943](https://github.com/vllm-project/vllm/pull/61943)) | main | CDNA4 uses `aiter.mqa_logits` (Triton/FlyDSL); prefill top-k uses `rocm_aiter_ops.indexer_top_k_prefill`. Dense, chunked by `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`. No fusion. | - | Nothing better than what is listed above. |
| SGLang ROCm | - | Separate logits + top-k; #8010 has an opt-in SGLang integration for GLM k-pool. | - | Same as #8010. |
| moreh-dev/rocm-aiter #16 (fused `fp8_mqa_logits_topk`) | fork | The origin of #8010. | -11.5% TTFT reported at C=1 in SGLang | Same limits as #8010. |

## 3. Knobs we can change without code (Q3)

None of these is worth a run on its own. They are cheap A/B riders on another experiment.

| Knob | Effect | Estimate |
|---|---|---|
| `--max-model-len 1048512` (instead of 2^20 = 1048576) | Max rows become (2^31-1)/(4 x 1048512) = 512, a multiple of 128. The plane grows from 1.50 to 2.00 GiB (still under 2^31 B), so bands drop from about 9.9 to 7.4 per layer at 485K. The logits work is identical; only launch tails and top-k wave quantization change (about 830 rows is 1.6 waves on 512 one-block slots; about 1100 rows is 2.2 waves). Costs 0.5 GiB of KV pool per GPU, and the decode must use a matching max length. | 0 to +3% of indexer time. Could also be slightly negative. |
| `ATOM_SPARSE_INDEXER_LOGITS_BUDGET_MB` | Already capped by the 2 GiB descriptor rule; it can only add bands. | 0 or worse. |
| `--max-num-batched-tokens` | Indexer work per prompt token is fixed (per row times context). | 0 |
| Top-k kernel choice via env (`AITER_DISABLE_FLYDSL_TOPK_*`, `AITER_DISABLE_TOPK_SAMPLED`) | The packed path has exactly one legal kernel. Disabling FlyDSL decode top-k raises. | n/a |
| Gluon block sizes / `num_stages` | Hard-coded in `aiter/ops/triton/attention/fp8_mqa_logits.py` (`BLOCK_M <= 2`, `BLOCK_KV 64`, 2 warps, `waves_per_eu` 2 on Triton >= 3.8). Changing them needs an aiter overlay, and the kernel tops out at BLOCK_M=2. | n/a |

## 4. Ranked options

The gains are for the indexer itself. The step-level effect is estimated for pp4 (4 MLA layers), the bottleneck stage:
- Long window (about 485K): 86 ms of indexer in a 257 ms step.
- Run average (149K): about 26 ms of indexer in about 190 ms.

| # | Option | Effort | Expected gain | Risk |
|---|---|---|---|---|
| **1** | **Dense per-request bands + HIP `fp8_mqa_logits` (#7183, in image) + `top_k_per_row_prefill_sampled` (in image)**, behind an ATOM env flag; ATOM-only change | About 1 day: about 150 LOC in `indexer/workspace.py` and `indexer/score.py`, plus a JIT warm-up of 2 aiter modules | Logits 1.3-1.65x; top-k 1.2-1.9x. **Indexer -25 to -45%.** Long window: pp4 -22 to -38 ms per step (**+9-17% prefill throughput**). Average context: **+4-6%**. | Low-medium. <br>- Different kernels give bitwise-different logits, so near-tie top-k swaps; check with GSM8K and AL. <br>- JIT build at first use. <br>- Must fall back to today's path under DCP or PCP, or for short rows (<16K keys). |
| 2 | Same layout, Gluon dense with the 8-row path (#6830) or FlyDSL (#7412) as the logits kernel | Overlay of an open PR, plus option 1's ATOM change | Logits 1.2-1.7x | Medium: open PRs, Triton/FlyDSL version coupling. Only worth it if the HIP kernel fails the microbench. |
| 3 | Keep the packed layout; overlay #8037 `compact` top-k | Small, if the FlyDSL version matches | Top-k only (7.4% of GPU time), 1.3-1.7x. Indexer -6 to -10%. | Medium: open PR, unmeasured at our row counts. Becomes moot if option 1 lands. |
| 4 | Fused logits + exact top-k: extend #8010 (`fp8_mqa_topk`) from K <= 512 to K = 2048 | 1-3 weeks of HIP kernel work (candidate segment sizing, a 2048 select, fallback) | On top of option 1: about 1.35x more on the indexer. No fp32 plane in HBM, so the 1.5 GiB workspace could also shrink. | High: kernel development, and validation of exact top-k at k=2048 and long context. |
| 5 | FP4 (MXFP4) index cache for K3.1 (the V4 FP4 path: `flydsl_pa_mqa_logits_fp4` / OPUS `mqa_logits_mxfp4`) | Large: <br>- The NoPE index writer is FP8-only. <br>- P/D KV-transfer region maps do not describe the FP4 scale pool (`config.py` keeps FP8 under kv_transfer). <br>- Needs a model-quality study. | Logits up to about 2x (MXFP4 MFMA rate, half the K bytes) | High: accuracy (top-2048 of up to 1M from 4-bit scores) and the P/D plumbing. |
| 6 | `--max-model-len 1048512` (bigger plane) | Config only | 0-3% of indexer | Low. Moves 0.5 GiB from KV to workspace. |

Related, but not an indexer change: the PP partition puts 4 of the 24 MLA layers on pp4. Each long-context MLA layer
costs about 5-6 KDA layers, so an indexer-aware partition also helps, and option 1 shrinks that imbalance.

## 5. First experiment: microbenchmark, one node, under 1 hour

Script: `scratch/dsa_indexer_bench/bench_indexer_band.py`. It has passed a syntax check only; it has never run.

It times one band the way ATOM runs it today (`base`: Gluon packed logits plus the packed one-block top-k) against:
- `hipP`: HIP dense logits plus the same packed top-k.
- `hipS`: HIP dense logits plus the sampled top-k.
- `gluS`: Gluon dense logits plus the sampled top-k.

The shapes are ATOM's: rows per band = what the 1.5 GiB plane holds at N keys, with a causal window. For each case it
reports:
- Per-band logits and top-k time.
- Per-layer time (x ceil(8192/M)).
- Speedup vs base.
- Top-k recall vs base.
- HIP vs Gluon logits relative difference.

```bash
# on one MI355X node, in the serving image (k3pd-atom-radixark:main-ar, aiter 0f8e5c18d)
docker run --rm --device /dev/kfd --device /dev/dri --group-add video --ipc host \
  -v /shared_nfs/rbrugaro/infx_k31_atom/scratch/dsa_indexer_bench:/bench:ro \
  -e HIP_VISIBLE_DEVICES=0 k3pd-atom-radixark:main-ar \
  python3 /bench/bench_indexer_band.py --n 131072 262144 485000 655360 1000000
# first call JIT-builds module_fp8_mqa_logits and module_top_k_per_row_sampled (a few minutes)
# optional cross-check of the HIP kernel itself, if op_tests ship in the image:
#   python3 op_tests/test_fp8_mqa_logits.py -s 832,485000 600,655360 --num-heads 32 --head-dim 128 --clean-logits 0 -w causal
```

Decision rule:
- If `hipS` gives a band time <= 0.75x base at N >= 262144 with recall >= 0.995, implement option 1 in ATOM.
- If HIP fails or loses, try `gluS`, and option 2 with #6830 or #7412.
- Then run an end-to-end A/B: the same C=64 profile config, pp4 step period, the gsm8k gate and AL.

### Option 1 integration sketch (ATOM, untested)

1. In `indexer/workspace.py::concat_passes`, also record each pass's requests on the host as `(row_lo, row_hi, key_lo,
   key_hi)`, key bounds relative to `key_base`. The function already receives `row_cu` and `key_cu`.
2. In `indexer/score.py`, add a branch in `_score_concat_passes`, taken when all of these hold:
   - `p.world == 1` (no DCP).
   - No PCP.
   - The HIP kernel is supported (`aiter.ops.fp8_mqa_logits.is_supported(32, 128)`).
   - `not stable`.
   - The request's keys are at least about 16K.
   - The flag `ATOM_DSA_PREFILL_DENSE_HIP=1` is set.

   ```python
   k_fp8, k_scale = _gather_pass_keys(cache, rows.concat, p)
   flat = rows.workspace.packed_logits(); cap = flat.numel()
   for r0, r1, c0, c1 in p.requests:
       n = c1 - c0
       kv, ksc = k_fp8[c0:c1], k_scale.view(-1)[c0:c1]
       band = max(32, cap // n // 32 * 32)
       for a in range(r0, r1, band):
           b = min(a + band, r1)
           plane = flat[: (b - a) * n].view(b - a, n)
           ends = rows.row_ends[a:b]                    # request-local visible keys
           starts = zeros_i32[: b - a]
           hip_fp8_mqa_logits(query[a:b], kv, ksc, weights[a:b], starts, ends,
                              clean_logits=False, out=plane)
           if n >= 131072:
               top_k_per_row_prefill_sampled(plane, starts, ends, out[a:b], None, b - a, n, 1, k=topk)
           else:
               top_k_per_row_prefill(plane, starts, ends, out[a:b], None, b - a, n, 1, k=topk)
   ```

   The ids come out request-local, as today's packed path produces them. The `request_local=False` fix-up in
   `score_topk` (`+ row_starts`) then applies unchanged.
3. Warm the two JIT modules at startup, or mount prebuilt `.so` files the way `src/aiter-fix` overlays aiter, so the
   first long prefill does not stall 8 ranks on hipcc.

## Sources

- [aiter #7183](https://github.com/ROCm/aiter/pull/7183), [aiter #8010](https://github.com/ROCm/aiter/pull/8010), [aiter #6830](https://github.com/ROCm/aiter/pull/6830), [aiter #7412](https://github.com/ROCm/aiter/pull/7412), [aiter #8037](https://github.com/ROCm/aiter/pull/8037), [aiter #5525](https://github.com/ROCm/aiter/pull/5525), [aiter #7184](https://github.com/ROCm/aiter/pull/7184), [aiter #7580](https://github.com/ROCm/aiter/pull/7580), [aiter #6185](https://github.com/ROCm/aiter/pull/6185), [aiter #7137](https://github.com/ROCm/aiter/pull/7137)
- [ATOM #4324](https://github.com/ROCm/ATOM/pull/4324)
- [vLLM rocm_aiter_mla_sparse.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py), [vLLM #61943](https://github.com/vllm-project/vllm/pull/61943)
- [moreh-dev/rocm-aiter #16](https://github.com/moreh-dev/rocm-aiter/pull/16)
- Code read: `ep-main-pp/atom/model_ops/indexer/{score,indexer_forward,rows,workspace}.py`, `atom/model_ops/sparse_indexer_chunk.py`, `atom/model_ops/attentions/aiter_mla.py`; aiter 0f8e5c18d `aiter/ops/triton/attention/fp8_mqa_logits.py`, `aiter/ops/fp8_mqa_logits.py`, `csrc/kernels/fp8_mqa_logits.cu`, `aiter/ops/topk.py`, `aiter/ops/topk_decode_gate.py`, `aiter/ops/flydsl/kernels/topk/radix_topk_one_block.py`, `aiter/mqa_logits.py`.

## 6. Measured: microbenchmark on node 235 (2026-12-08)

**Setup**
- Node: crsuse2-m2m-v3-235, GPU 0, idle.
- Image: the prefill image `infx-k31-atom-prefill:main-pp` (aiter at `/app/aiter-test`, 0f8e5c18d + patches).
- Job: runner `x0` job `dsa-bench`. Log: `runner/logs/x0-dsa-bench.log`. Raw tables:
  `scratch/dsa_indexer_bench/out/n*.txt`.
- JIT: `module_fp8_mqa_logits` and `module_top_k_per_row_sampled` are **prebuilt in the image**, so there is no JIT
  stall.
- Inputs: random fp8 Q and K, causal band shapes as ATOM cuts them (M = rows the 1.5 GiB plane holds), 10 timed
  iterations, median.
- Recall: |top-k ∩ base top-k| / 2048, checked on 64 rows spread over each band.

**Columns**
- `layer` = band time x ceil(8192/M). It assumes full bands, so it slightly overstates.

**Variants**
- `base`: today's path, Gluon packed logits + FlyDSL packed one-block top-k.
- `hipP`: HIP dense logits + the same packed one-block top-k.
- `hipS`: HIP dense logits + `top_k_per_row_prefill_sampled`.
- `gluS`: Gluon dense logits + sampled top-k.

| N keys | M rows/band | variant | logits ms | top-k ms | band ms | x vs base | layer ms (8192 rows) | recall |
|---|---|---|---|---|---|---|---|---|
| 131072 | 3072 | base | 2.044 | 0.642 | 2.686 | 1.00 | 8.06 | - |
| | | hipP | 1.382 | 0.621 | 2.003 | 1.34 | 6.01 | 1.0000 |
| | | **hipS** | 1.420 | 0.351 | **1.771** | **1.52** | 5.31 | 1.0000 |
| | | gluS | 2.032 | 0.355 | 2.388 | 1.12 | 7.16 | 1.0000 |
| 262144 | 1536 | base | 2.030 | 0.587 | 2.618 | 1.00 | 15.71 | - |
| | | hipP | 1.402 | 0.555 | 1.958 | 1.34 | 11.75 | 1.0000 |
| | | **hipS** | 1.422 | 0.329 | **1.751** | **1.49** | 10.51 | 1.0000 |
| | | gluS | 2.039 | 0.334 | 2.373 | 1.10 | 14.24 | 1.0000 |
| 485000 | 830 | base | 2.091 | 0.649 | 2.740 | 1.00 | 27.40 | - |
| | | hipP | 1.527 | 0.623 | 2.150 | 1.27 | 21.50 | 1.0000 |
| | | **hipS** | 1.565 | 0.324 | **1.889** | **1.45** | 18.89 | 1.0000 |
| | | gluS | 2.065 | 0.323 | 2.388 | 1.15 | 23.88 | 1.0000 |
| 655360 | 614 | base | 2.066 | 0.658 | 2.724 | 1.00 | 38.14 | - |
| | | hipP | 1.496 | 0.630 | 2.126 | 1.28 | 29.77 | 1.0000 |
| | | **hipS** | 1.537 | 0.314 | **1.851** | **1.47** | 25.92 | 1.0000 |
| | | gluS | 2.047 | 0.317 | 2.364 | 1.15 | 33.10 | 1.0000 |
| 1000000 | 402 | base | 2.088 | 0.654 | 2.741 | 1.00 | 57.57 | - |
| | | hipP | 1.605 | 0.617 | 2.222 | 1.23 | 46.65 | 1.0000 |
| | | **hipS** | 1.637 | 0.313 | **1.950** | **1.41** | 40.94 | 1.0000 |
| | | gluS | 2.050 | 0.311 | 2.361 | 1.16 | 49.58 | 1.0000 |

**How base compares with production.** Base reproduces the profile: logits 2.03-2.09 ms vs a 1.93 ms profile median,
and top-k 0.59-0.66 ms vs 0.61 ms.

**HIP vs Gluon logits.** They agree to a max relative difference of about 1.5e-7, effectively bitwise.

**Where the gain comes from**
- HIP logits: 1.30-1.48x.
- Sampled top-k: 1.8-2.1x, about half the time, because it reads each row once instead of twice.
- The packed one-block top-k gains nothing from the dense layout (`hipP`).
- The sampled top-k alone on Gluon (`gluS`) gives 1.10-1.16x.

**Decision rule.** `hipS` band time is ≤ 0.75x base at N ≥ 262K (0.67-0.71x) with recall ≥ 0.995 (1.0000), so the
answer is **GO for option 1**.

**Expected effect on pp4**
- Indexer -29 to -34%.
- Long window (about 485K): 86 ms becomes about 59 ms per step, a step of about 257 → 230 ms (**about +11% prefill
  throughput**).
- Run average (149K): about 26 ms becomes about 17 ms, a step of about 190 → 181 ms (**about +5%**).

**Caveats**
- Random data. The sampled top-k's speed depends on the score distribution (aiter fitted its doors on randn), so confirm
  on real K3.1 traffic in the end-to-end A/B.
- Real bands are partial at a request's end; layer times here assume full bands.
- Next step: implement the section-5 sketch behind `ATOM_DSA_PREFILL_DENSE_HIP=1`, then A/B the C=64 config on the
  pp4 step period, the gsm8k gate and acceptance length.

## 7. Option 1 implemented and validated on node 235 (2026-12-08)

**Code**
- Branch `infx/k31-dspark-ep-prefill-dsa`, worktree `scratch/ep-main-pp-dsa`, off `infx/k31-dspark-ep-prefill`
  23e424bc5. Commits:
  - 1adc57412: the feature.
  - a8cb93326: a fix to the pass planner, plus the debug recall check.
- Files changed:
  - `atom/model_ops/indexer/workspace.py`: `ConcatPass.requests`, `concat_passes(dense=)`, `dense_band_rows`.
  - `atom/model_ops/indexer/score.py`: `_score_concat_passes_dense`, `dense_hip_supported`, `_check_dense_selection`.
  - `atom/model_ops/attentions/aiter_mla.py`: `_dense_prefill_scored`.
  - `atom/utils/envs.py`.
  - Tests in `tests/model_ops/test_indexer_{workspace,packed_concat}.py`.

**Behavior with the flag on:**
- The builder plans "dense" passes only when all of these hold:
  - No DCP.
  - No PCP split.
  - The HIP kernel serves the indexer shape (32 heads x 128, gfx950).
- The score side takes the dense path only for a non-stable top-k (TP1). Anything else uses the unchanged packed path,
  which is always planned.
- Requests with fewer keys than `ATOM_DSA_PREFILL_DENSE_HIP_MIN_KEYS` (default 16384) use the Triton logits into the
  dense view.
- Rows narrower than `ATOM_DSA_PREFILL_SAMPLED_MIN_KEYS` (default 131072) use `top_k_per_row_prefill` instead of the
  sampled top-k.
- With the flag off, the plan carries no requests and the code path is unchanged. A test covers this.

**Overlay:** `src/overlay-k31-prefill-dspark-dsa`, made with `make_overlay.sh` from a8cb93326 over e0511571f. It holds
the same 10 files as `overlay-k31-prefill-dspark` plus `indexer/score.py`, `indexer/workspace.py` and `utils/envs.py`.
`aiter_mla.py` carries the new method.

**Enable**
- Put `PREFILL_OVERLAY=/shared_nfs/rbrugaro/infx_k31_atom/src/overlay-k31-prefill-dspark-dsa` in the run dir's
  `PREFILL_OVERLAY` file.
- Set `ATOM_DSA_PREFILL_DENSE_HIP=1` in the prefill env.
- Optional debug: `ATOM_DSA_PREFILL_DENSE_HIP_CHECK=1` rescores each dense step on the packed path and logs recall. It
  is slow; use it for validation only.

**Unit tests (prefill image, GPU 0):** 593 passed, 2 skipped. The 2 skips are the torchrun-only DCP tests, also skipped
on the base tree. The tests cover:
- CPU: pass planning and band arithmetic.
- GPU: the dense path against dense scoring of every key, for HIP or Triton logits × sampled or per-row top-k ×
  request-local or global ids × ubatch prefix; stable falling back to packed; flag off planning packed; the check log.
- Unchanged: `test_sparse_indexer_chunk`, `test_indexer_rows`, `test_dsa_indexer_{plan,dispatch}` and
  `test_indexer_topk_row_window`.

**Throughput A/B.** Run: `runs/20261208T1835Z_dsa-dense-hip-235`.
- Setup: standalone PP8 prefill, split 12x7,9, G9 GEMM v2, the same overlay in both arms, prefix cache off,
  random-token prompts, max_tokens 1, one run per point.

| prompts | off tok/s | on tok/s | change | off p50 latency | on p50 latency |
|---|---|---|---|---|---|
| 24 x 100K, conc 12 | 43,487 | 44,453 | **+2.2%** | 22.8 s | 22.2 s |
| 8 x 300K, conc 8 | 42,840 | 48,303 | **+12.8%** | 36.8 s | 31.4 s |

This matches the model in section 6: the gain grows with context. A 100K prompt's chunks average about 50K keys, where
the indexer is a small share of the step.

**Correctness on real activations (check arm)**
- 7,368 dense indexer calls, covering 59.3M query rows of the 8x30K warm-up, the 50K/200K/400K probes and 2x300K.
- Each was compared with the packed path on the same inputs inside the server.
- Mean recall 0.9999996. 0.11% of rows differ in exactly one of 2048 ids (worst row 2047/2048, a near-tie swap).
- `counts_equal=True` everywhere. No errors in any arm's log.

**Greedy next token** on the fixed 50K/200K/400K prompts:
- Identical between off and on at 50K and 200K.
- At 400K, the off arm itself flips between `_` and `\n` across two repeats; on gives `\n` twice.
- The server returned `logprobs: null`, so a logprob comparison was not possible.

**Not yet done**
- Repeat runs.
- P/D end-to-end A/B on the C=64 config, with the gsm8k gate and acceptance length.

**Repeat A/B cancelled (19:19 UTC).** The 2-rep A/B (off / on / on+`AITER_MLA_USE_OPUS=1`), run dir
`runs/20261208T1912Z_dsa-ab-reps-235`, was stopped before it took any measurement. The user will validate on the full
run.
