# K3.1 prefill MoE stage 1: one pass over each expert's weights (`_mb2`), 2026-12-08

Kernel work on aiter's FlyDSL MXMOE GEMM1 (`aiter/ops/flydsl/kernels/mxfp4_gemm1.py`) for the Kimi-K3.1-Pro PP8xTP1
prefill MoE on MI355X (gfx950): 896 experts, hidden 3584, inter 3072 (6144 gate+up rows), top-16, SiTUv2, A4W4
per_1x32, `AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1`, ~8K-token prefill chunks.

## Answer

- **Target not met.** The new variant `flydsl_mxmoe_g1_a4w4_128x256x256_situv2_mb2` is **bit-identical** to the
  current kernel. Live stage-2 input codes and scales, and the final fused_moe output, match at every size and routing
  tested; default kernels compile to the same ISA.
- Stage-1 speed against `128x256x256_situv2`:

  | tokens | `_mb2` stage 1 | `_mb2` fused_moe |
  |---|---|---|
  | 8192 | −2.9% | −1.6% |
  | 4096 | +22% | +15% |
  | 16384 | +40% | +26% |

  The 25% target at 8192 was not reached. The best stage-1 option remains ROCm/aiter#8641 `_ps` (−6%).
  Tables: "Results" below.
- **The premise was half right.** Stage-1 time does follow the number of 128-row blocks. But the second block of an
  expert does **not** re-read its weights from HBM: L2 already absorbs that re-read.
  - Bytes read past L2 (TCC_EA): 4096 → 8192 tokens is +18%, while TCC hits go 17M → 100M.
  - At 8192 tokens the kernel streams 13.8 GB past L2 in 2.89 ms (4.8 TB/s), so it is not HBM-bandwidth bound.
  - The extra blocks cost CU-side time (MFMA + SiTUv2 epilogue + per-step latency), not HBM traffic.
- **What limits a one-pass kernel on this GPU: the register file.**
  - Reusing a weight fragment across 256 rows needs 256 rows × 256 cols × 4 B = 256 KB of fp32 accumulators per CU,
    half of the CU's 512 KB register file.
  - What is left cannot hold a second K-step of B in flight. Measured: forcing the weights to be cache-resident makes
    the same `_mb2` kernel 2187 us at 8192 (−25% vs the base kernel's 2902 us in that run). With real weights it is HBM-latency bound at 2.8 ms.
  - LDS (160 KB) is likewise full with the 256-row A ring, so B cannot be staged there either.
  - Details: "What limits it".
- **Deliverables:**
  - Branch `k31-mxmoe-onepass`: 2 commits on 0f8e5c18d + #8297.
  - Untested follow-up commit on `k31-mxmoe-onepass-t192`: 192-row tile + B double buffer, next step 0 below.
  - Serving-image overlay: `src/moe-k31-prefill/onepass/`.
  - A tuned_fmoe CSV row naming the new kernel, provided but **not recommended**.
  - Upstream tracker row 14.
  - Recommendation for serving: keep `pr8641` (`_ps`) plus the offsite tuned rows.

## 1. Measurements that set the design (node 040, serving image `infx-k31-atom-prefill:main-pp`)

Stage-1 kernel time alone (replayed launch, CUDA events), base `flydsl_mxmoe_g1_a4w4_128x256x256_situv2`, uniform
routing:

| tokens | sorted rows | blocks/expert | stage 1 us | weights forced to expert 0 (L2-resident) | 8 experts (MALL-resident) |
|---|---|---|---|---|---|
| 4096 | 114,688 | 1 | 1904 | 1148 | 1307 |
| 8192 | 220,672 | 1.92 (68×1, 828×2) | 2888 | 2332 | 2477 |
| 16384 | 342,144 | 2.98 | 4303 | 3805 | 3960 |

Counters (rocprofv3, per stage-1 call):

| | 4096 | 8192 |
|---|---|---|
| TCC_EA0_RDREQ (128 B, past L2) | 91M (11.6 GB) | 108M (13.8 GB) |
| TCC_HIT | 17M | 100M |
| L1→L2 read latency, avg | 998 cyc | 457 cyc |
| SQ_VALU_MFMA_BUSY_CYCLES | 1.233e9 | 2.373e9 (= 16 cyc × 148M MFMAs, all padded rows) |
| SQ_WAIT_INST_ANY / SQ_WAVE_CYCLES | | 48% |

ISA of the base kernel: 252 VGPRs, 65 KB LDS (2 WGs/CU, 2 waves/SIMD), 896 MFMAs fully unrolled. Per K step there is
one barrier and 64 MFMAs per wave; B is loaded ~1/2 step ahead.

Ablations at 8192 / 4096 tokens (us). They are not additive; they show where the time goes:

| variant | base | 
|---|---|
| full | 2928 / 1837 |
| SiTUv2 math removed | 2619 / 1759 |
| MFMAs removed | 778 / 400 |
| both removed | 533 / 259 |
| weights L2-resident, SiTUv2 removed | 2002 / 1023 |

### Bandwidth math

- Stage-1 weights per layer: 896 × 6144 × 3584 / 2 B = 9.87 GB codes + 0.62 GB E8M0 scales = **10.5 GB**.
  - At ~6.0-6.5 TB/s achievable HBM that is **1.6-1.75 ms**.
  - The 4096 case (1 block/expert) is already close to this: 11.6 GB past L2 in 1.9 ms, 6.1 TB/s.
- MFMA work at 8192, 16×16×128 FP4 MFMA at 16 cycles:
  - Padded rows (220,672): 2.37e9 SIMD-cycles, 1.22 ms at 1.9 GHz over 1024 SIMDs.
  - With 32-row padding skip: ~1.56e9, 0.8 ms.
- SiTUv2 epilogue: 3 exp + 3 rcp per output, quarter-rate. About 15-20% of stage-1 time at 8192 (ablation: ~300 us).
- A (activations): 8192 × 1792 B = 14.7 MB. It is re-read per N tile, and per XCD when a tile's N tiles land on
  different XCDs: ~3.3 GB of the 13.8 GB past L2 at 8192.
- **Floor for a one-pass kernel at 8192:** max(HBM 1.7-1.8 ms, MFMA 0.8 ms + SiTUv2 ~0.3 ms if not overlapped)
  ≈ 1.8-2.0 ms, i.e. −30-38%.
  - The base cannot get there because its second-block pass is serialized compute on top of a latency-bound
    first-block pass.
  - The L2-resident experiment (2332 base, 2187 `_mb2`) is the measured upper bound for "weights never miss".

## 2. Design options evaluated

| option | what | expected | outcome |
|---|---|---|---|
| (a) multi-block per expert | one WG tile = 2 sort blocks of one expert, each B fragment reused for 256 rows; sort/GEMM2 keep BM128 | halves weight bytes per row moved into registers, keeps HBM ~1x, absorbs the mostly-padding second block | **implemented as `_mb2`** (below) |
| (b) 256-row tiles via 256-row sorting + padding skip | `block_m=256` sorting; stage 2 `_sbm256` | same tile as (a) without pairing logic, but changes sorting, the MXFP4 aux kernels (`MB=256` instances) and stage 2 | not built: (a) gives the identical tile shape with stage 2 and the aux kernels untouched; at 8192 the sorted row count is the same (229k vs 221k) |
| (c) persistent (expert, N-tile) work items | one WG per CU walking an item list | removes WG turnover and the non-leader WGs (a) creates | **implemented inside (a)**: persistent, LDS-built leader list, per-XCD grouping |
| (d) upstream | searched ROCm/aiter branches/PRs (blobless clone, `git ls-remote` + logs) for persistent / expert-major / multi-M / mxmoe | | nothing for gfx950 MXMOE. Persistent clustered M256/M288 A4W4 prefill exists only for gfx1250 grouped MoE (`hyg_moe_a4w4_prefill_pr`, `persist-mn-grouped-moe`, `hyg_opt_moe_a4w4_prefill_dsv41`). `exp/a4w4-mxmoe-gemm1-m-pruning` is tuner pruning, `eppaneamd/moe-v2-stage1-nopad` is inter-dim padding. Main after 0f8e5c18d only adds #9059 (`_bf16q`), #9123 (BM16 K split), #9360 (`_unsorted`) to this kernel. |

## 3. Implementation (`_mb2`)

Branch `k31-mxmoe-onepass` in `scratch/upstream/moe-onepass/aiter` (blobless clone of ROCm/aiter):
- `a115b0285`: cherry-pick of #8297 (81e98d7a3) on 0f8e5c18d.
- `cdd7ac762`: `[FlyDSL] [MoE] MXMOE GEMM1 _mb2: one workgroup tile for two sort blocks of an expert`.
- `61ea614a1`: `[FlyDSL] [MoE] [Test] MXMOE GEMM1 _mb2 gives GEMM2 the same bytes as the 128x256x256 kernel`.

Files:
- `mxfp4_gemm1.py` (kernel).
- `mxfp4_kname.py`: numeric token `MB` → `m_blocks`.
- `mxfp4_gemm1_kernels.py`: validation; fallback to `m_blocks=1` past `MB_MAX_BLOCKS`.
- `fused_moe.py`: pass-through.
- `aot/flydsl/mxfp4_moe.py`: AOT job key.
- `op_tests/test_flydsl_mxmoe_gemm1_mb2.py`.

No monkey patches. All `_mb2` code is behind `const_expr(m_blocks > 1)`, and existing names produce byte-identical ISA
(md5 of the base kernel's final ISA is unchanged: `5e6a0d10b549...`).

Kernel structure (final):
- **Tile:** 256 rows (2 sort blocks of 128) × 256 columns.
  - 8 waves; each wave covers all 256 rows of 32 columns: one gate and one up 16-column tile, 16 M-chunks × 2 N-reps,
    128 fp32 accumulators.
  - Two waves per SIMD.
  - Wave pairs share one B-scale word. The odd wave shifts it by a byte so the MFMA `opsel` immediates stay static.
- **Pairing:** a block leads a pair if its distance k from its expert's first block is even; it takes the next block
  if that block has the same expert.
  - k is counted over up to `MB_LOOKBACK = 32` blocks. Longer runs go solo, which stays exact because 32 is even.
  - Solo tiles clamp their upper-half row indices into the block and skip that half's MFMAs, activations and stores.
- **Persistent schedule:**
  - Grid = CU count. Each WG copies `sorted_expert_ids` into LDS (≤ `MB_MAX_BLOCKS = 4096` blocks; larger launches
    use the 1-block kernel, chosen on the host).
  - It marks leaders with ballot + ctpop, scans, and builds the leader-tile list in LDS (16.6 KB).
  - Tiles are dealt per XCD (tile `x + 8t` on XCD `x`). The 24 N tiles of a tile then share one L2 for its A rows;
    beyond-L2 requests drop from 112M to 89M at 8192.
- **K loop:** BK 256, 14 K steps, the same A LDS ring (3 slots × 32 KB) and register staging as the BM128 k-split
  pipeline.
  - B is loaded straight to registers and reloaded as soon as a k-half has consumed it.
  - Each k-half runs as 8 units of one 32-row sub-block (2 A fragments × 2 MFMAs). A fragments are read one unit
    ahead.
  - Units of all-padding sub-blocks are skipped. `n_live` comes from one lane-parallel load + ballot.
- **Epilogue:** SiTUv2 is computed in registers in the MFMA layout (a lane holds gate and up of the same element).
  - The activations (not the fp32 accumulators) are staged through LDS in one pass, 135 KB, reusing the A/scale
    region.
  - The existing amax / E8M0 / `cvt_scalef32_pk_fp4` / store path then reads rows. E8M0 scales are stored byte-wise
    per 32-row chunk.
- **Resources:** 256 VGPRs, 0 AGPRs, ~11 spills (setup values reloaded once per tile), 149 KB LDS, ~8.9k instructions.

### How it got there (stage 1 at 8192; base 2830-2930 in the same runs)

| step | us | what changed / what the profile said |
|---|---|---|
| 4 waves, one wave/SIMD (256 acc in AGPRs), non-persistent | 3510 | correct first time. Lookback compiled to ~10 serialized `s_load` + `lgkmcnt(0)` |
| lookback = 1 vector load + ballot | 3420 | |
| A fragments read per 32-row unit, 2 units ahead | 3349 | |
| persistent (strided items) | 4429 → 3375 | spills; fixed with 1 A staging stage and 1 B stage. ATT: one WG/CU left SIMDs idle 21.5% (after short non-leader WGs a CU stayed empty for ~70k cycles) |
| leader list in LDS (balanced) | **2858** | ATT: WG on the traced SIMD had 98 vs mean 84 tiles before |
| runtime (rolled) K loop to fit the I-cache | 3039 | 152k I-cache misses vs 1.3k base; rolling cost more than it saved: reverted |
| 8 waves, 2/SIMD, 128 acc/wave | 2838 | 256-VGPR ceiling; read-ahead 2 spills |
| weights forced L2-resident (diagnostic) | 2187 | **−25%**: the remaining gap is B (HBM) latency |
| B double-buffered / 3 stages | 2873 / 3247 | no room: spills (4-wave variant: 512 regs, same result) |
| per-XCD tile dealing | 2814 | −20% beyond-L2 requests, −1.7% time |
| activation in registers, one-pass LDS staging | 2808 | fewer barriers; still at the register ceiling |
| cleaned final | 2798 (base 2835) | |

## 4. What limits it

ATT thread trace (rocprofv3 `--att`, official `rocprof-trace-decoder` 0.1.6 library from the ROCm GitHub release,
loaded via `--att-library-path`):
- 8-wave `_mb2` at 8192 spends ~64k cycles per 256-row tile on a SIMD; the MFMA pipe is busy ~29% of it.
- Per wave and tile:
  - prologue ~9k cycles: index chain + A DMA + barrier;
  - K loop ~34k cycles: MFMA 9.4k, LDS reads 6.1k, barriers 4.9k, waits 4.3k, SALU 3.3k (padding-skip guards);
  - epilogue ~16k cycles: VALU 5.5k + transcendentals 2.2k + barriers 4k.
- The base kernel interleaves two independent WGs per SIMD and reaches ~61k cycles per 256 rows. That is about the
  same as `_mb2`.

The register file is the binding constraint:
- B reuse over 256 rows needs 256 KB of accumulators per CU.
  - With two waves per SIMD, each wave is capped at 256 registers including the 128 accumulators.
  - What remains holds one K-half of B in flight per wave, plus A staging and fragments.
- The second-stage B prefetch that would hide HBM latency (the 2187 us experiment) needs 16 more registers per wave;
  it spills.
- An L2 "touch" prefetch does not help: `vmcnt` is in-order, so any later load waits for the touch.
- LDS cannot take B either: the 256-row A ring is 96 KB plus 28 KB of A scales plus the 16.6 KB list.

## 5. Results (node 130, serving image + branch files; base = `128x256x256_situv2`)

Run on node 130 (`k0`, job 396741), serving image `infx-k31-atom-prefill:main-pp` with the branch files copied over
`/app/aiter-test`. The node was preempted at 23:02Z, during the 4th of 7 steps. The steps that finished are below.
- **Caveat:** the branch files were synced at 23:01:31Z, while the (separate, now `k31-mxmoe-onepass-t192`) 192-row
  edit was being written to the clone, and that sync did not log an md5.
- The numbers match HEAD `61ea614a1` as measured on 040 (−1.3 to −3% at 8192, +46% at 16384).
- They are inconsistent with a partial 192-row tree, which would fail the 16384 byte check.
- `scripts/final.sh` now syncs frozen, md5-logged snapshots (`work/snap_head/` = `61ea614a1`, `work/snap_t192/` = `99c64b3db`) for the re-run.

**Correctness** (bitwise; `op_tests/test_flydsl_mxmoe_gemm1_mb2.py`):
- pytest: 9 passed. That is the name/validation tests, plus three E56 cases with experts of 1, 2, 3, ~15 and 36 sort
  blocks (uniform and skewed routing), plus the large-launch fallback.
- `--k31` (896 experts): live stage-2-input codes, live scales and fused_moe output are byte-identical to
  `128x256x256_situv2`. Sizes:

| tokens | uniform: experts by #blocks | skew 2.0 (logit offset std 2) | result |
|---|---|---|---|
| 1800 | 896×1 | 648×1 … up to 13 blocks | 0 bytes differ |
| 4096 | 896×1 | 616×1 … up to 30 | 0 |
| 8139 | 66×1, 830×2 | 604×1 … up to 62 | 0 |
| 8192 | 56×1, 840×2 | 604×1 … up to 62 | 0 |
| 12000 | 895×2, 1×3 | 547×1 … up to 94 | 0 |
| 16384 | 16×2, 880×3 | 557×1 … up to 111 | 0 |

**Timing**, uniform routing, median of 3 rounds × 20 calls (us):
- `stage 1` = the replayed GEMM1 launch alone.
- `prepare` = `fused_moe_prepare_stage2` (quant + sort + stage 1).
- `fused_moe` = the production op with a one-row CSV naming the kernel pair (stage 2
  `t128x256x128_reduce_sbm128`).

| tokens | stage 1 base | stage 1 `_mb2` | Δ | prepare base / `_mb2` | fused_moe base | fused_moe `_mb2` | Δ |
|---|---|---|---|---|---|---|---|
| 1800 | 1763 | 1975 | +12.0% | 1866 / 2099 | 2913 | 3122 | +7.2% |
| 4096 | 1840 | 2247 | +22.1% | 1962 / 2392 | 3003 | 3460 | +15.2% |
| 8139 | 2926 | 2895 | **−1.1%** | 3061 / 3016 | 4660 | 4601 | **−1.3%** |
| 8192 | 2958 | 2871 | **−2.9%** | 3074 / 3007 | 4683 | 4606 | **−1.6%** |
| 12000 | 3248 | 3431 | +5.6% | 3360 / 3548 | 5135 | 5345 | +4.1% |
| 16384 | 4421 | 6186 | +39.9% | 4559 / 6346 | 6983 | 8772 | +25.6% |

**Not run (node lost):**
- skewed-routing timing;
- `_ps` / `_ks2_ad1_ps` (ROCm/aiter#8641, `pr8641/overlay`) on the same node;
- the overlay bind-mounted as in prefill (`mounts.env`).

For `_ps`, the earlier same-harness numbers are:
- offsite (`RESULTS.md`): stage 1 + sort/quant at 8192 goes from 2945 to 2758 us (−6.3%), at 16384 −3.4%;
- in-cluster on the serving image: fused_moe −7.5% @8139 with `_ks2_ad1_ps`.

So on today's data `_ps` beats `_mb2` at every size. `scripts/final.sh` runs all of the above, resumably, once a node
is free.

## 6. Next steps (if this is pursued further)

0. **Run `k31-mxmoe-onepass-t192`** (`99c64b3db`, written, not yet compiled: the node was lost).
   - A pair tile covers a sort block plus only the first 64 rows of the expert's next block: `MB_TILE_ROWS = 192`.
     At 8192 an expert has ~146 ± 12 rows, so nearly every pair fits.
   - Pairs with more than 64 live rows in the second block run as two solo tiles. The leader list reads row 64 of
     each block to decide, so the result stays exact.
   - 96 accumulators per wave instead of 128 frees 32 VGPRs, which is enough for `MB_B_DEPTH = 2`: B two K tiles
     ahead, the stage the L2-resident experiment says is worth up to −24%. LDS drops to 118 KB.
   - Expected: closes part of the 2187-vs-2800 us gap at 8192. 16384 (3 blocks/expert, no pair fits) turns into
     all-solo tiles. Validate with `final.sh` on the `snap_t192` snapshot.
1. **Free registers for a second B stage** (if t192 still spills). For example:
   - load A through LDS DMA instead of register staging (−16 VGPRs). This needs alias-scoped LDS-DMA waits, or
     ordering that keeps LLVM from draining vmcnt;
   - recompute per-lane addresses instead of keeping them live;
   - move per-tile setup out of the persistent loop's live range.

   The L2-resident experiment says this alone is worth up to −22% at 8192.
2. **Overlap the next tile's index chain with the current epilogue** (persistent loop with loop-carried row ids /
   `n_live`). That covers ~9k of 64k cycles per tile.
3. **Coarser padding guards.** One branch per k-half on the live sub-block count, instead of 7 per k-half, cuts
   ~600 SALU per wave per tile.
4. **BK 128 steps** (16 KB A per slot): would leave LDS for a B ring. Twice the steps.
5. Combine with #8641 `_ps` on the base kernel for the other buckets. `_mb2` only pays where experts have ≤ 2 blocks
   (8K-token chunks). At 16K chunks (3 blocks/expert) the pair + solo split is worse than the base.

## 7. Upstream PR plan

- **Not PR-ready as a performance feature:** there is no win on the K3.1 shape.
- The commits are clean and rebase onto aiter main as a unit; the files touched by #9059 / #9123 / #9360 have nearby
  context, not overlapping logic.
- If continued (next steps 1-2) and it reaches ≥15% at 8K:
  - open as `[FlyDSL] [MoE] [Perf] MXMOE GEMM1 _mb2 ...` with the op test;
  - add a `model_configs/kimik31_*_tuned_fmoe.csv` row for the 8192 bucket;
  - teach the tuner's candidate list (`gemm_moe_tune.py` MXFP4 staged search) to try `_mb2` when the expected rows per
    expert are in (128, 256].
- Otherwise keep it as a draft or reference for the register-budget analysis. The measurement harness (`g1bench.py`)
  and the ATT method are reusable for #8641's follow-ups.

## 8. Files

- Branch: `scratch/upstream/moe-onepass/aiter`, branch `k31-mxmoe-onepass` (`61ea614a1`). Pre-squash WIP history is
  tagged `k31-mxmoe-onepass-wip-*`.
- Work dir: `scratch/upstream/moe-onepass/work/`:
  - `g1bench.py`: stage-1 / prepare / fused_moe timing + byte checks;
  - `scripts/`: runner scripts; `common.sh` holds the container recipe;
  - `out/`: logs, counters, ISA dumps, ATT summaries; `out/final/preempted_130/` holds the node-130 logs behind the tables above;
  - `att_summary.py`, `att_regions.py`, `att_util.py`;
  - `mkexp2.py`: diagnostic copy with weight-expert override and activation-off knobs.
- Overlay: `src/moe-k31-prefill/onepass/`:
  - `overlay/` (5 files), `mounts.env` (`PREFILL_MOE_KERNEL_MOUNTS`), `BASE_MD5`, `OVERLAY_MD5`;
  - `image_orig/`, `onepass_vs_base.diff`;
  - `kimik31_tp1_a4w4_tuned_mb2_fmoe.csv` (8192 row naming `_mb2`; **not recommended**).
  - It is not combinable with the `pr8641` overlay (same files).
